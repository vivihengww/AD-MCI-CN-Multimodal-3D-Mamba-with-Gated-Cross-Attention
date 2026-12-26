"""Verified model-input normalization; physical metadata stays separate from tensors."""
from pathlib import Path
import numpy as np
import nibabel as nib
import torch
from monai.data import MetaTensor
from monai.transforms import ScaleIntensity, NormalizeIntensity, Resize, Compose

MODEL_SHAPE = (256, 256, 128)


def normalize_native(raw):
    x = torch.as_tensor(np.asarray(raw, dtype=np.float32).copy())
    if x.ndim != 3 or not torch.isfinite(x).all() or x.std() == 0:
        raise ValueError("Expected a finite, nonconstant 3D preprocessed MRI")
    # Preserve this order: switching order or changing the nonzero support changes input.
    x = ScaleIntensity()(x)
    out = NormalizeIntensity(nonzero=True, channel_wise=False)(x)
    return out.as_tensor() if hasattr(out, "as_tensor") else out


def resize_native(normalized, spatial_size=MODEL_SHAPE):
    """Differentiable mapping from native preprocessed array to the model grid."""
    out = Resize(tuple(spatial_size), mode="area")(normalized.unsqueeze(0))
    return out.as_tensor() if hasattr(out, "as_tensor") else out


def load_preprocessed(path, spatial_size=MODEL_SHAPE):
    """No skull stripping, reorientation or registration is silently performed here."""
    image = nib.load(str(path))
    raw = image.get_fdata(dtype=np.float32)
    normalized = normalize_native(raw)
    native = MetaTensor(normalized.unsqueeze(0), affine=image.affine)
    resized = Resize(tuple(spatial_size), mode="area")(native)
    metadata = {"native_shape": list(image.shape), "native_affine": image.affine.tolist(),
                "native_axis_codes": list(nib.aff2axcodes(image.affine)),
                "model_shape": list(resized.shape[1:]),
                "model_affine": resized.affine.detach().cpu().tolist(),
                "transform": "ScaleIntensity -> NormalizeIntensity(nonzero=True) -> channel -> Resize(mode=area)"}
    return resized.as_tensor(), metadata


def training_augmentation(profile="source_default"):
    """Applied after the same deterministic preprocessing, only for training."""
    from monai.transforms import (RandFlip, RandAffine, Rand3DElastic, RandGaussianSmooth,
                                  RandAdjustContrast, RandCoarseDropout, RandBiasField,
                                  RandGaussianNoise)
    if profile == "none":
        return Compose([])
    from monai.transforms import RandRotate90
    if profile == "source_default":
        profile = "three_class"
    if profile not in ("binary", "cn_ad", "three_class"):
        raise ValueError("Unknown augmentation profile")
    transforms = [
        *[RandFlip(prob=.5, spatial_axis=i) for i in range(3)],
        RandAffine(prob=.4, rotate_range=(.08, .08, .05), scale_range=(.03, .03, .03),
                   translate_range=(2, 2, 1), mode="bilinear"),
    ]
    if profile == "three_class":
        transforms.extend([
            Rand3DElastic(prob=.15, sigma_range=(2, 3), magnitude_range=(1, 2), mode="bilinear"),
            RandGaussianSmooth(prob=.2, sigma_x=(.5, 1.), sigma_y=(.5, 1.), sigma_z=(.25, .75)),
            RandAdjustContrast(prob=.2, gamma=(.7, 1.3)),
            RandCoarseDropout(prob=.15, holes=4, spatial_size=(24, 24, 12), fill_value=0.),
        ])
    transforms.extend([
        RandBiasField(prob=.2, coeff_range=(0., .07)),
        RandGaussianNoise(prob=.2, mean=0., std=.01),
    ])
    if profile == "cn_ad":
        transforms.append(RandRotate90(prob=.3, spatial_axes=(0, 1)))
    return Compose(transforms)
