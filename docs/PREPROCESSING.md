# Preprocessing contract

## Verified model input

The archived evaluations consumed already preprocessed 3D NIfTI arrays, usually
182×218×182 with a 1 mm MNI-like physical grid. This release's deterministic input
transform preserves the verified order:

1. Read NIfTI as float32 without changing array orientation or affine.
2. MONAI ScaleIntensity.
3. MONAI NormalizeIntensity(nonzero=True, channel_wise=False).
4. Add the channel axis.
5. MONAI Resize to 256×256×128 with explicit mode=area.

`nonzero` applies to the array AFTER intensity scaling. It is not a validated
brain mask; if original source values are negative, background behavior may be
different from a normalization fitted only inside the original nonzero support.
Changing this order changes the archived inputs and requires a separately
validated preprocessing/training profile.

No cohort-level normalization is fitted by this transform. Any future imputation,
standardization or feature selection must be fitted within the training fold.
Evaluation uses no random augmentation. Training augmentation source defaults
are separately implemented and must not be confused with immutable evaluation
preprocessing. All inspected task sources use flips, affine, bias field and noise.
The CN/AD source additionally uses RandRotate90(prob=0.3). The three-class source
additionally uses elastic perturbations, blur, contrast and coarse dropout. Their
suitability is a modeling choice, not anatomical validation. Profiles are explicit
in each task configuration; they are not silently pooled into one recipe.

## Physical coordinates

`load_preprocessed` returns the model tensor plus the native shape/affine/axis
codes and the resized grid's MONAI-tracked affine. Do not attach a native affine
to a differently sized array. For gradient attribution, differentiate through
the resize operator to obtain gradients on the native preprocessed grid. This
does not restore original scanner space or prove brain segmentation quality.

The corrected architecture extracts planes along the final input array axis.
Confirm that this is the intended anatomical depth direction by inspecting image
orientation and reference registration before training. The supplied transform
retains the input orientation and does not perform automatic RAS conversion.

## Raw-MRI preparation: cited upstream pipeline and historical provenance

The manuscript (Section 3.1, page 8, footnote 3) cites
[rootstrap/MRI-classifier](https://github.com/rootstrap/MRI-classifier) as the
preprocessing basis. That repository provides registration, skull stripping and
N4 bias correction. See `UPSTREAM_PREPROCESSING.md` for source links and settings.
The locally surviving registration source performs fslreorient2std followed by 12-DOF FLIRT to a
user-supplied MNI152 reference, correlation-ratio cost, 256 bins, ±90-degree
search ranges and spline interpolation. `scripts/register_mri.py` exposes that
stage with checked exit status, a fresh output file, and output-grid validation.
It never deletes a dataset directory, writes over its source, or silently ignores
registration failures. It defaults to printing commands rather than executing.

The upstream skull-stripping and N4 code is available. What is not yet verified
is the exact repository revision, any local modifications, and execution settings
that generated every archived ADNIDenoise volume. The export therefore does not
claim a rerun-verified raw-MRI reproduction. The upstream output folder name
ADNIDenoise does not itself establish a separate denoising algorithm: the cited
step is N4 bias-field correction. Registration alone does not remove non-brain tissue. MNI/FSL templates, atlases
and FSL binaries must be supplied separately under their respective terms.

The residual template-to-subject registration used in interpretation is a
separate analysis-only step; it must not be substituted for training preprocessing
or applied to change classifier inputs during an archived checkpoint evaluation.

References: [MONAI transforms](https://monai.readthedocs.io/en/stable/transforms.html),
[PyTorch tensor view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html).
