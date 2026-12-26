import unittest,tempfile
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from adni_multimodal.preprocessing import load_preprocessed, normalize_native, resize_native, training_augmentation


class PreprocessingTests(unittest.TestCase):
    def test_physical_metadata_not_original_affine_on_resized_grid(self):
        raw=np.arange(8*10*12,dtype=np.float32).reshape(8,10,12)
        affine=np.diag([-1.,1.,1.,1.]);affine[:3,3]=[90,-126,-72]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'synthetic.nii.gz';nib.save(nib.Nifti1Image(raw,affine),p)
            tensor,meta=load_preprocessed(p,(4,5,6));self.assertEqual(tuple(tensor.shape),(1,4,5,6))
            self.assertTrue(np.allclose(meta['native_affine'],affine))
            self.assertFalse(np.allclose(meta['model_affine'],affine))
            self.assertTrue(torch.allclose(tensor,resize_native(normalize_native(raw),(4,5,6))))
            self.assertTrue(np.array_equal(nib.load(p).get_fdata(),raw))

    def test_native_resize_gradient(self):
        x=torch.ones(8,10,12,requires_grad=True);z=resize_native(x,(4,5,6)).sum();z.backward()
        self.assertEqual(tuple(x.grad.shape),(8,10,12));self.assertTrue(torch.isfinite(x.grad).all())

    def test_task_specific_training_augmentations(self):
        kinds=lambda p:[type(x).__name__ for x in training_augmentation(p).transforms]
        self.assertNotIn('RandRotate90',kinds('binary'))
        self.assertIn('RandRotate90',kinds('cn_ad'))
        self.assertNotIn('Rand3DElastic',kinds('binary'))
        self.assertIn('Rand3DElastic',kinds('three_class'))


if __name__=='__main__':unittest.main()
