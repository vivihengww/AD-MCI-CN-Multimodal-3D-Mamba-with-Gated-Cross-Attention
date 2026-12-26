import unittest
import torch
from adni_multimodal.model import extract_slices, pooled_tokens, MultiModalityADNIModel, require_corrected_layout
from adni_multimodal.text import clinical_sentence, FIELDS


class LayoutTests(unittest.TestCase):
    def test_depth_planes_preserve_coordinates(self):
        x=torch.arange(2*1*2*3*4).reshape(2,1,2,3,4)
        corrected=extract_slices(x)
        for b in range(2):
            for d in range(4):self.assertTrue(torch.equal(corrected[b*4+d,0],x[b,0,:,:,d]))

    def test_spatial_token_channels(self):
        x=torch.arange(512*8).reshape(1,512,2,2,2)
        corrected=pooled_tokens(x)
        for token in range(8):self.assertTrue(torch.equal(corrected[0,token],x.reshape(1,512,8)[0,:,token]))

    def test_incompatible_checkpoint_layout_rejected(self):
        require_corrected_layout('corrected')
        for unsupported in ('archived', None, 'unknown'):
            with self.subTest(layout=unsupported), self.assertRaises(ValueError):
                require_corrected_layout(unsupported)

    def test_explicit_missing_clinical_field(self):
        values=dict.fromkeys(FIELDS,None)
        self.assertEqual(clinical_sentence(values).count('N/A'),10)
        with self.assertRaises(ValueError):clinical_sentence({'Age':70})

    def test_binary_source_regularization(self):
        model=MultiModalityADNIModel(num_classes=2)
        self.assertEqual(model.linear_projection_module.dropout.p,.2)
        self.assertEqual(model.classifier_module.dropout.p,.2)
        self.assertIsInstance(model.mamba_block.drop3d,torch.nn.Identity)


if __name__=='__main__':unittest.main()
