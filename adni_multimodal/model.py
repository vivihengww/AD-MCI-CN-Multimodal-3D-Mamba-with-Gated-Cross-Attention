"""Proposed blocks with corrected slice extraction and spatial token layout.

Core block definitions are derived from the authors' archived implementation.
This release supports corrected-layout training only, not archived predictions.
The public interface removes machine paths and permits a CPU reference backend.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .mamba_reference import make_mamba
from .text import CLIPEncoder


MODEL_LAYOUT = "corrected"


def require_corrected_layout(layout):
    """Reject incompatible checkpoint/config metadata before using any weights."""
    if layout != MODEL_LAYOUT:
        raise ValueError("This release supports only the corrected layout; use a checkpoint from new corrected-layout training.")


def extract_slices(images):
    """Extract the final-axis planes of a B,C,H,W,D tensor without regrouping voxels."""
    if images.ndim != 5 or images.shape[1] != 1:
        raise ValueError("MRI input must be (batch, 1, H, W, D)")
    batch, _, h, w, depth = images.shape
    return images.permute(0, 4, 1, 2, 3).contiguous().view(batch * depth, 1, h, w)


def pooled_tokens(pooled):
    """Return B,L,C tokens, retaining the channel vector of each pooled grid cell."""
    if pooled.ndim != 5:
        raise ValueError("Pooled feature grid must be (batch, channels, S1, S2, S3)")
    return pooled.flatten(2).transpose(1, 2)

class Conv2DModule(nn.Module):

    def __init__(self):
        super(Conv2DModule, self).__init__()
        self.conv2d = nn.Sequential(nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x):
        return self.conv2d(x)

class Conv3DModule(nn.Module):

    def __init__(self):
        super(Conv3DModule, self).__init__()
        self.conv3d = nn.Sequential(self._make_conv_block(64, 128, stride=2), self._make_conv_block(128, 256, stride=2), self._make_conv_block(256, 512, stride=2), self._make_conv_block(512, 512, stride=1))

    def _make_conv_block(self, in_channels, out_channels, stride):
        return nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1), nn.GroupNorm(8, out_channels), nn.ReLU(), nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1), nn.GroupNorm(8, out_channels), nn.ReLU())

    def forward(self, x):
        return self.conv3d(x)

class Mamba3DBlock(nn.Module):

    def __init__(self, channels, d_state=8, d_conv=4, expand=2, mamba_backend='reference'):
        super().__init__()
        self.in_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.act1 = nn.ReLU(inplace=True)
        self.mamba = make_mamba(mamba_backend, d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.out_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act2 = nn.ReLU(inplace=True)
        self.drop3d = nn.Dropout3d(p=0.1)

    def forward(self, x):
        b, c, d, h, w = x.shape
        assert c == self.mamba.d_model, f'Channel mismatch: got {c}, expected {self.mamba.d_model}'
        y = self.in_proj(x)
        y = self.norm1(y)
        y = self.act1(y)
        act_x = y
        y = y.view(b, c, -1).transpose(1, 2)
        y = self.mamba(y)
        y = y.transpose(1, 2).view(b, c, d, h, w)
        y = y + act_x
        y = self.out_proj(y)
        y = self.norm2(y)
        y = self.act2(y)
        y = self.drop3d(y)
        return y

class CMLPModule(nn.Module):

    def __init__(self, dim, num_tokens=9):
        super(CMLPModule, self).__init__()
        self.num_tokens = num_tokens
        self.up_projection = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.conv_3x3 = nn.Sequential(nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1), nn.ReLU())
        self.conv_1x1 = nn.Sequential(nn.Conv2d(dim * 2, dim * 2, kernel_size=1), nn.ReLU())
        self.down_projection = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, transformer_output, batch_size):
        cls_token = transformer_output[:, 0, :]
        other_features = transformer_output[:, 1:, :]
        other_features = other_features.permute(0, 2, 1).view(batch_size, -1, 1, self.num_tokens - 1)
        up_features = self.up_projection(other_features)
        features_3x3 = self.conv_3x3(up_features)
        features_1x1 = self.conv_1x1(up_features)
        cmlp_features = features_3x3 + features_1x1
        cmlp_features = self.down_projection(cmlp_features)
        cmlp_features = cmlp_features.view(batch_size, -1, self.num_tokens - 1)
        alpha = F.avg_pool1d(cmlp_features, kernel_size=self.num_tokens - 1).squeeze(-1)
        cls_token = cls_token * alpha
        cmlp_features = cmlp_features.permute(0, 2, 1)
        output = torch.cat([cls_token.unsqueeze(1), cmlp_features], dim=1)
        return output

class TransformerModule(nn.Module):

    def __init__(self, dim, num_heads, num_image_tokens=8):
        super(TransformerModule, self).__init__()
        self.num_image_tokens = num_image_tokens
        self.norm = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.gate_fc = nn.Linear(2 * dim, dim)
        nn.init.constant_(self.gate_fc.bias, -1.0)
        self.cmlp = CMLPModule(dim, num_tokens=1 + num_image_tokens)

    def forward(self, text_features, ct_features, batch_size):
        B = text_features.size(0)
        ct_norm = self.norm(ct_features)
        attn_out, _ = self.attention(query=text_features, key=ct_norm, value=ct_norm)
        gate = torch.sigmoid(self.gate_fc(torch.cat([text_features, attn_out], dim=-1)))
        gated_attn = gate * attn_out + (1.0 - gate) * text_features
        attn_output_expanded = gated_attn.repeat(1, 1 + self.num_image_tokens, 1)
        residual = attn_output_expanded + ct_features
        residual_norm = self.norm2(residual)
        cmlp_output = self.cmlp(residual_norm, batch_size)
        output = cmlp_output + residual
        return output

class ClassifierModule(nn.Module):

    def __init__(self, dim, num_classes, num_tokens=9):
        super(ClassifierModule, self).__init__()
        self.num_tokens = num_tokens
        self.dropout = nn.Dropout(p=0.4)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.classifier(x)


class LinearProjectionModule(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d((2, 2, 2))
        self.linear_projection = nn.Linear(512, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.positional_encoding = nn.Parameter(torch.randn(1, 8, dim))
        self.dropout = nn.Dropout(.4)

    def forward(self, x):
        x = pooled_tokens(self.pool(x))
        x = self.dropout(self.linear_projection(x)) + self.positional_encoding
        return torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)


class MultiModalityADNIModel(nn.Module):
    def __init__(self, num_classes=3, mamba_backend="reference",
                 clip_path=None, allow_download=False, slice_chunk_size=None,
                 regularization_profile=None):
        super().__init__()
        if num_classes not in (2, 3):
            raise ValueError("Use two or three output classes")
        self.layout = MODEL_LAYOUT
        self.slice_chunk_size = slice_chunk_size
        self.conv2d_module = Conv2DModule()
        self.conv3d_module = Conv3DModule()
        self.mamba_block = Mamba3DBlock(512, d_state=8, d_conv=4, expand=2,
                                       mamba_backend=mamba_backend)
        self.linear_projection_module = LinearProjectionModule()
        self.clip_text_encoder_module = CLIPEncoder(clip_path, allow_download)
        self.transformer_module = TransformerModule(512, 8, num_image_tokens=8)
        self.classifier_module = ClassifierModule(512, num_classes, num_tokens=9)
        profile = regularization_profile or ("binary" if num_classes == 2 else "three_class")
        if profile not in ("binary", "three_class"):
            raise ValueError("regularization_profile must be binary or three_class")
        self.regularization_profile = profile
        # These task-specific defaults differ in the audited original sources.
        if profile == "binary":
            self.mamba_block.drop3d = nn.Identity()
            self.linear_projection_module.dropout.p = .2
            self.classifier_module.dropout.p = .2

    def forward(self, mri_images, clinical_texts=None, *, pooled_text=None):
        if not torch.is_floating_point(mri_images):
            raise ValueError("MRI tensor must be floating point")
        batch, _, _, _, depth = mri_images.shape
        slices = extract_slices(mri_images)
        if self.slice_chunk_size:
            slices = torch.cat([self.conv2d_module(x) for x in slices.split(self.slice_chunk_size)], dim=0)
        else:
            slices = self.conv2d_module(slices)
        h2, w2 = slices.shape[-2:]
        volume = slices.reshape(batch, depth, 64, h2, w2).permute(0, 2, 3, 4, 1)
        image = self.linear_projection_module(self.mamba_block(self.conv3d_module(volume)))
        text = self.clip_text_encoder_module(clinical_texts, pooled_text=pooled_text)
        if text.shape[0] != batch:
            raise ValueError("Text and MRI batch sizes differ")
        return self.classifier_module(self.transformer_module(text, image, batch))

    def load_active_state(self, state):
        """Load newly trained corrected weights; omitted frozen CLIP weights are allowed.

        State tensors alone cannot identify layout. File-based callers must first
        validate checkpoint metadata with require_corrected_layout.
        """
        result = self.load_state_dict(state, strict=False)
        allowed = "clip_text_encoder_module.clip_model."
        if result.unexpected_keys or any(not k.startswith(allowed) for k in result.missing_keys):
            raise RuntimeError(f"Active state mismatch: {result}")
        return result
