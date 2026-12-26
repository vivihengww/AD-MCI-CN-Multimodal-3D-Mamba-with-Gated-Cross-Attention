"""Frozen CLIP text features plus the original trainable 512→512 projection."""
import torch
from torch import nn

FIELDS = ("Age", "Gender", "CDRSB", "mPACC digit", "TrailsB", "FAQ", "ADAS13", "LDEL", "MMSE", "RAVLT Immediate")


def clinical_sentence(fields, missing="N/A"):
    """Prepare corrected-training inputs; keep the chosen sentence template fixed."""
    if set(fields) != set(FIELDS):
        raise ValueError("Supply exactly the documented ten clinical fields")
    return ", ".join(f"{name} {missing if fields[name] is None else fields[name]}" for name in FIELDS) + "."


class CLIPEncoder(nn.Module):
    def __init__(self, model_path=None, allow_download=False):
        super().__init__()
        self.clip_model = None
        self.tokenizer = None
        self.upsample = nn.Linear(512, 512)
        if model_path is not None:
            from transformers import CLIPTextModelWithProjection, CLIPTokenizer
            self.clip_model = CLIPTextModelWithProjection.from_pretrained(model_path, local_files_only=not allow_download)
            self.tokenizer = CLIPTokenizer.from_pretrained(model_path, local_files_only=not allow_download)
            if self.clip_model.config.projection_dim != 512:
                raise ValueError("This architecture requires 512-dimensional projected CLIP features")
            self.clip_model.requires_grad_(False)
            self.clip_model.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.clip_model is not None:
            self.clip_model.eval()
        return self

    def forward(self, clinical_texts=None, pooled_text=None):
        if pooled_text is None:
            if self.clip_model is None or clinical_texts is None:
                raise ValueError("Provide a local CLIP checkpoint and sentences, or explicit pooled_text")
            tokens = self.tokenizer(list(clinical_texts), return_tensors="pt", padding=True, truncation=True, max_length=77)
            tokens = {k: v.to(self.upsample.weight.device) for k, v in tokens.items()}
            with torch.no_grad():
                pooled_text = self.clip_model(**tokens).text_embeds
        if pooled_text.ndim != 2 or pooled_text.shape[-1] != 512:
            raise ValueError("pooled_text must have shape (batch, 512)")
        return self.upsample(pooled_text.to(self.upsample.weight.device)).unsqueeze(1)
