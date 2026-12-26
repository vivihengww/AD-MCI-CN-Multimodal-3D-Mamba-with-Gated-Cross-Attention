"""Dataset-free synthetic architecture forward/backward. No downloads or files."""
import argparse
import json
import torch
from adni_multimodal import MultiModalityADNIModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-classes", type=int, choices=[2, 3], default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = MultiModalityADNIModel(num_classes=args.num_classes, mamba_backend="reference", slice_chunk_size=4)
    model.train()
    # Small synthetic array checks computation only, not production performance.
    image = torch.randn(1, 1, 16, 16, 8)
    embedding = torch.randn(1, 512)
    logits = model(image, pooled_text=embedding)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1]))
    loss.backward()
    modules = [model.conv2d_module, model.conv3d_module, model.mamba_block,
               model.linear_projection_module,
               model.clip_text_encoder_module.upsample,
               model.transformer_module.attention, model.transformer_module.gate_fc,
               model.transformer_module.cmlp, model.classifier_module]
    assert logits.shape == (1, args.num_classes) and torch.isfinite(logits).all()
    assert all(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in m.parameters()) for m in modules)
    print(json.dumps(dict(layout=model.layout,output_shape=list(logits.shape),loss=float(loss.detach()),all_active_branches_receive_finite_gradients=True,synthetic_only=True,downloads=False)))


if __name__ == "__main__":
    main()

