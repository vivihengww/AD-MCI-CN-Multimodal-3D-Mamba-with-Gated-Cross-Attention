"""Inference with a privately trained release checkpoint and local MRI/clinical text."""
import argparse,json
from pathlib import Path
import torch
from adni_multimodal.model import MultiModalityADNIModel, require_corrected_layout
from adni_multimodal.preprocessing import load_preprocessed
from adni_multimodal.training import text_fingerprint

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--mri',required=True)
    p.add_argument('--clinical-text-file',required=True)
    p.add_argument('--clip-path',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--mamba-backend',choices=['reference','upstream'],default='reference')
    a=p.parse_args();torch.set_num_threads(2)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    meta=saved.get('metadata',{})
    if not isinstance(meta,dict):raise ValueError('Expected metadata from corrected-layout training')
    require_corrected_layout(meta.get('layout'))
    require_corrected_layout(meta.get('config',{}).get('layout',meta['layout']))
    classes=meta['class_names']
    model=MultiModalityADNIModel(len(classes),mamba_backend=a.mamba_backend,clip_path=a.clip_path,slice_chunk_size=4 if a.device=='cpu' else None,regularization_profile=meta['config'].get('regularization_profile')).to(a.device).eval()
    if text_fingerprint(model)!=meta['clip_text_fingerprint']:raise ValueError('Frozen CLIP text weights differ from the training checkpoint')
    model.load_active_state(saved['state_dict']);image,geometry=load_preprocessed(a.mri)
    with torch.inference_mode():prob=model(image[None].to(a.device),[Path(a.clinical_text_file).read_text().strip()]).softmax(-1)[0].cpu().tolist()
    print(json.dumps(dict(classes=classes,probabilities=prob,layout=meta['layout'],geometry=geometry),indent=2))
