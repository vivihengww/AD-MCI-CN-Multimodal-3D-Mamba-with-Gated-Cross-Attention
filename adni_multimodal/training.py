"""New training with saved subject-separated partitions and validation-only selection."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from monai.utils import set_determinism
from monai.data import worker_init_fn
from .model import MultiModalityADNIModel, MODEL_LAYOUT, require_corrected_layout
from .data import read_manifest, MRITDataset
from .splits import load_split, verify_archived_order
from .metrics import classification_metrics


def text_fingerprint(model):
    h = hashlib.sha256()
    for name, value in sorted(model.clip_text_encoder_module.clip_model.state_dict().items()):
        h.update(name.encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, probabilities, sample_ids = [], [], []
    for images, texts, y, ids in loader:
        probabilities.extend(model(images.to(device), list(texts)).softmax(-1).cpu().tolist())
        labels.extend(y.tolist()); sample_ids.extend(ids)
    return labels, probabilities, sample_ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--splits', required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--clip-path', required=True)
    p.add_argument('--allow-download', action='store_true')
    p.add_argument('--mamba-backend', choices=['reference', 'upstream'])
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--num-workers', type=int, default=0)
    a = p.parse_args()
    if not 1 <= a.fold <= 10:
        raise ValueError('Fold must be 1–10')
    cfg = json.loads(Path(a.config).read_text())
    require_corrected_layout(cfg.get('layout', MODEL_LAYOUT))
    cfg['layout'] = MODEL_LAYOUT
    if a.mamba_backend is not None:
        cfg['mamba_backend'] = a.mamba_backend
    classes = cfg['class_names']
    rows = read_manifest(a.manifest, classes)
    splitpath = Path(a.splits) / f'fold{a.fold}_indices.npz'
    order = Path(a.splits) / 'sample_order_sha256.csv'
    if order.exists():
        verify_archived_order(rows, order)
    parts = load_split(splitpath, rows)
    output = Path(a.out)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new empty run directory')
    output.mkdir(parents=True, exist_ok=True)
    seed = int(cfg['seed'])
    set_determinism(seed=seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(a.device)
    model = MultiModalityADNIModel(len(classes), mamba_backend=cfg['mamba_backend'],
                                   clip_path=a.clip_path, allow_download=a.allow_download,
                                   slice_chunk_size=4 if a.device == 'cpu' else None,
                                   regularization_profile=cfg.get('regularization_profile')).to(device)
    fingerprint = text_fingerprint(model)
    train_y = [classes.index(rows[int(i)]['label']) for i in parts['train_idx']]
    counts = np.bincount(train_y, minlength=len(classes))
    if np.any(counts == 0):
        raise ValueError('Every training class must have samples')
    weights = 1. / counts
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler([float(weights[y]) for y in train_y], len(train_y), replacement=True, generator=generator)
    def loader(key, training=False):
        ds = MRITDataset(rows, parts[key], classes, training, cfg['augmentation'])
        return DataLoader(ds, batch_size=cfg['batch_size'], sampler=sampler if training else None,
                          shuffle=False, num_workers=a.num_workers, generator=generator,
                          worker_init_fn=worker_init_fn)
    train, val = loader('train_idx', True), loader('val_idx')
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device), label_smoothing=cfg['label_smoothing'])
    opt = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=.5, patience=5)
    metadata = dict(config=cfg,fold=a.fold,class_names=classes,layout=cfg['layout'],clip_text_fingerprint=fingerprint,
                    split_sha256=hashlib.sha256(splitpath.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
                    preprocessing='ScaleIntensity -> nonzero NormalizeIntensity -> Resize(area, 256x256x128)',
                    num_workers=a.num_workers,torch_version=str(torch.__version__),
                    archived_order_verified=order.exists(),selection='Validation accuracy; latest epoch wins ties; outer test evaluated once after selection')
    (output/'run_config.json').write_text(json.dumps(metadata,indent=2)+'\n')
    best = -1.
    for epoch in range(1, cfg['epochs'] + 1):
        model.train(); losses=[]
        for images, texts, y, _ in train:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device), list(texts)), y.to(device))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); losses.append(float(loss.detach()))
        y, prob, _ = evaluate(model, val, device)
        accuracy = float(np.mean(np.argmax(prob,axis=1)==np.asarray(y)))
        scheduler.step(accuracy)
        if accuracy >= best:
            best = accuracy
            active = {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('clip_text_encoder_module.clip_model.')}
            torch.save(dict(state_dict=active,metadata=metadata,epoch=epoch,val_accuracy=accuracy), output/'best.pt')
        with (output/'training.jsonl').open('a') as f:
            f.write(json.dumps(dict(epoch=epoch,mean_batch_loss=float(np.mean(losses)),validation_accuracy=accuracy))+'\n')
    saved = torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    model.load_active_state(saved['state_dict'])
    y, prob, ids = evaluate(model, loader('test_idx'), device)
    metrics = classification_metrics(y, prob, len(classes))
    (output/'test_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    with (output/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','true','pred']+['prob_'+c for c in classes])
        for identity,label,values in zip(ids,y,prob):w.writerow([identity,classes[label],classes[int(np.argmax(values))],*values])


if __name__ == '__main__':
    main()
