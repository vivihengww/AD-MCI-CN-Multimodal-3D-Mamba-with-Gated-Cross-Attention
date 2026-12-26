# MRI–clinical Mamba with gated cross-attention

Dataset-free code release for the proposed architecture. It includes the
model, subject-separated train/validation/test splits for four tasks, verified
model-input preprocessing, training/inference entry points and synthetic checks.
No MRI volumes, clinical records, participant identifiers, checkpoints, access
tokens or pretrained CLIP weights are included.

## Implementation and relation to reported results

MRI plane extraction explicitly
permutes the depth axis before reshaping, and pooled tokens retain each spatial
cell's channel vector. There is no alternate layout option or legacy checkpoint
loader. 

Eight image tokens represent pooled feature-grid cells, not eight atlas regions.
The 65 atlas ROIs used for interpretability are a separate post-hoc analysis,
not the model's token definitions. Correct tensor indexing alone does not
establish anatomical validity of learned features.

## Run without any dataset or pretrained weights

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[text,test]"
python scripts/smoke.py --num-classes 3
python scripts/smoke.py --num-classes 2
python -m unittest discover -s tests -v
```

The smoke command creates a small random MRI tensor and a random 512-dimensional
text embedding in memory. It checks two- or three-class output and finite
gradients through the CNN, Mamba, clinical projection, gate and classifier. It
does not download anything, simulate a clinical result or estimate accuracy.
Production input size is `B × 1 × 256 × 256 × 128`; the smoke input is smaller.

The included `reference` Mamba backend is an unfused PyTorch Mamba-1 recurrence
for CPU verification. For real training, install a compatible upstream
[Mamba](https://github.com/state-spaces/mamba) CUDA environment and choose
`--mamba-backend upstream`. CPU execution at production size is slow and
memory-intensive; the two backends should be checked in the target environment.

## Architecture

2D CNN (1→64→64) → 3D CNN (64→128→256→512→512, GroupNorm) → Mamba-1 block
(`d_state=8`, `d_conv=4`, `expand=2`) → 2×2×2 pooling and 512-dimensional image
tokens + CLS → gated cross-attention with one projected CLIP clinical-text token
→ residual CMLP refinement → token mean pooling → two- or three-class head.

The CMLP's convolutions operate on a token sequence; this is not a voxelwise
anatomical convolution. Gating, dropout and normalization match the audited full
model. A trained baseline is not bundled as though it were the same architecture
with two switches disabled.

The inspected binary full-model source uses token/classifier dropout 0.2 and no
Mamba-block Dropout3d; the three-class source uses 0.4 and 0.1 respectively.
`regularization_profile` preserves this task-specific difference in the model.

## Use your own authorized local data

Prepare an ordered private JSON manifest using
[`docs/manifest.schema.json`](docs/manifest.schema.json). Required fields are
`sample_id`, `subject_id`, `image_path`, `label`, `clinical_sentence`.
Paths can be relative to the manifest. Use the subject identifier for grouping;
sample/scan identifiers must not substitute for subject identifiers.

Archived clinical input comprises ten fields: Age, Gender, CDRSB, mPACC digit,
TrailsB, FAQ, ADAS13, LDEL, MMSE and RAVLT Immediate. Supply the exact original
sentence template when preparing comparable new runs. The serializer uses explicit
`N/A` for new missing values; it does not silently rewrite supplied sentences.
The cognitive/functional assessments overlap the clinical reference categories;
this task is multimodal classification of ADNI clinical diagnostic categories,
not demonstrated independent imaging-based diagnosis.

Obtain CLIP text weights separately and pass their local directory. Downloads
are disabled by default. The text encoder is frozen; the 512→512 projection is
trainable. Do not reuse a text embedding from a different frozen text checkpoint.

## Saved splits and row alignment

| Task | Class index order | Scans | Subjects |
|---|---|---:|---:|
| CN_AD | CN, AD | 1,759 | 764 |
| CN_MCI | CN, MCI | 2,873 | 1,085 |
| MCI_AD | MCI, AD | 1,968 | 733 |
| CN_MCI_AD | CN, MCI, AD | 3,300 | 1,291 |

`splits/<task>/` contains the original ten integer-index `.npz` files. Every
fold has subject-separated train/validation/test partitions, and each scan is
in exactly one outer test fold. The accompanying ordering table contains only
SHA-256 fingerprints of original MRI basenames, not raw filenames or records.
These are dataset-specific membership metadata; they are not new splits for an
arbitrary cohort.

For the same locally held ADNI cohort, align your private manifest before use:

```bash
python scripts/align_private_manifest.py --manifest private/manifest.json \
  --order splits/CN_MCI_AD/sample_order_sha256.csv --out private/ordered.json
python scripts/verify_splits.py --manifest private/ordered.json \
  --splits splits/CN_MCI_AD --archived-order splits/CN_MCI_AD/sample_order_sha256.csv
```

For a different cohort, generate new splits without reusing archived indices:

```bash
python scripts/make_splits.py --manifest private/manifest.json \
  --classes CN MCI AD --out private/new_splits --seed 42
```

This uses ten-fold outer StratifiedGroupKFold and the first ten-fold inner split
for validation. Saved arrays, rather than regenerated arrays under another
scikit-learn version, are authoritative for the archived cohort.

## Training and inference

```bash
python -m adni_multimodal.training --config configs/CN_MCI_AD_source_defaults.json \
  --manifest private/ordered.json --splits splits/CN_MCI_AD --fold 1 \
  --clip-path private/clip-vit-base-patch32 --mamba-backend upstream \
  --device cuda --out outputs/corrected_fold1

python scripts/infer.py --checkpoint outputs/corrected_fold1/best.pt \
  --mri private/preprocessed_scan.nii.gz --clinical-text-file private/sentence.txt \
  --clip-path private/clip-vit-base-patch32 --device cpu
```

Repeat folds 1–10 for a full evaluation. Checkpoint selection uses validation
accuracy only; the held-out test fold is evaluated once after selection.
Source-default JSON files use inspected hyperparameters as starting points for
new corrected-layout training, not a guarantee of historical run identity or
published numerical results. Configurations specifying another layout are
rejected. Full real-data retraining and cross-platform training equivalence have
not been validated by this export.

Three-class precision, sensitivity and specificity are macro-averaged; F1 is
support-weighted. Binary positive class is index 1. Aggregate fold results with
sample SD (`ddof=1`), retaining per-fold values and repeated-visit dependence.

## Preprocessing and interpretation

Read [`docs/PREPROCESSING.md`](docs/PREPROCESSING.md) and
[`docs/REPRODUCTION_SCOPE.md`](docs/REPRODUCTION_SCOPE.md) before using raw MRI.
The verified entry point expects already preprocessed NIfTI, not arbitrary raw
scanner data. The surviving registration stage is provided safely. The manuscript-cited
[rootstrap/MRI-classifier](https://github.com/rootstrap/MRI-classifier) also provides
skull-stripping and N4 code, now documented in `docs/UPSTREAM_PREPROCESSING.md`.
Its exact historical revision and local settings remain unverified for the archived volumes.

Resized arrays retain their own affine metadata; do not save a resized heatmap
with the original affine. `adni_multimodal.attribution` differentiates through
resizing to return input-space IG on the native preprocessed grid. It does not
assume that post-Mamba feature indices directly identify anatomical coordinates. Attribution convergence,
brain masking, atlas correspondence, randomization and regional perturbation
checks address different questions. Neither a larger cohort nor attractive maps
alone establishes AD-specific anatomy.

See [`docs/VALIDATION.md`](docs/VALIDATION.md) for export checks and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for dependencies and licensing
scope. This directory has not been published or pushed to GitHub.
