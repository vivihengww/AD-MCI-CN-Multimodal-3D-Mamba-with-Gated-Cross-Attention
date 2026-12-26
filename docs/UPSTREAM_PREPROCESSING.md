# Manuscript-cited preprocessing source

The manuscript's Section 3.1, page 8, footnote 3 identifies
[rootstrap/MRI-classifier](https://github.com/rootstrap/MRI-classifier) as the
preprocessing basis. The repository was inspected on 2026-12-21. The historical
commit actually used for the archived study is not yet established; the links
below describe the available source, not a verified historical run.

| Stage | Available upstream implementation |
|---|---|
| Registration | [register.py](https://github.com/rootstrap/MRI-classifier/blob/main/preprocessing/register.py): FSL reorientation, 12-DOF FLIRT, MNI reference, correlation-ratio cost and spline interpolation |
| Skull stripping | [skull_strip.py](https://github.com/rootstrap/MRI-classifier/blob/main/preprocessing/skull_strip.py): FSL BET with robust estimation; the processing wrapper's default fractional threshold is 0.4 and gradient is 0 |
| Bias-field correction | [bias_correct.py](https://github.com/rootstrap/MRI-classifier/blob/main/preprocessing/bias_correct.py): Nipype interface to ANTs N4; dimension 3, iterations [100,100,60,40], shrink factor 3, convergence 1e-4 and B-spline fitting distance 300 |

These are upstream settings, not evidence that every archived volume was
generated with precisely those values. The local registration script agrees
with the upstream registration command, but the other historical local scripts,
tool versions and per-scan logs have not been recovered in this export.

The pipeline's final folder is called ADNIDenoise, although the named final step
is N4 bias-field correction. Do not infer an additional denoising algorithm from
the directory name. Our subsequent model-input normalization and resizing are
separate from these external image-preparation stages.

This export links to the external code rather than claiming that preprocessing
was originally developed as part of the proposed Mamba/gated-attention model.
Upstream files, templates and binaries are not redistributed here. Before a
raw-data replication claim, identify the historical revision and local settings,
and verify anatomical quality and output correspondence on the actual cohort.
