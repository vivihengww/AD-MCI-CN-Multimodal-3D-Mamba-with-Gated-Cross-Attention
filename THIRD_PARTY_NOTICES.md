# Third-party dependencies and distribution scope

Core model blocks were supplied in the authors' project and refactored for this
export. No repository-wide open-source license is selected on the authors'
behalf; the authors should choose their code license before public distribution.

This export does not vendor Mamba, PyTorch, MONAI, scikit-learn, Transformers,
CLIP model weights, FSL, MNI templates, Harvard–Oxford atlases or ADNI data. Those
projects/assets retain their own licensing/access terms. The small CPU recurrence
is provided as readable verification code for the real-valued Mamba-1 computation,
not as redistributed upstream source.

- [Upstream Mamba](https://github.com/state-spaces/mamba): Mamba architecture and
  production backend; upstream repository identifies an Apache-2.0 license.
- [MONAI](https://github.com/Project-MONAI/MONAI): medical image transforms.
- [PyTorch](https://pytorch.org/): tensor and neural-network operations.
- [scikit-learn](https://scikit-learn.org/): StratifiedGroupKFold and metrics.
- [Transformers](https://github.com/huggingface/transformers): optional CLIP text loading.

Saved split arrays and one-way filename-order fingerprints identify the archived
cohort ordering without distributing MRI volumes, clinical values, raw filenames
or participant codes. They do not grant access to ADNI and do not replace the
recipient's responsibility to obtain authorized local data.
