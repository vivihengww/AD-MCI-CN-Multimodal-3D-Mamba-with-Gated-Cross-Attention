# Validation of this directory

This is an engineering export, not a fresh real-data replication study.

Completed locally:

- Synthetic forward and backward for binary and three-class models.
  All active CNN, Mamba, clinical projection, gating and classifier branches
  received finite, nonzero gradients. No MRI or CLIP download was needed.
- Sentinel-array checks confirm corrected slicing preserves depth coordinates
  and corrected tokens preserve each spatial cell's channel vector.
- Non-corrected or missing checkpoint-layout metadata is rejected. The legacy
  constructor layout option and legacy checkpoint loader are absent.
- Native/resized affine bookkeeping, native-gradient shape and source-image
  preservation checks on temporary synthetic NIfTI.
- Grouped split creation/checking with repeated synthetic visits, rejection of
  subject leakage, binary metric conventions, macro three-class PR/SN/SP and
  support-weighted F1 with unequal class supports.
- All 40 distributed archived split files: integer-only payload, complete
  disjoint index partitions, subject separation checked against the private
  source manifest, and one outer-test occurrence per scan.
- CPU Mamba reference compared with reviewed local upstream Mamba-1 definitions
  using shared weights and synthetic sequences. Maximum output difference 0;
  maximum input-gradient difference approximately 9.3e-10; parameter-gradient
  difference approximately 3.0e-8. See `backend_validation.json`.
- A historical comparison found all 77 active parameter names/shapes compatible
  with a private model state. This does not establish forward equivalence after
  the layout correction; the corrected release does not load that historical
  checkpoint. No private state was copied into this directory.
- File-content audit for excluded MRI/checkpoint formats, raw subject codes,
  private machine paths and unexpected record-bearing CSV files.


The manuscript-cited upstream preprocessing source is identified in
`UPSTREAM_PREPROCESSING.md`; availability of that code does not verify the exact
historical settings used for the stored volumes.

Not claimed: end-to-end raw-MRI preprocessing equivalence, real-data retraining,
reproduced published accuracy, CUDA/CPU training identity, or anatomical validity
of attribution maps. Source defaults can differ from historical run settings;
read `REPRODUCTION_SCOPE.md` before assigning reported results to this release.
