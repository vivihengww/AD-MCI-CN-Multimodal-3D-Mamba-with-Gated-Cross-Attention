# Implementation and scope

Its convolutional,Mamba-block, gating, CMLP and classifier definitions derive 
from the audited full MRI–clinical model source, with explicit corrections to 
slice extractionand pooled image tokens. Machine-specific paths are removed. 
The CPU reference backend and random text embeddings permit dataset-free checks.


1. Slice extraction uses `permute(0,4,1,2,3)` before reshaping B,C,H,W,D,
   preserving the voxel coordinates of each final-axis plane.
2. Pooled tokens use `pooled.flatten(2).transpose(1,2)`, retaining each grid
   cell's channel vector. These feature-grid cells are not atlas ROIs.
3. There is no selectable legacy layout or loader for legacy checkpoints.
   Training accepts only corrected-layout configurations; file-based inference
   requires corrected-layout checkpoint metadata before loading model weights.
4. Subject IDs are required for split checks. Train/validation/test indices
   must be disjoint and subject-separated, with exact saved filename-order
   fingerprints verified before using the original cohort indices.
5. Validation-only checkpoint selection is separated from final test evaluation.
6. Three-class F1 is support-weighted; PR/SN/SP are macro averages.
7. Normalization order and Resize(mode=area) are explicit. Native and resized
   affine metadata remain distinct. Input-space attribution differentiates
   through resizing rather than attaching the native affine to a resized map.
8. New runs save the fixed corrected layout, clinical input configuration,
   frozen-text fingerprint and split fingerprints. The input serializer uses
   explicit `N/A` for new missing values.