# Frozen CNN baseline — December 20, 2026

A frozen 2D ResNet18 CNN did not establish a reliable enhancement concept on the
29-patient development cohort. Patient-held-out AUROC was 0.562 and site-held-out
pooled AUROC was 0.571. Uncertainty includes chance-level ranking.

## What was tested

This is a secondary experiment following the whole-brain and tumor-crop BrainIAC
results. It replaces the representation with ImageNet1K-pretrained ResNet18,
keeping all 29 patients (14 positive, 15 negative), their order, concept labels,
inner/outer memberships, classifier family, C grid and random seeds unchanged.
Actual patient tables and saved memberships were checked and matched.

The CNN is frozen: it is not trained or fine-tuned on these patients. A logistic
regression enhancement head is trained on its outputs. This experiment does not
answer whether an end-to-end trained or MRI-pretrained CNN would perform better.

For each precontrast/postcontrast T1 scan:

1. Reorient MRI and expert segmentation to canonical axes and verify geometry.
2. Use the union of tumor labels 1, 2 and 3 for a bounding box plus 5 mm context.
3. Choose five fixed axial positions at 10%, 30%, 50%, 70%, 90% of tumor z extent.
4. Rescale intensities using that volume's nonzero 1st/99th percentiles, clipping
   to 0..1; resize each plane to 224 square with bilinear antialiased interpolation.
5. Repeat grayscale across three channels and apply fixed ImageNet mean/std.
6. Average the five 512-dimensional CNN outputs; concatenate the two sequences
   into 1,024 numbers per patient. Slice features never become independent patients.

The official checkpoint is documented by
[PyTorch ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
It was downloaded from
[PyTorch's checkpoint host](https://download.pytorch.org/models/resnet18-f37072fd.pth).
SHA256: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
The matching MONAI 1.3.2 2D ResNet18 configuration loaded all checkpoint keys
strictly, then its 1,000-class head was replaced by identity. Evaluation mode and
disabled gradients prevent parameter or BatchNorm-statistic fitting. No new package
was installed. The checkpoint remains local and ignored.

This uses MRI-adapted resizing/intensity handling, not the exact standard ImageNet
256-resize/224-center-crop transform. Spatial resolution, dimension, slice sampling
and preprocessing differ from BrainIAC; differences cannot be attributed solely
to CNN versus transformer architecture. ImageNet is a natural-image source, not
MRI training; we have not performed an exhaustive pretraining-data identity audit.

## Results

- Patient-grouped nested CV: AUROC **0.562**, approximate bootstrap 95% interval
  **0.339–0.770**; average precision **0.541**; Brier score **0.284**.
- Site-held-out pooled evaluation: AUROC **0.571**, approximate interval
  **0.359–0.776**; average precision **0.524**; Brier score **0.277**.
- CNN minus BrainIAC crop, patient-grouped AUROC: **−0.086**, paired approximate
  interval **−0.418 to +0.253**.
- CNN minus BrainIAC crop, site-held-out pooled AUROC: **+0.081**, paired approximate
  interval **−0.216 to +0.376**.

For reference BrainIAC whole-brain AUROCs were 0.619 and 0.505; BrainIAC crop
AUROCs were 0.648 and 0.490. No clear CNN advantage is established. Brier scores
are worse than the constant-0.5 reference of 0.25; these are not calibrated tools.

Bootstrap intervals resample fixed out-of-fold patient predictions without
retraining and omit some training/model-selection uncertainty. The paired
comparison resamples the same patients for both methods. Results are exploratory
and there have been multiple development experiments, not a confirmatory test.
The four-patient all-negative site stays included in pooled results and has no
within-site AUROC.

## Controls, code and limitations

No reserved scans, labels or predictions were read or generated. The patient
registry was read only to verify development membership. Earlier duplicate checks
are inherited; exact series verification and hidden aliases remain unresolved.
Expert masks assist localization and may encode concept-related information, even
though subtype codes are unioned and never fed directly to the classifier. The
small cohort and natural-image-to-MRI domain mismatch limit interpretation.

- `scripts/enhancement_cnn.py`: commented preprocessing, strictly verified weight
  loading, frozen feature extraction, reuse of the original development evaluation,
  split equality checks and paired comparison.
- `scripts/enhancement_pilot.py`: now accepts the protocol's feature width, pooling
  and extractor path; defaults preserve the existing BrainIAC protocol. Scaling,
  splitting and classifier fitting are unchanged.
- `tests/test_enhancement_cnn.py`: checks finite float32 slice inputs and shape,
  invariance to tumor subtype codes with the same tumor union, and rejection of
  empty masks. The full 17-test suite passed; all 58 scans succeeded.

Inputs are the sealed development crop manifest, MRI/mask files and downloaded
weights. Private outputs are under ignored `outputs/enhancement_cnn_v1/`, including
protocol, provenance, source hashes, cached features, patient predictions, fold
membership, results and paired comparison. Existing BrainIAC outputs are preserved.

```sh
curl -L --fail --output checkpoints/resnet18-f37072fd.pth \
  https://download.pytorch.org/models/resnet18-f37072fd.pth
OMP_NUM_THREADS=4 .venv/bin/python scripts/enhancement_cnn.py extract
OMP_NUM_THREADS=4 .venv/bin/python scripts/enhancement_cnn.py run
```

## Interpretation

This baseline supplies no reason to choose a CNN over BrainIAC yet, and no reason
to supply these probabilities to the LLM as validated evidence. Avoid searching
many architectures for a lucky development score. Prioritize better verified
concept-label coverage and a reviewed next protocol; a separately justified
fine-tuning experiment would need training restricted to each development fold.
