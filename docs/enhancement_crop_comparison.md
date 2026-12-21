# Tumor-context comparison — December 20, 2026

Expert-mask tumor cropping did not establish a reliable enhancement concept.
Patient-held-out AUROC changed from 0.619 to 0.648; site-held-out pooled AUROC
changed from 0.505 to 0.490. There is no clear evidence of improvement.

## What changed

This is a secondary experiment chosen after inspecting the whole-brain baseline.
The same 29 development patients (14 positive, 15 negative), labels, scan pairs,
patient order, outer/inner fold memberships, scaling, logistic regression C grid,
random seeds and fixed-C site-held-out evaluation were retained. Actual fold
membership and patient/label/site tables were compared after fitting and matched.

Only the image region changed: each precontrast/postcontrast T1 scan was cropped
to the bounding box of all nonzero tumor-mask labels (1, 2, 3), expanded by 5 mm
and clipped to image bounds. The entire context box retains its MRI intensities;
voxels outside the mask are not zeroed. The same extractor resizes to 96 cubed,
normalizes nonzero intensities per image and computes frozen BrainIAC mean-token
features. Paired features still have 1,536 numbers per patient.

The expert segmentation is an oracle localization input. Although only the union
bounding box is used, segmentation can encode enhancement-related information.
This is not an automated system or a demonstration free of annotation assistance.

## Results

- Patient-grouped nested cross-validation: crop AUROC **0.648**, approximate
  95% interval **0.422–0.858**; average precision **0.636**; Brier **0.258**.
- Site-held-out pooled evaluation: crop AUROC **0.490**, approximate interval
  **0.267–0.721**; average precision **0.548**; Brier **0.357**.
- Paired AUROC difference, crop minus whole brain: **+0.029**, approximate 95%
  interval **−0.244 to +0.303**, for patient-grouped evaluation.
- Paired site-held-out AUROC difference: **−0.014**, approximate interval
  **−0.231 to +0.197**.

Intervals bootstrap the same patients for both sets of already-fitted predictions;
they do not refit models or capture all training and model-selection uncertainty.
They are exploratory, especially with only 29 patients across four sites. One site
has only negative labels and its within-site AUROC remains undefined. No patient
was removed for this reason. The same limitations described in the
[whole-brain pilot](enhancement_pilot.md) continue to apply: uncertain exact series
matching, unresolved pretraining overlap and no independent test evaluation.

## Code, inputs and outputs

- `scripts/enhancement_crop_comparison.py`: `prepare` verifies the original sealed
  inputs, checks masks, writes the crop manifest and fixes the secondary protocol.
  `run` verifies baseline fingerprints and extraction settings, reuses the original
  classifier implementation, checks identical memberships and computes paired
  differences. Comments explain the design and limitations.
- `scripts/enhancement_pilot.py`: feature-region selection now reads the protocol;
  the original default remains whole brain. Classifier and splitting logic did
  not change.
- `scripts/extract.py`: unchanged. Inputs are MRI/mask paths and the frozen
  checkpoint. Outputs are locally cached features and extraction provenance.
- `tests/test_enhancement_crop.py`: a synthetic scan checks that the crop uses all
  tumor labels, expands the bounds and retains surrounding MRI intensities.

Private outputs remain under ignored `outputs/enhancement_crop_v1/`: protocol,
cohort, manifest, mask audit, fingerprints, features, fold membership, predictions,
metrics and `comparison.json`. All 58 scans succeeded. All 15 tests passed.
The original whole-brain output files were not overwritten. No reserved images,
labels, features or predictions were read or generated in this comparison; only
the existing registry was read to confirm development membership.

```sh
.venv/bin/python scripts/enhancement_crop_comparison.py prepare
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/extract.py \
  --manifest outputs/enhancement_crop_v1/manifest.csv \
  --checkpoint checkpoints/BrainIAC.ckpt \
  --output outputs/enhancement_crop_v1/features \
  --pooling both --margin-mm 5 --device cpu
OMP_NUM_THREADS=4 .venv/bin/python scripts/enhancement_crop_comparison.py run
```

## Recommended next decision

Stop expanding classifier experiments on this tiny cohort for now. Summarize the
negative comparison for the supervisor and prioritize better verified concept-label
coverage or a distinctly justified representation approach. The data do not isolate
whether limited sample size, label/examination mismatch, encoder representation or
site differences caused the weak result. Do not treat the small patient-level gain
as a solution, and do not feed these probabilities to the LLM as validated evidence.
