# Enhancement pilot — December 20, 2026

The paired whole-brain BrainIAC probe did not establish a reliable enhancement
concept. This is an exploratory development experiment, not a final test.

## Cohort and fixed protocol

29 existing development patients: 14 enhancement-positive, 15 negative.
Expert VASARI F4 labels: 1 absent, 2/3 present. Patient identity and examination date
are corroborated with one matching study identifier. Exact original DICOM series
remain unverified; labels must not be described as fully examination-verified.

Each patient contributes precontrast T1 and postcontrast T1 MRI. The unchanged
`scripts/extract.py` resizes each whole brain to 96 cubed and normalizes nonzero
voxels within that image. Frozen BrainIAC produces 768 mean-token features per
scan. Concatenating the pair gives 1,536 inputs to logistic regression. No masks,
reports, site identifiers or diagnosis labels enter that classifier.

Primary evaluation uses five outer patient-grouped folds and three inner
patient-grouped folds. Standardization is inside the fitted pipeline. Inner folds
select C from 0.001, 0.01, 0.1, 1.0. Separate site-held-out sensitivity analysis
uses fixed C=0.01, selected before seeing results, with four outer sites. Its
results therefore differ in both split scheme and tuning procedure.

## Results

- Patient-grouped nested cross-validation AUROC: **0.619**, approximate bootstrap
  95% interval **0.384–0.832**; average precision **0.555**; Brier score **0.305**.
- Site-held-out pooled AUROC: **0.505**, approximate interval **0.274–0.736**;
  average precision **0.567**; Brier score **0.342**.
- Constant probability 0.5 has Brier score 0.25, so these fitted probabilities
  performed worse on this squared-error measure. They are not calibrated tools.
- Site sample sizes are 3, 15, 4 and 7. The four-patient site has only negatives;
  its AUROC is undefined and those patients remain in pooled evaluation.

AUROC 0.5 represents chance ranking and 1.0 perfect ranking. Brier score is mean
squared probability error; lower is better. Intervals resample fixed out-of-fold
predictions, do not refit models, and do not capture all model-selection or shared
training-set uncertainty. Tiny per-site intervals can be misleading (including a
degenerate 1.0–1.0 interval for three correctly ordered patients).

## Leakage checks and limits

- All 29 cases belong to the development registry; no duplicate patient stems or
  TCGA source IDs. None overlap reserved stems or available reserved source IDs.
- Decoded voxel checks covered 160 arrays: two sequences for 29 development and
  51 reserved patients. No identical arrays involving selected patients occurred.
  Reserved images were used solely for duplicate QC, with no label evaluation,
  feature extraction, predictions or tuning.
- Outer and inner patient groups are checked for disjointness and both classes.
- Scaling is fitted inside each fold; no global PCA or supervised selection.
- All 58 scan inputs succeeded; no patients were silently discarded.
- BrainIAC pretraining patient overlap is unresolved. Its supplement Table 4 does
  not list BraTS/TCGA explicitly but includes QIN-GBM and RIDER; dataset names alone
  cannot rule out individual overlap. Hidden aliases and near-duplicates are also
  not excluded by exact checks. There is no claim of zero leakage.

## Code and reproduction

`scripts/enhancement_pilot.py prepare` selects the cohort, checks aliases and exact
voxel duplicates, and writes the protocol, hashes and scan manifest.
`scripts/enhancement_pilot.py run` verifies prepared hashes, loads paired features,
trains development folds and saves predictions, fold membership and results.
`tests/test_enhancement_pilot.py` checks patient grouping, train-only scaling and
undefined AUROC on a single-class site. The full 14-test suite passed.

```sh
.venv/bin/python scripts/enhancement_pilot.py prepare
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/extract.py \
  --manifest outputs/enhancement_pilot_v1/manifest.csv \
  --checkpoint checkpoints/BrainIAC.ckpt \
  --output outputs/enhancement_pilot_v1/features --pooling both --device cpu
.venv/bin/python scripts/enhancement_pilot.py run
```

Patient-level outputs remain ignored under `outputs/enhancement_pilot_v1/`.
The protocol was fixed before fitting. Existing feature caches were unchanged.

## Next decision

Do not attach these probabilities to the LLM as reliable evidence. A bounded,
explicitly secondary tumor-context representation comparison is reasonable: whole
brain resizing could lose focal detail, but that is a hypothesis, not a finding.
An expert-mask crop would be an oracle localization experiment and would require
an automated localization route before any deployable claim. Keep the same 29
patients for development and the 51 reserved patients out of model evaluation.
