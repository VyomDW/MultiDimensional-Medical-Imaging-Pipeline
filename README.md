# MultiDimensional Medical Imaging Pipeline

Research on interpretable, agentic prediction from multi-sequence brain MRI.
The current focus is the concept layer, which translates frozen BrainIAC features
into named radiological findings that a future LLM agent can query and cite.
The target task is glioma, meningioma and metastasis classification.

## Architecture and status

```mermaid
flowchart TD
    MRI[Multi-sequence MRI and tumor masks] --> E[Frozen BrainIAC: regional features]
    E --> C[Concept layer: named findings and probabilities]
    MRI --> M[Measurement tools: volumes, counts and location]
    C --> A[Planned LLM examination agent]
    M --> A
    A --> O[Tumor prediction and evidence record]
    O --> V[Prediction, concept and evidence-faithfulness evaluation]
```

Feature extraction and exploratory concept probes have been implemented. Current
experiments use glioma cases. The concept vocabulary, supervision sources and
extraction method are being reconsidered. The agent is future work.

Latest: [frozen CNN baseline](docs/enhancement_cnn.md): ResNet18 features plus
logistic regression reached AUROC 0.562 patient-held-out and 0.571 site-held-out.
No clear advantage over BrainIAC was established.

Previous: [tumor-crop comparison](docs/enhancement_crop_comparison.md): patient-held-out
AUROC 0.648 versus 0.619 whole brain; site-held-out 0.490 versus 0.505. No clear
improvement on the same 29 development patients.

Previous: [paired enhancement pilot and leakage checks](docs/enhancement_pilot.md).
Patient-grouped AUROC 0.619; site-held-out pooled AUROC 0.505 on 29 development
patients. The concept is not validated for the LLM.

## Code guide

- `scripts/enhancement_cnn.py` extracts frozen ImageNet ResNet18 features from
  five tumor slices per sequence and evaluates the same development folds.
- `scripts/enhancement_crop_comparison.py` runs a commented, secondary expert-mask
  crop comparison with identical patients and folds to the whole-brain pilot.
- `scripts/enhancement_pilot.py` prepares the 29-patient paired T1 enhancement
  experiment, checks leakage risks and runs development-only grouped evaluations.
- `scripts/extract.py` takes a scan manifest, registered/skull-stripped NIfTI scans,
  masks and the pretrained BrainIAC checkpoint. It caches 768-dimensional features
  and writes feature rows, provenance and failures under the chosen output folder.
- `scripts/prepare_phase1.py` reads ReportX clinician reports and MRI case folders.
  It produces one-exam-per-patient manifests, candidate concept labels with source
  excerpts, and development/reserved assignments. Unknown findings stay unknown.
- `scripts/probe.py` provides a generic train/validation/test logistic probe and a
  split utility. Outputs include metrics, predictions and a fitted probe.
- `scripts/development_cv.py` evaluates logistic regression or an RBF SVM with nested
  cross-validation. `--site-heldout` groups inner and outer splits by site. It saves
  out-of-fold predictions, selected hyperparameters and metrics.
- `scripts/audit_report_masks.py` compares report-defined necrosis with label-1
  mask volume and records disagreement cases and review counts.
- `scripts/audit_radgenome.py` downloads pinned public tumor-report annotations,
  screens candidate concept wording, checks overlap with our reserved registry,
  and prepares an unlabeled development review packet. See
  [the audit and limitations](docs/radgenome_audit.md).
- `scripts/audit_vasari.py` audits the public REMBRANDT radiologist spreadsheet,
  preserves individual reader scores, checks patient-level votes and MRI metadata
  matches, and distinguishes absent findings from not-applicable scores. See
  [the VASARI findings and access limitations](docs/vasari_audit.md).
- `scripts/audit_tcga_vasari.py` checks the larger public TCGA-LGG VASARI release,
  matches source patient IDs to existing BraTS cases, excludes reserved cases,
  and checks MRI headers and feature-cache coverage. See
  [the TCGA label audit and remaining scan-matching caveat](docs/tcga_vasari_audit.md).
- `scripts/audit_fomo_metadata.py` reviews the public FOMO45K metadata subset
  linked from FOMO50K and checks official examination-date evidence for our
  nonreserved TCGA candidates. See [the data assessment](docs/fomo_and_examination_review.md).
- `scripts/summarize_siteheldout.py` calculates approximate confidence intervals by
  resampling entire sites of saved out-of-fold predictions.
- `scripts/phase1_artifacts.py` produces a development-only label-review sample and
  a preliminary scientific figure for the original experiment.
- `tests/` checks probe behavior, report negation/uncertainty handling and site isolation.
- `templates/` contains empty input CSV headers. `docs/progress.md` records research status.

## Setup

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
git clone https://github.com/AIM-KannLab/BrainIAC.git vendor/BrainIAC
git -C vendor/BrainIAC checkout ba60f45bed832ee0e5683c678caeaeefe2072f0d
```

Obtain BraTS-GLI-2023, ReportX and the pretrained BrainIAC checkpoint through their
providers. Put MRI/reports under `data/` and the checkpoint at `checkpoints/BrainIAC.ckpt`.
See [UPSTREAM.md](UPSTREAM.md) for upstream provenance. MONAI 1.3.2 is pinned for
checkpoint compatibility. CPU extraction has been checked. The complete upstream
preprocessing pipeline has not been reproduced in this project.

- [BraTS access](https://www.synapse.org/Synapse:syn51514105)
- [ReportX](https://ditto.ing.unimore.it/reportx/)
- [BrainIAC source and checkpoint link](https://github.com/AIM-KannLab/BrainIAC)

## Inputs and execution

Scan manifests identify patient, sequence, region, image path, mask path and the
cohort-specific mask-label values to include. Input scans must already be
registered and skull-stripped. Image and mask grids must match. Region crops use
5 mm context. Verify mask meanings for each dataset and release.

```sh
.venv/bin/python scripts/prepare_phase1.py --output data/phase1_v4
.venv/bin/python scripts/extract.py --manifest data/phase1_v4/scans.csv --checkpoint checkpoints/BrainIAC.ckpt --output outputs/features_v4 --pooling both
.venv/bin/python -m unittest discover -s tests
```

The development runner accepts `--prepared`, `--features`, `--concept`, `--classifier`
and `--output`. Its defaults refer to historical local run directories. Example,
assuming a prepared label set has already been reviewed and versioned locally:

```sh
.venv/bin/python scripts/development_cv.py --prepared data/phase1_necrosis_reviewed --features outputs/phase1_v1_features/features.csv --concept necrosis --site-heldout --output outputs/necrosis_lr_new
.venv/bin/python scripts/development_cv.py --prepared data/phase1_necrosis_reviewed --features outputs/phase1_v1_features/features.csv --concept necrosis --site-heldout --classifier rbf_svm --output outputs/necrosis_svm_new
```

The reviewed local dataset was assembled from 30 user-reviewed necrosis entries.
That merge is not yet exposed as a reusable command. Review/source files and the
prepared dataset are excluded from Git. Audit and figure scripts currently use
fixed historical paths, which should be adjusted for a new run. The generic probe
utility uses 60/20/20 splits, while the exploratory preparation uses 80/20
development/reserved assignments and nested CV within development.

The upstream feature method returns the first spatial token despite a CLS comment.
`--pooling both` caches that result and the mean of all 216 spatial tokens. The
mean is an experimental alternative. Neither method fine-tunes BrainIAC.

## Results and current direction

See [current progress](docs/progress.md) for reviewed-label experiments, site-held-out
comparisons, uncertainty limitations and the current concept/data audit goal.
Detailed patient-level audit files and review records remain in the local workspace.

MRI files, masks, source reports, checkpoint weights, patient-level outputs and
reviewer worksheets are stored locally and excluded from version control.
