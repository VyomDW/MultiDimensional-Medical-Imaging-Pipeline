# Research progress — December 20, 2026

## Latest CNN baseline

The [frozen ResNet18 baseline](enhancement_cnn.md) completed all 58 scans on the
same 29 patients and verified identical fold memberships. Patient-held-out AUROC
was 0.562 (approximate 95% interval 0.339–0.770); site-held-out pooled AUROC was
0.571 (0.359–0.776). Paired comparisons give no clear advantage over BrainIAC
crops. This trained a logistic regression head, not the CNN. All 17 tests passed;
no reserved scan or label was used. The 2D natural-image model and different
preprocessing prevent an isolated CNN-versus-transformer conclusion.

## Previous comparison

The [tumor-context comparison](enhancement_crop_comparison.md) used the same
29 patients and verified identical evaluation folds. Crop AUROC was 0.648 for
patient-held-out evaluation and 0.490 for site-held-out evaluation, versus 0.619
and 0.505 whole brain. Paired difference intervals include no change. All 58
scans succeeded; 15 tests passed. This expert-mask-assisted comparison gives no
clear evidence that cropping solves the concept problem. No reserved scans or
labels were used. Recommend reviewing label coverage and representation choices
before expanding classifier experiments or building the LLM agent.

## Previous experiment

The [paired enhancement pilot](enhancement_pilot.md) completed on 29 development
patients (14 positive, 15 negative): patient-grouped AUROC 0.619 (approximate 95%
interval 0.384–0.832), site-held-out pooled AUROC 0.505 (0.274–0.736). All 58
scan inputs succeeded. Patient/source and exact voxel duplicate checks passed;
pretraining overlap and exact series matching remain unresolved. The 51 reserved
patients received duplicate QC only, with no predictions or evaluation. This
representation has not established a reliable enhancement concept.

## Current objective

Define a concept layer that produces named, calibrated radiological findings
sufficient to support glioma, meningioma and metastasis classification. The next
deliverable is a sourced concept inventory, a data-coverage audit, a recommended
extraction approach and open questions. The literature check so far is preliminary.

The options include supervised heads on frozen BrainIAC features, label-free
concept projections, sparse autoencoders and an image-text model such as HLIP.
Each needs trusted evaluation labels. Method selection remains open.

## Completed work

BraTS-GLI training data were inspected for 1,251 case folders with four sequences
and masks. All 257 ReportX clinician-report IDs matched MRI cases. One examination
per patient stem gave 253 selected patients, split into 202 development and 51
reserved patients. These group assignments still require source-level verification
of biological identity and pretraining overlap.

Frozen feature extraction covered 1,012 scan/region inputs with zero failures,
using T1c and FLAIR over whole-brain and context-preserving tumor crops. First-token
and mean-token outputs were cached. Concept probes use report-derived labels.
Thirty necrosis entries received user review of report wording. This review was
stratified by the original label and was not expert image adjudication.

Of 20 definite necrosis labels reviewed, 19 were confirmed and one false negative
was corrected. Of ten unknowns, four became positive, four negative and two stayed
unknown. The definite-label correction arose from negation extending into another
clause. The extraction rule and a regression test were updated.

## Development results

After review, necrosis had 179 eligible development cases, 149 positive and 30
negative. Mean-pooled BrainIAC features with logistic regression achieved pooled
out-of-fold AUROC 0.745 in standard nested CV and 0.688 with sites held out.
The expert-mask baseline achieved 0.702 on the latter comparison.

RBF SVM tuning used the same eligible patients and folds. Mean-pooled features
gave AUROC 0.634 in standard CV and 0.544 with sites held out. First-token SVM
standard CV was 0.685. These exploratory results did not improve on logistic
regression under the tested settings.

Other site-held-out results with logistic regression:

- Cystic component, 177 cases, 11 positive. BrainIAC 0.441, expert mask 0.634.
- Midline shift, 189 cases, 101 positive. BrainIAC 0.644, expert mask 0.852.

The November 17 follow-up records approximate 95% confidence intervals from
whole-site resampling. Those intervals condition on fixed out-of-fold predictions
and exclude training variation. Pooled predictions combine separately fitted
models. The mean within-fold necrosis AUROCs were 0.721 for BrainIAC and 0.801 for
masks, illustrating sensitivity to the aggregation statistic.

## Label–mask audit

All 179 definite-label necrosis cases contained a nonzero label-1 mask compartment,
including all 30 report-negative cases. Presence-based agreement was 83.2%, equal
to positive prevalence, with kappa zero. Label-1 volume alone gave AUROC 0.608
against report-defined necrosis. Definitions and individual disagreements need
adjudication before interpreting probe performance as encoder capability.

## Outstanding work

The first [RadGenome/ReportX coverage audit](radgenome_audit.md) is complete.
The RadGenome tumor subset has 697 examinations (691 identifier stems), including
46 overlapping the current ReportX registry. Nine reserved-case reports were
excluded from concept screening. Three MEN stems span published source splits.
Most appearance targets lack explicit negative wording, so the annotations
cannot become complete training labels automatically. A 36-case blank
ring-enhancement feasibility worksheet was prepared for expert image review;
no new model training or reserved-patient evaluation was performed. Source
hashes, aggregate counts, local availability and limitations are documented.

- Source and define appearance concepts that cover all three tumor types.
- Review candidate concept definitions and extraction accuracy against images.
- Reconcile repeated examinations, source identities and pretraining overlap.
- Obtain MEN/MET MRI and verify registration and mask definitions.
- The [REMBRANDT VASARI audit](vasari_audit.md) found 99 expert ratings for 33
  patients, including explicit present/absent codes and substantial disagreement
  for some concepts. All 33 match public image metadata, but sequence/timepoint
  matching is unresolved and MRI access is controlled. This is a potential small
  concept-checking cohort, not the main CNN training source. The larger TCGA
  follow-up is recorded below.
- The [TCGA-LGG VASARI audit](tcga_vasari_audit.md) found 188 expert-score rows,
  with 63 exact source-patient matches after case normalization. Thirteen
  reserved matches were excluded before label screening. All 50 remaining
  matches have four MRI sequences and matching mask grids; 38 have cached
  BrainIAC features. Those 38 have 20 enhancement-present and 18 enhancement-
  absent scores. Exact annotation-to-examination identity remains unresolved;
  candidate labels are not connected to training. No new model was fitted.
- [Additional examination and FOMO checks](fomo_and_examination_review.md) reconfirmed
  all 50 nonreserved source IDs through the official BraTS 2021 crosswalk.
  Thirty-nine have a matching study date in the VASARI-associated image metadata;
  38 have a single examination record on that date, including 29 development
  patients. Exact series identity remains unverified and TCIA documents lost
  series-to-volume provenance. Public FOMO45K metadata supplies broader image
  coverage but no appearance-concept label columns; gated FOMO50K contents were
  not downloaded. No MRI pixels were downloaded and no model was trained.
- Establish trusted labels and calibration procedures across tumor types/sites.
- Choose a small comparative experiment based on that audit.
- Assemble MEN/MET data and test whether concepts plus measurements support typing.
- Build the LLM examination loop and evaluate evidence faithfulness afterward.

Current evidence comes from glioma data. Cyst and midline labels remain largely
unreviewed. The 51 reserved patients have not been used for model evaluation or
selection. The project no longer treats 0.80 AUROC as a fixed gate. No concept-layer
method, final tumor classifier or LLM agent has yet been validated end to end.
