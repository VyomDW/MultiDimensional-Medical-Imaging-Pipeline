# RadGenome and ReportX coverage audit — December 20, 2026

## Decision

RadGenome broadens tumor-type coverage, but the public narratives do not supply
a complete set of positive and negative appearance labels. Do not train a new
CNN by treating unmentioned findings as absent. First establish a reviewable
target and obtain explicit image-grounded labels. This is a coverage audit,
not a model experiment, expert annotation, or final dataset selection.

## Sources and reproducibility

- [RadGenome annotations](https://huggingface.co/datasets/JiayuLei/RadGenome-Brain_MRI/tree/0348ba42fad134da57b50e736ba858a8e73eb086)
  are pinned to commit `0348ba42fad134da57b50e736ba858a8e73eb086`.
- [AutoRG-Brain source documentation](https://github.com/ljy19970415/AutoRG-Brain)
  describes radiologist-authored findings/impressions and the underlying image
  datasets. The annotation repository contains text, not the MRI volumes.
- Current local ReportX development reports, the BraTS historical-ID mapping,
  and the existing development/reserved registry were used as audit inputs.

Run from the repository root:

```sh
.venv/bin/python scripts/audit_radgenome.py --download
.venv/bin/python scripts/audit_radgenome.py
.venv/bin/python -m unittest discover -s tests
```

The downloader uses HTTPS with certificate verification through the system
`curl`. It downloads ten JSON files, records source URLs and SHA-256 hashes in
`data/radgenome/provenance.json`, and never executes downloaded content. The
offline audit verifies those hashes before processing. Optional input/output
paths are listed by `--help`.

## Inventory and overlap

The three tumor cohorts contain 697 examinations and 691 distinct identifier
stems: GLI 230 examinations/228 stems; MEN 230/226; MET 237/237. A stem is only
a provisional patient grouping, not independently verified biological identity.

Each examination has a global report, an impression, and four sequence reports:
T1c, T1n, T2-FLAIR and T2w. There are 2,788 sequence-report entries; these are
not 2,788 independent patients. The source split counts correspond to 161/23/46
train/validation/test GLI examinations, 161/23/46 MEN, and 165/23/49 MET.

Forty-six examinations overlap the current ReportX patient registry: 37 in
development and nine reserved. All nine reserved-case findings are excluded
from concept screening and review-packet generation. The other 651 examinations
are outside that registry; they are not necessarily independent of BraTS or
encoder pretraining. No reserved model evaluation was performed.

Three MEN identifier stems occur across published train/validation/test splits.
No individual examination ID crosses those splits. These are potential
repeated-examination leaks requiring patient-level reconciliation and new
grouped splits. There were no such stem crossings for GLI or MET.

All 230 GLI examinations match four MRI files and a mask under our configured
BraTS-GLI image root. No MEN/MET images match that root. This is not an exhaustive
disk search or an image-quality check; MEN/MET image access and cohort-specific
mask definitions still need verification.

## Candidate concept coverage

The screen considers global and sequence findings together per examination,
excluding impressions because they include diagnoses. After removing reserved
overlap, it covers 221 GLI, 230 MEN and 237 MET examinations. It separately
screens the 202 selected ReportX development clinician reports using the same
rules. These new coverage counts do not replace previously reviewed labels.

Selected RadGenome combined-findings results, in GLI/MEN/MET order:

- Ring enhancement: 114/0/27 candidate-positive examinations; no explicit
  negatives. Another 7/0/1 are uncertain under the screen.
- Ill-defined margins: 178/0/1 candidate positives; no explicit negatives.
- Well-defined margins: 27/29/2 candidate positives; no explicit negatives.
- Homogeneous enhancement: 2/13/2 candidate positives; no explicit negatives.
- Dural tail: six MEN candidate positives, zero explicit negatives; no mentions
  in GLI or MET under these rules.
- CSF cleft: two MEN candidate positives, zero explicit negatives.
- Necrosis: no definite candidate positives or negatives; three uncertain GLI
  reports contain matching wording.
- Hemorrhage: one GLI candidate positive and one uncertain MET report; no
  explicit negatives.
- Cystic component: 0/4/16 candidate positives and 1/0/1 uncertain.
- T2-FLAIR mismatch: no matching phrases.

Thus the absence of a ring-enhancement mention in MEN cannot become a negative
label. Similarly, an ill-defined-margin classifier trained against unmentioned
MEN reports could learn differences between datasets or reporting styles.

ReportX development has more explicit supervision for some targets. The new
screen finds 42 hemorrhage positives/139 negatives/21 uncertain-or-conflicting-
or-unmentioned, versus 31 ring-enhancement positives and no explicit negatives.
These are unreviewed report-wording candidates. Hemorrhage remains an alternative
to investigate, with sequence adequacy and image review needed; no claim is made
that the available standard sequences reliably establish every hemorrhage case.

## What the screen does and does not establish

`coverage-screen-v1` uses explicit phrase patterns, conservative negation and
uncertainty handling, and preserves evidence excerpts. Missing terms remain
unknown. Opposing descriptions are flagged rather than silently resolved.
Phrase coverage can miss synonyms, anatomical scope or wording variants; it
does not have measured extraction precision/recall. A generic edema mention
does not establish the proposed perilesional-edema target. Enhancement in one
component and lack of enhancement in another can be clinically consistent;
the whole-report screen flags them for scope review. A positive phrase does
not establish the exact region or identify which lesion it describes.

## Prepared next step

`outputs/radgenome_audit/ring_enhancement_feasibility_review.csv` contains 36
unlabeled cases, 12 per cohort, with unique stems and no reserved overlap.
For GLI and MET it samples six candidate positives and six unmentioned cases;
for MEN all 12 are unmentioned. Sampling is deterministic (seed 42). This
wording-stratified convenience sample is for development feasibility review,
not a representative performance estimate or a final evaluation set.

Before filling it, agree with an imaging expert on the ring definition and
whether the target is any lesion, a designated lesion, or a particular region.
Compare postcontrast T1 with precontrast T1. Review labels remain blank;
unmentioned cases must be reviewed, not marked absent automatically.

If this pilot supports reliable labels with both classes represented across
tumor types, acquire a larger, grouped cohort and compare BrainIAC with a small
pretrained CNN using the same cases and supervision. Otherwise revise the target
or pursue image-text teacher supervision with independent trusted evaluation.
VASARI spreadsheet inspection remains a separate outstanding source audit.

## Local outputs and publishing

- `summary.json`: inventory, overlap and limitations.
- `coverage.csv`: aggregate wording counts per source/cohort/concept.
- `cohort_inventory.csv`: global and sequence-report coverage and split checks.
- `case_inventory.csv`: patient-level overlap and local file availability.
- `evidence_candidates.csv`: unreviewed statuses and report excerpts.
- `ring_enhancement_feasibility_review.csv`: blank image-review worksheet.

Raw annotations and all outputs stay under ignored `data/` and `outputs/`.
Only the reusable script, synthetic tests and aggregate documentation belong
in the public repository. Tests cover unknown/negative semantics, conflicting
wording, reserved cases under historical aliases, stem grouping across splits,
exclusion of impressions, review selection and source checksum changes.
