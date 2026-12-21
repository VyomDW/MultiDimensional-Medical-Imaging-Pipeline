# REMBRANDT VASARI audit — December 20, 2026

## Decision

This resource supplies genuine expert presence/absence ratings for several MRI
findings. It can support a small concept feasibility or validation study after
image access, annotation-to-examination matching and identity checks. It is not
large enough to be our main CNN training source, and does not supply a reliable
binary ring-enhancement label. No new model was trained.

## Actual annotation inventory

The public `MRI_data` sheet contains 99 reader records for 33 patients, with
three distinct neuroradiologist records per patient and 30 feature columns.
The 130 subjects advertised for the imaging collection are not 130 VASARI-
annotated patients. Repeated ratings must never be treated as independent
patients in training or evaluation.

The original spreadsheet remains unchanged under `data/vasari_rembrandt/`.
F4/F7/F8/F12/F13/F16/F18/F19 are interpreted using the collection's
`VASARI_MR_featurekey4.pdf`, which identifies its definition version as
Rev 9 / October 30, 2008. Different VASARI releases must not be merged by field
number without checking definitions.

## Presence and absence counts

The following are patient counts after our proposed binary collapse and a
two-of-three vote. Positive and negative each require two explicit valid votes.
The release contains reader scores; these votes are our analysis, not a
separately released expert-adjudicated truth set.

- Enhancement present (F4): 25 positive, eight negative, zero unknown.
- Necrosis present (F7): 20 positive, five negative, eight unknown.
- Cyst present (F8): three positive, 30 negative, zero unknown.
- Poorly defined enhancing margin (F12): two positive, 21 negative, ten unknown.
- Irregular nonenhancing margin (F13): eight positive, 20 negative, five unknown.
- Hemorrhage present (F16): 12 positive, 21 negative, zero unknown.
- Pial invasion (F18, enhancement along the brain's surface membrane): 11
  positive, 22 negative, zero unknown.
- Ependymal invasion (F19, involvement of the lining of brain fluid spaces):
  21 positive, 12 negative, zero unknown.

Agreement matters. Requiring all three readers to give the same binary answer
leaves 23 positive/five negative enhancement cases; three positive/14 negative
hemorrhage cases; one positive/14 negative irregular-margin cases; and 14
positive/nine negative ependymal-invasion cases. Other patients remain unknown
under this stricter rule. This shows that expert origin alone does not make
every target unambiguous. All figures above are descriptive counts, not model
performance estimates or representative prevalence estimates.

Code 1 means different things in different fields: no hemorrhage in F16, no cyst
in F8, but not applicable in F7 and F12. N/A, missing and indeterminate values
remain unknown. Necrosis code 2 means zero percent; codes 3–8 mean a positive
proportion. F4 code 1 means no enhancement, while codes 2/3 represent mild/marked
enhancement. These collapses are specified in code and must be fixed before
model selection.

Do not infer ring enhancement from F11. Its description discusses rim thickness,
but code 4 is labeled thick/solid, so it does not isolate a clean ring-present
class. F26–F28 concern postoperative resection and are excluded from candidate
preoperative concepts. The image-level ratings also do not identify the precise
region/lesion needed for the eventual local tool interface.

## Matching images and access

All 33 annotation subject IDs match both the current public download manifest
and the historical MRI metadata after changing underscores to hyphens. Those
subjects account for 595 metadata series rows. The full manifest has 1,483
series rows across 130 patients.

For those 595 rows, Series Description, Protocol Name and Study Description are
all blank. This public metadata cannot confirm T1/T1c/T2/FLAIR availability or
which examination was scored. Matching a subject ID is not enough to attach
labels to a particular preoperative scan. The guide includes postoperative
features, making scan/timepoint reconciliation especially important.

The current collection page places images under NIH controlled access. TCIA's
policy routes requests through dbGaP for `phs004225`, with approval and
authenticated downloads through NCI General Commons. It specifies an eligible
senior investigator as the requestor; trainees can participate under an approved
project. No agreement was accepted, access request submitted, or controlled MRI
downloaded by this audit. The public annotation and metadata downloads do not
grant access to the images.

## Existing-data overlap

No annotation subject ID exactly matches a normalized value in our local BraTS
mapping, and no mapping cohort row explicitly names REMBRANDT. This does not
prove absence of patient overlap: hidden source identifiers, repeated
examinations and encoder pretraining membership remain unresolved. No overlap-
independence claim should be made, and the 51 reserved patients were not used
for model evaluation or tuning.

## Recommended next source check

Enhancement presence is a straightforward candidate for a small sanity check:
it has both classes and stronger reader agreement than several appearance
targets here. It would not establish three-tumor typing or validate the complete
local concept interface. Avoid training a CNN from scratch on 33 patients.

Next inspect larger TCGA VASARI expert-score releases and their exact source-
patient mappings to any MRI we already have authorized access to. The official
project describes additional scored cohorts, but its old score-download entries
are not linked on the currently rendered page; their availability and exact
contents have not been verified. This is a next lead, not a dataset already
assembled. If no usable larger release is obtainable, report-based or image-text
supervision still needs an independently checked evaluation set.

## Reproduction and local outputs

```sh
.venv/bin/python scripts/audit_vasari.py --download
.venv/bin/python scripts/audit_vasari.py
.venv/bin/python -m unittest discover -s tests
```

The downloader records URLs and SHA-256 hashes. The offline audit requires the
four inspected source hashes before interpreting codes. `xlrd==2.0.1` reads the
legacy Excel file; `openpyxl` reads the public XLSX metadata. The workbook is
read only and never rewritten. Outputs under ignored `outputs/vasari_audit/`:

- `reader_labels.csv`: per-reader original codes and proposed binary labels.
- `patient_votes.csv`: patient-level votes and subject-metadata matches.
- `coverage.csv`: counts under majority and unanimous policies.
- `raw_code_counts.csv`: original field code distributions, including fields not
  used as targets.
- `summary.json`: inventory, access/matching limitations and aggregate counts.

Synthetic tests verify that not-applicable scores never become negative labels,
reader disagreement is preserved, incomplete panels are rejected, postoperative
and ambiguous ring fields are excluded, and identifier formatting is normalized.
An independent `xlrd` read verified the 99/33 inventory and the 34 yes/65 no
hemorrhage reader ratings; patient vote totals reconcile to three readers.

Only code, dependency declarations and aggregate findings are published. Raw
workbooks, source metadata, reader/patient outputs and guide files remain local.

## Sources

- [Official REMBRANDT collection, source provenance and access links](https://www.cancerimagingarchive.net/collection/rembrandt/).
- [Original annotation spreadsheet](https://www.cancerimagingarchive.net/wp-content/uploads/VASARI_MRI_features-gmdi-wiki.xls).
- [Definition guide](https://www.cancerimagingarchive.net/wp-content/uploads/VASARI_MR_featurekey4.pdf).
- [Public MRI manifest](https://www.cancerimagingarchive.net/wp-content/uploads/GC_manifest_REMBRANDT_20260326.csv).
- [Historical MRI metadata](https://www.cancerimagingarchive.net/wp-content/uploads/TCIA_REMBRANDT_06-22-2015-nbia-digest.xlsx).
- [Current controlled-access process](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/).
- [TCGA VASARI project and historical score-release descriptions](https://wiki.cancerimagingarchive.net/display/Public/VASARI+Research+Project).
