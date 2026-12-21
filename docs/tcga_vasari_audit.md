# TCGA-LGG VASARI labels and existing MRI — December 20, 2026

## Finding and recommendation

The official TCGA-LGG-Mask release provides a public CSV with 188 unique subject
rows and 26 VASARI feature columns. After normalizing identifier capitalization,
63 source IDs exactly match the published local BraTS source mapping. Thirteen
are in our reserved registry and were excluded before decoding concept values.
Fifty nonreserved subjects have four MRI sequences and a mask in our existing
BraTS folder. Thirty-eight already have cached BrainIAC features.

This is a more practical expert-label lead than the 33-patient REMBRANDT set.
Enhancement presence has balanced labels in the existing development subset:
20 present and 18 absent. It is the recommended first exploratory concept,
subject to resolving/documenting annotation-to-examination matching. Do not
claim a training-ready, independently validated cohort yet. No model was fitted.

## Source authority and scope

- [Official TCIA analysis-result page](https://www.cancerimagingarchive.net/analysis-result/tcga-lgg-mask/)
  links the CSV, feature guide, masks and original image access. It describes
  VASARI scores for 188 patients, with 178 complete. The separate segmentation
  subset covers 108 patients, not every annotated patient.
- [Original public CSV](https://www.cancerimagingarchive.net/wp-content/uploads/TCGA_vasari_INFO.csv),
  SHA-256 `023789faac3a470453de179b8ca13a58961519f8fae80d4e861297021a3d69a7`.
- [Linked feature guide](https://www.cancerimagingarchive.net/wp-content/uploads/VASARI_MR_featurekey.pdf),
  SHA-256 `60b54746c519e2431c9d4f2983e4adb3c150261aa44557db743ccd10f81eff96`.
  Its extracted definition text matches the REMBRANDT guide previously audited:
  Rev 9 / October 30, 2008. Code mappings are shared explicitly in our scripts.
- [Associated study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5464433/) describes
  independent presurgical MRI reads by two neuroradiologists, with disagreements
  resolved in a panel including two additional coauthors. The analyzed study
  cohort has 165 patients, whereas the released CSV has 188. Do not assume every
  released row was included in the published analyses or that individual reader
  uncertainty can be recovered from this one-row-per-patient file.

No reports, clinical outcomes, diagnosis proxies or automatically generated
concept labels were used to manufacture presence/absence answers here.

## Matching and exclusion

The initial case-sensitive join found 59 matches. A canonical uppercase ID join
finds four more, giving 63 exact patient-ID matches. The corrected final counts
are 38 existing development, 13 reserved and 12 outside our existing registry.

One nonstandard identifier has an extra terminal `A`. It is quarantined rather
than silently changed; it has no exact or suffix-removed match in our mapping.
Another 124 source subjects do not match the local mapping. Neither an unmatched
ID nor a quarantined ID implies an independent patient. No controlled-access
MRI was downloaded, and no terms or access requests were submitted.

The content audit covers 174 subjects after excluding 13 reserved subjects and
the one quarantined identifier. The source file is preserved untouched; reserved
concept values are not decoded into the candidate-label output or summarized
in the coverage tables. This exclusion does not change the original 51-patient
reserved registry.

All 50 nonreserved exact matches have readable T1n, T1c, T2w and T2-FLAIR headers
plus a readable segmentation header. Dimensions and voxel-to-world coordinates
match across all five files for each case. These structural checks establish
file availability and grid consistency, not clinical image quality.

The published source mapping establishes patient identity, not exact scan
identity. Neither the CSV nor the local mapping identifies the source DICOM
Study/Series Instance UID or scored examination date. The inspected local NIfTI
description field contains no source identifier. A [follow-up examination check](fomo_and_examination_review.md)
found an additional official crosswalk with study dates: 39 of 50 cases have
matching dates in the VASARI-associated image metadata, and 38 have one study
record on that date. This corroborates examination identity but not the exact
scored series. TCIA states that exact DICOM-series to BraTS-volume provenance
was lost. The labels must not be called definitive scan-level evaluation truth.
Region-level localization is also absent from this score file.

## Label coverage that can inform development

Counts below interpret the linked guide conservatively. They are candidate
labels attached through a patient-level mapping, not completed MRI adjudication.
All are from glioma and do not establish MEN/MET validity.

Among the 50 nonreserved local candidates:

- Enhancement presence (F4): 30 present, 20 absent.
- Irregular nonenhancing margin (F13): 18 irregular, 32 smooth.
- Cyst presence (F8): ten present, 40 absent.
- Necrosis presence (F7): seven present, 43 absent.
- Hemorrhage presence (F16): three present, 47 absent.
- Pial invasion (F18): 14 present, 36 absent.
- Ependymal invasion (F19): 11 present, 39 absent.
- Poorly defined enhancing margin (F12): six positive, eight negative, 36 unknown
  or not applicable. This is not a suitable first target without scope review.

Among the 38 already in development, enhancement is 20/18 present/absent;
irregular nonenhancing margin is 11/27; cysts are 9/29; necrosis is 4/34; and
hemorrhage is 3/35. The remaining 12 local candidates have not been assigned
new training/evaluation splits or added to the existing feature cache.

Development subjects occupy four source-site groups. For enhancement, the
per-site present/absent counts are 3/1, 14/7, 0/5 and 3/5. One site contains
only negatives, so its held-out AUROC would be undefined; do not silently drop
that site or claim every site has a valid separate AUROC. Class/site imbalance
and small sample size limit reliable generalization estimates.

Across all 174 screened source subjects, enhancement is 94 present/65 absent/15
unknown; irregular nonenhancing margin is 53 irregular/107 smooth/14 unknown.
These broader totals are not local training counts: most subjects do not have
matched images assembled here.

## Code and semantic cautions

F4 code 1 means no enhancement, and 2/3 mean mild/marked enhancement. One
nonlocal source row has F4 code 4, which the linked guide does not define; it
stays unknown. Textual entries, blanks and missing/indeterminate codes are not
converted to negatives. The raw-code audit preserves all observed values, and
other fields may have discrepancies that require review before adding targets.

F13 is specifically the nonenhancing tumor margin: code 2 smooth and code 3
irregular. It is not a synonym for every infiltrative-margin concept. F11 still
does not supply a clean ring-enhancement yes/no target. The release lacks
per-reader records, so no new majority vote or inter-reader agreement estimate
is invented. No existing ReportX labels are overwritten or merged with these
new source scores.

## Feature cache and next experiment

All 38 existing development matches have eight cache rows each: whole-brain and
whole-tumor regions, T1c and FLAIR, with first-token and mean-token pooling. The
audit reads only cache identifiers, never the embedding values. There are no
cached T1n features for these cases in this cache, and the other 12 local
candidates have no cached rows.

For a meaningful enhancement comparison, use precontrast T1n and postcontrast
T1c together. Resolve/document exact-examination matching; define the patient-
level target and evaluation protocol; then extend the feature cache to the
required sequences and compare a simple BrainIAC probe with a small pretrained
CNN on the same cases. These numbers justify a feasibility experiment, not
training a CNN from scratch or making final performance claims. Keep the 51
reserved patients untouched and keep original DICOM access separate from this
public label audit. Any final study still needs wider tumor/site coverage and
pretraining-overlap checks.

## Reproduction and outputs

```sh
.venv/bin/python scripts/audit_tcga_vasari.py --download
.venv/bin/python scripts/audit_tcga_vasari.py
.venv/bin/python -m unittest discover -s tests
```

`scripts/audit_tcga_vasari.py` checks source hashes, joins IDs, applies reserved
and ambiguity exclusions, conservatively interprets source codes, checks local
image headers and inventories cache metadata. It imports the named field/code
definitions from `scripts/audit_vasari.py` to avoid independent inconsistent
translations. Raw downloads remain under ignored `data/tcga_vasari/`.

Ignored `outputs/tcga_vasari_audit/` contains `summary.json`, `coverage.csv`,
`case_inventory.csv`, `candidate_labels.csv`, `raw_code_counts.csv`,
`candidate_scan_manifest.csv`, `cache_coverage.csv`, and
`development_site_counts.csv`. Candidate labels explicitly carry the status
`annotation_to_exam_mapping_pending`; these files are not wired into training.

Tests cover numeric/textual source-code handling, field-specific N/A semantics,
uppercase ID matching, reserved identities and potential reserved suffix aliases,
ambiguous duplicate mappings and unmatched subjects. The real audit additionally
checks that no protected ID appears in exported candidate labels, and that all
50 candidate image/mask grids match. All code and aggregate documentation may
be published; raw labels, MRI, patient mappings and patient-level outputs remain
local.
