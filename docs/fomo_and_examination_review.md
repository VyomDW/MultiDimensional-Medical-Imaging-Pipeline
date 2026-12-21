# FOMO data and examination matching — December 20, 2026

## Examination evidence: stronger, but not exact series proof

TCIA's official BraTS 2021 page explicitly states that the exact DICOM-series
to NIfTI-volume specificity was lost, and that the public lists are a best-effort
reconstruction. Our earlier plan should not imply that a spreadsheet lookup
alone will necessarily recover the exact scored image sequence.

We downloaded the public `BraTS2021_MappingToTCIA.xlsx` crosswalk. It has 1,479
rows and includes source patient IDs and study dates. Joining our 50 nonreserved
TCGA candidates through the existing BraTS2023-to-2021 mapping reconfirms all
50 source patient IDs and supplies a date for each.

The public image metadata associated with TCGA-LGG-Mask has 406 series rows for
108 subjects. Thirty-nine of our 50 candidates occur in that metadata, and all
39 have a date matching the official BraTS crosswalk. No date disagreements
were found among subjects represented in that metadata. The other 11 are not
represented there; missing corroboration is not proof of a mismatched scan.

Of those 39, 38 have exactly one DICOM Study Instance UID (an examination record
identifier) on the matching date. One has two, so a same-day ambiguity remains.
The more conservative single-study subset consists of 29 existing development
patients and nine outside the existing registry. For the 29 development cases,
the candidate enhancement scores are 14 present and 15 absent.

The annotations themselves do not contain a per-row examination or series ID.
Therefore these checks provide independent patient-and-date corroboration,
not proof that the annotation panel saw exactly the four reconstructed BraTS
volumes. None is relabeled `exact_series_verified`. The MRI score sheet and
the mask image metadata also have different cohort sizes, which is preserved.

### Practical resolution path

1. Preserve the source patient ID, BraTS identifiers, date and examination
   record linkage; this is now done for the available metadata.
2. Prefer the single-study date-corroborated cases for an exploratory pilot.
   Keep the same-day ambiguous case and the 11 without date corroboration out
   of the strongest-evidence analysis or report them separately.
3. If authorized original images or annotation-specific records are available,
   link their examination/series IDs and compare original preoperative images
   with the transformed BraTS versions. Alignment and image comparison add
   evidence because the BraTS conversion changed geometry and pixel values.
   Dates can be shifted for de-identification, so use matched source-system
   records rather than unrelated calendar dates.
4. Where exact source-series provenance cannot be recovered, retain that
   limitation in the experiment. Do not call these verified scan-level ground
   truth, infer equivalence from a good classifier score, or seek access through
   an unapproved route. New original DICOM downloads remain controlled-access.

No reserved case was included in the new date check, and no concept model was
trained or evaluated. Public pseudonymous research IDs were used only for
intended dataset correspondence, not to identify individuals.

## Is FOMO50K better for this project?

It is useful for learning general MRI representations, but does not currently
provide a demonstrated replacement for our expert appearance-concept labels.
Self-supervised pretraining means learning image patterns without a supplied
answer for every image. It can improve a CNN or transformer encoder, but it
does not by itself establish the names or correctness of enhancement, necrosis,
hemorrhage or margin predictions.

The FOMO50K card reports 49,193 scans across 12,765 sessions and 10,052 subjects.
Scans are not independent patients. It includes multiple source datasets and
MRI sequences and is intended for large-scale self-supervised learning. Its
files require agreeing to access conditions. No gated file was downloaded and
no agreement accepted here.

The provider explicitly offers the separately open FOMO45K subset. We inspected
its public metadata at revision `1d9e996b3c386092cf2a255b1acb60a944879e89`,
not the gated FOMO50K contents:

- The root participant table has only dataset/participant/session identifiers,
  sex, age, handedness and group. No appearance-concept fields were found.
- The inspected BraTS-GEN table has 2,251 subjects, all labeled only `Brain
  Tumor`. It does not distinguish concept presence/absence or give a three-tumor
  typing target. No claim is made that the original contributing datasets lack
  additional annotations available separately.
- Its 9,004 mapping rows identify 2,251 source T1n, T1c, T2w and FLAIR scans each.
  Original paths use BraTS-GoAT identifiers; no authoritative GoAT-to-current-
  GLI crosswalk was established. Source overlap with our BraTS data remains
  possible and cannot be treated as independent data simply because IDs differ.
- MRI sequence/protocol name fields are blank in these 9,004 MRI metadata rows.
  Filenames alone can mislead: source T1c paths map to filenames such as
  `t1_2.nii.gz`. Use the provenance mapping, not the visible filename alone, to
  identify contrast sequences.
- The pinned root participant metadata has 11,966 participant-session rows and
  9,489 distinct dataset/participant pairs. The current paper describes 11,967
  sessions/9,490 subjects for FOMO45K. This one-row discrepancy is retained,
  rather than silently replacing inspected-file counts with publication counts.

FOMO45K/50K/260K/300K are overlapping variants; they must not be concatenated as
independent cohorts. A generic `Brain Tumor` label cannot be used as a proxy for
a specific radiological finding. A segmentation mask is also a different kind
of supervision from a radiologist's appearance score.

### Recommendation

Keep the expert-score path for concept evaluation. The date-corroborated subset
offers a more defensible exploratory starting point, although 29 existing
development patients is small. Investigate an already pretrained MRI encoder
for a comparison before investing in pretraining on tens of thousands of FOMO
images. FOMO could later support label-efficient representation learning or
broader image coverage, after source-overlap checks. It does not remove the
need to evaluate named concepts against trusted answers, and this audit does
not establish that a FOMO-trained model beats BrainIAC.

## Reproduction and checks

`scripts/audit_fomo_metadata.py` downloads four pinned, public FOMO45K metadata
tables and two public TCIA metadata workbooks. It checks SHA-256 hashes, audits
available fields/source sequence names, and corroborates dates for the previous
nonreserved candidate inventory. It never reads gated FOMO50K files, MRI pixels
or reserved concept labels.

```sh
.venv/bin/python scripts/audit_fomo_metadata.py --download
.venv/bin/python scripts/audit_fomo_metadata.py
.venv/bin/python -m unittest discover -s tests
```

Source files remain under ignored `data/fomo_public_review/`. The summary and
aggregate filename checks are in `outputs/fomo_public_review/summary.json` and
`fomo_sequence_names.csv`; patient-level correspondence is kept locally in
`examination_date_checks.csv`. Tests distinguish patient identity, same-date
evidence, multiple examination records and exact-series verification; they
also verify that reserved rows are skipped.

## Sources

- [Official BraTS 2021 provenance caveat and crosswalk](https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/).
- [Public BraTS-to-TCIA workbook](https://www.cancerimagingarchive.net/wp-content/uploads/BraTS2021_MappingToTCIA.xlsx).
- [TCGA-LGG-Mask supporting metadata](https://www.cancerimagingarchive.net/analysis-result/tcga-lgg-mask/).
- [Public image metadata for that study](https://www.cancerimagingarchive.net/wp-content/uploads/doiJNLP-LxVyYE8d-nbia-digest.xlsx).
- [FOMO50K card, access conditions and collection relationships](https://huggingface.co/datasets/FOMO-MRI/FOMO50K).
- [Open FOMO45K metadata release](https://huggingface.co/datasets/FOMO-MRI/FOMO45K/tree/1d9e996b3c386092cf2a255b1acb60a944879e89).
- [Dataset paper](https://arxiv.org/abs/2506.14432).
