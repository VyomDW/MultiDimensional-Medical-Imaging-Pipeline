"""Create traceable, unreviewed report-derived labels and one-exam-per-patient inputs."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

RULE_VERSION = 'conservative-v4'
TERMS = {
    'cystic_component': r'\b(?:microcysts?|cysts?|cystic(?:\s+(?:areas?|components?|cavit(?:y|ies)|spaces?))?)\b',
    'necrosis': r'\b(?:necrosis|necrotic(?:\s+(?:areas?|components?|core|foci))?)\b',
    'midline_shift': r'\bmidline\s+shift\b|\bdeviation\s+of\s+(?:the\s+)?midline(?:\s+structures)?\b|\bmidline\s+structures\b',
}


def classify(text, concept):
    evidence, decisions = [], []
    for sentence in re.split(r'(?<=[.!?])\s+|\n|;', text):
        sentence = sentence.strip()
        if not sentence:
            continue
        hits = list(re.finditer(TERMS[concept], sentence, re.I))
        if not hits:
            continue
        low = sentence.lower()
        for hit in hits:
            before = low[max(0, hit.start()-110):hit.start()]
            after = low[hit.end():hit.end()+90]
            # Subdivide explicit clauses so a preceding unrelated negative does not propagate.
            before = re.split(
                r',\s*(?=no\b|without\b|but\b)|\bwhile\b|\bwhereas\b|'
                r',\s*and\s+(?:demonstrates?|shows?|contains?|exhibits?)\b', before
            )[-1]
            uncertain = re.search(r'\b(possible|possibly|suspect\w*|probab\w*|likely|questionable|equivocal)\b', before[-65:])
            qualified_negative = re.search(r'\b(?:no|without|absence of)\b.{0,50}\b(?:significant|definite|clear|appreciable)\b', before)
            neg = bool(re.search(r'\b(?:no|without|absence of|absent|neither)\b[^.!?;]*$', before))
            neg |= bool(re.match(r'\s+(?:is|are|was|were)\s+(?:not\b|absent\b)', after))
            neg |= bool(re.match(r'\s*:\s*(?:absent|none|not present)\b', after))
            decision = 'unknown'
            if concept == 'midline_shift':
                if re.search(r'\b(?:preserved|aligned|in (?:the )?midline|normal position)\b', after):
                    decision = '0'
                elif re.search(r'\b(?:cross|crossing|crosses)\b', sentence, re.I) and 'shift' not in low and 'deviat' not in low:
                    decision = 'unknown'
                elif not uncertain and not qualified_negative:
                    if neg:
                        decision = '0'
                    elif 'shift' in hit.group().lower() or 'deviation' in hit.group().lower() or re.search(r'\bdeviat\w*\b', after):
                        decision = '1'
            else:
                # A statement about lack of enhancement of a cyst wall is not lack of a cyst.
                unrelated = concept == 'cystic_component' and (
                    re.search(r'\b(?:enhancement|enhancing)\b', before[-55:]) and neg
                    or re.match(r'\s+wall\b', after)
                    or re.search(r'cystic[–/-]necrotic', low))
                if not uncertain and not qualified_negative and not unrelated:
                    decision = '0' if neg else '1'
            evidence.append(sentence)
            decisions.append(decision)
    known = set(decisions) - {'unknown'}
    # Conflicting or uncertain descriptions are sent for review rather than resolved implicitly.
    label = next(iter(known)) if len(known) == 1 and 'unknown' not in decisions else 'unknown'
    return label, ' || '.join(dict.fromkeys(evidence)), 'conflicting_or_uncertain' if evidence and label == 'unknown' else ('explicit_rule' if known else 'unmentioned')


def write_csv(path, rows, columns):
    with open(path, 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reportx', default='data/reportx/ReportX')
    p.add_argument('--mri', default='data/brats2023_gli/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData')
    p.add_argument('--output', default='data/phase1_v1')
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    reports = sorted((Path(args.reportx)/'clinical_and_automatic').glob('*/clinical.txt'))
    selected, excluded, seen = [], [], set()
    for path in reports:
        patient = path.parent.name.rsplit('-', 1)[0]
        if patient in seen:
            excluded.append({'case_id': path.parent.name, 'patient_group': patient, 'reason': 'additional_examination'})
        else:
            selected.append(path)
            seen.add(patient)
    # Prespecified random patient holdout, independent of labels and model outputs.
    development, holdout = train_test_split(sorted(seen), test_size=.2, random_state=42)
    holdout = set(holdout)
    label_rows, scans, patients = [], [], []
    for path in selected:
        case = path.parent.name
        group = case.rsplit('-', 1)[0]
        patients.append({'patient_id': case, 'patient_group': group,
                         'split': 'locked_test' if group in holdout else 'development'})
        text = path.read_text()
        for concept in TERMS:
            label, evidence, reason = classify(text, concept)
            label_rows.append({'patient_id': case, 'concept': concept, 'label': label,
                               'label_source': 'ReportX_clinical_rule_silver', 'review_status': 'unreviewed',
                               'evidence': evidence, 'reason': reason, 'rule_version': RULE_VERSION,
                               'report_sha256': hashlib.sha256(text.encode()).hexdigest()})
        for region in ['whole_brain', 'whole_tumor']:
            for seq, suffix in [('T1c', 't1c'), ('FLAIR', 't2f')]:
                folder = Path(args.mri)/case
                image, mask = folder/f'{case}-{suffix}.nii.gz', folder/f'{case}-seg.nii.gz'
                if not image.is_file() or not mask.is_file():
                    raise FileNotFoundError(case)
                scans.append({'patient_id': case, 'region': region, 'sequence': seq,
                              'image_path': str(image.resolve()), 'mask_path': str(mask.resolve()),
                              'mask_labels': '1|2|3' if region == 'whole_tumor' else ''})
    write_csv(out/'labels_silver.csv', label_rows, list(label_rows[0]))
    write_csv(out/'scans.csv', scans, list(scans[0]))
    write_csv(out/'patients.csv', patients, list(patients[0]))
    write_csv(out/'excluded_examinations.csv', excluded, ['case_id', 'patient_group', 'reason'])
    counts = {c: dict(Counter(r['label'] for r in label_rows if r['concept'] == c)) for c in TERMS}
    summary = dict(report_cases=len(reports), selected_patients=len(selected), excluded_examinations=excluded,
                   development=len(development), locked_test=len(holdout), label_counts=counts,
                   labels='unreviewed silver; not clinical ground truth', seed=42,
                   pretraining_overlap='unresolved; do not claim independent generalization')
    (out/'preparation.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
