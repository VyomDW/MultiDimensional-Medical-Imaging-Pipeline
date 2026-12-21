"""Download pinned public tumor-report annotations; audit without training models."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
import random
from pathlib import Path
import subprocess

REVISION = '0348ba42fad134da57b50e736ba858a8e73eb086'
REPOSITORY = 'JiayuLei/RadGenome-Brain_MRI'
COHORTS = ('BraTS_GLI', 'BraTS_MEN', 'BraTS_MET')
KINDS = ('global_finding', 'modal_wise_finding', 'impression')
RULE_VERSION = 'coverage-screen-v1'
# Lexical coverage only: these rules must not be used as image ground truth.
TERMS = {
    'enhancement_presence': r'\benhancement\b',
    'ring_enhancement': r'\b(?:ring(?:[- ]like|[- ]shaped)?|rim|annular)\s+(?:contrast\s+)?enhancement\b',
    'homogeneous_enhancement': r'\b(?:homogeneous|homogenous|uniform)(?:ly)?\s+(?:contrast\s+)?enhanc(?:ement|ing|ed)\b',
    'heterogeneous_enhancement': r'\b(?:heterogeneous|heterogenous|inhomogeneous|non[- ]uniform)(?:ly)?\s+(?:contrast\s+)?enhanc(?:ement|ing|ed)\b',
    'ill_defined_margin': r'\b(?:ill[- ]defined|poorly[- ]defined|unclear|indistinct|blurred)\s+(?:tumou?r\s+|lesion\s+)?(?:borders?|boundar(?:y|ies)|margins?)\b',
    'well_defined_margin': r'\b(?:well[- ]defined|well[- ]circumscribed|clear|distinct|sharp)\s+(?:tumou?r\s+|lesion\s+)?(?:borders?|boundar(?:y|ies)|margins?)\b',
    'dural_tail': r'\bdural\s+tail(?:\s+sign)?\b',
    'csf_cleft': r'\b(?:CSF|cerebrospinal\s+fluid)\s+cleft\b',
    'necrosis': r'\b(?:necrosis|necrotic)\b',
    'cystic_component': r'\b(?:cysts?|cystic|microcysts?)\b',
    'hemorrhage': r'\b(?:h[ae]emorrhag\w*|hemorrhag\w*)\b',
    'perilesional_edema': r'\b(?:[oe]dema|oedema|edematous|oedematous)\b',
    't2_flair_mismatch': r'\bT2[- /]*(?:FLAIR|fluid.attenuated.inversion.recovery)\s+mismatch\b',
}
STATUSES = ('positive', 'negative', 'uncertain', 'conflict', 'unmentioned')


def screen(text, concept):
    """Conservative phrase screen; output includes evidence for manual review."""
    states, evidence = set(), []
    for sentence in re.split(r'(?<=[.!?])\s+|\n|;', text):
        for hit in re.finditer(TERMS[concept], sentence, re.I):
            before = sentence[:hit.start()].lower()
            before = re.split(r',|\bbut\b|\bwhereas\b|\bwhile\b', before)[-1][-100:]
            after = sentence[hit.end():].lower()
            uncertain = re.search(r'\b(?:possible|possibly|suspected|questionable|equivocal|likely|cannot exclude|not excluded|not ruled out)\b', before + ' ' + after[:35])
            qualified = re.search(r'\b(?:no|without)\b.{0,35}\b(?:definite|clear|significant|obvious)\b', before)
            # Lists containing a negation and a different finding need review.
            scope_ambiguous = re.search(r'\b(?:no|without|absen\w*)\b.*\band\b', before)
            neg = re.search(r'\b(?:no|without|absence of|absent|neither|not)\b', before)
            neg = neg or re.match(r'\s*(?:(?:is|are|was|were)\s+)?(?:not\s+(?:seen|present|identified)|absent|: ?absent)\b', after)
            state = 'uncertain' if uncertain or qualified or scope_ambiguous else ('negative' if neg else 'positive')
            # Cystic-necrotic language does not distinguish the two targets.
            if concept in ('necrosis', 'cystic_component') and re.search(r'cystic[- /–]+necrotic', sentence, re.I):
                state = 'uncertain'
            states.add(state)
            evidence.append(sentence.strip())
    if {'positive', 'negative'} <= states:
        status = 'conflict'
    elif 'uncertain' in states:
        status = 'uncertain'
    else:
        status = next(iter(states), 'unmentioned')
    return status, ' || '.join(dict.fromkeys(evidence))


def case_id(scan):
    return re.sub(r'-(?:t1c|t1n|t2f|t2w)$', '', scan, flags=re.I)


def patient_id(case):
    return case.rsplit('-', 1)[0]


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(args):
    import pandas as pd
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((args.root / 'provenance.json').read_text())
    if provenance['revision'] != REVISION:
        raise ValueError('Unexpected source revision')
    for item in provenance['files']:
        if hashlib.sha256((args.root/item['file']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Changed source: {item["file"]}')
    patients = pd.read_csv(args.patients, dtype=str)
    splits = dict(zip(patients.patient_group, patients.split))
    locked = {p for p, s in splits.items() if s == 'locked_test'}
    mapping = pd.read_excel(args.mapping, dtype=str).fillna('')
    aliases = {}
    for _, row in mapping.iterrows():
        modern = row['BraTS2023']
        if modern:
            for column in ('BraTS2021', 'BraTS2020', 'BraTS2019', 'BraTS2018', 'BraTS2017'):
                if row[column]:
                    aliases[row[column]] = modern

    def canonical(case):
        return aliases.get(case, case)

    source_split = json.loads((args.root/'train_val_test_split.json').read_text())
    memberships = defaultdict(set)
    for split, scans in source_split.items():
        for scan in scans:
            memberships[case_id(scan)].add(split)
    rows, cases, overview = [], [], []
    for cohort in COHORTS:
        global_reports = json.loads((args.root/cohort/'global_finding.json').read_text())
        modal_reports = json.loads((args.root/cohort/'modal_wise_finding.json').read_text())
        impressions = json.loads((args.root/cohort/'impression.json').read_text())
        modal_by_case = defaultdict(dict)
        for scan, report in modal_reports.items():
            modal_by_case[case_id(scan)][scan.rsplit('-', 1)[-1]] = report
        ids = set(global_reports) | set(modal_by_case) | set(impressions)
        excluded = 0
        for case in sorted(ids):
            modern = canonical(case)
            group = patient_id(modern)
            local_split = splits.get(group, 'not_in_existing_reportx_split')
            is_locked = group in locked
            excluded += is_locked
            local_dir = args.mri/modern
            modalities = modal_by_case.get(case, {})
            cases.append(dict(cohort=cohort, case_id=case, canonical_case_id=modern,
                patient_group=group, local_split=local_split,
                source_splits='|'.join(sorted(memberships[case])),
                mri_directory_exists=local_dir.is_dir(),
                available_mri_sequences=sum((local_dir/f'{modern}-{s}.nii.gz').is_file() for s in ('t1c','t1n','t2f','t2w')),
                has_mask=(local_dir/f'{modern}-seg.nii.gz').is_file(),
                excluded_from_content_audit=is_locked))
            if is_locked:
                continue
            sources = {'global': global_reports.get(case, ''),
                       **{f'modal:{s}': t for s,t in modalities.items()}}
            sources['combined_findings'] = '\n'.join(sources.values())
            # Impression contains diagnoses: never used as concept supervision.
            for source, text in sources.items():
                for concept in TERMS:
                    status, evidence = screen(text, concept)
                    rows.append(dict(dataset='RadGenome',cohort=cohort,case_id=case,
                        patient_group=group,source=source,concept=concept,status=status,
                        evidence=evidence,rule_version=RULE_VERSION))
        group_splits = defaultdict(set)
        for case in ids:
            group_splits[patient_id(canonical(case))].update(memberships[case])
        overview.append(dict(cohort=cohort,global_reports=len(global_reports),
            modal_reports=len(modal_reports),impressions=len(impressions),case_ids=len(ids),
            patient_stems=len(group_splits),excluded_locked_cases=excluded,
            cases_with_all_four_report_sequences=sum(set(modal_by_case[c]) == {'t1c','t1n','t2f','t2w'} for c in ids),
            global_modal_case_symmetric_difference=len(set(global_reports)^set(modal_by_case)),
            source_split_case_conflicts=sum(len(memberships[c])>1 for c in ids),
            source_split_patient_stem_conflicts=sum(len(s)>1 for s in group_splits.values())))
    # Audit the current ReportX development reports with identical lexical rules.
    reportx_count = 0
    for path in sorted((args.reportx/'clinical_and_automatic').glob('*/clinical.txt')):
        case = path.parent.name
        group = patient_id(case)
        if splits.get(group) != 'development' or case not in set(patients.patient_id):
            continue
        reportx_count += 1
        text = path.read_text()
        for concept in TERMS:
            status,evidence = screen(text, concept)
            rows.append(dict(dataset='ReportX',cohort='BraTS_GLI',case_id=case,
                patient_group=group,source='clinical',concept=concept,status=status,
                evidence=evidence,rule_version=RULE_VERSION))
    counts = defaultdict(Counter)
    for row in rows:
        counts[tuple(row[k] for k in ('dataset','cohort','source','concept'))][row['status']] += 1
    coverage = [dict(zip(('dataset','cohort','source','concept'),key),
                    cases=sum(count.values()),**{s:count[s] for s in STATUSES})
                for key,count in sorted(counts.items())]
    write_csv(out/'coverage.csv',coverage,list(coverage[0]))
    write_csv(out/'evidence_candidates.csv',rows,list(rows[0]))
    write_csv(out/'case_inventory.csv',cases,list(cases[0]))
    write_csv(out/'cohort_inventory.csv',overview,list(overview[0]))
    # Feasibility review only: selected cases become development/exploration cases.
    # Balance wording strata where possible, but never invent negative labels.
    inventory = {r['case_id']:r for r in cases}
    pilot, selected_groups = [], set()
    for cohort in COHORTS:
        eligible = [r for r in rows if r['dataset']=='RadGenome' and r['cohort']==cohort
                    and r['source']=='combined_findings' and r['concept']=='ring_enhancement']
        random.Random(42).shuffle(eligible)
        chosen = []
        for status, limit in [('positive',6),('unmentioned',6),('any',12)]:
            added = 0
            for row in eligible:
                if len(chosen)>=12 or added>=limit:
                    break
                if row['patient_group'] in selected_groups or (status!='any' and row['status']!=status):
                    continue
                selected_groups.add(row['patient_group'])
                chosen.append(row)
                added += 1
        for row in chosen:
            case = inventory[row['case_id']]
            pilot.append(dict(cohort=cohort,case_id=row['case_id'],patient_group=row['patient_group'],
                concept='ring_enhancement',candidate_wording_status=row['status'],
                report_excerpt=row['evidence'],image_review_label='',reviewer='',review_notes='',
                intended_use='development feasibility review; never final evaluation',
                review_instruction='Review MRI, compare T1c with T1n; present/absent/uncertain. Define lesion-level versus any-lesion target first.',
                mri_directory_exists=case['mri_directory_exists']))
    write_csv(out/'ring_enhancement_feasibility_review.csv',pilot,list(pilot[0]) if pilot else ['case_id'])
    groups = defaultdict(set)
    for row in cases:
        groups[row['patient_group']].add(row['cohort'])
    summary = dict(revision=REVISION,rule_version=RULE_VERSION,cohorts=overview,
        reportx_development_reports=reportx_count,
        overlap_with_existing_split=dict(Counter(r['local_split'] for r in cases)),
        local_mri_cases=sum(r['mri_directory_exists'] for r in cases),
        source_split_sequence_counts={c:{s:sum(x.startswith(c.replace('_','-')+'-') for x in scans)
                                  for s,scans in source_split.items()} for c in COHORTS},
        cross_cohort_patient_stem_collisions=sum(len(v)>1 for v in groups.values()),
        ring_enhancement_feasibility_review_cases=len(pilot),
        limitations=['Lexical candidate coverage, not image-grounded labels or model evaluation.',
            'Unmentioned is unknown, never negative; impression excluded.',
            'Source sequence entries are not independent patients.',
            'Patient stems and published aliases do not prove biological identity.',
            'Existing locked patient report content excluded from the audit.',
            'Local availability means files exist, not validated MRI quality.',
            'Glioma masks cannot be assumed to share MEN/MET label definitions.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def download(root):
    files = [f'{c}/{k}.json' for c in COHORTS for k in KINDS]
    files += ['train_val_test_split.json']
    manifest = []
    for name in files:
        url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{name}'
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        content = subprocess.run(
            ['curl', '--fail', '--location', '--silent', '--show-error',
             '--max-time', '90', url], check=True, capture_output=True).stdout
        json.loads(content)
        path.write_bytes(content)
        manifest.append(dict(file=name, url=url, bytes=len(content),
                             sha256=hashlib.sha256(content).hexdigest()))
    (root / 'provenance.json').write_text(json.dumps(dict(
        repository=REPOSITORY, revision=REVISION, files=manifest), indent=2)+'\n')
    print(f'Downloaded {len(files)} JSON files at {REVISION}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/radgenome'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('outputs/radgenome_audit'))
    parser.add_argument('--patients', type=Path, default=Path('data/phase1_necrosis_reviewed/patients.csv'))
    parser.add_argument('--mapping', type=Path, default=Path('data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx'))
    parser.add_argument('--mri', type=Path, default=Path('data/brats2023_gli/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData'))
    parser.add_argument('--reportx', type=Path, default=Path('data/reportx/ReportX'))
    args = parser.parse_args()
    if args.download:
        download(args.root)
    else:
        audit(args)


if __name__ == '__main__':
    main()
