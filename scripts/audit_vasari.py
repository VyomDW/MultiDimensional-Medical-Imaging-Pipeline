"""Read-only audit of public REMBRANDT VASARI labels and MRI metadata."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

SOURCES = {
    'VASARI_MRI_features-gmdi-wiki.xls': 'https://www.cancerimagingarchive.net/wp-content/uploads/VASARI_MRI_features-gmdi-wiki.xls',
    'VASARI_MR_featurekey4.pdf': 'https://www.cancerimagingarchive.net/wp-content/uploads/VASARI_MR_featurekey4.pdf',
    'GC_manifest_REMBRANDT_20260326.csv': 'https://www.cancerimagingarchive.net/wp-content/uploads/GC_manifest_REMBRANDT_20260326.csv',
    'TCIA_REMBRANDT_06-22-2015-nbia-digest.xlsx': 'https://www.cancerimagingarchive.net/wp-content/uploads/TCIA_REMBRANDT_06-22-2015-nbia-digest.xlsx',
}
SOURCE_HASHES = {
    'VASARI_MRI_features-gmdi-wiki.xls':'b901a730a237cff4d1845c3cc200760634ecb3b6c478362f536dbd9902aab332',
    'VASARI_MR_featurekey4.pdf':'6e49623f3f54f3e2883e1279192b4fd92b72e6654aafc310c1643b79da2dec73',
    'GC_manifest_REMBRANDT_20260326.csv':'6f073ded371f3ea9c3e66de397a66a6d955744d1eb08aa48608c32527071395e',
    'TCIA_REMBRANDT_06-22-2015-nbia-digest.xlsx':'d0d8e2ae62ec6eb7d45522e8d121086a5c7863884c12cf5ca0dfef739e6dc347',
}
# Codes transcribed from the downloaded 2008/Rev9 featurekey4 guide, not a
# different VASARI version. These are proposed binary collapses for audit only.
TARGETS = {
    'enhancement_present': ('f4', {2,3}, {1}),
    'necrosis_present': ('f7', set(range(3,9)), {2}),
    'cyst_present': ('f8', {2}, {1}),
    'poorly_defined_enhancing_margin': ('f12', {3}, {2}),
    'irregular_nonenhancing_margin': ('f13', {3}, {2}),
    'hemorrhage_present': ('f16', {2}, {1}),
    'pial_invasion': ('f18', {2}, {1}),
    'ependymal_invasion': ('f19', {2}, {1}),
}


def normalize_id(value):
    return str(value).strip().upper().replace('_','-')


def binary_label(value,positive,negative):
    if value in positive:
        return 'positive'
    if value in negative:
        return 'negative'
    return 'unknown'


def vote(labels):
    """Require two agreeing valid readers; unanimity requires all three readers."""
    if len(labels)!=3:
        raise ValueError('Expected exactly three independent reader records')
    counts=Counter(labels)
    majority = next((s for s in ('positive','negative') if counts[s]>=2),'unknown')
    unanimous = labels[0] if len(set(labels))==1 and labels[0]!='unknown' else 'unknown'
    return majority,unanimous


def write_csv(path,rows,fields):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(args):
    import pandas as pd
    for name,expected in SOURCE_HASHES.items():
        if hashlib.sha256((args.root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Source changed; inspect before updating the audit: {name}')
    args.output.mkdir(parents=True,exist_ok=True)
    source=pd.read_excel(args.root/'VASARI_MRI_features-gmdi-wiki.xls',sheet_name='MRI_data')
    if source.duplicated(['GMDI','radiologist']).any():
        raise ValueError('Repeated reader-patient record')
    if not source.groupby('GMDI').size().eq(3).all():
        raise ValueError('Incomplete reader panels')
    source['patient_id']=source.GMDI.map(normalize_id)
    manifest=pd.read_csv(args.root/'GC_manifest_REMBRANDT_20260326.csv')
    metadata=pd.read_excel(args.root/'TCIA_REMBRANDT_06-22-2015-nbia-digest.xlsx',sheet_name='Metadata')
    manifest_ids=set(manifest['Participant ID'].map(normalize_id))
    metadata_ids=set(metadata['Patient ID'].map(normalize_id))
    annotations=set(source.patient_id)
    reader_rows,patient_rows,coverage,raw_codes=[],[],[],[]
    for field in [f'f{i}' for i in range(1,31)]:
        for code,count in source[field].value_counts(dropna=False).items():
            raw_codes.append(dict(field=field,raw_code=str(code),reader_ratings=int(count)))
    for target,(field,positive,negative) in TARGETS.items():
        for patient,group in source.groupby('patient_id'):
            labels=[]
            for _,row in group.iterrows():
                label=binary_label(row[field],positive,negative)
                labels.append(label)
                reader_rows.append(dict(patient_id=patient,reader=row.radiologist,
                    target=target,field=field,raw_code=int(row[field]),label=label))
            majority,unanimous=vote(labels)
            patient_rows.append(dict(patient_id=patient,target=target,field=field,
                majority=majority,unanimous=unanimous,
                positive_readers=labels.count('positive'),negative_readers=labels.count('negative'),
                unknown_readers=labels.count('unknown'),
                manifest_match=patient in manifest_ids,metadata_match=patient in metadata_ids))
        subset=[r for r in patient_rows if r['target']==target]
        for policy in ('majority','unanimous'):
            counts=Counter(r[policy] for r in subset)
            coverage.append(dict(target=target,field=field,policy=policy,patients=len(subset),
                **{s:counts[s] for s in ('positive','negative','unknown')}))
    write_csv(args.output/'reader_labels.csv',reader_rows,list(reader_rows[0]))
    write_csv(args.output/'patient_votes.csv',patient_rows,list(patient_rows[0]))
    write_csv(args.output/'coverage.csv',coverage,list(coverage[0]))
    write_csv(args.output/'raw_code_counts.csv',raw_codes,list(raw_codes[0]))
    # Names/ages/date fields are not needed or exported. Public participant IDs
    # match at subject level only: no specific preoperative series is identified.
    matched_metadata=metadata[metadata['Patient ID'].map(normalize_id).isin(annotations)]
    columns=['Series Description','Protocol Name','Study Description']
    named={c:int(matched_metadata[c].fillna('').astype(str).str.strip().ne('').sum()) for c in columns}
    mapping=pd.read_excel(args.mapping,dtype=str).fillna('')
    mapping_ids={normalize_id(v) for v in mapping.to_numpy().ravel() if str(v).strip()}
    direct=annotations & mapping_ids
    summary=dict(annotation_rows=len(source),annotation_patients=len(annotations),
        feature_columns=30,readers=source.radiologist.nunique(),
        ratings_per_patient=dict(Counter(int(v) for v in source.groupby('patient_id').size())),
        manifest_series=len(manifest),manifest_patients=len(manifest_ids),
        annotation_patients_in_manifest=len(annotations&manifest_ids),
        annotation_patients_in_metadata=len(annotations&metadata_ids),
        annotated_patient_series_rows=len(matched_metadata),
        named_series_metadata_rows=named,
        exact_normalized_matches_in_brats_mapping=len(direct),
        explicit_rembrandt_cohort_rows_in_brats_mapping=int(mapping['Cohort Name (if publicly available)'].str.contains('rembrandt',case=False).sum()),
        ring_enhancement_label_available=False,
        reasons=['F11 combines thick/solid in one code; do not convert it into ring enhancement.',
            'N/A, indeterminate and missing are unknown, never absent.',
            'Majority votes are an analyst-defined two-of-three collapse, not released adjudicated labels.',
            '33 patient-level observations, not 99 independent training examples.',
            'Only glioma; no meningioma or metastasis validation.',
            'Subject metadata match does not establish sequence availability or annotation timepoint.',
            'No direct BraTS ID match does not prove biological or pretraining independence.',
            'No controlled MRI images downloaded, no model trained, no reserved model evaluation.',
            'F26-F28 are postoperative resection fields; excluded from concept targets.'],
        coverage=coverage)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for name,url in SOURCES.items():
        content = subprocess.run(['curl','--fail','--location','--silent',
            '--show-error','--max-time','90',url],check=True,capture_output=True).stdout
        (root/name).write_bytes(content)
        files.append(dict(file=name,url=url,bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest()))
    (root/'provenance.json').write_text(json.dumps(dict(files=files),indent=2)+'\n')
    print(json.dumps(files,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/vasari_rembrandt'))
    p.add_argument('--download',action='store_true')
    p.add_argument('--output',type=Path,default=Path('outputs/vasari_audit'))
    p.add_argument('--mapping',type=Path,default=Path('data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx'))
    args=p.parse_args()
    if args.download:
        download(args.root)
    else:
        audit(args)


if __name__=='__main__':
    main()
