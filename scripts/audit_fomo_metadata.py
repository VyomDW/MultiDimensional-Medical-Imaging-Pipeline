"""Inspect public FOMO45K metadata; never access gated FOMO50K files or MRI pixels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_tcga_vasari import normalize_id, write_csv

REVISION='1d9e996b3c386092cf2a255b1acb60a944879e89'
FILES=('participants.tsv','PT003_BraTS-GEN/participants.tsv',
       'PT003_BraTS-GEN/mapping.tsv','PT003_BraTS-GEN/mri_info.tsv')
EXTRA_SOURCES={
    'BraTS2021_MappingToTCIA.xlsx':'https://www.cancerimagingarchive.net/wp-content/uploads/BraTS2021_MappingToTCIA.xlsx',
    'TCGA_LGG_MASK_metadata.xlsx':'https://www.cancerimagingarchive.net/wp-content/uploads/doiJNLP-LxVyYE8d-nbia-digest.xlsx',
}
HASHES={
    'participants.tsv':'d45c9a48c6f1d5aac8c7f29c78f0eeab5e03c7246ddd1cbf42dde3d8d1bdac75',
    'PT003_BraTS-GEN/participants.tsv':'62a55ba9b996fdea875d935a46caf9d1e8499e09b075268e5453caf998896463',
    'PT003_BraTS-GEN/mapping.tsv':'892e09d9d47d1415ced91995bbf3b22ecd28a9aa51e93a90616581194efecd1a',
    'PT003_BraTS-GEN/mri_info.tsv':'af49451e5ffbed731e72200e78508d284a84b68aaa40ad6ea53ac90847b7c56d',
    'BraTS2021_MappingToTCIA.xlsx':'223243c5821c282e90da980ba38d860ab2d2a597d1f4f1800ebe227329a2dc0b',
    'TCGA_LGG_MASK_metadata.xlsx':'ecf2129b3e6fcdfbe59b6f3b581546de9df7a37558e066237704fd6f06ba72be',
}


def calendar_date(value):
    import pandas as pd
    parsed=pd.to_datetime(value,errors='coerce')
    return '' if pd.isna(parsed) else parsed.strftime('%Y-%m-%d')


def corroborate(candidates,mapping,crosswalk,metadata):
    """Check only previously nonreserved exact patient matches; never read labels."""
    result=[]
    date_col='Study date (m/d/yyyy) per PatientID'
    patient_col='PatientID on TCIA Radiology Portal'
    metadata=metadata.copy()
    metadata['source_id']=metadata['Patient ID'].map(normalize_id)
    for _,candidate in candidates.iterrows():
        if candidate['link_status']!='exact_subject_match':
            continue
        local=mapping[mapping.BraTS2023==candidate.case_id]
        if len(local)!=1:
            raise ValueError('Ambiguous local mapping')
        official=crosswalk[crosswalk['BraTS2021 ID']==local.iloc[0].BraTS2021]
        if len(official)!=1:
            raise ValueError('Ambiguous or missing official crosswalk')
        row=official.iloc[0]
        identity=normalize_id(row[patient_col])==candidate.source_id
        date=calendar_date(row[date_col])
        meta=metadata[metadata.source_id==candidate.source_id]
        dates={calendar_date(v) for v in meta['Study Date']} - {''}
        same_date=meta[meta['Study Date'].map(calendar_date)==date] if date else meta.iloc[:0]
        agree=bool(identity and date and date in dates)
        studies=same_date['Study Instance UID'].nunique()
        status=('date_corroborated_single_study_series_unverified' if studies==1 else
                'date_corroborated_multiple_studies_series_unverified') if agree else 'subject_only_no_date_corroboration'
        result.append(dict(case_id=candidate.case_id,source_id=candidate.source_id,
            local_split=candidate.local_split,source_id_confirmed=identity,
            crosswalk_has_date=bool(date),in_vasari_study_image_metadata=not meta.empty,
            study_date_agrees=agree,
            matching_study_identifiers=studies,
            examination_status=status,
            exact_series_verified=False))
    return result


def audit(args):
    import pandas as pd
    from collections import Counter
    for name,expected in HASHES.items():
        if hashlib.sha256((args.root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Changed source: {name}')
    read=lambda name:pd.read_csv(args.root/name,sep='\t',dtype=str,keep_default_na=False)
    all_participants=read('participants.tsv')
    participants=read('PT003_BraTS-GEN/participants.tsv')
    mapping=read('PT003_BraTS-GEN/mapping.tsv')
    mri=read('PT003_BraTS-GEN/mri_info.tsv')
    suffix=mapping.original_path.str.extract(r'-([^-/.]+)\.nii\.gz$',expand=False).fillna('unparsed')
    sequence_counts=[dict(original_sequence=s,filename=f,rows=int(n))
        for (s,f),n in mapping.assign(original_sequence=suffix).groupby(['original_sequence','filename']).size().items()]
    candidate=pd.read_csv(args.candidates,dtype=str,keep_default_na=False)
    brats=pd.read_excel(args.mapping,dtype=str).fillna('')
    crosswalk=pd.read_excel(args.root/'BraTS2021_MappingToTCIA.xlsx',dtype=str).fillna('')
    metadata=pd.read_excel(args.root/'TCGA_LGG_MASK_metadata.xlsx')
    checks=corroborate(candidate,brats,crosswalk,metadata)
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/'examination_date_checks.csv',checks,list(checks[0]) if checks else ['case_id'])
    write_csv(args.output/'fomo_sequence_names.csv',sequence_counts,list(sequence_counts[0]))
    matched=[r for r in checks if r['study_date_agrees']]
    summary=dict(fomo_repository='FOMO-MRI/FOMO45K',revision=REVISION,
        fomo50k_gated_files_inspected=False,mri_images_downloaded=False,
        root_participant_session_rows=len(all_participants),
        root_unique_dataset_participants=len(all_participants[['dataset','participant_id']].drop_duplicates()),
        root_metadata_columns=all_participants.columns.tolist(),
        brats_gen_participant_session_rows=len(participants),
        brats_gen_unique_participants=participants.participant_id.nunique(),
        brats_gen_group_counts=participants.group.value_counts().to_dict(),
        brats_gen_mapping_rows=len(mapping),brats_gen_mri_info_rows=len(mri),
        brats_gen_original_sequence_counts=suffix.value_counts().to_dict(),
        brats_gen_source_paths_with_goat_id=int(mapping.original_path.str.contains('BraTS-GoAT',regex=False).sum()),
        brats_gen_metadata_nonempty={c:int(mri[c].ne('').sum()) for c in ('SeriesDescription','ProtocolName','SequenceName')},
        appearance_label_columns_found=[c for c in all_participants.columns if any(t in c.lower() for t in ('necros','enhanc','hemorr','cyst','dural','margin'))],
        official_crosswalk_rows=len(crosswalk),nonreserved_subject_checks=len(checks),
        patient_ids_reconfirmed=sum(r['source_id_confirmed'] for r in checks),
        cases_with_crosswalk_date=sum(r['crosswalk_has_date'] for r in checks),
        cases_in_vasari_image_metadata=sum(r['in_vasari_study_image_metadata'] for r in checks),
        date_agreement_cases=len(matched),
        date_agreement_by_existing_split=dict(Counter(r['local_split'] for r in matched)),
        single_study_date_agreement_cases=sum(r['matching_study_identifiers']==1 for r in matched),
        single_study_date_agreement_by_existing_split=dict(Counter(r['local_split'] for r in matched if r['matching_study_identifiers']==1)),
        date_disagreements_when_metadata_available=sum(r['in_vasari_study_image_metadata'] and not r['study_date_agrees'] for r in checks),
        matching_study_identifier_count_distribution=dict(Counter(r['matching_study_identifiers'] for r in matched)),
        exact_series_verified=False,
        limitations=['Only public FOMO45K metadata audited; gated FOMO50K contents not inspected.',
            'Group labels and masks are not expert appearance-concept labels.',
            'No direct GoAT-to-current-GLI crosswalk established; overlap remains unresolved.',
            'Calendar-date agreement supports an examination match but does not prove the scored series.',
            'TCIA explicitly states exact DICOM-series to BraTS-volume specificity was lost.',
            'No model was trained or evaluated and no protected labels were read.'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def download(root):
    files=[]
    sources={name:f'https://huggingface.co/datasets/FOMO-MRI/FOMO45K/resolve/{REVISION}/{name}' for name in FILES}
    sources.update(EXTRA_SOURCES)
    for name,url in sources.items():
        content=subprocess.run(['curl','--fail','--location','--silent','--show-error',
            '--max-time','90',url],check=True,capture_output=True).stdout
        path=root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
        files.append(dict(file=name,url=url,bytes=len(content),sha256=hashlib.sha256(content).hexdigest()))
    (root/'provenance.json').write_text(json.dumps(dict(repository='FOMO-MRI/FOMO45K',revision=REVISION,files=files),indent=2)+'\n')
    print(json.dumps(files,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/fomo_public_review'))
    p.add_argument('--download',action='store_true')
    p.add_argument('--output',type=Path,default=Path('outputs/fomo_public_review'))
    p.add_argument('--candidates',type=Path,default=Path('outputs/tcga_vasari_audit/case_inventory.csv'))
    p.add_argument('--mapping',type=Path,default=Path('data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx'))
    args=p.parse_args()
    if args.download:
        download(args.root)
    else:
        audit(args)


if __name__=='__main__':
    main()
