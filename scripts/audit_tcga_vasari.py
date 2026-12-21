"""Audit public TCGA-LGG expert VASARI labels against local BraTS identifiers."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

from audit_vasari import TARGETS

SOURCES = {
    'TCGA_vasari_INFO.csv':'https://www.cancerimagingarchive.net/wp-content/uploads/TCGA_vasari_INFO.csv',
    'VASARI_MR_featurekey.pdf':'https://www.cancerimagingarchive.net/wp-content/uploads/VASARI_MR_featurekey.pdf',
}
SOURCE_HASHES = {
    'TCGA_vasari_INFO.csv':'023789faac3a470453de179b8ca13a58961519f8fae80d4e861297021a3d69a7',
    'VASARI_MR_featurekey.pdf':'60b54746c519e2431c9d4f2983e4adb3c150261aa44557db743ccd10f81eff96',
}


def normalize_id(value):
    return str(value).strip().upper().replace('_','-')


def decode(value,positive,negative):
    text=str(value).strip()
    if not re.fullmatch(r'\d+(?:\.0)?',text):
        return 'unknown','missing_or_textual'
    code=int(float(text))
    if code in positive:
        return 'positive','explicit_source_code'
    if code in negative:
        return 'negative','explicit_source_code'
    if code in {0,1,9}:
        return 'unknown','not_applicable_missing_or_indeterminate'
    return 'unknown','unsupported_source_code'


def write_csv(path,rows,fields):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_links(source_ids,mapping,registry):
    """Exact normalized source-ID joins only; malformed/ambiguous IDs quarantined."""
    by_id={}
    for _,row in mapping.iterrows():
        local=normalize_id(row['Local ID '])
        if local.startswith('TCGA-'):
            by_id.setdefault(local,[]).append(row['BraTS2023'])
    splits=dict(zip(registry.patient_group,registry.split))
    links=[]
    for source_id in source_ids:
        source_id=normalize_id(source_id)
        candidates=by_id.get(source_id,[])
        malformed=not bool(re.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}',source_id))
        # Never silently correct a participant suffix; possible reserved aliases
        # are protected even when their identity is unresolved.
        possible=by_id.get(source_id[:-1],[]) if malformed and source_id.endswith('A') else []
        protected=any(splits.get(c.rsplit('-',1)[0])=='locked_test' for c in candidates+possible)
        unique=len(candidates)==1 and not malformed
        case=candidates[0] if unique else ''
        group=case.rsplit('-',1)[0] if case else ''
        split=splits.get(group,'outside_existing_registry') if unique else 'unmapped'
        status='excluded_reserved' if protected else ('quarantined_identity' if malformed or len(candidates)>1 else ('exact_subject_match' if unique else 'unmatched'))
        links.append(dict(source_id=source_id,case_id=case,patient_group=group,
            local_split=split,link_status=status,eligible_content_audit=not protected and status!='quarantined_identity',
            exact_mapping_candidates=len(candidates)))
    return links


def inspect_images(case,root):
    import nibabel as nib
    import numpy as np
    scans=[]
    paths={s:root/case/f'{case}-{s}.nii.gz' for s in ('t1n','t1c','t2w','t2f','seg')}
    images={}
    errors=[]
    for sequence,path in paths.items():
        if not path.is_file():
            errors.append('missing:'+sequence)
            continue
        try:
            images[sequence]=nib.load(str(path))
        except (OSError,ValueError) as exc:
            errors.append('unreadable_header:'+sequence+':'+type(exc).__name__)
    reference=images.get('t1n')
    geometry_ok=reference is not None and len(images)==5
    for sequence,image in images.items():
        if reference is not None and (image.shape!=reference.shape or not np.allclose(image.affine,reference.affine,atol=1e-4)):
            geometry_ok=False
            errors.append('grid_mismatch:'+sequence)
    for sequence,path in paths.items():
        scans.append(dict(case_id=case,sequence=sequence,image_path=str(path),exists=path.is_file(),
            header_readable=sequence in images,all_grids_match=bool(geometry_ok),
            annotation_to_exam_status='subject_match_only; exact_scan_timepoint_unverified'))
    return scans,dict(available_mri_sequences=sum(s in images for s in ('t1n','t1c','t2w','t2f')),
        mask_header_readable='seg' in images,header_geometry_ok=bool(geometry_ok),header_errors='|'.join(errors))


def audit(args):
    import pandas as pd
    for name,expected in SOURCE_HASHES.items():
        if hashlib.sha256((args.root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Changed source: {name}')
    source=pd.read_csv(args.root/'TCGA_vasari_INFO.csv',dtype=str,keep_default_na=False).rename(columns={'Unnamed: 0':'source_id'})
    source['source_id']=source.source_id.map(normalize_id)
    if source.source_id.duplicated().any():
        raise ValueError('Duplicate source patient ID')
    mapping=pd.read_excel(args.mapping,dtype=str).fillna('')
    registry=pd.read_csv(args.patients,dtype=str)
    links=build_links(source.source_id,mapping,registry)
    by_id={r['source_id']:r for r in links}
    # Do not decode or summarize feature values for protected/ambiguous cases.
    safe=source[source.source_id.map(lambda s:by_id[s]['eligible_content_audit'])].copy()
    labels,scan_rows=[],[]
    for row in links:
        if row['link_status']=='exact_subject_match':
            scans,checks=inspect_images(row['case_id'],args.mri)
            scan_rows.extend(scans)
            row.update(checks)
    fields=['patient_id','region','sequence','pooling']
    cache=pd.read_csv(args.features,usecols=fields) if args.features.is_file() else pd.DataFrame(columns=fields)
    cache_rows=[]
    for row in links:
        if row['link_status']!='exact_subject_match':
            continue
        cached=cache[cache.patient_id==row['case_id']]
        cache_rows.append(dict(case_id=row['case_id'],local_split=row['local_split'],cache_rows=len(cached),
            cached_sequences='|'.join(sorted(cached.sequence.unique())),
            cached_regions='|'.join(sorted(cached.region.unique())),
            cached_pooling='|'.join(sorted(cached.pooling.unique()))))
    for _,row in safe.iterrows():
        link=by_id[row.source_id]
        for target,(field,positive,negative) in TARGETS.items():
            status,reason=decode(row[field],positive,negative)
            labels.append(dict(source_id=row.source_id,case_id=link['case_id'],patient_group=link['patient_group'],
                local_split=link['local_split'],link_status=link['link_status'],target=target,field=field,
                raw_code=row[field],candidate_label=status,reason=reason,
                label_status='expert_reported_patient_level; annotation_to_exam_mapping_pending'))
    coverage=[]
    for subset in ('nonreserved_annotations','local_candidate','existing_development','additional_local'):
        eligible=[r for r in labels if subset=='nonreserved_annotations' or
            subset=='local_candidate' and r['link_status']=='exact_subject_match' or
            subset=='existing_development' and r['local_split']=='development' or
            subset=='additional_local' and r['link_status']=='exact_subject_match' and r['local_split']=='outside_existing_registry']
        for target in TARGETS:
            count=Counter(r['candidate_label'] for r in eligible if r['target']==target)
            coverage.append(dict(subset=subset,target=target,patients=sum(count.values()),
                **{s:count[s] for s in ('positive','negative','unknown')}))
    site_by_case=dict(zip(mapping.BraTS2023,mapping['Site No (represents the originating institution)']))
    site_counts=Counter((site_by_case.get(r['case_id'],''),r['target'],r['candidate_label'])
        for r in labels if r['local_split']=='development')
    site_rows=[dict(site=key[0],target=key[1],candidate_label=key[2],patients=count)
               for key,count in sorted(site_counts.items())]
    raw=[]
    for field in [c for c in safe if re.fullmatch(r'f\d+',c)]:
        for value,count in safe[field].value_counts(dropna=False).items():
            raw.append(dict(field=field,raw_code=value,nonreserved_nonquarantined_patients=int(count)))
    args.output.mkdir(parents=True,exist_ok=True)
    link_fields=list(dict.fromkeys(k for row in links for k in row))
    write_csv(args.output/'case_inventory.csv',links,link_fields)
    write_csv(args.output/'candidate_labels.csv',labels,list(labels[0]))
    write_csv(args.output/'coverage.csv',coverage,list(coverage[0]))
    write_csv(args.output/'raw_code_counts.csv',raw,list(raw[0]))
    write_csv(args.output/'development_site_counts.csv',site_rows,
        ['site','target','candidate_label','patients'])
    write_csv(args.output/'candidate_scan_manifest.csv',scan_rows,list(scan_rows[0]) if scan_rows else ['case_id'])
    write_csv(args.output/'cache_coverage.csv',cache_rows,list(cache_rows[0]) if cache_rows else ['case_id'])
    summary=dict(source_patients=len(source),source_feature_columns=len(source.columns)-1,
        link_status_counts=dict(Counter(r['link_status'] for r in links)),
        exact_matches_by_existing_split=dict(Counter(r['local_split'] for r in links if r['exact_mapping_candidates']==1 and r['case_id'])),
        screened_nonreserved_nonquarantined_patients=len(safe),
        local_candidates_with_four_mri_sequences=sum(r.get('available_mri_sequences')==4 for r in links),
        local_candidates_with_matching_image_mask_grids=sum(r.get('header_geometry_ok',False) for r in links),
        local_candidates_with_cached_features=sum(r['cache_rows']>0 for r in cache_rows),
        existing_development_site_groups=len({r['site'] for r in site_rows}),
        source_missingness={field:int(safe[field].eq('').sum()) for field in ('f4','f13','f16')},
        unsupported_decoded_values=sum(r['reason']=='unsupported_source_code' for r in labels),
        annotation_to_exam_mapping='Unresolved: exact patient ID does not prove same acquisition/timepoint.',
        ready_for_model_training=False,coverage=coverage,
        limitations=['Protected cases excluded before concept decoding; no reserved model evaluation.',
            'One malformed participant ID quarantined rather than silently corrected.',
            'Public expert scores are patient-level, not region-level concept annotations.',
            'Release has 188 rows; associated paper analyzes 165. These cohorts are not assumed identical.',
            'No new controlled MRI downloaded; original DICOM remains controlled-access.',
            'Local header/grid checks do not establish image quality, preprocessing fidelity or scan identity.',
            'Only glioma; does not establish MEN/MET performance or pretraining independence.'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def download(root):
    root.mkdir(parents=True,exist_ok=True)
    files=[]
    for name,url in SOURCES.items():
        content=subprocess.run(['curl','--fail','--location','--silent','--show-error',
            '--max-time','90',url],capture_output=True,check=True).stdout
        (root/name).write_bytes(content)
        files.append(dict(file=name,url=url,bytes=len(content),sha256=hashlib.sha256(content).hexdigest()))
    (root/'provenance.json').write_text(json.dumps(dict(files=files),indent=2)+'\n')
    print(json.dumps(files,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/tcga_vasari'))
    p.add_argument('--download',action='store_true')
    p.add_argument('--output',type=Path,default=Path('outputs/tcga_vasari_audit'))
    p.add_argument('--mapping',type=Path,default=Path('data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx'))
    p.add_argument('--patients',type=Path,default=Path('data/phase1_necrosis_reviewed/patients.csv'))
    p.add_argument('--mri',type=Path,default=Path('data/brats2023_gli/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData'))
    p.add_argument('--features',type=Path,default=Path('outputs/phase1_v1_features/features.csv'))
    args=p.parse_args()
    if args.download:
        download(args.root)
    else:
        audit(args)


if __name__=='__main__':
    main()
