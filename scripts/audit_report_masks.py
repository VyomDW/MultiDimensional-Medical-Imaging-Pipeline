"""Development-only comparison of report necrosis labels with BraTS label-1 volume."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, cohen_kappa_score, roc_auc_score


def main():
    out = Path('outputs/jade_audit')
    out.mkdir(exist_ok=True, parents=True)
    prepared = Path('data/phase1_necrosis_reviewed')
    patients = pd.read_csv(prepared/'patients.csv')
    dev = set(patients.loc[patients.split == 'development', 'patient_id'])
    labels = pd.read_csv(prepared/'labels_silver.csv', dtype={'label': str})
    labels = labels[(labels.concept == 'necrosis') & labels.patient_id.isin(dev)]
    scans = pd.read_csv(prepared/'scans.csv').drop_duplicates('patient_id')
    data = labels.merge(scans[['patient_id', 'mask_path']], on='patient_id', validate='one_to_one')
    volumes = []
    for row in data.itertuples():
        mask = nib.load(row.mask_path)
        array = mask.get_fdata()
        count = int((array == 1).sum())
        volumes.append({'patient_id': row.patient_id, 'label1_voxels': count,
                        'label1_volume_ml': count * abs(np.linalg.det(mask.affine[:3, :3])) / 1000,
                        'mask_label1_present': int(count > 0)})
    data = data.merge(pd.DataFrame(volumes), on='patient_id', validate='one_to_one')
    data.to_csv(out/'necrosis_report_mask_cases.csv', index=False)
    known = data[data.label.isin(['0', '1'])].copy()
    y, prediction = known.label.astype(int), known.mask_label1_present
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    mismatch = known[y != prediction]
    mismatch.to_csv(out/'necrosis_mask_disagreements.csv', index=False)
    review = pd.read_csv('outputs/phase1_review/report_label_review.csv', dtype=str).fillna('')
    review = review[review.concept == 'necrosis'].copy()
    review['reviewed_label'] = review.reviewed_label.str.strip()
    review = review[review.reviewed_label.ne('')]
    counts = review.groupby(['label', 'reviewed_label']).size()
    summary = {'scope': '202 development patients, reserved patients excluded',
               'source': '257 clinician-written ReportX reports, clinical.txt',
               'eligible': len(known), 'unknown': int((data.label == 'unknown').sum()),
               'confusion_report_rows_mask_columns_0_1': matrix.tolist(),
               'agreement': float((y == prediction).mean()),
               'cohen_kappa': float(cohen_kappa_score(y, prediction)),
               'label1_volume_auroc': float(roc_auc_score(y, known.label1_volume_ml)),
               'disagreements': len(mismatch),
               'by_report_label': {str(k): {'n': len(g),
                                           'mask_present': int(g.mask_label1_present.sum()),
                                           'volume_ml_median': float(g.label1_volume_ml.median())}
                                   for k, g in known.groupby('label')},
               'review_transition_counts': {f'{a}->{b}': int(n) for (a, b), n in counts.items()},
               'sampling_caution': '30 deliberately stratified review rows, including 10 unknowns; not a random error-rate estimate.',
               'interpretation': 'Label-1 presence is an explicit comparator. Neither masks nor report-derived labels adjudicate disagreements here.'}
    (out/'report_mask_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
