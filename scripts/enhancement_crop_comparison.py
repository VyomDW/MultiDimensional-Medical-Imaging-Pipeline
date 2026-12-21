"""Secondary expert-mask tumor-context experiment on the original 29 patients."""
import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import enhancement_pilot as pilot

BASE = pilot.OUT
OUT = pilot.ROOT / 'outputs/enhancement_crop_v1'
PROTOCOL = copy.deepcopy(pilot.PROTOCOL)
PROTOCOL.update(region='whole_tumor', margin_mm=5, mask_labels='1|2|3',
                comparison='Secondary comparison after viewing whole-brain results',
                localization='Expert mask bounding box; oracle localization, not automated')
PROTOCOL['limitations'].append('Expert segmentation can encode enhancement-related information')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    # Reuse the sealed original cohort and order: never search for a better subset.
    for name, expected in json.loads((BASE/'prepared_hashes.json').read_text()).items():
        if digest(BASE/name) != expected:
            raise ValueError('Original prepared input changed: ' + name)
    cohort = pd.read_csv(BASE/'cohort.csv')
    registry = pd.read_csv(pilot.ROOT/'data/phase1_necrosis_reviewed/patients.csv')
    if not set(cohort.case_id) <= set(registry.loc[registry.split.eq('development'), 'patient_id']):
        raise ValueError('Crop cohort contains nondevelopment patients')
    manifest = pd.read_csv(BASE/'manifest.csv').fillna('')
    # The region changes, but the sequence pairing and all 29 patients stay fixed.
    if len(manifest) != 58 or set(manifest.patient_id) != set(cohort.case_id):
        raise ValueError('Original scan manifest mismatch')
    mask_audit = []
    for i, row in manifest.iterrows():
        mask_path = Path(row.image_path).parent / f'{row.patient_id}-seg.nii.gz'
        mask, image = nib.load(mask_path), nib.load(row.image_path)
        array = mask.get_fdata(dtype=np.float32)
        if mask.shape != image.shape or not np.allclose(mask.affine, image.affine, atol=1e-4):
            raise ValueError('Mask and image geometry differ')
        if not np.isfinite(array).all() or not set(np.unique(array)) <= {0, 1, 2, 3}:
            raise ValueError('Unexpected segmentation labels')
        if not np.isin(array, [1, 2, 3]).any():
            raise ValueError('Empty tumor mask')
        # Use ALL tumor labels together, never just the enhancing-tumor label.
        # extract.py crops a bounding box plus 5 mm, retains surrounding intensities,
        # and resizes to the same 96-cubed input. It does not zero non-tumor voxels.
        manifest.loc[i, ['region', 'mask_path', 'mask_labels']] = [
            'whole_tumor', str(mask_path), '1|2|3']
        mask_audit.append(dict(patient_id=row.patient_id, sequence=row.sequence,
                               mask_sha256=digest(mask_path)))
    OUT.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(PROTOCOL, indent=2)
    if (OUT/'protocol.json').exists() and (OUT/'protocol.json').read_text() != serialized:
        raise ValueError('Existing crop protocol differs')
    (OUT/'protocol.json').write_text(serialized)
    for name in ['cohort.csv', 'duplicate_audit.csv', 'leakage_checks.json']:
        shutil.copyfile(BASE/name, OUT/name)
    manifest.to_csv(OUT/'manifest.csv', index=False)
    pd.DataFrame(mask_audit).to_csv(OUT/'mask_audit.csv', index=False)
    # Seal the baseline predictions and fold membership before fitting crops.
    snapshot = {name: digest(OUT/name) for name in [
        'cohort.csv', 'manifest.csv', 'duplicate_audit.csv', 'leakage_checks.json', 'mask_audit.csv']}
    (OUT/'prepared_hashes.json').write_text(json.dumps(snapshot, indent=2))
    (OUT/'baseline_hashes.json').write_text(json.dumps({name: digest(BASE/name)
        for name in ['predictions.csv', 'fold_membership.csv', 'results.json']}, indent=2))
    print('Prepared 58 tumor-context scans; same development patients; no reserved scans read.')


def compare():
    for name, expected in json.loads((OUT/'baseline_hashes.json').read_text()).items():
        if digest(BASE/name) != expected:
            raise ValueError('Baseline changed after crop preparation')
    extraction = json.loads((OUT/'features/extraction.json').read_text())
    baseline_extraction = json.loads((BASE/'features/extraction.json').read_text())
    # The encoder checkpoint, preprocessing code and device must match the baseline.
    for key in ['checkpoint_sha256', 'extractor_sha256', 'encoding', 'device', 'torch', 'pooling']:
        if extraction[key] != baseline_extraction[key]:
            raise ValueError('Extraction setting differs from baseline: ' + key)
    if extraction['margin_mm'] != PROTOCOL['margin_mm']:
        raise ValueError('Crop margin differs from protocol')
    # Reuse exactly the original fitting implementation, seeds and C grid.
    pilot.OUT, pilot.PROTOCOL = OUT, PROTOCOL
    pilot.run()
    baseline = pd.read_csv(BASE/'predictions.csv')
    crop = pd.read_csv(OUT/'predictions.csv')
    pd.testing.assert_frame_equal(baseline.drop(columns=['oof_probability', 'site_oof_probability']),
                                  crop.drop(columns=['oof_probability', 'site_oof_probability']))
    pd.testing.assert_frame_equal(pd.read_csv(BASE/'fold_membership.csv'),
                                  pd.read_csv(OUT/'fold_membership.csv'))
    # Paired bootstrap samples the SAME patients for both methods. It estimates
    # uncertainty of the difference, conditional on these already-fitted models.
    y = crop.y.to_numpy()
    result = dict(same_patients_and_folds=True, n=len(y), protocol=PROTOCOL, comparisons={})
    for name in ['oof_probability', 'site_oof_probability']:
        a, b = baseline[name].to_numpy(), crop[name].to_numpy()
        rng = np.random.default_rng(42)
        differences = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                differences.append(roc_auc_score(y[i], b[i])-roc_auc_score(y[i], a[i]))
        result['comparisons'][name] = dict(
            whole_brain_auroc=roc_auc_score(y, a), crop_auroc=roc_auc_score(y, b),
            crop_minus_whole_brain=roc_auc_score(y, b)-roc_auc_score(y, a),
            paired_bootstrap_95_ci=np.quantile(differences, [.025, .975]).tolist())
    result['comparison_script_sha256'] = digest(__file__)
    (OUT/'comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else compare()
