"""Exploratory, development-only enhancement probe. No reserved-set predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Paths are relative to the repository, so commands work from any directory.
# Patient-level files stay under ignored outputs/ rather than being published.
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/enhancement_pilot_v1'
IMAGES = ROOT / 'data/brats2023_gli/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData'
# Fixed experiment choices: T1n is before contrast; T1c is after contrast.
# Enhancement means tissue becomes brighter after contrast, not a tumor diagnosis.
# mean_tokens averages BrainIAC features across spatial patches of each scan.
PROTOCOL = dict(target='VASARI F4: 1 absent, 2/3 present', region='whole_brain',
                pooling='mean_tokens', sequences=['T1n', 'T1c'],
                outer_folds=5, inner_folds=3, seed=42, C=[0.001, 0.01, 0.1, 1.0],
                site_sensitivity_C=0.01,
                limitations=['Exploratory development data, not independent test',
                             'Original MRI series unverified despite matching examination date',
                             'Pretraining patient overlap unresolved',
                             'Bootstrap intervals condition on fitted out-of-fold predictions'])


def checked_splits(x, y, groups, folds, seed):
    # A fold is a held-out group of patients. Stratification tries to balance
    # positive/negative labels; grouping keeps every scan of one patient together.
    splits = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups))
    for train, valid in splits:
        if set(groups[train]) & set(groups[valid]):
            raise ValueError('Patient leakage between folds')
        if len(np.unique(y[train])) != 2 or len(np.unique(y[valid])) != 2:
            raise ValueError('A fold lacks both classes; do not silently discard it')
    return splits


def pipeline(C=1.0):
    # Logistic regression learns a weighted combination of MRI feature numbers.
    # C controls regularization: smaller C penalizes large weights more strongly.
    # StandardScaler learns training-feature means and standard deviations.
    # Scaling is fitted inside each training fold, including inner tuning folds.
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=42))


def scores(y, p):
    # y contains known 0/1 labels; p contains predicted enhancement probabilities.
    # AUROC measures ranking (0.5 chance, 1 perfect). Average precision summarizes
    # positive-case retrieval; its baseline depends on positive-case prevalence.
    # Brier score measures squared probability error (lower is better).
    # A site with only one class has no meaningful AUROC: record None, not zero.
    result = dict(n=len(y), positives=int(sum(y)), negatives=int(len(y)-sum(y)),
                  auroc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
                  average_precision=float(average_precision_score(y, p)) if sum(y) else None,
                  brier=float(brier_score_loss(y, p)))
    # Bootstrap: resample patient predictions to estimate uncertainty. Models are
    # NOT retrained here, so this interval omits some training/tuning uncertainty.
    # With tiny sites, even an apparently narrow interval can be misleading.
    rng = np.random.default_rng(42)
    aucs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], p[i]))
    result['auroc_bootstrap_95_ci'] = np.quantile(aucs, [.025, .975]).tolist() if aucs else None
    return result


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    # These inputs come from earlier audits: fixed patient splits, examination
    # matches, expert concept labels, and the BraTS-to-original-patient mapping.
    registry = pd.read_csv(ROOT/'data/phase1_necrosis_reviewed/patients.csv')
    dates = pd.read_csv(ROOT/'outputs/fomo_public_review/examination_date_checks.csv')
    labels = pd.read_csv(ROOT/'outputs/tcga_vasari_audit/candidate_labels.csv')
    mapping = pd.read_excel(ROOT/'data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx')
    # Admit development patients with an agreeing date and one matching study.
    # This supports the examination match but does not verify the original series.
    selected = dates[dates.local_split.eq('development') & dates.study_date_agrees.eq(True)
                     & dates.matching_study_identifiers.eq(1)].copy()
    labels = labels[labels.target.eq('enhancement_present')]
    selected = selected.merge(labels[['case_id', 'source_id', 'candidate_label']],
                              on=['case_id', 'source_id'], validate='one_to_one')
    # Labels are the supervised learning answers: present=1 and absent=0.
    # Unknown labels remain missing and are rejected by the cohort checks below.
    selected['y'] = selected.candidate_label.map({'positive': 1, 'negative': 0})
    selected['patient_group'] = selected.case_id.str.rsplit('-', n=1).str[0]
    # Hospital site is used only to define the separate site-held-out evaluation.
    # It is never included in the MRI feature vector given to the classifier.
    site_col = 'Site No (represents the originating institution)'
    selected = selected.merge(mapping.loc[mapping.BraTS2023.isin(selected.case_id), ['BraTS2023', site_col]].rename(columns={
        'BraTS2023': 'case_id', site_col: 'site'}), on='case_id', validate='one_to_one')
    reserved = registry[registry.split.eq('locked_test')]
    # Fail instead of silently changing the agreed cohort or reusing a patient.
    # Check both local patient stems and available original TCGA identifiers.
    if len(selected) != 29 or selected.y.sum() != 14 or selected.y.isna().any():
        raise ValueError('Prespecified cohort changed; review before training')
    if selected.patient_group.duplicated().any() or selected.source_id.duplicated().any():
        raise ValueError('Duplicate patient in cohort')
    if not set(selected.case_id) <= set(registry.loc[registry.split.eq('development'), 'patient_id']):
        raise ValueError('Nondevelopment case selected')
    if set(selected.patient_group) & set(reserved.patient_group):
        raise ValueError('Reserved patient alias overlap')
    reserved_sources = set(mapping.loc[mapping.BraTS2023.isin(reserved.patient_id), 'Local ID ']
                           .dropna().str.upper().str.strip())
    if set(selected.source_id) & reserved_sources:
        raise ValueError('Reserved TCGA source overlap')
    # Save the planned settings before fitting; refuse to overwrite a different
    # protocol in the same experiment folder. A changed protocol needs a new version.
    protocol_path = OUT/'protocol.json'
    serialized = json.dumps(PROTOCOL, indent=2)
    if protocol_path.exists() and protocol_path.read_text() != serialized:
        raise ValueError('Existing protocol differs; use a separate version')
    protocol_path.write_text(serialized)
    selected.to_csv(OUT/'cohort.csv', index=False)
    # Read reserved images for duplicate detection only: no labels or predictions.
    hashes, manifest = [], []
    cases = [(c, 'development') for c in selected.case_id] + [(c, 'locked_test') for c in reserved.patient_id]
    for case, split in cases:
        for sequence, suffix in [('T1n', 't1n'), ('T1c', 't1c')]:
            path = IMAGES/case/f'{case}-{suffix}.nii.gz'
            image = nib.load(path)
            array = image.get_fdata(dtype=np.float32)
            if array.ndim != 3 or not np.isfinite(array).all() or not np.any(array):
                raise ValueError(f'Invalid MRI: {case} {sequence}')
            # Hash decoded voxel values, not compressed file bytes: gzip metadata
            # can differ even when image arrays are identical. This detects exact
            # duplicates, not near-duplicates or every possible hidden patient alias.
            h = hashlib.sha256(str(array.shape).encode()+array.tobytes()).hexdigest()
            hashes.append(dict(case_id=case, split=split, sequence=sequence, voxel_sha256=h))
            # Only development scans enter the feature-extraction manifest.
            # Reserved images are never forwarded to BrainIAC by this experiment.
            if split == 'development':
                manifest.append(dict(patient_id=case, region='whole_brain', sequence=sequence,
                                     image_path=str(path), mask_path='', mask_labels=''))
    hashes = pd.DataFrame(hashes)
    duplicates = hashes[hashes.voxel_sha256.duplicated(keep=False)]
    hashes.to_csv(OUT/'duplicate_audit.csv', index=False)
    if len(duplicates) and duplicates.split.eq('development').any():
        raise ValueError('Exact duplicate MRI involving development cohort; investigate')
    pd.DataFrame(manifest).to_csv(OUT/'manifest.csv', index=False)
    (OUT/'leakage_checks.json').write_text(json.dumps(dict(
        selected_patients=len(selected), reserved_patients=len(reserved),
        voxel_arrays_checked=len(hashes), exact_duplicate_arrays=len(duplicates),
        patient_and_source_overlap=0, reserved_use='voxel checksum QC only',
        pretraining_overlap='unresolved', exact_series='unverified'), indent=2))
    # File fingerprints let run() reject prepared inputs that changed afterward.
    # They detect changes; they do not prove that an annotation is clinically correct.
    snapshot = {name: hashlib.sha256((OUT/name).read_bytes()).hexdigest()
                for name in ['cohort.csv', 'manifest.csv', 'duplicate_audit.csv', 'leakage_checks.json']}
    (OUT/'prepared_hashes.json').write_text(json.dumps(snapshot, indent=2))
    print('Prepared 29 patients / 58 scans; patient, source alias and exact voxel duplicate checks passed.')


def run():
    # Require the saved protocol, prepared inputs and extractor version to agree
    # with this run. Existing experiment results remain historical records.
    if json.loads((OUT/'protocol.json').read_text()) != PROTOCOL:
        raise ValueError('Protocol mismatch')
    for name, expected in json.loads((OUT/'prepared_hashes.json').read_text()).items():
        if hashlib.sha256((OUT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Prepared input changed: ' + name)
    extraction = json.loads((OUT/'features/extraction.json').read_text())
    if extraction['extractor_sha256'] != hashlib.sha256((ROOT/PROTOCOL.get('extractor_script', 'scripts/extract.py')).read_bytes()).hexdigest():
        raise ValueError('Extractor changed since caching')
    cohort = pd.read_csv(OUT/'cohort.csv')
    features = pd.read_csv(OUT/'features/features.csv')
    failures = json.loads((OUT/'features/failures.json').read_text())
    if failures:
        raise ValueError('Feature extraction failures; do not silently drop patients')
    # Use the prespecified region and pooling only. Each sequence
    # contributes a fixed feature vector; no encoder weights are trained.
    features = features[features.pooling.eq(PROTOCOL.get('pooling', 'mean_tokens')) & features.region.eq(PROTOCOL['region'])]
    feature_dim = PROTOCOL.get('feature_dim', 768)
    columns = [f'feature_{i}' for i in range(feature_dim)]
    blocks = []
    for seq in PROTOCOL['sequences']:
        block = features[features.sequence.eq(seq)].set_index('patient_id')
        if block.index.duplicated().any() or set(block.index) != set(cohort.case_id):
            raise ValueError('Feature cohort mismatch')
        # Explicitly align patient order across sequences before concatenation.
        # Otherwise features from different patients could accidentally be paired.
        blocks.append(block.loc[cohort.case_id, columns].to_numpy())
    # One row per patient: [precontrast features, postcontrast features].
    # x is the classifier input; y below is the expert enhancement target.
    x = np.concatenate(blocks, axis=1)
    if x.shape != (29, 2 * feature_dim) or not np.isfinite(x).all():
        raise ValueError('Invalid paired features')
    y = cohort.y.to_numpy(dtype=int)
    groups = cohort.source_id.to_numpy()
    predictions = np.full(len(y), np.nan)
    memberships, choices = [], []
    # Nested cross-validation separates tuning from assessment:
    # inner folds choose C using only the outer training patients; the outer
    # validation patients are used only for predictions after that choice.
    for fold, (train, valid) in enumerate(checked_splits(x, y, groups, 5, 42)):
        inner = checked_splits(x[train], y[train], groups[train], 3, 100+fold)
        # Save patient membership so the split separation can be inspected later.
        # Inner indices refer to the outer training subset, hence train[it]/[iv].
        for inner_fold, (it, iv) in enumerate(inner):
            for indices, role in [(train[it], 'inner_train'), (train[iv], 'inner_valid')]:
                memberships.extend(dict(outer_fold=fold, inner_fold=inner_fold,
                                        patient_id=cohort.case_id.iloc[i], role=role) for i in indices)
        memberships.extend(dict(outer_fold=fold, inner_fold=-1,
                                patient_id=cohort.case_id.iloc[i], role='outer_valid') for i in valid)
        search = GridSearchCV(pipeline(), {'logisticregression__C': PROTOCOL['C']},
                              scoring='roc_auc', cv=inner, n_jobs=1, error_score='raise')
        # GridSearchCV refits the chosen pipeline on all outer training patients.
        # [:, 1] selects the probability for enhancement present (class 1).
        search.fit(x[train], y[train])
        predictions[valid] = search.predict_proba(x[valid])[:, 1]
        choices.append(dict(fold=fold, C=search.best_params_['logisticregression__C']))
    # Separate sensitivity check: leave an entire hospital out at a time.
    # C is fixed in advance here; this is not the same tuning procedure as above.
    # It checks transfer across sites, which may differ in scanners or patients.
    site_predictions = np.full(len(y), np.nan)
    site_results = {}
    for train, valid in LeaveOneGroupOut().split(x, y, cohort.site):
        if len(np.unique(y[train])) != 2:
            raise ValueError('Site training set has one class')
        model = pipeline(PROTOCOL['site_sensitivity_C']).fit(x[train], y[train])
        site_predictions[valid] = model.predict_proba(x[valid])[:, 1]
        site_results[str(cohort.site.iloc[valid[0]])] = scores(y[valid], site_predictions[valid])
    if not np.isfinite(predictions).all() or not np.isfinite(site_predictions).all():
        raise ValueError('Missing predictions')
    # Pooled scores combine predictions from different held-out folds/models.
    # They are development estimates, not independent test-set performance.
    result = dict(protocol=PROTOCOL, primary_patient_grouped_nested_cv=scores(y, predictions),
                  site_held_out_pooled=scores(y, site_predictions), per_site=site_results,
                  selected_C=choices, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # Aggregate metrics, fold membership and patient probabilities remain local.
    # A probability here is not a clinically validated or calibrated LLM input.
    (OUT/'results.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(memberships).to_csv(OUT/'fold_membership.csv', index=False)
    cohort.assign(oof_probability=predictions, site_oof_probability=site_predictions).to_csv(
        OUT/'predictions.csv', index=False)
    print(json.dumps(result, indent=2))


# Two stages: prepare first, extract scans with scripts/extract.py, then run.
# run trains concept heads only; it does not build or call an LLM.
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else run()
