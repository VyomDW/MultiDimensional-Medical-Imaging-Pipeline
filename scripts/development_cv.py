"""Exploratory nested CV of SILVER concept labels on DEVELOPMENT patients only."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from probe import evaluate

# Chosen for anatomical/sequence relevance before viewing performance.
PRIMARY = {'cystic_component': ('whole_tumor', 'FLAIR'),
           'necrosis': ('whole_tumor', 'T1c'),
           'midline_shift': ('whole_brain', 'FLAIR')}


def nested_predictions(x, y, categorical=False, groups=None, *, classifier='logistic'):
    if min(np.bincount(y)) < 10:
        raise ValueError('Too few minority cases for this 5x3 nested-CV protocol.')
    predictions = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1)
    selections = []
    outer = (StratifiedKFold(5, shuffle=True, random_state=42) if groups is None else
             StratifiedGroupKFold(4, shuffle=True, random_state=42))
    for fold, (train, val) in enumerate(outer.split(x, y, groups)):
        transform = OneHotEncoder(handle_unknown='ignore') if categorical else StandardScaler()
        if classifier == 'rbf_svm':
            pipe = make_pipeline(transform, SVC(kernel='rbf'))
            grid = {'svc__C': [.01, .1, 1, 10, 100],
                    'svc__gamma': np.array([.1, 1, 10]) / x.shape[1]}
        else:
            pipe = make_pipeline(transform, LogisticRegression(max_iter=3000, random_state=42))
            grid = {'logisticregression__C': [.01, .1, 1, 10]}
        inner = (StratifiedKFold(3, shuffle=True, random_state=100+fold) if groups is None else
                 StratifiedGroupKFold(3, shuffle=True, random_state=100+fold))
        inner_groups = groups[train] if groups is not None else None
        inner_splits = list(inner.split(x[train], y[train], inner_groups))
        for inner_train, inner_val in inner_splits:
            if min(len(np.unique(y[train][i])) for i in [inner_train, inner_val]) != 2:
                raise ValueError('Single-class inner fold; protocol needs revision before fitting.')
        if groups is not None and set(groups[train]) & set(groups[val]):
            raise ValueError('Site leakage.')
        search = GridSearchCV(pipe, grid,
                              cv=inner_splits,
                              scoring='roc_auc', n_jobs=1, error_score='raise')
        search.fit(x[train], y[train])
        predictions[val] = (search.decision_function(x[val]) if classifier == 'rbf_svm'
                            else search.predict_proba(x[val])[:, 1])
        fold_ids[val] = fold
        selections.append({'fold': fold, **{key.split('__')[1]: value
                                           for key, value in search.best_params_.items()},
                           'train_n': len(train), 'validation_n': len(val)})
    if not np.isfinite(predictions).all():
        raise ValueError('Incomplete cross-validation predictions.')
    return predictions, fold_ids, selections


def mask_features(manifest):
    rows = []
    for row in manifest.drop_duplicates('patient_id').itertuples():
        image = nib.load(row.mask_path)
        mask = image.get_fdata()
        coords = np.array(np.where(mask > 0))
        total = (mask > 0).sum()
        if not total:
            raise ValueError('Empty tumor mask.')
        spans = (coords.max(1)-coords.min(1)+1)/np.array(mask.shape)
        center = coords.mean(1)/np.array(mask.shape)
        vector = [np.log1p(total*np.prod(image.header.get_zooms())),
                  *((mask == label).sum()/total for label in [1, 2, 3]), *spans, *center]
        rows.append({'patient_id': row.patient_id,
                     **{f'mask_{i}': float(v) for i, v in enumerate(vector)}})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', default='data/phase1_v3')
    parser.add_argument('--features', default='outputs/phase1_v1_features/features.csv')
    parser.add_argument('--mapping', default='data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx')
    parser.add_argument('--output', default='outputs/development_v1')
    parser.add_argument('--concept', choices=PRIMARY)
    parser.add_argument('--classifier', choices=['logistic', 'rbf_svm'], default='logistic')
    parser.add_argument('--site-heldout', action='store_true',
                        help='Hold sites out in outer and inner CV for each selected concept.')
    args = parser.parse_args()
    prep, out = Path(args.prepared), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out/'runner_snapshot.py')
    patients = pd.read_csv(prep/'patients.csv')
    if patients.patient_group.duplicated().any():
        raise ValueError('Use one examination per patient before this protocol.')
    dev = patients.loc[patients.split == 'development', 'patient_id']
    locked = set(patients.loc[patients.split == 'locked_test', 'patient_id'])
    labels = pd.read_csv(prep/'labels_silver.csv', dtype={'label': str})
    labels = labels[labels.patient_id.isin(dev) & labels.label.isin(['0', '1'])]
    features = pd.read_csv(args.features)
    features = features[features.patient_id.isin(dev)]
    if args.classifier == 'logistic':
        manifest = pd.read_csv(prep/'scans.csv')
        geometry = mask_features(manifest[manifest.patient_id.isin(dev)])
        geometry.to_csv(out/'development_mask_features.csv', index=False)
    mapping = pd.read_excel(args.mapping)
    site_col = 'Site No (represents the originating institution)'
    sites = mapping[['BraTS2023', site_col]].rename(columns={'BraTS2023': 'patient_id', site_col: 'site'})
    sites = sites[sites.patient_id.isin(dev)].copy()
    if sites.patient_id.duplicated().any():
        raise ValueError('Conflicting site mappings for development patients.')
    sites['site'] = sites.site.fillna('unknown').astype(str)
    results = []
    for concept, (region, sequence) in PRIMARY.items():
        if args.concept and concept != args.concept:
            continue
        target = labels[labels.concept == concept][['patient_id', 'label']]
        for variant in ['mean_tokens', 'official_first_token', 'expert_mask', 'site_only']:
            if args.classifier == 'rbf_svm' and variant in ['expert_mask', 'site_only']:
                continue
            if args.site_heldout and variant not in ['mean_tokens', 'expert_mask']:
                continue
            if variant in ['mean_tokens', 'official_first_token']:
                source = features[(features.region == region) & (features.sequence == sequence) & (features.pooling == variant)]
                cols = [c for c in source if c.startswith('feature_')]
            elif variant == 'expert_mask':
                source = geometry
                cols = [c for c in source if c.startswith('mask_')]
            else:
                source, cols = sites, ['site']
            data = target.merge(source, on='patient_id', validate='one_to_one').sort_values('patient_id')
            if len(data) != len(target):
                raise ValueError('Missing eligible patients: do not silently drop failures.')
            if set(data.patient_id) & locked:
                raise ValueError('Locked patient leaked into development.')
            y = data.label.astype(int).to_numpy()
            x = data[cols].to_numpy()
            if variant != 'site_only' and not np.isfinite(x).all():
                raise ValueError('Nonfinite input features.')
            group_values = None
            if args.site_heldout:
                data = data.merge(sites, on='patient_id', validate='one_to_one').sort_values('patient_id')
                x, y = data[cols].to_numpy(), data.label.astype(int).to_numpy()
                group_values = data.site.to_numpy()
            predictions_array, folds, selections = nested_predictions(
                x, y, variant == 'site_only', group_values, classifier=args.classifier)
            scores = evaluate(y, predictions_array, repeats=1000)
            result = dict(concept=concept, variant=variant, region=region, sequence=sequence,
                          classifier=args.classifier,
                          **scores, positive_prevalence=float(y.mean()),
                          hyperparameter_selections=selections, feature_dimensions=len(cols),
                          status='exploratory_development_silver_labels')
            predictions = data[['patient_id', 'label']].copy()
            score_column = 'decision_score' if args.classifier == 'rbf_svm' else 'probability'
            predictions[score_column], predictions['outer_fold'] = predictions_array, folds
            predictions.to_csv(out/f'{concept}_{variant}_oof.csv', index=False)
            results.append(result)
            print(f'{concept} / {variant}: AUROC={scores["auroc"]:.3f}, n={len(y)}, positives={y.sum()}', flush=True)
    metadata = {'protocol': ('4 outer x 3 inner site-grouped stratified CV' if args.site_heldout else
                             '5 outer x 3 inner stratified CV') + ', seed 42; no locked-test predictions',
                'label_status': ('Report-derived labels with review status recorded in the input CSV. '
                                 'Exploratory development evaluation.'),
                'ci_caution': 'Bootstrap of fixed OOF predictions; ignores shared-model dependence and training variation.',
                'pretraining_status': 'BraTS absent from supplement SSL Table 4; QIN/RIDER patient overlap unverified.',
                'inputs_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [prep/'labels_silver.csv', prep/'patients.csv', Path(args.features), Path(__file__)]},
                'results': results}
    (out/'results.json').write_text(json.dumps(metadata, indent=2))
    pd.DataFrame([{k:v for k,v in r.items() if k!='hyperparameter_selections'} for r in results]).to_csv(out/'metrics.csv', index=False)


if __name__ == '__main__':
    main()
