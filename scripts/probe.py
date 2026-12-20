"""Patient-level binary concept probes; no test-set model selection."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(y, p, seed=42, repeats=2000):
    if len(np.unique(y)) != 2:
        raise ValueError('Evaluation requires positive and negative patients.')
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) == 2:
            samples.append(roc_auc_score(y[ix], p[ix]))
    return dict(auroc=float(roc_auc_score(y, p)),
                auroc_ci95=np.quantile(samples, [.025, .975]).tolist(),
                auprc=float(average_precision_score(y, p)),
                n=int(len(y)), positives=int(y.sum()), negatives=int((1-y).sum()),
                bootstrap_valid=len(samples))


def run(args):
    labels = pd.read_csv(args.labels, dtype={'patient_id': str})
    labels = labels.loc[labels.concept == args.concept].copy()
    if labels.patient_id.duplicated().any():
        raise ValueError('Resolve duplicate concept labels before training.')
    # Blank, unknown and uncertain are excluded, never converted to negative.
    labels = labels.loc[labels.label.astype(str).isin(['0', '1', '0.0', '1.0'])]
    labels['label'] = labels.label.astype(float).astype(int)
    features = pd.read_csv(args.features, dtype={'patient_id': str})
    if 'pooling' in features:
        features = features[features.pooling == getattr(args, 'pooling', 'official_first_token')]
    features = features.loc[(features.region == args.region) &
                            (features.sequence == args.sequence)]
    if features.patient_id.duplicated().any():
        raise ValueError('Expected one feature row per patient/region/sequence.')
    split = pd.read_csv(args.splits, dtype={'patient_id': str})
    if split.patient_id.duplicated().any() or not set(split.split) <= {'train', 'val', 'test'}:
        raise ValueError('Split file must assign each patient once to train/val/test.')
    data = features.merge(labels[['patient_id', 'label']], on='patient_id', validate='one_to_one')
    data = data.merge(split, on='patient_id', validate='one_to_one')
    columns = [c for c in features if c.startswith('feature_')]
    if not columns or not np.isfinite(data[columns].to_numpy()).all():
        raise ValueError('Missing or nonfinite features.')
    sets = {s: data.loc[data.split == s] for s in ['train', 'val', 'test']}
    for s, frame in sets.items():
        if frame.label.nunique() != 2:
            raise ValueError(f'{s} needs both classes for this concept; inspect counts/splits.')
    candidates = []
    for c in [.01, .1, 1, 10]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000,
                                                                   random_state=args.seed))
        model.fit(sets['train'][columns], sets['train'].label)
        score = roc_auc_score(sets['val'].label, model.predict_proba(sets['val'][columns])[:, 1])
        candidates.append((score, c, model))
    score, c, model = max(candidates, key=lambda x: x[0])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    result = {'concept': args.concept, 'region': args.region, 'sequence': args.sequence,
              'seed': args.seed, 'selected_C': c, 'validation_auroc': score,
              'selection': 'C chosen on validation; model fit on training only',
              'eligible_patients': len(data), 'feature_dimensions': len(columns)}
    test = sets['test']
    probability = model.predict_proba(test[columns])[:, 1]
    result['test'] = evaluate(test.label.to_numpy(), probability, args.seed)
    result['interpretation'] = 'Provisional concept result; not an automatic project go/no-go.'
    (out / 'metrics.json').write_text(json.dumps(result, indent=2))
    pred = test[['patient_id', 'label']].copy()
    pred['probability'] = probability
    pred.to_csv(out / 'test_predictions.csv', index=False)
    data[['patient_id', 'label', 'split']].to_csv(out / 'included_patients.csv', index=False)
    joblib.dump({'model': model, 'feature_columns': columns}, out / 'probe.joblib')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('split')
    p.add_argument('--patients', required=True, help='CSV: patient_id,stratum; audited/deduplicated patients')
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42)
    p = sub.add_parser('train')
    for name in ['features', 'labels', 'splits', 'concept', 'region', 'sequence', 'output']:
        p.add_argument('--' + name, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pooling', choices=['official_first_token', 'mean_tokens'],
                   default='official_first_token')
    args = parser.parse_args()
    if args.command == 'train':
        run(args)
    else:
        data = pd.read_csv(args.patients, dtype={'patient_id': str})
        if data.patient_id.duplicated().any() or data[['patient_id', 'stratum']].isna().any().any():
            raise ValueError('Patients must be unique, with complete IDs and strata.')
        train, rest = train_test_split(data, test_size=.4, stratify=data.stratum, random_state=args.seed)
        val, test = train_test_split(rest, test_size=.5, stratify=rest.stratum, random_state=args.seed)
        result = pd.concat([f.assign(split=s) for f, s in [(train, 'train'), (val, 'val'), (test, 'test')]])
        with open(args.output, 'x') as handle:
            result.sort_values('patient_id').to_csv(handle, index=False)


if __name__ == '__main__':
    main()
