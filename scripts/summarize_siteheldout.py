"""Approximate confidence intervals resampling whole sites of fixed OOF predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    folder = Path('outputs/jade_concepts_siteheldout')
    metadata = json.loads((folder/'results.json').read_text())
    mapping = pd.read_excel('data/brats2023_gli/BraTS2023_2017_GLI_Mapping.xlsx')
    mapping = mapping.rename(columns={'BraTS2023': 'patient_id',
                                     'Site No (represents the originating institution)': 'site'})
    rows = []
    for result in metadata['results']:
        case_file = folder/f'{result["concept"]}_{result["variant"]}_oof.csv'
        predictions = pd.read_csv(case_file)
        data = predictions.merge(mapping[['patient_id', 'site']].dropna(subset=['patient_id']),
                                 on='patient_id', validate='one_to_one')
        assert len(data) == len(predictions) and data.site.notna().all()
        sites = np.unique(data.site)
        clusters = [np.where(data.site == s)[0] for s in sites]
        y, scores = data.label.to_numpy(), data.probability.to_numpy()
        rng = np.random.default_rng(42)
        boot = []
        for _ in range(2000):
            indices = np.concatenate([clusters[i] for i in rng.integers(0, len(sites), len(sites))])
            if len(np.unique(y[indices])) == 2:
                boot.append(roc_auc_score(y[indices], scores[indices]))
        lo, hi = np.quantile(boot, [.025, .975])
        folds = [roc_auc_score(g.label, g.probability) for _, g in data.groupby('outer_fold')]
        rows.append({'concept': result['concept'], 'model': result['variant'],
                     'cases': len(data), 'positives': int(y.sum()), 'negatives': int((1-y).sum()),
                     'sites': len(sites), 'pooled_auroc': roc_auc_score(y, scores),
                     'site_bootstrap_ci_low': float(lo), 'site_bootstrap_ci_high': float(hi),
                     'valid_bootstraps': len(boot), 'mean_fold_auroc': float(np.mean(folds)),
                     'fold_aurocs': folds})
    output = {'interval_method': '2000 whole-site bootstrap resamples of fixed OOF predictions, percentile 95% intervals',
              'limitation': 'Conditional on fitted folds and noisy labels. Model refitting and training uncertainty are excluded.',
              'results': rows}
    Path('outputs/jade_audit/siteheldout_summary.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
