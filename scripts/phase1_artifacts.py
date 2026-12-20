"""Render preliminary scientific figures and prepare a development-only label review sample."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('outputs/.mplconfig').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    output = Path('outputs/phase1_review')
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads(Path('outputs/development_v3/results.json').read_text())
    labels = pd.read_csv('data/phase1_v3/labels_silver.csv', dtype={'label': str})
    patients = pd.read_csv('data/phase1_v3/patients.csv')
    development = labels.merge(patients, on='patient_id', validate='many_to_one')
    development = development[development.split == 'development']
    pieces = []
    for (_, _), group in development.groupby(['concept', 'label']):
        pieces.append(group.sample(min(10, len(group)), random_state=42))
    review = pd.concat(pieces).sort_values(['concept', 'label', 'patient_id'])
    for column in ['reviewer', 'reviewed_label', 'review_notes']:
        review[column] = ''
    review.to_csv(output/'report_label_review.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharex=True, sharey=True)
    names = ['mean_tokens', 'official_first_token', 'expert_mask', 'site_only']
    display = ['BrainIAC: mean tokens', 'BrainIAC: first token', 'Expert-mask measurements', 'Site identifier only']
    for ax, concept in zip(axes, ['cystic_component', 'necrosis', 'midline_shift']):
        rows = [next(r for r in result['results'] if r['concept'] == concept and r['variant'] == v) for v in names]
        for y, row in enumerate(rows):
            lo, hi = row['auroc_ci95']
            score = row['auroc']
            ax.errorbar(score, y, xerr=[[score-lo], [hi-score]], fmt='o', capsize=3,
                        color='#225d80' if y < 2 else '#666666', markersize=5)
            ax.text(score, y-.19, f'{score:.2f}', ha='center', fontsize=9)
        ax.axvline(.5, color='#aaaaaa', linestyle='--', linewidth=.8)
        ax.set_xlim(.25, 1)
        ax.set_yticks(range(4), display)
        ax.set_ylim(3.5, -.6)
        ax.set_xlabel('Development out-of-fold AUROC')
        ax.set_title(concept.replace('_', ' ').capitalize() +
                     f'\nn={rows[0]["n"]}; positive={rows[0]["positives"]}', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Preliminary feasibility probes — unreviewed report-derived labels', fontsize=13)
    fig.text(.5, .025,
             'Nested 5 × 3 CV on development patients only. Bars: approximate bootstrap intervals of fixed OOF predictions.\n'
             '51 patients remain reserved. These are not final test results or a Go/No-Go decision.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .13, 1, .90])
    fig.savefig(output/'preliminary_probes.png', dpi=170)
    print(f'Saved figure and {len(review)} source-excerpt review rows in {output}')


if __name__ == '__main__':
    main()
