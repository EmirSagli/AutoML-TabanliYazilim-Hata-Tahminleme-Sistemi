"""Proje dışı değerlendirmede süreç metriklerinin proje içi sıralarını karşılaştırır.

Sıralar her projenin kendi, etiketsiz özellik dağılımından hesaplanır. Test
projesinin dağılımı bu nedenle biliniyor kabul edilir. Sonuçlar yalnızca o
projenin etiketleri değerlendirmede açıldıktan sonra hesaplanır.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.train_python_defects import CODE_COLS, PROCESS_COLS, TARGET_COL

ROOT = Path(__file__).resolve().parents[1]


def project_percentiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Her süreç metriğini proje içinde ortalama bağ sırasıyla [0, 1] ölçeğine taşır."""
    return frame.groupby('project', sort=False)[PROCESS_COLS].rank(method='average', pct=True)


def evaluate(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = project_percentiles(frame)
    rows = []
    for project in sorted(frame['project'].unique()):
        test = frame['project'].eq(project)
        y_test = frame.loc[test, TARGET_COL]
        if y_test.nunique() < 2 or frame.loc[~test, TARGET_COL].nunique() < 2:
            continue
        loc = frame.loc[test, 'loc']
        rows.append({'project': project, 'method': 'LOC', 'n': int(test.sum()),
                     'positives': int(y_test.sum()), 'roc_auc': roc_auc_score(y_test, loc),
                     'pr_auc': average_precision_score(y_test, loc)})
        features = {
            'code': frame[CODE_COLS],
            'code_raw_process': frame[CODE_COLS + PROCESS_COLS],
            'code_ranked_process': pd.concat([frame[CODE_COLS], ranked], axis=1),
        }
        for method, x in features.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(
                class_weight='balanced', max_iter=4000, random_state=42))
            model.fit(x.loc[~test], frame.loc[~test, TARGET_COL])
            prob = model.predict_proba(x.loc[test])[:, 1]
            rows.append({'project': project, 'method': method, 'n': int(test.sum()),
                         'positives': int(y_test.sum()), 'roc_auc': roc_auc_score(y_test, prob),
                         'pr_auc': average_precision_score(y_test, prob)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/python_defects.csv')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/python')
    args = parser.parse_args()
    results = evaluate(pd.read_csv(args.data))
    if results.empty:
        raise SystemExit('Her iki sınıfı içeren değerlendirilebilir proje bulunamadı.')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_dir / 'process_normalization_lopo.csv', index=False, float_format='%.6f')
    means = results.groupby('method')[['roc_auc', 'pr_auc']].mean().round(6)
    paired = results.pivot(index='project', columns='method', values='roc_auc')
    diff = paired['code_ranked_process'] - paired['code_raw_process']
    p = float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
    summary = {'protocol': 'leave one project out, balanced logistic regression',
               'normalization': 'within-project percentile rank, including unlabeled test features',
               'n_projects': int(len(diff)), 'mean_metrics': means.to_dict(orient='index'),
               'ranked_minus_raw_mean_roc_auc': round(float(diff.mean()), 6),
               'paired_wilcoxon_two_sided_p': p}
    (args.out_dir / 'process_normalization_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(means.to_string())
    print(f'Ranked - raw ROC-AUC: {diff.mean():.6f}; Wilcoxon p={p:.6g}')


if __name__ == '__main__':
    main()
