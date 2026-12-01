#!/usr/bin/env python3
"""RM1 aggregator: parts_rm1/ -> rm1_all_results.csv, rm1_contrasts.csv, rm1_summary.md. Applies the decision rule of RUNBOOK row RM1 mechanically."""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from qml_exact.stats import signflip_p

R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_rm1', 'res_*.csv')))], ignore_index=True)
R.to_csv(os.path.join(HERE, 'rm1_all_results.csv'), index=False)
rng = np.random.default_rng(0)


def boot(d, n=10000):
    m = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


rows = []
for (model, q), g in R.groupby(['model', 'q']):
    p = g.pivot_table(index='seed', columns='method', values=['auc', 'f1', 'eff_rank', 'target_rank'])
    for ref in ('rbf_matched', 'rbf_scale'):
        for met in ('auc', 'f1'):
            d = (p[met]['qsvm'] - p[met][ref]).dropna().values
            lo, hi = boot(d)
            _, p2 = signflip_p(p[met]['qsvm'].dropna().values, p[met][ref].dropna().values)
            reading = 'ahead' if (d.mean() > 0.002 and lo > 0) else ('behind' if (d.mean() < -0.002 and hi < 0) else 'level')
            rows.append(dict(model=model, q=q, ref=ref, metric=met, n_seeds=len(d), mean_qsvm=float(p[met]['qsvm'].mean()), mean_ref=float(p[met][ref].mean()), mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p_two=float(p2), reading=reading))
    rows[-1]['_'] = ''
C = pd.DataFrame(rows).drop(columns='_', errors='ignore')
C.to_csv(os.path.join(HERE, 'rm1_contrasts.csv'), index=False)
# match quality and collapse shares
mq = R[R.method == 'rbf_matched'].assign(err=lambda x: (x.eff_rank - x.target_rank).abs() / x.target_rank)
col = R.assign(collapsed=R.f1 < 0.05).groupby(['model', 'q', 'method']).collapsed.mean().unstack('method').reset_index()
main = C[(C.ref == 'rbf_matched') & (C.metric == 'auc')]
main.rename(columns={'mean_ref': 'mean_matched_rbf'})[['model', 'q', 'n_seeds', 'mean_qsvm', 'mean_matched_rbf', 'mean_delta', 'lo90', 'hi90', 'wins', 'reading']].round(4).to_csv(os.path.join(HERE, 'rm1_main.csv'), index=False)
n_ahead, n_level, n_behind = [int((main.reading == k).sum()) for k in ('ahead', 'level', 'behind')]
unmatched = int((mq.err > 0.02).sum())
verdict = ('extended' if n_ahead >= 4 else 'not extended')


def md(df, fmt='{:.4f}'):
    cols = list(df.columns)
    L = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        L.append('| ' + ' | '.join(fmt.format(v) if isinstance(v, float) else str(v) for v in r.values) + ' |')
    return L


S = ['# RM1: the rank-matched RBF control of the original paper on the corrected pipeline', '',
     f'Runs: {R.groupby(["model", "q", "seed"]).ngroups} (expected 160); seeds per cell {R.groupby(["model", "q"]).seed.nunique().min()} to {R.groupby(["model", "q"]).seed.nunique().max()}. Matched runs whose effective rank differs from the target by more than 2 percent: {unmatched}.', '',
     '## Decision rule of RUNBOOK.md row RM1, applied mechanically', '',
     f'**Reading, by the rule fixed beforehand: the original statement (a rank-matched RBF scores lower than the QSVM) is {verdict} on the corrected pipeline: by AUC the QSVM is ahead of its rank-matched RBF in {n_ahead} of {len(main)} cells, level in {n_level} and behind in {n_behind}.**', '',
     '## AUC, QSVM minus rank-matched RBF, per cell (mean over 20 seeds, 90 percent bootstrap interval)', ''] + md(main[['model', 'q', 'n_seeds', 'mean_qsvm', 'mean_ref', 'mean_delta', 'lo90', 'hi90', 'wins', 'p_two', 'reading']]) + ['',
     '## F1 at the default threshold, QSVM minus rank-matched RBF', ''] + md(C[(C.ref == 'rbf_matched') & (C.metric == 'f1')][['model', 'q', 'mean_qsvm', 'mean_ref', 'mean_delta', 'lo90', 'hi90', 'wins', 'reading']]) + ['',
     '## AUC, QSVM minus default RBF (gamma = scale), for reference', ''] + md(C[(C.ref == 'rbf_scale') & (C.metric == 'auc')][['model', 'q', 'mean_qsvm', 'mean_ref', 'mean_delta', 'lo90', 'hi90', 'wins', 'reading']]) + ['',
     '## Share of runs with F1 below 0.05 (the original collapse criterion)', ''] + md(col, '{:.3f}') + ['',
     '## Match quality: relative difference of the effective rank of the matched RBF to its target', '',
     f'largest {mq.err.max():.4f}, mean {mq.err.mean():.4f}, runs above 2 percent: {unmatched}']
open(os.path.join(HERE, 'rm1_summary.md'), 'w').write('\n'.join(S) + '\n')
print('\n'.join(S[:12]))
