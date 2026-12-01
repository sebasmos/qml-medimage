#!/usr/bin/env python
"""Aggregate results/2026-11_featuremap_screen/parts/*.csv ->
screen_all.csv (one row per model, variant, q, seed), screen_summary.csv (mean, sd over seeds),
synthetic_all.csv, synthetic_summary.csv, and headline.md (markdown tables for the README)."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, 'parts')
ORDER = ['bsp_b1', 'bsp_b0.5', 'bsp_b0.25', 'bsp_r2', 'bsp_r3', 'zz_r1_b1', 'zz_r1_b0.5', 'zz_r2_b1',
         'zz_r2_b0.5', 'proj_bsp', 'hwe_r2_b1', 'hwe_r2_b0.5']


def load(pattern, exclude=None):
    files = sorted(glob.glob(os.path.join(PARTS, pattern)))
    if exclude:
        files = [f for f in files if exclude not in f]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df['variant'] = pd.Categorical(df['variant'], ORDER, ordered=True)
    return df.sort_values(['model', 'variant', 'q', 'seed']).reset_index(drop=True), len(files)


def summarise(df, keys):
    num = [c for c in df.columns if c not in keys + ['seed', 'label', 'note', 'family'] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(keys, observed=True)[num]
    mean = g.mean().add_suffix('_mean')
    sd = g.std().add_suffix('_sd')
    n = df.groupby(keys, observed=True)['seed'].count().rename('n_seeds')
    return pd.concat([n, mean, sd], axis=1).reset_index()


def main():
    df, nf = load('*_q*.csv', exclude='_synthetic')
    syn, nfs = load('*_synthetic.csv')
    df.to_csv(os.path.join(HERE, 'screen_all.csv'), index=False)
    syn.to_csv(os.path.join(HERE, 'synthetic_all.csv'), index=False)
    summ = summarise(df, ['model', 'variant', 'q'])
    summ.to_csv(os.path.join(HERE, 'screen_summary.csv'), index=False)
    ssum = summarise(syn, ['model', 'variant', 'q', 'label'])
    ssum.to_csv(os.path.join(HERE, 'synthetic_summary.csv'), index=False)
    print(f'{nf} part files, {len(df)} rows; {nfs} synthetic files, {len(syn)} rows')
    print('tasks per model:', df.groupby('model', observed=True).apply(lambda d: d[['variant', 'q']].drop_duplicates().shape[0]).to_dict())

    lines = []
    cols = [('g_rbf_to_q', 'g(RBF->Q)'), ('g_q_to_rbf', 'g(Q->RBF)'), ('g_lin_to_q', 'g(lin->Q)'),
            ('offdiag_mean', 'off-diag mean'), ('offdiag_frac_lt_1e-3', 'frac<1e-3'), ('eff_rank', 'eff. rank'),
            ('s_q', 's_Q'), ('s_rbf', 's_RBF'), ('ratio_rbf', 's_RBF/(g^2 s_Q)'), ('kta_q', 'KTA_Q'),
            ('qsvm_bal_f1', 'QSVM-bal F1'), ('rbf_bal_f1', 'RBF-bal F1'), ('lin_bal_f1', 'lin-bal F1'),
            ('qsvm_bal_auc', 'QSVM-bal AUC'), ('rbf_bal_auc', 'RBF-bal AUC'), ('qsvm_bal_collapse', 'collapse')]
    for model in summ['model'].unique():
        for q in sorted(summ['q'].unique()):
            s = summ[(summ.model == model) & (summ.q == q)]
            if s.empty:
                continue
            lines.append(f'\n### {model}, q = {q} (mean over {int(s.n_seeds.max())} seeds)\n')
            lines.append('| variant | ' + ' | '.join(h for _, h in cols) + ' |')
            lines.append('|---|' + '---|' * len(cols))
            for _, r in s.iterrows():
                vals = []
                for c, _ in cols:
                    v = r[f'{c}_mean']
                    vals.append(f'{v:.3f}' if c not in ('eff_rank',) else f'{v:.1f}')
                lines.append(f'| {r.variant} | ' + ' | '.join(vals) + ' |')
    lines.append('\n### Screen: variants with g(RBF->Q) >= 1.5 and effective rank < N/2 (seed means)\n')
    hit = summ[(summ.g_rbf_to_q_mean >= 1.5) & (summ.eff_rank_mean < summ.N_mean / 2)]
    lines.append('| model | variant | q | g(RBF->Q) | eff. rank | off-diag mean | s_RBF/(g^2 s_Q) | QSVM-bal F1 | RBF-bal F1 |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for _, r in hit.iterrows():
        lines.append(f'| {r.model} | {r.variant} | {r.q} | {r.g_rbf_to_q_mean:.3f} | {r.eff_rank_mean:.1f} | '
                     f'{r.offdiag_mean_mean:.4f} | {r.ratio_rbf_mean:.3f} | {r.qsvm_bal_f1_mean:.3f} | {r.rbf_bal_f1_mean:.3f} |')
    lines.append('\n### Synthetic labels (training rows, 5-fold CV, seed means)\n')
    scols = [('pos_frac', 'pos. frac'), ('g_rbf_to_q', 'g(RBF->Q)'), ('g_centred_rbf_to_q', 'g centred'),
             ('s_q', 's_Q'), ('s_rbf', 's_RBF'), ('ratio_rbf', 's_RBF/(g^2 s_Q)'),
             ('qsvm_cv_f1', 'QSVM-bal CV F1'), ('rbf_cv_f1', 'RBF-bal CV F1'), ('lin_cv_f1', 'lin-bal CV F1'),
             ('agree_insurance', 'agreement w/ insurance')]
    for model in ssum['model'].unique():
        for lab in ['huang', 'top1']:
            lines.append(f'\n#### {model}, label = {lab}\n')
            lines.append('| variant | q | ' + ' | '.join(h for _, h in scols) + ' |')
            lines.append('|---|---|' + '---|' * len(scols))
            s = ssum[(ssum.model == model) & (ssum.label == lab)]
            for _, r in s.iterrows():
                lines.append(f'| {r.variant} | {r.q} | ' + ' | '.join(f'{r[f"{c}_mean"]:.3f}' for c, _ in scols) + ' |')
    with open(os.path.join(HERE, 'headline.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
