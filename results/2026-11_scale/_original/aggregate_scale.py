#!/usr/bin/env python
"""Aggregate results/2026-11_scale/parts/*.csv -> scale_all.csv, scale_summary.csv, summary.md."""
import glob
import os
import sys

import numpy as np
import pandas as pd

OUT = os.path.expanduser('~/orcd/pool/code/QML-MedImage/results/2026-11_scale')
Q_ORDER = ['20', '24', '28', '32', '48', '64', '96', '128', '256', '512', 'full']
BETA_ORDER = ['1', '1/2', '1/4', '1/sqrt(q/16)']


def main():
    parts = sorted(glob.glob(os.path.join(OUT, 'parts', '*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df['q_label'] = df['q_label'].astype(str)
    df['q_rank'] = df['q_label'].map({q: i for i, q in enumerate(Q_ORDER)})
    df['beta_rank'] = df['beta_name'].map({b: i for i, b in enumerate(BETA_ORDER)})
    df = df.sort_values(['model', 'q_rank', 'beta_rank', 'seed']).reset_index(drop=True)
    df['s_ratio'] = df['s_Q'] / df['s_rbf']
    df.drop(columns=['q_rank', 'beta_rank']).to_csv(os.path.join(OUT, 'scale_all.csv'), index=False)

    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ('seed', 'q', 'q_rank', 'beta_rank')]
    g = df.groupby(['model', 'q_label', 'q', 'beta_name'], sort=False)
    summ = g[num].agg(['mean', 'std']).reset_index()
    summ.columns = ['_'.join(c).rstrip('_') for c in summ.columns]
    summ.insert(4, 'n_seeds', g.size().values)
    summ.to_csv(os.path.join(OUT, 'scale_summary.csv'), index=False)

    m = g[num].mean().reset_index()
    m['q_rank'] = m['q_label'].map({q: i for i, q in enumerate(Q_ORDER)})
    L = []
    L.append(f'# Scale regime summary ({len(parts)} part files, {len(df)} rows, '
             f'seeds per cell: {df.groupby(["model", "q_label", "beta_name"]).size().min()}-'
             f'{df.groupby(["model", "q_label", "beta_name"]).size().max()}; means over seeds)\n')
    for model in sorted(df.model.unique()):
        mm = m[m.model == model].sort_values(['q_rank'])
        L.append(f'\n## {model}\n')
        # (2) concentration at beta = 1
        b1 = mm[mm.beta_name == '1']
        L.append('### Concentration, beta = 1 (train Gram, 8-dp rounded, unit diagonal)\n')
        L.append('| q | off-diag mean | off-diag mean (unrounded) | median | frac < 1e-3 | frac > 0.5 | eff. rank | eff. rank RBF | eig min | eig max |')
        L.append('|---|---|---|---|---|---|---|---|---|---|')
        for _, r in b1.iterrows():
            L.append(f'| {r.q_label} ({int(r.q)}) | {r.offdiag_mean:.4f} | {r.offdiag_mean_unrounded:.3e} | {r.offdiag_median:.2e} | '
                     f'{r["frac_below_1e-3"]:.3f} | {r["frac_above_0.5"]:.4f} | {r.eff_rank:.1f} | {r.eff_rank_rbf:.1f} | '
                     f'{r.eig_min:.4f} | {r.eig_max:.2f} |')
        cross = b1[b1['frac_below_1e-3'] > 0.5]
        L.append(f'\nFirst q with frac(K_ij < 1e-3) > 0.5 at beta = 1: '
                 f'{cross.iloc[0].q_label if len(cross) else "none"}\n')
        # concentration per beta
        L.append('### Off-diagonal mean / effective rank per beta\n')
        L.append('| q | ' + ' | '.join(f'beta={b}' for b in BETA_ORDER) + ' |')
        L.append('|---|' + '---|' * len(BETA_ORDER))
        for ql in Q_ORDER:
            cells = []
            for b in BETA_ORDER:
                r = mm[(mm.q_label == ql) & (mm.beta_name == b)]
                cells.append(f'{r.iloc[0].offdiag_mean:.3f} / {r.iloc[0].eff_rank:.0f}' if len(r) else '-')
            L.append(f'| {ql} | ' + ' | '.join(cells) + ' |')
        # (3) F1
        for metric, label in [('qsvm_bal', 'balanced QSVM'), ('qsvm_unbal', 'unweighted QSVM')]:
            L.append(f'\n### {label}: test F1 (train F1) vs q and beta; balanced linear / RBF on the same PCA-q features\n')
            L.append('| q | ' + ' | '.join(f'Q beta={b}' for b in BETA_ORDER) + ' | linear bal | RBF bal |')
            L.append('|---|' + '---|' * (len(BETA_ORDER) + 2))
            for ql in Q_ORDER:
                rows_q = mm[mm.q_label == ql]
                if not len(rows_q):
                    continue
                cells = []
                for b in BETA_ORDER:
                    r = rows_q[rows_q.beta_name == b]
                    cells.append(f'{r.iloc[0][f"{metric}_test_f1"]:.3f} ({r.iloc[0][f"{metric}_train_f1"]:.3f})' if len(r) else '-')
                r0 = rows_q.iloc[0]
                L.append(f'| {ql} | ' + ' | '.join(cells) +
                         f' | {r0.lin_bal_test_f1:.3f} ({r0.lin_bal_train_f1:.3f}) | {r0.rbf_bal_test_f1:.3f} ({r0.rbf_bal_train_f1:.3f}) |')
            L.append('')
            for b in BETA_ORDER:
                mb = mm[mm.beta_name == b]
                bad = mb[mb[f'{metric}_test_f1'] < mb.lin_bal_test_f1 - 0.05]
                L.append(f'- beta={b}: first q with {label} test F1 < linear bal - 0.05: '
                         f'{bad.iloc[0].q_label if len(bad) else "none"}'
                         + (f' (all such q: {", ".join(bad.q_label)})' if len(bad) else ''))
        # collapse / AUC / nSV
        L.append('\n### Balanced QSVM: collapse count (of n seeds), test AUC, n_SV, test accuracy\n')
        L.append('| q | ' + ' | '.join(f'beta={b}' for b in BETA_ORDER) + ' | linear bal AUC / acc | RBF bal AUC / acc |')
        L.append('|---|' + '---|' * (len(BETA_ORDER) + 2))
        for ql in Q_ORDER:
            rows_q = df[(df.model == model) & (df.q_label == ql)]
            if not len(rows_q):
                continue
            cells = []
            for b in BETA_ORDER:
                r = rows_q[rows_q.beta_name == b]
                cells.append(f'{int(r.qsvm_bal_collapse.sum())}/{len(r)}, AUC {r.qsvm_bal_test_auc.mean():.3f}, '
                             f'nSV {r.qsvm_bal_n_sv.mean():.0f}, acc {r.qsvm_bal_test_acc.mean():.3f}' if len(r) else '-')
            r0 = rows_q[rows_q.beta_name == '1']
            L.append(f'| {ql} | ' + ' | '.join(cells) +
                     f' | {r0.lin_bal_test_auc.mean():.3f} / {r0.lin_bal_test_acc.mean():.3f} | '
                     f'{r0.rbf_bal_test_auc.mean():.3f} / {r0.rbf_bal_test_acc.mean():.3f} |')
        # (4) geometry
        L.append('\n### Geometry at lambda = 1e-2 N (trace-normalised): g(RBF->Q) / g(Q->RBF) / s_Q / s_RBF\n')
        L.append('| q | ' + ' | '.join(f'beta={b}' for b in BETA_ORDER) + ' |')
        L.append('|---|' + '---|' * len(BETA_ORDER))
        for ql in Q_ORDER:
            cells = []
            for b in BETA_ORDER:
                r = mm[(mm.q_label == ql) & (mm.beta_name == b)]
                cells.append(f'{r.iloc[0].g_rbf_to_Q:.2f} / {r.iloc[0].g_Q_to_rbf:.2f} / {r.iloc[0].s_Q:.1f} / {r.iloc[0].s_rbf:.1f}'
                             if len(r) else '-')
            L.append(f'| {ql} | ' + ' | '.join(cells) + ' |')
        L.append('\n### g(lin->Q) / s_lin\n')
        L.append('| q | ' + ' | '.join(f'beta={b}' for b in BETA_ORDER) + ' |')
        L.append('|---|' + '---|' * len(BETA_ORDER))
        for ql in Q_ORDER:
            cells = []
            for b in BETA_ORDER:
                r = mm[(mm.q_label == ql) & (mm.beta_name == b)]
                cells.append(f'{r.iloc[0].g_lin_to_Q:.2f} / {r.iloc[0].s_lin:.1f}' if len(r) else '-')
            L.append(f'| {ql} | ' + ' | '.join(cells) + ' |')
        hit = mm[(mm.g_rbf_to_Q > 1.5) & (mm.qsvm_bal_test_f1 >= mm.rbf_bal_test_f1)]
        L.append('\nCells with mean g(RBF->Q) > 1.5 AND mean balanced-QSVM test F1 >= mean balanced-RBF test F1: '
                 + (', '.join(f'(q={r.q_label}, beta={r.beta_name}: g={r.g_rbf_to_Q:.2f}, F1 Q={r.qsvm_bal_test_f1:.3f} '
                              f'vs RBF={r.rbf_bal_test_f1:.3f}, sQ/sRBF={r.s_Q:.1f}/{r.s_rbf:.1f})'
                              for _, r in hit.iterrows()) if len(hit) else 'none'))
        hit2 = mm[mm.g_rbf_to_Q > 1.5]
        L.append(f'\nCells with mean g(RBF->Q) > 1.5 (any F1): {len(hit2)} of {len(mm)}; '
                 + (', '.join(f'(q={r.q_label}, beta={r.beta_name}: g={r.g_rbf_to_Q:.2f}, dF1={r.qsvm_bal_test_f1 - r.rbf_bal_test_f1:+.3f})'
                              for _, r in hit2.iterrows()) if len(hit2) else ''))
        # timing
        L.append(f'\nKernel time per (seed, beta), s: ' + ', '.join(
            f'{r.q_label}: {r.t_kernel_s:.0f}' for _, r in b1.iterrows()))
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
