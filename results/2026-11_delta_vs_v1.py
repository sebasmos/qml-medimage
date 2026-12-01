#!/usr/bin/env python
"""
2026-11_delta_vs_v1.py -- results/2026-11_<name>_v2/delta_vs_v1.csv: the summary quantities of the v1 folder
(results/2026-11_<name>, MedSigLIP-448 v1 embeddings) next to the same quantities of the v2 folder
(clean MedSigLIP-448 v2 embeddings; rad-dino / vit unchanged) and the difference v2 - v1.

  python results/2026-11_delta_vs_v1.py --folder effrank|kernel_geometry|featuremap_screen|scale|noise

Long format: table, key (the grouping columns joined by '|', v1 model name), quantity, v1, v2, delta (= v2 - v1),
n_seeds_v1, n_seeds_v2.  The v2 model label 'medsiglip-448-v2' is mapped onto 'medsiglip-448' for the join.
For scale (v2: seeds 0-2, v1: seeds 0-9) an extra column v1_seeds0-2 gives the v1 mean over seeds 0-2 only
(from scale_all.csv) and delta_seeds0-2 = v2 - v1_seeds0-2.  Aggregates only; no per-row data.
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_MAP = {'medsiglip-448-v2': 'medsiglip-448'}


def read(folder, fn):
    p = os.path.join(HERE, folder, fn)
    df = pd.read_csv(p)
    if 'model' in df.columns:
        df['model'] = df['model'].replace(MODEL_MAP)
    return df


def compare(table, v1, v2, keys, cols, n1='n_seeds', n2='n_seeds'):
    cols = [c for c in cols if c in v1.columns and c in v2.columns]
    for d in (v1, v2):
        for k in keys:
            d[k] = d[k].astype(str)
    m = v1[keys + cols + ([n1] if n1 in v1.columns else [])].merge(
        v2[keys + cols + ([n2] if n2 in v2.columns else [])], on=keys, how='outer', suffixes=('_v1', '_v2'))
    rows = []
    for _, r in m.iterrows():
        key = '|'.join(str(r[k]) for k in keys)
        for c in cols:
            a, b = r.get(f'{c}_v1', np.nan), r.get(f'{c}_v2', np.nan)
            try:
                a, b = float(a), float(b)
                delta = b - a
            except (TypeError, ValueError):
                a, b = str(a), str(b)
                delta = '' if a == b else 'changed'
            rows.append({'table': table, 'key': key, 'quantity': c, 'v1': a, 'v2': b, 'delta': delta,
                         'n_seeds_v1': r.get(f'{n1}_v1', r.get(n1, np.nan)),
                         'n_seeds_v2': r.get(f'{n2}_v2', r.get(n2, np.nan))})
    return rows


def effrank():
    v1, v2 = read('2026-11_effrank', 'effrank_summary.csv'), read('2026-11_effrank_v2', 'effrank_summary.csv')
    return compare('effrank_summary', v1, v2, ['model', 'q', 'kernel'], ['mean', 'sd', 'min', 'max', 'seed0'])


def kernel_geometry():
    a, b = '2026-11_kernel_geometry', '2026-11_kernel_geometry_v2'
    rows = []
    rows += compare('huang_check_summary', read(a, 'huang_check_summary.csv'), read(b, 'huang_check_summary.csv'),
                    ['model', 'q', 'lambda_rel', 'classical_kernel'],
                    ['g_mean', 'g_sd', 'g_reverse_mean', 's_Q_mean', 's_C_mean', 'ratio_mean'], 'n', 'n')
    rows += compare('alignment_summary', read(a, 'alignment_summary.csv'), read(b, 'alignment_summary.csv'),
                    ['model', 'q', 'kernel'], ['kta_mean', 'kta_sd'], 'n', 'n')
    rows += compare('learning_curves_summary', read(a, 'learning_curves_summary.csv'),
                    read(b, 'learning_curves_summary.csv'), ['model', 'q', 'n_train_label', 'classifier'],
                    ['f1_mean', 'f1_sd', 'auc_mean'], 'n', 'n')
    rows += compare('learning_curves_crossing', read(a, 'learning_curves_crossing.csv'),
                    read(b, 'learning_curves_crossing.csv'), ['model', 'q', 'classical'],
                    ['crossing_n', 'qsvm_bal_leads_both_at', 'f1_qsvm_bal_50', 'f1_classical_50', 'f1_qsvm_bal_all',
                     'f1_classical_all'])
    rows += compare('label_variance_k50', read(a, 'label_variance_k50.csv'), read(b, 'label_variance_k50.csv'),
                    ['model', 'q', 'kernel'], ['k50_mean', 'k50_of_mean_curve', 'v1_mean', 'v10_mean', 'v50_mean'], 'n', 'n')
    return rows


def featuremap_screen():
    a, b = '2026-11_featuremap_screen', '2026-11_featuremap_screen_v2'
    rows = compare('screen_summary', read(a, 'screen_summary.csv'), read(b, 'screen_summary.csv'),
                   ['model', 'variant', 'q'],
                   ['g_rbf_to_q_mean', 'g_q_to_rbf_mean', 'g_lin_to_q_mean', 'offdiag_mean_mean',
                    'offdiag_frac_lt_1e-3_mean', 'eff_rank_mean', 's_q_mean', 's_rbf_mean', 'ratio_rbf_mean',
                    'kta_q_mean', 'qsvm_bal_f1_mean', 'rbf_bal_f1_mean', 'lin_bal_f1_mean', 'qsvm_bal_auc_mean',
                    'rbf_bal_auc_mean', 'qsvm_bal_collapse_mean'])
    rows += compare('synthetic_summary', read(a, 'synthetic_summary.csv'), read(b, 'synthetic_summary.csv'),
                    ['model', 'variant', 'q', 'label'],
                    ['pos_frac_mean', 'g_centred_rbf_to_q_mean', 'ratio_rbf_mean', 'qsvm_cv_f1_mean', 'rbf_cv_f1_mean',
                     'lin_cv_f1_mean', 'agree_insurance_mean'])
    return rows


SCALE_COLS = ['offdiag_mean', 'offdiag_mean_unrounded', 'frac_below_1e-3', 'eff_rank', 'eff_rank_rbf', 'eff_rank_lin',
              'qsvm_bal_test_f1', 'qsvm_bal_train_f1', 'qsvm_bal_test_auc', 'qsvm_bal_collapse', 'qsvm_unbal_test_f1',
              'lin_bal_test_f1', 'rbf_bal_test_f1', 'g_rbf_to_Q', 'g_Q_to_rbf', 'g_lin_to_Q', 's_Q', 's_rbf', 's_lin']


def scale():
    a, b = '2026-11_scale', '2026-11_scale_v2'
    v1, v2 = read(a, 'scale_summary.csv'), read(b, 'scale_summary.csv')
    keys = ['model', 'q_label', 'beta_name']
    rows = compare('scale_summary', v1, v2, keys, [f'{c}_mean' for c in SCALE_COLS])
    # v1 restricted to the v2 seeds (0-2), from the per-seed file
    all1 = read(a, 'scale_all.csv')
    seeds2 = sorted(read(b, 'scale_all.csv')['seed'].unique())
    sub = all1[all1.seed.isin(seeds2)].copy()
    sub['q_label'] = sub['q_label'].astype(str)
    cols = [c for c in SCALE_COLS if c in sub.columns]
    m = sub.groupby(keys)[cols].mean()
    out = []
    for r in rows:
        k = tuple(r['key'].split('|'))
        c = r['quantity'][:-len('_mean')]
        v1s = m.loc[k, c] if (k in m.index and c in m.columns) else np.nan
        r['v1_seeds0-2'] = v1s
        r['delta_seeds0-2'] = r['v2'] - v1s if isinstance(r['v2'], float) else ''
        out.append(r)
    return out


def noise():
    a, b = '2026-11_noise', '2026-11_noise_v2'
    rows = []
    for fold, lab in [(a, 'v1'), (b, 'v2')]:
        pass
    q1, q2 = read(a, 'noise_qsvm_all.csv'), read(b, 'noise_qsvm_all.csv')

    def summ(df):
        g = df.groupby(['model', 'q', 'method'])
        s = g.agg(test_f1_mean=('test_f1', 'mean'), test_f1_sd=('test_f1', 'std'), test_acc_mean=('test_accuracy', 'mean'),
                  auc_decision_mean=('auc_decision', 'mean'), collapse_sum=('collapse', 'sum'), n_seeds=('seed', 'count'))
        return s.reset_index()
    rows += compare('noise_qsvm_all (mean over seeds)', summ(q1), summ(q2), ['model', 'q', 'method'],
                    ['test_f1_mean', 'test_f1_sd', 'test_acc_mean', 'auc_decision_mean', 'collapse_sum'])
    c1, c2 = read(a, 'noise_comparison.csv'), read(b, 'noise_comparison.csv')
    c1, c2 = c1[c1.seed.astype(str).str.startswith('mean')], c2[c2.seed.astype(str).str.startswith('mean')]
    rows += compare('noise_comparison (mean rows)', c1, c2, ['q', 'comparison'],
                    ['delta_f1_mean', 'delta_f1_min', 'delta_f1_max', 'noisy_wins', 'noisy_losses', 'delta_acc_mean',
                     'delta_auc_mean'])
    s1, s2 = read(a, 'noise_kernels_stats.csv'), read(b, 'noise_kernels_stats.csv')

    def ksumm(df):
        d = df[df.row == 'diff'].groupby(['model', 'q', 'kernel', 'ref']).agg(
            train_mean_abs=('train_mean_abs', 'mean'), train_max_abs=('train_max_abs', 'mean'),
            train_mean_signed=('train_mean_signed', 'mean'), test_mean_abs=('test_mean_abs', 'mean'),
            n_seeds=('seed', 'count')).reset_index()
        k = df[df.row == 'kernel'].groupby(['model', 'q', 'kernel']).agg(
            train_offdiag_mean=('train_offdiag_mean', 'mean'), eff_rank_train=('eff_rank_train', 'mean'),
            n_seeds=('seed', 'count')).reset_index()
        return d, k
    d1, k1 = ksumm(s1)
    d2, k2 = ksumm(s2)
    rows += compare('noise_kernels_stats diff (mean over seeds)', d1, d2, ['model', 'q', 'kernel', 'ref'],
                    ['train_mean_abs', 'train_max_abs', 'train_mean_signed', 'test_mean_abs'])
    rows += compare('noise_kernels_stats kernel (mean over seeds)', k1, k2, ['model', 'q', 'kernel'],
                    ['train_offdiag_mean', 'eff_rank_train'])
    return rows


FOLDERS = {'effrank': effrank, 'kernel_geometry': kernel_geometry, 'featuremap_screen': featuremap_screen,
           'scale': scale, 'noise': noise}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', required=True, choices=list(FOLDERS))
    a = ap.parse_args()
    rows = FOLDERS[a.folder]()
    df = pd.DataFrame(rows)
    dest = os.path.join(HERE, f'2026-11_{a.folder}_v2', 'delta_vs_v1.csv')
    df.to_csv(dest, index=False)
    num = df[pd.to_numeric(df['delta'], errors='coerce').notna()]
    print(f'wrote {dest}: {len(df)} rows ({len(num)} numeric); '
          f'max |delta| per table:\n{num.assign(ad=pd.to_numeric(num.delta).abs()).groupby("table")["ad"].max().round(4).to_string()}')
