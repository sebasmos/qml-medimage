#!/usr/bin/env python3
"""
aggregate_balanced.py -- Aggregate results/2026-11_balanced_qsvm/parts/*.csv.

Outputs (results/2026-11_balanced_qsvm/)
  repro_check.csv          A: one row per (model, q, seed): rebuilt test_accuracy/f1/auc, stored values
                           from tests/analysis/multiseed_aggregate/master_long.csv (method qsvm) and diffs
  repro_summary.csv        max / mean abs diff per (model, q) and per model
  balanced_qsvm_all.csv    B: one row per (model, q, seed) with class_weight="balanced"
  comparison_balanced.csv  per (model, q, baseline): paired over seeds, QSVM_bal vs
                           {svm_linear_bal, svm_rbf_cv, logreg_bal, svm_linear, qsvm_stored}
                           mean/sd F1, wins/ties/losses, delta, paired bootstrap 95% CI and p
                           (scripts/aggregate_baselines.py::paired_bootstrap, 10k, seed 42),
                           exact sign-flip p (one-sided, QSVM_bal > baseline, and two-sided)
  comparison_balanced_summary.md
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
BASELINES = ['svm_linear_bal', 'svm_rbf_cv', 'logreg_bal', 'svm_linear', 'qsvm_stored']


def paired_bootstrap(a, b, n_iters, rng):
    """Copied from scripts/aggregate_baselines.py::paired_bootstrap (a = qsvm, b = baseline)."""
    n = len(a)
    deltas = a - b
    boot = np.array([np.mean(a[idx] - b[idx]) for idx in (rng.randint(0, n, size=n) for _ in range(n_iters))])
    return {
        'delta_mean': float(np.mean(deltas)),
        'delta_std': float(np.std(deltas, ddof=1)) if n > 1 else float('nan'),
        'ci_low_95': float(np.percentile(boot, 2.5)),
        'ci_high_95': float(np.percentile(boot, 97.5)),
        'p_value': float(np.mean(boot <= 0)),
    }


def signflip_p(a, b):
    """Exact paired sign-flip test on mean(a - b): all 2^n sign assignments (n = 10 -> 1024)."""
    d = a - b
    n = len(d)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p_one = float(np.mean(null >= obs - 1e-12))            # H1: a > b
    p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return p_one, p_two


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_balanced_qsvm'))
    ap.add_argument('--master_long', default=os.path.join(REPO, 'tests/analysis/multiseed_aggregate/master_long.csv'))
    ap.add_argument('--all_baselines', default=os.path.join(REPO, 'results/2026-11_baselines/all_baselines.csv'))
    ap.add_argument('--bootstrap-iters', type=int, default=10000)
    ap.add_argument('--bootstrap-seed', type=int, default=42)
    args = ap.parse_args()

    parts = sorted(glob.glob(os.path.join(args.out, 'parts', '*_q*.csv')))
    if not parts:
        raise SystemExit('no parts')
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    print(f'{len(parts)} parts, {len(df)} rows; cells per model: '
          f'{df.groupby("model").apply(lambda g: g[["q", "seed"]].drop_duplicates().shape[0]).to_dict()}')
    dups = df.duplicated(['model', 'q', 'seed', 'variant']).sum()
    assert dups == 0, f'{dups} duplicate rows'

    ml = pd.read_csv(args.master_long)
    stored = ml[ml.method == 'qsvm'].rename(columns={'n_params': 'q'})[
        ['model', 'q', 'seed', 'test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_auc']]
    stored = stored.rename(columns={c: f'stored_{c}' for c in stored.columns if c.startswith('test_')})

    # ---------------- A: reproduction check ----------------
    A = df[df.variant == 'unweighted'].drop(columns=['variant']).copy()
    A = A.rename(columns={'auc_proba': 'test_auc'})
    A = A.merge(stored, on=['model', 'q', 'seed'], how='left', validate='one_to_one')
    for m in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
        A[f'diff_{m}'] = A[f'test_{m}'] - A[f'stored_test_{m}']
        A[f'absdiff_{m}'] = A[f'diff_{m}'].abs()
    A['stored_collapse'] = (A.stored_test_f1 == 0).astype(int)
    cols = ['model', 'q', 'seed', 'n_train', 'n_test', 'test_pos',
            'test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_auc', 'auc_decision', 'n_pred_pos', 'collapse',
            'stored_test_accuracy', 'stored_test_precision', 'stored_test_recall', 'stored_test_f1', 'stored_test_auc', 'stored_collapse',
            'diff_accuracy', 'diff_f1', 'diff_auc', 'absdiff_accuracy', 'absdiff_f1', 'absdiff_auc',
            'absdiff_precision', 'absdiff_recall', 'n_sv', 'fit_sec', 'kernel_sec', 'source_file']
    A = A.sort_values(['model', 'q', 'seed'])[cols]
    A.to_csv(os.path.join(args.out, 'repro_check.csv'), index=False)

    agg = {}
    for m in ['f1', 'accuracy', 'auc']:
        agg[f'max_absdiff_{m}'] = (f'absdiff_{m}', 'max')
        agg[f'mean_absdiff_{m}'] = (f'absdiff_{m}', 'mean')
        agg[f'mean_diff_{m}'] = (f'diff_{m}', 'mean')
    per_cell = A.groupby(['model', 'q']).agg(n_seeds=('seed', 'count'),
                                             rebuilt_f1_mean=('test_f1', 'mean'),
                                             stored_f1_mean=('stored_test_f1', 'mean'),
                                             rebuilt_collapse=('collapse', 'mean'),
                                             stored_collapse=('stored_collapse', 'mean'), **agg).reset_index()
    per_cell['mean_f1_dev_gt_0.01'] = (per_cell.rebuilt_f1_mean - per_cell.stored_f1_mean).abs() > 0.01
    per_model = A.groupby(['model']).agg(n_rows=('seed', 'count'),
                                         rebuilt_f1_mean=('test_f1', 'mean'),
                                         stored_f1_mean=('stored_test_f1', 'mean'),
                                         rebuilt_collapse=('collapse', 'mean'),
                                         stored_collapse=('stored_collapse', 'mean'), **agg).reset_index()
    per_model.insert(1, 'q', 'all')
    per_model['mean_f1_dev_gt_0.01'] = ''
    summ = pd.concat([per_cell, per_model], ignore_index=True)
    summ.to_csv(os.path.join(args.out, 'repro_summary.csv'), index=False)

    # ---------------- B: balanced ----------------
    B = df[df.variant == 'balanced'].drop(columns=['variant']).copy()
    B['method'] = 'qsvm_bal'
    B = B.sort_values(['model', 'q', 'seed'])
    B.to_csv(os.path.join(args.out, 'balanced_qsvm_all.csv'), index=False)

    base = pd.read_csv(args.all_baselines).rename(columns={'n_params': 'q'})
    keep = ['model', 'q', 'seed', 'method', 'test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_auc']
    ml_q = ml.rename(columns={'n_params': 'q'})
    pool = pd.concat([
        base[base.method.isin(['svm_linear_bal', 'svm_rbf_cv', 'logreg_bal', 'svm_linear'])][keep],
        ml_q[ml_q.method == 'svm_linear'][keep] if 'svm_linear' not in set(base.method) else base.iloc[0:0][keep],
        ml_q[ml_q.method == 'qsvm'][keep].assign(method='qsvm_stored'),
    ], ignore_index=True)

    rng = np.random.RandomState(args.bootstrap_seed)
    rows = []
    for model in sorted(B.model.unique()):
        for q in sorted(B[B.model == model].q.unique()):
            qv = B[(B.model == model) & (B.q == q)].set_index('seed')
            for b in BASELINES:
                bv = pool[(pool.model == model) & (pool.method == b) & (pool.q == q)].set_index('seed')
                seeds = sorted(set(qv.index) & set(bv.index))
                if not seeds:
                    continue
                a = qv.loc[seeds, 'test_f1'].to_numpy(float)
                c = bv.loc[seeds, 'test_f1'].to_numpy(float)
                bs = paired_bootstrap(a, c, args.bootstrap_iters, rng)
                p1, p2 = signflip_p(a, c)
                rows.append({
                    'model': model, 'q': int(q), 'baseline': b, 'n_seeds': len(seeds),
                    'qsvm_bal_f1_mean': a.mean(), 'qsvm_bal_f1_sd': a.std(ddof=1),
                    'base_f1_mean': c.mean(), 'base_f1_sd': c.std(ddof=1),
                    'qsvm_bal_acc_mean': qv.loc[seeds, 'test_accuracy'].mean(),
                    'base_acc_mean': bv.loc[seeds, 'test_accuracy'].mean(),
                    'qsvm_bal_auc_proba_mean': qv.loc[seeds, 'auc_proba'].mean(),
                    'qsvm_bal_auc_decision_mean': qv.loc[seeds, 'auc_decision'].mean(),
                    'base_auc_mean': bv.loc[seeds, 'test_auc'].mean(),
                    'qsvm_bal_wins': int((a > c).sum()), 'ties': int((a == c).sum()), 'qsvm_bal_losses': int((a < c).sum()),
                    'delta_f1_mean': bs['delta_mean'], 'delta_f1_sd': bs['delta_std'],
                    'ci_low_f1': bs['ci_low_95'], 'ci_high_f1': bs['ci_high_95'],
                    'p_bootstrap_f1': bs['p_value'], 'p_signflip_one_sided': p1, 'p_signflip_two_sided': p2,
                    'qsvm_bal_collapse_frac': float((a == 0).mean()), 'base_collapse_frac': float((c == 0).mean()),
                })
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(args.out, 'comparison_balanced.csv'), index=False)

    # ---------------- summary markdown ----------------
    lines = ['# Balanced QSVM vs balanced baselines (test F1, mean over 10 seeds; positive = Private)', '']
    lines += ['## A: reproduction check (rebuilt unweighted QSVM vs stored master_long.csv)', '',
              per_model[['model', 'n_rows', 'rebuilt_f1_mean', 'stored_f1_mean', 'max_absdiff_f1', 'mean_absdiff_f1',
                         'max_absdiff_accuracy', 'mean_absdiff_accuracy', 'max_absdiff_auc', 'mean_absdiff_auc']]
              .round(4).to_markdown(index=False), '',
              f'cells with |mean F1 rebuilt - stored| > 0.01: '
              f'{int(per_cell["mean_f1_dev_gt_0.01"].sum())} of {len(per_cell)}', '']
    if per_cell['mean_f1_dev_gt_0.01'].any():
        lines += [per_cell[per_cell['mean_f1_dev_gt_0.01']][['model', 'q', 'rebuilt_f1_mean', 'stored_f1_mean',
                                                              'max_absdiff_f1', 'mean_absdiff_f1']].round(4)
                  .to_markdown(index=False), '']
    for model in sorted(B.model.unique()):
        sub = comp[comp.model == model]
        piv = sub.pivot(index='q', columns='baseline', values='base_f1_mean')
        piv.insert(0, 'qsvm_bal', sub.groupby('q').qsvm_bal_f1_mean.first())
        piv = piv[['qsvm_bal'] + [b for b in BASELINES if b in piv.columns]]
        wins = sub.pivot(index='q', columns='baseline', values='qsvm_bal_wins')[BASELINES]
        pv = sub.pivot(index='q', columns='baseline', values='p_bootstrap_f1')[BASELINES]
        ps = sub.pivot(index='q', columns='baseline', values='p_signflip_one_sided')[BASELINES]
        bq = B[B.model == model].groupby('q').agg(auc_proba=('auc_proba', 'mean'), auc_decision=('auc_decision', 'mean'),
                                                  collapse=('collapse', 'mean'), n_pred_pos=('n_pred_pos', 'mean'))
        lines += [f'## {model}', '', 'Mean F1:', '', piv.round(3).to_markdown(), '',
                  'QSVM_bal wins / 10 seeds:', '', wins.to_markdown(), '',
                  'Paired bootstrap p (QSVM_bal > baseline):', '', pv.round(3).to_markdown(), '',
                  'Sign-flip p one-sided (QSVM_bal > baseline):', '', ps.round(3).to_markdown(), '',
                  'QSVM_bal AUC (Platt proba vs decision_function), collapse fraction, mean n predicted positive:', '',
                  bq.round(3).to_markdown(), '']
    cells = comp.groupby('baseline').agg(qsvm_bal_f1=('qsvm_bal_f1_mean', 'mean'), base_f1=('base_f1_mean', 'mean'),
                                         wins=('qsvm_bal_wins', 'sum'), ties=('ties', 'sum'), losses=('qsvm_bal_losses', 'sum'),
                                         cells_p_lt_05=('p_bootstrap_f1', lambda s: int((s < 0.05).sum())),
                                         n_cells=('q', 'count'))
    lines += ['## 33-cell averages (mean of the per-cell means)', '', cells.round(4).to_markdown(), '',
              f'QSVM_bal collapse fraction over all rows: {B.collapse.mean():.3f} '
              f'({int(B.collapse.sum())} of {len(B)}); stored unweighted QSVM: '
              f'{A.stored_collapse.mean():.3f} ({int(A.stored_collapse.sum())} of {len(A)}); '
              f'rebuilt unweighted: {A.collapse.mean():.3f} ({int(A.collapse.sum())} of {len(A)})', '',
              f'QSVM_bal auc_proba mean {B.auc_proba.mean():.4f}, auc_decision mean {B.auc_decision.mean():.4f}; '
              f'rows with auc_proba < 0.5: {int((B.auc_proba < 0.5).sum())} of {len(B)}; '
              f'rows with auc_decision < 0.5: {int((B.auc_decision < 0.5).sum())}; '
              f'rows with |auc_proba + auc_decision - 1| < 0.01: {int(((B.auc_proba + B.auc_decision - 1).abs() < 0.01).sum())}', '']
    with open(os.path.join(args.out, 'comparison_balanced_summary.md'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
