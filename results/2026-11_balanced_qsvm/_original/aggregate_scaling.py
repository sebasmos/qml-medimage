#!/usr/bin/env python3
"""
aggregate_scaling.py -- A2 aggregation.

Inputs
  parts/<model>_q<q>.csv          variant (i)  paper path: K_train/tr, K_test raw  (job 27396374)
  parts_scaling/<model>_q<q>.csv  variants (ii) consistent: both / tr, (iii) raw     (job 27397570)
  results/2026-11_baselines/all_baselines.csv   svm_linear_bal, svm_rbf_cv, logreg_bal

Outputs (results/2026-11_balanced_qsvm/)
  scaling_check_all.csv    one row per (model, q, seed, scaling in {paper, consistent, raw}, variant in {unweighted, balanced})
  comparison_scaling.csv   one row per (model, q): mean F1 of the 6 (scaling, variant) combinations, paired wins
                           consistent-vs-paper and raw-vs-paper, and for consistent and raw (both variants) the paired
                           comparison against svm_linear_bal / svm_rbf_cv / logreg_bal (wins, delta, bootstrap CI and p,
                           sign-flip p) as in aggregate_balanced.py
  comparison_scaling_summary.md
"""
import argparse
import glob
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('aggregate_balanced', os.path.join(HERE, 'aggregate_balanced.py'))
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
REPO = ab.REPO

SCALINGS = ['paper', 'consistent', 'raw']
VARIANTS = ['unweighted', 'balanced']
BASES = ['svm_linear_bal', 'svm_rbf_cv', 'logreg_bal']
METRICS = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'auc_proba', 'auc_decision',
           'n_pred_pos', 'collapse', 'n_sv', 'fit_sec']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_balanced_qsvm'))
    ap.add_argument('--all_baselines', default=os.path.join(REPO, 'results/2026-11_baselines/all_baselines.csv'))
    ap.add_argument('--bootstrap-iters', type=int, default=10000)
    ap.add_argument('--bootstrap-seed', type=int, default=42)
    args = ap.parse_args()

    p1 = sorted(glob.glob(os.path.join(args.out, 'parts', '*_q*.csv')))
    p2 = sorted(glob.glob(os.path.join(args.out, 'parts_scaling', '*_q*.csv')))
    paper = pd.concat([pd.read_csv(p) for p in p1], ignore_index=True)
    paper['scaling'] = 'paper'
    other = pd.concat([pd.read_csv(p) for p in p2], ignore_index=True)
    key = ['model', 'q', 'seed', 'scaling', 'variant']
    cols = key + ['n_train', 'n_test', 'test_pos', 'trace_train'] + METRICS
    df = pd.concat([paper[cols], other[cols]], ignore_index=True)
    df['scaling'] = pd.Categorical(df.scaling, SCALINGS, ordered=True)
    df['variant'] = pd.Categorical(df.variant, VARIANTS, ordered=True)
    df = df.sort_values(key).reset_index(drop=True)
    assert df.duplicated(key).sum() == 0
    counts = df.groupby(['scaling', 'variant'], observed=True).size()
    print(f'{len(p1)} paper parts, {len(p2)} scaling parts, {len(df)} rows\n{counts}')
    assert (counts == 330).all(), counts
    df.to_csv(os.path.join(args.out, 'scaling_check_all.csv'), index=False)

    base = pd.read_csv(args.all_baselines).rename(columns={'n_params': 'q'})
    base = base[base.method.isin(BASES)]
    rng = np.random.RandomState(args.bootstrap_seed)

    rows = []
    for model in sorted(df.model.unique()):
        for q in sorted(df[df.model == model].q.unique()):
            cell = df[(df.model == model) & (df.q == q)]
            row = {'model': model, 'q': int(q)}
            piv = {}
            for s in SCALINGS:
                for v in VARIANTS:
                    x = cell[(cell.scaling == s) & (cell.variant == v)].set_index('seed').sort_index()
                    piv[(s, v)] = x
                    row[f'f1_{s}_{v}'] = x.test_f1.mean()
                    row[f'f1sd_{s}_{v}'] = x.test_f1.std(ddof=1)
                    row[f'acc_{s}_{v}'] = x.test_accuracy.mean()
                    row[f'aucd_{s}_{v}'] = x.auc_decision.mean()
                    row[f'aucp_{s}_{v}'] = x.auc_proba.mean()
                    row[f'collapse_{s}_{v}'] = x.collapse.mean()
                    row[f'nsv_{s}_{v}'] = x.n_sv.mean()
                    row[f'npos_{s}_{v}'] = x.n_pred_pos.mean()
            for v in VARIANTS:
                a0 = piv[('paper', v)].test_f1.to_numpy(float)
                for s in ['consistent', 'raw']:
                    a = piv[(s, v)].test_f1.to_numpy(float)
                    row[f'wins_{s}_vs_paper_{v}'] = int((a > a0).sum())
                    row[f'ties_{s}_vs_paper_{v}'] = int((a == a0).sum())
                    row[f'losses_{s}_vs_paper_{v}'] = int((a < a0).sum())
                    row[f'delta_{s}_vs_paper_{v}'] = float((a - a0).mean())
                    row[f'absdev_gt_0.01_{s}_vs_paper_{v}'] = bool(abs(a.mean() - a0.mean()) > 0.01)
                    for b in BASES:
                        bv = base[(base.model == model) & (base.q == q) & (base.method == b)].set_index('seed').sort_index()
                        seeds = sorted(set(piv[(s, v)].index) & set(bv.index))
                        c = bv.loc[seeds, 'test_f1'].to_numpy(float)
                        aa = piv[(s, v)].loc[seeds, 'test_f1'].to_numpy(float)
                        bs = ab.paired_bootstrap(aa, c, args.bootstrap_iters, rng)
                        p1s, p2s = ab.signflip_p(aa, c)
                        pre = f'{s}_{v}_vs_{b}'
                        row[f'{pre}_base_f1'] = c.mean()
                        row[f'{pre}_wins'] = int((aa > c).sum())
                        row[f'{pre}_ties'] = int((aa == c).sum())
                        row[f'{pre}_losses'] = int((aa < c).sum())
                        row[f'{pre}_delta'] = bs['delta_mean']
                        row[f'{pre}_ci_low'] = bs['ci_low_95']
                        row[f'{pre}_ci_high'] = bs['ci_high_95']
                        row[f'{pre}_p_boot'] = bs['p_value']
                        row[f'{pre}_p_signflip'] = p1s
            rows.append(row)
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(args.out, 'comparison_scaling.csv'), index=False)

    # ---------- summary ----------
    L = ['# A2: kernel scaling check (test F1, mean over 10 seeds; positive = Private)', '',
         '(i) paper: K_train/tr, K_test raw. (ii) consistent: K_train/tr, K_test/tr (= C/tr on raw). (iii) raw: no normalisation (C = 1).', '']
    f1cols = [f'f1_{s}_{v}' for v in VARIANTS for s in SCALINGS]
    for model in sorted(comp.model.unique()):
        sub = comp[comp.model == model].set_index('q')
        L += [f'## {model}', '', 'Mean F1 (columns: scaling_variant):', '',
              sub[f1cols].round(3).to_markdown(), '',
              'Paired wins / 10 seeds vs paper path (consistent, raw) and collapse fraction:', '',
              sub[[f'wins_{s}_vs_paper_{v}' for v in VARIANTS for s in ['consistent', 'raw']] +
                  [f'collapse_{s}_{v}' for v in VARIANTS for s in SCALINGS]].round(2).to_markdown(), '',
              'AUC decision / Platt proba:', '',
              sub[[f'aucd_{s}_{v}' for v in VARIANTS for s in SCALINGS] +
                  [f'aucp_{s}_{v}' for v in VARIANTS for s in SCALINGS]].round(3).to_markdown(), '',
              'Wins / 10 vs balanced baselines (consistent and raw):', '',
              sub[[f'{s}_{v}_vs_{b}_wins' for v in VARIANTS for s in ['consistent', 'raw'] for b in BASES]].to_markdown(), '',
              'Bootstrap p (QSVM variant > baseline):', '',
              sub[[f'{s}_{v}_vs_{b}_p_boot' for v in VARIANTS for s in ['consistent', 'raw'] for b in BASES]].round(3).to_markdown(), '']
        L += ['Mean over q: ' + ', '.join(f'{c}={sub[c].mean():.4f}' for c in f1cols), '']
    L += ['## 33-cell averages', '']
    avg = {c: comp[c].mean() for c in f1cols}
    L += ['Mean F1: ' + ', '.join(f'{k}={v:.4f}' for k, v in avg.items()), '']
    for v in VARIANTS:
        for s in ['consistent', 'raw']:
            L += [f'{s}_{v} vs paper_{v}: wins {int(comp[f"wins_{s}_vs_paper_{v}"].sum())}, ties {int(comp[f"ties_{s}_vs_paper_{v}"].sum())}, '
                  f'losses {int(comp[f"losses_{s}_vs_paper_{v}"].sum())} of 330; mean delta {comp[f"delta_{s}_vs_paper_{v}"].mean():+.4f}; '
                  f'cells with |mean F1 diff| > 0.01: {int(comp[f"absdev_gt_0.01_{s}_vs_paper_{v}"].sum())} of 33']
    L += ['']
    for v in VARIANTS:
        for s in SCALINGS:
            x = df[(df.scaling == s) & (df.variant == v)]
            L += [f'{s}_{v}: collapse {int(x.collapse.sum())}/330 = {x.collapse.mean():.3f}; mean n_sv {x.n_sv.mean():.0f}; '
                  f'mean n_pred_pos {x.n_pred_pos.mean():.1f}; auc_decision {x.auc_decision.mean():.4f}; auc_proba {x.auc_proba.mean():.4f}; '
                  f'rows auc_proba<0.5: {int((x.auc_proba < 0.5).sum())}; rows |aucp+aucd-1|<0.01: {int(((x.auc_proba + x.auc_decision - 1).abs() < 0.01).sum())}; '
                  f'rows |aucp-aucd|<0.01: {int(((x.auc_proba - x.auc_decision).abs() < 0.01).sum())}']
    L += ['']
    for v in VARIANTS:
        for s in ['consistent', 'raw']:
            for b in BASES:
                pre = f'{s}_{v}_vs_{b}'
                L += [f'{pre}: QSVM F1 {comp[f"f1_{s}_{v}"].mean():.4f} vs {comp[f"{pre}_base_f1"].mean():.4f}; wins {int(comp[f"{pre}_wins"].sum())}, '
                      f'ties {int(comp[f"{pre}_ties"].sum())}, losses {int(comp[f"{pre}_losses"].sum())} of 330; '
                      f'cells p_boot<0.05: {int((comp[f"{pre}_p_boot"] < 0.05).sum())}; cells p_boot>0.95: {int((comp[f"{pre}_p_boot"] > 0.95).sum())}']
    with open(os.path.join(args.out, 'comparison_scaling_summary.md'), 'w') as f:
        f.write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
