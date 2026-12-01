#!/usr/bin/env python3
"""
aggregate_tier3_labels.py -- Aggregate results/2026-11_tier3_labels/parts/*.csv.

C: tier3_all.csv (one row per model, q, seed, method), tier3_comparison.csv (per model, q, baseline:
   qsvm_tuned vs rbf_tuned / linear_tuned / logreg_tuned, paired over seeds), tier3_hyperparams.csv
   (chosen beta / C counts per model, q).
G: labels_all.csv, labels_comparison.csv (qsvm_bal vs linear_bal / rbf_bal per model, q, label),
   labels_complexity.csv (per seed) and labels_complexity_summary.csv (means, s_Q / s_RBF).
Paired statistics as results/2026-11_balanced_qsvm/aggregate_balanced.py: paired bootstrap (10k, seed 42),
exact sign-flip p one- and two-sided.
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')


def paired_bootstrap(a, b, n_iters, rng):
    n = len(a)
    deltas = a - b
    boot = np.array([np.mean(a[idx] - b[idx]) for idx in (rng.randint(0, n, size=n) for _ in range(n_iters))])
    return {'delta_mean': float(np.mean(deltas)),
            'delta_std': float(np.std(deltas, ddof=1)) if n > 1 else float('nan'),
            'ci_low_95': float(np.percentile(boot, 2.5)), 'ci_high_95': float(np.percentile(boot, 97.5)),
            'p_value': float(np.mean(boot <= 0))}


def signflip_p(a, b):
    d = a - b
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    null = (signs * d[None, :]).mean(axis=1)
    return float(np.mean(null >= obs - 1e-12)), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def compare(df, keys, ref_method, baselines, rng, n_iters, metric='test_f1'):
    rows = []
    for key, g in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        ref = g[g.method == ref_method].set_index('seed')
        for b in baselines:
            bv = g[g.method == b].set_index('seed')
            seeds = sorted(set(ref.index) & set(bv.index))
            if not seeds:
                continue
            a = ref.loc[seeds, metric].to_numpy(float)
            c = bv.loc[seeds, metric].to_numpy(float)
            bs = paired_bootstrap(a, c, n_iters, rng)
            p1, p2 = signflip_p(a, c)
            rows.append({**dict(zip(keys, key)), 'baseline': b, 'n_seeds': len(seeds),
                         'ref_f1_mean': a.mean(), 'ref_f1_sd': a.std(ddof=1) if len(a) > 1 else np.nan,
                         'base_f1_mean': c.mean(), 'base_f1_sd': c.std(ddof=1) if len(c) > 1 else np.nan,
                         'ref_acc_mean': ref.loc[seeds, 'test_accuracy'].mean(), 'base_acc_mean': bv.loc[seeds, 'test_accuracy'].mean(),
                         'ref_auc_mean': ref.loc[seeds, 'test_auc_decision'].mean(), 'base_auc_mean': bv.loc[seeds, 'test_auc_decision'].mean(),
                         'ref_wins': int((a > c).sum()), 'ties': int((a == c).sum()), 'ref_losses': int((a < c).sum()),
                         'delta_f1_mean': bs['delta_mean'], 'delta_f1_sd': bs['delta_std'],
                         'ci_low_f1': bs['ci_low_95'], 'ci_high_f1': bs['ci_high_95'], 'p_bootstrap_f1': bs['p_value'],
                         'p_signflip_one_sided': p1, 'p_signflip_two_sided': p2,
                         'ref_collapse_frac': float(ref.loc[seeds, 'collapse'].mean()),
                         'base_collapse_frac': float(bv.loc[seeds, 'collapse'].mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_tier3_labels'))
    ap.add_argument('--bootstrap-iters', type=int, default=10000)
    ap.add_argument('--bootstrap-seed', type=int, default=42)
    a = ap.parse_args()
    rng = np.random.RandomState(a.bootstrap_seed)
    parts = os.path.join(a.out, 'parts')
    lines = []

    # ---------------- C
    c_files = [p for p in sorted(glob.glob(os.path.join(parts, '*_q*.csv')))
               if '_complexity' not in p and len(os.path.basename(p)[:-4].split('_q')[-1].split('_')) == 1]
    if c_files:
        C = pd.concat([pd.read_csv(p) for p in c_files], ignore_index=True)
        assert C.duplicated(['model', 'q', 'seed', 'method']).sum() == 0
        C = C.sort_values(['model', 'q', 'seed', 'method'])
        C.drop(columns=[c for c in ['cv_table'] if c in C.columns]).to_csv(os.path.join(a.out, 'tier3_all.csv'), index=False)
        C.to_csv(os.path.join(a.out, 'tier3_all_with_cvtable.csv'), index=False)
        comp = compare(C, ['model', 'q'], 'qsvm_tuned', ['rbf_tuned', 'linear_tuned', 'logreg_tuned'], rng, a.bootstrap_iters)
        comp = comp.rename(columns={c: c.replace('ref_', 'qsvm_tuned_') for c in comp.columns})
        comp.to_csv(os.path.join(a.out, 'tier3_comparison.csv'), index=False)
        qs = C[C.method == 'qsvm_tuned'].copy()
        qs['beta'] = qs.hyperparams.str.extract(r'beta=([\d.]+)').astype(float)
        qs['C'] = qs.hyperparams.str.extract(r'C=([\d.]+)').astype(float)
        hp = qs.groupby(['model', 'q']).agg(
            n=('seed', 'count'),
            beta_counts=('beta', lambda s: ';'.join(f'{k}:{v}' for k, v in s.value_counts().sort_index().items())),
            C_counts=('C', lambda s: ';'.join(f'{k:g}:{v}' for k, v in s.value_counts().sort_index().items())),
            cv_f1_mean=('cv_f1', 'mean'), cv_f1_beta1_C1_mean=('cv_f1_beta1_C1', 'mean'),
            test_f1_mean=('test_f1', 'mean'), collapse=('collapse', 'mean')).reset_index()
        rb = C[C.method == 'rbf_tuned'].copy()
        rb['C'] = rb.hyperparams.str.extract(r'C=([\d.]+)').astype(float)
        rb['gf'] = rb.hyperparams.str.extract(r'gamma_factor=([\d.e+-]+)').astype(float)
        hp_r = rb.groupby(['model', 'q']).agg(
            rbf_C_counts=('C', lambda s: ';'.join(f'{k:g}:{v}' for k, v in s.value_counts().sort_index().items())),
            rbf_gamma_factor_counts=('gf', lambda s: ';'.join(f'{k:g}:{v}' for k, v in s.value_counts().sort_index().items()))).reset_index()
        hp = hp.merge(hp_r, on=['model', 'q'])
        hp.to_csv(os.path.join(a.out, 'tier3_hyperparams.csv'), index=False)
        lines += ['# C: tuned QSVM vs tuned baselines (test F1, positive = Private)', '']
        for model in sorted(C.model.unique()):
            sub = C[C.model == model]
            piv = sub.pivot_table(index='q', columns='method', values='test_f1', aggfunc='mean')[
                ['qsvm_tuned', 'rbf_tuned', 'linear_tuned', 'logreg_tuned']]
            cc = comp[comp.model == model]
            wins = cc.pivot(index='q', columns='baseline', values='qsvm_tuned_wins')
            pb = cc.pivot(index='q', columns='baseline', values='p_bootstrap_f1')
            ps = cc.pivot(index='q', columns='baseline', values='p_signflip_one_sided')
            lines += [f'## {model}', '', 'Mean F1:', '', piv.round(4).to_markdown(), '',
                      'QSVM_tuned wins / n seeds:', '', wins.to_markdown(), '',
                      'Paired bootstrap p (QSVM_tuned > baseline):', '', pb.round(3).to_markdown(), '',
                      'Sign-flip p one-sided:', '', ps.round(3).to_markdown(), '',
                      'Chosen hyperparameters:', '',
                      hp[hp.model == model][['q', 'beta_counts', 'C_counts', 'cv_f1_mean', 'cv_f1_beta1_C1_mean',
                                             'rbf_C_counts', 'rbf_gamma_factor_counts']].round(4).to_markdown(index=False), '']
        print(f'C: {len(c_files)} parts, {len(C)} rows')

    # ---------------- G
    g_files = sorted(glob.glob(os.path.join(parts, '*_q*_*.csv')))
    g_res = [p for p in g_files if '_complexity' not in p]
    g_cpx = [p for p in g_files if p.endswith('_complexity.csv')]
    if g_res:
        G = pd.concat([pd.read_csv(p) for p in g_res], ignore_index=True)
        assert G.duplicated(['model', 'q', 'label', 'seed', 'method']).sum() == 0
        G = G.sort_values(['model', 'q', 'label', 'seed', 'method'])
        G.to_csv(os.path.join(a.out, 'labels_all.csv'), index=False)
        gcomp = compare(G, ['model', 'q', 'label'], 'qsvm_bal', ['linear_bal', 'rbf_bal'], rng, a.bootstrap_iters)
        gcomp = gcomp.rename(columns={c: c.replace('ref_', 'qsvm_bal_') for c in gcomp.columns})
        gcomp.to_csv(os.path.join(a.out, 'labels_comparison.csv'), index=False)
        X = pd.concat([pd.read_csv(p) for p in g_cpx], ignore_index=True)
        X.to_csv(os.path.join(a.out, 'labels_complexity.csv'), index=False)
        piv = X.pivot_table(index=['model', 'q', 'label'], columns='kernel', values='s_K', aggfunc='mean').reset_index()
        piv = piv.rename(columns={'quantum': 's_Q', 'linear': 's_lin', 'rbf_scale': 's_RBF'})
        piv['s_Q_over_s_RBF'] = piv.s_Q / piv.s_RBF
        per_seed = X.pivot_table(index=['model', 'q', 'label', 'seed'], columns='kernel', values='s_K').reset_index()
        per_seed['q_lt_rbf'] = per_seed.quantum < per_seed.rbf_scale
        piv = piv.merge(per_seed.groupby(['model', 'q', 'label']).agg(n_seeds=('seed', 'count'),
                                                                        seeds_sQ_lt_sRBF=('q_lt_rbf', 'sum')).reset_index(),
                        on=['model', 'q', 'label'])
        bal = G[G.method == 'qsvm_bal'].groupby(['model', 'q', 'label']).agg(pos_frac=('pos_frac', 'mean'),
                                                                               test_pos_mean=('test_pos', 'mean')).reset_index()
        piv = piv.merge(bal, on=['model', 'q', 'label'])
        piv.to_csv(os.path.join(a.out, 'labels_complexity_summary.csv'), index=False)
        lines += ['# G: pre-registered labels (balanced, C = 1; test F1 of the pre-specified minority class)', '']
        bal2 = G[G.method == 'qsvm_bal'].groupby('label').agg(pos_frac=('pos_frac', 'mean'), n_rows=('n_rows', 'mean'),
                                                                test_pos=('test_pos', 'mean')).round(3)
        lines += ['Class balance (mean over cells):', '', bal2.to_markdown(), '']
        for model in sorted(G.model.unique()):
            sub = G[G.model == model]
            f1 = sub.pivot_table(index=['label', 'q'], columns='method', values='test_f1', aggfunc='mean')[['qsvm_bal', 'linear_bal', 'rbf_bal']]
            cc = gcomp[gcomp.model == model].set_index(['label', 'q'])
            f1['wins_vs_lin'] = cc[cc.baseline == 'linear_bal']['qsvm_bal_wins']
            f1['p_boot_lin'] = cc[cc.baseline == 'linear_bal']['p_bootstrap_f1']
            f1['p_sf_lin'] = cc[cc.baseline == 'linear_bal']['p_signflip_one_sided']
            f1['wins_vs_rbf'] = cc[cc.baseline == 'rbf_bal']['qsvm_bal_wins']
            f1['p_boot_rbf'] = cc[cc.baseline == 'rbf_bal']['p_bootstrap_f1']
            f1['p_sf_rbf'] = cc[cc.baseline == 'rbf_bal']['p_signflip_one_sided']
            f1['collapse_q'] = sub[sub.method == 'qsvm_bal'].groupby(['label', 'q']).collapse.mean()
            px = piv[piv.model == model].set_index(['label', 'q'])
            f1['s_Q'] = px.s_Q
            f1['s_RBF'] = px.s_RBF
            f1['s_lin'] = px.s_lin
            lines += [f'## {model}', '', f1.round(3).to_markdown(), '']
        print(f'G: {len(g_res)} result parts, {len(g_cpx)} complexity parts, {len(G)} rows')

    with open(os.path.join(a.out, 'summary_tables.md'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
