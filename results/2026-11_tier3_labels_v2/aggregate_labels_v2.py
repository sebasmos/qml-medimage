#!/usr/bin/env python
"""
aggregate_labels_v2.py: aggregate results/2026-11_tier3_labels_v2/parts into the files named in
RUNBOOK.md. Statistics are the functions of results/2026-11_tier3_labels/_original/
aggregate_tier3_labels.py (compare, paired_bootstrap, signflip_p), imported unchanged; added here are
the Holm columns, the level-2 test pooled over q, the verdicts, and the comparison with the old folder.

  python aggregate_labels_v2.py [--dir <folder with parts/>] [--parts parts] [--allow-partial]
Inputs and outputs are per-seed aggregates only.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V1_DIR = os.path.join(os.path.dirname(HERE), '2026-11_tier3_labels')
spec = importlib.util.spec_from_file_location('agg_v1', os.path.join(V1_DIR, '_original', 'aggregate_tier3_labels.py'))
agg_v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg_v1)

MODELS = ['medsiglip-448', 'rad-dino']
QS = [4, 8, 16]
LABELS = ['sex_F', 'age_ge65', 'view_PA', 'race_nonwhite', 'mortality']
BASELINES = ['linear_bal', 'rbf_bal']
ALPHA = 0.05
NO_DIFF = 'no difference detected'


def holm(p):
    """Holm step-down adjusted p values (same order as the input)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind='mergesort')
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def verdict(p_adj, delta):
    if p_adj < ALPHA and delta > 0:
        return 'ahead'
    if p_adj < ALPHA and delta < 0:
        return 'behind'
    return NO_DIFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=HERE)
    ap.add_argument('--parts', default='parts')
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--bootstrap-iters', type=int, default=10000)
    ap.add_argument('--bootstrap-seed', type=int, default=42)
    a = ap.parse_args()
    out = a.dir
    parts = os.path.join(out, a.parts)
    files = sorted(glob.glob(os.path.join(parts, '*_q*_*.csv')))
    g_res = [p for p in files if not p.endswith('_complexity.csv')]
    g_cpx = [p for p in files if p.endswith('_complexity.csv')]
    G = pd.concat([pd.read_csv(p) for p in g_res], ignore_index=True)
    assert G.duplicated(['model', 'q', 'label', 'seed', 'method']).sum() == 0
    G = G.sort_values(['model', 'q', 'label', 'seed', 'method']).reset_index(drop=True)
    seeds = sorted(G.seed.unique())
    n_seeds = len(seeds)
    expected = len(MODELS) * len(QS) * len(LABELS) * 10 * 3
    print(f'{len(g_res)} result parts, {len(g_cpx)} complexity parts, {len(G)} rows, seeds {seeds}')
    if not a.allow_partial:
        assert len(g_res) == 30 and len(g_cpx) == 30, (len(g_res), len(g_cpx))
        assert len(G) == expected and seeds == list(range(10)), (len(G), seeds)
        assert (G.meta_source == 'own').all(), G.meta_source.value_counts().to_dict()
    G.to_csv(os.path.join(out, 'labels_all.csv'), index=False)

    # ------------------------------------------------ level 1: per cell, as tier3_labels plus Holm
    rng = np.random.RandomState(a.bootstrap_seed)
    comp = agg_v1.compare(G, ['model', 'q', 'label'], 'qsvm_bal', BASELINES, rng, a.bootstrap_iters)
    comp = comp.rename(columns={c: c.replace('ref_', 'qsvm_bal_') for c in comp.columns})
    comp['p_min_attainable_two_sided'] = 2.0 / (2.0 ** comp.n_seeds)
    comp['p_holm_cells30'] = np.nan
    for b in BASELINES:
        m = comp.baseline == b
        comp.loc[m, 'p_holm_cells30'] = holm(comp.loc[m, 'p_signflip_two_sided'].to_numpy())
        comp.loc[m, 'holm_family_size'] = int(m.sum())
    comp['p_holm_all60'] = holm(comp.p_signflip_two_sided.to_numpy())
    comp['verdict_cell_holm30'] = [verdict(p, d) for p, d in zip(comp.p_holm_cells30, comp.delta_f1_mean)]
    comp['nominal_raw_p_below_0.05'] = comp.p_signflip_two_sided < ALPHA
    comp.to_csv(os.path.join(out, 'labels_comparison.csv'), index=False)

    # ------------------------------------------------ level 2: per (encoder, label), pooled over q
    wide = G.pivot_table(index=['model', 'label', 'q', 'seed'], columns='method', values='test_f1').reset_index()
    rng2 = np.random.RandomState(a.bootstrap_seed)
    rows = []
    for (model, label), g in wide.groupby(['model', 'label']):
        for b in BASELINES:
            g = g.assign(delta=g.qsvm_bal - g[b])
            cnt = g.groupby('seed').q.nunique()
            full = cnt[cnt == g.q.nunique()].index
            d = g[g.seed.isin(full)].groupby('seed').delta.mean().sort_index().to_numpy(float)
            zero = np.zeros_like(d)
            bs = agg_v1.paired_bootstrap(d, zero, a.bootstrap_iters, rng2)
            p1, p2 = agg_v1.signflip_p(d, zero)
            rows.append({'model': model, 'label': label, 'baseline': b, 'n_seeds': len(d), 'n_q_pooled': int(g.q.nunique()),
                         'delta_f1_mean': bs['delta_mean'], 'delta_f1_sd': bs['delta_std'],
                         'ci_low_f1': bs['ci_low_95'], 'ci_high_f1': bs['ci_high_95'],
                         'seeds_delta_pos': int((d > 0).sum()), 'seeds_delta_zero': int((d == 0).sum()),
                         'seeds_delta_neg': int((d < 0).sum()),
                         'p_signflip_one_sided': p1, 'p_signflip_two_sided': p2,
                         'p_min_attainable_two_sided': 2.0 / (2.0 ** len(d))})
    pooled = pd.DataFrame(rows)
    pooled['p_holm_20'] = holm(pooled.p_signflip_two_sided.to_numpy())
    pooled['holm_family_size'] = len(pooled)
    pooled['verdict_holm20'] = [verdict(p, d) for p, d in zip(pooled.p_holm_20, pooled.delta_f1_mean)]
    pooled.to_csv(os.path.join(out, 'labels_pooled_over_q.csv'), index=False)

    # ------------------------------------------------ complexity (descriptive), as tier3_labels
    X = pd.concat([pd.read_csv(p) for p in g_cpx], ignore_index=True)
    X = X.sort_values(['model', 'q', 'label', 'seed', 'kernel']).reset_index(drop=True)
    X.to_csv(os.path.join(out, 'labels_complexity.csv'), index=False)
    piv = X.pivot_table(index=['model', 'q', 'label'], columns='kernel', values='s_K', aggfunc='mean').reset_index()
    piv = piv.rename(columns={'quantum': 's_Q', 'linear': 's_lin', 'rbf_scale': 's_RBF'})
    piv['s_Q_over_s_RBF'] = piv.s_Q / piv.s_RBF
    per_seed = X.pivot_table(index=['model', 'q', 'label', 'seed'], columns='kernel', values='s_K').reset_index()
    per_seed['q_lt_rbf'] = per_seed.quantum < per_seed.rbf_scale
    piv = piv.merge(per_seed.groupby(['model', 'q', 'label']).agg(n_seeds=('seed', 'count'),
                                                                    seeds_sQ_lt_sRBF=('q_lt_rbf', 'sum')).reset_index(),
                    on=['model', 'q', 'label'])
    bal = G[G.method == 'qsvm_bal'].groupby(['model', 'q', 'label']).agg(
        pos_frac=('pos_frac', 'mean'), test_pos_mean=('test_pos', 'mean'), n_rows_mean=('n_rows', 'mean'),
        n_dropped_na_total=('n_dropped_na', 'sum')).reset_index()
    piv = piv.merge(bal, on=['model', 'q', 'label'])
    piv.to_csv(os.path.join(out, 'labels_complexity_summary.csv'), index=False)

    # ------------------------------------------------ comparison with the old folder
    lines_v1 = []
    v1_all_p = os.path.join(V1_DIR, 'labels_all.csv')
    v1_cmp_p = os.path.join(V1_DIR, 'labels_comparison.csv')
    if os.path.exists(v1_all_p) and os.path.exists(v1_cmp_p):
        v1c = pd.read_csv(v1_cmp_p)
        keys = ['model', 'q', 'label', 'baseline']
        d = comp[keys + ['n_seeds', 'delta_f1_mean', 'p_signflip_two_sided', 'p_holm_cells30', 'verdict_cell_holm30',
                         'nominal_raw_p_below_0.05']].rename(
            columns={'n_seeds': 'v2_n_seeds', 'delta_f1_mean': 'v2_delta_f1_mean', 'p_signflip_two_sided': 'v2_p_two_sided',
                     'p_holm_cells30': 'v2_p_holm_cells30', 'verdict_cell_holm30': 'v2_verdict_cell',
                     'nominal_raw_p_below_0.05': 'v2_nominal'})
        d = d.merge(v1c[keys + ['n_seeds', 'delta_f1_mean', 'p_signflip_two_sided']].rename(
            columns={'n_seeds': 'v1_n_seeds', 'delta_f1_mean': 'v1_delta_f1_mean', 'p_signflip_two_sided': 'v1_p_two_sided'}),
            on=keys, how='left')
        w04 = wide[wide.seed.isin(range(5))]
        r04 = []
        for (model, label, q), g in w04.groupby(['model', 'label', 'q']):
            for b in BASELINES:
                r04.append({'model': model, 'q': q, 'label': label, 'baseline': b,
                            'v2_delta_f1_mean_seeds0to4': float((g.qsvm_bal - g[b]).mean())})
        d = d.merge(pd.DataFrame(r04), on=keys, how='left')
        d['v1_verdict_cell'] = NO_DIFF  # 5 seeds: two-sided p cannot go below 0.0625
        d['delta_change_v2_minus_v1'] = d.v2_delta_f1_mean - d.v1_delta_f1_mean
        d['sign_changed'] = (np.sign(d.v2_delta_f1_mean) != np.sign(d.v1_delta_f1_mean)) & d.v1_delta_f1_mean.notna()
        d['verdict_changed'] = d.v2_verdict_cell != d.v1_verdict_cell
        d.to_csv(os.path.join(out, 'delta_vs_v1.csv'), index=False)

        v1a = pd.read_csv(v1_all_p)
        mk = ['model', 'q', 'label', 'seed', 'method']
        j = G[mk + ['test_f1', 'n_rows', 'source_file']].merge(
            v1a[mk + ['test_f1', 'n_rows', 'source_file']], on=mk, suffixes=('_v2', '_v1'))
        j['abs_diff'] = (j.test_f1_v2 - j.test_f1_v1).abs()
        j['group'] = np.where(j.model == 'rad-dino', 'rad-dino seeds 0 to 4 (same files)',
                              np.where(j.seed == 0, 'medsiglip-448 seed 0 (MedSigLIP in both folders)',
                                       'medsiglip-448 seeds 1 to 4 (old = generic SigLIP)'))
        rc = j.groupby('group').agg(n_rows_compared=('abs_diff', 'size'), max_abs_diff_test_f1=('abs_diff', 'max'),
                                    mean_abs_diff_test_f1=('abs_diff', 'mean'),
                                    n_identical_1e9=('abs_diff', lambda s: int((s <= 1e-9).sum())),
                                    same_file_name=('source_file_v2', lambda s: bool((s == j.loc[s.index, 'source_file_v1']).all())),
                                    same_n_rows=('n_rows_v2', lambda s: bool((s == j.loc[s.index, 'n_rows_v1']).all()))).reset_index()
        rd = rc[rc.group.str.startswith('rad-dino')]
        rc['check'] = ''
        if len(rd):
            ok = bool(rd.max_abs_diff_test_f1.iloc[0] <= 1e-9)
            rc.loc[rd.index, 'check'] = 'PASS' if ok else 'FAIL'
        rc.to_csv(os.path.join(out, 'repro_check_v1.csv'), index=False)
        lines_v1 += ['# Reproduction check against results/2026-11_tier3_labels (seeds 0 to 4)', '', rc.to_markdown(index=False), '',
                     '# Change against the old table, per cell', '',
                     f'Cells with a sign change of the mean delta: {int(d.sign_changed.sum())} of {len(d)}. '
                     f'Cells whose verdict changed: {int(d.verdict_changed.sum())} of {len(d)}.', '',
                     d[keys + ['v1_n_seeds', 'v1_delta_f1_mean', 'v2_delta_f1_mean_seeds0to4', 'v2_delta_f1_mean', 'v2_p_two_sided',
                               'v2_p_holm_cells30', 'sign_changed', 'v2_nominal']].round(4).to_markdown(index=False), '']

    # ------------------------------------------------ versions and summary
    import scipy
    import sklearn
    with open(os.path.join(out, 'versions.json'), 'w') as f:
        json.dump({'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__,
                   'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'n_seeds': n_seeds,
                   'bootstrap_iters': a.bootstrap_iters, 'bootstrap_seed': a.bootstrap_seed}, f, indent=1)

    L = ['# Other labels on clean embeddings (balanced, C = 1; test F1 of the pre-specified minority class)', '',
         f'Seeds: {seeds[0]} to {seeds[-1]} ({n_seeds}). Smallest attainable exact two-sided sign-flip p: {2.0 / 2 ** n_seeds:.5f}. '
         f'Smallest attainable Holm-adjusted p: {min(1.0, 30 * 2.0 / 2 ** n_seeds):.4f} per cell (30 cells per comparator), '
         f'{min(1.0, 20 * 2.0 / 2 ** n_seeds):.4f} for the 20 tests pooled over q.', '']
    bal2 = G[G.method == 'qsvm_bal'].groupby(['model', 'label']).agg(
        pos_frac=('pos_frac', 'mean'), n_rows=('n_rows', 'mean'), test_pos=('test_pos', 'mean'),
        n_dropped_na=('n_dropped_na', 'max')).round(3)
    L += ['Class balance (mean over cells and seeds; n_dropped_na is the largest per-seed count):', '', bal2.to_markdown(), '']
    L += ['# Level 2: per label and encoder, pooled over q (confirmatory, Holm over 20 tests)', '',
          pooled[['model', 'label', 'baseline', 'n_seeds', 'delta_f1_mean', 'ci_low_f1', 'ci_high_f1', 'seeds_delta_pos',
                  'seeds_delta_neg', 'p_signflip_two_sided', 'p_holm_20', 'verdict_holm20']].round(4).to_markdown(index=False), '',
          'Verdict counts: ' + json.dumps(pooled.groupby('baseline').verdict_holm20.value_counts().to_dict().__repr__()), '']
    L += ['# Level 1: per cell (descriptive; Holm over the 30 cells of each comparator)', '']
    for model in MODELS:
        sub = G[G.model == model]
        if not len(sub):
            continue
        f1 = sub.pivot_table(index=['label', 'q'], columns='method', values='test_f1', aggfunc='mean')[['qsvm_bal', 'linear_bal', 'rbf_bal']]
        cc = comp[comp.model == model].set_index(['label', 'q'])
        for b, s in [('linear_bal', 'lin'), ('rbf_bal', 'rbf')]:
            c = cc[cc.baseline == b]
            f1[f'd_{s}'] = c.delta_f1_mean
            f1[f'wins_{s}'] = c.qsvm_bal_wins
            f1[f'p2_{s}'] = c.p_signflip_two_sided
            f1[f'holm_{s}'] = c.p_holm_cells30
        f1['collapse_q'] = sub[sub.method == 'qsvm_bal'].groupby(['label', 'q']).collapse.mean()
        px = piv[piv.model == model].set_index(['label', 'q'])
        f1['s_Q'] = px.s_Q
        f1['s_RBF'] = px.s_RBF
        f1['sQ_lt_sRBF'] = px.seeds_sQ_lt_sRBF
        L += [f'## {model}', '', f1.round(4).to_markdown(), '']
    nom = comp[comp['nominal_raw_p_below_0.05']]
    L += [f'Cells with raw two-sided p below 0.05 (nominal, not multiplicity controlled): {len(nom)} of {len(comp)}; '
          f'cells with Holm-adjusted p below 0.05: {int((comp.p_holm_cells30 < ALPHA).sum())}.', '']
    if len(nom):
        L += [nom[['model', 'q', 'label', 'baseline', 'delta_f1_mean', 'qsvm_bal_wins', 'qsvm_bal_losses', 'p_signflip_two_sided',
                   'p_holm_cells30']].round(4).to_markdown(index=False), '']
    L += lines_v1
    with open(os.path.join(out, 'summary_tables.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
