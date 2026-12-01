#!/usr/bin/env python
"""cite_ent.py -- prints, from ent_comparison.csv, ent_all_results.csv and parts_ent/, the numbers cited in the README section for C4 (entangling circuits at 64, 128, 256 qubits),
so that no cited number is typed by hand. Aggregates only (PhysioNet DUA)."""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
CIRCUITS = ['zz2', 'hwe2', 'hwe3']
pd.set_option('display.width', 250)
c = pd.read_csv(os.path.join(HERE, 'ent_comparison.csv'))
c['q'] = c.q.astype(str)


def row(metric, q, model, method, vs_method):
    r = c[(c.metric == metric) & (c.q == q) & (c.model == model) & (c.method == method) & (c.vs_method == vs_method)]
    return r.iloc[0] if len(r) else None


def fmt(r):
    if r is None:
        return 'n/a'
    return f"{r.mean_delta:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {int(r.wins)}/{int(r.n_seeds)} p {r.p:.4f} Holm {r.p_holm:.3f}" + (f" (levels {r.mean_method:.4f} vs {r.mean_vs:.4f})" if r.q != 'pooled' else '')


def show(title, pairs, metrics=('auc', 'f1'), qs=('pooled',)):
    print('=' * 30, title)
    for metric in metrics:
        for q in qs:
            for a, b in pairs:
                print(f"  {a} minus {b} ({metric}, q {q}): " + ' | '.join(fmt(row(metric, q, m, a, b)) for m in MODELS))


for circ in CIRCUITS:
    show(f'{circ}: tuned fidelity and tuned projected kernel against the tuned RBF and each other (MedSigLIP | RAD-DINO)',
         [(f'fid_{circ}_cv', 'rbf_cv'), (f'pqk_{circ}_cvgrid', 'rbf_cv'), (f'pqk_{circ}_cvgrid', f'fid_{circ}_cv')], metrics=('auc',), qs=('pooled', '64', '128', '256'))
for circ in CIRCUITS:
    show(f'{circ}: kernels at the bandwidth rule, as run and at the median footing',
         [(f'pqk_{circ}_rule_med', f'fid_{circ}_rule'), (f'pqk_{circ}_rule_med', f'fid_{circ}_rule_exp'), (f'pqk_{circ}_rule_med', 'rbf_cv'), (f'fid_{circ}_rule_exp', 'rbf_cv'),
          (f'pqk_{circ}_rule_cv', f'pqk_{circ}_rule_med')], metrics=('auc',), qs=('pooled',))
show('hybrid sets against the classical set C9 under the same rule', [(f'{s}_{r}', f'C9_{r}') for s in ('HE', 'HEx') for r in ('avg', 'cka_select', 'cv_select')], metrics=('auc',), qs=('pooled',))
show('hybrid sets against the best classical method of each cell (post hoc)', [(f'{s}_{r}', 'bar of each cell') for s in ('HE', 'HEx') for r in ('avg', 'cka_select', 'cv_select')], metrics=('auc',), qs=('pooled',))
bar = c[(c.metric == 'auc') & (c.q != 'pooled')][['model', 'q', 'bar_method']].drop_duplicates() if 'bar_method' in c.columns else None
if bar is not None:
    print('  best classical method per cell:', bar.to_dict('records'))

# ---------------------------------------------------------------- concentration and floor statistics
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'geo_*.csv')))], ignore_index=True)
print('=' * 30, 'concentration of the fidelity kernels (mean over seeds): share of off-diagonal entries below 1e-3, median raw fidelity (log10), share below 1e-16')
gg = geo.groupby(['model', 'q', 'kernel'])[['frac_below_1e-3', 'log10_median_raw', 'frac_raw_below_1e-16', 'eff_rank', 'g_rbf_to_k']].mean()
for circ in CIRCUITS:
    for suffix in ('b0.5' if circ == 'zz2' else 'b1', 'rule'):
        for q in (64, 128, 256):
            vals = []
            for m in MODELS:
                try:
                    r = gg.loc[(m, q, f'fid_{circ}_{suffix}')]
                    vals.append(f"{100 * r['frac_below_1e-3']:.1f}% below 1e-3, log10 median {r['log10_median_raw']:.1f}, {100 * r['frac_raw_below_1e-16']:.1f}% below 1e-16")
                except KeyError:
                    vals.append('n/a')
            print(f'  fid_{circ}_{suffix} q={q}: ' + ' | '.join(vals))
print('  projected kernels (median gamma): share below 1e-3 / eff rank / g(RBF to kernel):')
for circ in CIRCUITS:
    for q in (64, 256):
        vals = []
        for m in MODELS:
            try:
                r = gg.loc[(m, q, f'pqk_{circ}_rule')]
                vals.append(f"{100 * r['frac_below_1e-3']:.1f}% / {r['eff_rank']:.0f} / {r['g_rbf_to_k']:.2f}")
            except KeyError:
                vals.append('n/a')
        print(f'  pqk_{circ}_rule q={q}: ' + ' | '.join(vals))

# ---------------------------------------------------------------- where the tuned choices sit
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'res_*.csv')))], ignore_index=True)
print('=' * 30, 'where the CV pick of the fidelity angle scale and of the projected-kernel (scale, multiplier) sits')
for circ in CIRCUITS:
    fc = res[res.method == f'fid_{circ}_cv'].copy()
    if len(fc):
        fc['beta'] = fc.detail.map(lambda s: float(json.loads(s)['beta']))
        print(f"  fid_{circ}_cv: smallest scale (0.0078125) in {100 * (fc.beta <= 0.0078125 + 1e-9).mean():.0f}% of {len(fc)} runs; by q: " +
              ', '.join(f"{q}: {100 * (fc[fc.q == q].beta <= 0.0078125 + 1e-9).mean():.0f}%" for q in (64, 128, 256)) + f"; median scale {fc.beta.median():.3f}")
    pc = res[res.method == f'pqk_{circ}_cvgrid'].copy()
    if len(pc):
        pc['beta'] = pc.detail.map(lambda s: float(json.loads(s)['beta']))
        pc['mult'] = pc.detail.map(lambda s: float(json.loads(s)['mult']))
        print(f"  pqk_{circ}_cvgrid: smallest scale in {100 * (pc.beta <= 0.0078125 + 1e-9).mean():.0f}%, smallest multiplier (0.25) in {100 * (pc.mult <= 0.25 + 1e-9).mean():.0f}%, largest (4.0) in {100 * (pc.mult >= 4.0 - 1e-9).mean():.0f}% of {len(pc)} runs")
print('=' * 30, 'seeds present per cell and method counts:', res.groupby(['model', 'q']).seed.nunique().to_dict())

# ---------------------------------------------------------------- the tuned RBF of this run (seven widths) against the nine-width one of the main experiment (same cells and seeds)
bres = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
bres['label'] = bres.label.astype(str)
bres = bres[(bres.label == 'insurance') & (bres.planted == 'none') & (bres.ntrain >= 1800) & (bres.q >= 64) & (bres.method == 'rbf_cv')]
j = bres[['model', 'q', 'seed', 'auc', 'detail']].merge(res[res.method == 'rbf_cv'][['model', 'q', 'seed', 'auc', 'detail']], on=['model', 'q', 'seed'], suffixes=('_nine', '_seven'))
pick = lambda s: next(iter(json.loads(s)), None)
print('=' * 30, 'tuned RBF: nine widths (main experiment) against the seven widths used here, same cells and seeds')
print(f"  {len(j)} runs; same width picked in {int((j.detail_nine.map(pick) == j.detail_seven.map(pick)).sum())}; largest absolute AUC difference {np.abs(j.auc_nine - j.auc_seven).max():.4f}; "
      f"the two widest widths of the main experiment (1/64, 1/256) picked in {int(j.detail_nine.map(pick).isin(['rbf_g1/64', 'rbf_g1/256']).sum())} runs")
ball = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
ball['label'] = ball.label.astype(str)
ball = ball[(ball.label == 'insurance') & (ball.planted == 'none') & (ball.ntrain >= 1800) & (ball.q >= 64)]
for meth in ('linear', 'rbf_scale', 'rbf_cv'):
    jj = ball[ball.method == meth][['model', 'q', 'seed', 'auc']].merge(res[res.method == meth][['model', 'q', 'seed', 'auc']], on=['model', 'q', 'seed'], suffixes=('_main', '_ent'))
    print(f"  {meth}: {len(jj)} shared runs, largest absolute AUC difference between the main and the entangling run {np.abs(jj.auc_main - jj.auc_ent).max():.5f}, mean {np.abs(jj.auc_main - jj.auc_ent).mean():.5f}")

# ---------------------------------------------------------------- the two batches of seeds (0-9 first, 10-19 afterwards with the final grid) and the recomputation of seeds 10-19
def per_seed_mean_diff(df, a, b):
    """per encoder: per-seed mean over the three q cells of auc(a) - auc(b)"""
    out = {}
    for m in MODELS:
        piv = df[df.model == m].pivot_table(index=['q', 'seed'], columns='method', values='auc')
        if a in piv and b in piv:
            out[m] = (piv[a] - piv[b]).dropna().groupby('seed').mean()
    return out


print('=' * 30, 'tuned kernels against the tuned RBF, seeds 0-9 and seeds 10-19 separately (per-seed mean over q = 64, 128, 256): mean difference [early | late] and their gap, MedSigLIP | RAD-DINO')
gaps = []
for circ in CIRCUITS:
    for a in (f'fid_{circ}_cv', f'pqk_{circ}_cvgrid'):
        d = per_seed_mean_diff(res, a, 'rbf_cv')
        cells = []
        for m in MODELS:
            e, l = d[m][d[m].index < 10], d[m][d[m].index >= 10]
            gaps.append(abs(e.mean() - l.mean()))
            cells.append(f'{e.mean():+.4f} | {l.mean():+.4f} (gap {l.mean() - e.mean():+.4f}; {len(e)} + {len(l)} seeds)')
        print(f'  {a} minus rbf_cv: ' + '  ||  '.join(cells))
print(f'  largest gap between the two batches over these 12 contrasts: {max(gaps):.4f}')
old_dir = os.path.join(HERE, 'parts_ent_ruleonly_s10-19')
if os.path.isdir(old_dir):
    old = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(old_dir, 'res_*.csv')))], ignore_index=True)
    new = res[res.seed >= 10]
    j = old[['model', 'q', 'seed', 'method', 'auc', 'f1']].merge(new[['model', 'q', 'seed', 'method', 'auc', 'f1']], on=['model', 'q', 'seed', 'method'], suffixes=('_first', '_again'))
    print('=' * 30, 'seeds 10-19: rule-scale and classical methods computed twice (first run without the tuned block, second run with it)')
    print(f"  {len(j)} (cell, seed, method) rows in common over {j.method.nunique()} methods; largest absolute AUC difference {np.abs(j.auc_first - j.auc_again).max():.5f}, mean {np.abs(j.auc_first - j.auc_again).mean():.6f}; "
          f"largest absolute F1 difference {np.abs(j.f1_first - j.f1_again).max():.5f}; rows with any AUC difference above 1e-3: {int((np.abs(j.auc_first - j.auc_again) > 1e-3).sum())}")
