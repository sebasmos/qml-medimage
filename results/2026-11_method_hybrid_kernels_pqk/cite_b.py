#!/usr/bin/env python
"""cite_b.py -- prints, from the version 3 files, the numbers cited in the README sections for B, C1, C2, C3 and C5, so that no cited number is typed by hand.
Reads b_contrasts.csv, c1_contrasts.csv, c2_contrasts.csv, c3_contrasts.csv and parts_b/ (aggregates per seed and cell). Aggregates only (PhysioNet DUA)."""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 500)
t = pd.read_csv(os.path.join(HERE, 'b_contrasts.csv'))


def cell(r):
    return f"{r.mean_delta:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {int(r.wins)}/{int(r.n_seeds)} p {r.p:.4f} Holm {r.p_holm:.3f}"


def line(df, a, b, metric, regime):
    out = []
    for m in MODELS:
        r = df[(df.regime == regime) & (df.a == a) & (df.b == b) & (df.metric == metric) & (df.model == m)]
        out.append(cell(r.iloc[0]) if len(r) else 'n/a')
    return f"  {a} minus {b} ({metric}): " + ' | '.join(out)


PAIRS = [('fid_cv', 'fid_rule'), ('fid_exp', 'fid_b1'), ('fid_exp_rule', 'fid_rule'), ('pqk_med', 'fid_exp'), ('pqk_rule', 'fid_exp_rule'), ('pqk_rule', 'fid_rule'), ('pqk_g4', 'pqk_med'),
         ('pqk_g1', 'pqk_med'), ('pqk_cv', 'fid_cv'), ('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('fid_cv', 'lr_full'), ('pqk_cv', 'lr_full'), ('lr_full', 'bar_cvsel')]
print('=' * 30, 'B: single-kernel contrasts (MedSigLIP | RAD-DINO): delta [90% CI] wins/seeds p Holm')
for regime in ('q 4-12', 'q 64-256', 'q 4-256 pooled'):
    print(f'### {regime}')
    for a, b in PAIRS:
        for metric in ('auc', 'f1', 'f1_cvthr'):
            print(line(t, a, b, metric, regime))

print('=' * 30, 'B: hybrid sets (AUC)')
for regime in ('q 4-12', 'q 64-256', 'q 4-256 pooled'):
    h = t[(t.regime == regime) & (t.metric == 'auc') & t.a.str.startswith(('H7', 'HB'))].copy()
    h['kind'] = np.where(h.b == 'bar_cvsel', 'bar', np.where(h.b.str.startswith('C7t_'), 'C7t', 'C7'))
    print(f'### {regime}: {len(h)} contrasts')
    for kind, g in h.groupby('kind'):
        print(f"  vs {kind}: n {len(g)}, max |delta| {g.mean_delta.abs().max():.4f}, CI inside +-0.005: {int(((g.lo90 > -0.005) & (g.hi90 < 0.005)).sum())}, inside +-0.01: {int(((g.lo90 > -0.01) & (g.hi90 < 0.01)).sum())}, "
              f"min Holm {g.p_holm.min():.3f}, delta range [{g.mean_delta.min():+.4f}, {g.mean_delta.max():+.4f}]")
        big = g[(g.mean_delta.abs() > 0.005) | (g.p < 0.01)]
        for _, r in big.iterrows():
            print(f"      {r.a} minus {r.b} {r.model}: {cell(r)}")
    for a, b in (('HB_alignf', 'C7t_alignf'), ('HB_cvgrid', 'C7_cvgrid'), ('HB_cvgrid', 'bar_cvsel'), ('HB_alignf', 'bar_cvsel'), ('HB_cv_select', 'bar_cvsel'), ('HB_cv_select', 'C7t_cv_select')):
        print(line(t, a, b, 'auc', regime))

# ---------------------------------------------------------------- concentration, edges, C grid from the parts
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
res['label'] = res.label.astype(str)
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'geo_*.csv')))], ignore_index=True)
geo['label'] = geo.label.astype(str)
B = res[(res.label == 'insurance') & (res.planted == 'none') & (res.ntrain >= 1800)]
G = geo[(geo.label == 'insurance') & (geo.planted == 'none') & (geo.ntrain >= 1800)]
print('=' * 30, 'B: concentration (share of off-diagonal training-Gram entries below 1e-3, mean over seeds; mean off-diagonal entry)')
gg = G.groupby(['model', 'q', 'kernel'])[['frac_below_1e-3', 'off_mean']].mean()
for q in sorted(G.q.unique()):
    for k in ('fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_g1', 'pqk_g4'):
        vals = []
        for m in MODELS:
            try:
                r = gg.loc[(m, q, k)]
                vals.append(f"{100 * r['frac_below_1e-3']:.1f}% / {r['off_mean']:.4f}")
            except KeyError:
                vals.append('n/a')
        print(f'  q={q:3d} {k:13s} ' + ' | '.join(vals))


def det(s):
    try:
        return json.loads(s)
    except Exception:
        return {}


print('=' * 30, 'B: where the tuned choices sit on their grids (share of runs at the grid edge)')
for regime, qs in (('q 4-12', [4, 8, 12]), ('q 64-256', [64, 128, 256])):
    g = B[B.q.isin(qs)]
    fc = g[g.method == 'fid_cv'].copy()
    if len(fc):
        fc['beta'] = fc.detail.map(lambda s: det(s).get('beta_cv'))
        smallest = 0.03125 if qs[0] >= 64 else 0.125
        print(f"  {regime}: fid_cv picks the smallest scale ({smallest}) in {100 * (fc.beta <= smallest + 1e-9).mean():.0f}% of {len(fc)} runs; by q: " +
              ', '.join(f"{q}: {100 * (fc[fc.q == q].beta <= smallest + 1e-9).mean():.0f}%" for q in qs))
    pc = g[g.method == 'pqk_cv'].copy()
    if len(pc):
        pc['mult'] = pc.detail.map(lambda s: (det(s).get('pqk_cv') or [None, None])[1])
        lo, hi = (0.0625, 16.0) if qs[0] >= 64 else (0.0625, 4.0)      # version 3b grids
        print(f"  {regime}: pqk_cv picks the former smallest multiplier 0.25 in {100 * (abs(pc.mult - 0.25) < 1e-9).mean():.0f}% of the runs (interior since version 3b)")
        print(f"  {regime}: pqk_cv picks the smallest gamma multiplier ({lo}) in {100 * (pc.mult <= lo + 1e-9).mean():.0f}% and the largest ({hi}) in {100 * (pc.mult >= hi - 1e-9).mean():.0f}% of {len(pc)} runs")
    rc = g[g.method == 'rbf_cv'].copy()
    if len(rc):
        rc['name'] = rc.detail.map(lambda s: next(iter(det(s)), None))
        widest = 'rbf_g1/256'      # version 3b: nine widths at every q
        print(f"  {regime}: rbf_cv picks its widest kernel ({widest}) in {100 * (rc.name == widest).mean():.0f}% and the narrowest (rbf_g16) in {100 * (rc.name == 'rbf_g16').mean():.0f}% of {len(rc)} runs")
        print(f"  {regime}: rbf_cv picks the former widest kernel rbf_g1/16 in {100 * (rc.name == 'rbf_g1/16').mean():.0f}% of the runs (interior since version 3b)")
    lf = g[g.method == 'lr_full'].copy()
    if len(lf):
        lf['C'] = lf.detail.map(lambda s: det(s).get('C'))
        print(f"  {regime}: lr_full picks C = 1e-5 (the smallest) in {100 * (lf.C <= 1.0001e-5).mean():.0f}% of {len(lf)} runs; C counts {lf.C.value_counts().sort_index().to_dict()}")

print('=' * 30, 'B: effect of tuning C (AUC with C by CV minus AUC with C = 1, mean)')
cc = B[B.method.isin(['rbf_scale', 'fid_rule', 'fid_cv', 'pqk_rule', 'pqk_cv', 'rbf_cv'])][['model', 'q', 'seed', 'method', 'auc', 'auc_Ccv', 'f1', 'f1_Ccv', 'C_chosen']].dropna()
cc['dA'] = cc.auc_Ccv - cc.auc
cc['dF'] = cc.f1_Ccv - cc.f1
print(cc.groupby(['model', 'method'])[['dA', 'dF']].mean().round(4).to_string())
print('  share of runs by chosen C:', cc.C_chosen.value_counts(normalize=True).round(3).to_dict())
for m1, m2 in (('fid_cv', 'rbf_cv'), ('pqk_cv', 'rbf_cv')):
    for model in MODELS:
        p = cc[cc.model == model].pivot_table(index=['q', 'seed'], columns='method', values='auc_Ccv')
        for regime, qs in (('q 4-12', [4, 8, 12]), ('q 64-256', [64, 128, 256])):
            pp = p[p.index.get_level_values('q').isin(qs)]
            if len(pp):
                d = (pp[m1] - pp[m2]).groupby('seed').mean()
                print(f"  {m1} minus {m2} with C tuned, {model}, {regime}: {d.mean():+.4f} ({int((d > 0).sum())}/{len(d)} seeds)")

# ---------------------------------------------------------------- C1, C2, C3
for name, f in (('C1 planted signal', 'c1_contrasts.csv'), ('C2 small n', 'c2_contrasts.csv'), ('C3 other labels', 'c3_contrasts.csv')):
    path = os.path.join(HERE, f)
    if not os.path.exists(path):
        continue
    d = pd.read_csv(path)
    print('=' * 30, name, '(AUC contrasts; unadjusted p, Holm within the contrast list of its group)')
    d = d[d.metric == 'auc']
    keys = [c for c in ('planted', 'flip', 'ntrain', 'label') if c in d.columns]
    for _, r in d.sort_values(keys + ['a', 'b', 'model']).iterrows():
        tag = ' '.join(f'{c}={r[c]}' for c in keys)
        print(f"  {tag} | {r.a} minus {r.b} | {r.model} | {r.mean_delta:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {int(r.wins)}/{int(r.n_seeds)} p {r.p:.4f} Holm {r.p_holm:.3f}")
