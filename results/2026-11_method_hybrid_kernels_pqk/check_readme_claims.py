#!/usr/bin/env python
"""check_readme_claims.py -- asserts, from the contrast CSV files, the bounds that the Reading section of the README states in words (the other numbers are filled by fill_readme.py).
Prints one line per claim with the value that supports it; exits with an error if a claim does not hold. Aggregates only (PhysioNet DUA)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
b = pd.read_csv(os.path.join(HERE, 'b_contrasts.csv'))
c1 = pd.read_csv(os.path.join(HERE, 'c1_contrasts.csv'))
c2 = pd.read_csv(os.path.join(HERE, 'c2_contrasts.csv'))
c2c = pd.read_csv(os.path.join(HERE, 'c2c_contrasts.csv'))
ent = pd.read_csv(os.path.join(HERE, 'ent_comparison.csv'))
p2 = pd.read_csv(os.path.join(HERE, 'p2_contrasts.csv'))
ent['q'] = ent.q.astype(str)
fails = []


def check(name, ok, detail):
    print(('PASS ' if ok else 'FAIL ') + name + ': ' + detail)
    if not ok:
        fails.append(name)


def sel(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


# ---- B: tuned kernels against the tuned RBF (AUC)
for regime, hw_max, lo_hi in (('q 4-12', 0.0027, (-0.0008, 0.0014)), ('q 64-256', 0.0022, (0.0015, 0.0034))):
    t = b[(b.regime == regime) & (b.metric == 'auc') & (b.b == 'rbf_cv') & b.a.isin(['fid_cv', 'pqk_cv'])]
    hw = ((t.hi90 - t.lo90) / 2).max()
    check(f'B half-width {regime}', hw <= hw_max + 5e-5, f'max half-width {hw:.4f} (stated at most {hw_max})')
    check(f'B upper limits {regime}', abs(t.hi90.min() - lo_hi[0]) < 6e-5 and abs(t.hi90.max() - lo_hi[1]) < 6e-5, f'upper limits {t.hi90.min():+.4f} to {t.hi90.max():+.4f} (stated {lo_hi[0]:+.4f} to {lo_hi[1]:+.4f})')
tt = b[b.regime.isin(['q 4-12', 'q 64-256']) & (b.metric == 'auc') & (b.b == 'rbf_cv') & b.a.isin(['fid_cv', 'pqk_cv'])]
check('B every interval ends below +0.0035', tt.hi90.max() < 0.0035, f'largest upper limit {tt.hi90.max():+.4f}')
check('B no advantage of 0.0036 or more', tt.hi90.max() < 0.0036, f'largest upper limit {tt.hi90.max():+.4f}')

# ---- B: F1 against AUC when a kernel concentrates (q 64-256), wins, and the CV threshold
fx = b[(b.regime == 'q 64-256') & b.a.isin(['pqk_g1', 'pqk_g4']) & (b.b == 'pqk_med') & b.metric.isin(['f1', 'auc', 'f1_cvthr'])]
check('B fixed-gamma projected kernels: all wins 0 of 20 in F1 and AUC', int(fx[fx.metric.isin(['f1', 'auc'])].wins.max()) == 0 and (fx.n_seeds == 20).all(), f'max wins {int(fx[fx.metric.isin(["f1", "auc"])].wins.max())}, seeds {sorted(fx.n_seeds.unique())}')
pv = fx.pivot_table(index=['a', 'model'], columns='metric', values='mean_delta')
ratio = (pv.f1 / pv.auc)
check('B F1 moves about ten times more than AUC (ratio 8 to 12)', ratio.min() >= 8 and ratio.max() <= 12, f'ratios {ratio.round(1).tolist()}')
r4 = pv.loc['pqk_g4']
check('B F1 at the CV threshold within a factor of 1.4 of the AUC change (pqk_g4)', (r4.f1_cvthr / r4.auc).max() <= 1.4, f'ratios {(r4.f1_cvthr / r4.auc).round(3).tolist()}')

# ---- family sizes stated in the Design section
check('Holm family sizes: B 216 per regime table, C1 28 per table, C2 160 (32 per size), C3 216, C6 54',
      b.groupby('regime').size().eq(216).all() and c1.groupby(['planted', 'flip']).size().eq(28).all() and len(c2) == 160 and c2.groupby('ntrain').size().eq(32).all() and len(pd.read_csv(os.path.join(HERE, 'c3_contrasts.csv'))) == 216 and len(p2) == 54,
      f"B {b.groupby('regime').size().tolist()}, C1 {sorted(set(c1.groupby(['planted', 'flip']).size()))}, C2 {len(c2)}, C3 {len(pd.read_csv(os.path.join(HERE, 'c3_contrasts.csv')))}, C6 {len(p2)}")

# ---- B: hybrid sets against matched classical sets and learned weights
for regime in ('q 4-12', 'q 64-256'):
    h = b[(b.regime == regime) & (b.metric == 'auc') & b.a.str.startswith(('H7', 'HB')) & b.b.str.startswith(('C7_', 'C7t_'))]
    check(f'B hybrid within 0.005 of matched classical set {regime}', h.mean_delta.abs().max() <= 0.005, f'{len(h)} contrasts, max |delta| {h.mean_delta.abs().max():.4f}')
    lw = h[h.a.str.contains('alignf|cvgrid')]
    check(f'B learned weights within 0.0035 {regime}', lw.mean_delta.abs().max() <= 0.0035, f'{len(lw)} contrasts, max |delta| {lw.mean_delta.abs().max():.4f}')

# ---- C1
for kind, a in (('pqk', 'pqk_cv'), ('fid', 'fid_cv')):
    t = sel(c1, planted=kind, a=a, b='rbf_cv', metric='auc')
    check(f'C1 planted {kind}: every interval excludes 0', (t.lo90 > 0).all() and len(t) == 6, f'{len(t)} cells, smallest lower limit {t.lo90.min():+.4f}, delta {t.mean_delta.min():+.4f} to {t.mean_delta.max():+.4f}')
pq = sel(c1, planted='pqk', a='pqk_cv', b='rbf_cv', metric='auc')
fi = sel(c1, planted='fid', a='fid_cv', b='rbf_cv', metric='auc')
check('C1 planted advantage 0.0015 to 0.0067', fi.mean_delta.min() >= 0.0015 - 5e-5 and pq.mean_delta.max() <= 0.0067 + 5e-5, f'fidelity min {fi.mean_delta.min():.4f} (max {fi.mean_delta.max():.4f}), projected min {pq.mean_delta.min():.4f} max {pq.mean_delta.max():.4f}')
check('C1 smallest planted advantage: 0.0032 (projected) and 0.0015 (fidelity)', abs(pq.mean_delta.min() - 0.0032) < 5e-5 and abs(fi.mean_delta.min() - 0.0015) < 5e-5, f'projected {pq.mean_delta.min():.4f}, fidelity {fi.mean_delta.min():.4f}')
rb = c1[(c1.planted == 'rbf') & (c1.metric == 'auc') & (c1.b == 'rbf_cv') & c1.a.isin(['pqk_cv', 'fid_cv'])]
check('C1 RBF-planted control within 0.0013', rb.mean_delta.abs().max() <= 0.00135, f'{len(rb)} rows, max |delta| {rb.mean_delta.abs().max():.4f}')
check('C1 all cells have 20 seeds', (c1.n_seeds == 20).all(), f'seeds {sorted(c1.n_seeds.unique())}')
# calibration against the real-data intervals of B
for regime, lims in (('q 4-12', {'fid_cv': 0.0014, 'pqk_cv': 0.0002}), ('q 64-256', {'fid_cv': 0.0020, 'pqk_cv': 0.0034})):
    for kern, lim in lims.items():
        u = b[(b.regime == regime) & (b.metric == 'auc') & (b.a == kern) & (b.b == 'rbf_cv')].hi90
        check(f'C1 calibration {regime} {kern}: largest upper limit {lim:+.4f}', abs(u.max() - lim) < 6e-5, f'upper limits {u.round(4).tolist()}')
u412 = b[(b.regime == 'q 4-12') & (b.metric == 'auc') & (b.b == 'rbf_cv')]
check('C1 calibration: at 4 to 12 qubits every real-data upper limit is below the planted advantage of the same kernel',
      (u412[u412.a == 'fid_cv'].hi90 < fi.mean_delta.min()).all() and (u412[u412.a == 'pqk_cv'].hi90 < pq.mean_delta.min()).all(), f"fidelity {u412[u412.a == 'fid_cv'].hi90.round(4).tolist()} < {fi.mean_delta.min():.4f}; projected {u412[u412.a == 'pqk_cv'].hi90.round(4).tolist()} < {pq.mean_delta.min():.4f}")
u6 = b[(b.regime == 'q 64-256') & (b.metric == 'auc') & (b.b == 'rbf_cv')]
check('C1 calibration: at 64 to 256 qubits the upper limits reach the planted size (fidelity 0.0015 or more, projected 0.0023 to 0.0034)', u6[u6.a == 'fid_cv'].hi90.max() >= 0.0015 - 5e-5 and u6[u6.a == 'pqk_cv'].hi90.max() >= pq.mean_delta.min() + 0.0001, f"fidelity {u6[u6.a == 'fid_cv'].hi90.round(4).tolist()}, projected {u6[u6.a == 'pqk_cv'].hi90.round(4).tolist()}")

# ---- C2 (exploratory draw 0)
for a in ('fid_cv', 'pqk_cv'):
    t = sel(c2, a=a, b='rbf_cv', metric='auc')
    check(f'C2 {a} against rbf_cv: no cell below 0.05 after Holm over the table', (t.p_holm_all >= 0.05).all(), f'smallest p_holm_all {t.p_holm_all.min():.4f}')
t = sel(c2, a='fid_cv', b='rbf_cv', metric='auc')
t = t[t.ntrain >= 283]
check('C2 from 283 rows up |fid_cv - rbf_cv| within 0.0023', t.mean_delta.abs().max() <= 0.00235, f'max |delta| {t.mean_delta.abs().max():.4f}')
t = sel(c2, a='HB_cka_select', b='C7_cka_select', metric='auc')
check('C2 no positive cka-selection hybrid cell has p below 0.05', (t[t.mean_delta > 0].p >= 0.05).all(), f'smallest p among positive cells {t[t.mean_delta > 0].p.min():.4f}')
t = sel(c2, a='pqk_cv', b='rbf_cv', metric='auc')
check('C2 projected kernel below the tuned RBF at every size', (t.mean_delta < 0).all(), f'{int((t.mean_delta < 0).sum())} of {len(t)} cells negative')

# ---- C2c (replication, pre-specified rule)
pr = sel(c2c, sample='draws 1-4', ntrain='pooled', a='fid_cv', b='rbf_cv')
conf = {m: bool((r.p_holm < 0.05) and (r.mean_delta > 0)) for m, r in zip(pr.model, pr.itertuples())}
check('C2c primary: confirmed for MedSigLIP, not for RAD-DINO', conf == {'medsiglip-448-v2': True, 'rad-dino': False}, f'{conf}; Holm {dict(zip(pr.model, pr.p_holm.round(4)))}')
d0 = sel(c2c, sample='draw 0', ntrain='pooled', a='fid_cv', b='rbf_cv')
check('C2c the lead is smaller on the new subsamples', all(pr.set_index('model').mean_delta[m] < d0.set_index('model').mean_delta[m] for m in pr.model), f'draw 0 {d0.mean_delta.round(4).tolist()}, draws 1-4 {pr.mean_delta.round(4).tolist()}')
s1 = sel(c2c, sample='draws 1-4', ntrain='pooled', a='fid_cv', b='rbf_scale')
s2 = sel(c2c, sample='draws 1-4', ntrain='pooled', a='rbf_cv', b='rbf_scale')
check('C2c fid_cv above the default RBF and the tuned RBF not below it', (s1.mean_delta > 0).all() and (s2.mean_delta > 0).all(), f'fid_cv - rbf_scale {s1.mean_delta.round(4).tolist()}, rbf_cv - rbf_scale {s2.mean_delta.round(4).tolist()}')
s3 = sel(c2c, sample='draws 1-4', ntrain='pooled', a='pqk_cv', b='rbf_cv')
check('C2c projected kernel below the tuned RBF', (s3.mean_delta < 0).all(), f'{s3.mean_delta.round(4).tolist()}')

# ---- C6
t = sel(p2, a='pqk2_cvgrid', b='rbf_cv', metric='auc')
check('C6 two-local kernel within 0.0011 of the tuned RBF, no interval above +0.0004', t.mean_delta.abs().max() <= 0.00115 and t.hi90.max() <= 0.00045, f'delta {t.mean_delta.round(4).tolist()}, upper limits {t.hi90.round(4).tolist()}')

# ---- C4
pool = ent[(ent.q == 'pooled') & (ent.metric == 'auc')]
t = pool[pool.method.isin(['fid_hwe2_cv', 'fid_hwe3_cv', 'pqk_hwe2_cvgrid', 'pqk_hwe3_cvgrid']) & (pool.vs_method == 'rbf_cv')]
check('C4 hwe tuned kernels within 0.0011 of the tuned RBF', t.mean_delta.abs().max() <= 0.00115, f'{len(t)} rows, max |delta| {t.mean_delta.abs().max():.4f}')
t = pool[pool.method.isin(['fid_zz2_cv', 'pqk_zz2_cvgrid']) & (pool.vs_method == 'rbf_cv')]
check('C4 zz2 tuned kernels 0.005 to 0.024 below the tuned RBF', (t.mean_delta < 0).all() and t.mean_delta.abs().min() >= 0.0050 and t.mean_delta.abs().max() <= 0.0245, f'|delta| {t.mean_delta.abs().min():.4f} to {t.mean_delta.abs().max():.4f}')
t = pool[pool.method.str.startswith(('HE_', 'HEx_')) & pool.vs_method.str.startswith('C9_')]
check('C4 hybrid sets within 0.0025 of C9', t.mean_delta.abs().max() <= 0.0025, f'{len(t)} rows, max |delta| {t.mean_delta.abs().max():.4f}')
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'geo_*.csv')))], ignore_index=True)
g = geo.groupby(['model', 'q', 'kernel'])['frac_below_1e-3'].mean()
zz = [g.loc[(m, q, 'fid_zz2_rule')] for m in ('medsiglip-448-v2', 'rad-dino') for q in (64, 128, 256)]
h3 = [g.loc[(m, q, 'fid_hwe3_rule')] for m in ('medsiglip-448-v2', 'rad-dino') for q in (64, 128, 256)]
h2 = [g.loc[(m, q, 'fid_hwe2_rule')] for m in ('medsiglip-448-v2', 'rad-dino') for q in (64, 128, 256)]
check('C4 rule-scale fidelity: zz2 and hwe3 collapse (>= 0.9), hwe2 only partly (<= 0.31)', min(zz) >= 0.9 and min(h3) >= 0.9 and max(h2) <= 0.31, f'zz2 {np.round(zz, 3).tolist()}, hwe3 {np.round(h3, 3).tolist()}, hwe2 {np.round(h2, 3).tolist()}')
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'res_*.csv')))], ignore_index=True)
edge = {}
for c in ('zz2', 'hwe2', 'hwe3'):
    d = res[res.method == f'fid_{c}_cv'].detail.map(lambda s: float(json.loads(s)['beta']))
    edge[c] = float((d <= 0.0078125 + 1e-9).mean())
check('C4 fidelity picks are never at the smallest scale', max(edge.values()) == 0.0, f'{edge}')


# ---- hybrid sets under alignment-based rules (matched classical set C7t)
c3 = pd.read_csv(os.path.join(HERE, 'c3_contrasts.csv'))
bb = b[(b.regime.isin(['q 4-12', 'q 64-256'])) & (b.metric == 'auc')]
al = bb[(bb.a == 'HB_alignf') & (bb.b == 'C7t_alignf')]
ck = bb[(bb.a == 'HB_cka_select') & (bb.b == 'C7t_cka_select')]
pos7 = pd.concat([al, ck]).mean_delta
check('B alignment weights positive in 4 of 4 cells, CKA selection in 3 of 4; the 7 positive cells lie in 0.0007 to 0.0034 and the eighth is -0.0004',
      (al.mean_delta > 0).all() and int((ck.mean_delta > 0).sum()) == 3 and abs(pos7[pos7 > 0].min() - 0.0007) < 6e-5 and abs(pos7.max() - 0.0034) < 6e-5 and abs(pos7[pos7 < 0].iloc[0] + 0.0004) < 6e-5,
      f'alignf {al.mean_delta.round(4).tolist()}, cka {ck.mean_delta.round(4).tolist()}')
cv = bb[(bb.a == 'HB_cv_select') & (bb.b == 'C7t_cv_select')]
check('B cross-validated selection shows no such sign (1 of 4 positive)', int((cv.mean_delta > 0).sum()) == 1, f'{cv.mean_delta.round(4).tolist()}')
c2a = c2[(c2.metric == 'auc') & (c2.a == 'HB_cka_select') & (c2.b == 'C7t_cka_select')]
check('C2 CKA selection vs C7t: below at 100 and 200 rows (4 of 4), above at 400 and 600 rows (4 of 4)',
      (c2a[c2a.ntrain.isin([100, 200])].mean_delta < 0).all() and (c2a[c2a.ntrain.isin([400, 600])].mean_delta > 0).all(), f"{c2a.sort_values(['ntrain', 'model']).mean_delta.round(4).tolist()}")
c2b = c2[(c2.metric == 'auc') & (c2.a == 'HB_alignf') & (c2.b == 'C7t_alignf')]
r4, r6 = [c2b[(c2b.ntrain == n) & (c2b.model == 'rad-dino')].iloc[0] for n in (400, 600)]
check('C2 alignment weights vs C7t: positive in 8 of 10 cells; RAD-DINO at 400 and 600 rows +0.0070 and +0.0071 with p below 0.05; maximum +0.0071',
      int((c2b.mean_delta > 0).sum()) == 8 and abs(r4.mean_delta - 0.0070) < 6e-5 and abs(r6.mean_delta - 0.0071) < 6e-5 and r4.p < 0.05 and r6.p < 0.05 and abs(c2b.mean_delta.max() - 0.0071) < 6e-5,
      f'positive {int((c2b.mean_delta > 0).sum())} of 10, RAD-DINO 400: {r4.mean_delta:+.4f} p {r4.p:.4f}, 600: {r6.mean_delta:+.4f} p {r6.p:.4f}')
c3a = c3[(c3.metric == 'auc') & (c3.a == 'HB_alignf') & (c3.b == 'C7t_alignf')]
c3k = c3[(c3.metric == 'auc') & (c3.a == 'HB_cka_select') & (c3.b == 'C7t_cka_select')]
sig = c3a[c3a.p_holm_labels < 0.05]
check('C3 alignment weights vs C7t: RAD-DINO positive on 6 of 6 labels, MedSigLIP mean about 0; exactly two cells (RAD-DINO Lung Opacity, Support Devices) below 0.05 after Holm over labels',
      (c3a[c3a.model == 'rad-dino'].mean_delta > 0).all() and abs(c3a[c3a.model == 'medsiglip-448-v2'].mean_delta.mean()) < 0.0005 and sorted(zip(sig.label, sig.model)) == [('Lung Opacity', 'rad-dino'), ('Support Devices', 'rad-dino')],
      f"RAD-DINO {c3a[c3a.model == 'rad-dino'].mean_delta.round(4).tolist()}, MedSigLIP mean {c3a[c3a.model == 'medsiglip-448-v2'].mean_delta.mean():+.4f}, Holm-significant {sorted(zip(sig.label, sig.model))}")
check('C3 CKA selection vs C7t: RAD-DINO positive on 6 of 6 labels, none below 0.05 after Holm over labels, maximum +0.0067',
      (c3k[c3k.model == 'rad-dino'].mean_delta > 0).all() and (c3k.p_holm_labels >= 0.05).all() and abs(c3k.mean_delta.max() - 0.0067) < 6e-5, f"max {c3k.mean_delta.max():+.4f}, min Holm {c3k.p_holm_labels.min():.3f}")
he = ent[(ent.metric == 'auc') & (ent.q == 'pooled') & (ent.method == 'HE_cka_select') & (ent.vs_method == 'C9_cka_select')]
check('C4 HE_cka_select vs C9_cka_select positive for both encoders (+0.0017 / +0.0021)', (he.mean_delta > 0).all() and len(he) == 2, f'{he.mean_delta.round(4).tolist()}')


# ---- H1: the twelve-member classical set (aggregate_c12.py)
import re
c12 = pd.read_csv(os.path.join(HERE, 'c12_contrasts.csv'))
summ = open(os.path.join(HERE, 'c12_summary.md')).read()
mm_ = re.search(r'(\d+) \(cell, seed, method\) rows in common; largest absolute AUC difference ([0-9.]+).*?rows above 1e-3: (\d+)', summ, re.S)
check('H1 pipeline check: 6788 of 6800 recomputed values agree to 0.001, 12 exceptions, largest 0.017',
      mm_ is not None and int(mm_.group(1)) == 6800 and int(mm_.group(3)) == 12 and abs(float(mm_.group(2)) - 0.017) < 6e-4, f'{mm_.groups() if mm_ else None}')


def c12row(group, subset, a_, b_, model):
    r = c12[(c12.group == group) & (c12.subset.astype(str) == subset) & (c12.a == a_) & (c12.b == b_) & (c12.model == model) & (c12.metric == 'auc')]
    assert len(r) == 1, (group, subset, a_, b_, model, len(r))
    return r.iloc[0]


main4 = [c12row('B', s_, 'HB_alignf', 'C12_alignf', m_).mean_delta for s_ in ('q 4-12', 'q 64-256') for m_ in ('medsiglip-448-v2', 'rad-dino')]
c3r = c12row('C3', 'all six labels', 'HB_alignf', 'C12_alignf', 'rad-dino').mean_delta
verdict = 'attributed' if (all(abs(x) <= 0.001 for x in main4) and c3r < 0.001) else ('not explained' if (c3r >= 0.002 and all(x > 0 for x in main4)) else 'unresolved')
check('H1 decision rule applied to the data gives "unresolved" (one main-label cell negative, C3 RAD-DINO mean above 0.002)', verdict == 'unresolved' and sum(x < 0 for x in main4) == 1 and c3r >= 0.002, f'main-label cells {np.round(main4, 4).tolist()}, C3 RAD-DINO {c3r:+.4f}, verdict {verdict}')
check('H1 HB_alignf minus C12_alignf: main label -0.0008 to +0.0057, C3 RAD-DINO +0.0062 (up to about 0.006 at 1,900 rows)', abs(min(main4) + 0.0008) < 6e-5 and abs(max(main4) - 0.0057) < 6e-5 and abs(c3r - 0.0062) < 6e-5, f'{np.round(main4, 4).tolist()}, {c3r:+.4f}')
c2h = [c12row('C2', str(n_), 'HB_alignf', 'C12_alignf', 'rad-dino').mean_delta for n_ in (400, 600)]
check('H1 at 400 and 600 rows RAD-DINO +0.0111 and +0.0121 (about 0.012)', abs(c2h[0] - 0.0111) < 6e-5 and abs(c2h[1] - 0.0121) < 6e-5, f'{np.round(c2h, 4).tolist()}')
cc = [c12row('B', 'q 4-12', 'C12_alignf', 'C7t_alignf', 'rad-dino').mean_delta, c12row('B', 'q 64-256', 'C12_alignf', 'C7t_alignf', 'rad-dino').mean_delta, c12row('C3', 'all six labels', 'C12_alignf', 'C7t_alignf', 'rad-dino').mean_delta]
check('H1 C12_alignf minus C7t_alignf negative for RAD-DINO in all three comparisons', all(x < 0 for x in cc), f'{np.round(cc, 4).tolist()}')
av = [c12row('B', s_, 'HB_avg', 'C12_avg', m_).mean_delta for s_ in ('q 4-12', 'q 64-256') for m_ in ('medsiglip-448-v2', 'rad-dino')]
cv_ = [c12row('B', s_, 'HB_cv_select', 'C12_cv_select', m_).mean_delta for s_ in ('q 4-12', 'q 64-256') for m_ in ('medsiglip-448-v2', 'rad-dino')]
avm = c12row('C3', 'all six labels', 'HB_avg', 'C12_avg', 'medsiglip-448-v2')
check('H1 averaging and CV selection: no hybrid lead (main label within +-0.0021; C3 averaging for MedSigLIP negative, 0 wins)', max(abs(x) for x in av + cv_) <= 0.00215 and avm.mean_delta < 0 and avm.wins == 0, f'avg {np.round(av, 4).tolist()}, cv_select {np.round(cv_, 4).tolist()}, C3 MedSigLIP avg {avm.mean_delta:+.4f} wins {avm.wins}')

# ---- C4: single cells, the two batches of seeds, and the recomputation of seeds 10 to 19
cells = ent[(ent.metric == 'auc') & (ent.q != 'pooled') & (ent.vs_method == 'rbf_cv') & ent.method.isin(['fid_zz2_cv', 'fid_hwe2_cv', 'fid_hwe3_cv', 'pqk_zz2_cvgrid', 'pqk_hwe2_cvgrid', 'pqk_hwe3_cvgrid'])]
top = cells.sort_values('mean_delta', ascending=False).iloc[0]
check('C4 36 cells; the largest advantage is fid_hwe2_cv, MedSigLIP, q 256; only that cell has its interval above 0; 8 positive means',
      len(cells) == 36 and top.method == 'fid_hwe2_cv' and top.model == 'medsiglip-448-v2' and str(top.q) == '256' and int((cells.lo90 > 0).sum()) == 1 and int((cells.mean_delta > 0).sum()) == 8,
      f'{len(cells)} cells, top {top.method} {top.model} q {top.q} {top.mean_delta:+.4f}, cells with lower limit above 0: {int((cells.lo90 > 0).sum())}, positive means {int((cells.mean_delta > 0).sum())}')
pool_ent = ent[(ent.metric == 'auc') & (ent.q == 'pooled')]
pf = pool_ent[(pool_ent.method == 'pqk_zz2_cvgrid') & (pool_ent.vs_method == 'fid_zz2_cv')]
check('C4 zz2: projected below fidelity (both encoders, Holm below 0.05)', (pf.mean_delta < 0).all() and (pf.p_holm < 0.05).all(), f'{pf.mean_delta.round(4).tolist()}, Holm {pf.p_holm.round(4).tolist()}')
res_e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'res_*.csv')))], ignore_index=True)


def batch_means(a, b_='rbf_cv'):
    out = {}
    for m in ('medsiglip-448-v2', 'rad-dino'):
        piv = res_e[res_e.model == m].pivot_table(index=['q', 'seed'], columns='method', values='auc')
        x = (piv[a] - piv[b_]).dropna().groupby('seed').mean().sort_index()
        out[m] = (x[x.index < 10].mean(), x[x.index >= 10].mean())
    return out


bm = {a: batch_means(a) for a in ('fid_zz2_cv', 'pqk_zz2_cvgrid', 'fid_hwe2_cv', 'pqk_hwe2_cvgrid', 'fid_hwe3_cv', 'pqk_hwe3_cvgrid')}
gaps_hwe = [abs(v[1] - v[0]) for a in ('fid_hwe2_cv', 'pqk_hwe2_cvgrid', 'fid_hwe3_cv', 'pqk_hwe3_cvgrid') for v in bm[a].values()]
check('C4 hwe: the two batches differ by at most 0.0022', max(gaps_hwe) <= 0.00225 and max(gaps_hwe) >= 0.0021, f'8 gaps, max {max(gaps_hwe):.4f}')
fz = [x for v in bm['fid_zz2_cv'].values() for x in v]
pz = [x for v in bm['pqk_zz2_cvgrid'].values() for x in v]
check('C4 zz2: fidelity below the tuned RBF in 3 of 4 (encoder, batch) means and level (+0.0018) in the fourth; projected below in all 4',
      sum(x < 0 for x in fz) == 3 and 0.0015 <= max(fz) <= 0.0020 and all(x < 0 for x in pz), f'fidelity {np.round(fz, 4).tolist()}, projected {np.round(pz, 4).tolist()}')
diffs = [bm['pqk_zz2_cvgrid'][m][i] - bm['fid_zz2_cv'][m][i] for m in bm['fid_zz2_cv'] for i in (0, 1)]
check('C4 zz2: projected below fidelity in all 4 (encoder, batch) means', all(x < 0 for x in diffs), f'{np.round(diffs, 4).tolist()}')
old_dir = os.path.join(HERE, 'parts_ent_ruleonly_s10-19')
if os.path.isdir(old_dir):
    old = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(old_dir, 'res_*.csv')))], ignore_index=True)
    jn = old[['model', 'q', 'seed', 'method', 'auc']].merge(res_e[res_e.seed >= 10][['model', 'q', 'seed', 'method', 'auc']], on=['model', 'q', 'seed', 'method'], suffixes=('_1', '_2'))
    dd = (jn.auc_1 - jn.auc_2).abs()
    worst = jn.loc[dd.idxmax()]
    check('C4 recomputation of seeds 10 to 19: 2159 of 2160 values agree to 0.001, the exception is fid_zz2_rule_exp at 0.005', len(jn) == 2160 and int((dd > 1e-3).sum()) == 1 and worst.method == 'fid_zz2_rule_exp' and abs(dd.max() - 0.005) < 6e-4,
          f'{len(jn)} rows, {int((dd > 1e-3).sum())} above 1e-3, worst {worst.method} {dd.max():.5f}')
else:
    check('C4 recomputation folder present', False, 'parts_ent_ruleonly_s10-19 missing')

# =============================================================================================== final audit (3 Nov): claims added or corrected after the audit
res_b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
res_b['label'] = res_b.label.astype(str)
mainb = res_b[(res_b.label == 'insurance') & (res_b.planted == 'none') & (res_b.ntrain >= 1800)]
SMALLQ, LARGEQ = [4, 8, 12], [64, 128, 256]


def scale_share(qs, thr):
    d = mainb[(mainb.method == 'pqk_cv') & mainb.q.isin(qs)].detail.map(json.loads)
    return float(np.mean([x['pqk_cv'][0] <= thr + 1e-9 for x in d])), len(d)


s_small, n1 = scale_share(SMALLQ, 0.125)
s_large, n2 = scale_share(LARGEQ, 0.03125)
check('B angle scale of pqk_cv at the smallest grid value: 41 percent (4 to 12 qubits, 1/8) and 32 percent (64 to 256, 1/32) of 120 runs each',
      round(100 * s_small) == 41 and round(100 * s_large) == 32 and n1 == 120 and n2 == 120, f'{100 * s_small:.1f} percent of {n1} and {100 * s_large:.1f} percent of {n2}')

# tuning C, per regime
cc = mainb[mainb.method.isin(['rbf_scale', 'fid_rule', 'fid_cv', 'pqk_rule', 'pqk_cv', 'rbf_cv'])][['model', 'q', 'seed', 'method', 'auc', 'auc_Ccv', 'f1', 'f1_Ccv', 'C_chosen']].dropna().copy()
cc['dA'] = cc.auc_Ccv - cc.auc
cc['dF'] = cc.f1_Ccv - cc.f1
cs, cl = cc[cc.q.isin(SMALLQ)], cc[cc.q.isin(LARGEQ)]
gs = cs.groupby(['model', 'method'])[['dA', 'dF']].mean()
tuned_max = gs.loc[(slice(None), ['fid_cv', 'pqk_cv', 'pqk_rule', 'rbf_cv']), 'dA'].abs().max()
check('B tuning C at 4 to 12 qubits: tuned kernels at most 0.0012 AUC, fid_rule 0.0035, rbf_scale 0.0068, F1 at most 0.0081, 66 percent keep C = 1',
      abs(tuned_max - 0.0012) < 6e-5 and abs(gs.loc[(slice(None), 'fid_rule'), 'dA'].abs().max() - 0.0035) < 6e-5 and abs(gs.loc[(slice(None), 'rbf_scale'), 'dA'].abs().max() - 0.0068) < 6e-5
      and abs(gs.dF.abs().max() - 0.0081) < 6e-5 and round(100 * (cs.C_chosen == 1.0).mean()) == 66,
      f'tuned {tuned_max:.4f}, fid_rule {gs.loc[(slice(None), "fid_rule"), "dA"].abs().max():.4f}, rbf_scale {gs.loc[(slice(None), "rbf_scale"), "dA"].abs().max():.4f}, F1 {gs.dF.abs().max():.4f}, C=1 in {100 * (cs.C_chosen == 1.0).mean():.0f} percent')
check('B tuning C at 64 to 256 qubits: C = 1 in all 720 runs and the AUC does not change', len(cl) == 720 and bool((cl.C_chosen == 1.0).all()) and float(cl.dA.abs().max()) == 0.0, f'{len(cl)} runs, C = 1 in {100 * (cl.C_chosen == 1.0).mean():.0f} percent, max |dAUC| {cl.dA.abs().max():.1e}')

# tuning gains (candidate-budget bound)
for regime, qs in (('q 64-256', LARGEQ), ('q 4-12', SMALLQ)):
    gains = []
    for mdl in ('medsiglip-448-v2', 'rad-dino'):
        piv = mainb[(mainb.model == mdl) & mainb.q.isin(qs)].pivot_table(index=['q', 'seed'], columns='method', values='auc')
        for a_, b_ in (('fid_cv', 'fid_rule'), ('pqk_cv', 'pqk_rule'), ('rbf_cv', 'rbf_scale')):
            gains.append(float((piv[a_] - piv[b_]).groupby('seed').mean().mean()))
    if regime == 'q 64-256':
        check('B tuning gains at 64 to 256 qubits are all within 0.001 (the search size cannot account for more)', max(abs(x) for x in gains) <= 0.001, f'{np.round(gains, 4).tolist()}')
    else:
        check('B tuning gains at 4 to 12 qubits are all positive and above 0.004 (the projected kernel, with the largest search, still trails the tuned RBF)',
              all(x > 0.004 for x in gains), f'{np.round(gains, 4).tolist()}')

# planted control: ceiling and interval widths
pl = res_b[(res_b.planted == 'pqk') & (res_b.flip == 0.0) & res_b.q.isin(SMALLQ)]
rb = pl[pl.method == 'rbf_cv'].groupby('model').auc.mean()
pq_ = pl[pl.method == 'pqk_cv'].groupby('model').auc.mean()
share = ((pq_ - rb) / (1 - rb))
check('C1 ceiling: the tuned RBF reaches AUC 0.9949 on projected-kernel labels without noise, the tuned projected kernel closes 81 to 88 percent of the headroom',
      bool(rb.between(0.9945, 0.9953).all()) and round(100 * share.min()) == 81 and round(100 * share.max()) == 88, f'RBF {rb.round(4).tolist()}, share {(100 * share).round(0).tolist()}')
pw = c1[(c1.metric == 'auc') & (c1.b == 'rbf_cv') & (((c1.planted == 'pqk') & (c1.a == 'pqk_cv')) | ((c1.planted == 'fid') & (c1.a == 'fid_cv')))].copy()
pw['hw'] = (pw.hi90 - pw.lo90) / 2
z0, z10 = pw[pw.flip == 0.0].hw, pw[pw.flip == 0.1].hw
rw = b[(b.regime == 'q 4-12') & (b.metric == 'auc') & (b.b == 'rbf_cv') & b.a.isin(['fid_cv', 'pqk_cv'])]
rwh = (rw.hi90 - rw.lo90) / 2
check('C1 half-widths: planted 0.0003 to 0.0007 at 0 percent noise, 0.0008 to 0.0022 at 10 percent; real data 0.0008 to 0.0027 at 4 to 12 qubits',
      abs(z0.min() - 0.0003) < 6e-5 and abs(z0.max() - 0.0007) < 6e-5 and abs(pw[pw.flip == 0.1].hw.min() - 0.0008) < 6e-5 and abs(z10.max() - 0.0022) < 6e-5 and abs(rwh.min() - 0.0008) < 6e-5 and abs(rwh.max() - 0.0027) < 6e-5,
      f'planted 0%: {z0.min():.4f} to {z0.max():.4f}; 10%: {z10.min():.4f} to {z10.max():.4f}; real: {rwh.min():.4f} to {rwh.max():.4f}')
fr = sel(b, regime='q 4-12', a='fid_cv', b='rbf_cv', metric='auc')
fp = sel(c1, planted='fid', flip=0.0, a='fid_cv', b='rbf_cv', metric='auc')
rd_r, rd_p = fr[fr.model == 'rad-dino'].iloc[0], fp[fp.model == 'rad-dino'].iloc[0]
ms_r, ms_p = fr[fr.model == 'medsiglip-448-v2'].iloc[0], fp[fp.model == 'medsiglip-448-v2'].iloc[0]
check('C1 versus real data, 4 to 12 qubits, fidelity kernel: the RAD-DINO real upper end (+0.0014) lies inside the planted interval (so the planted size is not excluded); MedSigLIP real upper end (+0.0009) is below the planted lower limit',
      rd_p.lo90 <= rd_r.hi90 <= rd_p.hi90 and abs(rd_r.hi90 - 0.0014) < 6e-5 and ms_r.hi90 < ms_p.lo90 and abs(ms_r.hi90 - 0.0009) < 6e-5,
      f'RAD-DINO real upper {rd_r.hi90:+.4f} within planted [{rd_p.lo90:+.4f}, {rd_p.hi90:+.4f}]; MedSigLIP real upper {ms_r.hi90:+.4f} < planted lower {ms_p.lo90:+.4f}')
pr = sel(b, regime='q 4-12', a='pqk_cv', b='rbf_cv', metric='auc')
pp = sel(c1, planted='pqk', a='pqk_cv', b='rbf_cv', metric='auc')
check('C1 versus real data, 4 to 12 qubits, projected kernel: the real upper ends (at most +0.0002) are below the smallest planted lower limit', pr.hi90.max() <= 0.00025 and pr.hi90.max() < pp.lo90.min(), f'real {pr.hi90.max():+.4f} < planted lower limit {pp.lo90.min():+.4f}')

# C3: Holm over all 216 contrasts
c3t = pd.read_csv(os.path.join(HERE, 'c3_contrasts.csv'))
if 'p_holm_all' in c3t.columns:
    hh = c3t[(c3t.a == 'HB_alignf') & (c3t.b == 'C7t_alignf') & (c3t.metric == 'auc') & (c3t.model == 'rad-dino')].set_index('label')
    check('C3 over all 216 contrasts only Support Devices survives Holm for HB_alignf minus C7t_alignf (RAD-DINO): 0.032; Lung Opacity does not',
          len(c3t) == 216 and int((hh.p_holm_all < 0.05).sum()) == 1 and abs(hh.loc['Support Devices', 'p_holm_all'] - 0.032) < 6e-4 and hh.loc['Lung Opacity', 'p_holm_all'] > 0.05, f'{hh.p_holm_all.round(3).to_dict()}')
else:
    check('C3 table has p_holm_all', False, 'column missing; rerun aggregate_b.py')

# C4: the sign of the ZZ-type fidelity gap differs between the batches for MedSigLIP
ms = bm['fid_zz2_cv']['medsiglip-448-v2']
check('C4 fid_zz2_cv minus rbf_cv, MedSigLIP: -0.0125 on seeds 0 to 9 and +0.0018 on seeds 10 to 19 (the sign differs between the batches)', abs(ms[0] + 0.0125) < 6e-5 and abs(ms[1] - 0.0018) < 6e-5 and ms[0] < 0 < ms[1], f'{ms[0]:+.4f}, {ms[1]:+.4f}')

# =============================================================================================== controls H2 and E1 and the audit's hybrid-set findings
h2 = pd.read_csv(os.path.join(HERE, 'h2_contrasts.csv'))
e1 = pd.read_csv(os.path.join(HERE, 'e1_contrasts.csv'))
c12t = pd.read_csv(os.path.join(HERE, 'c12_contrasts.csv'))
M2 = ['medsiglip-448-v2', 'rad-dino']


def h2v(group, subset, a, b_):
    r = h2[(h2.group == group) & (h2.subset == subset) & (h2.a == a) & (h2.b == b_) & (h2.metric == 'auc')].set_index('model')
    assert len(r) == 2, (group, subset, a, b_, len(r))
    return r.loc[M2[0]], r.loc[M2[1]]


def close(x, y, tol=6e-5):
    return abs(x - y) <= tol


# decision rule H2 (pre-specified): unresolved
cells = [h2v('B', s_, 'HB_alignf', 'C7m_alignf')[i].mean_delta for s_ in ('q 4-12', 'q 64-256') for i in (0, 1)]
c3m = h2v('C3', 'all six labels', 'HB_alignf', 'C7m_alignf')[1].mean_delta
check('H2 HB_alignf minus C7m_alignf, main label -0.0004 / +0.0004 and +0.0022 / +0.0018; RAD-DINO other labels +0.0023: unresolved by the rule (one cell negative, two above 0.001)',
      close(cells[0], -0.0004) and close(cells[1], 0.0004) and close(cells[2], 0.0022) and close(cells[3], 0.0018) and close(c3m, 0.0023) and sum(x > 0.001 for x in cells) == 2 and min(cells) < 0 and c3m >= 0.002,
      f'cells {np.round(cells, 4).tolist()}, C3 RAD-DINO {c3m:+.4f}')
a400 = [h2v('C2', n, 'HB_alignf', 'C7m_alignf')[i].mean_delta for n in ('400', '600') for i in (0, 1)]
check('H2 at 400 and 600 rows HB_alignf minus C7m_alignf is negative for both encoders (about -0.002 for RAD-DINO)', all(x < 0 for x in a400) and -0.0025 <= a400[1] <= -0.0015 and -0.0025 <= a400[3] <= -0.0015, f'{np.round(a400, 4).tolist()}')
sm = [(h2v('C2', n, 'C7m_alignf', 'C7tre_alignf')[i].mean_delta, c12t[(c12t.group == 'C2') & (c12t.subset == n) & (c12t.a == 'HB_alignf') & (c12t.b == 'C7t_alignf') & (c12t.model == M2[i])].mean_delta.iloc[0]) for n in ('400', '600') for i in (0, 1)]
check('H2 at 400 and 600 rows the gain of the classical side from the set structure (C7m minus C7t) exceeds the lead of HB over C7t: more than accounted for', all(x > y for x, y in sm), f'(C7m-C7t, HB-C7t): {[(round(x, 4), round(y, 4)) for x, y in sm]}')
pt = h2v('B', 'pooled rules and regimes', 'HB_pool', 'C7t_pool')
pm = h2v('B', 'pooled rules and regimes', 'HB_pool', 'C7m_pool')
check('H2 pooled main-label lead: against C7t +0.0020 (p 0.0096) / +0.0016 (p 0.125); against C7m +0.0019 / +0.0008: halved for RAD-DINO, unchanged for MedSigLIP',
      close(pt[0].mean_delta, 0.0020) and close(pt[1].mean_delta, 0.0016) and abs(pt[0].p - 0.0096) < 5e-4 and abs(pt[1].p - 0.1249) < 5e-4 and close(pm[0].mean_delta, 0.0019) and close(pm[1].mean_delta, 0.0008)
      and 0.45 <= pm[1].mean_delta / pt[1].mean_delta <= 0.55 and abs(pm[0].mean_delta - pt[0].mean_delta) <= 0.0002,
      f'C7t {pt[0].mean_delta:+.4f} (p {pt[0].p:.4f}) / {pt[1].mean_delta:+.4f} (p {pt[1].p:.4f}); C7m {pm[0].mean_delta:+.4f} / {pm[1].mean_delta:+.4f}')
h7a = [h2v('C3', 'all six labels', 'H7_alignf', 'C7_alignf')[i].mean_delta for i in (0, 1)]
h7c = [h2v('C3', 'all six labels', 'H7_cka_select', 'C7_cka_select')[i].mean_delta for i in (0, 1)]
check('H7 minus C7 on the other labels: alignment weights -0.0070 / +0.0028, CKA selection -0.0079 / +0.0041 (the sign depends on the encoder)',
      close(h7a[0], -0.0070) and close(h7a[1], 0.0028) and close(h7c[0], -0.0079) and close(h7c[1], 0.0041), f'alignf {np.round(h7a, 4).tolist()}, cka {np.round(h7c, 4).tolist()}')
rb = {k: [h2v(*k_, 'HB_alignf', 'rbf_cv')[i] for i in (0, 1)] for k, k_ in (('4-12', ('B', 'q 4-12')), ('64-256', ('B', 'q 64-256')), ('C3', ('C3', 'all six labels')))}
check('HB_alignf minus rbf_cv: -0.0091 / -0.0013 at 4 to 12 qubits, +0.0025 / +0.0026 at 64 to 256 (exact p about 0.10), -0.0018 / -0.0023 on the other labels',
      close(rb['4-12'][0].mean_delta, -0.0091) and close(rb['4-12'][1].mean_delta, -0.0013) and close(rb['64-256'][0].mean_delta, 0.0025) and close(rb['64-256'][1].mean_delta, 0.0026)
      and all(0.09 <= r.p <= 0.11 for r in rb['64-256']) and close(rb['C3'][0].mean_delta, -0.0018) and close(rb['C3'][1].mean_delta, -0.0023),
      f'4-12 {[round(r.mean_delta, 4) for r in rb["4-12"]]}, 64-256 {[round(r.mean_delta, 4) for r in rb["64-256"]]} p {[round(r.p, 3) for r in rb["64-256"]]}, C3 {[round(r.mean_delta, 4) for r in rb["C3"]]}')
cr = pd.read_csv(os.path.join(HERE, 'h2_corr.csv'), index_col=0)
labs = [x for x in cr.columns if x.startswith('C3 ')]
v = cr.loc[labs, labs].values
off = (v.sum() - np.trace(v)) / (v.size - len(labs))
check('Per-seed RAD-DINO effects are correlated across experiments: B 4 to 12 qubits with C2 at 400 rows 0.78 and 600 rows 0.63; mean correlation between the six C3 labels 0.14',
      abs(cr.loc['B q 4-12', 'C2 n=400'] - 0.78) < 0.006 and abs(cr.loc['B q 4-12', 'C2 n=600'] - 0.63) < 0.006 and abs(off - 0.14) < 0.006, f'{cr.loc["B q 4-12", "C2 n=400"]:.2f}, {cr.loc["B q 4-12", "C2 n=600"]:.2f}, {off:.2f}')
hb_t = c12t[(c12t.a.isin(['HB_alignf', 'HB_cka_select'])) & (c12t.b.isin(['C7t_alignf', 'C7t_cka_select'])) & (c12t.a.str[3:] == c12t.b.str[4:])]
main_t = hb_t[hb_t.group.eq('B') | ((hb_t.group == 'C3') & (hb_t.subset == 'all six labels'))]
small_t = hb_t[(hb_t.group == 'C2') & hb_t.subset.isin(['400', '600'])]
check('H1 reading: the matched contrasts of HB against C7t (alignment weights, CKA selection) are at most 0.0034 AUC at about 1,900 training rows (main label and mean of the other labels) and 0.0071 at 400 to 600 rows',
      close(main_t.mean_delta.max(), 0.0034) and close(small_t.mean_delta.max(), 0.0071), f'{len(main_t)} and {len(small_t)} contrasts, max {main_t.mean_delta.max():+.4f} and {small_t.mean_delta.max():+.4f}')

# E1: extended angle-scale grid
ek = e1[(e1.a == 'pqk_cv_ext') & (e1.b == 'rbf_cv')]
ed = e1[(e1.a == 'pqk_cv_ext') & (e1.b == 'pqk_cv_again')]
check('E1 pqk_cv_ext minus rbf_cv: -0.0030 / -0.0017 at 4 to 12 qubits, +0.0006 / +0.0011 at 64 to 256; no cell above +0.002, so the statements stand',
      len(ek) == 4 and ek.mean_delta.max() < 0.002 and close(ek.sort_values(['regime', 'model']).mean_delta.tolist()[0], -0.0030) and close(ek.sort_values(['regime', 'model']).mean_delta.tolist()[3], 0.0011), f'{ek.sort_values(["regime", "model"]).mean_delta.round(4).tolist()}')
check('E1 the extension changes the tuned projected kernel by at most 0.0006 AUC', len(ed) == 4 and ed.mean_delta.abs().max() <= 0.0006, f'{ed.sort_values(["regime", "model"]).mean_delta.round(4).tolist()}')

# ---- N1: negative control (labels permuted), 3 Nov 2026
nm = pd.read_csv(os.path.join(HERE, 'neg_methods.csv'))
nc = pd.read_csv(os.path.join(HERE, 'neg_contrasts.csv'))
nt = pd.read_csv(os.path.join(HERE, 'neg_tuned.csv'))
no = pd.read_csv(os.path.join(HERE, 'neg_optimism.csv')).set_index('method')
check('N1 35 methods: mean test AUC of every method within 0.4966 to 0.5037, largest z 1.08, no method above 3 clustered standard errors',
      len(nm) == 35 and abs(nm.mean_auc.min() - 0.4966) < 6e-5 and abs(nm.mean_auc.max() - 0.5037) < 6e-5 and abs(nm.z.max() - 1.08) < 0.006 and (nm.z.abs() < 3).all(),
      f'{len(nm)} methods, {nm.mean_auc.min():.4f} to {nm.mean_auc.max():.4f}, largest z {nm.z.max():.2f}')
check('N1 148 AUC contrasts: 3 (2.0 percent) below p 0.05, none below 0.01 or after Holm, 92.6 percent of the 90 percent intervals contain 0',
      len(nc) == 148 and int((nc.p < 0.05).sum()) == 3 and int((nc.p < 0.01).sum()) == 0 and int((nc.p_holm < 0.05).sum()) == 0 and abs(nc.covers0.mean() - 0.926) < 7e-4,
      f'{len(nc)} contrasts, {int((nc.p < 0.05).sum())} below 0.05, {int((nc.p_holm < 0.05).sum())} Holm, coverage {nc.covers0.mean():.3f}')
check('N1 tuned minus untuned counterpart on permuted labels: |difference| at most 0.0071, smallest Holm 1.0', len(nt) == 20 and nt.mean_delta.abs().max() <= 0.00715 and nt.p_holm.min() >= 0.999, f'{len(nt)} contrasts, max |delta| {nt.mean_delta.abs().max():.4f}, smallest Holm {nt.p_holm.min():.3f}')
tuned_cv = ['fid_cv', 'pqk_cv', 'rbf_cv', 'C7_cv_select', 'C7t_cv_select', 'H7_cv_select', 'HB_cv_select']
other = ['fid_rule', 'pqk_rule', 'rbf_scale', 'HB_alignf', 'HB_cka_select']
check('N1 selection optimism: 0.009 to 0.018 for the cross-validated tuned and selected methods, within 0.002 for the untuned kernels and the alignment-based sets',
      0.0090 <= no.loc[tuned_cv, 'optimism'].min() and no.loc[tuned_cv, 'optimism'].max() <= 0.0180 and no.loc[other, 'optimism'].abs().max() <= 0.0020,
      f'tuned {no.loc[tuned_cv, "optimism"].min():.4f} to {no.loc[tuned_cv, "optimism"].max():.4f}; other {no.loc[other, "optimism"].min():+.4f} to {no.loc[other, "optimism"].max():+.4f}')

# ---- P1: planted-signal control at 64 to 256 qubits
p1 = pd.read_csv(os.path.join(HERE, 'p1_contrasts.csv'))
p1c = pd.read_csv(os.path.join(HERE, 'p1_ceiling.csv'))


def p1v(planted, flip, a, b, model):
    r = p1[(p1.planted == planted) & (p1.flip == flip) & (p1.a == a) & (p1.b == b) & (p1.model == model)]
    assert len(r) == 1, (planted, flip, a, b, model, len(r))
    return r.iloc[0]


M2 = ['medsiglip-448-v2', 'rad-dino']
pk = [p1v('pqk', 0.0, 'pqk_cv', 'rbf_cv', m) for m in M2]
rb0 = [p1v('rbf', 0.0, 'pqk_cv', 'rbf_cv', m) for m in M2]
check('P1 labels planted from the projected kernel at 64 to 256 qubits, 0 percent noise: pqk_cv minus rbf_cv +0.0026 / +0.0044, both 90 percent intervals above 0 (lower limits +0.0020 / +0.0037), 10 of 10 seeds, the RBF-planted control +0.0009 / -0.0009 (within 0.002)',
      abs(pk[0].mean_delta - 0.0026) < 6e-5 and abs(pk[1].mean_delta - 0.0044) < 6e-5 and pk[0].lo90 > 0 and pk[1].lo90 > 0 and abs(pk[0].lo90 - 0.0020) < 6e-5 and abs(pk[1].lo90 - 0.0037) < 6e-5 and pk[0].wins == 10 and pk[1].wins == 10
      and abs(rb0[0].mean_delta - 0.0009) < 6e-5 and abs(rb0[1].mean_delta + 0.0009) < 6e-5,
      f'planted {pk[0].mean_delta:+.4f} / {pk[1].mean_delta:+.4f}, lower {pk[0].lo90:+.4f} / {pk[1].lo90:+.4f}, control {rb0[0].mean_delta:+.4f} / {rb0[1].mean_delta:+.4f}')
check('P1 at 10 percent noise the planted projected-kernel advantage is +0.0024 / +0.0040 (the MedSigLIP interval just reaches 0)',
      abs(p1v('pqk', 0.1, 'pqk_cv', 'rbf_cv', M2[0]).mean_delta - 0.0024) < 6e-5 and abs(p1v('pqk', 0.1, 'pqk_cv', 'rbf_cv', M2[1]).mean_delta - 0.0040) < 6e-5 and abs(p1v('pqk', 0.1, 'pqk_cv', 'rbf_cv', M2[0]).lo90) < 1e-4,
      f'{p1v("pqk", 0.1, "pqk_cv", "rbf_cv", M2[0]).mean_delta:+.4f} [{p1v("pqk", 0.1, "pqk_cv", "rbf_cv", M2[0]).lo90:+.4f}], {p1v("pqk", 0.1, "pqk_cv", "rbf_cv", M2[1]).mean_delta:+.4f}')
real_up = b[(b.regime == 'q 64-256') & (b.metric == 'auc') & (b.a == 'pqk_cv') & (b.b == 'rbf_cv')].set_index('model').hi90
check('P1 the planted projected-kernel advantage is larger than the upper end of the real-data interval of pqk_cv minus rbf_cv at 64 to 256 qubits for both encoders (planted +0.0026 / +0.0044 against +0.0023 / +0.0034): with bootstrap intervals the planted size lies above the real upper end by 0.0003 and 0.0010 (restated with t-intervals by the B28 check below: narrow for RAD-DINO, not supported for MedSigLIP)',
      pk[0].mean_delta > real_up[M2[0]] and pk[1].mean_delta > real_up[M2[1]] and abs(real_up[M2[0]] - 0.0023) < 6e-5 and abs(real_up[M2[1]] - 0.0034) < 6e-5 and abs(pk[0].mean_delta - real_up[M2[0]] - 0.0003) < 1.2e-4 and abs(pk[1].mean_delta - real_up[M2[1]] - 0.0010) < 1.2e-4,
      f'planted {pk[0].mean_delta:+.4f} / {pk[1].mean_delta:+.4f} against real upper ends {real_up[M2[0]]:+.4f} / {real_up[M2[1]]:+.4f}')
ceil = p1c.set_index(['planted', 'flip', 'model']).auc
check('P1 the tuned RBF reaches AUC 0.9966 / 0.9938 on projected-kernel labels without noise and 0.8974 / 0.8933 with 10 percent flips',
      abs(ceil['pqk', 0.0, M2[0]] - 0.9966) < 6e-5 and abs(ceil['pqk', 0.0, M2[1]] - 0.9938) < 6e-5 and abs(ceil['pqk', 0.1, M2[0]] - 0.8974) < 6e-5 and abs(ceil['pqk', 0.1, M2[1]] - 0.8933) < 6e-5,
      f'{ceil["pqk", 0.0, M2[0]]:.4f} / {ceil["pqk", 0.0, M2[1]]:.4f}; {ceil["pqk", 0.1, M2[0]]:.4f} / {ceil["pqk", 0.1, M2[1]]:.4f}')

# ---- L1: MinMax step fitted on the training rows only
l1c = pd.read_csv(os.path.join(HERE, 'l1_contrasts.csv'))
l1m = pd.read_csv(os.path.join(HERE, 'l1_methods.csv'))
big = l1c.sort_values('abs_change').iloc[-1]
rest = l1c.sort_values('abs_change').iloc[:-1]
check('L1 the mean AUC of every main method changes by at most 0.0023 in every cell (40 runs, q = 8 and 64, seeds 0 to 9)', len(l1m) == 32 and l1m.abs_change.max() <= 0.00235, f'{len(l1m)} rows, largest {l1m.abs_change.max():.4f}')
check('L1 one of twelve contrasts exceeds 0.002: fid_cv minus rbf_cv, MedSigLIP, q = 64, +0.0010 stored and -0.0016 with the training-only step (change -0.0025); the other eleven change by at most 0.0007',
      len(l1c) == 12 and big.contrast == 'fid_cv minus rbf_cv' and big.model == 'medsiglip-448-v2' and big.q == 64 and abs(big.stored - 0.0010) < 6e-5 and abs(big.train_only_minmax + 0.0016) < 6e-5 and abs(big.change + 0.0025) < 6e-5 and rest.abs_change.max() <= 0.00075,
      f'{big.contrast} {big.model} q={big.q}: {big.stored:+.4f} -> {big.train_only_minmax:+.4f}; the others at most {rest.abs_change.max():.4f}')
qr = l1c[l1c.contrast.isin(['fid_cv minus rbf_cv', 'pqk_cv minus rbf_cv'])]
check('L1 with the training-only step all eight contrasts of a tuned quantum kernel against the tuned RBF are non-positive (-0.0042 to 0.0000); HB_alignf minus C7t_alignf changes by at most 0.0005',
      len(qr) == 8 and qr.train_only_minmax.max() <= 5e-5 and abs(qr.train_only_minmax.min() + 0.0042) < 6e-5 and l1c[l1c.contrast.str.startswith('HB_alignf')].abs_change.max() <= 0.00055,
      f'{len(qr)} contrasts, range {qr.train_only_minmax.min():+.4f} to {qr.train_only_minmax.max():+.4f}; hybrid change at most {l1c[l1c.contrast.str.startswith("HB_alignf")].abs_change.max():.4f}')

# ---- E2: wider angle-scale grid for the projected kernels of the entangling circuits
e2 = pd.read_csv(os.path.join(HERE, 'e2_contrasts.csv'))
e2ch = pd.read_csv(os.path.join(HERE, 'e2_changed.csv'))
eo = e2[(e2.a == 'ext') & (e2.b == 'orig')]
check('E2 the extended grid changes the pooled AUC of the tuned projected kernels of every circuit and encoder by at most 0.0001 (ext minus orig), 20 seeds each', len(eo) == 6 and (eo.n_seeds == 20).all() and eo.mean_delta.abs().max() <= 0.00015, f'{len(eo)} cells, largest |difference| {eo.mean_delta.abs().max():.5f}')
er = e2[(e2.a == 'ext') & (e2.b == 'rbf')].set_index(['circuit', 'model']).mean_delta
check('E2 extended-grid projected kernel minus the tuned RBF: zz2 -0.0167 / -0.0242, hwe2 -0.0002 / -0.0006, hwe3 -0.0001 / -0.0003 (MedSigLIP / RAD-DINO)',
      abs(er['zz2', 'medsiglip-448-v2'] + 0.0167) < 6e-5 and abs(er['zz2', 'rad-dino'] + 0.0242) < 6e-5 and abs(er['hwe2', 'medsiglip-448-v2'] + 0.0002) < 6e-5 and abs(er['hwe2', 'rad-dino'] + 0.0006) < 6e-5 and abs(er['hwe3', 'medsiglip-448-v2'] + 0.0001) < 6e-5 and abs(er['hwe3', 'rad-dino'] + 0.0003) < 6e-5,
      f'{er.round(4).to_dict()}')
check('E2 the CV pick changed in 10 to 67 percent of the (q, seed) cells (hwe3 RAD-DINO 10, hwe2 RAD-DINO 17, hwe2 MedSigLIP 30, hwe3 MedSigLIP 33, zz2 MedSigLIP 47, zz2 RAD-DINO 67), 60 runs each',
      (e2ch.runs == 60).all() and abs(e2ch.changed.min() - 0.10) < 0.006 and abs(e2ch.changed.max() - 0.67) < 0.006, f'{e2ch.changed.round(2).tolist()}')
check('E2 no extended-grid contrast against the tuned RBF is above +0.002 and the ZZ-type projected kernel stays more than 0.005 below it (the rule: lower-bound caveat replaced by the measured extension)', er.max() < 0.002 and er['zz2', 'medsiglip-448-v2'] < -0.005 and er['zz2', 'rad-dino'] < -0.005, f'largest {er.max():+.4f}, zz2 {er["zz2", "medsiglip-448-v2"]:+.4f} / {er["zz2", "rad-dino"]:+.4f}')

# ---- weights and selections of the hybrid set (issue request)
ws = pd.read_csv(os.path.join(HERE, 'weights_summary.csv'))
w_ = ws.set_index(['model', 'regime', 'rule'])
check('Weights: 12 rows (2 encoders x 2 regimes x 3 rules), 60 runs each; the share on the quantum members lies between 0.64 and 1.00', len(ws) == 12 and (ws.runs == 60).all() and abs(ws.quantum_share.min() - 0.636) < 6e-4 and abs(ws.quantum_share.max() - 1.0) < 6e-4, f'{len(ws)} rows, {ws.quantum_share.min():.3f} to {ws.quantum_share.max():.3f}')
check('Weights at 64 to 256 qubits: quantum share 0.82 / 0.97 under alignment weights and 1.00 under CKA selection; CKA picks split pqk_cv / pqk_rule 52 / 48 percent (MedSigLIP) and 53 / 47 (RAD-DINO), fidelity kernels never picked',
      abs(w_.loc[('medsiglip-448-v2', 'q 64-256', 'alignf'), 'quantum_share'] - 0.817) < 6e-4 and abs(w_.loc[('rad-dino', 'q 64-256', 'alignf'), 'quantum_share'] - 0.966) < 6e-4
      and w_.loc[('medsiglip-448-v2', 'q 64-256', 'cka_select'), 'quantum_share'] == 1.0 and w_.loc[('rad-dino', 'q 64-256', 'cka_select'), 'quantum_share'] == 1.0
      and abs(w_.loc[('medsiglip-448-v2', 'q 64-256', 'cka_select'), 'pqk_cv'] - 0.517) < 6e-4 and abs(w_.loc[('rad-dino', 'q 64-256', 'cka_select'), 'pqk_cv'] - 0.533) < 6e-4
      and w_.loc[('medsiglip-448-v2', 'q 64-256', 'cka_select'), 'fid_cv'] == 0 and w_.loc[('rad-dino', 'q 64-256', 'cka_select'), 'fid_exp'] == 0,
      f'{w_.loc[("medsiglip-448-v2", "q 64-256", "alignf"), "quantum_share"]:.3f} / {w_.loc[("rad-dino", "q 64-256", "alignf"), "quantum_share"]:.3f}')
check('Weights at 4 to 12 qubits: tuned fidelity kernel 0.42 (alignment), 0.50 (CKA), 0.57 (CV selection) for MedSigLIP; tuned projected kernel 0.39 (alignment) and 0.48 (CKA) for RAD-DINO',
      abs(w_.loc[('medsiglip-448-v2', 'q 4-12', 'alignf'), 'fid_cv'] - 0.422) < 6e-4 and abs(w_.loc[('medsiglip-448-v2', 'q 4-12', 'cka_select'), 'fid_cv'] - 0.5) < 6e-4 and abs(w_.loc[('medsiglip-448-v2', 'q 4-12', 'cv_select'), 'fid_cv'] - 0.567) < 6e-4
      and abs(w_.loc[('rad-dino', 'q 4-12', 'alignf'), 'pqk_cv'] - 0.388) < 6e-4 and abs(w_.loc[('rad-dino', 'q 4-12', 'cka_select'), 'pqk_cv'] - 0.483) < 6e-4,
      f'{w_.loc[("medsiglip-448-v2", "q 4-12", "alignf"), "fid_cv"]:.3f}, {w_.loc[("rad-dino", "q 4-12", "alignf"), "pqk_cv"]:.3f}')

# ---- scale curve (figure): the tuned kernels lie on the tuned RBF at every qubit count
bm = pd.read_csv(os.path.join(HERE, 'b_means.csv'))
sc = bm[bm.method.isin(['rbf_cv', 'fid_cv', 'pqk_cv', 'fid_b1', 'pqk_g1', 'lr_full'])].pivot_table(index=['model', 'q'], columns='method', values='auc')
dd = pd.concat([(sc.fid_cv - sc.rbf_cv).abs(), (sc.pqk_cv - sc.rbf_cv).abs()])
check('Scale curve: the tuned fidelity and projected kernels lie within 0.003 AUC of the tuned RBF at every qubit count except one cell (the tuned projected kernel at 4 qubits for MedSigLIP, -0.0067) (12 cells each); the untuned kernels lose more than 0.05 AUC at 256 qubits; logistic regression on the whole embedding is above the tuned kernels in 11 of the 12 cells and 0.0008 below the tuned projected kernel at 64 qubits for RAD-DINO',
      len(sc) == 12 and abs(dd.max() - 0.0067) < 6e-5 and (dd.sort_values().iloc[:-1] <= 0.0030).all() and ((sc.rbf_cv - sc.fid_b1).xs(256, level='q') > 0.05).all() and ((sc.rbf_cv - sc.pqk_g1).xs(256, level='q') > 0.05).all() and int((sc.lr_full > sc[['rbf_cv', 'fid_cv', 'pqk_cv']].max(axis=1)).sum()) == 11 and abs((sc.lr_full - sc[['rbf_cv', 'fid_cv', 'pqk_cv']].max(axis=1))['rad-dino', 64] + 0.0008) < 6e-5,
      f'largest difference to the tuned RBF {dd.max():.4f}; untuned at 256 qubits: {(sc.rbf_cv - sc.fid_b1).xs(256, level="q").round(3).tolist()} and {(sc.rbf_cv - sc.pqk_g1).xs(256, level="q").round(3).tolist()}')


# ---- XGB1: XGBoost as one more classical comparator (follow-up of the issue; two passes, 20 seeds, both encoders)
xg = pd.read_csv(os.path.join(HERE, 'xgb_contrasts.csv'))
xr = pd.read_csv(os.path.join(HERE, 'xgb_all_results.csv'))
xc = pd.read_csv(os.path.join(HERE, 'xgb_corner.csv')).set_index('method')
xb = pd.read_csv(os.path.join(HERE, 'xgb_bar.csv'))


def xrows(a, b):
    return xg[(xg.a == a) & (xg.b == b)]


check('XGB1 runs: 560 result rows (two passes x 40 tasks x 7 cells: xgb_pca at q = 4, 8, 12, 64, 128, 256 and xgb_full), 2 encoders x 20 seeds', len(xr) == 560 and xr.groupby('model').seed.nunique().eq(20).all() and set(xr.model) == {'medsiglip-448-v2', 'rad-dino'}, f'{len(xr)} rows')
xrule = pd.concat([xrows('xgb_pca', 'rbf_cv'), xrows('xgb_pca_wide', 'rbf_cv'), xrows('xgb_full', 'lr_full'), xrows('xgb_full_wide', 'lr_full')])
check('XGB1 rule cells: xgb_pca minus rbf_cv and xgb_full minus lr_full, both passes, both regimes and encoders (16 cells, 20 seeds each): every mean difference is negative (the largest is -0.0089) and every upper end of the 90 percent interval is below zero (the largest is -0.0041), so by the rule the classical bar is unchanged',
      len(xrule) == 16 and (xrule.n_seeds == 20).all() and abs(xrule.mean_delta.max() + 0.0089) < 6e-5 and abs(xrule.hi90.max() + 0.0041) < 6e-5 and bool((xrule.hi90 < 0).all()),
      f'{len(xrule)} cells, largest mean {xrule.mean_delta.max():+.4f}, largest upper end {xrule.hi90.max():+.4f}')
check('XGB1 where the picks sit: the lowest-capacity configuration of the first pass is picked in 85.8 percent of the 240 xgb_pca runs and 50.0 percent of the 40 xgb_full runs, in the second pass in none; depth 1 is picked in 39.6 and 7.5 percent of the second pass',
      xc.loc['xgb_pca', 'runs'] == 240 and xc.loc['xgb_full', 'runs'] == 40 and xc.loc['xgb_pca_wide', 'runs'] == 240 and xc.loc['xgb_full_wide', 'runs'] == 40
      and abs(xc.loc['xgb_pca', 'share_lowest_capacity'] - 0.858) < 6e-4 and abs(xc.loc['xgb_full', 'share_lowest_capacity'] - 0.5) < 6e-4
      and xc.loc['xgb_pca_wide', 'share_lowest_capacity'] == 0 and xc.loc['xgb_full_wide', 'share_lowest_capacity'] == 0
      and abs(xc.loc['xgb_pca_wide', 'share_min_depth'] - 0.396) < 6e-4 and abs(xc.loc['xgb_full_wide', 'share_min_depth'] - 0.075) < 6e-4,
      f'{xc.share_lowest_capacity.round(3).to_dict()}, depth 1 {xc.loc["xgb_pca_wide", "share_min_depth"]:.3f} / {xc.loc["xgb_full_wide", "share_min_depth"]:.3f}')
g1, g2 = xrows('xgb_pca', 'gb'), xrows('xgb_pca_wide', 'gb')
l1, l2 = xrows('xgb_pca', 'lr'), xrows('xgb_pca_wide', 'lr')
check('XGB1 xgb_pca minus gb is positive in all four cells of the first pass (+0.0037 to +0.0116; the interval is above zero at 4 to 12 qubits and reaches zero at 64 to 256) and in the second pass (+0.0069 to +0.0148, every interval above zero); xgb_pca minus lr is negative in all eight cells (-0.0234 to -0.0115)',
      len(g1) == 4 and len(g2) == 4 and abs(g1.mean_delta.min() - 0.0037) < 6e-5 and abs(g1.mean_delta.max() - 0.0116) < 6e-5 and bool((g1[g1.regime == 'q 4-12'].lo90 > 0).all()) and bool((g1[g1.regime == 'q 64-256'].lo90 <= 0).all())
      and abs(g2.mean_delta.min() - 0.0069) < 6e-5 and abs(g2.mean_delta.max() - 0.0148) < 6e-5 and bool((g2.lo90 > 0).all())
      and len(l1) == 4 and len(l2) == 4 and abs(pd.concat([l1, l2]).mean_delta.min() + 0.0234) < 6e-5 and abs(pd.concat([l1, l2]).mean_delta.max() + 0.0115) < 6e-5,
      f'gb first {g1.mean_delta.min():+.4f} to {g1.mean_delta.max():+.4f}, second {g2.mean_delta.min():+.4f} to {g2.mean_delta.max():+.4f}; lr {pd.concat([l1, l2]).mean_delta.min():+.4f} to {pd.concat([l1, l2]).mean_delta.max():+.4f}')
qf, qp = xrows('fid_cv', 'xgb_pca'), xrows('pqk_cv', 'xgb_pca')
check('XGB1 the tuned fidelity and projected kernels are above xgb_pca at 4 to 12 qubits (+0.0132 / +0.0142 and +0.0096 / +0.0118) and at 64 to 256 (+0.0225 / +0.0320 and +0.0222 / +0.0326), every interval above zero',
      len(qf) == 4 and len(qp) == 4 and bool((qf.lo90 > 0).all()) and bool((qp.lo90 > 0).all()) and abs(qf.mean_delta.min() - 0.0132) < 6e-5 and abs(qf.mean_delta.max() - 0.0320) < 6e-5 and abs(qp.mean_delta.min() - 0.0096) < 6e-5 and abs(qp.mean_delta.max() - 0.0326) < 6e-5,
      f'fid_cv {qf.mean_delta.min():+.4f} to {qf.mean_delta.max():+.4f}, pqk_cv {qp.mean_delta.min():+.4f} to {qp.mean_delta.max():+.4f}')
check('XGB1 the classical bar with XGBoost among its candidates (selection by cross-validated AUC): XGBoost is picked in 1.7 to 15 percent of the 60 runs of a cell and the bar changes by -0.0026 to +0.0003 AUC (8 cells, two passes)',
      len(xb) == 8 and (xb.runs == 60).all() and abs(xb.share_xgb_picked.min() - 0.017) < 6e-4 and abs(xb.share_xgb_picked.max() - 0.15) < 6e-4 and abs(xb.new_minus_old_bar.min() + 0.0026) < 6e-5 and abs(xb.new_minus_old_bar.max() - 0.0003) < 6e-5,
      f'picked {xb.share_xgb_picked.min():.3f} to {xb.share_xgb_picked.max():.3f}, bar change {xb.new_minus_old_bar.min():+.4f} to {xb.new_minus_old_bar.max():+.4f}')
xm_ = pd.read_csv(os.path.join(HERE, 'xgb_means.csv'))
bm_ = pd.read_csv(os.path.join(HERE, 'b_means.csv'))
_dif = []
for _model in ('medsiglip-448-v2', 'rad-dino'):
    for _meth in ('rbf_cv', 'lr', 'gb', 'lr_full', 'fid_cv', 'pqk_cv', 'HB_alignf'):
        for _reg, _qs in (('q 4-12', [4, 8, 12]), ('q 64-256', [64, 128, 256])):
            _b = bm_[(bm_.model == _model) & (bm_.method == _meth) & bm_.q.isin(_qs)].auc.mean()
            _x = xm_[(xm_.model == _model) & (xm_.method == _meth) & (xm_.regime == _reg)].mean_auc
            _dif.append(abs(_b - float(_x.iloc[0])))
check('XGB1 pairing: the baseline means of the XGB1 tables (tuned RBF, logistic regression, gradient boosting, full-embedding logistic regression, tuned fidelity and projected kernels, alignment-weighted hybrid set) equal the B means for the same cells, 28 cells, largest difference 0.0001 (rounding of the 4-decimal means)',
      len(_dif) == 28 and max(_dif) < 1.5e-4, f'{len(_dif)} cells, largest difference {max(_dif):.5f}')

# ---- weights of the hybrid set per seed (the issue asks for them per seed)
wp = pd.read_csv(os.path.join(HERE, 'weights_per_seed.csv'))
wsu = pd.read_csv(os.path.join(HERE, 'weights_summary.csv'))
_mem = ['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4']
_reg = {'q 4-12': [4, 8, 12], 'q 64-256': [64, 128, 256]}
_dw = []
for _, _r in wsu.iterrows():
    _g = wp[(wp.model == _r.model) & wp.q.isin(_reg[_r.regime]) & (wp.rule == _r.rule)]
    _dw.append(abs(_g.quantum.mean() - _r.quantum_share))
check('Weights per seed: 720 rows (2 encoders x 6 qubit counts x 20 seeds x 3 rules); every row sums to 1 over the seven members (to the 4-decimal rounding), its quantum share is the sum of the four quantum members, and the means over seeds and q reproduce the quantum share of weights_summary.csv',
      len(wp) == 720 and bool((wp.groupby(['model', 'q', 'rule']).seed.nunique() == 20).all()) and np.allclose(wp[_mem].sum(axis=1), 1, atol=5e-4)
      and np.allclose(wp.quantum, wp[['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule']].sum(axis=1), atol=5e-4) and len(_dw) == 12 and max(_dw) < 1e-3,
      f'{len(wp)} rows, largest deviation of the row sum {abs(wp[_mem].sum(axis=1) - 1).max():.5f}, largest difference of a quantum share to the summary {max(_dw):.5f}')


# ---- F1: a third feature-map family (Hamiltonian evolution of a transverse-field Ising chain), 64 to 256 qubits, 20 seeds
fa = pd.read_csv(os.path.join(HERE, 'fam_all_results.csv'))
fc = pd.read_csv(os.path.join(HERE, 'fam_comparison.csv'))
fg = pd.read_csv(os.path.join(HERE, 'fam_geo.csv'))
fm = pd.read_csv(os.path.join(HERE, 'fam_misc.csv'))
fe = pd.read_csv(os.path.join(HERE, 'fam_edges.csv'))
check('F1 runs: 120 tasks (2 encoders x q = 64, 128, 256 x 20 seeds), 2,280 result rows; both circuits are exact (largest discarded weight 0.0); the classical baselines reproduce those of C4 to at most 0.0005 AUC over 360 comparisons',
      len(fa) == 2280 and fa.groupby(['model', 'q', 'seed']).ngroups == 120 and fa.seed.nunique() == 20 and set(fa.q) == {64, 128, 256} and int(fm.n_runs.iloc[0]) == 120
      and float(fm.max_discarded_weight.iloc[0]) == 0.0 and int(fm.n_baseline_comparisons.iloc[0]) == 360 and abs(float(fm.max_baseline_diff_c4.iloc[0]) - 4.94e-4) < 1e-6,
      f'{len(fa)} rows, {fa.groupby(["model", "q", "seed"]).ngroups} runs, baseline difference {float(fm.max_baseline_diff_c4.iloc[0]):.6f} over {int(fm.n_baseline_comparisons.iloc[0])}')
ft = fc[(fc.metric == 'auc') & (fc.q.astype(str) == 'pooled') & (fc.vs_method == 'rbf_cv') & fc.method.isin(['fid_tfi2_cv', 'fid_tfi3_cv', 'pqk_tfi2_cvgrid', 'pqk_tfi3_cvgrid'])]
check('F1 rule cells: the tuned fidelity and projected kernels of tfi2 and tfi3 minus the tuned RBF, pooled over q = 64, 128, 256, 20 seeds, both encoders (8 cells): the largest mean is +0.0009 and the largest upper end of the 90 percent interval is +0.0019, none above +0.002, so by the rule the statement "not ahead of the tuned RBF" is extended to the new family; every mean lies within 0.001 of zero',
      len(ft) == 8 and (ft.n_seeds == 20).all() and abs(ft.mean_delta.max() - 0.0009) < 6e-5 and abs(ft.hi90.max() - 0.0019) < 6e-5 and ft.mean_delta.max() < 0.002 and ft.mean_delta.abs().max() < 0.00095,
      f'{len(ft)} cells, largest mean {ft.mean_delta.max():+.4f}, largest upper end {ft.hi90.max():+.4f}, largest |mean| {ft.mean_delta.abs().max():.4f}')
fu = fc[(fc.metric == 'auc') & (fc.q.astype(str) == 'pooled') & (fc.vs_method == 'rbf_cv')].set_index(['model', 'method'])
fid_un = fu.loc[[(m, k) for m in ('medsiglip-448-v2', 'rad-dino') for k in ('fid_tfi2_b1', 'fid_tfi3_b1', 'fid_tfi2_rule', 'fid_tfi3_rule')]].mean_delta
g256 = fg[(fg.q == 256) & fg.kernel.isin(['fid_tfi2_b1', 'fid_tfi3_b1', 'fid_tfi2_rule', 'fid_tfi3_rule'])]
_sh = g256['frac_below_1e-3'].min()
check('F1 untuned scales: at 256 qubits every fidelity kernel at the original scale or at the bandwidth rule of the product-state circuit has more than 99.9 percent of its off-diagonal training-Gram entries below 1e-3 (both encoders, both circuits), and all of them are 0.086 to 0.241 AUC below the tuned RBF (-0.0862 to -0.2409); the median-gamma projected kernel at the rule scale of tfi2 is 0.0064 / 0.0034 below it',
      len(g256) == 8 and bool((g256['frac_below_1e-3'] > 0.999).all()) and abs(fid_un.max() + 0.0862) < 6e-5 and abs(fid_un.min() + 0.2409) < 6e-5
      and abs(fu.loc[('medsiglip-448-v2', 'pqk_tfi2_rule_med'), 'mean_delta'] + 0.0064) < 6e-5 and abs(fu.loc[('rad-dino', 'pqk_tfi2_rule_med'), 'mean_delta'] + 0.0034) < 6e-5,
      f'{len(g256)} kernels, smallest share {_sh:.4f}, fidelity contrasts {fid_un.max():+.4f} to {fid_un.min():+.4f}')
fe_ = fe.groupby('method')[['smallest_scale', 'largest_scale', 'smallest_mult', 'largest_mult']].mean()
check('F1 where the picks sit: the tuned fidelity kernels never pick an end of the angle-scale grid (0 percent at 1/1024 and at 1, both circuits); the tuned projected kernels pick the smallest scale in 8.3 (tfi2) and 10.0 percent (tfi3) of the runs and the smallest gamma multiplier in 21.7 and 24.2 percent, never the largest',
      fe_.loc[['fid_tfi2_cv', 'fid_tfi3_cv'], ['smallest_scale', 'largest_scale']].to_numpy().max() == 0 and abs(fe_.loc['pqk_tfi2_cvgrid', 'smallest_scale'] - 0.083) < 6e-4 and abs(fe_.loc['pqk_tfi3_cvgrid', 'smallest_scale'] - 0.100) < 6e-4
      and abs(fe_.loc['pqk_tfi2_cvgrid', 'smallest_mult'] - 0.217) < 6e-4 and abs(fe_.loc['pqk_tfi3_cvgrid', 'smallest_mult'] - 0.242) < 6e-4 and fe_.loc[['pqk_tfi2_cvgrid', 'pqk_tfi3_cvgrid'], ['largest_scale', 'largest_mult']].to_numpy().max() == 0,
      f'{fe_.round(3).to_dict()}')


# ---- RM1: the rank-matched RBF control of the original paper on the corrected pipeline
lr_ = pd.read_csv(os.path.join(HERE, 'rm1_all_results.csv'))
lc = pd.read_csv(os.path.join(HERE, 'rm1_contrasts.csv'))
lm = lr_[lr_.method == 'rbf_matched'].assign(err=lambda x: (x.eff_rank - x.target_rank).abs() / x.target_rank)
la = lc[(lc.ref == 'rbf_matched') & (lc.metric == 'auc')]
lf = lc[(lc.ref == 'rbf_matched') & (lc.metric == 'f1')]
ls_ = lc[(lc.ref == 'rbf_scale') & (lc.metric == 'auc')]
check('RM1 runs: 160 runs (2 encoders x q = 4, 6, 11, 16 x 20 seeds), three methods each (QSVM, rank-matched RBF, default RBF); the effective rank of the matched RBF is within 2 percent of the QSVM rank in every run',
      lr_.groupby(['model', 'q', 'seed']).ngroups == 160 and len(lr_) == 480 and bool((lr_.groupby(['model', 'q']).seed.nunique() == 20).all()) and float(lm.err.max()) < 0.02,
      f'{lr_.groupby(["model", "q", "seed"]).ngroups} runs, {len(lr_)} rows, largest relative rank difference {float(lm.err.max()):.4f}')
check('RM1 rule: by AUC the QSVM is level with its rank-matched RBF in all 8 cells (largest absolute mean difference 0.0017, every 90 percent interval within -0.003 and +0.003), ahead in none and behind in none, so the original statement is not extended',
      len(la) == 8 and bool((la.reading == 'level').all()) and abs(la.mean_delta.abs().max() - 0.0017) < 6e-5 and float(la.lo90.min()) > -0.003 and float(la.hi90.max()) < 0.003,
      f'{(la.reading == "level").sum()} level of {len(la)}, largest |mean| {la.mean_delta.abs().max():.4f}, intervals {la.lo90.min():+.4f} to {la.hi90.max():+.4f}')
check('RM1 F1 at the default threshold: the QSVM is ahead of the rank-matched RBF in 3 of 8 cells (+0.0042 to +0.0062), level in 5 and behind in none; no run of any method has F1 below 0.05',
      int((lf.reading == 'ahead').sum()) == 3 and int((lf.reading == 'level').sum()) == 5 and abs(lf[lf.reading == 'ahead'].mean_delta.min() - 0.0042) < 6e-5 and abs(lf[lf.reading == 'ahead'].mean_delta.max() - 0.0062) < 6e-5 and bool((lr_.f1 >= 0.05).all()),
      f'ahead {(lf.reading == "ahead").sum()}, level {(lf.reading == "level").sum()}, smallest F1 of any run {lr_.f1.min():.3f}')
check('RM1 against the default RBF (gamma = scale), AUC: ahead at q = 4 and 6 for both encoders (+0.0046 to +0.0079), level at q = 11, behind at q = 16 (-0.0040 and -0.0031)',
      bool((ls_[ls_.q.isin([4, 6])].reading == 'ahead').all()) and bool((ls_[ls_.q == 11].reading == 'level').all()) and bool((ls_[ls_.q == 16].reading == 'behind').all())
      and abs(ls_[ls_.q.isin([4, 6])].mean_delta.min() - 0.0046) < 6e-5 and abs(ls_[ls_.q.isin([4, 6])].mean_delta.max() - 0.0079) < 6e-5 and abs(ls_[ls_.q == 16].mean_delta.min() + 0.0040) < 6e-5 and abs(ls_[ls_.q == 16].mean_delta.max() + 0.0031) < 6e-5,
      f'{ls_[["model", "q", "mean_delta", "reading"]].round(4).values.tolist()}')

# ---- Round 3 (6 Nov 2026): B27 to B33, B02a, B01b
MS, RD = 'medsiglip-448-v2', 'rad-dino'
b28 = pd.read_csv(os.path.join(HERE, 'b28_intervals.csv')).set_index(['model', 'contrast'])
r_, m_ = b28.loc[(RD, 'pqk_cv-rbf_cv')], b28.loc[(MS, 'pqk_cv-rbf_cv')]
check('B28 P1 exclusion with t-intervals: RAD-DINO narrow (margin +0.0009, p 0.039), MedSigLIP not supported (margin +0.0002, p 0.30)',
      r_.reading == 'narrow' and m_.reading == 'not supported' and abs(r_.margin - 0.0009) < 6e-5 and abs(m_.margin - 0.0002) < 6e-5 and abs(r_.p_one_sided - 0.039) < 6e-4 and abs(m_.p_one_sided - 0.30) < 6e-3 and r_.p_one_sided < 0.05 <= m_.p_one_sided,
      f'RAD-DINO {r_.reading} {r_.margin:+.4f} p {r_.p_one_sided:.3f}; MedSigLIP {m_.reading} {m_.margin:+.4f} p {m_.p_one_sided:.2f}')
f_r, f_m = b28.loc[(RD, 'fid_cv-rbf_cv')], b28.loc[(MS, 'fid_cv-rbf_cv')]
check('B28 secondary fid_cv minus rbf_cv: RAD-DINO margin +0.0018 (excluded), MedSigLIP -0.0007 (not supported)',
      f_r.reading.startswith('excluded') and f_m.reading == 'not supported' and abs(f_r.margin - 0.0018) < 6e-5 and abs(f_m.margin + 0.0007) < 6e-5, f'{f_r.margin:+.4f} / {f_m.margin:+.4f}')

b27 = pd.read_csv(os.path.join(HERE, 'b27_cells.csv'))
check('B27 12 cells: alignment 0.78 to 0.92, Spearman 0.968 to 0.991, 10 intermediate and 2 distinct, pqk_cv narrow in 10 of 12 and fid_cv in 8 of 12',
      len(b27) == 12 and abs(b27["align"].min() - 0.78) < 6e-3 and abs(b27["align"].max() - 0.92) < 6e-3 and abs(b27.spearman.min() - 0.968) < 6e-4 and abs(b27.spearman.max() - 0.991) < 6e-4
      and (b27.cls == 'intermediate').sum() == 10 and (b27.cls == 'distinct').sum() == 2 and int(b27.pqk_narrow.sum()) == 10 and int(b27.fid_narrow.sum()) == 8,
      f'align {b27["align"].min():.3f} to {b27["align"].max():.3f}, spearman {b27.spearman.min():.3f} to {b27.spearman.max():.3f}, narrow {int(b27.pqk_narrow.sum())} / {int(b27.fid_narrow.sum())}')

b30 = pd.read_csv(os.path.join(HERE, 'b30_contrasts.csv'))
moved = b30[(b30['shift'].abs() > 0.002) | b30.flip]
check('B30 set contrasts not robust to C: seven contrasts move, all MedSigLIP; RAD-DINO shifts at most 0.0012',
      len(moved) == 7 and (moved.model == MS).all() and abs(b30[b30.model == RD]['shift'].abs().max() - 0.0012) < 6e-5, f'{len(moved)} moved, RAD-DINO largest shift {b30[b30.model == RD]["shift"].abs().max():.4f}')

b31 = pd.read_csv(os.path.join(HERE, 'b31_holm.csv'))
chg = b31[(b31.s_stored != b31.s_auc) | (b31.s_stored != b31.s_fam)].groupby('table').size()
c1_lost = b31[(b31.table == 'c1_contrasts.csv') & b31.s_stored & ~b31.s_auc]
check('B31 Holm family: no status change in the main table, 10 planted-signal contrasts lose significance under AUC-only Holm',
      'b_contrasts.csv' not in chg.index and len(c1_lost) == 10, f'status changes per table {chg.to_dict()}, C1 lost {len(c1_lost)}')

b32 = pd.read_csv(os.path.join(HERE, 'b32_corr.csv'))
check('B32 encoders: 24 rows, 20 independent and 4 inconclusive or negative, none dependent, n_eff 1.4 to 2.0',
      len(b32) == 24 and (b32.reading == 'independent').sum() == 20 and (b32.reading == 'dependent').sum() == 0 and abs(b32.n_eff.min() - 1.44) < 6e-3 and b32.n_eff.max() <= 2.0 + 1e-9,
      f'{(b32.reading == "independent").sum()} independent, n_eff {b32.n_eff.min():.2f} to {b32.n_eff.max():.2f}')

b33 = pd.read_csv(os.path.join(HERE, 'b33_contrasts.csv'))
b33_md = open(os.path.join(HERE, 'b33_summary.md'), encoding='utf-8').read()
check('B33 tolerance: 1 of 720 method-by-run pairs above 0.001 (0.00176, HB_alignf), no contrast cell mean moves by more than 0.0004',
      'method-by-run pairs compared: 720' in b33_md and 'largest absolute AUC difference 1.76e-03' in b33_md and 'pairs above 0.001: 1' in b33_md and 'Methods above 0.001: HB_alignf' in b33_md and b33.change.abs().max() < 4e-4,
      f'largest change of a contrast cell mean {b33.change.abs().max():.5f}')

b02 = pd.read_csv(os.path.join(HERE, 'b02_contrasts.csv'))
b02a = b02[(b02['mean'] > 0.002) & (b02.holm_better < 0.05)]
check('B02a: 3 of 72 cells ahead, all hybrid sets against C7t, none against the tuned RBF',
      len(b02) >= 72 and len(b02a) == 3 and b02a.a.str.startswith('HB_').all() and b02a.b.str.startswith('C7t_').all(), f'{len(b02a)} ahead: {b02a[["label", "model", "a"]].values.tolist()}')

b01b = pd.read_csv(os.path.join(HERE, 'b01b_cells.csv')).set_index(['a', 'b'])
c12s = [b01b.loc[('HB_avg', 'C12_avg')], b01b.loc[('HB_cka_select', 'C12_cka_select')]]
c7ms = [b01b.loc[('HB_avg', 'C7m_avg')], b01b.loc[('HB_cka_select', 'C7m_cka_select')]]
check('B01b Fashion-MNIST: both hybrid leads survive C12 (means above 0.002, Holm below 0.05) and neither survives C7m',
      all(r['mean'] > 0.002 and r.holm_better < 0.05 for r in c12s) and not any(r['mean'] > 0.002 and r.holm_better < 0.05 for r in c7ms),
      f'C12 {[round(r["mean"], 4) for r in c12s]}, C7m {[round(r["mean"], 4) for r in c7ms]}')

print('\n%d failed' % len(fails) if fails else '\nall claims hold')
sys.exit(1 if fails else 0)
