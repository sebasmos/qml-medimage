#!/usr/bin/env python
"""
aggregate_neg.py -- controls N1, P1 and E2 of issue #60 (RUNBOOK.md, decision rules fixed before the runs).

N1  negative control (parts_neg/: labels of every split permuted, class balance kept): mean test AUC of every method (clustered standard errors, clusters = encoder x seed), selection optimism
    (cross-validated AUC of the selected candidate minus its test AUC), and the AUC contrasts of the B table (b_contrasts.csv: the same 40 pairs, two encoders, two regimes) with exact sign-flip p.
P1  planted-signal control at 64 to 256 qubits (parts_p1/): labels planted from the projected kernel and from the RBF, 0 and 10 percent flips; contrasts pooled over q = 64, 128, 256.
E2  wider angle-scale grid for the projected kernels of the entangling circuits (parts_ent_ext/ against parts_ent/).
L1  MinMax step fitted on the training rows only (parts_fixleak/ against parts_b/).
Writes neg_summary.md, neg_contrasts.csv, p1_contrasts.csv, e2_contrasts.csv, l1_contrasts.csv. Aggregates only (PhysioNet DUA).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
REG = {'q 4-12': [4, 8, 12], 'q 64-256': [64, 128, 256]}
rng = np.random.RandomState(11)
L = []


def signflip(d):
    d = np.asarray(d, float)
    m = len(d)
    if m < 2 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    hits = 0
    for st in range(0, 2 ** m, 2 ** 17):
        idx = np.arange(st, min(st + 2 ** 17, 2 ** m))
        s = (((idx[:, None] >> np.arange(m)) & 1) * 2 - 1).astype(np.int8)
        hits += int((np.abs((s * d).mean(axis=1)) >= obs - 1e-15).sum())
    return hits / 2 ** m


def ci90(d):
    d = np.asarray(d, float)
    b = d[rng.randint(0, len(d), size=(5000, len(d)))].mean(axis=1)
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def load(pattern):
    fs = sorted(glob.glob(os.path.join(HERE, pattern)))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if 'label' in d.columns:
        d['label'] = d.label.astype(str)
    return d


def seed_diff(df, a, b, model, qs, metric='auc'):
    """per-seed mean over the q cells of method a minus method b"""
    g = df[(df.model == model) & df.q.isin(qs)]
    piv = g.pivot_table(index=['q', 'seed'], columns='method', values=metric, aggfunc='mean')
    if a not in piv or b not in piv:
        return pd.Series(dtype=float)
    return (piv[a] - piv[b]).dropna().groupby('seed').mean()


def stat_row(d):
    lo, hi = ci90(d.values)
    return dict(n_seeds=len(d), mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=signflip(d.values))


# ===================================================================================================== N1
N = load('parts_neg/res_*.csv')
if N is not None and len(N):
    N = N[N.planted == 'shuffle']
    nruns = N.groupby(['model', 'q', 'seed']).ngroups
    L += ['# N1: negative control (labels permuted)', '', f'{nruns} runs (model x q x seed), {N.method.nunique()} methods, mean share of positives in the test sets {N.test_pos.mean() / N.n_test.mean():.3f}.', '']
    # 1. mean test AUC per method, clustered standard errors
    cl = N.groupby(['method', 'model', 'seed']).auc.mean().reset_index()
    rows = []
    for m, g in cl.groupby('method'):
        v = g.auc.values
        se = v.std(ddof=1) / np.sqrt(len(v))
        rows.append(dict(method=m, n_clusters=len(v), mean_auc=float(v.mean()), se=float(se), z=float((v.mean() - 0.5) / se)))
    A = pd.DataFrame(rows).sort_values('z', ascending=False)
    A.to_csv(os.path.join(HERE, 'neg_methods.csv'), index=False)
    zmax = A.z.max()
    L += ['## Mean test AUC of every method over the runs (clusters: encoder x seed); chance is 0.5', '',
          f'{len(A)} methods; mean of the method means {A.mean_auc.mean():.4f}; range {A.mean_auc.min():.4f} to {A.mean_auc.max():.4f}; largest z {zmax:.2f} ({A.iloc[0].method}); methods with z above 4: {int((A.z > 4).sum())}; with z above 3: {int((A.z > 3).sum())}.', '',
          A.head(12).round(4).to_string(index=False), '']
    print(L[-3])
    # 2. selection optimism
    opt = N[N.cv_auc.notna() & N.method.isin(['fid_cv', 'pqk_cv', 'rbf_cv', 'fid_rule', 'pqk_rule', 'rbf_scale', 'HB_cv_select', 'C7t_cv_select', 'C7_cv_select', 'H7_cv_select', 'HB_alignf', 'HB_cka_select'])]
    o = opt.assign(gap=opt.cv_auc - opt.auc).groupby('method').agg(cv_auc=('cv_auc', 'mean'), test_auc=('auc', 'mean'), optimism=('gap', 'mean')).round(4)
    o.reset_index().to_csv(os.path.join(HERE, 'neg_optimism.csv'), index=False)
    L += ['## Selection optimism: cross-validated AUC of the selected candidate on the training rows against its test AUC (labels carry no signal; test AUC must be at chance)', '', o.to_string(), '']
    # 3. null calibration of the B contrasts
    bc = pd.read_csv(os.path.join(HERE, 'b_contrasts.csv'))
    pairs = sorted(set(zip(bc[(bc.metric == 'auc') & (bc.regime == 'q 4-12')].a, bc[(bc.metric == 'auc') & (bc.regime == 'q 4-12')].b)))
    rows = []
    for a, b in pairs:
        for reg, qs in REG.items():
            for mdl in MODELS:
                d = seed_diff(N, a, b, mdl, qs)
                if len(d) >= 10:
                    rows.append(dict(a=a, b=b, regime=reg, model=mdl, **stat_row(d)))
    T = pd.DataFrame(rows)
    T['p_holm'] = holm(T.p.values)
    T['covers0'] = (T.lo90 <= 0) & (T.hi90 >= 0)
    T.to_csv(os.path.join(HERE, 'neg_contrasts.csv'), index=False)
    fp = float((T.p < 0.05).mean())
    cover = float(((T.lo90 <= 0) & (T.hi90 >= 0)).mean())
    L += ['## Null calibration of the AUC contrasts of the B table (labels permuted)', '',
          f'{len(T)} contrasts ({len(pairs)} pairs x 2 regimes x 2 encoders, those with at least 10 seeds); unadjusted p below 0.05: {int((T.p < 0.05).sum())} ({100 * fp:.1f} percent; nominal 5); below 0.01: {int((T.p < 0.01).sum())}; Holm below 0.05: {int((T.p_holm < 0.05).sum())}; 90 percent intervals containing 0: {100 * cover:.1f} percent.', '',
          'Deciles of the unadjusted p (uniform under the null): ' + ', '.join(f'{x:.2f}' for x in np.percentile(T.p, np.arange(10, 100, 10))), '']
    print(L[-3])
    # 4. tuned against untuned counterpart
    tu = [('fid_cv', 'fid_rule'), ('pqk_cv', 'pqk_rule'), ('rbf_cv', 'rbf_scale'), ('HB_cv_select', 'H7_cv_select'), ('C7t_cv_select', 'C7_cv_select')]
    rows = []
    for a, b in tu:
        for reg, qs in REG.items():
            for mdl in MODELS:
                d = seed_diff(N, a, b, mdl, qs)
                if len(d) >= 10:
                    rows.append(dict(a=a, b=b, regime=reg, model=mdl, **stat_row(d)))
    U = pd.DataFrame(rows)
    U['p_holm'] = holm(U.p.values)
    U.to_csv(os.path.join(HERE, 'neg_tuned.csv'), index=False)
    L += ['## Tuned minus untuned counterpart (Holm over these contrasts)', '', U.round(4).to_string(index=False), '']
    leak_a = bool((A.z > 4).any())
    leak_b = bool(((U.mean_delta > 0) & (U.p_holm < 0.05)).any())
    leak_c = bool(fp > 0.12 or (T.p_holm < 0.05).any())
    verdict = ('LEAKAGE OR MISCALIBRATION REPORTED (' + ', '.join(n for n, f in (('a: a method above 4 clustered standard errors', leak_a), ('b: tuned over untuned with Holm below 0.05', leak_b), ('c: more than 12 percent of contrasts at p < 0.05 or a Holm rejection', leak_c)) if f) + ')'
               if (leak_a or leak_b or leak_c) else 'no leakage detected and the p-values are calibrated at this resolution (no method above 4 clustered standard errors, no tuned method significantly above its untuned counterpart, at most 12 percent of contrasts at p < 0.05 and none with Holm below 0.05)')
    L += ['## Decision rule of RUNBOOK.md row N1, applied mechanically', '', f'Verdict: **{verdict}**.', '']
    print(L[-2])
else:
    print('no parts_neg results yet')

# ===================================================================================================== P1
P = load('parts_p1/res_*.csv')
if P is not None and len(P):
    rows = []
    pairs = [('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('pqk_rule', 'rbf_scale'), ('fid_rule', 'rbf_scale'), ('HB_cv_select', 'C7t_cv_select'), ('HB_alignf', 'C7t_alignf')]
    for (pl, fl), g in P.groupby(['planted', 'flip']):
        for mdl in MODELS:
            for a, b in pairs:
                d = seed_diff(g, a, b, mdl, REG['q 64-256'])
                if len(d) >= 5:
                    rows.append(dict(planted=pl, flip=fl, a=a, b=b, model=mdl, **stat_row(d)))
    Q = pd.DataFrame(rows)
    Q.to_csv(os.path.join(HERE, 'p1_contrasts.csv'), index=False)
    ceil = P[(P.method == 'rbf_cv')].groupby(['planted', 'flip', 'model']).auc.mean().round(4)
    ceil.reset_index().to_csv(os.path.join(HERE, 'p1_ceiling.csv'), index=False)
    L += ['# P1: planted-signal control at 64 to 256 qubits (pooled over q = 64, 128, 256; 10 seeds)', '', 'Tuned RBF test AUC (ceiling) by planted kernel, flip and encoder:', '', ceil.to_string(), '',
          Q.round(4).to_string(index=False), '']
    key = Q[(Q.planted == 'pqk') & (Q.flip == 0.0) & (Q.a == 'pqk_cv') & (Q.b == 'rbf_cv')]
    ctl = Q[(Q.planted == 'rbf') & (Q.flip == 0.0) & (Q.a == 'pqk_cv') & (Q.b == 'rbf_cv')]
    if len(key) == 2 and len(ctl) == 2:
        det = bool((key.lo90 > 0).all())
        okc = bool((ctl.mean_delta.abs() <= 0.002).all())
        vp = ('the pipeline detects the planted advantage at 64 to 256 qubits' if (det and okc) else ('the planted advantage is not detected at 64 to 256 qubits, so the control cannot calibrate this regime' if not det else 'the planted advantage is detected, but the RBF-planted control is off by more than 0.002'))
        L += ['## Reading of RUNBOOK.md row P1, applied mechanically', '',
              f'Verdict: **{vp}**. Projected-kernel labels, 0 percent noise, `pqk_cv` minus `rbf_cv` (MedSigLIP, RAD-DINO): {key.sort_values("model").mean_delta.round(4).tolist()}, lower limits {key.sort_values("model").lo90.round(4).tolist()}; detected: {det}. '
              f'RBF-planted control `pqk_cv` minus `rbf_cv`: {ctl.sort_values("model").mean_delta.round(4).tolist()}; within +-0.002: {okc}. '
              f'Planted advantage against the real-data upper ends at 64 to 256 qubits (up to +0.0034): {"the planted advantage is at most +0.0034, so advantages of that size are not excluded" if det and key.mean_delta.max() <= 0.0034 else ("the planted advantage is larger than +0.0034, so the exclusion statement is restated" if det else "not detected, so the control cannot calibrate this regime")}.', '']
        print(L[-2])
else:
    print('no parts_p1 results yet')

# ===================================================================================================== E2
X = load('parts_ent_ext/res_*.csv')
O = load('parts_ent/res_*.csv')
if X is not None and O is not None and len(X):
    X = X.copy()
    dj = X.detail.map(json.loads)
    X['changed'] = [d['changed'] for d in dj]
    X['auc_orig'] = [d['auc_orig'] for d in dj]
    X['new_beta'] = [d['new_beta'] for d in dj]
    X['circuit'] = X.method.str.replace('pqk_', '', regex=False).str.replace('_cvgrid_ext', '', regex=False)
    rows = []
    for c in ('zz2', 'hwe2', 'hwe3'):
        ext = X[X.circuit == c]
        for mdl in MODELS:
            e = ext[ext.model == mdl].set_index(['q', 'seed'])
            ref = O[(O.model == mdl)].pivot_table(index=['q', 'seed'], columns='method', values='auc')
            j = pd.concat([e.auc.rename('ext'), e.auc_orig.rename('orig'), ref['rbf_cv'].rename('rbf'), ref[f'fid_{c}_cv'].rename('fid')], axis=1, join='inner').dropna()
            for a, b in (('ext', 'rbf'), ('orig', 'rbf'), ('ext', 'orig'), ('ext', 'fid')):
                d = (j[a] - j[b]).groupby('seed').mean()
                if len(d) >= 10:
                    rows.append(dict(circuit=c, model=mdl, a=a, b=b, **stat_row(d)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, 'e2_contrasts.csv'), index=False)
    sh = X.groupby(['circuit', 'model']).agg(runs=('seed', 'size'), changed=('changed', 'mean')).round(2)
    sh.reset_index().to_csv(os.path.join(HERE, 'e2_changed.csv'), index=False)
    L += ['# E2: wider angle-scale grid for the projected kernels of the entangling circuits (pooled over q = 64, 128, 256; seeds as available)', '',
          'a = extended grid (`ext`), `orig` = original grid (stored), `rbf` = tuned RBF, `fid` = tuned fidelity kernel of the same circuit. Share of (q, seed) cells whose pick changed:', '', sh.to_string(), '', R.round(4).to_string(index=False), '']
    imp = R[(R.a == 'ext') & (R.b == 'rbf')].set_index(['circuit', 'model']).mean_delta - R[(R.a == 'orig') & (R.b == 'rbf')].set_index(['circuit', 'model']).mean_delta
    zz_ext = R[(R.circuit == 'zz2') & (R.a == 'ext') & (R.b == 'rbf')]
    rule_a = bool((imp > 0.005).any())
    rule_b = bool(len(zz_ext) and (zz_ext.mean_delta > -0.005).all())
    verdict = ('statements rewritten with the extended values (' + ', '.join(n for n, f in (('a: a circuit improved by more than 0.005 AUC over the original grid', rule_a), ('b: the ZZ-type projected kernel is within 0.005 of the tuned RBF', rule_b)) if f) + ')'
               if (rule_a or rule_b) else 'the lower-bound caveat is replaced by the measured extension (no circuit improved by more than 0.005 AUC and the ZZ-type projected kernel stays more than 0.005 below the tuned RBF)')
    L += ['## Decision rule of RUNBOOK.md row E2, applied mechanically', '',
          f'Improvement of the extended grid over the original, `ext` minus `rbf` against `orig` minus `rbf`, by circuit and encoder: {imp.round(4).to_dict()}. Verdict: **{verdict}**.', '']
    print(L[-2])
else:
    print('no parts_ent_ext results yet')

# ===================================================================================================== L1
F = load('parts_fixleak/res_*.csv')
if F is not None and len(F):
    B0 = load('parts_b/res_*.csv')
    B0 = B0[(B0.label == 'insurance') & (B0.planted == 'none') & (B0.ntrain >= 1800) & (B0.draw == 0)]
    key = ['model', 'q', 'seed', 'method']
    j = F[key + ['auc']].merge(B0[key + ['auc']], on=key, suffixes=('_fix', '_b'))
    main = ['fid_cv', 'pqk_cv', 'rbf_cv', 'HB_alignf', 'HB_cka_select', 'C7t_alignf', 'C7t_cka_select', 'bar_cvsel']
    jm = j[j.method.isin(main)].assign(d=lambda x: x.auc_fix - x.auc_b)
    cell = jm.groupby(['model', 'q', 'method']).agg(seeds=('seed', 'nunique'), mean_change=('d', 'mean')).reset_index()
    cell['abs_change'] = cell.mean_change.abs()
    cell.to_csv(os.path.join(HERE, 'l1_methods.csv'), index=False)
    wide = jm.pivot_table(index=['model', 'q', 'seed'], columns='method', values=['auc_fix', 'auc_b'])
    rows = []
    for (a, b) in (('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('HB_alignf', 'C7t_alignf')):
        for (mdl, q), g in wide.groupby(level=['model', 'q']):
            if len(g) < 5:
                continue
            dfix = (g[('auc_fix', a)] - g[('auc_fix', b)]).mean()
            db = (g[('auc_b', a)] - g[('auc_b', b)]).mean()
            rows.append(dict(contrast=f'{a} minus {b}', model=mdl, q=q, seeds=len(g), stored=float(db), train_only_minmax=float(dfix), change=float(dfix - db)))
    C = pd.DataFrame(rows)
    C['abs_change'] = C.change.abs() if len(C) else []
    C.to_csv(os.path.join(HERE, 'l1_contrasts.csv'), index=False)
    ok_m = bool(cell.mean_change.abs().max() <= 0.003)
    ok_c = bool(C.change.abs().max() <= 0.002) if len(C) else False
    L += ['# L1: MinMax step fitted on the training rows only (instead of train plus test features)', '',
          f'{j.groupby(["model", "q", "seed"]).ngroups} runs in common with parts_b; largest change in the mean test AUC of a main method in a cell {cell.mean_change.abs().max():.4f}; largest change in a contrast {C.change.abs().max() if len(C) else float("nan"):.4f}.', '',
          cell.round(4).to_string(index=False), '', C.round(4).to_string(index=False), '',
          '## Rule of RUNBOOK.md row L1, applied mechanically', '',
          f'Verdict: **the transductive MinMax step is {"immaterial" if (ok_m and ok_c) else "not immaterial"}** (each method changes by at most 0.003 AUC: {ok_m}; each contrast by at most 0.002: {ok_c}).', '']
    print(L[-2])
else:
    print('no parts_fixleak results yet')

open(os.path.join(HERE, 'neg_summary.md'), 'w').write('\n'.join(L))
print('wrote neg_summary.md')
