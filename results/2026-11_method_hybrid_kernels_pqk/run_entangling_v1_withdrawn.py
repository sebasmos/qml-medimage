#!/usr/bin/env python
# WITHDRAWN (versions 1 and 2, 2 Nov 2026): this driver rounds the Gram to 8 decimals and uses the median power K ** t, which is not positive semi-definite; no result of it is used. Kept for the record; the driver in use is run_entangling.py (version 3). See the errata of README.md.
"""
run_entangling.py -- follow-up C4 of issue #60: entangling feature maps (ZZ, hardware-efficient) at q = 64, 128, 256 on GPUs.
Fidelity and projected kernels from a batched matrix-product-state simulation (mps_general.py, checked against the exact simulator),
evaluated like stage 2 (same split, balanced SVC C=1, same classical bar and kernel sets).

  compute    python run_entangling.py compute --model rad-dino --q 128 --seeds 0 --out parts_ent [--gpu]
  aggregate  python run_entangling.py aggregate
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402  (stage 1 helpers: scale_pair, cka, cv_f1, combine, pqk_from_bloch, holm, md_table, classical_kernels)
import mps_general as M  # noqa: E402
from qml_exact import data, geometry, stats, svm  # noqa: E402

# (name, circuit, reps, chi, scaling): scaling 'b0.5' / 'b1' = fixed factor on the angles, 'rule' = 1 / sqrt(q / 16)
COMBOS = [('zz2_b0.5', 'zz', 2, 4, 0.5), ('zz2_rule', 'zz', 2, 4, 'rule'), ('hwe2_b1', 'hwe', 2, 4, 1.0), ('hwe2_rule', 'hwe', 2, 4, 'rule'),
          ('hwe3_b1', 'hwe', 3, 8, 1.0), ('hwe3_rule', 'hwe', 3, 8, 'rule')]
RULES2 = ['avg', 'cka_select', 'cv_select']
C9 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'linear', 'poly2', 'laplacian']
RBF7 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'rbf_g16']
CLASSICAL2 = ['linear', 'rbf_scale', 'rbf_cv'] + [f'C9_{r}' for r in RULES2]


def off_stats(K):
    o = K[~np.eye(len(K), dtype=bool)]
    return {'off_mean': float(o.mean()), 'off_std': float(o.std()), 'frac_below_1e-3': float((o < 1e-3).mean())}


def kernels_for(A_tr, A_te, circ, reps, chi, use_gpu, rb, cb):
    T_tr, d1 = M.build(A_tr, circ, reps, chi, use_gpu)
    T_te, d2 = M.build(A_te, circ, reps, chi, use_gpu)
    K_tr = M.fidelity_gram(T_tr, T_tr, rb, cb, symmetric=True)
    K_te = M.fidelity_gram(T_te, T_tr, rb, cb)
    B_tr, B_te = M.bloch(T_tr), M.bloch(T_te)
    out = [K_tr, K_te, B_tr, B_te]
    if use_gpu:
        out = [x.get() for x in out]
    K_tr, K_te, B_tr, B_te = out
    K_tr, K_te = np.round(K_tr, 8), np.round(K_te, 8)
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, K_te, B_tr, B_te, max(d1, d2)


def run_cell(model, q, seeds, out_dir, use_gpu, rb, cb):
    from sklearn.model_selection import StratifiedKFold
    rows, geo = [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        y_pm = np.where(ytr == 1, 1.0, -1.0)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum())}

        def emit(method, Ktr, Kte, detail=None, family=''):
            r = svm.fit_svc(Ktr, ytr, Kte, yte, balanced=True)
            rows.append({**common, 'method': method, 'family': family, **r, 'detail': json.dumps(detail) if detail else ''})

        KC = {k: v for k, v in s1.classical_kernels(Ftr, Fte).items() if k in set(C9) | set(RBF7)}
        KQ = {}
        disc_all = {}
        for name, circ, reps, chi, scl in COMBOS:
            beta = 1.0 / np.sqrt(q / 16.0) if scl == 'rule' else float(scl)
            tt = time.time()
            K_tr, K_te, B_tr, B_te, disc = kernels_for(beta * Ftr, beta * Fte, circ, reps, chi, use_gpu, rb, cb)
            disc_all[name] = disc
            KQ['fid_' + name] = s1.scale_pair(K_tr, K_te)
            Ptr, Pte, gam = s1.pqk_from_bloch(B_tr, B_te, 1.0)
            KQ['pqk_' + name] = s1.scale_pair(Ptr, Pte)
            emit('fid_' + name, *KQ['fid_' + name], detail={'discarded_weight': disc}, family='fidelity')
            emit('pqk_' + name + '_med', Ptr, Pte, {'gamma': gam}, 'pqk')
            best = None
            for m in s1.PQK_MULTS:
                a_, b_, g_ = s1.pqk_from_bloch(B_tr, B_te, m)
                sc = s1.cv_f1(a_, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, m, a_, b_, g_)
            emit('pqk_' + name + '_cv', best[2], best[3], {'mult': best[1], 'gamma': best[4], 'cv_f1': best[0]}, 'pqk')
            print(f'   {model} q={q} seed={seed} {name}: {time.time() - tt:.0f}s (discarded weight {disc:.1e})', flush=True)
        cache = {'cka': {}, 'cv': {}}
        for n_, (a, b) in {**KC, **KQ}.items():
            cache['cka'][n_] = s1.cka(a, y_pm)
            cache['cv'][n_] = s1.cv_f1(a, ytr, folds)
        emit('rbf_scale', *KC['rbf_g1'], family='single')
        emit('linear', *KC['linear'], family='single')
        Ktr, Kte, det = s1.combine({n_: KC[n_] for n_ in RBF7}, 'cv_select', ytr, y_pm, folds, cache)
        emit('rbf_cv', Ktr, Kte, det, 'single')
        sets = {'HE': {**{n_: KQ[n_] for n_ in ['fid_zz2_rule', 'fid_hwe2_rule', 'fid_hwe3_rule', 'pqk_zz2_rule', 'pqk_hwe2_rule', 'pqk_hwe3_rule']}, **{n_: KC[n_] for n_ in ['rbf_g0.25', 'rbf_g1', 'rbf_g4']}},
                'C9': {n_: KC[n_] for n_ in C9}}
        assert len(sets['HE']) == 9 and len(sets['C9']) == 9
        for sname, kset in sets.items():
            for rule in RULES2:
                Ktr, Kte, det = s1.combine(kset, rule, ytr, y_pm, folds, cache)
                emit(f'{sname}_{rule}', Ktr, Kte, det, 'set')
        lam = s1.LAMBDA_REL * len(ytr)
        wR, VR = geometry.eigh_trace_normalised(KC['rbf_g1'][0])
        for nm in [k for k in KQ] + ['rbf_g1']:
            K = (KQ[nm] if nm in KQ else KC[nm])[0]
            r = {**common, 'kernel': nm, **off_stats(K), 'eff_rank': geometry.eff_rank(K), 'cka': s1.cka(K, y_pm)}
            if nm != 'rbf_g1':
                wK, VK = geometry.eigh_trace_normalised(K)
                r['g_rbf_to_k'] = geometry.geometric_difference(wR, VR, wK, VK, lam)
                r['g_k_to_rbf'] = geometry.geometric_difference(wK, VK, wR, VR, lam)
            geo.append(r)
        res = {x['method']: x['f1'] for x in rows if x['seed'] == seed and x['q'] == q}
        keys = ['fid_zz2_rule', 'pqk_zz2_rule_med', 'fid_hwe3_rule', 'pqk_hwe3_rule_med', 'rbf_scale', 'rbf_cv', 'HE_avg', 'C9_avg']
        print(f'{model} q={q} seed={seed} | ' + ' '.join(f'{k}={res[k]:.3f}' for k in keys) + f' | {time.time() - t0:.0f}s', flush=True)
        os.makedirs(out_dir, exist_ok=True)
        tag = f'{model}_q{q}_s{seed}'
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'res_{tag}.csv'), index=False)
        pd.DataFrame(geo).to_csv(os.path.join(out_dir, f'geo_{tag}.csv'), index=False)
        rows, geo = [], []


def aggregate(parts_dir, out_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'res_*.csv')))], ignore_index=True)
    geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'geo_*.csv')))], ignore_index=True)
    res.to_csv(os.path.join(out_dir, 'ent_all_results.csv'), index=False)
    rng = np.random.RandomState(stats.BOOTSTRAP_SEED)
    comp = []
    for (model, q), g in res.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1').sort_index()
        means = piv.mean()
        bar = max(CLASSICAL2, key=lambda m: means[m])
        for m in [c for c in piv.columns if c.startswith(('fid_', 'pqk_', 'HE_'))]:
            contrasts = [('bar', bar)]
            if m.startswith('pqk_') and m.endswith('_cv'):
                contrasts.append(('own fidelity kernel', 'fid_' + m[4:-3]))
            if m.startswith('HE_'):
                contrasts.append(('same rule on C9', 'C9_' + m.split('_', 1)[1]))
            for label, b in contrasts:
                if b not in piv.columns or b == m:
                    continue
                s = stats.paired_summary(piv[m].values, piv[b].values, rng=rng)
                comp.append({'model': model, 'q': q, 'method': m, 'vs': label, 'vs_method': b, 'mean_method': float(means[m]), 'mean_vs': float(means[b]), 'bar_method': bar, **s})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, 'ent_comparison.csv'), index=False)
    L = ['# Entangling feature maps at q = 64, 128, 256 (issue #60, follow-up C4)', '',
         'Mean minority-class F1 over the seeds present; bar = best classical method per cell by mean F1. Fidelity and projected kernels of the ZZ (2 repetitions, linear) and hardware-efficient (2 and 3 repetitions, open CZ chain) maps by a batched matrix-product-state simulation (exact: discarded weight below 1e-20).', '']
    gm = geo.groupby(['model', 'q', 'kernel'])[['off_mean', 'off_std', 'frac_below_1e-3', 'eff_rank', 'cka', 'g_rbf_to_k', 'g_k_to_rbf']].mean().round(4).reset_index()
    L += ['## Concentration and geometry of the training Gram (mean over seeds)', '', s1.md_table(list(gm.columns), [[str(x) for x in r] for r in gm.values.tolist()]), '']
    for (model, q), g in res.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1')
        means = piv.mean().sort_values(ascending=False)
        bar = max(CLASSICAL2, key=lambda m: means[m])
        L += [f'## {model}, q = {q} ({piv.shape[0]} seeds; bar: {bar}, {means[bar]:.3f})', '']
        rows = []
        for m in means.index:
            c = comp[(comp.model == model) & (comp.q == q) & (comp.method == m) & (comp.vs == 'bar')]
            rows.append([m, f'{means[m]:.3f}', f"{c['delta_mean'].iloc[0]:+.3f}" if len(c) else ''])
        L += [s1.md_table(['method', 'mean F1', 'delta vs bar'], rows), '']
    open(os.path.join(out_dir, 'ent_summary.md'), 'w').write('\n'.join(L))
    print('wrote ent_all_results.csv, ent_comparison.csv, ent_summary.md')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=128)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--rb', type=int, default=256)
    ap.add_argument('--cb', type=int, default=256)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_ent'))
    a = ap.parse_args()
    if a.cmd == 'compute':
        sd = a.seeds.split('-')
        run_cell(a.model, a.q, list(range(int(sd[0]), int(sd[-1]) + 1)), a.out, a.gpu, a.rb, a.cb)
    else:
        aggregate(a.out, HERE)
