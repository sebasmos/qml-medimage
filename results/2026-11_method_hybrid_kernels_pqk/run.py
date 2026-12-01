#!/usr/bin/env python
"""
run.py -- results/2026-11_method_hybrid_kernels_pqk (issue #60). Design: README.md (committed first).

  compute    python run.py compute --model medsiglip-448-v2 --q 4 --seeds 0-9 [--out parts]
  aggregate  python run.py aggregate
Aggregates only are written (no per-patient values; PhysioNet DUA).
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, stats, svm  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12]

_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

QUANTUM8 = ['bsp_b1', 'bsp_b0.25', 'bsp_r2', 'bsp_r3', 'zz_r1_b0.5', 'zz_r2_b0.5', 'hwe_r2_b1', 'hwe_r2_b0.5']
RBF3 = {'rbf_g0.25': 0.25, 'rbf_g1': 1.0, 'rbf_g4': 4.0}
RBF_EXTRA = {'rbf_g1/16': 1 / 16, 'rbf_g1/2': 0.5, 'rbf_g2': 2.0, 'rbf_g16': 16.0}
PQK_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]
RULES = ['avg', 'cka_select', 'cka_weight', 'cv_select']
CLASSICAL_METHODS = ['linear', 'rbf_scale', 'rbf_cv'] + [f'C_{r}' for r in RULES]
LAMBDA_REL = 1e-2
GEOM_MAX_N = 3500


# ----------------------------------------------------------------------------- kernels
def scale_pair(Ktr, Kte):
    s = float(np.mean(np.diag(Ktr)))
    return Ktr / s, Kte / s


def classical_kernels(Ftr, Fte):
    from sklearn.metrics.pairwise import laplacian_kernel
    g = kernels.gamma_scale(Ftr)
    out = {}
    for name, m in {**RBF3, **RBF_EXTRA}.items():
        out[name] = kernels.rbf_kernels(Ftr, Fte, m * g)
    out['linear'] = kernels.linear_kernels(Ftr, Fte)
    for d in (2, 3):
        out[f'poly{d}'] = ((Ftr @ Ftr.T / Ftr.shape[1] + 1.0) ** d, (Fte @ Ftr.T / Ftr.shape[1] + 1.0) ** d)
    out['laplacian'] = (laplacian_kernel(Ftr, gamma=g), laplacian_kernel(Fte, Ftr, gamma=g))
    return {k: scale_pair(*v) for k, v in out.items()}


def quantum_basis(Ftr, Fte):
    out = {}
    for name in QUANTUM8:
        K_tr, K_te, _ = kernels.featuremap_kernels(kernels.variant_by_name(name), Ftr, Fte)
        out[name] = scale_pair(K_tr, K_te)
    return out


def bloch_features(variant_name, Ftr, Fte):
    """X, Y, Z expectations per qubit (S, 3n) of a feature-map family on beta * F."""
    name, family, prm = kernels.variant_by_name(variant_name)
    n = Ftr.shape[1]
    sim = kernels.Sim(n)
    R = []
    for F in (Ftr, Fte):
        psi = kernels.statevectors(sim, prm['beta'] * F, family, prm['reps'])
        R.append(np.concatenate([sim.bloch(psi[a:a + kernels.ROWS]) for a in range(0, len(psi), kernels.ROWS)]))
    return R[0], R[1]


def pqk_from_bloch(Rtr, Rte, mult):
    from sklearn.metrics.pairwise import euclidean_distances
    D_tr = 0.5 * euclidean_distances(Rtr, squared=True)
    med = float(np.median(D_tr[~np.eye(len(D_tr), dtype=bool)]))
    gamma = mult / med
    K_tr = np.exp(-gamma * D_tr)
    K_te = np.exp(-gamma * 0.5 * euclidean_distances(Rte, Rtr, squared=True))
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, K_te, gamma


# ----------------------------------------------------------------------------- selection
def cka(K, y_pm):
    Kc = geometry.centre(K)
    Y = np.outer(y_pm, y_pm)
    Yc = Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean()
    return float((Kc * Yc).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Yc) + 1e-300))


def cv_f1(Ktr, ytr, folds):
    f = []
    for tr, va in folds:
        r = svm.fit_svc(Ktr[np.ix_(tr, tr)], ytr[tr], Ktr[np.ix_(va, tr)], ytr[va], balanced=True)
        f.append(r['f1'])
    return float(np.mean(f))


def combine(kset, rule, ytr, y_pm, folds, cache):
    """kset: {name: (Ktr, Kte)}; returns (Ktr, Kte, detail) using the training split only."""
    names = list(kset)
    if rule == 'avg':
        w = {n: 1.0 / len(names) for n in names}
    elif rule == 'cka_select':
        sc = {n: cache['cka'][n] for n in names}
        best = max(sc, key=sc.get)
        w = {n: float(n == best) for n in names}
    elif rule == 'cka_weight':
        sc = {n: max(cache['cka'][n], 0.0) for n in names}
        tot = sum(sc.values())
        w = {n: sc[n] / tot for n in names} if tot > 0 else {n: 1.0 / len(names) for n in names}
    elif rule == 'cv_select':
        sc = {n: cache['cv'][n] for n in names}
        best = max(sc, key=sc.get)
        w = {n: float(n == best) for n in names}
    else:
        raise ValueError(rule)
    Ktr = sum(w[n] * kset[n][0] for n in names if w[n] > 0)
    Kte = sum(w[n] * kset[n][1] for n in names if w[n] > 0)
    return Ktr, Kte, {n: round(v, 4) for n, v in w.items() if v > 0}


# ----------------------------------------------------------------------------- one cell
def run_cell(model, q, seeds, out_dir):
    from sklearn.model_selection import StratifiedKFold
    rows, geo = [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        y_pm = np.where(ytr == 1, 1.0, -1.0)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte),
                  'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum())}

        def emit(method, Ktr, Kte, detail=None, family=''):
            r = svm.fit_svc(Ktr, ytr, Kte, yte, balanced=True)
            rows.append({**common, 'method': method, 'family': family, **r,
                         'detail': json.dumps(detail) if detail else ''})
            return r

        KC = classical_kernels(Ftr, Fte)
        KQ = quantum_basis(Ftr, Fte)
        cache = {'cka': {}, 'cv': {}}
        for n, (a, b) in {**KC, **KQ}.items():
            cache['cka'][n] = cka(a, y_pm)
            cache['cv'][n] = cv_f1(a, ytr, folds)

        # singles
        emit('bsp_b1', *KQ['bsp_b1'], family='single')
        emit('rbf_scale', *KC['rbf_g1'], family='single')
        emit('linear', *KC['linear'], family='single')
        rbf_all = {n: KC[n] for n in list(RBF3) + list(RBF_EXTRA)}
        Ktr, Kte, det = combine(rbf_all, 'cv_select', ytr, y_pm, folds, cache)
        emit('rbf_cv', Ktr, Kte, det, 'single')
        for n in QUANTUM8:
            emit(f'single_{n}', *KQ[n], family='quantum_single')

        # sets
        sets = {'Q8': {n: KQ[n] for n in QUANTUM8},
                'H': {**{n: KQ[n] for n in QUANTUM8}, **{n: KC[n] for n in RBF3}},
                'C': {n: KC[n] for n in list(RBF3) + ['linear', 'poly2', 'poly3', 'laplacian'] + list(RBF_EXTRA)}}
        assert len(sets['C']) == 11 and len(sets['H']) == 11
        for sname, kset in sets.items():
            for rule in RULES:
                Ktr, Kte, det = combine(kset, rule, ytr, y_pm, folds, cache)
                emit(f'{sname}_{rule}', Ktr, Kte, det, 'set')

        # projected quantum kernels
        bl = {v: bloch_features(v, Ftr, Fte) for v in ['bsp_b1', 'zz_r1_b0.5', 'hwe_r2_b1']}
        Ktr, Kte, gam = pqk_from_bloch(*bl['bsp_b1'], 1.0)
        emit('pqk_bsp_med', Ktr, Kte, {'gamma': gam}, 'pqk')
        K_pqk_med = Ktr
        for tag, v in [('pqk_bsp_cv', 'bsp_b1'), ('pqk_zz_cv', 'zz_r1_b0.5'), ('pqk_hwe_cv', 'hwe_r2_b1')]:
            best = None
            for m in PQK_MULTS:
                Ktr, Kte, gam = pqk_from_bloch(*bl[v], m)
                sc = cv_f1(Ktr, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, m, Ktr, Kte, gam)
            emit(tag, best[2], best[3], {'mult': best[1], 'gamma': best[4], 'cv_f1': best[0]}, 'pqk')

        # geometry of the median-gamma PQK against the RBF, training rows only
        if len(ytr) <= GEOM_MAX_N:
            lam = LAMBDA_REL * len(ytr)
            wR, VR = geometry.eigh_trace_normalised(KC['rbf_g1'][0])
            for nm, K in [('pqk_bsp_med', K_pqk_med), ('bsp_b1', KQ['bsp_b1'][0])]:
                wK, VK = geometry.eigh_trace_normalised(K)
                geo.append({**common, 'kernel': nm,
                            'g_rbf_to_k': geometry.geometric_difference(wR, VR, wK, VK, lam),
                            'g_k_to_rbf': geometry.geometric_difference(wK, VK, wR, VR, lam),
                            'eff_rank': geometry.eff_rank(K), 'cka': cka(K, y_pm)})
        r = {x['method']: x['f1'] for x in rows if x['seed'] == seed and x['q'] == q}
        keys = ['bsp_b1', 'rbf_scale', 'rbf_cv', 'C_cka_select', 'H_cka_select', 'H_avg', 'Q8_cka_select', 'pqk_bsp_med', 'pqk_bsp_cv']
        print(f'{model} q={q} seed={seed} ntr={len(ytr)} | ' + ' '.join(f'{k}={r[k]:.3f}' for k in keys) +
              f' | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_q{q}_s{seeds[0]}-{seeds[-1]}'
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'res_{tag}.csv'), index=False)
    pd.DataFrame(geo).to_csv(os.path.join(out_dir, f'geo_{tag}.csv'), index=False)
    print('wrote parts', flush=True)


# ----------------------------------------------------------------------------- aggregate
def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def md_table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def aggregate(parts_dir, out_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'res_*.csv')))], ignore_index=True)
    geo_files = sorted(glob.glob(os.path.join(parts_dir, 'geo_*.csv')))
    geo = pd.concat([pd.read_csv(f) for f in geo_files if os.path.getsize(f) > 5], ignore_index=True) if geo_files else pd.DataFrame()
    res.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)
    rng = np.random.RandomState(stats.BOOTSTRAP_SEED)
    comp = []
    for (model, q), g in res.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1').sort_index()
        means = piv.mean()
        bar = max(CLASSICAL_METHODS, key=lambda m: means[m])
        new = [m for m in piv.columns if m.startswith(('Q8_', 'H_', 'pqk_'))]
        for m in new:
            contrasts = [('bar', bar)]
            if m.startswith(('Q8_', 'H_')):
                contrasts.append(('same rule on C', 'C_' + m.split('_', 1)[1]))
            contrasts.append(('bsp_b1', 'bsp_b1'))
            for label, b in contrasts:
                s = stats.paired_summary(piv[m].values, piv[b].values, rng=rng)
                comp.append({'model': model, 'q': q, 'method': m, 'vs': label, 'vs_method': b,
                             'mean_method': float(means[m]), 'mean_vs': float(means[b]), **s})
    comp = pd.DataFrame(comp)
    pcol = 'p_signflip_two_sided'   # the test named in README.md (paired sign-flip over seeds, two-sided)
    for lab in comp['vs'].unique():
        idx = comp['vs'] == lab
        comp.loc[idx, 'p_holm'] = holm(comp.loc[idx, pcol].values)
    comp.to_csv(os.path.join(out_dir, 'comparison.csv'), index=False)

    L = ['# Hybrid kernel sets and projected quantum kernels (issue #60)', '',
         'Mean minority-class F1 over 10 seeds; bar = best classical method by mean F1 per cell. Contrasts: paired, sign-flip p, Holm within each contrast type.', '']
    for (model, q), g in res.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1')
        means = piv.mean().sort_values(ascending=False)
        bar = max(CLASSICAL_METHODS, key=lambda m: means[m])
        L += [f'## {model}, q = {q} (bar: {bar}, {means[bar]:.3f})', '']
        rows = []
        for m in means.index:
            c = comp[(comp.model == model) & (comp.q == q) & (comp.method == m) & (comp.vs == 'bar')]
            d = f"{c['delta_mean'].iloc[0]:+.3f}" if len(c) else ''
            p = f"{c['p_holm'].iloc[0]:.3f}" if len(c) else ''
            rows.append([m, f'{means[m]:.3f}', d, p])
        L += [md_table(['method', 'mean F1', 'delta vs bar', 'Holm p'], rows), '']
    if len(geo):
        gm = geo.groupby(['model', 'q', 'kernel'])[['g_rbf_to_k', 'g_k_to_rbf', 'eff_rank', 'cka']].mean().round(3).reset_index()
        L += ['## Geometry against the RBF (training rows)', '',
              md_table(list(gm.columns), [[str(x) for x in r] for r in gm.values.tolist()]), '']
    sel = res[res.method.str.contains('cka_select|cv_select')].copy()
    sel['kernel'] = sel['detail'].apply(lambda s: next(iter(json.loads(s))) if s else '')
    freq = sel.groupby(['method', 'kernel']).size().reset_index(name='n').sort_values(['method', 'n'], ascending=[True, False])
    L += ['## Which kernel the selection rules pick (count over all cells and seeds)', '',
          md_table(['method', 'kernel', 'n'], [[str(x) for x in r] for r in freq.values.tolist()]), '']
    open(os.path.join(out_dir, 'summary.md'), 'w').write('\n'.join(L))
    print('wrote all_results.csv, comparison.csv, summary.md', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--model', default='medsiglip-448-v2')
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    if a.cmd == 'compute':
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out)
    else:
        aggregate(a.out, HERE)
