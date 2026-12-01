#!/usr/bin/env python
"""
run_entangling_tfi.py -- follow-up F1 of issue #60 (blind spot B07, RUNBOOK.md row F1): a third feature-map family, the Hamiltonian evolution of a transverse-field Ising chain with
data-dependent couplings (`tfi`, mps_fam.py), at q = 64, 128 and 256 qubits on GPUs, two circuit depths (`tfi2`: 2 repetitions, bond dimension 4; `tfi3`: 3 repetitions, bond dimension 8; both exact).
Same split and preprocessing (qml_exact.data.split_and_prepare), balanced SVC with C = 1, classical baselines (rbf_scale, linear, rbf_cv), tuning criterion (5-fold cross-validated AUC) and
helpers as follow-up C4 (run_entangling.py), which this file imports; the hybrid sets of C4 are not repeated.
Per circuit: the fidelity kernel and the projected kernel (one-qubit reduced states) at every angle scale of BETA_GRID (C4's grid plus three octaves, 1/256 to 1/1024, added from the start
because E2 found that the projected-kernel picks of C4 sat at the end of its grid); the fidelity kernel tuned over the angle scale (`fid_<c>_cv`); the projected kernel tuned over angle scale and
gamma multiplier (`pqk_<c>_cvgrid`); and at the original scale (beta = 1, `b1`) and at the bandwidth rule beta = 1 / sqrt(q / 16) (`rule`) the fidelity kernel, its exponential footing (`_exp`) and the median-gamma
projected kernel (`_med`).

  compute    python run_entangling_tfi.py compute --model rad-dino --q 128 --seeds 0 --gpu --out parts_fam
  aggregate  python run_entangling_tfi.py aggregate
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
import run as s1  # noqa: E402  (stage 1 helpers: scale_pair, cka, combine, pqk_from_bloch, md_table, classical_kernels)
import run_b as RB  # noqa: E402  (eval_full)
import run_entangling as RE  # noqa: E402  (cv_auc, exp_footing, raw_stats, off_stats, the exact sign-flip test, the bootstrap interval, Holm)
import mps_fam as F  # noqa: E402
import mps_general as M  # noqa: E402
from qml_exact import data, geometry  # noqa: E402

CIRCUITS = {'tfi2': ('tfi', 2, 4), 'tfi3': ('tfi', 3, 8)}                       # name: (circuit, repetitions, bond dimension)
BETA_GRID = [float(b) for b in RE.BETA_GRID if b != 'rule'] + [1 / 256, 1 / 512, 1 / 1024] + ['rule']   # angle scales 1 ... 1/1024 and the bandwidth rule
SMALLEST = 1 / 1024
GRID_MULTS = RE.GRID_MULTS
CLASSICAL = ['linear', 'rbf_scale', 'rbf_cv']
RBF7 = RE.RBF7


def kernels_for(A_tr, A_te, circ, reps, chi, use_gpu, rb, cb):
    T_tr, d1 = F.build(A_tr, circ, reps, chi, use_gpu)
    T_te, d2 = F.build(A_te, circ, reps, chi, use_gpu)
    K_tr = M.fidelity_gram(T_tr, T_tr, rb, cb, symmetric=True)
    K_te = M.fidelity_gram(T_te, T_tr, rb, cb)
    B_tr, B_te = M.bloch(T_tr), M.bloch(T_te)
    out = [K_tr, K_te, B_tr, B_te]
    if use_gpu:
        out = [x.get() for x in out]
    K_tr, K_te, B_tr, B_te = out
    np.fill_diagonal(K_tr, 1.0)       # unrounded Gram (rounding to 8 decimals was the fault of C4 version 1)
    return K_tr, K_te, B_tr, B_te, max(d1, d2)


def run_cell(model, q, seeds, out_dir, use_gpu, rb, cb):
    from sklearn.model_selection import StratifiedKFold
    for seed in seeds:
        t0 = time.time()
        rows, geo = [], []
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        y_pm = np.where(ytr == 1, 1.0, -1.0)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum())}

        def emit(method, Ktr, Kte, detail=None, family=''):
            r = RB.eval_full(Ktr, ytr, Kte, yte, folds, thr=False)       # balanced SVC C = 1: f1 at the default threshold, auc, acc, npp
            rows.append({**common, 'method': method, 'family': family, **r, 'detail': json.dumps(detail) if detail else ''})

        KC = {k: v for k, v in s1.classical_kernels(Ftr, Fte).items() if k in set(RBF7) | {'linear'}}
        cache = {'cka': {}, 'cv': {}}
        for n_, (a, b) in KC.items():
            cache['cka'][n_] = s1.cka(a, y_pm)
            cache['cv'][n_] = RE.cv_auc(a, ytr, folds)
        emit('rbf_scale', *KC['rbf_g1'], family='single')
        emit('linear', *KC['linear'], family='single')
        Ktr, Kte, det = s1.combine({n_: KC[n_] for n_ in RBF7}, 'cv_select', ytr, y_pm, folds, cache)
        emit('rbf_cv', Ktr, Kte, det, 'single')

        rule_b = 1.0 / np.sqrt(q / 16.0)
        keep_keys = {round(1.0, 9), round(rule_b, 9)}                    # the scales whose kernels are emitted as such (and kept in memory)
        geo_kernels = {}
        for cname, (circ, reps, chi) in CIRCUITS.items():
            cv_f, cv_p, best_f, best_p, kept = {}, {}, None, None, {}
            for bsym in BETA_GRID:
                bk = rule_b if bsym == 'rule' else float(bsym)
                key = round(bk, 9)
                if key in cv_f:                                          # the rule equals a grid value at q = 64 (1/2) and q = 256 (1/4)
                    continue
                tt = time.time()
                K_tr, K_te, B_tr, B_te, disc = kernels_for(bk * Ftr, bk * Fte, circ, reps, chi, use_gpu, rb, cb)
                Kf = s1.scale_pair(K_tr, K_te)
                cv_f[key] = RE.cv_auc(Kf[0], ytr, folds)
                if best_f is None or cv_f[key] > cv_f[best_f[0]]:
                    best_f = (key, Kf, disc)
                for m_ in GRID_MULTS:
                    a_, b_, g_ = s1.pqk_from_bloch(B_tr, B_te, m_)
                    sc_ = RE.cv_auc(a_, ytr, folds)
                    cv_p[(key, m_)] = sc_
                    if best_p is None or sc_ > cv_p[best_p[0]]:
                        best_p = ((key, m_), (a_, b_), disc)
                if key in keep_keys:
                    kept[key] = (Kf, K_tr, K_te, B_tr, B_te, disc)
                print(f'   {model} q={q} seed={seed} {cname} beta={bk:.6g}: {time.time() - tt:.0f}s (discarded weight {disc:.1e}, CV-AUC of the fidelity kernel {cv_f[key]:.3f}, log10 median raw fidelity {RE.raw_stats(K_tr)["log10_median_raw"]:.1f})', flush=True)
            for tag, bk in (('b1', 1.0), ('rule', rule_b)):
                Kf, K_tr, K_te, B_tr, B_te, disc = kept[round(bk, 9)]
                name = f'{cname}_{tag}'
                raw = RE.raw_stats(K_tr)
                emit('fid_' + name, *Kf, detail={'discarded_weight': disc, 'beta': bk, **raw}, family='fidelity')
                Mtr, Mte, g_exp = RE.exp_footing(K_tr, K_te)             # exp(-g (1 - K)): positive semi-definite, median off-diagonal entry at exp(-1)
                Ke = s1.scale_pair(Mtr, Mte)
                emit('fid_' + name + '_exp', *Ke, detail={'g': g_exp, **raw}, family='fidelity')
                Ptr, Pte, gam = s1.pqk_from_bloch(B_tr, B_te, 1.0)
                emit('pqk_' + name + '_med', Ptr, Pte, {'gamma': gam}, 'pqk')
                geo_kernels['fid_' + name] = (Kf[0], raw)
                geo_kernels['fidexp_' + name] = (Ke[0], {})
                geo_kernels['pqk_' + name] = (s1.scale_pair(Ptr, Pte)[0], {})
            emit('fid_' + cname + '_cv', *best_f[1], detail={'beta': best_f[0], 'discarded_weight': best_f[2], 'cv_auc': {str(k_): v_ for k_, v_ in cv_f.items()}}, family='fidelity')
            emit('pqk_' + cname + '_cvgrid', *best_p[1], detail={'beta': best_p[0][0], 'mult': best_p[0][1], 'discarded_weight': best_p[2], 'cv_auc': {f'{k_[0]}|{k_[1]}': v_ for k_, v_ in cv_p.items()}}, family='pqk')
        lam = s1.LAMBDA_REL * len(ytr)
        wR, VR = geometry.eigh_trace_normalised(KC['rbf_g1'][0])
        for nm, (K, raw) in list(geo_kernels.items()) + [('rbf_g1', (KC['rbf_g1'][0], {}))]:
            r = {**common, 'kernel': nm, **RE.off_stats(K), **raw, 'eff_rank': geometry.eff_rank(K), 'cka': s1.cka(K, y_pm)}
            if nm != 'rbf_g1':
                wK, VK = geometry.eigh_trace_normalised(K)
                r['g_rbf_to_k'] = geometry.geometric_difference(wR, VR, wK, VK, lam)
                r['g_k_to_rbf'] = geometry.geometric_difference(wK, VK, wR, VR, lam)
            geo.append(r)
        res = {x['method']: x['auc'] for x in rows if x['seed'] == seed and x['q'] == q}
        keys = ['fid_tfi2_cv', 'pqk_tfi2_cvgrid', 'fid_tfi3_cv', 'pqk_tfi3_cvgrid', 'fid_tfi2_rule', 'pqk_tfi2_rule_med', 'rbf_scale', 'rbf_cv']
        print(f'{model} q={q} seed={seed} AUC | ' + ' '.join(f'{k}={res[k]:.3f}' for k in keys) + f' | {time.time() - t0:.0f}s', flush=True)
        os.makedirs(out_dir, exist_ok=True)
        tag = f'{model}_q{q}_s{seed}'
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'res_{tag}.csv'), index=False)
        pd.DataFrame(geo).to_csv(os.path.join(out_dir, f'geo_{tag}.csv'), index=False)


def contrasts_for(m):
    """(label, comparator) pairs for method m."""
    out = []
    if m.endswith('_cv') and m.startswith('fid_'):
        out += [('tuned RBF', 'rbf_cv')]
    elif m.endswith('_cvgrid'):
        out += [('fidelity, angle scale tuned by CV', f'fid_{m[4:-7]}_cv'), ('tuned RBF', 'rbf_cv')]
    elif m.startswith('fid_') and (m.endswith('_rule') or m.endswith('_rule_exp') or m.endswith('_b1') or m.endswith('_b1_exp')):
        out += [('tuned RBF', 'rbf_cv')]
    elif m.startswith('pqk_') and m.endswith('_med'):
        out += [('tuned RBF', 'rbf_cv'), ('fidelity, exponential at the median footing (same footing)', 'fid_' + m[4:-4] + '_exp')]
    return out


def aggregate(parts_dir, out_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'res_*.csv')))], ignore_index=True)
    geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'geo_*.csv')))], ignore_index=True)
    assert not res.auc.isna().any() and not res.duplicated(['model', 'q', 'seed', 'method']).any()
    res.to_csv(os.path.join(out_dir, 'fam_all_results.csv'), index=False)
    rng = np.random.RandomState(13)
    rows = []
    cells = {(model, q): g for (model, q), g in res.groupby(['model', 'q'])}
    for metric in ('auc', 'f1'):
        per_seed = {}
        for (model, q), g in cells.items():
            piv = g.pivot(index='seed', columns='method', values=metric).sort_index()
            means = piv.mean()
            bar = max(CLASSICAL, key=lambda m: means[m])                 # best classical method of the cell, picked on test means: favours the classical side
            for m in [c for c in piv.columns if c.startswith(('fid_', 'pqk_'))]:
                for label, b in [('best classical (post hoc)', bar)] + contrasts_for(m):
                    if b not in piv.columns or b == m:
                        continue
                    d = (piv[m] - piv[b]).dropna()
                    key = (model, m, label, 'bar of each cell' if label.startswith('best classical') else b)
                    for s_, v in d.items():
                        per_seed.setdefault(key, {}).setdefault(s_, []).append(v)
                    if len(d) >= 3:
                        lo, hi = RE._ci90(d.values, rng)
                        rows.append(dict(metric=metric, model=model, q=str(q), method=m, vs=label, vs_method=b, n_seeds=len(d), mean_method=float(piv[m].mean()), mean_vs=float(piv[b].mean()),
                                         mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=RE._signflip(d.values)))
        for (model, m, label, b), by_seed in per_seed.items():
            d = np.array([np.mean(v) for _, v in sorted(by_seed.items())])
            if len(d) < 3:
                continue
            lo, hi = RE._ci90(d, rng)
            rows.append(dict(metric=metric, model=model, q='pooled', method=m, vs=label, vs_method=b, n_seeds=len(d), mean_method=float('nan'), mean_vs=float('nan'),
                             mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=RE._signflip(d)))
    comp = pd.DataFrame(rows)
    for metric in ('auc', 'f1'):
        for q_kind in ('pooled', 'cell'):
            idx = comp.index[(comp.metric == metric) & ((comp.q == 'pooled') if q_kind == 'pooled' else (comp.q != 'pooled'))]
            comp.loc[idx, 'p_holm'] = RE._holm(comp.loc[idx, 'p'].values)
    comp.to_csv(os.path.join(out_dir, 'fam_comparison.csv'), index=False)

    # picks at the end of the grids
    ed = res[res.method.isin([f'fid_{c}_cv' for c in CIRCUITS] + [f'pqk_{c}_cvgrid' for c in CIRCUITS])].copy()
    ed['beta'] = ed.detail.map(lambda s_: float(json.loads(s_)['beta']))
    ed['mult'] = ed.detail.map(lambda s_: json.loads(s_).get('mult', float('nan')))
    ed['at_smallest'] = ed.beta <= SMALLEST + 1e-12
    ed['at_largest'] = ed.beta >= 1.0 - 1e-12
    ed['mult_smallest'] = ed.mult <= min(GRID_MULTS) + 1e-12
    ed['mult_largest'] = ed.mult >= max(GRID_MULTS) + 1e-12
    edge = ed.groupby(['method', 'model', 'q']).agg(runs=('seed', 'count'), smallest_scale=('at_smallest', 'mean'), largest_scale=('at_largest', 'mean'), median_scale=('beta', 'median'),
                                                    smallest_mult=('mult_smallest', 'mean'), largest_mult=('mult_largest', 'mean')).round(3).reset_index()
    edge.to_csv(os.path.join(out_dir, 'fam_edges.csv'), index=False)
    disc = max(float(json.loads(s_).get('discarded_weight', 0.0)) for s_ in res.detail if isinstance(s_, str) and 'discarded_weight' in s_)

    # decision rule F1 (RUNBOOK.md), applied mechanically: pooled AUC differences to the tuned RBF, per circuit x method x encoder
    key = comp[(comp.metric == 'auc') & (comp.q == 'pooled') & (comp.vs_method == 'rbf_cv') & comp.method.isin([f'fid_{c}_cv' for c in CIRCUITS] + [f'pqk_{c}_cvgrid' for c in CIRCUITS])].copy()
    key['ahead'] = (key.mean_delta > 0.002) & (key.lo90 > 0)
    key['unresolved'] = (key.mean_delta > 0.002) & ~(key.lo90 > 0)
    if key.ahead.any():
        verdict = 'a lead over the tuned RBF is reported: ' + '; '.join(f'{r.method} ({r.model}) {r.mean_delta:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}]' for _, r in key[key.ahead].iterrows())
    elif key.unresolved.any():
        verdict = 'unresolved: ' + '; '.join(f'{r.method} ({r.model}) {r.mean_delta:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}]' for _, r in key[key.unresolved].iterrows())
    else:
        verdict = f'not ahead of the tuned RBF: no (circuit, kernel, encoder) cell above +0.002 AUC (largest {key.mean_delta.max():+.4f}, largest upper end {key.hi90.max():+.4f}); the discarded weight is at most {disc:.1e}'

    L = ['# A third feature-map family at q = 64, 128, 256 (issue #60, follow-up F1)', '',
         'Hamiltonian evolution of a transverse-field Ising chain with data-dependent couplings (`tfi`: per repetition Rx(2 a_i) on every qubit, then exp(-i a_i a_{i+1} Z_i Z_{i+1}) on every neighbouring pair; a final Rx layer), 2 repetitions (`tfi2`, bond dimension 4) and 3 (`tfi3`, bond dimension 8), '
         'exact by a batched matrix-product-state simulation on GPUs (checked against qiskit in `test_mps_fam.py`). Balanced SVC, C = 1; the Gram is not rounded; tuned choices by 5-fold cross-validated AUC on the training rows: `fid_<c>_cv` the angle scale, '
         '`pqk_<c>_cvgrid` the angle scale and the gamma multiplier, `rbf_cv` the RBF width. Angle-scale grid 1, 1/2, ..., 1/1024 and the bandwidth rule (C4 stopped at 1/128). `_b1` is the original scale, `_rule` the bandwidth rule 1 / sqrt(q / 16), `_exp` the exponential footing, `_med` the median-gamma projected kernel. '
         'Contrasts: mean paired difference over seeds, 90 percent bootstrap interval, wins, exact paired sign-flip p; `p_holm` is Holm over ALL pooled contrasts of that metric in `fam_comparison.csv`.', '']
    gcols = [c for c in ['off_mean', 'off_std', 'frac_below_1e-3', 'log10_median_raw', 'frac_raw_below_1e-16', 'frac_raw_below_1e-30', 'eff_rank', 'cka', 'g_rbf_to_k', 'g_k_to_rbf'] if c in geo.columns]
    gm = geo.groupby(['model', 'q', 'kernel'])[gcols].mean().round(4).reset_index()
    L += ['## Concentration and geometry of the training Gram (mean over seeds; raw = unrounded fidelity)', '', s1.md_table(list(gm.columns), [[str(x) for x in r] for r in gm.values.tolist()]), '']
    L += ['## Where the CV picks sit in their grids (a pick at the end means the tuned kernel is a lower bound on what tuning can reach)', '', s1.md_table(list(edge.columns), [[str(x) for x in r] for r in edge.values.tolist()]), '']
    for metric, name in (('auc', 'AUC'), ('f1', 'F1 at the default threshold')):
        sub = comp[(comp.metric == metric) & (comp.q == 'pooled')].sort_values(['vs', 'model', 'method'])
        L += [f'## Contrasts on {name}, pooled over q = 64, 128, 256 (per-seed mean of the three cells)', '',
              s1.md_table(['method', 'minus', 'encoder', 'seeds', 'mean delta', '90% CI', 'wins', 'p', 'p_holm'],
                          [[r.method, r.vs_method, r.model, str(r.n_seeds), f'{r.mean_delta:+.4f}', f'[{r.lo90:+.4f}, {r.hi90:+.4f}]', f'{r.wins}/{r.n_seeds}', f'{r.p:.4f}', f'{r.p_holm:.4f}'] for _, r in sub.iterrows()]), '']
    for (model, q), g in cells.items():
        pa, pf = g.pivot(index='seed', columns='method', values='auc'), g.pivot(index='seed', columns='method', values='f1')
        ma = pa.mean().sort_values(ascending=False)
        L += [f'## {model}, q = {q} ({pa.shape[0]} seeds)', '', s1.md_table(['method', 'mean AUC', 'mean F1'], [[m, f'{ma[m]:.3f}', f'{pf[m].mean():.3f}'] for m in ma.index]), '']
    L += ['## Decision rule of RUNBOOK.md row F1, applied mechanically', '', f'Verdict: **{verdict}**.', '']
    open(os.path.join(out_dir, 'fam_summary.md'), 'w').write('\n'.join(L))
    print('wrote fam_all_results.csv, fam_comparison.csv, fam_edges.csv, fam_summary.md;', len(res), 'rows,', res.seed.nunique(), 'seeds')
    print('Verdict:', verdict)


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
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_fam'))
    a = ap.parse_args()
    if a.cmd == 'compute':
        sd = a.seeds.split('-')
        run_cell(a.model, a.q, list(range(int(sd[0]), int(sd[-1]) + 1)), a.out, a.gpu, a.rb, a.cb)
    else:
        aggregate(a.out, HERE)
