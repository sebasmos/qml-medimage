#!/usr/bin/env python
"""
run_scale.py -- issue #60, stage 2: projected and fidelity kernels at q = 64, 128, 256 (exact MPS).
Design: README.md, section "Stage 2 design".

  compute    python run_scale.py compute --model rad-dino --q 64 --seeds 0-4 [--out parts_scale]
  aggregate  python run_scale.py aggregate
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
import run as s1  # noqa: E402  (stage 1 helpers; its module-level data and PCA patches apply)
from pqk_mps import pqk_bloch_mps  # noqa: E402
from qml_exact import data, geometry, kernels, stats, svm  # noqa: E402

RULES2 = ['avg', 'cka_select', 'cv_select']
C7 = ['rbf_g1/16', 'rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian']
RBF7 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'rbf_g16']
CLASSICAL2 = ['linear', 'rbf_scale', 'rbf_cv'] + [f'C7_{r}' for r in RULES2]
WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))


def off_stats(K):
    o = K[~np.eye(len(K), dtype=bool)]
    return {'off_mean': float(o.mean()), 'off_std': float(o.std()), 'frac_below_1e-3': float((o < 1e-3).mean())}


def run_cell(model, q, seeds, out_dir):
    from sklearn.model_selection import StratifiedKFold
    rows, geo = [], []
    beta_rule = 1.0 / np.sqrt(q / 16.0)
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

        # classical kernels
        KC = {k: v for k, v in s1.classical_kernels(Ftr, Fte).items() if k in set(C7) | set(RBF7)}
        # fidelity kernels, exact MPS
        KQ = {}
        for name, beta in [('fid_b1', 1.0), ('fid_rule', beta_rule)]:
            Ktr = kernels.mps_kernel(beta * Ftr, beta * Ftr, workers=WORKERS, unit_diag=True)
            Kte = kernels.mps_kernel(beta * Fte, beta * Ftr, workers=WORKERS)
            KQ[name] = s1.scale_pair(Ktr, Kte)
        # projected kernels from exact reduced states
        bl = {}
        for name, beta in [('b1', 1.0), ('rule', beta_rule)]:
            bl[name] = (pqk_bloch_mps(beta * Ftr), pqk_bloch_mps(beta * Fte))
        pqk_med, pqk_cv = {}, {}
        for tag in ('b1', 'rule'):
            Ktr, Kte, gam = s1.pqk_from_bloch(*bl[tag], 1.0)
            pqk_med[f'pqk_{tag}_med'] = (Ktr, Kte)
            emit(f'pqk_{tag}_med', Ktr, Kte, {'gamma': gam}, 'pqk')
            best = None
            for m in s1.PQK_MULTS:
                Ktr, Kte, gam = s1.pqk_from_bloch(*bl[tag], m)
                sc = s1.cv_f1(Ktr, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, m, Ktr, Kte, gam)
            pqk_cv[f'pqk_{tag}_cv'] = (best[2], best[3])
            emit(f'pqk_{tag}_cv', best[2], best[3], {'mult': best[1], 'gamma': best[4], 'cv_f1': best[0]}, 'pqk')
        for k, v in pqk_med.items():
            KQ[k] = s1.scale_pair(*v)

        cache = {'cka': {}, 'cv': {}}
        for n_, (a, b) in {**KC, **KQ}.items():
            cache['cka'][n_] = s1.cka(a, y_pm)
            cache['cv'][n_] = s1.cv_f1(a, ytr, folds)

        emit('fid_b1', *KQ['fid_b1'], family='fidelity')
        emit('fid_rule', *KQ['fid_rule'], family='fidelity')
        emit('rbf_scale', *KC['rbf_g1'], family='single')
        emit('linear', *KC['linear'], family='single')
        Ktr, Kte, det = s1.combine({n_: KC[n_] for n_ in RBF7}, 'cv_select', ytr, y_pm, folds, cache)
        emit('rbf_cv', Ktr, Kte, det, 'single')
        sets = {'H7': {**{n_: KQ[n_] for n_ in ['fid_b1', 'fid_rule', 'pqk_b1_med', 'pqk_rule_med']},
                       **{n_: KC[n_] for n_ in ['rbf_g0.25', 'rbf_g1', 'rbf_g4']}},
                'C7': {n_: KC[n_] for n_ in C7}}
        assert len(sets['H7']) == 7 and len(sets['C7']) == 7
        for sname, kset in sets.items():
            for rule in RULES2:
                Ktr, Kte, det = s1.combine(kset, rule, ytr, y_pm, folds, cache)
                emit(f'{sname}_{rule}', Ktr, Kte, det, 'set')

        # concentration and geometry on the training Gram
        lam = s1.LAMBDA_REL * len(ytr)
        wR, VR = geometry.eigh_trace_normalised(KC['rbf_g1'][0])
        for nm in ['fid_b1', 'fid_rule', 'pqk_b1_med', 'pqk_rule_med', 'rbf_g1']:
            K = (KQ[nm] if nm in KQ else KC[nm])[0]
            r = {**common, 'kernel': nm, **off_stats(K), 'eff_rank': geometry.eff_rank(K), 'cka': s1.cka(K, y_pm)}
            if nm != 'rbf_g1' and len(ytr) <= s1.GEOM_MAX_N:
                wK, VK = geometry.eigh_trace_normalised(K)
                r['g_rbf_to_k'] = geometry.geometric_difference(wR, VR, wK, VK, lam)
                r['g_k_to_rbf'] = geometry.geometric_difference(wK, VK, wR, VR, lam)
            geo.append(r)
        res = {x['method']: x['f1'] for x in rows if x['seed'] == seed and x['q'] == q}
        keys = ['fid_b1', 'fid_rule', 'pqk_b1_med', 'pqk_rule_med', 'rbf_scale', 'rbf_cv', 'H7_avg', 'C7_avg']
        print(f'{model} q={q} seed={seed} ntr={len(ytr)} | ' + ' '.join(f'{k}={res[k]:.3f}' for k in keys) +
              f' | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_q{q}_s{seeds[0]}-{seeds[-1]}'
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'res_{tag}.csv'), index=False)
    pd.DataFrame(geo).to_csv(os.path.join(out_dir, f'geo_{tag}.csv'), index=False)
    print('wrote parts', flush=True)


def aggregate(parts_dir, out_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'res_*.csv')))], ignore_index=True)
    geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'geo_*.csv')))], ignore_index=True)
    res.to_csv(os.path.join(out_dir, 'scale_all_results.csv'), index=False)
    rng = np.random.RandomState(stats.BOOTSTRAP_SEED)
    comp = []
    for (model, q), g in res.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1').sort_index()
        means = piv.mean()
        bar = max(CLASSICAL2, key=lambda m: means[m])
        new = [m for m in piv.columns if m.startswith(('fid_', 'pqk_', 'H7_'))]
        for m in new:
            contrasts = [('bar', bar)]
            if m.startswith('pqk_'):
                contrasts.append(('fid_rule', 'fid_rule'))
            if m.startswith('H7_'):
                contrasts.append(('same rule on C7', 'C7_' + m.split('_', 1)[1]))
            for label, b in contrasts:
                if b == m:
                    continue
                s = stats.paired_summary(piv[m].values, piv[b].values, rng=rng)
                comp.append({'model': model, 'q': q, 'method': m, 'vs': label, 'vs_method': b,
                             'mean_method': float(means[m]), 'mean_vs': float(means[b]), **s})
    comp = pd.DataFrame(comp)
    for lab in comp['vs'].unique():
        idx = comp['vs'] == lab
        comp.loc[idx, 'p_holm'] = s1.holm(comp.loc[idx, 'p_signflip_two_sided'].values)
    comp.to_csv(os.path.join(out_dir, 'scale_comparison.csv'), index=False)

    L = ['# Stage 2: projected and fidelity kernels at q = 64, 128, 256 (issue #60)', '',
         'Mean minority-class F1 over 10 seeds; bar = best classical method per cell by mean F1. Paired sign-flip p (two-sided), Holm within each contrast type.', '']
    gm = geo.groupby(['model', 'q', 'kernel'])[['off_mean', 'off_std', 'frac_below_1e-3', 'eff_rank', 'cka', 'g_rbf_to_k', 'g_k_to_rbf']].mean().round(4).reset_index()
    L += ['## Concentration and geometry of the training Gram (mean over seeds)', '',
          s1.md_table(list(gm.columns), [[str(x) for x in r] for r in gm.values.tolist()]), '']
    for (model, q), g in res.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1')
        means = piv.mean().sort_values(ascending=False)
        bar = max(CLASSICAL2, key=lambda m: means[m])
        L += [f'## {model}, q = {q} (bar: {bar}, {means[bar]:.3f})', '']
        rows = []
        for m in means.index:
            c = comp[(comp.model == model) & (comp.q == q) & (comp.method == m) & (comp.vs == 'bar')]
            d = f"{c['delta_mean'].iloc[0]:+.3f}" if len(c) else ''
            p = f"{c['p_holm'].iloc[0]:.3f}" if len(c) else ''
            c2 = comp[(comp.model == model) & (comp.q == q) & (comp.method == m) & (comp.vs == 'fid_rule')]
            d2 = f"{c2['delta_mean'].iloc[0]:+.3f}" if len(c2) else ''
            rows.append([m, f'{means[m]:.3f}', d, p, d2])
        L += [s1.md_table(['method', 'mean F1', 'delta vs bar', 'Holm p', 'delta vs fid_rule (projected only)'], rows), '']
    open(os.path.join(out_dir, 'scale_summary.md'), 'w').write('\n'.join(L))
    print('wrote scale_all_results.csv, scale_comparison.csv, scale_summary.md', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--model', default='medsiglip-448-v2')
    ap.add_argument('--q', type=int, default=64)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_scale'))
    a = ap.parse_args()
    if a.cmd == 'compute':
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out)
    else:
        aggregate(a.out, HERE)
