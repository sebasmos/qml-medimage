#!/usr/bin/env python
"""
run_c12.py -- control H1 of issue #60 (RUNBOOK.md, specified before it was run).

Question: the hybrid set HB is slightly ahead of the matched classical set C7t under alignment-based rules (alignment weights, CKA selection). HB carries two pre-tuned members
(fid_cv, pqk_cv) against one (rbf_cv) in C7t. Is the effect explained by the classical side lacking width flexibility? C12 gives the classical side all of it: the nine RBF widths of
`rbf_cv` (1/256, 1/64, 1/16, 1/4 ... see RBF9) plus linear, degree-2 polynomial and Laplacian kernels (twelve members), under the same four rules as HB and C7t.

Only classical kernels are computed (no quantum kernel). Same data, splits, folds, kernel scaling and rule code as run_b.py (it imports run_b); C7t is recomputed so that the pipeline can be
checked against the stored values (aggregate_c12.py).

  python run_c12.py compute --model rad-dino --q 8 --seeds 0-4 [--label insurance] [--ntrain 0 --draw 0] --out parts_c12
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
from qml_exact import data, kernels  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

RBF9 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'rbf_g16', 'rbf_g1/64', 'rbf_g1/256']      # the nine widths of rbf_cv in run_b.py
C12 = RBF9 + ['linear', 'poly2', 'laplacian']
C7T_FIXED = ['rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian']          # C7t = rbf_cv + these six
RULES = ('avg', 'cka_select', 'cv_select')


def one_seed(model, q, seed, a):
    t0 = time.time()
    X, y = RB.load_xy(model, seed, a.label)
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
    del X
    if a.ntrain and a.ntrain < len(ytr):                       # small-n subsample, as in run_b.py
        rs = np.random.RandomState(5000 + 100 * seed + a.draw)
        pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
        npos = int(round(a.ntrain * len(pos) / len(ytr)))
        sel = np.sort(np.concatenate([rs.choice(pos, min(npos, len(pos)), replace=False), rs.choice(neg, a.ntrain - min(npos, len(pos)), replace=False)]))
        Ftr, ytr = Ftr[sel], ytr[sel]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
    y_pm = np.where(ytr == 1, 1.0, -1.0)
    common = dict(model=model, q=q, seed=seed, label=a.label, planted='none', flip=0.1, ntrain=len(ytr), draw=a.draw, n_test=len(yte), test_pos=int(yte.sum()))
    rows = []

    def emit(method, Ktr, Kte, detail=None):
        r = RB.eval_full(Ktr, ytr, Kte, yte, folds, thr=False, cgrid=False)
        rows.append({**common, 'method': method, 'family': 'set', **r, 'detail': json.dumps(detail) if detail else ''})

    KC = {k: v for k, v in s1.classical_kernels(Ftr, Fte).items()}
    g_ = kernels.gamma_scale(Ftr)
    for nm_, m_ in (('rbf_g1/64', 1.0 / 64), ('rbf_g1/256', 1.0 / 256)):
        KC[nm_] = s1.scale_pair(*kernels.rbf_kernels(Ftr, Fte, m_ * g_))
    cache = {'cka': {}, 'cv': {}}
    for n_, (k_a, k_b) in KC.items():
        cache['cka'][n_] = s1.cka(k_a, y_pm)
        cache['cv'][n_] = RB.cv_auc(k_a, ytr, folds)
    Ktr_, Kte_, det = s1.combine({n_: KC[n_] for n_ in RBF9}, 'cv_select', ytr, y_pm, folds, cache)
    emit('rbf_cv', Ktr_, Kte_, det)
    cache['cka']['rbf_cv'] = s1.cka(Ktr_, y_pm)
    cache['cv']['rbf_cv'] = RB.cv_auc(Ktr_, ytr, folds)
    sets = {'C7t': {**{'rbf_cv': (Ktr_, Kte_)}, **{n_: KC[n_] for n_ in C7T_FIXED}}, 'C12': {n_: KC[n_] for n_ in C12}}
    assert len(sets['C7t']) == 7 and len(sets['C12']) == 12
    for sname, kset in sets.items():
        for rule_ in RULES:
            a_, b_, det = s1.combine(kset, rule_, ytr, y_pm, folds, cache)
            emit(f'{sname}_{rule_}', a_, b_, det)
        names = list(kset)
        w = RB.alignf_weights([kset[n_][0] for n_ in names], y_pm)
        ktr, kte = RB.mix([kset[n_] for n_ in names], w)
        emit(f'{sname}_alignf', ktr, kte, {n_: round(float(wi), 3) for n_, wi in zip(names, w) if wi > 0.02})
    print(f'{model} q={q} seed={seed} {a.label}/n{len(ytr)} | ' + ' '.join(f"{r['method']}={r['auc']:.3f}" for r in rows if r['method'] in ('rbf_cv', 'C7t_alignf', 'C12_alignf', 'C7t_cka_select', 'C12_cka_select')) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    os.makedirs(a.out, exist_ok=True)
    for s in seeds:
        tag = f"{a.model}_q{a.q}_{a.label.replace(' ', '_')}_n{a.ntrain}_d{a.draw}_s{s}"
        path = os.path.join(a.out, f'res_{tag}.csv')
        if os.path.exists(path):
            print('already done', tag, flush=True)
            continue
        rows = one_seed(a.model, a.q, s, a)
        pd.DataFrame(rows).to_csv(path, index=False)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='insurance')
    ap.add_argument('--ntrain', type=int, default=0)
    ap.add_argument('--draw', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_c12'))
    compute(ap.parse_args())
