#!/usr/bin/env python
"""
run_c7m.py -- control H2 of issue #60 (RUNBOOK.md, specified before it was run).

Question: the hybrid set HB is slightly ahead of the matched classical set C7t under alignment-based rules (alignment weights, CKA selection) for RAD-DINO. HB has two tuned members
(fid_cv, pqk_cv) and two median-calibrated ones (fid_exp, pqk_rule) next to three fixed RBF; C7t has one tuned member (rbf_cv). The control H1 (C12) varied RBF widths only and had no tuned
member. C7m gives the classical side the same structure as HB, with classical kernels only:

  C7m = rbf_cv (tuned width, as in run_b.py) + lap_cv (Laplacian kernel, width chosen by 5-fold CV-AUC from the nine multiples of the default gamma used by rbf_cv)
        + rbf_med (Gaussian at the median-distance bandwidth, built like pqk_rule: exp(-1) at the median) + lap_med (Laplacian at the median L1 distance, exp(-1) at the median)
        + rbf_g0.25, rbf_g1, rbf_g4 (the three fixed RBF of HB).

Rules as for HB, C7t and C12: average, CKA selection, CV selection, alignment weights. Same data, splits, folds, kernel scaling and rule code as run_b.py (it imports run_b). C7t is recomputed
so that the pipeline can be checked against the stored values (aggregate_h2.py).

  python run_c7m.py compute --model rad-dino --q 8 --seeds 0-4 [--label insurance] [--ntrain 0 --draw 0] --out parts_c7m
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
from sklearn.metrics.pairwise import laplacian_kernel, manhattan_distances  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

# the nine multiples of the default gamma of rbf_cv, in the order of run_b.py (the order matters only for ties of the CV criterion)
MULT9 = {'g1/16': 1 / 16, 'g1/2': 0.5, 'g0.25': 0.25, 'g1': 1.0, 'g2': 2.0, 'g4': 4.0, 'g16': 16.0, 'g1/64': 1 / 64, 'g1/256': 1 / 256}
C7T_FIXED = ['rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian']          # C7t = rbf_cv + these six
HB_RBF3 = ['rbf_g0.25', 'rbf_g1', 'rbf_g4']
RULES = ('avg', 'cka_select', 'cv_select')


def median_laplacian(Ftr, Fte):
    """exp(-L1 distance / median L1 distance of the training rows): exp(-1) at the median, built like pqk_from_bloch with the Euclidean distance replaced by the L1 distance."""
    D = manhattan_distances(Ftr)
    med = float(np.median(D[~np.eye(len(D), dtype=bool)]))
    K_tr = np.exp(-D / med)
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, np.exp(-manhattan_distances(Fte, Ftr) / med)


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
    for nm_, m_ in MULT9.items():
        KC['lap_' + nm_] = s1.scale_pair(laplacian_kernel(Ftr, gamma=m_ * g_), laplacian_kernel(Fte, Ftr, gamma=m_ * g_))
    cache = {'cka': {}, 'cv': {}}
    for n_, (k_a, k_b) in KC.items():
        cache['cka'][n_] = s1.cka(k_a, y_pm)
        cache['cv'][n_] = RB.cv_auc(k_a, ytr, folds)
    # tuned members: rbf_cv as in run_b.py (nine RBF widths), lap_cv by the same rule on the nine Laplacian widths
    Ktr_r, Kte_r, det_r = s1.combine({'rbf_' + n_: KC['rbf_' + n_] for n_ in MULT9}, 'cv_select', ytr, y_pm, folds, cache)
    emit('rbf_cv', Ktr_r, Kte_r, det_r)
    Ktr_l, Kte_l, det_l = s1.combine({'lap_' + n_: KC['lap_' + n_] for n_ in MULT9}, 'cv_select', ytr, y_pm, folds, cache)
    emit('lap_cv', Ktr_l, Kte_l, det_l)
    # median-calibrated members
    Rm = s1.pqk_from_bloch(Ftr, Fte, 1.0)[:2]            # Gaussian at the median-distance bandwidth on the input features
    rbf_med = s1.scale_pair(*Rm)
    lap_med = s1.scale_pair(*median_laplacian(Ftr, Fte))
    emit('rbf_med', *rbf_med)
    emit('lap_med', *lap_med)
    for n_, (k_a, k_b) in (('rbf_cv', (Ktr_r, Kte_r)), ('lap_cv', (Ktr_l, Kte_l)), ('rbf_med', rbf_med), ('lap_med', lap_med)):
        cache['cka'][n_] = s1.cka(k_a, y_pm)
        cache['cv'][n_] = RB.cv_auc(k_a, ytr, folds)
    sets = {'C7t': {**{'rbf_cv': (Ktr_r, Kte_r)}, **{n_: KC[n_] for n_ in C7T_FIXED}},
            'C7m': {'rbf_cv': (Ktr_r, Kte_r), 'lap_cv': (Ktr_l, Kte_l), 'rbf_med': rbf_med, 'lap_med': lap_med, **{n_: KC[n_] for n_ in HB_RBF3}}}
    assert len(sets['C7t']) == 7 and len(sets['C7m']) == 7
    for sname, kset in sets.items():
        for rule_ in RULES:
            a_, b_, det = s1.combine(kset, rule_, ytr, y_pm, folds, cache)
            emit(f'{sname}_{rule_}', a_, b_, det)
        names = list(kset)
        w = RB.alignf_weights([kset[n_][0] for n_ in names], y_pm)
        ktr, kte = RB.mix([kset[n_] for n_ in names], w)
        emit(f'{sname}_alignf', ktr, kte, {n_: round(float(wi), 3) for n_, wi in zip(names, w) if wi > 0.02})
    print(f'{model} q={q} seed={seed} {a.label}/n{len(ytr)} | ' + ' '.join(f"{r['method']}={r['auc']:.3f}" for r in rows if r['method'] in ('rbf_cv', 'lap_cv', 'C7t_alignf', 'C7m_alignf', 'C7t_cka_select', 'C7m_cka_select')) + f' | {time.time() - t0:.0f}s', flush=True)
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
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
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
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_c7m'))
    compute(ap.parse_args())
