#!/usr/bin/env python
"""
run_b.py -- follow-ups B, C1, C2, C3 and C5 of issue #60 in one driver (flags select the experiment).

B   bandwidth confound: fidelity kernel with CV-chosen bandwidth (fid_cv), fidelity kernel with the exponent normalised to the median
    (fid_med, K^t with median off-diagonal e^-1, the same footing as the median-gamma projected kernel), projected kernels with a FIXED gamma
    (pqk_g1, pqk_g4 = gamma of the q = 4 median rule); AUC, F1 at a CV-chosen threshold, C chosen by CV, a CV-selected classical bar, comparators
    (gradient boosting, random forest, logistic regression on the PCA features, tuned logistic regression on the full embedding).
C1  --planted pqk|fid|rbf: labels planted from a kernel's geometry (Huang construction against the RBF, or the RBF's top eigenvector), 10 % flipped.
C2  --ntrain N: only N labelled training rows (the cited work had 283).
C3  --label NAME: a chest-finding label instead of insurance.
C5  learned-weight multiple-kernel learning: `alignf` (non-negative least squares on centred alignment, Cortes et al.) and `cvgrid` (weights of three
    kernel groups on a simplex grid of step 0.25 by 5-fold CV, the design of issue #55); each against the same rule on classical kernels.

Version 3 (3 Nov 2026, after an independent review of version 1): (1) `fid_exp`, `fid_exp_rule`: exp(-g (1 - K)) with its median off-diagonal entry at exp(-1), which is positive semi-definite,
replace `fid_med`, `fid_med_rule` (K ** t with t < 1, which is not); (2) every tuned choice (fidelity angle scale, projected-kernel gamma and angle scale, RBF width, the CV selection rule, the classical bar)
is made by cross-validated AUC, the primary metric, instead of CV-F1; (3) the projected kernel is tuned on the same angle-scale grid as the fidelity kernel, with wider gamma multipliers for q >= 64;
(4) wider grids: fidelity scales down to 1/32 for q >= 64, RBF widths down to 1/256 of the default gamma and projected-kernel gamma multipliers down to 1/16 at every q (version 3a, with the narrower small-q grids, put 52 and 56 percent of the q <= 12 picks at the edge); (5) a classical set `C7t` with one pre-tuned member (`rbf_cv`) next to `HB`, which has two
(the CV selection rule favours pre-tuned members that carry their own inner maximum); (6) the full-embedding logistic regression searches C from 1e-5; (7) `--flip` sets the planted-label noise (default 0.10).

  python run_b.py compute --model rad-dino --q 8 --seeds 0-1 [--label insurance] [--planted none] [--ntrain 0 --draw 0] --out parts_b
  python run_b.py aggregate --parts parts_b --tag B
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import glob
import importlib.util
import json
import os
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402
import pqk_mps  # noqa: E402
from qml_exact import data, geometry, kernels, stats  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

G2_RUN = os.path.join(_REPO, "results/2026-11_method_chexpert_labels/run.py")
BETAS = [1.0, 0.5, 0.25, 0.125, 'rule']
LARGE_Q = int(os.environ.get('RUN_B_LARGE_Q', '64'))      # cells with q >= LARGE_Q get the wider grids (the environment variable lets a small cell exercise those branches in a smoke test)
WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
_G2 = {}
TB_TOL = 1e-3
TB_DIR = os.environ.get('TB_DIR', 'first')


def tb_pick(sc):
    """sc: dict candidate -> score in construction order; the first (or last) candidate within TB_TOL of the best."""
    m = max(sc.values())
    c = [k for k, v in sc.items() if v >= m - TB_TOL]
    return c[0] if TB_DIR == 'first' else c[-1]


_orig_comb = s1.combine


def _comb(kset, rule, ytr, y_pm, folds, cache):
    if rule in ('cka_select', 'cv_select'):
        names = list(kset)
        best = tb_pick({n: cache['cka' if rule == 'cka_select' else 'cv'][n] for n in names})
        w = {n: float(n == best) for n in names}
        return kset[best][0], kset[best][1], {best: 1.0}
    return _orig_comb(kset, rule, ytr, y_pm, folds, cache)


s1.combine = _comb


def g2():
    if 'm' not in _G2:
        spec = importlib.util.spec_from_file_location('g2run', G2_RUN)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _G2['m'] = m
    return _G2['m']


def load_xy(model, seed, label):
    if label == 'insurance':
        X, y, classes, fname = data.load_xy_model(model, seed)
        return X, y
    X, y, info = g2().load_label(model, seed, label)
    return X, y


# ----------------------------------------------------------------------------- kernels
def bsp_kernel(Ftr, Fte, beta, q):
    """Unrounded fidelity kernels of the paper's BSP circuit on angles beta * F (exact statevector for q <= 12, exact MPS above)."""
    if q <= 12:
        ptr, pte = kernels.statevectors_chunked(beta * Ftr), kernels.statevectors_chunked(beta * Fte)
        K_tr, K_te = kernels.gram_abs2(ptr, ptr), kernels.gram_abs2(pte, ptr)
    else:
        K_tr = kernels.mps_kernel(beta * Ftr, beta * Ftr, workers=WORKERS, round8=False)
        K_te = kernels.mps_kernel(beta * Fte, beta * Ftr, workers=WORKERS, round8=False)
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, K_te


def bsp_bloch(F, beta, q):
    if q <= 12:
        return kernels.Sim(q).bloch(kernels.statevectors_chunked(beta * F))
    return pqk_mps.pqk_bloch_mps(beta * F)


def exp_footing(K_tr, K_te):
    """exp(-g (1 - K)) with g = 1 / (1 - median off-diagonal of the training Gram): the exponential of the fidelity kernel, which is positive semi-definite (a power series in K with non-negative
    coefficients), with its median off-diagonal entry at exp(-1): the footing of the median-gamma projected kernel. (Version 1 used K ** t with t < 1, which is NOT positive semi-definite.)"""
    off = K_tr[~np.eye(len(K_tr), dtype=bool)]
    med = float(np.clip(np.median(off), 0.0, 1.0 - 1e-12))
    g = 1.0 / (1.0 - med)
    return np.exp(-g * (1.0 - K_tr)), np.exp(-g * (1.0 - K_te)), g


def pqk_fixed_gamma(Rtr, Rte, gamma):
    from sklearn.metrics.pairwise import euclidean_distances
    K_tr = np.exp(-gamma * 0.5 * euclidean_distances(Rtr, squared=True))
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, np.exp(-gamma * 0.5 * euclidean_distances(Rte, Rtr, squared=True))


# ----------------------------------------------------------------------------- evaluation
def oof_scores(Ktr, ytr, folds, C=1.0):
    oof = np.zeros(len(ytr))
    for tr, va in folds:
        s = SVC(kernel='precomputed', C=C, class_weight='balanced').fit(Ktr[np.ix_(tr, tr)], ytr[tr])
        oof[va] = s.decision_function(Ktr[np.ix_(va, tr)])
    return oof


def cv_auc(Ktr, ytr, folds):
    """5-fold cross-validated AUC (balanced SVC, C = 1) of a precomputed training Gram: the criterion of every tuned choice (version 3; version 1 used CV-F1)."""
    return float(roc_auc_score(ytr, oof_scores(Ktr, ytr, folds)))


def eval_full(Ktr, ytr, Kte, yte, folds, thr=True, cgrid=False):
    svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Ktr, ytr)
    dec = svc.decision_function(Kte)
    pred = (dec > 0).astype(int)
    r = dict(f1=float(f1_score(yte, pred, zero_division=0)), auc=float(roc_auc_score(yte, dec)), acc=float(accuracy_score(yte, pred)), npp=int(pred.sum()))
    if thr or cgrid:
        oof = oof_scores(Ktr, ytr, folds)
        r['cv_f1'] = float(f1_score(ytr, (oof > 0).astype(int), zero_division=0))
        r['cv_auc'] = float(roc_auc_score(ytr, oof))
        if thr:
            ts = np.unique(np.quantile(oof, np.linspace(0.05, 0.95, 37)))
            f1s = [f1_score(ytr, (oof > t).astype(int), zero_division=0) for t in ts]
            r['f1_cvthr'] = float(f1_score(yte, (dec > ts[int(np.argmax(f1s))]).astype(int), zero_division=0))
    if cgrid:
        best = None
        for C in (0.1, 1.0, 10.0, 100.0):
            o = oof if C == 1.0 else oof_scores(Ktr, ytr, folds, C)
            sc = float(roc_auc_score(ytr, o))
            if best is None or sc > best[0]:
                best = (sc, C)
        s2 = SVC(kernel='precomputed', C=best[1], class_weight='balanced').fit(Ktr, ytr)
        d2 = s2.decision_function(Kte)
        r['f1_Ccv'] = float(f1_score(yte, (d2 > 0).astype(int), zero_division=0)); r['auc_Ccv'] = float(roc_auc_score(yte, d2)); r['C_chosen'] = best[1]
    return r


# ----------------------------------------------------------------------------- learned-weight multiple-kernel learning
def alignf_weights(Ks, y_pm):
    from scipy.optimize import nnls
    Kc = [geometry.centre(K) for K in Ks]
    Yc = geometry.centre(np.outer(y_pm, y_pm))
    a = np.array([float((k * Yc).sum()) for k in Kc])
    M = np.array([[float((ki * kj).sum()) for kj in Kc] for ki in Kc])
    M = M + 1e-8 * np.trace(M) / len(M) * np.eye(len(M))
    Lc = np.linalg.cholesky(M)
    w, _ = nnls(Lc.T, np.linalg.solve(Lc, a))
    return w / w.sum() if w.sum() > 0 else np.ones(len(Ks)) / len(Ks)


def simplex_grid(m=3, step=0.25):
    n = int(round(1 / step))
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            out.append((i * step, j * step, (n - i - j) * step))
    return out


def cvgrid_weights(groups, ytr, folds):
    gs = {}
    for w in simplex_grid(len(groups)):
        K = sum(wi * g[0] for wi, g in zip(w, groups) if wi > 0)
        gs[tuple(w)] = float(roc_auc_score(ytr, oof_scores(K, ytr, folds)))
    wb = tb_pick(gs)
    return np.array(wb), gs[wb]


def mix(Ks, w):
    return sum(wi * K[0] for wi, K in zip(w, Ks) if wi > 0), sum(wi * K[1] for wi, K in zip(w, Ks) if wi > 0)


# ----------------------------------------------------------------------------- one (model, q, seed)
def one_seed(model, q, seed, a):
    t0 = time.time()
    X, y = load_xy(model, seed, a.label)
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
    n_full = len(ytr)
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    X_tr_full, y_tr_full, _, _, X_te_full, y_te_full = data.split_like_qsvm(X, y, seed)
    del X
    rule = 1.0 / np.sqrt(q / 16.0)
    betas = [rule if b == 'rule' else b for b in BETAS]
    if q >= LARGE_Q:      # version 2 for the large-q cells: the CV pick of the fidelity scale sat at the smallest grid value (1/8) in 40 of 40 runs at q = 256, so the grid goes down to 1/32
        betas += [0.0625, 0.03125]
    # ---- planted-signal labels (C1): from kernels on ALL points of the split, then 10 percent flipped
    if a.planted != 'none':
        Fall = np.vstack([Ftr, Fte])
        from sklearn.metrics.pairwise import euclidean_distances
        g = kernels.gamma_scale(Ftr)
        from sklearn.metrics.pairwise import rbf_kernel
        Kr_all = rbf_kernel(Fall, gamma=g)
        Rall = bsp_bloch(Fall, rule, q)
        D = 0.5 * euclidean_distances(Rall, squared=True)
        Kp_all = np.exp(-D / np.median(D[~np.eye(len(D), dtype=bool)]))
        if a.planted == 'pqk':
            yp = geometry.synthetic_labels(Kp_all, Kr_all, 1e-2)['huang']
        elif a.planted == 'rbf':
            yp = geometry.synthetic_labels(Kr_all, Kp_all, 1e-2)['top1']
        elif a.planted == 'fid':
            ps = kernels.statevectors_chunked(rule * Fall) if q <= 12 else None
            Kf_all = kernels.gram_abs2(ps, ps) if q <= 12 else kernels.mps_kernel(rule * Fall, rule * Fall, workers=WORKERS, round8=False)
            yp = geometry.synthetic_labels(Kf_all, Kr_all, 1e-2)['huang']
        elif a.planted == 'shuffle':      # negative control N1 (3 Nov 2026, after the final audit): the labels of ALL points of the split are permuted, class balance kept, no signal left
            yp = np.random.RandomState(31000 + seed).permutation(np.concatenate([ytr, yte]))
        yp = (yp > 0).astype(int)
        flip = np.random.RandomState(777 + seed).rand(len(yp)) < a.flip
        yp = np.where(flip, 1 - yp, yp)
        ytr, yte = yp[:len(ytr)], yp[len(ytr):]
        if min(ytr.sum(), len(ytr) - ytr.sum(), yte.sum(), len(yte) - yte.sum()) < 5:
            print('degenerate planted labels, skipped', flush=True)
            return [], []
    # ---- small-n (C2)
    if a.ntrain and a.ntrain < len(ytr):
        rs = np.random.RandomState(5000 + 100 * seed + a.draw)
        pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
        npos = int(round(a.ntrain * len(pos) / len(ytr)))
        sel = np.sort(np.concatenate([rs.choice(pos, min(npos, len(pos)), replace=False), rs.choice(neg, a.ntrain - min(npos, len(pos)), replace=False)]))
        Ftr, ytr = Ftr[sel], ytr[sel]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
    y_pm = np.where(ytr == 1, 1.0, -1.0)
    common = dict(model=model, q=q, seed=seed, label=a.label, planted=a.planted, flip=a.flip, ntrain=len(ytr), draw=a.draw, n_test=len(yte), test_pos=int(yte.sum()))
    rows, geo = [], []

    def emit(method, K, detail=None, family='', thr=True, cgrid=False):
        r = eval_full(K[0], ytr, K[1], yte, folds, thr=thr, cgrid=cgrid)
        rows.append({**common, 'method': method, 'family': family, **r, 'detail': json.dumps(detail) if detail else ''})
        return r

    # ---- fidelity kernels on the bandwidth grid
    KF = {}
    for b in betas:
        KF[b] = bsp_kernel(Ftr, Fte, b, q)
    fid_b1 = s1.scale_pair(*KF[1.0])
    fid_rule = s1.scale_pair(*KF[rule]) if rule != 1.0 else fid_b1
    cvs = {b: cv_auc(KF[b][0], ytr, folds) for b in betas}
    b_best = tb_pick(cvs)
    fid_cv = s1.scale_pair(*KF[b_best])
    ex1 = exp_footing(*KF[1.0]); fid_exp = s1.scale_pair(*ex1[:2])
    exr = exp_footing(*KF[rule]); fid_exp_rule = s1.scale_pair(*exr[:2])
    # ---- projected kernels
    BL = {}                                     # one-qubit Bloch features on every angle scale of the fidelity grid (same grid for both kernels)
    for b in betas:
        if round(b, 6) not in BL:
            BL[round(b, 6)] = (bsp_bloch(Ftr, b, q), bsp_bloch(Fte, b, q))
    B1 = BL[1.0]
    BR = BL[round(rule, 6)]
    pqk_med = s1.scale_pair(*s1.pqk_from_bloch(*B1, 1.0)[:2])
    Ptr, Pte, g_rule = s1.pqk_from_bloch(*BR, 1.0)
    pqk_rule = s1.scale_pair(Ptr, Pte)
    mults = list(s1.PQK_MULTS) + [0.0625, 0.125] + ([8.0, 16.0] if q >= LARGE_Q else [])      # version 3b: gamma multipliers down to 1/16 at every q (smallest of the old 5 picked in 56 percent of the q <= 12 runs)
    pscore = {}
    for bk, B in BL.items():
        for m in mults:
            a_, b_, g_ = s1.pqk_from_bloch(*B, m)
            pscore[(bk, m)] = cv_auc(a_, ytr, folds)
    pk = tb_pick(pscore)
    a_, b_, g_ = s1.pqk_from_bloch(*BL[pk[0]], pk[1])
    best = (pscore[pk], pk[0], pk[1], a_, b_)
    pqk_cv = s1.scale_pair(best[3], best[4])
    pqk_g1 = s1.scale_pair(*pqk_fixed_gamma(*B1, 1.0))
    if q == 4:
        gamma4 = s1.pqk_from_bloch(*B1, 1.0)[2]
    else:
        Ftr4, Fte4, _, _ = data.split_and_prepare(*(load_xy(model, seed, a.label)), 4, seed)
        R4 = kernels.Sim(4).bloch(kernels.statevectors_chunked(Ftr4))
        from sklearn.metrics.pairwise import euclidean_distances
        D4 = 0.5 * euclidean_distances(R4, squared=True)
        gamma4 = 1.0 / float(np.median(D4[~np.eye(len(D4), dtype=bool)]))
    pqk_g4 = s1.scale_pair(*pqk_fixed_gamma(*B1, gamma4))
    # ---- classical kernels
    KC = {k: v for k, v in s1.classical_kernels(Ftr, Fte).items()}
    g_ = kernels.gamma_scale(Ftr)       # version 3b, every q: two wider RBF kernels (with CV-AUC the pick of the 7-width grid sat at its widest value, 1/16, in 52 percent of the q <= 12 runs)
    for nm_, m_ in (('rbf_g1/64', 1.0 / 64), ('rbf_g1/256', 1.0 / 256)):
        KC[nm_] = s1.scale_pair(*kernels.rbf_kernels(Ftr, Fte, m_ * g_))
    cache = {'cka': {}, 'cv': {}}
    QK = {'fid_b1': fid_b1, 'fid_rule': fid_rule, 'fid_cv': fid_cv, 'fid_exp': fid_exp, 'fid_exp_rule': fid_exp_rule, 'pqk_med': pqk_med, 'pqk_rule': pqk_rule,
          'pqk_cv': pqk_cv, 'pqk_g1': pqk_g1, 'pqk_g4': pqk_g4}
    for n_, (k_a, k_b) in {**KC, **QK}.items():
        cache['cka'][n_] = s1.cka(k_a, y_pm)
        cache['cv'][n_] = cv_auc(k_a, ytr, folds)
    # ---- singles
    for n_, K in QK.items():
        emit(n_, K, {'beta_cv': b_best, 'pqk_cv': [best[1], best[2]], 'gamma4': gamma4, 'g_exp_b1': ex1[2], 'g_exp_rule': exr[2]} if n_ in ('fid_cv', 'pqk_cv', 'pqk_g4', 'fid_exp', 'fid_exp_rule') else None, 'quantum', cgrid=n_ in ('fid_rule', 'fid_cv', 'pqk_rule', 'pqk_cv'))
    emit('rbf_scale', KC['rbf_g1'], family='classical', cgrid=True)
    emit('linear', KC['linear'], family='classical')
    RBF7 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'rbf_g16'] + ['rbf_g1/64', 'rbf_g1/256']      # nine widths (the name is kept)
    Ktr_, Kte_, det = s1.combine({n_: KC[n_] for n_ in RBF7}, 'cv_select', ytr, y_pm, folds, cache)
    emit('rbf_cv', (Ktr_, Kte_), det, 'classical', cgrid=True)
    KRBFCV = (Ktr_, Kte_)
    cache['cka']['rbf_cv'] = s1.cka(Ktr_, y_pm)
    cache['cv']['rbf_cv'] = cv_auc(Ktr_, ytr, folds)
    # ---- sets and rules
    C7 = ['rbf_g1/16', 'rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian']
    sets = {'H7': {'fid_b1': fid_b1, 'fid_rule': fid_rule, 'pqk_med': pqk_med, 'pqk_rule': pqk_rule, 'rbf_g0.25': KC['rbf_g0.25'], 'rbf_g1': KC['rbf_g1'], 'rbf_g4': KC['rbf_g4']},
            'HB': {'fid_cv': fid_cv, 'fid_exp': fid_exp, 'pqk_cv': pqk_cv, 'pqk_rule': pqk_rule, 'rbf_g0.25': KC['rbf_g0.25'], 'rbf_g1': KC['rbf_g1'], 'rbf_g4': KC['rbf_g4']},
            'C7': {n_: KC[n_] for n_ in C7},
            'C7t': {**{'rbf_cv': KRBFCV}, **{n_: KC[n_] for n_ in ['rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian']}}}
    for sname, kset in sets.items():
        for rule_ in ('avg', 'cka_select', 'cv_select'):
            Ktr_, Kte_, det = s1.combine(kset, rule_, ytr, y_pm, folds, cache)
            emit(f'{sname}_{rule_}', (Ktr_, Kte_), det, 'set')
        names = list(kset)
        w = alignf_weights([kset[n_][0] for n_ in names], y_pm)
        emit(f'{sname}_alignf', mix([kset[n_] for n_ in names], w), {n_: round(float(wi), 3) for n_, wi in zip(names, w) if wi > 0.02}, 'set')
    groups = {'HB': ['fid_cv', 'pqk_cv', 'rbf_g1'], 'C7': ['rbf_g1', 'rbf_g0.25', 'linear']}
    for sname, gn in groups.items():
        gk = [sets[sname][n_] for n_ in gn]
        w, sc = cvgrid_weights(gk, ytr, folds)
        emit(f'{sname}_cvgrid', mix(gk, w), {'groups': gn, 'weights': [float(x) for x in w], 'cv_auc': sc}, 'set')
    # ---- comparators on the PCA-q features and on the full embedding
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    cmp_rows = []

    def emit_clf(name, clf, Xtr_, Xte_, thr_dec):
        clf.fit(Xtr_, ytr)
        d = thr_dec(clf, Xte_)
        pred = (clf.predict(Xte_)).astype(int)
        r = dict(f1=float(f1_score(yte, pred, zero_division=0)), auc=float(roc_auc_score(yte, d)), acc=float(accuracy_score(yte, pred)), npp=int(pred.sum()))
        cvp, cvs_ = np.zeros(len(ytr)), np.zeros(len(ytr))
        for tr, va in folds:
            from sklearn.base import clone
            c2 = clone(clf).fit(Xtr_[tr], ytr[tr]); cvp[va] = c2.predict(Xtr_[va]); cvs_[va] = thr_dec(c2, Xtr_[va])
        r['cv_f1'] = float(f1_score(ytr, cvp.astype(int), zero_division=0))
        r['cv_auc'] = float(roc_auc_score(ytr, cvs_))
        rows.append({**common, 'method': name, 'family': 'comparator', **r, 'detail': ''})

    emit_clf('gb', GradientBoostingClassifier(random_state=seed), Ftr, Fte, lambda c, X: c.predict_proba(X)[:, 1])
    emit_clf('rf', RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1), Ftr, Fte, lambda c, X: c.predict_proba(X)[:, 1])
    emit_clf('lr', LogisticRegression(max_iter=3000, class_weight='balanced'), Ftr, Fte, lambda c, X: c.decision_function(X))
    if a.planted == 'none' and not a.ntrain:
        sc = StandardScaler().fit(X_tr_full)
        Xs_tr, Xs_te = sc.transform(X_tr_full), sc.transform(X_te_full)
        best_lr = None
        for C in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            o = np.zeros(len(y_tr_full))
            for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xs_tr, y_tr_full):
                o[va] = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xs_tr[tr], y_tr_full[tr]).decision_function(Xs_tr[va])
            s_ = float(roc_auc_score(y_tr_full, o))
            if best_lr is None or s_ > best_lr[0]:
                best_lr = (s_, C)
        lrf = LogisticRegression(C=best_lr[1], max_iter=3000, class_weight='balanced').fit(Xs_tr, y_tr_full)
        d = lrf.decision_function(Xs_te); pred = (d > 0).astype(int)
        rows.append({**common, 'method': 'lr_full', 'family': 'comparator', 'f1': float(f1_score(y_te_full, pred, zero_division=0)), 'auc': float(roc_auc_score(y_te_full, d)),
                     'acc': float(accuracy_score(y_te_full, pred)), 'npp': int(pred.sum()), 'cv_f1': float('nan'), 'detail': json.dumps({'C': best_lr[1]})})
    # ---- CV-selected classical bar
    cls = ['linear', 'rbf_scale', 'rbf_cv', 'C7_avg', 'C7_cka_select', 'C7_cv_select', 'C7_alignf', 'C7_cvgrid', 'gb', 'rf', 'lr']
    have = {r_['method']: r_ for r_ in rows if r_['seed'] == seed}
    cvv = {m: have[m].get('cv_auc') for m in cls if m in have and have[m].get('cv_auc') is not None and not np.isnan(have[m].get('cv_auc', np.nan))}      # by CV-AUC (version 3)
    if cvv:
        bm = tb_pick(cvv)
        rows.append({**common, 'method': 'bar_cvsel', 'family': 'bar', **{k: have[bm][k] for k in ('f1', 'auc', 'acc', 'npp')}, 'detail': bm})
    # ---- concentration and geometry of the training Grams
    lam = s1.LAMBDA_REL * len(ytr)
    if len(ytr) <= s1.GEOM_MAX_N:
        wR, VR = geometry.eigh_trace_normalised(KC['rbf_g1'][0])
        for nm in ['fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_g1', 'pqk_g4']:
            K = QK[nm][0]
            r = {**common, 'kernel': nm, **{k: float(v) for k, v in zip(('off_mean', 'off_std', 'frac_below_1e-3'), (K[~np.eye(len(K), dtype=bool)].mean(), K[~np.eye(len(K), dtype=bool)].std(), (K[~np.eye(len(K), dtype=bool)] < 1e-3).mean()))},
                 'eff_rank': geometry.eff_rank(K), 'cka': s1.cka(K, y_pm)}
            wK, VK = geometry.eigh_trace_normalised(K)
            r['g_rbf_to_k'] = geometry.geometric_difference(wR, VR, wK, VK, lam)
            geo.append(r)
    out = {r_['method']: r_['f1'] for r_ in rows}
    keys = [k for k in ('fid_rule', 'fid_cv', 'fid_exp', 'pqk_rule', 'pqk_g4', 'rbf_cv', 'HB_alignf', 'C7_alignf', 'gb') if k in out]
    print(f'{model} q={q} seed={seed} {a.label}/{a.planted}/n{len(ytr)} | ' + ' '.join(f'{k}={out[k]:.3f}' for k in keys) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows, geo


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    os.makedirs(a.out, exist_ok=True)
    for s in seeds:
        tag = f"{a.model}_q{a.q}_{a.label.replace(' ', '_')}_{a.planted}{'' if a.planted == 'none' or abs(a.flip - 0.10) < 1e-9 else '-f' + str(int(round(100 * a.flip)))}_n{a.ntrain}_d{a.draw}_s{s}"
        if os.path.exists(os.path.join(a.out, f'res_{tag}.csv')):
            print('already done', tag, flush=True)
            continue
        rows, geo = one_seed(a.model, a.q, s, a)
        if not rows:
            continue
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f'res_{tag}.csv'), index=False)
        pd.DataFrame(geo).to_csv(os.path.join(a.out, f'geo_{tag}.csv'), index=False)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='insurance')
    ap.add_argument('--planted', default='none', choices=['none', 'pqk', 'fid', 'rbf', 'shuffle'], help='shuffle = negative control N1: permuted labels')
    ap.add_argument('--ntrain', type=int, default=0)
    ap.add_argument('--draw', type=int, default=0)
    ap.add_argument('--flip', type=float, default=0.10, help='planted-signal label noise (fraction of flipped labels)')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_b'))
    compute(ap.parse_args())
