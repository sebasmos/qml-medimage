#!/usr/bin/env python
"""p5_gate.py -- stage 1 (pre-screening gate) of results/2026-11_pos_p5_density (RUNBOOK.md).

  p5_gate.py selftest               circuit, density-matrix and metric checks on random inputs (circuit_check.csv)
  p5_gate.py task --index I         one cell (kind, target, encoder), see p5_lib.cells()
  p5_gate.py task --index I --smoke reduced sizes and grids, written under the per-row folder, not a result

Reads training and validation rows only (the 6,000 fixed test rows are never loaded).  Writes aggregates only."""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.linalg as sla
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, OneClassSVM

import p5_lib as L
from p5_lib import auc, density_scores, metrics

CAP = 2_000_000          # SVM iteration cap
N_BOOT = 500
NG = 2000                # training rows of the geometry check
LAM_REL = 0.01
C6 = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


# ----------------------------------------------------------------------------- preprocessing (fit on training rows)
class Block:
    pass


def prep(X, tr, others):
    sc = StandardScaler().fit(X[tr])
    pca = PCA(64, svd_solver='full').fit(sc.transform(X[tr]))
    ptr = pca.transform(sc.transform(X[tr]))
    s64 = ptr.std(axis=0)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(ptr[:, :L.Q])
    out = []
    for rows in [tr] + list(others):
        b = Block()
        b.Xs = sc.transform(X[rows])
        p = pca.transform(b.Xs)
        b.P64 = p / s64
        b.F12 = mm.transform(p[:, :L.Q])
        out.append(b)
    ev = pca.explained_variance_ratio_
    return out, {'var_share_12': float(ev[:L.Q].sum()), 'var_share_64': float(ev.sum())}


# ----------------------------------------------------------------------------- tuning by the three pinned folds
def on_edge(g, axes):
    return int(any(len(v) >= 3 and g[k] in (v[0], v[-1]) for k, v in axes.items()))


def tune(name, kind, axes, fn, ytr, fold, n_jobs):
    """fn(config, a, b) -> (scores of training rows b from a model fitted on training rows a; b None = validation
    rows; capped flag).  Picks the first maximum of the mean AUC over the three folds."""
    keys = list(axes)
    grid = [dict(zip(keys, v)) for v in itertools.product(*[axes[k] for k in keys])]
    folds = [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(3)]
    res = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(fn)(g, a, b) for g in grid for a, b in folds)
    cv = np.array([np.mean([auc(ytr[folds[f][1]], res[3 * i + f][0]) for f in range(3)]) for i in range(len(grid))])
    j = int(np.argmax(cv))
    oof = np.empty(len(ytr))
    for f in range(3):
        oof[folds[f][1]] = res[3 * j + f][0]
    val, capv = fn(grid[j], np.arange(len(ytr)), None)
    capped = float(np.mean([r[1] for r in res] + [capv]))
    rows = [dict(arm=name, config=json.dumps(g), cv_auc=float(c)) for g, c in zip(grid, cv)]
    return dict(arm=name, kind=kind, config=json.dumps(grid[j]), n_configs=len(grid), on_grid_edge=on_edge(grid[j], axes),
                capped_share=capped, cv_auc=float(cv[j]), oof=oof, val=np.asarray(val, float)), rows


def dmc_arm(name, kind, axis, values, feats, ytr, fold, ranks):
    """Class density matrices rho_c = mean |f(x)><f(x)| over the training rows of class c; score = log Born-rule
    density of class 1 minus class 0.  Tuned over `axis` (input scale or bandwidth) x rank by the three pinned folds."""
    folds = [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(3)]
    store, rows, best = {}, [], None
    for v in values:
        Ptr, Pva = feats(v)
        oof = {r: np.empty(len(ytr)) for r in ranks}
        for a, b in folds:
            sc = {c: density_scores(Ptr[a[ytr[a] == c]], [Ptr[b]], ranks) for c in (0, 1)}
            for r in ranks:
                oof[r][b] = np.log(sc[1][r][0] + L.EPS) - np.log(sc[0][r][0] + L.EPS)
        sc = {c: density_scores(Ptr[ytr == c], [Pva], ranks) for c in (0, 1)}
        del Ptr, Pva
        for r in ranks:
            cv = float(np.mean([auc(ytr[b], oof[r][b]) for _, b in folds]))
            g = {axis: v, 'rank': r}
            rows.append(dict(arm=name, config=json.dumps(g), cv_auc=cv))
            store[(v, r)] = (oof[r], sc[0][r][0], sc[1][r][0])
            if best is None or cv > best[0]:
                best = (cv, v, r)
    cv, v, r = best
    oof, p0, p1 = store[(v, r)]
    g = {axis: v, 'rank': r}
    rk = sorted(ranks, key=lambda x: (x == 0, x))             # full rank is the upper end of the rank axis
    return dict(arm=name, kind=kind, config=json.dumps(g), n_configs=len(values) * len(ranks),
                on_grid_edge=on_edge(g, {axis: list(values), 'rank': rk}), capped_share=0.0, cv_auc=cv, oof=oof,
                val=np.log(p1 + L.EPS) - np.log(p0 + L.EPS), p0=p0, p1=p1, pick=v), rows


# ----------------------------------------------------------------------------- calibration and conformal sets
def platt(oof, ytr, val):
    s = np.nan_to_num(oof, posinf=1e6, neginf=-1e6)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(s[:, None], ytr)
    f = lambda z: m.predict_proba(np.nan_to_num(z, posinf=1e6, neginf=-1e6)[:, None])[:, 1]  # noqa: E731
    return f(val), f(oof)


def temperature(oof, ytr, val):
    def nll(t):
        p = np.clip(expit(oof / t), 1e-12, 1 - 1e-12)
        return -np.mean(ytr * np.log(p) + (1 - ytr) * np.log(1 - p))
    t = minimize_scalar(nll, bounds=(0.05, 50.0), method='bounded').x
    return expit(val / t), expit(oof / t), float(t)


def conformal(p_cal, y_cal, p_val, y_val, alpha=0.1):
    """Class-conditional split conformal sets, nonconformity 1 - probability of the class."""
    inc = []
    for c in (0, 1):
        s = 1 - (p_cal[y_cal == c] if c == 1 else 1 - p_cal[y_cal == c])
        k = min(int(np.ceil((len(s) + 1) * (1 - alpha))), len(s))
        thr = np.sort(s)[k - 1]
        inc.append((1 - (p_val if c == 1 else 1 - p_val)) <= thr)
    inc0, inc1 = inc
    size = inc0.astype(int) + inc1.astype(int)
    covered = np.where(y_val == 1, inc1, inc0)
    single = size == 1
    err = float(((inc1[single]).astype(int) != y_val[single]).mean()) if single.any() else float('nan')
    return {'alpha': alpha, 'coverage': float(covered.mean()), 'share_one_label': float(single.mean()),
            'share_both_labels': float((size == 2).mean()), 'share_empty': float((size == 0).mean()),
            'error_among_one_label': err}


# ----------------------------------------------------------------------------- geometry (check 2)
def eig_tn(K):
    return sla.eigh(K * (K.shape[0] / np.trace(K)))


def g_diff(eA, eB, lam):
    """g(K_A -> K_B) = sqrt(|| sqrt(K_B) (K_A + lam I)^-1 sqrt(K_B) ||), trace-normalised kernels."""
    (wA, VA), (wB, VB) = eA, eB
    sqrtB = (VB * np.sqrt(np.clip(wB, 0.0, None))) @ VB.T
    invA = (VA / (np.clip(wA, 0.0, None) + lam)) @ VA.T
    M = sqrtB @ invA @ sqrtB
    M = 0.5 * (M + M.T)
    N = len(wA)
    return float(np.sqrt(max(sla.eigh(M, eigvals_only=True, subset_by_index=[N - 1, N - 1])[0], 0.0)))


def geometry(Kq, F, rbf_eigs, gammas):
    n = len(Kq)
    iu = np.triu_indices(n, 1)
    d2 = euclidean_distances(F, squared=True)[iu]
    k = Kq[iu]
    out = {'corr_neglogk_sqdist': float(np.corrcoef(-np.log(np.clip(k, 1e-12, None)), d2)[0, 1]),
           'k_offdiag_mean': float(k.mean()), 'k_offdiag_share_below_1e-3': float((k < 1e-3).mean())}
    eq = eig_tn(Kq)
    lam = LAM_REL * n
    fw = [g_diff(er, eq, lam) for er in rbf_eigs]
    j = int(np.argmin(fw))
    out.update({'g_rbf_to_q': fw[j], 'g_rbf_to_q_max_over_gamma': float(max(fw)), 'g_q_to_rbf': g_diff(eq, rbf_eigs[j], lam),
                'gamma_of_smallest_g': float(gammas[j]), 'g_upper_bound_sqrt_n': float(np.sqrt(n))})
    return out


def geometry_rows(cell, F, scales, picks, n_jobs):
    """Every circuit with its two-qubit gates, every input scale; `picks` = {family: chosen scale}."""
    F = F[:NG]
    g0 = 1.0 / (F.shape[1] * F.var())
    gammas = [g0 * 4.0 ** k for k in range(-3, 4)]
    D2 = euclidean_distances(F, squared=True)
    rbf_eigs = [eig_tn(np.exp(-g * D2)) for g in gammas]
    rows = []
    for fam in L.FAMILIES:
        for s in scales:
            psi = L.states(fam, s, True, F, n_jobs)
            Kq = L.kernels.fidelity_kernel(psi, psi, chunk=500, unit_diag=True)
            r = dict(cell=cell, family=fam, scale=s, chosen=int(picks.get(fam) == s), n_rows=len(F))
            r.update(geometry(Kq, F, rbf_eigs, gammas))
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- bootstrap of contrasts (validation rows)
def boot(y, fa, fb, seed):
    """90 percent interval of fa(idx) - fb(idx) over resampled validation rows (one image per patient)."""
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(N_BOOT):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(fa(i) - fb(i))
    return float(np.percentile(d, 5)), float(np.percentile(d, 95))


# ----------------------------------------------------------------------------- classification cell
def run_clf(cell, enc, target, n_jobs, smoke):
    co = np.load(f'{L.PRIV}/cohort_clf_{target}.npz')
    tr, va, ytr, yva, fold = co['tr'], co['va'], co['ytr'], co['yva'], co['fold']
    scales, ranks = L.SCALES, L.RANKS
    thin = (lambda v: v)
    if smoke:
        tr, ytr, fold, va, yva = tr[:600], ytr[:600], fold[:600], va[:600], yva[:600]
        scales, ranks = [0.5, 2.0], [16, 0]
        thin = (lambda v: v[::3])
    X = np.load(f'{L.S5W}/pool_{enc}.npz')['X'].astype(np.float64)
    (T, V), info = prep(X, tr, [va])
    del X
    ntr = len(tr)
    cls = [np.flatnonzero(ytr == c) for c in (0, 1)]
    arms, grid_rows = [], []

    def add(res):
        arms.append(res[0])
        grid_rows.extend(res[1])
        print(f"  {res[0]['arm']}: cv {res[0]['cv_auc']:.4f} val {auc(yva, res[0]['val']):.4f} {res[0]['config']} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    t0 = time.time()
    # linear reference
    def f_lr(g, a, b):
        m = LogisticRegression(C=g['C'], max_iter=5000).fit(T.Xs[a], ytr[a])
        return m.decision_function(V.Xs if b is None else T.Xs[b]), 0
    add(tune('lr_full', 'reference', {'C': thin([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])}, f_lr, ytr, fold, n_jobs))

    # kernel SVMs on precomputed squared distances
    def f_svm(Dtt, Dvt):
        def fn(g, a, b):
            m = SVC(C=g['C'], kernel='precomputed', class_weight='balanced', max_iter=CAP, cache_size=500)
            m.fit(np.exp(-g['gamma'] * Dtt[np.ix_(a, a)]), ytr[a])
            Kb = np.exp(-g['gamma'] * (Dvt[:, a] if b is None else Dtt[np.ix_(b, a)]))
            return m.decision_function(Kb), int(np.max(m.n_iter_) >= CAP)
        return fn
    Dtt, Dvt = euclidean_distances(T.Xs, squared=True), euclidean_distances(V.Xs, T.Xs, squared=True)
    g0 = 1.0 / (T.Xs.shape[1] * T.Xs.var())
    add(tune('rbf_svm_full', 'nonlinear', {'gamma': thin([g0 * 4.0 ** k for k in range(-3, 3)]), 'C': thin(C6)},
             f_svm(Dtt, Dvt), ytr, fold, n_jobs))
    del Dtt, Dvt
    D12tt, D12vt = euclidean_distances(T.F12, squared=True), euclidean_distances(V.F12, T.F12, squared=True)
    g12 = 1.0 / (L.Q * T.F12.var())
    add(tune('rbf_svm_12', 'nonlinear', {'gamma': thin([g12 * 4.0 ** k for k in range(-3, 4)]), 'C': thin(C6)},
             f_svm(D12tt, D12vt), ytr, fold, n_jobs))

    def f_poly(g, a, b):
        m = SVC(C=g['C'], kernel='poly', degree=g['degree'], coef0=1.0, gamma='scale', class_weight='balanced', max_iter=CAP,
                cache_size=500).fit(T.P64[a], ytr[a])
        return m.decision_function(V.P64 if b is None else T.P64[b]), int(np.max(m.n_iter_) >= CAP)
    add(tune('poly_svm_64', 'nonlinear', {'degree': [2, 3], 'C': thin(C6)}, f_poly, ytr, fold, n_jobs))

    def f_gb(g, a, b):
        m = HistGradientBoostingClassifier(learning_rate=g['learning_rate'], max_leaf_nodes=g['max_leaf_nodes'],
                                           max_iter=g['max_iter'], random_state=L.SEED).fit(T.P64[a], ytr[a])
        return m.decision_function(V.P64 if b is None else T.P64[b]), 0
    add(tune('gbdt_64', 'nonlinear', {'learning_rate': [0.05, 0.1], 'max_leaf_nodes': [7, 31],
                                      'max_iter': [100] if smoke else [100, 300]}, f_gb, ytr, fold, max(1, n_jobs // 4)))

    def f_mlp(g, a, b):
        m = MLPClassifier(hidden_layer_sizes=tuple(g['hidden']), alpha=g['alpha'], early_stopping=True, max_iter=300,
                          random_state=L.SEED).fit(T.Xs[a], ytr[a])
        p = np.clip(m.predict_proba(V.Xs if b is None else T.Xs[b])[:, 1], 1e-9, 1 - 1e-9)
        return np.log(p / (1 - p)), 0
    add(tune('mlp_full', 'nonlinear', {'hidden': [[256], [256, 64]], 'alpha': thin([1e-4, 1e-2, 1.0])}, f_mlp, ytr, fold,
             max(1, n_jobs // 4)))

    # classical density models
    def f_kde(Dtt, Dvt):
        def fn(g, a, b):
            D = Dvt if b is None else Dtt[b]
            lp = [logsumexp(-g['gamma'] * D[:, a[ytr[a] == c]], axis=1) - np.log((ytr[a] == c).sum()) for c in (0, 1)]
            return lp[1] - lp[0], 0
        return fn
    add(tune('kde_12', 'density', {'gamma': thin([g12 * 4.0 ** k for k in range(-3, 5)])}, f_kde(D12tt, D12vt), ytr, fold,
             n_jobs))
    D64tt, D64vt = euclidean_distances(T.P64, squared=True), euclidean_distances(V.P64, T.P64, squared=True)
    g64 = 1.0 / 64.0
    add(tune('kde_64', 'density', {'gamma': thin([g64 * 4.0 ** k for k in range(-3, 5)])}, f_kde(D64tt, D64vt), ytr, fold,
             n_jobs))
    del D64tt, D64vt, D12tt, D12vt

    def f_gmm(g, a, b):
        lp = [GaussianMixture(g['components'], covariance_type='full', reg_covar=1e-2, random_state=L.SEED)
              .fit(T.P64[a[ytr[a] == c]]).score_samples(V.P64 if b is None else T.P64[b]) for c in (0, 1)]
        return lp[1] - lp[0], 0
    add(tune('gmm_64', 'density', {'components': [1, 2] if smoke else [1, 2, 4]}, f_gmm, ytr, fold, max(1, n_jobs // 4)))

    add(dmc_arm('dmkde_rff_12', 'density', 'gamma', thin([g12 * 4.0 ** k for k in range(-2, 4)]),
                lambda g: (L.rff_features(T.F12, g), L.rff_features(V.F12, g)), ytr, fold, ranks))

    # quantum density-matrix classifier, with and without the two-qubit gates
    for fam in L.FAMILIES:
        for ent in (1, 0):
            add(dmc_arm(f'qdmc_{fam}_ent{ent}', 'quantum' if ent else 'quantum_no_entangler', 'scale', scales,
                        lambda s, fam=fam, ent=ent: (L.states(fam, s, bool(ent), T.F12, n_jobs),
                                                     L.states(fam, s, bool(ent), V.F12, n_jobs)), ytr, fold, ranks))

    # calibrated probabilities and metrics
    prior1 = float(ytr.mean())
    rows, prob, score, cal = [], {}, {}, {}
    for a in arms:
        pv, pc = platt(a['oof'], ytr, a['val'])
        name = a['arm']
        r = {k: a[k] for k in ('arm', 'kind', 'config', 'n_configs', 'on_grid_edge', 'capped_share', 'cv_auc')}
        r.update(cell=cell, calibration='platt', val_auc=auc(yva, a['val']), **metrics(yva, pv))
        if 'p0' in a:                                                   # the Born-rule posterior without recalibration
            raw = prior1 * a['p1'] / (prior1 * a['p1'] + (1 - prior1) * a['p0'] + L.EPS)
            r.update({f'raw_{k}': v for k, v in metrics(yva, raw).items() if k in ('ece', 'brier', 'aurc')})
        rows.append(r)
        prob[name], score[name], cal[name] = pv, a['val'], pc
        if name == 'lr_full':
            pt, pct, t = temperature(a['oof'], ytr, a['val'])
            r2 = dict(r, arm='lr_full_temp', calibration=f'temperature {t:.3f}', **metrics(yva, pt))
            m0 = LogisticRegression(C=json.loads(a['config'])['C'], max_iter=5000).fit(T.Xs, ytr)
            r3 = dict(r, arm='lr_full_uncalibrated', kind='information', calibration='none',
                      **metrics(yva, m0.predict_proba(V.Xs)[:, 1]))
            rows[-1]['kind'] = 'information'                            # the Platt version of the reference is listed only
            rows += [r2, r3]
            prob['lr_full_temp'], score['lr_full_temp'], cal['lr_full_temp'] = pt, a['val'], pct
    dm = pd.DataFrame(rows)
    for k, v in info.items():
        dm[k] = v
    dm['n_train'], dm['n_val'], dm['prevalence_val'] = ntr, len(yva), float(yva.mean())

    # contrasts with intervals
    fm = {'auc': lambda n: (lambda i: auc(yva[i], score[n][i])), 'ece': lambda n: (lambda i: L.ece(yva[i], prob[n][i])),
          'aurc': lambda n: (lambda i: L.risk_coverage(yva[i], prob[n][i])[0]),
          'brier': lambda n: (lambda i: L.brier(yva[i], prob[n][i]))}
    allidx = np.arange(len(yva))
    con = []

    def contrast(label, a, b, ms=('auc', 'ece', 'aurc', 'brier')):
        for k, m in enumerate(ms):
            fa, fb = fm[m](a), fm[m](b)
            lo, hi = boot(yva, fa, fb, L.SEED + 100 + k)
            con.append(dict(cell=cell, contrast=label, metric=m, a=a, b=b, value_a=fa(allidx), value_b=fb(allidx),
                            diff=fa(allidx) - fb(allidx), lo90=lo, hi90=hi))

    cand = dm[dm.kind.isin(['nonlinear', 'density'])]
    contrast('check1_best_auc_minus_reference', cand.loc[cand.val_auc.idxmax(), 'arm'], 'lr_full_temp', ('auc',))
    contrast('check1_best_aurc_minus_reference', cand.loc[cand.aurc.idxmin(), 'arm'], 'lr_full_temp', ('aurc',))
    contrast('check1_best_ece_minus_reference', cand.loc[cand.ece.idxmin(), 'arm'], 'lr_full_temp', ('ece',))
    for fam in L.FAMILIES:
        contrast(f'check3_{fam}_with_minus_without_entangler', f'qdmc_{fam}_ent1', f'qdmc_{fam}_ent0', ('auc', 'ece', 'aurc'))
    qd = dm[dm.kind == 'quantum']
    qbest = qd.loc[qd.cv_auc.idxmax(), 'arm']
    cl = dm[dm.kind.isin(['nonlinear', 'density']) | (dm.arm == 'lr_full_temp')]
    for b in ['lr_full_temp', 'kde_12', 'dmkde_rff_12', 'rbf_svm_12']:
        contrast(f'descriptive_quantum_minus_{b}', qbest, b)
    contrast('descriptive_quantum_minus_best_classical_by_inner_folds', qbest, cl.loc[cl.cv_auc.idxmax(), 'arm'])
    cf = [dict(cell=cell, arm=n, **conformal(cal[n], ytr, prob[n], yva)) for n in ['lr_full_temp', 'kde_12', 'dmkde_rff_12', qbest]]
    picks = {fam: next(a['pick'] for a in arms if a['arm'] == f'qdmc_{fam}_ent1') for fam in L.FAMILIES}
    geo = geometry_rows(cell, T.F12, scales, picks, n_jobs)
    dg = pd.DataFrame(grid_rows)
    dg.insert(0, 'cell', cell)
    return dm, pd.DataFrame(con), pd.DataFrame(geo), dg, pd.DataFrame(cf)


# ----------------------------------------------------------------------------- shift-detection cell
def run_shift(cell, enc, target, n_jobs, smoke):
    co = np.load(f'{L.PRIV}/cohort_shift_{target}.npz')
    tr, vin, vood = co['tr'], co['vin'], co['vood']
    scales, ranks = L.SCALES, L.RANKS
    thin = (lambda v: v)
    if smoke:
        tr, vin, vood = tr[:600], vin[:300], vood[:300]
        scales, ranks = [0.5, 2.0], [16, 0]
        thin = (lambda v: v[::3])
    X = np.load(f'{L.S5W}/pool_{enc}.npz')['X'].astype(np.float64)
    (T, V), info = prep(X, tr, [np.r_[vin, vood]])
    del X
    yv = np.r_[np.zeros(len(vin), int), np.ones(len(vood), int)]         # 1 = shifted row
    grid_rows, sc = [], {}                                               # sc[(arm, config)] = support score (high = in distribution)
    t0 = time.time()

    def put(arm, kind, axes, g, s):
        s = np.nan_to_num(np.asarray(s, float), posinf=1e300, neginf=-1e300)
        sc[(arm, json.dumps(g))] = s
        grid_rows.append(dict(cell=cell, arm=arm, kind=kind, config=json.dumps(g), on_grid_edge=on_edge(g, axes),
                              ood_auroc=auc(yv, -s)))

    def maha(A, B):
        lw = LedoitWolf().fit(A)
        return -lw.mahalanobis(B)
    put('maha_full', 'reference', {}, {}, maha(T.Xs, V.Xs))
    put('maha_64', 'information', {}, {}, maha(T.P64, V.P64))
    put('maha_12', 'information', {}, {}, maha(T.F12, V.F12))
    ks = {'k': [1, 5, 20]}
    for nm, A, B in (('knn_full', T.Xs, V.Xs), ('knn_64', T.P64, V.P64)):
        d = NearestNeighbors(n_neighbors=20).fit(A).kneighbors(B)[0]
        for k in ks['k']:
            put(nm, 'density', ks, {'k': k}, -d[:, :k].mean(axis=1))
    ax = {'components': [2, 4] if smoke else [2, 4, 8]}
    for k in ax['components']:
        put('gmm_64', 'density', ax, {'components': k},
            GaussianMixture(k, covariance_type='full', reg_covar=1e-2, random_state=L.SEED).fit(T.P64).score_samples(V.P64))
    g12, g64 = 1.0 / (L.Q * T.F12.var()), 1.0 / 64.0
    for nm, A, B, gg in (('kde_12', T.F12, V.F12, g12), ('kde_64', T.P64, V.P64, g64)):
        D = euclidean_distances(B, A, squared=True)
        ax = {'gamma': thin([gg * 4.0 ** k for k in range(-3, 5)])}
        for g in ax['gamma']:
            put(nm, 'density', ax, {'gamma': g}, logsumexp(-g * D, axis=1))
    ax = {'gamma': thin([g64 * 4.0 ** k for k in range(-3, 2)])}
    for g in ax['gamma']:
        put('ocsvm_64', 'density', ax, {'gamma': g}, OneClassSVM(gamma=g, nu=0.1).fit(T.P64).decision_function(V.P64))
    put('iforest_64', 'density', {}, {}, IsolationForest(n_estimators=300, random_state=L.SEED).fit(T.P64).score_samples(V.P64))
    rk = sorted(ranks, key=lambda x: (x == 0, x))
    ax = {'gamma': thin([g12 * 4.0 ** k for k in range(-2, 4)]), 'rank': rk}
    for g in ax['gamma']:
        d = density_scores(L.rff_features(T.F12, g), [L.rff_features(V.F12, g)], ranks)
        for r in ranks:
            put('dmkde_rff_12', 'density', ax, {'gamma': g, 'rank': r}, d[r][0])
    print(f'  classical detectors done [{time.time() - t0:.0f}s]', flush=True)
    ax = {'scale': list(scales), 'rank': rk}
    for fam in L.FAMILIES:
        for ent in (1, 0):
            for s in scales:
                d = density_scores(L.states(fam, s, bool(ent), T.F12, n_jobs), [L.states(fam, s, bool(ent), V.F12, n_jobs)], ranks)
                for r in ranks:
                    put(f'qsupport_{fam}_ent{ent}', 'quantum' if ent else 'quantum_no_entangler', ax, {'scale': s, 'rank': r}, d[r][0])
            print(f'  qsupport_{fam}_ent{ent} done [{time.time() - t0:.0f}s]', flush=True)
    dg = pd.DataFrame(grid_rows)
    # best configuration of every arm on the validation rows (stated in the runbook: favours passing, same for every arm)
    best = dg.loc[dg.groupby('arm', sort=False).ood_auroc.idxmax()].copy()
    best['n_configs'] = best.arm.map(dg.groupby('arm').size())
    for k, v in info.items():
        best[k] = v
    best['n_train'], best['n_val_in_distribution'], best['n_val_shifted'] = len(tr), len(vin), len(vood)
    S = {r.arm: sc[(r.arm, r.config)] for r in best.itertuples()}
    allidx = np.arange(len(yv))
    con = []

    def contrast(label, a, b, k=0):
        fa, fb = (lambda i: auc(yv[i], -S[a][i])), (lambda i: auc(yv[i], -S[b][i]))
        lo, hi = boot(yv, fa, fb, L.SEED + 200 + k)
        con.append(dict(cell=cell, contrast=label, metric='ood_auroc', a=a, b=b, value_a=fa(allidx), value_b=fb(allidx),
                        diff=fa(allidx) - fb(allidx), lo90=lo, hi90=hi))
    cand = best[best.kind == 'density']
    cbest = cand.loc[cand.ood_auroc.idxmax(), 'arm']
    contrast('check1_best_density_minus_reference', cbest, 'maha_full')
    for fam in L.FAMILIES:
        contrast(f'check3_{fam}_with_minus_without_entangler', f'qsupport_{fam}_ent1', f'qsupport_{fam}_ent0')
    qd = best[best.kind == 'quantum']
    qbest = qd.loc[qd.ood_auroc.idxmax(), 'arm']
    for b in ['maha_full', 'maha_12', 'kde_12', 'dmkde_rff_12']:
        contrast(f'descriptive_quantum_minus_{b}', qbest, b)
    contrast('descriptive_quantum_minus_best_classical', qbest, cbest if best.set_index('arm').ood_auroc[cbest] >=
             best.set_index('arm').ood_auroc['maha_full'] else 'maha_full')
    picks = {fam: json.loads(best.set_index('arm').config[f'qsupport_{fam}_ent1'])['scale'] for fam in L.FAMILIES}
    geo = geometry_rows(cell, T.F12, scales, picks, n_jobs)
    return best, pd.DataFrame(con), pd.DataFrame(geo), dg, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['selftest', 'task'])
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.mode == 'selftest':
        rows = L.self_test()
        pd.DataFrame(rows, columns=['check', 'value', 'ok']).to_csv(os.path.join(L.HERE, 'circuit_check.csv'), index=False)
        bad = [r for r in rows if not r[2]]
        print(f'{len(rows)} checks, {len(bad)} failed', flush=True)
        raise SystemExit(1 if bad else 0)
    kind, target, enc = L.cells()[a.index]
    cell = f'{kind}_{target}_{enc}'
    out = os.path.join(L.PRIV, 'smoke') if a.smoke else os.path.join(L.HERE, 'cells')
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f'{out}/{cell}_done.json') and not a.smoke:
        print(f'{cell} already done', flush=True)
        return
    n_jobs = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    print(f'cell {cell} smoke {a.smoke} cpus {n_jobs}', flush=True)
    t0 = time.time()
    dm, con, geo, dg, cf = (run_clf if kind == 'clf' else run_shift)(cell, enc, target, n_jobs, a.smoke)
    for name, d in (('models', dm), ('contrasts', con), ('geometry', geo), ('grid', dg), ('conformal', cf)):
        if d is not None:
            d.to_csv(f'{out}/{cell}_{name}.csv', index=False)
    json.dump({'cell': cell, 'seconds': round(time.time() - t0), 'host': os.uname().nodename,
               'job': os.environ.get('SLURM_JOB_ID', '')}, open(f'{out}/{cell}_done.json', 'w'))
    print(f'{cell} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
