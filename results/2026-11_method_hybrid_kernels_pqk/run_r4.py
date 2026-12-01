#!/usr/bin/env python
"""
run_r4.py -- round 4 (7 Nov 2026) of issue #60: experiments L55, L56, L57, K09, T07, O08, W27, C13/S18 (scores store), D20, P23, M22b, X03.
Designs and readings are in RUNBOOK.md (written before any run). run_b.py is imported unchanged and wrapped; every mode writes its own parts_<mode>/ folder.

  python run_r4.py compute --mode l55 --model rad-dino --q 8 --seeds 0-3
Aggregates only in the repository; per-patient test scores of mode `scores` go to ~/orcd/pool/data_private/r4_scores/ (outside the repository; PhysioNet DUA).
"""
import argparse
import functools
import json
import os
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402  (installs the worktree data_prepare_cv)
import run_b as RB  # noqa: E402
from qml_exact import data, geometry, kernels  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score  # noqa: E402
from sklearn.metrics.pairwise import euclidean_distances  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

PRIVATE = os.path.expanduser('~/orcd/pool/data_private/r4_scores')
CUR = {}
CAP = {}
SCORE_METHODS = ['pqk_cv', 'fid_cv', 'rbf_cv', 'HB_alignf', 'C7t_alignf', 'HB_cv_select', 'C7t_cv_select', 'HB_cka_select', 'C7t_cka_select']


# ============================================================================ shared helpers
def prep(model, seed, q):
    X, y = RB.load_xy(model, seed, 'insurance')
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
    return Ftr, Fte, ytr, yte, folds


def common_of(model, q, seed, ytr, yte):
    return dict(model=model, q=q, seed=seed, label='insurance', planted='none', flip=0.10, ntrain=len(ytr), draw=0, n_test=len(yte), test_pos=int(yte.sum()))


def mkrow(common, method, family, K, ytr, yte, folds, detail=None, cv=None):
    r = RB.eval_full(K[0], ytr, K[1], yte, folds, thr=False)
    if cv is None:
        cv = RB.cv_auc(K[0], ytr, folds)
    return {**common, 'method': method, 'family': family, **r, 'cv_auc': cv, 'detail': json.dumps(detail) if detail else ''}


def median_off(D):
    return float(np.median(D[~np.eye(len(D), dtype=bool)]))


def pqk_gram(R, mult=1.0):
    D = 0.5 * euclidean_distances(R, squared=True)
    return np.exp(-mult * D / median_off(D))


def align(K, Yc, nY):
    Kc = geometry.centre(K)
    return float((Kc * Yc).sum() / (np.linalg.norm(Kc) * nY + 1e-300))


def sub_index(ytr, seed, m=600):
    rs = np.random.RandomState(4000 + seed)
    if len(ytr) <= m:
        return np.arange(len(ytr))
    pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    npos = int(round(m * len(pos) / len(ytr)))
    return np.sort(np.concatenate([rs.choice(pos, npos, replace=False), rs.choice(neg, m - npos, replace=False)]))


def label_gram(y):
    ypm = np.where(y == 1, 1.0, -1.0)
    Yc = geometry.centre(np.outer(ypm, ypm))
    return Yc, float(np.linalg.norm(Yc))


# ============================================================================ L55: learned multiple-kernel weights
LAMS = (0.0, 0.01, 0.1, 1.0)


def _am(Ks_sub, y_sub):
    Kc = [geometry.centre(K) for K in Ks_sub]
    ypm = np.where(y_sub == 1, 1.0, -1.0)
    Yc = geometry.centre(np.outer(ypm, ypm))
    a = np.array([float((k * Yc).sum()) for k in Kc])
    M = np.array([[float((ki * kj).sum()) for kj in Kc] for ki in Kc])
    M = M + 1e-8 * np.trace(M) / len(M) * np.eye(len(M))
    return a, M, float(np.linalg.norm(Yc))


def solve_w(a, M, nY, lam):
    m = len(a)

    def f(th):
        e = np.exp(th - th.max()); w = e / e.sum()
        s = float(np.sqrt(w @ M @ w))
        J = float(w @ a) / (s * nY)
        kl = float(np.sum(w * np.log(w * m + 1e-300)))
        gw = a / (s * nY) - float(w @ a) * (M @ w) / (s ** 3 * nY) - lam * (np.log(w * m + 1e-300) + 1.0)
        return -(J - lam * kl), -(w * (gw - float(w @ gw)))
    res = minimize(f, np.zeros(m), jac=True, method='L-BFGS-B')
    e = np.exp(res.x - res.x.max())
    return e / e.sum()


def mkl_weights(Ks, y_pm):
    """Learned simplex weights (alignment maximisation with a KL pull to uniform), lambda by inner 5-fold CV-AUC; weights of each fold learned on the fold-training rows only."""
    y01 = (np.asarray(y_pm) > 0).astype(int)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=1000).split(np.zeros(len(y01)), y01))
    sc = {lam: [] for lam in LAMS}
    for tr, va in folds:
        a, M, nY = _am([K[np.ix_(tr, tr)] for K in Ks], y01[tr])
        for lam in LAMS:
            w = solve_w(a, M, nY, lam)
            Ktr = sum(wi * K[np.ix_(tr, tr)] for wi, K in zip(w, Ks) if wi > 1e-12)
            Kva = sum(wi * K[np.ix_(va, tr)] for wi, K in zip(w, Ks) if wi > 1e-12)
            d = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Ktr, y01[tr]).decision_function(Kva)
            sc[lam].append(roc_auc_score(y01[va], d))
    best = None
    for lam in LAMS:                      # ascending; ties go to the larger lambda
        m_ = float(np.mean(sc[lam]))
        if best is None or m_ >= best[0]:
            best = (m_, lam)
    a, M, nY = _am(Ks, y01)
    w = solve_w(a, M, nY, best[1])
    LASTLAM.append(best[1])
    return w


LASTLAM = []


# ============================================================================ L56: supervised projections
def sup_split_prepare(kind):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    def f(X, y, q, seed):
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
        sc = StandardScaler().fit(X_tr)
        A, B = sc.transform(X_tr), sc.transform(X_te)
        if kind == 'pls':
            pls = PLSRegression(n_components=int(q), scale=False).fit(A, np.asarray(y_tr, float))
            Ftr, Fte = pls.transform(A), pls.transform(B)
        else:
            lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto').fit(A, y_tr)
            u = np.asarray(lda.scalings_)[:, 0]
            u = u / np.linalg.norm(u)
            ztr, zte = A @ u, B @ u
            Ar, Br = A - np.outer(ztr, u), B - np.outer(zte, u)
            pca = PCA(n_components=int(q) - 1, random_state=0).fit(Ar)
            Ftr = np.column_stack([ztr, pca.transform(Ar)])
            Fte = np.column_stack([zte, pca.transform(Br)])
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.vstack([Ftr, Fte]))
        assert np.isfinite(Ftr).all() and np.isfinite(Fte).all()
        return np.asarray(mm.transform(Ftr), float), np.asarray(mm.transform(Fte), float), np.asarray(y_tr), np.asarray(y_te)
    return f


# ============================================================================ K09: more learners
def krr_rows(common, ytr, yte, folds):
    from sklearn.kernel_ridge import KernelRidge
    rows = []
    ypm = np.where(ytr == 1, 1.0, -1.0)
    sw = np.where(ytr == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean()))
    for m in ('fid_cv', 'pqk_cv', 'rbf_cv', 'HB_alignf', 'C7t_alignf'):
        if m not in CAP:
            continue
        Ktr, Kte = CAP[m]
        best = None
        for al in (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0):
            o = np.zeros(len(ytr))
            for tr, va in folds:
                o[va] = KernelRidge(alpha=al, kernel='precomputed').fit(Ktr[np.ix_(tr, tr)], ypm[tr], sample_weight=sw[tr]).predict(Ktr[np.ix_(va, tr)])
            s = float(roc_auc_score(ytr, o))
            if best is None or s > best[0]:
                best = (s, al)
        d = KernelRidge(alpha=best[1], kernel='precomputed').fit(Ktr, ypm, sample_weight=sw).predict(Kte)
        rows.append({**common, 'method': f'krr_{m}', 'family': 'learner', 'f1': float(f1_score(yte, (d > 0).astype(int), zero_division=0)), 'auc': float(roc_auc_score(yte, d)),
                     'acc': float(accuracy_score(yte, (d > 0).astype(int))), 'npp': int((d > 0).sum()), 'cv_auc': best[0], 'detail': json.dumps({'alpha': best[1]})})
    return rows


def mlp_xgb_rows(common, Ftr, Fte, ytr, yte, folds, seed):
    from sklearn.neural_network import MLPClassifier
    sys.path.insert(0, os.path.expanduser('~/orcd/pool/envs/xgb_pkg'))      # XGBoost 2.1.4 installed with pip --target (as for run_xgb.py); the shared environment is untouched
    from xgboost import XGBClassifier
    rows = []

    def row(name, d, pred, cv, det):
        return {**common, 'method': name, 'family': 'learner', 'f1': float(f1_score(yte, pred, zero_division=0)), 'auc': float(roc_auc_score(yte, d)), 'acc': float(accuracy_score(yte, pred)),
                'npp': int(pred.sum()), 'cv_auc': cv, 'detail': json.dumps(det)}
    best = None
    for hl in ((32,), (64, 32)):
        for al in (1e-4, 1e-2, 0.1):
            o = np.zeros(len(ytr))
            for tr, va in folds:
                c = MLPClassifier(hidden_layer_sizes=hl, alpha=al, early_stopping=True, max_iter=500, random_state=seed).fit(Ftr[tr], ytr[tr])
                o[va] = c.predict_proba(Ftr[va])[:, 1]
            s = float(roc_auc_score(ytr, o))
            if best is None or s > best[0]:
                best = (s, hl, al)
    c = MLPClassifier(hidden_layer_sizes=best[1], alpha=best[2], early_stopping=True, max_iter=500, random_state=seed).fit(Ftr, ytr)
    rows.append(row('mlp', c.predict_proba(Fte)[:, 1], c.predict(Fte).astype(int), best[0], {'hidden': list(best[1]), 'alpha': best[2]}))
    rs = np.random.RandomState(7000 + seed)
    spw = float((1 - ytr.mean()) / ytr.mean())
    best = None
    for _ in range(30):
        p = dict(n_estimators=int(rs.randint(100, 401)), max_depth=int(rs.randint(2, 9)), learning_rate=float(np.exp(rs.uniform(np.log(0.01), np.log(0.3)))), subsample=float(rs.uniform(0.5, 1.0)),
                 colsample_bytree=float(rs.uniform(0.5, 1.0)), min_child_weight=float(rs.randint(1, 11)), reg_lambda=float(np.exp(rs.uniform(np.log(0.1), np.log(10.0)))))
        o = np.zeros(len(ytr))
        for tr, va in folds:
            o[va] = XGBClassifier(**p, n_jobs=4, tree_method='hist', scale_pos_weight=spw, random_state=seed, verbosity=0).fit(Ftr[tr], ytr[tr]).predict_proba(Ftr[va])[:, 1]
        s = float(roc_auc_score(ytr, o))
        if best is None or s > best[0]:
            best = (s, p)
    c = XGBClassifier(**best[1], n_jobs=4, tree_method='hist', scale_pos_weight=spw, random_state=seed, verbosity=0).fit(Ftr, ytr)
    rows.append(row('xgb_big', c.predict_proba(Fte)[:, 1], c.predict(Fte).astype(int), best[0], best[1]))
    return rows


def k09_post(rows, model, q, seed, ctx):
    common = common_of(model, q, seed, ctx['ytr'], ctx['yte'])
    new = krr_rows(common, ctx['ytr'], ctx['yte'], ctx['folds']) + mlp_xgb_rows(common, ctx['Ftr'], ctx['Fte'], ctx['ytr'], ctx['yte'], ctx['folds'], seed)
    allr = rows + new
    names = ['linear', 'rbf_scale', 'rbf_cv', 'C7_avg', 'C7_cka_select', 'C7_cv_select', 'C7_alignf', 'C7_cvgrid', 'gb', 'rf', 'lr', 'krr_rbf_cv', 'mlp', 'xgb_big']
    have = {r['method']: r for r in allr if r['seed'] == seed}
    cvv = {m: have[m]['cv_auc'] for m in names if m in have and have[m].get('cv_auc') is not None and not np.isnan(have[m]['cv_auc'])}
    bm = max(cvv, key=cvv.get)
    new.append({**common, 'method': 'bar2_cvsel', 'family': 'bar', **{k: have[bm][k] for k in ('f1', 'auc', 'acc', 'npp')}, 'cv_auc': cvv[bm], 'detail': bm})
    return new


# ============================================================================ captures (K09, scores)
def install_capture(names, score_store=False):
    orig = RB.eval_full
    orig_split = data.split_and_prepare

    def sp(X, y, q, seed):
        out = orig_split(X, y, q, seed)
        CAP.setdefault('_F', (out[0], out[1]))
        return out
    data.split_and_prepare = sp

    def ev(Ktr, ytr, Kte, yte, folds, thr=True, cgrid=False):
        r = orig(Ktr, ytr, Kte, yte, folds, thr=thr, cgrid=cgrid)
        CAP['_y'] = (ytr, yte, folds)
        m = sys._getframe(1).f_locals.get('method')
        if m in names:
            CAP[m] = (Ktr, Kte)
            if score_store:
                dec = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Ktr, ytr).decision_function(Kte)
                oof = RB.oof_scores(Ktr, ytr, folds)
                lr = LogisticRegression(C=1e6).fit(oof[:, None], ytr)
                CAP.setdefault('_S', {})[m] = (dec, lr.predict_proba(dec[:, None])[:, 1])
        return r
    RB.eval_full = ev


def write_scores(model, q, seed, ctx):
    os.makedirs(PRIVATE, exist_ok=True)
    meta = pd.read_parquet(data.model_path(model, seed), columns=['subject_id', 'gender', 'age_at_study', 'new_insurance_type'])
    ok = meta.new_insurance_type.notna().to_numpy()
    m = meta[ok].reset_index(drop=True)
    yall = (m.new_insurance_type.astype(str) == 'Private').astype(int).to_numpy()
    idx = np.arange(len(m))
    _, itmp, _, ytmp = train_test_split(idx, yall, test_size=0.2, stratify=yall, random_state=seed)
    _, ite, _, yte_chk = train_test_split(itmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    if CUR.get('temporal'):
        raise RuntimeError('scores store is for the random split only')
    assert len(ite) == len(ctx['yte']) and (yall[ite] == ctx['yte']).all(), 'test rows of the metadata do not match the run'
    d = dict(y=ctx['yte'], subject=m.subject_id.to_numpy()[ite].astype(str), gender=m.gender.astype(str).to_numpy()[ite], age=m.age_at_study.astype(float).to_numpy()[ite])
    for k, (dec, prob) in CAP['_S'].items():
        d['dec_' + k], d['prob_' + k] = dec, prob
    np.savez_compressed(os.path.join(PRIVATE, f'{model}_q{q}_s{seed}.npz'), **d)


# ============================================================================ X03 temporal split
def temporal_split(X, y, seed):
    meta = pd.read_parquet(data.model_path(CUR['model'], seed), columns=['new_insurance_type', 'anchor_year_group'])
    ok = meta.new_insurance_type.notna().to_numpy()
    g = meta.anchor_year_group[ok].astype(str).to_numpy()
    assert len(g) == len(X), (len(g), len(X))
    tr = np.isin(g, ['2008 - 2010', '2011 - 2013'])
    te = g == '2014 - 2016'
    return X[tr], y[tr], X[:0], y[:0], X[te], y[te]


# ============================================================================ L57: per-feature bandwidth
def sv(A, q):
    return kernels.statevectors_chunked(A)


def fid_gram_s(F, s, q):
    p = kernels.statevectors_chunked(F * s)
    K = kernels.gram_abs2(p, p)
    np.fill_diagonal(K, 1.0)
    return K


def bloch_s(F, s, q):
    return kernels.Sim(q).bloch(kernels.statevectors_chunked(F * s))


def coord_search(gram_fn, Fsub, Yc, nY, q):
    s = np.ones(q)
    best = align(gram_fn(Fsub, s), Yc, nY)
    for _ in range(2):
        for i in range(q):
            if s[i] == 0.0:
                continue
            cur, bi = s[i], None
            for f in (0.0, 0.25, 0.5, 2.0):
                s2 = s.copy(); s2[i] = cur * f
                if not s2.any():
                    continue
                a = align(gram_fn(Fsub, s2), Yc, nY)
                if a > best + 1e-4 and (bi is None or a > bi[0]):
                    bi = (a, s2[i])
            if bi is not None:
                best, s[i] = bi
    return s, best


def l57_seed(model, q, seed):
    t0 = time.time()
    Ftr, Fte, ytr, yte, folds = prep(model, seed, q)
    common = common_of(model, q, seed, ytr, yte)
    sub = sub_index(ytr, seed)
    Yc, nY = label_gram(ytr[sub])
    rows = []
    # fidelity
    s, a_fit = coord_search(lambda F, s_: fid_gram_s(F, s_, q), Ftr[sub], Yc, nY, q)
    best = None
    for g in (1.0, 0.5, 0.25, 0.125):
        Ptr = kernels.statevectors_chunked(Ftr * (g * s)); Pte = kernels.statevectors_chunked(Fte * (g * s))
        Ktr, Kte = kernels.gram_abs2(Ptr, Ptr), kernels.gram_abs2(Pte, Ptr)
        np.fill_diagonal(Ktr, 1.0)
        sc = RB.cv_auc(Ktr, ytr, folds)
        if best is None or sc > best[0]:
            best = (sc, g, Ktr, Kte)
    rows.append(mkrow(common, 'fid_ard', 'quantum', s1.scale_pair(best[2], best[3]), ytr, yte, folds, {'scales': [round(float(x), 3) for x in s], 'g': best[1], 'kta_sub': a_fit, 'off': int((s == 0).sum())}, cv=best[0]))
    # projected
    s, a_fit = coord_search(lambda F, s_: pqk_gram(bloch_s(F, s_, q)), Ftr[sub], Yc, nY, q)
    best = None
    for g in (1.0, 0.5, 0.25, 0.125):
        Rtr, Rte = bloch_s(Ftr, g * s, q), bloch_s(Fte, g * s, q)
        for m in s1.PQK_MULTS:
            a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
            sc = RB.cv_auc(a_, ytr, folds)
            if best is None or sc > best[0]:
                best = (sc, g, m, a_, b_)
    rows.append(mkrow(common, 'pqk_ard', 'quantum', s1.scale_pair(best[3], best[4]), ytr, yte, folds, {'scales': [round(float(x), 3) for x in s], 'g': best[1], 'mult': best[2], 'kta_sub': a_fit, 'off': int((s == 0).sum())}, cv=best[0]))
    # RBF
    def rbf_fn(F, s_):
        Fs = F * s_
        D = euclidean_distances(Fs, squared=True)
        return np.exp(-D / max(median_off(D), 1e-12))
    s, a_fit = coord_search(rbf_fn, Ftr[sub], Yc, nY, q)
    s = s / np.sqrt(np.mean(s ** 2))
    g_ = kernels.gamma_scale(Ftr)
    best = None
    for m in [1 / 16, 0.5, 0.25, 1.0, 2.0, 4.0, 16.0, 1 / 64, 1 / 256]:
        Ktr, Kte = kernels.rbf_kernels(Ftr * s, Fte * s, m * g_)
        sc = RB.cv_auc(Ktr, ytr, folds)
        if best is None or sc > best[0]:
            best = (sc, m, Ktr, Kte)
    rows.append(mkrow(common, 'rbf_ard', 'classical', s1.scale_pair(best[2], best[3]), ytr, yte, folds, {'scales': [round(float(x), 3) for x in s], 'mult': best[1], 'kta_sub': a_fit, 'off': int((s < 1e-9).sum())}, cv=best[0]))
    print(f'{model} q={q} seed={seed} l57 ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows, []


# ============================================================================ T07: trainable circuit
def hwe_open(sim, A, reps=2):
    n = A.shape[1]
    psi = sim.zero(A.shape[0])
    for _ in range(reps):
        for k in range(n):
            psi = sim.apply_1q(psi, k, sim.ry(A[:, k]))
        for k in range(n - 1):
            psi = sim.cz(psi, k, k + 1)
    for k in range(n):
        psi = sim.apply_1q(psi, k, sim.ry(A[:, k]))
    return psi


def sv_open(sim, A, rows=kernels.ROWS):
    out = np.empty((A.shape[0], sim.D), dtype=np.complex128)
    for a in range(0, A.shape[0], rows):
        out[a:a + rows] = hwe_open(sim, A[a:a + rows])
    return out


def bloch_open(sim, A):
    psi = sv_open(sim, A)
    return np.concatenate([sim.bloch(psi[a:a + kernels.ROWS]) for a in range(0, len(psi), kernels.ROWS)])


def spsa(obj, th0, rng, iters=60):
    th = th0.copy()
    cands = [(obj(th), th.copy())]
    for k in range(iters):
        ak, ck = 0.2 / (k + 1) ** 0.602, 0.1 / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], size=len(th))
        g = (obj(th + ck * d) - obj(th - ck * d)) / (2 * ck) * d
        th = th + ak * g
        if (k + 1) % 10 == 0:
            cands.append((obj(th), th.copy()))
    return max(cands, key=lambda t: t[0])[1]


def sim_tools(q):
    """(gram(A, B) fidelity Gram, bloch(A)) of the open-chain hwe circuit with two repetitions: exact statevector for q <= 12, matrix product state (bond dimension 4, exact) above."""
    if q <= 12:
        sim = kernels.Sim(q)
        return (lambda A, B=None: kernels.gram_abs2(sv_open(sim, A), sv_open(sim, A if B is None else B))), (lambda A: bloch_open(sim, A))
    import mps_general as MG
    workers = None

    def gram(A, B=None):
        Ta, w = MG.build(A, 'hwe', 2, 4)
        assert w < 1e-9
        if B is None:
            return MG.fidelity_gram(Ta, Ta)
        Tb, w2 = MG.build(B, 'hwe', 2, 4)
        assert w2 < 1e-9
        return MG.fidelity_gram(Ta, Tb)

    def bl(A):
        Ta, w = MG.build(A, 'hwe', 2, 4)
        assert w < 1e-9
        return MG.bloch(Ta)
    return gram, bl


def t07_seed(model, q, seed):
    t0 = time.time()
    Ftr, Fte, ytr, yte, folds = prep(model, seed, q)
    common = common_of(model, q, seed, ytr, yte)
    gram, blo = sim_tools(q)
    sub = sub_index(ytr, seed, 400)
    Yc, nY = label_gram(ytr[sub])
    rng = np.random.RandomState(6000 + seed)

    def A_of(th, F, c=1.0):
        return c * (F * th[:q] + th[q:])

    def fid_obj(th):
        return align(gram(A_of(th, Ftr[sub])), Yc, nY)

    def pqk_obj(th):
        return align(pqk_gram(blo(A_of(th, Ftr[sub]))), Yc, nY)
    th0 = np.concatenate([np.ones(q), np.zeros(q)])
    thR = np.concatenate([rng.normal(1.0, 0.5, q), rng.uniform(-np.pi / 2, np.pi / 2, q)])
    thF = spsa(fid_obj, th0, np.random.RandomState(6100 + seed))
    thP = spsa(pqk_obj, th0, np.random.RandomState(6200 + seed))
    rows = []

    def tune_fid(th, name):
        best = None
        for c in (1.0, 0.5, 0.25, 0.125):
            Ktr = gram(A_of(th, Ftr, c))
            Kte = gram(A_of(th, Fte, c), A_of(th, Ftr, c))
            np.fill_diagonal(Ktr, 1.0)
            sc = RB.cv_auc(Ktr, ytr, folds)
            if best is None or sc > best[0]:
                best = (sc, c, Ktr, Kte)
        rows.append(mkrow(common, name, 'quantum', s1.scale_pair(best[2], best[3]), ytr, yte, folds, {'c': best[1]}, cv=best[0]))

    def tune_pqk(th, name):
        best = None
        for c in (1.0, 0.5, 0.25, 0.125):
            Rtr, Rte = blo(A_of(th, Ftr, c)), blo(A_of(th, Fte, c))
            for m in s1.PQK_MULTS:
                a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
                sc = RB.cv_auc(a_, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, c, m, a_, b_)
        rows.append(mkrow(common, name, 'quantum', s1.scale_pair(best[3], best[4]), ytr, yte, folds, {'c': best[1], 'mult': best[2]}, cv=best[0]))
    tune_fid(thF, 'fidT'); tune_fid(th0, 'fidU'); tune_fid(thR, 'fidR')
    tune_pqk(thP, 'pqkT'); tune_pqk(th0, 'pqkU'); tune_pqk(thR, 'pqkR')
    print(f'{model} q={q} seed={seed} t07 ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows, []


# ============================================================================ O08: richer observables
PAU = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]


def window_features(psi, n):
    """All non-identity Paulis supported inside a window of three adjacent qubits, each once: (S, 3n + 9(n-1) + 9(n-2) + 27(n-2)).  Qubit k is bit n-1-k (most significant first)."""
    S = psi.shape[0]
    seen, cols = set(), []
    import itertools
    pats = [p for p in itertools.product(range(4), repeat=3) if any(p)]
    mats = {p: np.kron(np.kron(PAU[p[0]], PAU[p[1]]), PAU[p[2]]) for p in pats}
    for i in range(n - 2):
        P = psi.reshape(S, 2 ** i, 8, 2 ** (n - i - 3))
        rho = np.einsum('slar,slbr->sab', P, P.conj())
        for p in pats:
            key = tuple((i + j, l) for j, l in enumerate(p) if l)
            if key in seen:
                continue
            seen.add(key)
            cols.append(np.einsum('sab,ba->s', rho, mats[p]).real)
    return np.column_stack(cols)


def random_pauli_features(psi, n, seed, M=200):
    S, D = psi.shape
    rs = np.random.RandomState(91000 + seed)
    idx = np.arange(D)
    bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).T.astype(np.int64)
    out = np.empty((S, M))
    pc = psi.conj()
    for j in range(M):
        w = int(rs.choice([1, 2, 3]))
        sup = sorted(rs.choice(n, w, replace=False).tolist())
        let = rs.randint(1, 4, size=w)
        xm = sum((1 << (n - 1 - k)) for k, l in zip(sup, let) if l in (1, 2))
        zk = [k for k, l in zip(sup, let) if l in (2, 3)]
        ny = int(sum(l == 2 for l in let))
        sign = 1 - 2 * (bits[zk].sum(0) & 1) if zk else np.ones(D)
        v = (pc[:, idx ^ xm] * psi * sign[None, :]).sum(1) * (1j ** (ny % 4))
        out[:, j] = v.real
    return out


def o08_seed(model, q, seed):
    t0 = time.time()
    Ftr, Fte, ytr, yte, folds = prep(model, seed, q)
    common = common_of(model, q, seed, ytr, yte)
    rule = 1.0 / np.sqrt(q / 16.0)
    scales = [1.0, 0.5, 0.25, 0.125, rule]
    mults = list(s1.PQK_MULTS) + [0.0625, 0.125]
    sets = {'pqk1_cv': lambda psi: kernels.Sim(q).bloch(psi), 'pqk3_cv': lambda psi: window_features(psi, q), 'pqkR_cv': lambda psi: random_pauli_features(psi, q, seed)}
    best = {k: None for k in sets}
    for b in scales:
        ptr, pte = kernels.statevectors_chunked(b * Ftr), kernels.statevectors_chunked(b * Fte)
        for name, fn in sets.items():
            if name == 'pqk1_cv':
                Rtr = np.concatenate([fn(ptr[a:a + kernels.ROWS]) for a in range(0, len(ptr), kernels.ROWS)])
                Rte = np.concatenate([fn(pte[a:a + kernels.ROWS]) for a in range(0, len(pte), kernels.ROWS)])
            else:
                Rtr, Rte = fn(ptr), fn(pte)
            for m in mults:
                a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
                sc = RB.cv_auc(a_, ytr, folds)
                if best[name] is None or sc > best[name][0]:
                    best[name] = (sc, b, m, a_, b_, Rtr.shape[1])
    rows = []
    for name, bt in best.items():
        rows.append(mkrow(common, name, 'quantum', s1.scale_pair(bt[3], bt[4]), ytr, yte, folds, {'scale': bt[1], 'mult': bt[2], 'nfeat': bt[5]}, cv=bt[0]))
    print(f'{model} q={q} seed={seed} o08 ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows, []


# ============================================================================ P23: precision of the high-qubit kernels
def site_np(F, dt, cdt):
    half = (F.T / dt(2)).astype(dt)
    c, s = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half.astype(dt)).astype(cdt), np.exp(1j * half.astype(dt)).astype(cdt)
    r2 = np.sqrt(dt(2))
    phi0 = (c * e_m - s * e_p) / r2
    phi1 = (s * e_m + c * e_p) / r2
    return phi0, phi1, e_m


def overlap_ld(A, B):
    """|<a_i|b_j>|^2 in extended precision for all pairs (same recursion as kernels.mps_overlap_block)."""
    dt, cdt = np.longdouble, np.clongdouble
    pa0, pa1, za = site_np(A, dt, cdt)
    pb0, pb1, zb = site_np(B, dt, cdt)
    n = pa0.shape[0]
    shape = (A.shape[0], B.shape[0])
    v0 = np.ones(shape, dtype=cdt); v1 = np.zeros(shape, dtype=cdt)
    for k in range(n):
        w0 = np.conj(pa0[k])[:, None] * pb0[k][None, :]
        w1 = np.conj(pa1[k])[:, None] * pb1[k][None, :]
        u0 = np.conj(za[k])[:, None] * zb[k][None, :]
        t0 = v0 * w0 + v1 * w1
        t1 = v0 * w1 + v1 * w0
        v0 = u0 * t0
        v1 = np.conj(u0) * t1
    return (np.abs(v0 + v1) ** 2).astype(np.longdouble)


def overlap_pair(a, b, mode):
    """One pair, scalar recursion; mode 'mp' (50 digits) or 'logf' (float64 with running rescaling, returns log|overlap|^2)."""
    n = len(a)
    if mode == 'mp':
        import mpmath as mp
        mp.mp.dps = 50
        v0, v1 = mp.mpf(1), mp.mpf(0)
        for k in range(n):
            def site(t):
                h = mp.mpf(float(t)) / 2
                c, s = mp.cos(h), mp.sin(h)
                em, ep = mp.expjpi(-h / mp.pi), mp.expjpi(h / mp.pi)
                r2 = mp.sqrt(2)
                return (c * em - s * ep) / r2, (s * em + c * ep) / r2, em
            pa0, pa1, za = site(a[k]); pb0, pb1, zb = site(b[k])
            w0 = mp.conj(pa0) * pb0; w1 = mp.conj(pa1) * pb1; u0 = mp.conj(za) * zb
            t0 = v0 * w0 + v1 * w1; t1 = v0 * w1 + v1 * w0
            v0 = u0 * t0; v1 = mp.conj(u0) * t1
        return abs(v0 + v1) ** 2
    pa0, pa1, za = site_np(a[None, :], np.float64, np.complex128)
    pb0, pb1, zb = site_np(b[None, :], np.float64, np.complex128)
    v0, v1, logs = 1.0 + 0j, 0j, 0.0
    for k in range(n):
        w0 = np.conj(pa0[k, 0]) * pb0[k, 0]; w1 = np.conj(pa1[k, 0]) * pb1[k, 0]; u0 = np.conj(za[k, 0]) * zb[k, 0]
        t0 = v0 * w0 + v1 * w1; t1 = v0 * w1 + v1 * w0
        v0 = u0 * t0; v1 = np.conj(u0) * t1
        m = max(abs(v0), abs(v1))
        if m > 0:
            v0, v1 = v0 / m, v1 / m; logs += np.log(m)
    return 2 * (logs + np.log(abs(v0 + v1)))


def p23_cell(model, q, seed, beta):
    import mpmath as mp
    Ftr, Fte, ytr, yte, folds = prep(model, seed, q)
    F = beta * Ftr[:600]
    Ka = kernels.mps_kernel(F, F, workers=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')), round8=False)
    Kb = overlap_ld(F, F)
    rs = np.random.RandomState(23000 + seed)
    off = np.argwhere(~np.eye(600, dtype=bool))
    pick = off[rs.choice(len(off), 300, replace=False)]
    small = np.argsort(np.where(np.eye(600, dtype=bool), np.inf, Ka), axis=None)[:100]
    pairs = np.vstack([pick, np.column_stack(np.unravel_index(small, Ka.shape))])
    ea, eb, ed, mins = [], [], [], []
    for i, j in pairs:
        ref = overlap_pair(F[i], F[j], 'mp')
        lg = overlap_pair(F[i], F[j], 'logf')
        if ref == 0:
            continue
        rf = float(mp.log(ref))
        ea.append(abs(float(Ka[i, j]) - float(ref)) / float(ref) if Ka[i, j] > 0 else 1.0)
        eb.append(float(abs(mp.mpf(str(Kb[i, j])) - ref) / ref))
        ed.append(abs(float(mp.expm1(lg - rf))) if np.isfinite(lg) else 1.0)
        mins.append(float(ref))
    y = ytr[:600]
    out = {}
    for nm, K in (('f64', Ka), ('ld', Kb.astype(np.float64))):
        Ktr, Kte = K[:400, :400].copy(), K[400:, :400]
        np.fill_diagonal(Ktr, 1.0)
        out[nm] = float(roc_auc_score(y[400:], SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Ktr, y[:400]).decision_function(Kte)))
    off_a = Ka[~np.eye(600, dtype=bool)]
    return dict(model=model, q=q, seed=seed, beta=beta, min_entry=float(off_a.min()), median_entry=float(np.median(off_a)), n_pairs=len(ea), med_relerr_f64=float(np.median(ea)), max_relerr_f64=float(np.max(ea)),
                med_relerr_ld=float(np.median(eb)), max_relerr_ld=float(np.max(eb)), med_relerr_log=float(np.median(ed)), max_relerr_log=float(np.max(ed)), min_ref_entry=float(np.min(mins)),
                auc_f64=out['f64'], auc_ld=out['ld'], auc_diff=abs(out['f64'] - out['ld']))


# ============================================================================ driver
def setup(mode, a):
    if mode == 'l55':
        RB.alignf_weights = mkl_weights
    elif mode in ('l56_pls', 'l56_lda'):
        data.split_and_prepare = sup_split_prepare('pls' if mode.endswith('pls') else 'lda')
    elif mode == 'k09':
        install_capture(['fid_cv', 'pqk_cv', 'rbf_cv', 'HB_alignf', 'C7t_alignf'])
    elif mode == 'scores':
        install_capture(SCORE_METHODS, score_store=True)
    elif mode == 'm22b':
        orig = data.data_prepare_cv
        data.data_prepare_cv = lambda n_dim, tr, te, fix_leakage=False, pi_angles=False: orig(n_dim, tr, te, fix_leakage=True, pi_angles=pi_angles)
    elif mode == 'x03':
        data.split_like_qsvm = temporal_split
    elif mode == 'w27':
        RB.BETAS = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 'rule', 0.0625, 0.03125, 1.0 / 64]
        import run_b_review as RV
        RV.install('b27')
    elif mode in ('d20_first', 'd20_last'):
        os.environ['TB_DIR'] = 'first' if mode.endswith('first') else 'last'


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    out = os.path.join(HERE, 'parts_' + a.mode)
    os.makedirs(out, exist_ok=True)
    setup(a.mode, a)
    if a.mode == 'w27':
        import run_b_review as RV
        ns = SimpleNamespace(mode='b27', model=a.model, q=a.q, seeds=a.seeds, label='insurance', planted='none', ntrain=0, draw=0, flip=0.10, out=out)
        RV.compute(ns)
        return
    ns = SimpleNamespace(label='insurance', planted='none', ntrain=0, draw=0, flip=0.10)
    one = RB.one_seed
    if a.mode.startswith('d20'):
        import run_b_tb as RBT
        one = RBT.one_seed
    for s in seeds:
        tag = f'{a.model}_q{a.q}_insurance_none_n0_d0_s{s}'
        path = os.path.join(out, f'res_{tag}.csv')
        if os.path.exists(path):
            print('already done', tag, flush=True)
            continue
        CAP.clear(); LASTLAM.clear(); CUR['model'] = a.model
        if a.mode == 'l57':
            rows, geo = l57_seed(a.model, a.q, s)
        elif a.mode == 't07':
            rows, geo = t07_seed(a.model, a.q, s)
        elif a.mode == 'o08':
            rows, geo = o08_seed(a.model, a.q, s)
        elif a.mode == 'p23':
            rows = [p23_cell(a.model, a.q, s, b) for b in (1.0, 0.25)]
            geo = []
        else:
            rows, geo = one(a.model, a.q, s, ns)
            if a.mode == 'k09':
                y_, yte_, folds_ = CAP['_y']
                F_ = CAP['_F']
                rows = rows + k09_post(rows, a.model, a.q, s, dict(ytr=y_, yte=yte_, folds=folds_, Ftr=F_[0], Fte=F_[1]))
            if a.mode == 'scores':
                y_, yte_, folds_ = CAP['_y']
                write_scores(a.model, a.q, s, dict(yte=yte_))
            if a.mode == 'l55' and LASTLAM:
                for r_ in rows:
                    r_['lam_median'] = float(np.median(LASTLAM))
        if not rows:
            continue
        if geo:
            pd.DataFrame(geo).to_csv(os.path.join(out, f'geo_{tag}.csv'), index=False)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--mode', required=True, choices=['l55', 'l56_pls', 'l56_lda', 'l57', 'k09', 't07', 'o08', 'w27', 'scores', 'd20_first', 'd20_last', 'p23', 'm22b', 'x03'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    compute(ap.parse_args())
