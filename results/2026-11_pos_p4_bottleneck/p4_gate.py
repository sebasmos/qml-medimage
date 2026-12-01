#!/usr/bin/env python
"""p4_gate.py -- stage 1 (pre-screening gate) of results/2026-11_pos_p4_bottleneck (RUNBOOK.md).

  python p4_gate.py selftest                 circuit, feature and gradient checks on random inputs -> circuit_check.csv
  python p4_gate.py task --index I [--smoke] one encoder and finding: every training size and draw -> parts/*.csv

Every supervised step (standardisation, PLS start value, training of the projection and of the rotation scales) is fitted on
the rows a model is trained on: inside each inner fold for model selection, on the whole training draw for the validation score.
Per-row scores go to PRIV (cluster only).  Nothing per row is printed."""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.linalg as sla
import torch
from joblib import Parallel, delayed, parallel_backend
from scipy.stats import rankdata
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import p4_lib as L

warnings.filterwarnings('ignore', category=ConvergenceWarning)
CAP = 2_000_000
C_SVM = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
LAM_REL = 1e-2


def auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def score_of(clf, X):
    return clf.decision_function(X) if hasattr(clf, 'decision_function') else clf.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------- classical models on the full embedding
def _fit_score(make, p, Xa, ya, Xb):
    clf = make(p).fit(Xa, ya)
    it = int(np.max(getattr(clf[-1], 'n_iter_', 0)))
    return score_of(clf, Xb), it


def tune_feature(name, make, grid, axes, Xtr, ytr, fold, Xva, yva, n_jobs, cap=None):
    """Inner AUC = mean over the three pinned folds; first maximum wins.  Scaler and PCA are steps of the pipeline (fit rows only)."""
    t = time.time()
    jobs = [(g, k) for g in grid for k in range(3)]
    with parallel_backend('loky', inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(make, g, Xtr[fold != k], ytr[fold != k], Xtr[fold == k]) for g, k in jobs)
    cv = np.array([auc(ytr[fold == k], r[0]) for (g, k), r in zip(jobs, res)]).reshape(len(grid), 3).mean(1)
    i = int(np.argmax(cv))
    s, it = _fit_score(make, grid[i], Xtr, ytr, Xva)
    row = {'arm': name, 'inner_auc': float(cv[i]), 'val_auc': auc(yva, s), 'pick': json.dumps(grid[i], default=str),
           'n_configs': len(grid), 'cv_fits_capped': int(sum(r[1] >= cap for r in res)) if cap else 0, 'cv_fits': len(jobs),
           'pick_capped': int(bool(cap) and it >= cap)}
    for ax in axes:
        vals = sorted(set(g[ax] for g in grid))
        row[f'edge_{ax}'] = 'low' if grid[i][ax] == vals[0] else ('high' if grid[i][ax] == vals[-1] else 'no')
    row['pick_on_edge'] = int(any(row[f'edge_{ax}'] != 'no' for ax in axes))
    row['sec'] = round(time.time() - t, 1)
    return row, s


def classical_arms(Xtr, ytr, fold, Xva, yva, n_jobs, smoke):
    out, sc = [], {}
    seed = L.SEED
    D = Xtr.shape[1]
    npc = 32

    def add(name, make, grid, axes, cap=None):
        row, s = tune_feature(name, make, grid, axes, Xtr, ytr, fold, Xva, yva, n_jobs, cap)
        out.append(row)
        sc[name] = s
        print(f"    {name}: inner {row['inner_auc']:.4f} val {row['val_auc']:.4f} [{row['sec']}s]", flush=True)

    cut = (lambda g: g[::3]) if smoke else (lambda g: g)
    sc_ = lambda: StandardScaler()
    pc_ = lambda: PCA(n_components=npc, svd_solver='full')
    add('lr_full', lambda p: make_pipeline(sc_(), LogisticRegression(C=p['C'], max_iter=5000, class_weight='balanced')),
        cut([{'C': 10.0 ** e} for e in range(-6, 2)]), ['C'])
    add('rbf_full', lambda p: make_pipeline(sc_(), SVC(kernel='rbf', C=p['C'], gamma=p['gamma'], class_weight='balanced', max_iter=CAP,
                                                      random_state=seed)),
        cut([{'C': C, 'gamma': (1.0 / D) * 4.0 ** j} for C in C_SVM for j in range(-3, 3)]), ['C', 'gamma'], CAP)
    add('poly_p32', lambda p: make_pipeline(sc_(), pc_(), SVC(kernel='poly', degree=p['degree'], coef0=1.0, gamma=p['gamma'], C=p['C'],
                                                              class_weight='balanced', max_iter=CAP, random_state=seed)),
        cut([{'C': C, 'degree': d, 'gamma': g / (npc * 1.0)} for d in (2, 3) for g in (0.01, 0.1) for C in C_SVM[:5]]), ['C'], CAP)
    add('hgb_p32', lambda p: make_pipeline(sc_(), pc_(), HistGradientBoostingClassifier(
        learning_rate=p['lr'], max_leaf_nodes=p['leaves'], max_iter=p['iters'], min_samples_leaf=5, l2_regularization=p['l2'],
        random_state=seed)),
        cut([{'lr': a, 'leaves': b, 'iters': c, 'l2': d} for a in (0.03, 0.1) for b in (4, 15) for c in (100, 300) for d in (0.0, 10.0)]), [])
    add('mlp_full', lambda p: make_pipeline(sc_(), MLPClassifier(hidden_layer_sizes=p['hidden'], alpha=p['alpha'], max_iter=300,
                                                                random_state=seed)),
        cut([{'hidden': h, 'alpha': a} for h in ((64,), (256, 64)) for a in (1e-3, 1e-1, 10.0)]), [])
    return out, sc


# ----------------------------------------------------------------------------- trained bottleneck arms
def _train_one(b, kind, li, lam, A, y, B, W0, snaps):
    torch.set_num_threads(2)
    states, losses = L.train(kind, W0, A, y, lam, snaps)
    out = {}
    for s in snaps:
        if s == 0 and (li > 0 or kind == 'mlp'):
            continue
        if kind == 'mlp':
            st = states[s]
            z = (np.pi / L.R) * torch.tanh(torch.as_tensor(B, dtype=torch.float64) @ st['W'].T + st['b'])
            out[(kind, lam, s)] = ((z @ st['v'] + st['c']).numpy(), losses[s])
        else:
            Pf, zf = L.embed(kind, states[s], A)
            Ph, _ = L.embed(kind, states[s], B)
            out[(kind, lam, s)] = (Pf, Ph, zf, losses[s])
    return b, out


def fit_blocks(Xtr, ytr, fold, Xva, n_jobs, snaps):
    """Blocks 0 to 2: fit on the inner-training rows of fold k, held = inner-validation rows.  Block 3: fit on the whole
    training draw, held = validation rows.  Scaler and PLS start value are fitted on the fit rows of the block."""
    jobs = []
    for b in range(4):
        fit = (fold != b) if b < 3 else np.ones(len(ytr), bool)
        Xh = Xtr[~fit] if b < 3 else Xva
        sc = StandardScaler().fit(Xtr[fit])
        A, B = sc.transform(Xtr[fit]).astype(np.float64), sc.transform(Xh).astype(np.float64)
        pls = PLSRegression(n_components=L.Q, scale=False).fit(A, ytr[fit].astype(float))
        T = A @ pls.x_rotations_
        W0 = (pls.x_rotations_ / T.std(0)[None, :]).T                # rows give unit-variance scores on the fit rows
        for kind in ('q', 'q0', 'rbf', 'mlp'):
            for li, lam in enumerate(L.LAMS):
                jobs.append((b, kind, li, lam, A, ytr[fit], B, W0, snaps))
    with parallel_backend('loky', inner_max_num_threads=2):
        res = Parallel(n_jobs=max(1, n_jobs // 2))(delayed(_train_one)(*j) for j in jobs)
    blocks = [dict() for _ in range(4)]
    for b, out in res:
        blocks[b].update(out)
    return blocks


def _phi(P, kind, eta):
    if kind != 'q':
        return P
    k = 3 * L.Q
    return np.c_[P[:, :k], eta * P[:, k:]]


def _svm(K, y, nfit, C):
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=CAP, random_state=L.SEED).fit(K[:nfit, :nfit], y)
    return clf.decision_function(K[nfit:, :nfit]), int(clf.n_iter_.max() >= CAP)


def tune_kernel_arm(name, kind, states, etas, blocks, ytr, fold, yva):
    """states: list of (lam, snap).  Picks (state, eta, bandwidth multiplier, C) by the mean inner AUC; first maximum."""
    t = time.time()
    cfgs = [(lam, s, eta, m, C) for lam, s in states for eta in etas for m in L.MULTS for C in L.CS]
    cv = np.zeros((len(cfgs), 3))
    capped = 0
    for k in range(3):
        yf, yh = ytr[fold != k], ytr[fold == k]
        j = 0
        for lam, s in states:
            Pf, Ph = blocks[k][(kind, lam, s)][:2]
            for eta in etas:
                F = np.r_[_phi(Pf, kind, eta), _phi(Ph, kind, eta)]
                D = euclidean_distances(F, squared=True)
                nf = len(yf)
                med = max(float(np.median(D[:nf, :nf][np.triu_indices(nf, 1)])), 1e-12)
                for m in L.MULTS:
                    K = np.exp(-m * D / med)
                    for C in L.CS:
                        sc, cp = _svm(K, yf, nf, C)
                        cv[j, k] = auc(yh, sc)
                        capped += cp
                        j += 1
    mean = cv.mean(1)
    i = int(np.argmax(mean))
    lam, s, eta, m, C = cfgs[i]
    Pf, Ph, zf, loss = blocks[3][(kind, lam, s)]
    F = np.r_[_phi(Pf, kind, eta), _phi(Ph, kind, eta)]
    D = euclidean_distances(F, squared=True)
    nf = len(ytr)
    med = max(float(np.median(D[:nf, :nf][np.triu_indices(nf, 1)])), 1e-12)
    K = np.exp(-m * D / med)
    sc, cp = _svm(K, ytr, nf, C)
    row = {'arm': name, 'inner_auc': float(mean[i]), 'val_auc': auc(yva, sc),
           'pick': json.dumps({'lam': lam, 'steps': s, 'eta': eta, 'mult': m, 'C': C}), 'n_configs': len(cfgs),
           'cv_fits_capped': capped, 'cv_fits': 3 * len(cfgs), 'pick_capped': cp, 'pick_steps': s,
           'edge_C': 'low' if C == L.CS[0] else ('high' if C == L.CS[-1] else 'no'),
           'edge_mult': 'low' if m == L.MULTS[0] else ('high' if m == L.MULTS[-1] else 'no'),
           'objective_at_pick': loss, 'objective_at_start': blocks[3][(kind, L.LAMS[0], 0)][3]}
    row['pick_on_edge'] = int(row['edge_C'] != 'no' or row['edge_mult'] != 'no')
    by = {}
    for (l2, s2, e2, m2, C2), v in zip(cfgs, mean):
        by[s2] = max(by.get(s2, -1.0), float(v))
    row['inner_auc_by_steps'] = json.dumps({str(a): b for a, b in sorted(by.items())})
    row['sec'] = round(time.time() - t, 1)
    return row, sc, K[:nf, :nf], zf


def tune_mlp_arm(blocks, ytr, fold, yva, snaps):
    cfgs = [(lam, s) for lam in L.LAMS for s in snaps if s > 0]
    cv = np.array([[auc(ytr[fold == k], blocks[k][('mlp', lam, s)][0]) for k in range(3)] for lam, s in cfgs]).mean(1)
    i = int(np.argmax(cv))
    lam, s = cfgs[i]
    sc = blocks[3][('mlp', lam, s)][0]
    row = {'arm': 'dkl_mlp', 'inner_auc': float(cv[i]), 'val_auc': auc(yva, sc), 'pick': json.dumps({'lam': lam, 'steps': s}),
           'n_configs': len(cfgs), 'cv_fits_capped': 0, 'cv_fits': 3 * len(cfgs), 'pick_capped': 0, 'pick_steps': s, 'pick_on_edge': 0}
    return row, sc


# ----------------------------------------------------------------------------- geometry (check 2)
def eig_tn(K):
    return sla.eigh(K * (K.shape[0] / np.trace(K)))


def g_diff(eA, eB, lam):
    """g(K_A -> K_B) = sqrt(|| sqrt(K_B) (K_A + lam I)^-1 sqrt(K_B) ||), trace-normalised kernels (qml_exact.geometry)."""
    (wA, VA), (wB, VB) = eA, eB
    sqrtB = (VB * np.sqrt(np.clip(wB, 0.0, None))) @ VB.T
    invA = (VA / (np.clip(wA, 0.0, None) + lam)) @ VA.T
    M = sqrtB @ invA @ sqrtB
    M = 0.5 * (M + M.T)
    N = len(wA)
    return float(np.sqrt(max(sla.eigh(M, eigvals_only=True, subset_by_index=[N - 1, N - 1])[0], 0.0)))


def kta(K, y):
    n = len(y)
    Hc = np.eye(n) - 1.0 / n
    Kc = Hc @ K @ Hc
    ypm = 2.0 * y - 1.0
    return float(ypm @ Kc @ ypm / (np.linalg.norm(Kc) * n))


def geometry(Kq, Z, ytr):
    """Kq: Gram of the training rows at the picked setting; Z: the bottleneck outputs the circuit read (training rows)."""
    n = len(Kq)
    iu = np.triu_indices(n, 1)
    d2 = euclidean_distances(Z, squared=True)[iu]
    k = Kq[iu]
    out = {'corr_neglogk_sqdist': float(np.corrcoef(-np.log(np.clip(k, 1e-12, None)), d2)[0, 1]),
           'k_offdiag_mean': float(k.mean()), 'kta': kta(Kq, ytr)}
    s = 1.0 / (Z.shape[1] * Z.var())
    gammas = [s * 4.0 ** j for j in range(-3, 4)]
    eq = eig_tn(Kq)
    lam = LAM_REL * n
    er = [eig_tn(rbf_kernel(Z, gamma=g)) for g in gammas]
    fw = [g_diff(e, eq, lam) for e in er]
    j = int(np.argmin(fw))
    out.update({'g_rbf_to_q': fw[j], 'g_rbf_to_q_max_over_gamma': float(max(fw)), 'g_q_to_rbf': g_diff(eq, er[j], lam),
                'g_upper_bound_sqrt_n': float(np.sqrt(n))})
    return out


# ----------------------------------------------------------------------------- one unit = encoder, finding, size, draw
def run_unit(enc, finding, n, d, X, co, n_jobs, smoke, snaps):
    half = int(co['half'])
    tr = np.r_[co['tr'][d][:n // 2], co['tr'][d][half:half + n // 2]]
    ytr = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    fold = np.tile(np.arange(n // 2) % 3, 2)                                     # pinned inner folds
    Xtr, Xva, yva = X[tr], X[co['va']], co['yva']
    rows, scores = classical_arms(Xtr, ytr, fold, Xva, yva, n_jobs, smoke)
    t = time.time()
    blocks = fit_blocks(Xtr, ytr, fold, Xva, n_jobs, snaps)
    print(f'    trained blocks [{time.time() - t:.0f}s]', flush=True)
    s_all = [(L.LAMS[0], 0)] + [(lam, s) for lam in L.LAMS for s in snaps if s > 0]
    s_0 = [(L.LAMS[0], 0)]
    for name, kind, states, etas in (('q_conn', 'q', s_all, L.ETAS), ('q_conn_pls', 'q', s_0, L.ETAS), ('q_1rdm', 'q', s_all, [0.0]),
                                      ('q_noent', 'q0', s_all, [1.0]), ('dkl_rbf', 'rbf', s_all, [1.0]), ('pls_rbf', 'rbf', s_0, [1.0])):
        row, sc, Ktr, zf = tune_kernel_arm(name, kind, states, etas, blocks, ytr, fold, yva)
        if kind in ('q', 'q0'):
            row.update(geometry(Ktr, zf, ytr))
        rows.append(row)
        scores[name] = sc
        print(f"    {name}: inner {row['inner_auc']:.4f} val {row['val_auc']:.4f} [{row['sec']}s]", flush=True)
    row, sc = tune_mlp_arm(blocks, ytr, fold, yva, snaps)
    rows.append(row)
    scores['dkl_mlp'] = sc
    df = pd.DataFrame(rows)
    for k, v in (('encoder', enc), ('finding', finding), ('n_train', n), ('draw', d), ('n_val', len(yva)), ('smoke', int(smoke))):
        df.insert(0, k, v)
    return df, scores


def tasks():
    cc = pd.read_csv(os.path.join(L.HERE, 'cohort_counts.csv'))
    return [(e, f) for e in L.ENCS for f in cc.loc[cc.included == 1, 'finding']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['selftest', 'task', 'ntasks'])
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.mode == 'selftest':
        res = L.self_test()
        pd.DataFrame(res, columns=['check', 'value', 'ok']).to_csv(os.path.join(L.HERE, 'circuit_check.csv'), index=False)
        print(f'self-test: {sum(r[2] for r in res)} of {len(res)} checks pass', flush=True)
        sys.exit(0 if all(r[2] for r in res) else 1)
    if a.mode == 'ntasks':
        print(len(tasks()))
        return
    n_jobs = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
    enc, finding = tasks()[a.index]
    co = np.load(f'{L.PRIV}/cohort_{L.slug(finding)}.npz')
    need = np.unique(np.r_[co['va'], co['tr'].ravel()])
    Xall = np.load(f'{L.S5W}/pool_{enc}.npz')['X']
    look = {int(r): i for i, r in enumerate(need)}
    Xs = Xall[need].astype(np.float64)
    del Xall

    class View:                                                    # rows addressed by their pool index
        def __getitem__(self, idx):
            return Xs[[look[int(r)] for r in np.atleast_1d(idx)]]
    X = View()
    pdir = os.path.join(L.PRIV, 'smoke') if a.smoke else os.path.join(L.HERE, 'parts')
    sdir = os.path.join(L.PRIV, 'smoke_scores' if a.smoke else 'scores')
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)
    snaps = [0, 10] if a.smoke else L.SNAPS
    units = [(80, 0)] if a.smoke else [(n, d) for n in L.NS for d in range(L.N_DRAWS)]
    for n, d in units:
        tag = f'{enc}__{L.slug(finding)}__n{n}_d{d}'
        out = os.path.join(pdir, tag + '.csv')
        if os.path.exists(out):
            print(f'{tag}: present, skipped', flush=True)
            continue
        t = time.time()
        print(f'{tag}: start', flush=True)
        df, scores = run_unit(enc, finding, n, d, X, co, n_jobs, a.smoke, snaps)
        np.savez(os.path.join(sdir, tag + '.npz'), **scores)
        df.to_csv(out + '.tmp', index=False)
        os.replace(out + '.tmp', out)
        print(f'{tag}: done [{time.time() - t:.0f}s]', flush=True)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
