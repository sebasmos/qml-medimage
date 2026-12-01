#!/usr/bin/env python
"""p3_gate.py -- stage 1 (pre-screening gate) of results/2026-11_pos_p3_residual.  Design and thresholds: RUNBOOK.md.

  python p3_gate.py list                         prints the array tasks (encoder x finding)
  python p3_gate.py task --index I [--smoke]     one task: both representations of one encoder and finding; resumable
  python p3_gate.py selftest                     circuit checks on random inputs -> circuit_check.csv

One JSON per (encoder, finding, representation) under parts/ (aggregates only).  Validation scores are held in
memory for the bootstrap and are not written.  The 6,000 test rows of the pool are never read."""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import scipy.linalg as sla
from joblib import Parallel, delayed, parallel_backend
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

import p3_lib as L

warnings.filterwarnings('ignore', category=ConvergenceWarning)
CAP = 2_000_000
C_SVM = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
LAM_REL = 1e-2
G_MIN, CORR_MAX, GAP_MIN, ENT_MIN = 1.5, 0.80, 0.03, 0.015
N_BOOT = 2000
REPS = ['m', 'mo']


def auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def score_of(clf, X):
    return clf.decision_function(X) if hasattr(clf, 'decision_function') else clf.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------- feature arms
def _fit_score(make, p, Xa, ya, Xb):
    clf = make(p).fit(Xa, ya)
    it = np.max(getattr(clf, 'n_iter_', 0))
    return score_of(clf, Xb), int(it)


def tune_feature(name, make, grid, axes, Xtr, ytr, fold, Xva, yva, n_jobs, cap=None):
    """grid: list of parameter dicts.  Inner AUC = mean over the three pinned folds; first maximum wins."""
    t = time.time()
    jobs = [(g, k) for g in grid for k in range(3)]
    with parallel_backend('loky', inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(make, g, Xtr[fold != k], ytr[fold != k], Xtr[fold == k]) for g, k in jobs)
    cv = np.array([auc(ytr[fold == k], r[0]) for (g, k), r in zip(jobs, res)]).reshape(len(grid), 3).mean(1)
    capped = int(sum(r[1] >= cap for r in res)) if cap else 0
    i = int(np.argmax(cv))
    s, it = _fit_score(make, grid[i], Xtr, ytr, Xva)
    row = {'arm': name, 'inner_auc': float(cv[i]), 'val_auc': auc(yva, s), 'pick': json.dumps(grid[i], default=str),
           'n_configs': len(grid), 'cv_fits_capped': capped, 'cv_fits': len(jobs), 'pick_capped': int(bool(cap) and it >= cap)}
    for ax in axes:
        vals = sorted(set(g[ax] for g in grid))
        row[f'edge_{ax}'] = 'low' if grid[i][ax] == vals[0] else ('high' if grid[i][ax] == vals[-1] else 'no')
    row['pick_on_edge'] = int(any(row[f'edge_{ax}'] != 'no' for ax in axes))
    row['sec'] = round(time.time() - t, 1)
    return row, s


def classical_arms(Xs, P64, F12, ytr, fold, yva, ntr, n_jobs, smoke):
    """Xs: standardised full embedding; P64: standardised leading 64 components; F12: the 12 circuit inputs (MinMax)."""
    out, sc = [], {}
    seed = L.SEED

    def add(name, make, grid, axes, X, cap=None):
        row, s = tune_feature(name, make, grid, axes, X[:ntr], ytr, fold, X[ntr:], yva, n_jobs, cap)
        out.append(row)
        sc[name] = s
        print(f"    {name}: inner {row['inner_auc']:.4f} val {row['val_auc']:.4f} [{row['sec']}s]", flush=True)

    cut = (lambda g: g[::3]) if smoke else (lambda g: g)
    lr = lambda p: LogisticRegression(C=p['C'], max_iter=5000, class_weight='balanced')
    add('lr_full', lr, cut([{'C': 10.0 ** e} for e in range(-5, 2)]), ['C'], Xs)
    add('lr_p12', lr, cut([{'C': 10.0 ** e} for e in range(-4, 3)]), ['C'], F12)
    add('lr_p64', lr, cut([{'C': 10.0 ** e} for e in range(-4, 3)]), ['C'], P64)
    rbf = lambda p: SVC(kernel='rbf', C=p['C'], gamma=p['gamma'], class_weight='balanced', max_iter=CAP, random_state=seed)
    s12 = 1.0 / (F12.shape[1] * F12[:ntr].var())
    add('rbf_p12', rbf, cut([{'C': C, 'gamma': s12 * 4.0 ** j} for C in C_SVM for j in range(-3, 4)]), ['C', 'gamma'], F12, CAP)
    sf = 1.0 / (Xs.shape[1] * Xs[:ntr].var())
    add('rbf_full', rbf, cut([{'C': C, 'gamma': sf * 4.0 ** j} for C in C_SVM for j in range(-3, 3)]), ['C', 'gamma'], Xs, CAP)
    s64 = 1.0 / (P64.shape[1] * P64[:ntr].var())
    poly = lambda p: SVC(kernel='poly', degree=p['degree'], coef0=1.0, gamma=p['gamma'], C=p['C'], class_weight='balanced',
                         max_iter=CAP, random_state=seed)
    add('poly_p64', poly, cut([{'C': C, 'degree': d, 'gamma': s64 * g} for d in (2, 3) for g in (0.25, 1.0) for C in C_SVM[:5]]),
        ['C'], P64, CAP)
    hgb = lambda p: HistGradientBoostingClassifier(learning_rate=p['lr'], max_leaf_nodes=p['leaves'], max_iter=p['iters'],
                                                   l2_regularization=p['l2'], random_state=seed)
    add('hgb_p64', hgb, cut([{'lr': a, 'leaves': b, 'iters': c, 'l2': d} for a in (0.03, 0.1) for b in (4, 15) for c in (100, 300)
                             for d in (0.0, 10.0)]), [], P64)
    mlp = lambda p: MLPClassifier(hidden_layer_sizes=p['hidden'], alpha=p['alpha'], max_iter=200, random_state=seed)
    add('mlp_full', mlp, cut([{'hidden': h, 'alpha': a} for h in ((128,), (256, 64)) for a in (1e-3, 1e-1, 10.0)]), [], Xs)
    add('mlp_p64', mlp, cut([{'hidden': h, 'alpha': a} for h in ((128,), (256, 64)) for a in (1e-3, 1e-1, 10.0)]), [], P64)
    return out, sc


# ----------------------------------------------------------------------------- kernel arms
def _k_fit(K, y, tr, te, C):
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=CAP, random_state=L.SEED).fit(K[np.ix_(tr, tr)], y[tr])
    return clf.decision_function(K[np.ix_(te, tr)]), int(clf.n_iter_.max() >= CAP)


def tune_kernel(name, Ks, ytr, fold, yva, ntr, n_jobs):
    """Ks: {scale: Gram over train then validation rows}.  (scale, C) by the mean inner AUC over the pinned folds."""
    t = time.time()
    scales = sorted(Ks)
    idx = np.arange(ntr)
    jobs = [(s, C, k) for s in scales for C in C_SVM for k in range(3)]
    res = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_k_fit)(Ks[s], ytr, idx[fold != k], idx[fold == k], C) for s, C, k in jobs)
    cv = np.array([auc(ytr[fold == k], r[0]) for (s, C, k), r in zip(jobs, res)]).reshape(len(scales) * len(C_SVM), 3).mean(1)
    i = int(np.argmax(cv))
    s, C = scales[i // len(C_SVM)], C_SVM[i % len(C_SVM)]
    n = Ks[s].shape[0]
    sc, capped = _k_fit(Ks[s], np.r_[ytr, np.zeros(n - ntr, int)], idx, np.arange(ntr, n), C)
    row = {'arm': name, 'inner_auc': float(cv[i]), 'val_auc': auc(yva, sc), 'pick': json.dumps({'scale': s, 'C': C}),
           'n_configs': len(scales) * len(C_SVM), 'cv_fits_capped': int(sum(r[1] for r in res)), 'cv_fits': len(jobs),
           'pick_capped': capped, 'edge_C': 'low' if C == C_SVM[0] else ('high' if C == C_SVM[-1] else 'no'),
           'edge_scale': 'low' if s == scales[0] else ('high' if s == scales[-1] else 'no')}
    row['pick_on_edge'] = int(row['edge_C'] != 'no' or (len(scales) > 1 and row['edge_scale'] != 'no'))
    row['inner_auc_by_scale'] = json.dumps({str(x): float(cv[j * len(C_SVM):(j + 1) * len(C_SVM)].max()) for j, x in enumerate(scales)})
    row['sec'] = round(time.time() - t, 1)
    return row, sc, s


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


def geometry(Kq, X, ytr, rbf_eigs, gammas):
    """Kq: quantum Gram of the training rows; X: the 12 inputs the circuit read; rbf_eigs: eigen systems of the RBF kernels."""
    n = len(Kq)
    iu = np.triu_indices(n, 1)
    d2 = euclidean_distances(X, squared=True)[iu]
    k = Kq[iu]
    out = {'corr_neglogk_sqdist': float(np.corrcoef(-np.log(np.clip(k, 1e-12, None)), d2)[0, 1]),
           'k_offdiag_mean': float(k.mean()), 'k_offdiag_share_below_1e-3': float((k < 1e-3).mean()),
           'kta_quantum': kta(Kq, ytr)}
    eq = eig_tn(Kq)
    lam = LAM_REL * n
    fw = [g_diff(er, eq, lam) for er in rbf_eigs]
    j = int(np.argmin(fw))
    out.update({'g_rbf_to_q': fw[j], 'g_rbf_to_q_max_over_gamma': float(max(fw)), 'g_q_to_rbf': g_diff(eq, rbf_eigs[j], lam),
                'gamma_of_smallest_g': float(gammas[j]), 'g_upper_bound_sqrt_n': float(np.sqrt(n))})
    return out


# ----------------------------------------------------------------------------- one cell
def boot_ci(yva, a, b, rng_seed):
    """90 percent interval of AUC(a) - AUC(b); matched pairs (case i, control i) resampled together."""
    P = len(yva) // 2
    rng = np.random.RandomState(rng_seed)
    d = np.empty(N_BOOT)
    for r in range(N_BOOT):
        p = rng.randint(0, P, P)
        i = np.r_[p, p + P]
        d[r] = auc(yva[i], a[i]) - auc(yva[i], b[i])
    return float(np.percentile(d, 5)), float(np.percentile(d, 95))


def run_cell(enc, finding, rep, X, co, n_jobs, smoke):
    t0 = time.time()
    tr, va, ytr, yva, fold = co['tr'], co['va'], co['ytr'], co['yva'], co['fold']
    ztr, zva = co['ztr'].astype(float), co['zva'].astype(float)
    if smoke:                                             # 150 + 150 pairs
        P1, P2 = len(tr) // 2, len(va) // 2
        i1, i2 = np.r_[0:150, P1:P1 + 150], np.r_[0:150, P2:P2 + 150]
        tr, ytr, fold, ztr, va, yva, zva = tr[i1], ytr[i1], fold[i1], ztr[i1], va[i2], yva[i2], zva[i2]
    ntr = len(tr)
    Xtr, Xva = X[tr].astype(np.float64), X[va].astype(np.float64)
    cell = {'encoder': enc, 'finding': finding, 'rep': rep, 'n_train': ntr, 'n_val': len(va), 'dim': X.shape[1], 'smoke': int(smoke)}
    # confounders: what age, sex and view alone give on the matched cohort (expected 0.5)
    nz = HistGradientBoostingClassifier(max_iter=100, random_state=L.SEED).fit(ztr, ytr)
    cell['val_auc_age_sex_view'] = auc(yva, nz.predict_proba(zva)[:, 1])
    if rep == 'mo':                                       # embedding minus its least-squares fit on the confounders (train fit)
        def design(z):
            a = (z[:, 0] - ztr[:, 0].mean()) / ztr[:, 0].std()
            return np.c_[np.ones(len(z)), a, a ** 2, z[:, 1], z[:, 2], z[:, 1] * z[:, 2], a * z[:, 1], a * z[:, 2]]
        B = np.linalg.lstsq(design(ztr), Xtr, rcond=None)[0]
        tot = ((Xtr - Xtr.mean(0)) ** 2).sum()
        Xtr, Xva = Xtr - design(ztr) @ B, Xva - design(zva) @ B
        cell['share_embedding_variance_removed'] = float(1.0 - (Xtr ** 2).sum() / tot)
    sc0 = StandardScaler().fit(Xtr)
    Xs = np.vstack([sc0.transform(Xtr), sc0.transform(Xva)])
    pca = PCA(n_components=64, svd_solver='full', random_state=L.SEED).fit(Xs[:ntr])
    Pall = pca.transform(Xs)
    cell['pca12_variance_share'] = float(pca.explained_variance_ratio_[:L.Q].sum())
    cell['pca64_variance_share'] = float(pca.explained_variance_ratio_.sum())
    P64 = Pall / Pall[:ntr].std(0)
    P12 = Pall[:, :L.Q]
    F12 = MinMaxScaler(feature_range=(-1, 1)).fit(P12[:ntr]).transform(P12)          # the angle features of the paper, train fit
    srt = np.sort(P12[:ntr], axis=0)
    U12 = np.empty_like(P12)
    for d in range(L.Q):                                                             # empirical CDF of the training rows -> [-1, 1]
        U12[:, d] = 2.0 * np.clip((np.searchsorted(srt[:, d], P12[:, d], side='right') - 0.5) / ntr, 0.0, 1.0) - 1.0
    arms, scores = classical_arms(Xs, P64, F12, ytr, fold, yva, ntr, n_jobs, smoke)
    # ---- quantum kernels, with and without entangling gates
    fams = L.FAMILIES[:1] + L.FAMILIES[2:3] if smoke else L.FAMILIES
    scales = L.SCALES[1:] if smoke else L.SCALES
    Ktr, chosen = {}, {}
    for fam in fams:
        for ent in (1, 0):
            t = time.time()
            Ks = {s: L.gram(L.states(fam, s, bool(ent), F12, U12, n_jobs)) for s in scales}
            name = fam + ('' if ent else '_noent')
            row, s, pick = tune_kernel(name, Ks, ytr, fold, yva, ntr, n_jobs)
            row['sec_kernels'] = round(time.time() - t - row['sec'], 1)
            arms.append(row)
            scores[name] = s
            if ent:
                chosen[fam] = pick
                Ktr[fam] = {sc: K[:ntr, :ntr].copy() for sc, K in Ks.items()}
            del Ks
            print(f"    {name}: inner {row['inner_auc']:.4f} val {row['val_auc']:.4f} pick {row['pick']} [{time.time() - t:.0f}s]", flush=True)
    # ---- geometry on the training rows
    geo = []
    for kind, Xin in (('bsp', F12[:ntr]), ('grid', U12[:ntr])):
        s0 = 1.0 / (L.Q * Xin.var())
        gammas = [s0 * 4.0 ** j for j in range(-3, 4)]
        rbf_eigs = [eig_tn(rbf_kernel(Xin, gamma=g)) for g in gammas]
        for fam in [f for f in fams if f.startswith(kind)]:
            for sc_ in scales:
                r = geometry(Ktr[fam][sc_], Xin, ytr, rbf_eigs, gammas)
                r.update({'family': fam, 'scale': sc_, 'chosen': int(sc_ == chosen[fam])})
                geo.append(r)
    del Ktr
    # ---- the three checks
    av = {a['arm']: a for a in arms}
    nonlin = ['rbf_full', 'poly_p64', 'hgb_p64', 'mlp_full', 'mlp_p64', 'rbf_p12']
    best = max(nonlin, key=lambda a: av[a]['val_auc'])
    cell.update({'check1_best_nonlinear': best, 'check1_best_nonlinear_val_auc': av[best]['val_auc'], 'check1_linear_val_auc': av['lr_full']['val_auc'],
                 'check1_gap': av[best]['val_auc'] - av['lr_full']['val_auc']})
    cell['check1_lo'], cell['check1_hi'] = boot_ci(yva, scores[best], scores['lr_full'], 1)
    cell['check1_pass'] = int(cell['check1_gap'] >= GAP_MIN)
    best12 = max(['rbf_p12'], key=lambda a: av[a]['val_auc'])
    cell['same_input_gap_rbf_p12_minus_lr_p12'] = av[best12]['val_auc'] - av['lr_p12']['val_auc']
    fam_rows = []
    for fam in fams:
        g = next(r for r in geo if r['family'] == fam and r['chosen'])
        d = av[fam]['val_auc'] - av[fam + '_noent']['val_auc']
        lo, hi = boot_ci(yva, scores[fam], scores[fam + '_noent'], 2)
        r = {'family': fam, 'val_auc': av[fam]['val_auc'], 'val_auc_noent': av[fam + '_noent']['val_auc'],
             'check2_corr': g['corr_neglogk_sqdist'], 'check2_g_rbf_to_q': g['g_rbf_to_q'], 'g_q_to_rbf': g['g_q_to_rbf'],
             'check2_pass': int(g['corr_neglogk_sqdist'] < CORR_MAX and g['g_rbf_to_q'] >= G_MIN),
             'check3_gap': d, 'check3_lo': lo, 'check3_hi': hi, 'check3_pass': int(d >= ENT_MIN)}
        for ref in ('rbf_p12', 'lr_full', best):
            r[f'q_minus_{"best_classical" if ref == best else ref}'] = av[fam]['val_auc'] - av[ref]['val_auc']
            lo, hi = boot_ci(yva, scores[fam], scores[ref], 3)
            r[f'q_minus_{"best_classical" if ref == best else ref}_lo'], r[f'q_minus_{"best_classical" if ref == best else ref}_hi'] = lo, hi
        fam_rows.append(r)
    cell['families_passing_checks_2_and_3'] = ';'.join(r['family'] for r in fam_rows if r['check2_pass'] and r['check3_pass'])
    cell['cell_pass'] = int(cell['check1_pass'] and bool(cell['families_passing_checks_2_and_3']))
    allc = ['lr_full', 'lr_p64', 'lr_p12'] + nonlin
    bc = max(allc, key=lambda a: av[a]['val_auc'])
    cell.update({'best_classical_any': bc, 'best_classical_any_val_auc': av[bc]['val_auc'], 'sec': round(time.time() - t0, 1),
                 'host': os.uname().nodename})
    return {'cell': cell, 'arms': arms, 'families': fam_rows, 'geometry': geo}


def tasks():
    import pandas as pd
    cc = pd.read_csv(os.path.join(L.HERE, 'cohort_counts.csv'))
    return [(e, f) for f in cc.loc[cc.included == 1, 'finding'] for e in L.ENCS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['list', 'task', 'selftest'])
    ap.add_argument('--index', type=int)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    if a.mode == 'selftest':
        import pandas as pd
        df = pd.DataFrame(L.self_test(), columns=['check', 'value', 'ok'])
        df['ok'] = df['ok'].astype(int)
        df.to_csv(os.path.join(L.HERE, 'circuit_check.csv'), index=False)
        print(f'circuit checks: {int(df.ok.sum())} of {len(df)} ok', flush=True)
        sys.exit(0 if df.ok.all() else 1)
    T = tasks()
    if a.mode == 'list':
        for i, t in enumerate(T):
            print(i, *t)
        return
    enc, finding = T[a.index]
    out = os.path.join(L.PRIV, 'smoke_parts') if a.smoke else os.path.join(L.HERE, 'parts')
    os.makedirs(out, exist_ok=True)
    X, co = None, None
    for rep in REPS:
        dest = os.path.join(out, f'{enc}_{L.slug(finding)}_{rep}.json')
        if os.path.exists(dest):
            print('skip (done):', os.path.basename(dest), flush=True)
            continue
        if X is None:
            X = np.load(f'{L.S5W}/pool_{enc}.npz')['X']
            co = dict(np.load(f'{L.PRIV}/cohort_{L.slug(finding)}.npz'))
        print(f'cell {enc} {finding} {rep}', flush=True)
        res = run_cell(enc, finding, rep, X, co, a.n_jobs, a.smoke)
        tmp = dest + f'.tmp{os.getpid()}'
        json.dump(res, open(tmp, 'w'))
        os.replace(tmp, dest)
        c = res['cell']
        print(f"  -> check1 gap {c['check1_gap']:+.4f} ({c['check1_best_nonlinear']}) pass {c['check1_pass']}; families passing 2 and 3: "
              f"[{c['families_passing_checks_2_and_3']}]; cell pass {c['cell_pass']} [{c['sec']}s]", flush=True)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
