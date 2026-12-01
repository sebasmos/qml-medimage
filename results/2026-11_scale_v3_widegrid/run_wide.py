#!/usr/bin/env python
"""
run_wide.py: results/2026-11_scale_v3_widegrid (scale v3 with wider tuning grids, post hoc).  The design,
the ladders, the stopping rule and the readings are in RUNBOOK.md of this folder.

One task = (preprocessing arm, encoder, q) and a list of seeds.  For every seed, two things are written:

  1. the rows of the STORED design, computed by the stored code itself: results/2026-11_scale_v3/run.py is
     imported from its file and its run_seed() is called unchanged (four bandwidth factors, stored grids).
     These rows have the format of the stored part files and can be compared with them column by column.
  2. a long table with one row per tuned model, grid point and seed, over the whole ladder of this run
     (stored grid points included), with the mean inner-CV F1 of the point (training rows only, the five
     stratified folds of the stored run) and its test F1, test AUC, collapse flag and number of predicted
     positives after a fit on all training rows:
        Q      quantum kernel SVM: bandwidth factor beta x C
        RBFW   RBF SVM with gamma = m x scale (the "wide RBF" of the stored run): multiplier m x C
        RBFCV  RBF SVM of the band tables (SVC kernel rbf, GridSearchCV scoring): gamma x C
     No choice is made here: the picks per stage are made by aggregate_wide.py from this table.

Nothing is fitted or chosen on test rows.  The kernels of the four stored bandwidth factors are computed
once and reused (the call of the stored code is served from a cache of its own kernel function).

  python run_wide.py --index 0-32 --seeds 0-4 --workers 8 --out <dir>
  python run_wide.py --prep train_only --model rad-dino --q 32 --seeds 0 --workers 8 --out <dir>

Index map of the stored run: index = 33 * prep_i + 11 * model_i + q_i.
Output: <out>/stored_format/<task>__s<a>-<b>.csv and <out>/wide/<task>__s<a>-<b>.csv, per-seed aggregates
only (no ids, labels, scores or predictions).  Resumable: finished seeds are kept.
"""
import argparse
import hashlib
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True          # importing the stored run.py must not leave a __pycache__ in the stored folder
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
sys.path.insert(0, REPO)
STORED_RUN = os.path.join(RES, '2026-11_scale_v3', 'run.py')
STORED_MD5 = '2986e039f0241e8fbe15fba9587767ee'


def _md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


if _md5(STORED_RUN) != STORED_MD5:
    sys.exit('stored run.py differs from its checksum: stop')
_spec = importlib.util.spec_from_file_location('stored_run', STORED_RUN)
stored = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stored)

from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.metrics.pairwise import euclidean_distances  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from qml_exact import data, kernels, svm  # noqa: E402

# ---- ladders (RUNBOOK.md); the stored values come first and are not changed
C_STORED = list(stored.C_GRID)                       # 0.01, 0.1, 1, 10, 100
C_NEW = [1000, 10000, 100000]
C_ALL = C_STORED + C_NEW
BETA_NEW = [('1/8', 1.0 / 8), ('1/16', 1.0 / 16), ('1/32', 1.0 / 32)]
MULT_STORED = list(stored.GAMMA_MULT)                # 0.01, 0.03, 0.1, 0.3, 1, 3, 10
MULT_NEW = [0.003, 0.001, 0.0003]
MULT_ALL = MULT_STORED + MULT_NEW
GAMMA_STORED = list(svm.RBF_GRID['gamma'])           # 'scale', 0.01, 0.1, 1
GAMMA_NEW = [0.001, 0.0001, 0.00001]
GAMMA_ALL = GAMMA_STORED + GAMMA_NEW
assert C_STORED == [0.01, 0.1, 1, 10, 100] and list(svm.RBF_GRID['C']) == C_STORED
assert MULT_STORED == [0.01, 0.03, 0.1, 0.3, 1, 3, 10] and GAMMA_STORED == ['scale', 0.01, 0.1, 1]
CAP = 50_000_000      # solver iterations per fit of the grid-point table (the stored code has no cap); a fit that reaches it is flagged

# ---- the kernel function of the stored code, with a cache, so that a kernel is computed once per seed
_mps = kernels.mps_kernel
_cache = {}


def _key(X, Y, round8):
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(Y).tobytes())
    return (h.hexdigest(), X.shape, Y.shape, bool(round8))


def mps_cached(X, Y, workers=1, round8=True, **kw):
    if kw:
        return _mps(X, Y, workers=workers, round8=round8, **kw)
    k = _key(X, Y, round8)
    if k not in _cache:
        _cache[k] = _mps(X, Y, workers=workers, round8=round8)
    return _cache[k]


def _svc(C, seed=None, gamma=None):
    """The estimators of the stored run (precomputed kernel, or RBF on the features as in the band tables), with the cap."""
    if gamma is None:
        return SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=CAP)
    return SVC(kernel='rbf', C=C, gamma=gamma, class_weight='balanced', random_state=seed, max_iter=CAP)


def _fold(A, y, tr, va, C, seed=None, gamma=None):
    """F1 of one inner fold (as stored._fit_fold and as the f1 scorer of GridSearchCV) and whether the solver reached the cap."""
    clf = _svc(C, seed, gamma)
    if gamma is None:
        clf.fit(A[np.ix_(tr, tr)], y[tr])
        pred = clf.predict(A[np.ix_(va, tr)])
    else:
        clf.fit(A[tr], y[tr])
        pred = clf.predict(A[va])
    return float(f1_score(y[va], pred, pos_label=1, zero_division=0)), int(clf.fit_status_ != 0)


def _full(A, y, B, yte, C, seed=None, gamma=None):
    """Fit on all training rows, test metrics as stored._fit_full, and whether the solver reached the cap."""
    clf = _svc(C, seed, gamma)
    clf.fit(A, y)
    pred = clf.predict(B)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_auc': float(roc_auc_score(yte, clf.decision_function(B))),
            'test_acc': float(accuracy_score(yte, pred)), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
            'n_pred_pos': int(pred.sum())}, int(clf.fit_status_ != 0)


def sweep(A, y, B, yte, folds, grid, n_jobs, seed=None):
    """grid: list of (C, gamma or None).  Mean inner-CV F1 (five folds) and test metrics per grid point."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cv = Parallel(n_jobs=n_jobs)(delayed(_fold)(A, y, tr, va, C, seed, g) for C, g in grid for tr, va in folds)
        full = Parallel(n_jobs=n_jobs)(delayed(_full)(A, y, B, yte, C, seed, g) for C, g in grid)
    out = {}
    for i, key in enumerate(grid):
        d, bad = full[i]
        d = dict(d)
        part = cv[i * len(folds):(i + 1) * len(folds)]
        d['cv_f1'] = float(np.mean([p[0] for p in part]))
        d['not_converged'] = int(bad + sum(p[1] for p in part))
        out[key] = d
    return out


def point(base, family, bw_name, bw_value, C, d, stored_point):
    r = dict(base)
    r.update({'family': family, 'bw_name': str(bw_name), 'bw_value': float(bw_value), 'C': float(C),
              'stored_grid_point': int(stored_point), 'cv_f1': d['cv_f1'], 'test_f1': d['test_f1'],
              'test_auc': d['test_auc'], 'collapse': int(d['collapse']), 'n_pred_pos': int(d['n_pred_pos']),
              'not_converged': int(d.get('not_converged', 0))})
    return r


def run_seed_wide(prep, model, q, seed, workers):
    t0 = time.time()
    _cache.clear()
    cap = {}
    orig_prepare = stored.prepare

    def prepare_capture(*a, **k):
        cap['F'] = orig_prepare(*a, **k)
        return cap['F']
    stored.prepare, kernels.mps_kernel = prepare_capture, mps_cached
    try:
        rows = stored.run_seed(prep, model, q, seed, workers, list(stored.BETAS))      # the stored code, unchanged
    finally:
        stored.prepare = orig_prepare
    t_stored = time.time() - t0
    F_tr, F_te = cap['F']
    X, y, _, _ = data.load_xy_model(model, seed)
    _, y_tr, _, _, _, y_te = data.split_like_qsvm(X, y, seed)
    del X
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    N, n = F_tr.shape
    assert N == rows[0]['N_train'] and len(y_te) == rows[0]['N_test'] and int(y_tr.sum()) == rows[0]['n_pos_train']
    folds = list(StratifiedKFold(n_splits=stored.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(N), y_tr))
    base = {'prep': prep, 'model': model, 'q_label': str(q), 'q': n, 'seed': seed, 'N_train': N, 'N_test': len(y_te)}
    wide = []

    # ---- Q: quantum kernel SVM, beta x C
    t1 = time.time()
    by_beta = {r['beta_name']: r for r in rows}
    for bname in stored.BETAS:                                   # stored factors: stored C values are copied from the stored rows
        r = by_beta[bname]
        beta = r['beta']
        Kq_tr = np.round(kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False), 8)   # from the cache
        np.fill_diagonal(Kq_tr, 1.0)
        Kq_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)                  # from the cache
        new = sweep(Kq_tr, y_tr, Kq_te, y_te, folds, [(C, None) for C in C_NEW], workers)
        for C in C_STORED:
            d = {'cv_f1': r[f'qsvm_bal_cvf1_C{C}'], 'test_f1': r[f'qsvm_bal_testf1_C{C}'], 'test_auc': r[f'qsvm_bal_testauc_C{C}'],
                 'collapse': r[f'qsvm_bal_collapse_C{C}'], 'n_pred_pos': r[f'qsvm_bal_npos_C{C}']}
            wide.append(point(base, 'Q', bname, beta, C, d, True))
        for C in C_NEW:
            wide.append(point(base, 'Q', bname, beta, C, new[(C, None)], False))
    for bname, beta in BETA_NEW:
        Kq_tr = np.round(kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False), 8)
        np.fill_diagonal(Kq_tr, 1.0)
        Kq_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)
        sw = sweep(Kq_tr, y_tr, Kq_te, y_te, folds, [(C, None) for C in C_ALL], workers)
        for C in C_ALL:
            wide.append(point(base, 'Q', bname, beta, C, sw[(C, None)], False))
    kernels.mps_kernel = _mps
    _cache.clear()
    t_q = time.time() - t1

    # ---- RBFW: gamma = m x scale, precomputed kernel as in the stored classical block
    t1 = time.time()
    gamma = 1.0 / (n * F_tr.var())
    assert gamma == rows[0]['gamma_scale']
    D2 = euclidean_distances(F_tr, squared=True)
    D2_te = euclidean_distances(F_te, F_tr, squared=True)
    for m in MULT_ALL:
        sw = sweep(np.exp(-m * gamma * D2), y_tr, np.exp(-m * gamma * D2_te), y_te, folds, [(C, None) for C in C_ALL], workers)
        for C in C_ALL:
            wide.append(point(base, 'RBFW', m, m * gamma, C, sw[(C, None)], m in MULT_STORED and C in C_STORED))
    del D2, D2_te
    t_w = time.time() - t1

    # ---- RBFCV: the tuned RBF of the band tables on the wider grid: the estimator, the folds and the F1 scoring of the stored
    #      GridSearchCV, fold by fold (the mean over the five folds is the mean_test_score of GridSearchCV)
    t1 = time.time()
    grid = [(C, g) for C in C_ALL for g in GAMMA_ALL]
    sw = sweep(F_tr, y_tr, F_te, y_te, folds, grid, workers, seed=seed)
    for C, g in grid:
        wide.append(point(base, 'RBFCV', g, gamma if g == 'scale' else g, C, sw[(C, g)], g in GAMMA_STORED and C in C_STORED))
    t_cv = time.time() - t1
    for r in wide:
        r['gamma_scale'] = gamma
    print(f'  wide {prep} {model} q={q}({n}) seed={seed}: stored design {t_stored:.0f}s, Q {t_q:.0f}s, RBFW {t_w:.0f}s, '
          f'RBFCV {t_cv:.0f}s, {len(wide)} grid points', flush=True)
    return rows, wide


def run(prep, model, q, seeds, out_dir, workers):
    name = f'{prep}__{model}_q{q}__s{min(seeds)}-{max(seeds)}.csv'
    ps, pw = os.path.join(out_dir, 'stored_format', name), os.path.join(out_dir, 'wide', name)
    os.makedirs(os.path.dirname(ps), exist_ok=True)
    os.makedirs(os.path.dirname(pw), exist_ok=True)
    rows, wide = [], []
    n_points = len(stored.BETAS) * len(C_ALL) + len(BETA_NEW) * len(C_ALL) + len(MULT_ALL) * len(C_ALL) + len(GAMMA_ALL) * len(C_ALL)
    if os.path.exists(ps) and os.path.exists(pw):
        a, b = pd.read_csv(ps), pd.read_csv(pw)
        ca, cb = a.groupby('seed').size(), b.groupby('seed').size()
        keep = [s for s in ca.index if ca[s] == len(stored.BETAS) and cb.get(s, 0) == n_points]
        rows, wide = a[a.seed.isin(keep)].to_dict('records'), b[b.seed.isin(keep)].to_dict('records')
        print(f'resume: {len(keep)} finished seeds: {sorted(keep)}', flush=True)
    done = {r['seed'] for r in rows}
    for seed in seeds:
        if seed in done:
            continue
        r, w = run_seed_wide(prep, model, q, seed, workers)
        assert len(w) == n_points
        rows.extend(r)
        wide.extend(w)
        for path, recs in ((pw, wide), (ps, rows)):                    # the wide table first: a seed counts only when both are written
            tmp = path + '.tmp'
            pd.DataFrame(recs).to_csv(tmp, index=False)
            os.replace(tmp, path)
    print(f'wrote {ps} ({len(rows)} rows) and {pw} ({len(wide)} rows)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', choices=stored.PREPS)
    ap.add_argument('--model', choices=stored.MODEL_LIST)
    ap.add_argument('--q', help="int or 'full'")
    ap.add_argument('--index', type=int, help='0-65 -> (prep, model, q), the map of the stored run')
    ap.add_argument('--seeds', required=True, help="for example 0-4")
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.index is not None:
        nq, nm = len(stored.Q_LIST), len(stored.MODEL_LIST)
        a.prep = stored.PREPS[(a.index // (nq * nm)) % len(stored.PREPS)]
        a.model = stored.MODEL_LIST[(a.index // nq) % nm]
        a.q = stored.Q_LIST[a.index % nq]
    if a.prep is None or a.model is None or a.q is None:
        sys.exit('need --prep, --model and --q, or --index')
    q = a.q if a.q == 'full' else int(a.q)
    print(f'blas: {os.environ.get("OPENBLAS_CORETYPE", "(OPENBLAS_CORETYPE not set)")}', flush=True)
    run(a.prep, a.model, q, data.parse_seeds(a.seeds), a.out, a.workers)
