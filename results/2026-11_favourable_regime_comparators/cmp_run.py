#!/usr/bin/env python
"""
cmp_run.py -- results/2026-11_favourable_regime_comparators: post hoc comparators for the lead of the
feature map bsp_r2 on engineered labels.  Four new arms on the 200 units of
results/2026-11_favourable_regime_widegrid2: kernel ridge in closed form on the RBF kernel and on the
quantum kernel (no iterative solver, so no iteration cap), and a retuned multilayer perceptron and
retuned gradient boosting.  Design, grids, rule and the reading of each outcome: RUNBOOK.md (committed
and pushed before the first production job).

  python cmp_run.py --index 0            SLURM array index (0-39): seed (20) x encoder (2); the five q
  python cmp_run.py --model rad-dino --q 4 --seeds 0-0 [--out DIR]
  python cmp_run.py --selftest           closed form against sklearn KernelRidge on random numbers (no data)

One CSV per (encoder, q, seed) under parts/ (aggregates of one unit only: no rows, labels, kernels,
scores or identifiers are written anywhere).  A finished unit is skipped, so a requeued task resumes.

Data, split, features, kernels and the engineered label are built by the functions of wg2_run.py of the
second widening, imported from that folder without change (same code path, CPU).  Before the new arms
each unit refits the quantum SVM and the RBF SVM at the stored stage 5 picks and records the difference
to the stored test accuracy.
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
from joblib import parallel_backend
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')

MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
Q_LIST = [4, 6, 8, 11, 16]
VARIANT = 'bsp_r2'
N_SEEDS = 20
K_STAR = 5                                                # stage used by the second widening (its decision.json)
RIDGE = [10.0 ** e for e in range(2, -11, -1)]            # 1e2 ... 1e-10: 13 values, strongest regularisation first
MLP_MAX_EPOCHS = 2000
MLP_GRID = {'hidden_layer_sizes': [(64,), (256,), (128, 64), (256, 128)],
            'alpha': [1e-6, 1e-4, 1e-2, 1.0],
            'learning_rate_init': [3e-4, 1e-3, 3e-3],
            'n_iter_no_change': [10, 50]}                 # 96 points
MLP_STORED = {'hidden_layer_sizes': [(64,), (128, 64)], 'alpha': [1e-4, 1e-2, 1.0],
              'learning_rate_init': [1e-3], 'n_iter_no_change': [10]}          # the 6 points of the original run
HGB_GRID = {'learning_rate': [0.01, 0.03, 0.1, 0.3],
            'max_depth': [3, 6, None],
            'max_iter': [100, 300, 1000],
            'min_samples_leaf': [5, 20]}                  # 72 points
HGB_STORED = {'learning_rate': [0.03, 0.1], 'max_depth': [3, 6], 'max_iter': [100, 300],
              'min_samples_leaf': [20]}                   # the 8 points of the original run
VERBOSE = bool(os.environ.get('CMP_VERBOSE'))
warnings.filterwarnings('ignore', category=ConvergenceWarning)

wg2 = data = geometry = kernels = None
CODE_MD5 = ''


def load_wg2():
    """wg2_run.py of the second widening, imported as it is (it imports qml_exact and the seeded PCA)."""
    global wg2, data, geometry, kernels
    if wg2 is None:
        spec = importlib.util.spec_from_file_location('wg2_run', os.path.join(WG2, 'wg2_run.py'))
        wg2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wg2)
        data, geometry, kernels = wg2.data, wg2.geometry, wg2.kernels
        assert wg2.MAPS == [VARIANT] and wg2.Q_LIST == Q_LIST and wg2.MODEL_LABEL == MODEL_LABEL
    return wg2


# ----------------------------------------------------------------------------- kernel ridge, closed form
def krr_scores(K_tr, y_pm, K_x, ridges):
    """f(x) = K(x, train) (K_plus + ridge I)^-1 y for every ridge, from one symmetric eigendecomposition
    of the training Gram.  K_plus is the training Gram with its negative eigenvalues set to zero (the
    stored quantum kernel is rounded to 8 decimals, so it can be indefinite at the 1e-7 level).  No
    intercept, no class weights, no iteration.  Returns (n_x, n_ridge), and the smallest eigenvalue."""
    w, V = np.linalg.eigh(K_tr)
    wmin = float(w[0])
    w = np.clip(w, 0.0, None)
    c = V.T @ y_pm
    return (K_x @ V) @ (c[:, None] / (w[:, None] + np.asarray(ridges, float)[None, :])), wmin


def arm_krr(tag, grams, y_tr, y_te, seed):
    """grams: list of (gamma name, numeric gamma or nan, function returning the Gram on train + test rows).
    Tuning: 5-fold stratified CV accuracy on the training rows, same folds as every other arm; candidates
    in the order ridge (largest first) x gamma (stored order); first maximum.  Test rows scored once."""
    t = time.time()
    N = len(y_tr)
    y_pm = 2.0 * y_tr - 1.0
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(N), y_tr))
    cv = np.empty((len(RIDGE), len(grams)))
    for g, (_, _, make) in enumerate(grams):
        K_u = make()
        acc = np.empty((len(RIDGE), 5))
        for f, (tr, va) in enumerate(folds):
            F, _ = krr_scores(K_u[np.ix_(tr, tr)], y_pm[tr], K_u[np.ix_(va, tr)], RIDGE)
            acc[:, f] = ((F > 0).astype(int) == y_tr[va][:, None]).mean(axis=0)
        cv[:, g] = np.average(acc, axis=1)
        del K_u
    i = int(np.argmax(cv.ravel()))                      # first maximum, ridge outer, gamma inner
    ir, ig = divmod(i, len(grams))
    K_u = grams[ig][2]()
    F, wmin = krr_scores(K_u[:N, :N], y_pm, K_u[N:, :N], [RIDGE[ir]])
    del K_u
    out = {f'{tag}_ridge': RIDGE[ir], f'{tag}_cv_acc': float(cv[ir, ig]),
           f'{tag}_ridge_lo': int(ir == len(RIDGE) - 1), f'{tag}_ridge_hi': int(ir == 0),
           f'{tag}_n_grid': int(cv.size), f'{tag}_min_eig_train_gram': wmin,
           f'{tag}_cv_by_ridge': ';'.join(f'{r:g}={cv[k].max():.6f}' for k, r in enumerate(RIDGE))}
    if len(grams) > 1:
        nums = [g[1] for g in grams]
        out.update({f'{tag}_gamma': grams[ig][0], f'{tag}_gamma_value': grams[ig][1],
                    f'{tag}_gamma_lo': int(grams[ig][1] <= min(nums)), f'{tag}_gamma_hi': int(grams[ig][1] >= max(nums)),
                    f'{tag}_cv_gamma_by_ridge': ';'.join(f'{r:g}={grams[int(np.argmax(cv[k]))][0]}' for k, r in enumerate(RIDGE))})
    for m, v in wg2.test_scores(y_te, (F[:, 0] > 0).astype(int), F[:, 0]).items():
        out[f'{tag}_{m}'] = v
    out[f'{tag}_sec'] = round(time.time() - t, 1)
    if VERBOSE:
        print(f'    [time] {tag}: {time.time() - t:.1f}s ({cv.size} grid points)', flush=True)
    return out


# ----------------------------------------------------------------------------- retuned non-kernel arms
class OversampleMLP(BaseEstimator, ClassifierMixin):
    """OversampleMLP of the original run (results/2026-11_favourable_regime/fv_run.py: minority class
    oversampled to parity inside fit, early stopping on 10 percent of the fitted rows) with the learning
    rate, the patience of the early stopping and the epoch limit exposed."""

    def __init__(self, hidden_layer_sizes=(64,), alpha=1e-4, learning_rate_init=1e-3, n_iter_no_change=10,
                 max_iter=MLP_MAX_EPOCHS, random_state=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.n_iter_no_change = n_iter_no_change
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        small, big = (pos, neg) if len(pos) < len(neg) else (neg, pos)
        extra = rng.choice(small, size=len(big) - len(small), replace=True)
        idx = rng.permutation(np.concatenate([np.arange(len(y)), extra]))
        self.mlp_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha, early_stopping=True,
                                  learning_rate_init=self.learning_rate_init, n_iter_no_change=self.n_iter_no_change,
                                  max_iter=self.max_iter, random_state=self.random_state).fit(X[idx], y[idx])
        self.classes_ = self.mlp_.classes_
        return self

    def predict(self, X):
        return self.mlp_.predict(X)

    def predict_proba(self, X):
        return self.mlp_.predict_proba(X)


def _in_grid(params, grid):
    return all(params[k] in grid[k] for k in grid)


def _edges(tag, bp, grid, ordered):
    """Flags of the pick per hyperparameter: at the first (lo) or the last (hi) value of its grid list."""
    out = {}
    for k in ordered:
        out[f'{tag}_{k}_lo'] = int(bp[k] == grid[k][0])
        out[f'{tag}_{k}_hi'] = int(bp[k] == grid[k][-1])
    return out


def arm_grid(tag, kind, X_tr, y_tr, X_te, y_te, seed, n_jobs):
    """One retuned non-kernel arm on one feature set: GridSearchCV as in the original run (5-fold
    stratified CV accuracy, same folds, first maximum in grid order, refit on all training rows)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    t = time.time()
    if kind == 'mlp':
        est, grid, stored, fit_kw = OversampleMLP(random_state=seed), MLP_GRID, MLP_STORED, {}
    else:
        est, grid, stored = HistGradientBoostingClassifier(random_state=seed), HGB_GRID, HGB_STORED
        fit_kw = {'sample_weight': compute_sample_weight('balanced', y_tr)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(est, grid, scoring='accuracy', cv=cv, n_jobs=n_jobs, refit=True, error_score=np.nan)
    with parallel_backend('loky', inner_max_num_threads=1):   # one thread per worker (no oversubscription)
        gs.fit(X_tr, y_tr, **fit_kw)
    best, bp, res = gs.best_estimator_, gs.best_params_, gs.cv_results_
    score = best.decision_function(X_te) if hasattr(best, 'decision_function') else best.predict_proba(X_te)[:, 1]
    means = np.asarray(res['mean_test_score'], float)
    sub = [means[i] for i, p in enumerate(res['params']) if _in_grid(p, stored)]
    folds = np.column_stack([res[f'split{f}_test_score'] for f in range(5)])
    out = {f'{tag}_cv_acc': float(gs.best_score_), f'{tag}_n_grid': int(len(means)),
           f'{tag}_n_cv_fits_failed': int(np.isnan(folds).sum()),
           f'{tag}_cv_acc_stored_grid': float(np.nanmax(sub)), f'{tag}_n_stored_grid': int(len(sub)),
           f'{tag}_pick_in_stored_grid': int(_in_grid(bp, stored)),
           f'{tag}_hp': ';'.join(f'{k}={v}' for k, v in sorted(bp.items()))}
    for m, v in wg2.test_scores(y_te, best.predict(X_te), score).items():
        out[f'{tag}_{m}'] = v
    if kind == 'mlp':
        out.update(_edges(tag, bp, grid, ['hidden_layer_sizes', 'alpha', 'learning_rate_init', 'n_iter_no_change']))
        out[f'{tag}_refit_epochs'] = int(best.mlp_.n_iter_)
        out[f'{tag}_refit_at_epoch_limit'] = int(best.mlp_.n_iter_ >= MLP_MAX_EPOCHS)
    else:
        out.update(_edges(tag, bp, grid, ['learning_rate', 'max_depth', 'max_iter', 'min_samples_leaf']))
    out[f'{tag}_sec'] = round(time.time() - t, 1)
    if VERBOSE:
        print(f'    [time] {tag}: {time.time() - t:.1f}s ({len(means)} grid points)', flush=True)
    return out


# ----------------------------------------------------------------------------- one unit
def code_md5():
    """One checksum over the code files a unit runs (provenance: other work edits this clone)."""
    repo = os.path.dirname(RES)
    h = hashlib.md5()
    for f in [os.path.join(HERE, 'cmp_run.py'), os.path.join(WG2, 'wg2_run.py'), os.path.join(repo, 'qml_exact', 'data.py'),
              os.path.join(repo, 'qml_exact', 'kernels.py'), os.path.join(repo, 'qml_exact', 'geometry.py'),
              os.path.join(repo, 'qve', 'process.py')]:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


def stored_row(st, model, q, seed):
    r = st[(st.model == MODEL_LABEL[model]) & (st.variant == VARIANT) & (st.q == q) & (st.seed == seed)]
    assert len(r) == 1, 'unit not in the stored second widening'
    return r.iloc[0]


def run_unit(model, q, seed, n_jobs, st):
    variant = kernels.variant_by_name(VARIANT)
    t0 = time.time()
    # ---- as wg2_run.run_unit, line by line
    X, y_ins, _, _ = data.load_xy_model(model, seed)
    X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, seed)
    del X
    F_tr, F_te = data.prepare_features(q, X_tr, X_te)
    sc = StandardScaler().fit(X_tr)
    G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
    del X_tr, X_te
    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
    s_pca = kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    del Kr_u
    y01 = wg2.canonical(syn['huang'])
    y_tr, y_te = y01[:N], y01[N:]
    t_k = time.time() - t0
    # ---- reproduction of the stored unit, before any new arm
    s = stored_row(st, model, q, seed)
    row = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'label': 'huang',
           'n_train': N, 'n_test': n_te, 'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
           'rbf_gamma_scale': s_pca, 'k_star': K_STAR, 'cap_q': wg2.CAP_Q, 'cap_rbf': wg2.CAP_RBF,
           'host': os.uname().nodename, 'code_md5': CODE_MD5}
    ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
    row['degenerate'] = int(not ok)
    row['repro_same_rows'] = int(N == int(s.n_train) and n_te == int(s.n_test))
    row['repro_absdiff_pos_frac_train'] = abs(row['pos_frac_train'] - float(s.pos_frac_train))
    row['repro_absdiff_pos_frac_test'] = abs(row['pos_frac_test'] - float(s.pos_frac_test))
    if ok:
        t = time.time()
        gam = {name: fit for name, fit, _ in wg2.gamma_list(wg2.K_MAX, s_pca)}
        qs, qcap = wg2._q_final(Kq_u[:N, :N], y_tr, Kq_u[N:, :N], y_te, float(s[f'k{K_STAR}_q_C']), seed)
        rs, rcap = wg2._final_one('rbf', (float(s[f'k{K_STAR}_rbf_C']), gam[str(s[f'k{K_STAR}_rbf_gamma'])]), seed,
                                  F_tr, y_tr, F_te, y_te, wg2.CAP_RBF)
        row.update({'repro_q_svm_acc': qs['acc'], 'repro_rbf_svm_acc': rs['acc'],
                    'repro_absdiff_q_svm_acc': abs(qs['acc'] - float(s[f'k{K_STAR}_q_acc'])),
                    'repro_absdiff_rbf_svm_acc': abs(rs['acc'] - float(s[f'k{K_STAR}_rbf_acc'])),
                    'repro_q_svm_fit_capped': qcap, 'repro_rbf_svm_fit_capped': rcap,
                    'repro_sec': round(time.time() - t, 1)})
        # ---- new arms
        row.update(arm_krr('krr_q', [('quantum', float('nan'), lambda: Kq_u)], y_tr, y_te, seed))
        grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g))) for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
        row.update(arm_krr('krr_rbf', grams, y_tr, y_te, seed))
        row.update(arm_grid('pca_mlp_rt', 'mlp', F_tr, y_tr, F_te, y_te, seed, n_jobs))
        row.update(arm_grid('pca_hgb_rt', 'hgb', F_tr, y_tr, F_te, y_te, seed, n_jobs))
        row.update(arm_grid('full_mlp_rt', 'mlp', G_tr, y_tr, G_te, y_te, seed, n_jobs))
        row.update(arm_grid('full_hgb_rt', 'hgb', G_tr, y_tr, G_te, y_te, seed, n_jobs))
    row['sec_kernels'] = round(t_k, 1)
    row['sec_total'] = round(time.time() - t0, 1)
    if ok:   # the log line carries the reproduction check and the timings only, no score of a new arm
        print(f"{row['model']} {VARIANT} q={q} seed={seed} N={N}/{n_te} same rows {row['repro_same_rows']} "
              f"|stored - refit| test acc: quantum SVM {row['repro_absdiff_q_svm_acc']:.2e}, RBF SVM {row['repro_absdiff_rbf_svm_acc']:.2e}, "
              f"class share {row['repro_absdiff_pos_frac_train']:.2e} "
              f"[{row['sec_kernels']:.0f}s kernels, {row['sec_total']:.0f}s total]", flush=True)
    else:
        print(f"{row['model']} {VARIANT} q={q} seed={seed} DEGENERATE label", flush=True)
    return [row]


def selftest():
    """Closed form against sklearn.kernel_ridge.KernelRidge on random numbers (no project data)."""
    from sklearn.kernel_ridge import KernelRidge
    rng = np.random.RandomState(0)
    X, Xn = rng.randn(300, 5), rng.randn(40, 5)
    y = np.sign(rng.randn(300))
    K, Kn = rbf_kernel(X, gamma=0.3), rbf_kernel(Xn, X, gamma=0.3)
    ridges = [1e2, 1.0, 1e-2, 1e-4, 1e-6]
    F, wmin = krr_scores(K, y, Kn, ridges)
    worst = 0.0
    for j, r in enumerate(ridges):
        ref = KernelRidge(alpha=r, kernel='precomputed').fit(K, y).predict(Kn)
        worst = max(worst, float(np.max(np.abs(ref - F[:, j]) / (1.0 + np.abs(ref)))))
    print(f'selftest: largest relative difference to KernelRidge over {len(ridges)} ridge values: {worst:.2e} '
          f'(smallest eigenvalue of the Gram {wmin:.2e})')
    assert worst < 1e-5, 'closed form differs from KernelRidge'
    n_mlp = int(np.prod([len(v) for v in MLP_GRID.values()]))
    n_hgb = int(np.prod([len(v) for v in HGB_GRID.values()]))
    print(f'grid sizes: ridge {len(RIDGE)}, RBF kernel ridge {len(RIDGE)} x 12, MLP {n_mlp}, gradient boosting {n_hgb}')
    assert all(v in MLP_GRID[k] for k in MLP_STORED for v in MLP_STORED[k])
    assert all(v in HGB_GRID[k] for k in HGB_STORED for v in HGB_STORED[k])
    print('selftest passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, help='0-39: seed (20) x encoder (2, order of MODEL_LIST); the five q')
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    global CODE_MD5
    CODE_MD5 = code_md5()
    load_wg2()
    assert wg2.CAP_Q == 50_000_000 and wg2.CAP_RBF == 50_000_000, 'caps of the second widening expected'
    st = pd.read_csv(os.path.join(WG2, 'per_seed.csv'), dtype={f'k{K_STAR}_rbf_gamma': str})
    if a.index is not None:
        seeds = [a.index // 2]
        a.model = MODEL_LIST[a.index % 2]
    else:
        seeds = data.parse_seeds(a.seeds)
    models = [a.model] if a.model is not None else MODEL_LIST
    qs = [a.q] if a.q is not None else Q_LIST
    os.makedirs(a.out, exist_ok=True)
    for seed in seeds:
        for q in qs:
            for model in models:
                dest = os.path.join(a.out, f'{MODEL_LABEL[model]}_{VARIANT}_q{q}_s{seed}.csv')
                if os.path.exists(dest):
                    print(f'skip (done): {os.path.basename(dest)}', flush=True)
                    continue
                rows = run_unit(model, q, seed, a.n_jobs, st)
                tmp = dest + f'.tmp{os.getpid()}'
                pd.DataFrame(rows).to_csv(tmp, index=False)
                os.replace(tmp, dest)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
