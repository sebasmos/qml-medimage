#!/usr/bin/env python
"""
fv_run.py -- results/2026-11_favourable_regime (experiment X15): engineered-label arm of the feature-map
screen with held-out TEST scores and tuned classical controls.  Design and decision rule: RUNBOOK.md
(committed before the first production job).

  python fv_run.py --index 0            SLURM array index (0-23): seed set x map; both encoders, all five q
  python fv_run.py --model rad-dino --variant bsp_b1 --q 4 --seeds 0-0 [--out DIR]

One CSV per (encoder, map, q, seed) under parts/ (per-seed aggregates only: no rows, labels, kernels,
scores or identifiers are written anywhere).  A finished (cell, seed) file is skipped, so a requeued
task resumes.

Shared code reused without change: qml_exact.data (paper split and preprocessing), qml_exact.kernels
(featuremap_kernels, the 12 maps of the screen), qml_exact.geometry (synthetic_labels,
geometric_difference, model_complexity), qml_exact.svm (cv_svc for the stored-screen arm).  The
classical candidate set and grids are the Band C set of results/2026-11_method_best_classical/run.py
(copied here so the classes pickle under joblib); the only change is the CV scoring (accuracy, see
RUNBOOK section 4).
"""
import argparse
import importlib.util
import os
import sys
import time

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from sklearn.exceptions import ConvergenceWarning
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, svm  # noqa: E402

# seeded PCA of this clone (qve/process.py), as in rerun_v2 and best_classical
_spec = importlib.util.spec_from_file_location('qve_process_clone', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

# 'medsiglip-448' in qml_exact.data.MODELS is the clean v2 folder (medsiglip-448-embeddings-v2/20-seeds).
MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
assert data.MODELS['medsiglip-448'][0].endswith('medsiglip-448-embeddings-v2/20-seeds')
Q_LIST = [4, 6, 8, 11, 16]
VARIANT_NAMES = kernels.VARIANT_NAMES
SEED_SETS = [(0, 9), (10, 19)]
LAMBDA_MAIN = 1e-2
C_GRID = [0.01, 0.1, 1, 10, 100]
CLASSIFIERS = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
MIN_TRAIN_CLASS, MIN_TEST_CLASS = 10, 2
VERBOSE = bool(os.environ.get('FV_VERBOSE'))
MAX_ITER = 5_000_000   # libsvm iteration cap for the precomputed-kernel fits; capped fits are counted
warnings.filterwarnings('ignore', category=ConvergenceWarning)


class OversampleMLP(BaseEstimator, ClassifierMixin):
    """Copy of results/2026-11_method_best_classical/run.py::OversampleMLP (minority class oversampled to
    parity inside fit, so inside every CV training fold)."""

    def __init__(self, hidden_layer_sizes=(64,), alpha=1e-4, random_state=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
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
                                  max_iter=500, random_state=self.random_state).fit(X[idx], y[idx])
        self.classes_ = self.mlp_.classes_
        return self

    def predict(self, X):
        return self.mlp_.predict(X)

    def predict_proba(self, X):
        return self.mlp_.predict_proba(X)


def candidates(seed):
    """Band C candidate set and grids, copied from results/2026-11_method_best_classical/run.py."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    return {
        'logreg': (LogisticRegression(class_weight='balanced', max_iter=5000),
                   {'C': [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]}),
        'svm_rbf': (SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID),
        'rf': (RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=1),
               {'n_estimators': [200, 500], 'max_depth': [None, 8], 'min_samples_leaf': [1, 5]}),
        'hgb': (HistGradientBoostingClassifier(random_state=seed),
                {'learning_rate': [0.03, 0.1], 'max_depth': [3, 6], 'max_iter': [100, 300]}),
        'mlp': (OversampleMLP(random_state=seed),
                {'hidden_layer_sizes': [(64,), (128, 64)], 'alpha': [1e-4, 1e-2, 1.0]}),
    }


def test_scores(y_te, pred, score):
    return {'acc': float(accuracy_score(y_te, pred)),
            'bacc': float(balanced_accuracy_score(y_te, pred)),
            'f1': float(f1_score(y_te, pred, pos_label=1, zero_division=0)),
            'auc': float(roc_auc_score(y_te, score))}


def _svc(C, seed):
    return SVC(kernel='precomputed', C=C, class_weight='balanced', random_state=seed, max_iter=MAX_ITER)


def _cv_fit(K_tr, y_tr, tr, va, C, seed):
    clf = _svc(C, seed).fit(K_tr[np.ix_(tr, tr)], y_tr[tr])
    return float(accuracy_score(y_tr[va], clf.predict(K_tr[np.ix_(va, tr)]))), int(clf.n_iter_.max() >= MAX_ITER)


def _final_fit(K_tr, y_tr, K_te, y_te, C, seed):
    clf = _svc(C, seed).fit(K_tr, y_tr)
    return test_scores(y_te, clf.predict(K_te), clf.decision_function(K_te)), int(clf.n_iter_.max() >= MAX_ITER)


def kernel_arms(prefix, K_tr, y_tr, K_te, y_te, seed, grid, n_jobs):
    """Precomputed-kernel SVC (libsvm), class-balanced.  <prefix>_c1: C = 1 (the stored-screen
    classifier).  If the grid has more than one value, <prefix>_tuned: C by 5-fold stratified CV
    accuracy on the training rows (first maximum in grid order).  Test rows are scored once, after
    the choice.  Fits run in threads (libsvm releases the GIL), so no array is written anywhere.
    <prefix>_n_capped counts fits stopped by the iteration cap MAX_ITER."""
    t_c = time.time()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(y_tr)), y_tr))
    jobs = [(C, tr, va) for C in grid for tr, va in folds]
    res = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_cv_fit)(K_tr, y_tr, tr, va, C, seed) for C, tr, va in jobs)
    cv = {C: float(np.mean([r[0] for (c, _, _), r in zip(jobs, res) if c == C])) for C in grid}
    capped = sum(r[1] for r in res)
    out = {f'{prefix}_c1_cv_acc': cv[1]}
    finals = [1] if len(grid) == 1 else [1, max(grid, key=lambda C: (cv[C], -grid.index(C)))]
    fin = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_final_fit)(K_tr, y_tr, K_te, y_te, C, seed) for C in finals)
    capped += sum(f[1] for f in fin)
    for k, v in fin[0][0].items():
        out[f'{prefix}_c1_{k}'] = v
    if len(grid) > 1:
        best = finals[1]
        out.update({f'{prefix}_tuned_cv_acc': cv[best], f'{prefix}_tuned_C': best,
                    f'{prefix}_tuned_C_at_edge': int(best in (grid[0], grid[-1]))})
        for k, v in fin[1][0].items():
            out[f'{prefix}_tuned_{k}'] = v
    out[f'{prefix}_n_capped'] = int(capped)
    if VERBOSE:
        print(f'    [time] kernel {prefix} grid={grid}: {time.time() - t_c:.1f}s capped={capped}', flush=True)
    return out


def tuned_linear(F_tr, y_tr, F_te, y_te, seed, n_jobs):
    """lin_tuned: linear SVM (liblinear primal, class-balanced) on the PCA-q features, C from C_GRID by
    5-fold stratified CV accuracy on the training rows."""
    t_c = time.time()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(LinearSVC(class_weight='balanced', dual=False, max_iter=20000, random_state=seed), {'C': C_GRID},
                      scoring='accuracy', cv=cv, n_jobs=n_jobs, refit=True, error_score='raise')
    with parallel_backend('loky', inner_max_num_threads=1):
        gs.fit(F_tr, y_tr)
    best = gs.best_estimator_
    C = gs.best_params_['C']
    out = {'lin_tuned_cv_acc': float(gs.best_score_), 'lin_tuned_C': C,
           'lin_tuned_C_at_edge': int(C in (C_GRID[0], C_GRID[-1]))}
    for k, v in test_scores(y_te, best.predict(F_te), best.decision_function(F_te)).items():
        out[f'lin_tuned_{k}'] = v
    if VERBOSE:
        print(f'    [time] lin_tuned: {time.time() - t_c:.1f}s', flush=True)
    return out


def classical_arms(F_tr, y_tr, F_te, y_te, seed, n_jobs, fs):
    """The five Band C classifiers on one feature set, tuned by 5-fold stratified CV accuracy on the
    training rows; columns <fs>_<clf>_{cv_acc, acc, bacc, f1, auc, hp}."""
    out = {}
    for name, (est, grid) in candidates(seed).items():
        t_c = time.time()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        gs = GridSearchCV(est, grid, scoring='accuracy', cv=cv, n_jobs=n_jobs, refit=True, error_score='raise')
        with parallel_backend('loky', inner_max_num_threads=1):   # one thread per worker (no oversubscription)
            if name == 'hgb':
                gs.fit(F_tr, y_tr, sample_weight=compute_sample_weight('balanced', y_tr))
            else:
                gs.fit(F_tr, y_tr)
        best = gs.best_estimator_
        score = best.decision_function(F_te) if hasattr(best, 'decision_function') else best.predict_proba(F_te)[:, 1]
        out[f'{fs}_{name}_cv_acc'] = float(gs.best_score_)
        for k, v in test_scores(y_te, best.predict(F_te), score).items():
            out[f'{fs}_{name}_{k}'] = v
        out[f'{fs}_{name}_hp'] = ';'.join(f'{k}={v}' for k, v in sorted(gs.best_params_.items()))
        if VERBOSE:
            print(f'    [time] {fs} {name}: {time.time() - t_c:.1f}s', flush=True)
    return out


def pick_best(row, sets, how):
    """Best classical candidate over the feature sets in `sets`: how = 'cv' -> highest CV accuracy on the
    training rows (ties: pca before full, then logreg, svm_rbf, rf, hgb, mlp); how = 'oracle' -> highest
    TEST accuracy (optimistic for the classical side, never used for a decision)."""
    cands = [(fs, c) for fs in sets for c in CLASSIFIERS]
    key = 'cv_acc' if how == 'cv' else 'acc'
    vals = [row[f'{fs}_{c}_{key}'] for fs, c in cands]
    fs, c = cands[int(np.argmax(vals))]
    return fs, c


def canonical(ys):
    """+-1 label -> 0/1 with class 1 the minority over all rows (the eigenvector sign is arbitrary)."""
    y01 = (ys > 0).astype(int)
    return 1 - y01 if y01.mean() > 0.5 else y01


def run_seed(model, variant_name, q, seed, n_jobs):
    variant = kernels.variant_by_name(variant_name)
    t0 = time.time()
    X, y_ins, _, _ = data.load_xy_model(model, seed)
    X_tr, y_tr_ins, _, _, X_te, y_te_ins = data.split_like_qsvm(X, y_ins, seed)
    del X
    F_tr, F_te = data.prepare_features(q, X_tr, X_te)
    sc = StandardScaler().fit(X_tr)
    G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
    del X_tr, X_te
    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])

    # kernels on train + test rows (one Gram each); blocks: [:N, :N] train, [N:, :N] test x train
    Kq_u, _, extra = kernels.featuremap_kernels(variant, F_u, F_u[:1])
    gamma = kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=gamma)
    Kl_u = F_u @ F_u.T
    blocks = {k: (K[:N, :N], K[N:, :N]) for k, K in [('q', Kq_u), ('rbf', Kr_u), ('lin', Kl_u)]}
    t_k = time.time() - t0

    # geometry on the training Gram, as in the screen (trace-normalised, lambda = 1e-2 N)
    eig = {k: geometry.eigh_trace_normalised(blocks[k][0]) for k in blocks}
    lam = LAMBDA_MAIN * N
    conc = geometry.concentration(blocks['q'][0])
    geo = {'g_rbf_to_q': geometry.geometric_difference(*eig['rbf'], *eig['q'], lam),
           'g_q_to_rbf': geometry.geometric_difference(*eig['q'], *eig['rbf'], lam),
           'g_lin_to_q': geometry.geometric_difference(*eig['lin'], *eig['q'], lam),
           'offdiag_mean': conc['offdiag_mean'], 'offdiag_frac_lt_1e-3': conc['offdiag_frac_lt_1e-3'],
           'eff_rank': conc['eff_rank']}

    # labels from the quantum kernel geometry on train + test rows (Huang et al. 2021 relabel all rows)
    syn = geometry.synthetic_labels(Kq_u, Kr_u, LAMBDA_MAIN)
    geo['g_centred_rbf_to_q_union'] = syn['g_centred_rbf_to_q']
    # stored-screen arm: label from the TRAINING Gram only, 5-fold CV, C = 1 (continuity with the screen)
    syn_tr = geometry.synthetic_labels(blocks['q'][0], blocks['rbf'][0], LAMBDA_MAIN)
    t_g = time.time() - t0 - t_k

    rows = []
    for lab in ['huang', 'top1']:
        y01 = canonical(syn[lab])
        y_tr, y_te = y01[:N], y01[N:]
        row = {'model': MODEL_LABEL[model], 'variant': variant_name, 'q': q, 'seed': seed, 'label': lab,
               'n_train': N, 'n_test': n_te, 'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
               'agree_insurance_train': float(max((y_tr == y_tr_ins).mean(), 1 - (y_tr == y_tr_ins).mean())),
               'rbf_gamma_scale': gamma}
        row.update(geo)
        row.update({f'extra_{k}': v for k, v in extra.items()})
        y_pm = (2 * y_tr - 1).astype(np.float64)
        for k in blocks:
            row[f's_{k}'] = geometry.model_complexity(*eig[k], y_pm, lam)[0]
        ok = (min(y_tr.sum(), N - y_tr.sum()) >= MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= MIN_TEST_CLASS)
        row['degenerate'] = int(not ok)
        if ok:
            for k in blocks:
                row.update(kernel_arms(k, blocks[k][0], y_tr, blocks[k][1], y_te, seed,
                                       C_GRID if k == 'q' else [1], n_jobs))
            row.update(tuned_linear(F_tr, y_tr, F_te, y_te, seed, n_jobs))
            row.update(classical_arms(F_tr, y_tr, F_te, y_te, seed, n_jobs, 'pca') if lab == 'huang'
                       else {})
            if lab == 'huang':
                row.update(classical_arms(G_tr, y_tr, G_te, y_te, seed, n_jobs, 'full'))
                for sname, sets in [('bestpca', ['pca']), ('bestfull', ['full']), ('bestpooled', ['pca', 'full'])]:
                    for how in ['cv', 'oracle']:
                        fs, c = pick_best(row, sets, how)
                        tag = sname if how == 'cv' else f'{sname}_oracle'
                        row[f'{tag}_pick'] = f'{fs}:{c}'
                        for m in ['acc', 'bacc', 'f1', 'auc']:
                            row[f'{tag}_{m}'] = row[f'{fs}_{c}_{m}']
                # stored-screen arm (train-only label, CV, C = 1)
                ys = (syn_tr['huang'] > 0).astype(int)
                if 5 <= ys.sum() < N - 5:
                    for k, short in [('q', 'q'), ('rbf', 'rbf'), ('lin', 'lin')]:
                        f1, acc, auc = svm.cv_svc(blocks[k][0], ys, seed=seed)
                        row.update({f'storedcv_{short}_f1': f1, f'storedcv_{short}_acc': acc, f'storedcv_{short}_auc': auc})
            else:
                # top1 (secondary label): tuned RBF SVM on the PCA features only
                est, grid = candidates(seed)['svm_rbf']
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                gs = GridSearchCV(est, grid, scoring='accuracy', cv=cv, n_jobs=n_jobs, refit=True)
                with parallel_backend('loky', inner_max_num_threads=1):
                    gs.fit(F_tr, y_tr)
                best = gs.best_estimator_
                row['pca_svm_rbf_cv_acc'] = float(gs.best_score_)
                for k, v in test_scores(y_te, best.predict(F_te), best.decision_function(F_te)).items():
                    row[f'pca_svm_rbf_{k}'] = v
                row['pca_svm_rbf_hp'] = ';'.join(f'{k}={v}' for k, v in sorted(gs.best_params_.items()))
        row['sec_kernels'] = round(t_k, 1)
        row['sec_geometry'] = round(t_g, 1)
        row['sec_total'] = round(time.time() - t0, 1)
        rows.append(row)
    h = rows[0]
    if not h['degenerate']:
        print(f"{h['model']} {variant_name} q={q} seed={seed} N={N}/{n_te} pos={h['pos_frac_train']:.2f} "
              f"g(rbf->Q)={h['g_rbf_to_q']:.3f} test acc q_tuned/rbf_tuned/lin_tuned/best="
              f"{h['q_tuned_acc']:.3f}/{h['pca_svm_rbf_acc']:.3f}/{h['lin_tuned_acc']:.3f}/{h['bestpooled_acc']:.3f} "
              f"({h['bestpooled_pick']}) [{h['sec_kernels']:.0f}s kernels, {h['sec_total']:.0f}s total]", flush=True)
    else:
        print(f"{h['model']} {variant_name} q={q} seed={seed} DEGENERATE label pos={h['pos_frac_train']:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, help='0-23: seed set (2: 0-9, 10-19) x map (12); both encoders, all five q')
    ap.add_argument('--model', choices=MODEL_LIST, help='one encoder; default both')
    ap.add_argument('--variant', choices=VARIANT_NAMES)
    ap.add_argument('--q', type=int, help='one q; default all of Q_LIST')
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    if a.index is not None:
        lo, hi = SEED_SETS[a.index // len(VARIANT_NAMES)]
        seeds = list(range(lo, hi + 1))
        a.variant = VARIANT_NAMES[a.index % len(VARIANT_NAMES)]
    else:
        seeds = data.parse_seeds(a.seeds)
    models = [a.model] if a.model is not None else MODEL_LIST
    qs = [a.q] if a.q is not None else Q_LIST
    os.makedirs(a.out, exist_ok=True)
    for seed in seeds:
        for model in models:
            for q in qs:
                dest = os.path.join(a.out, f'{MODEL_LABEL[model]}_{a.variant}_q{q}_s{seed}.csv')
                if os.path.exists(dest):
                    print(f'skip (done): {os.path.basename(dest)}', flush=True)
                    continue
                rows = run_seed(model, a.variant, q, seed, a.n_jobs)
                tmp = dest + f'.tmp{os.getpid()}'
                pd.DataFrame(rows).to_csv(tmp, index=False)
                os.replace(tmp, dest)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
