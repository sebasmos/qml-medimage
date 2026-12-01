#!/usr/bin/env python
"""
run.py -- results/2026-11_scale_v3 (experiment X5, scale section on clean embeddings).  Design, arms,
seeds, metric and the fixed decision rule are in RUNBOOK.md of this folder (committed before any job).

One task = (preprocessing arm, encoder, q), seeds 0-9, four bandwidth factors.  Exact MPS fidelity
kernel on CPU (qml_exact.kernels.mps_kernel, O(q) per pair), raw kernels in every SVM.

  python run.py --index 0-131 --workers 8 --out <parts dir>      (0-65: seeds 0-4, 66-131: seeds 5-9)
  python run.py --prep train_only --model rad-dino --q 20 --seeds 0 --workers 8 --out <dir>

Index map: index = 66 * seed_chunk + 33 * prep_i + 11 * model_i + q_i with
  SEED_CHUNKS = [0-4, 5-9]   (only a split of the same 10 seeds over two jobs)
  PREPS  = [train_only, transductive]
  MODELS = [medsiglip-448 (v2 folder, all seeds real MedSigLIP), rad-dino, vit-patch32-cls]
  Q_LIST = [20, 24, 28, 32, 48, 64, 96, 128, 256, 512, full]

Output: one CSV per task with one row per (seed, beta): per-seed aggregate metrics only, no per-row
field (no ids, labels, scores or predictions).  Resumable: finished seeds in an existing part are kept.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, svm  # noqa: E402

PREPS = ['train_only', 'transductive']
MODEL_LIST = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
Q_LIST = [20, 24, 28, 32, 48, 64, 96, 128, 256, 512, 'full']
BETAS = ['1', '1/2', '1/4', '1/sqrt(q/16)']
C_GRID = [0.01, 0.1, 1, 10, 100]                 # = svm.RBF_GRID['C']
GAMMA_MULT = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]    # wide RBF arm: gamma = mult * gamma_scale
LAMBDA_REL = 1e-2
N_FOLDS = 5
SEED_CHUNKS = ['0-4', '5-9']


def prepare(q, X_tr, X_te, prep):
    """StandardScaler (train) -> PCA-q (train, deterministic full SVD) -> MinMax to [-1, 1].
    prep = 'transductive': MinMax fitted on train + test (fix_leakage=False, the path of every earlier
    scale run).  prep = 'train_only': MinMax fitted on train only (fix_leakage=True); test angles are
    not clipped.  q == 'full' skips PCA."""
    train_only = prep == 'train_only'
    if q == 'full':
        std = StandardScaler().fit(X_tr)
        F_tr, F_te = std.transform(X_tr), std.transform(X_te)
        fit_on = F_tr if train_only else np.append(F_tr, F_te, axis=0)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(fit_on)
        F_tr, F_te = mm.transform(F_tr), mm.transform(F_te)
    else:
        F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=train_only, pi_angles=False)
    return np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)


def _fit_fold(K, y, tr, va, C):
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced')
    clf.fit(K[np.ix_(tr, tr)], y[tr])
    return float(f1_score(y[va], clf.predict(K[np.ix_(va, tr)]), pos_label=1, zero_division=0))


def _fit_full(Ktr, ytr, Kte, yte, C):
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced')
    clf.fit(Ktr, ytr)
    pred = clf.predict(Kte)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_auc': float(roc_auc_score(yte, clf.decision_function(Kte))),
            'test_acc': float(accuracy_score(yte, pred)), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
            'n_pred_pos': int(pred.sum())}


def c_sweep(Ktr, ytr, Kte, yte, folds, n_jobs):
    """Balanced SVC on a precomputed kernel for every C in C_GRID: mean inner-CV F1 (train split only)
    and the test metrics of the refit on the whole train split.  Returns {C: dict}."""
    cv = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(Ktr, ytr, tr, va, C) for C in C_GRID for tr, va in folds)
    full = Parallel(n_jobs=n_jobs)(delayed(_fit_full)(Ktr, ytr, Kte, yte, C) for C in C_GRID)
    out = {}
    for i, C in enumerate(C_GRID):
        d = dict(full[i])
        d['cv_f1'] = float(np.mean(cv[i * len(folds):(i + 1) * len(folds)]))
        out[C] = d
    return out


def pick(sweep):
    """C with the highest mean inner-CV F1; ties go to the smaller C (first in grid order)."""
    best = max(C_GRID, key=lambda C: (sweep[C]['cv_f1'], -C_GRID.index(C)))
    return best, sweep[best]


def classical_block(F_tr, F_te, y_tr, y_te, seed, n_jobs, folds):
    N, n = F_tr.shape
    out = {}
    K_lin_tr, K_lin_te = F_tr @ F_tr.T, F_te @ F_tr.T
    gamma = 1.0 / (n * F_tr.var())
    K_rbf_tr, K_rbf_te = rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma)
    # fixed-C arms, exactly as results/2026-11_scale/run.py
    for name, Ktr, Kte in [('lin', K_lin_tr, K_lin_te), ('rbf', K_rbf_tr, K_rbf_te)]:
        out.update({f'{name}_bal_{k}': v for k, v in svm.fit_eval_raw(Ktr, y_tr, Kte, y_te, 'balanced').items()})
    # tuned RBF, primary: the band-table definition (svm.classical_baselines_for_q, method svm_rbf_cv)
    gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                      scoring='f1', cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
                      n_jobs=n_jobs, refit=True)
    gs.fit(F_tr, y_tr)
    best = gs.best_estimator_
    pred = best.predict(F_te)
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    out.update({'rbfcv_test_f1': f1, 'rbfcv_test_auc': float(roc_auc_score(y_te, best.decision_function(F_te))),
                'rbfcv_test_acc': float(accuracy_score(y_te, pred)),
                'rbfcv_collapse': int(pred.sum() == 0 or f1 == 0.0), 'rbfcv_n_pred_pos': int(pred.sum()),
                'rbfcv_C': float(gs.best_params_['C']), 'rbfcv_gamma': str(gs.best_params_['gamma']),
                'rbfcv_cv_f1': float(gs.best_score_)})
    # tuned linear (C by the same folds)
    sw = c_sweep(K_lin_tr, y_tr, K_lin_te, y_te, folds, n_jobs)
    C, d = pick(sw)
    out.update({'lincv_test_f1': d['test_f1'], 'lincv_test_auc': d['test_auc'], 'lincv_collapse': d['collapse'],
                'lincv_n_pred_pos': d['n_pred_pos'], 'lincv_C': C, 'lincv_cv_f1': d['cv_f1']})
    # tuned RBF, sensitivity: gamma relative to the 'scale' value, same C grid, same folds
    D2 = euclidean_distances(F_tr, squared=True)
    D2_te = euclidean_distances(F_te, F_tr, squared=True)
    bestw = None
    for m in GAMMA_MULT:
        sw = c_sweep(np.exp(-m * gamma * D2), y_tr, np.exp(-m * gamma * D2_te), y_te, folds, n_jobs)
        C, d = pick(sw)
        if bestw is None or d['cv_f1'] > bestw[2]['cv_f1']:
            bestw = (m, C, d)
    m, C, d = bestw
    out.update({'rbfwide_test_f1': d['test_f1'], 'rbfwide_test_auc': d['test_auc'], 'rbfwide_collapse': d['collapse'],
                'rbfwide_n_pred_pos': d['n_pred_pos'], 'rbfwide_C': C, 'rbfwide_gamma_mult': m, 'rbfwide_cv_f1': d['cv_f1']})
    eig_c = {name: geometry.eigh_trace_normalised(K) for name, K in [('lin', K_lin_tr), ('rbf', K_rbf_tr)]}
    er_c = {name: geometry.eff_rank(K) for name, K in [('lin', K_lin_tr), ('rbf', K_rbf_tr)]}
    return out, gamma, eig_c, er_c


def run_seed(prep, model, q, seed, workers, betas):
    t0 = time.time()
    X, y, classes, _ = data.load_xy_model(model, seed)
    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    D = X.shape[1]
    del X
    F_tr, F_te = prepare(q, X_tr, X_te, prep)
    if prep == 'transductive':      # must be the path of the earlier scale runs, bit for bit
        G_tr, G_te = data.prepare_features(q, X_tr, X_te)
        assert np.array_equal(F_tr, G_tr) and np.array_equal(F_te, G_te)
        del G_tr, G_te
    del X_tr, X_te
    N, n = F_tr.shape
    lam = LAMBDA_REL * N
    y_pm = (2 * y_tr - 1).astype(np.float64)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(N), y_tr))
    cls, gamma, eig_c, er_c = classical_block(F_tr, F_te, y_tr, y_te, seed, workers, folds)
    s_c = {name: geometry.model_complexity(w, V, y_pm, lam)[0] for name, (w, V) in eig_c.items()}
    t_c = time.time() - t0
    rows = []
    for bname in betas:
        tb = time.time()
        beta = kernels.beta_value(bname, n)
        Kq_raw = kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)
        Kq_tr = np.round(Kq_raw, 8)
        np.fill_diagonal(Kq_tr, 1.0)
        Kq_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)
        t_k = time.time() - tb
        row = {'prep': prep, 'model': model, 'q_label': str(q), 'q': n, 'embedding_dim': D, 'seed': seed,
               'beta_name': bname, 'beta': beta, 'N_train': N, 'N_test': len(y_te),
               'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()), 'gamma_scale': gamma, 'lambda': lam,
               'test_abs_angle_max': float(np.abs(F_te).max()),
               'test_frac_outside_unit': float((np.abs(F_te) > 1.0).mean())}
        row.update(geometry.concentration_full(Kq_tr, Kq_raw))
        del Kq_raw
        row.update({f'qsvm_bal_{k}': v for k, v in svm.fit_eval_raw(Kq_tr, y_tr, Kq_te, y_te, 'balanced').items()})
        row.update({f'qsvm_unbal_{k}': v for k, v in svm.fit_eval_raw(Kq_tr, y_tr, Kq_te, y_te, None).items()})
        sw = c_sweep(Kq_tr, y_tr, Kq_te, y_te, folds, workers)
        for C in C_GRID:
            row[f'qsvm_bal_cvf1_C{C}'] = sw[C]['cv_f1']
            row[f'qsvm_bal_testf1_C{C}'] = sw[C]['test_f1']
            row[f'qsvm_bal_testauc_C{C}'] = sw[C]['test_auc']
            row[f'qsvm_bal_collapse_C{C}'] = sw[C]['collapse']
            row[f'qsvm_bal_npos_C{C}'] = sw[C]['n_pred_pos']
        C, d = pick(sw)
        row.update({'qcv_test_f1': d['test_f1'], 'qcv_test_auc': d['test_auc'], 'qcv_collapse': d['collapse'],
                    'qcv_n_pred_pos': d['n_pred_pos'], 'qcv_C': C, 'qcv_cv_f1': d['cv_f1']})
        row.update(cls)
        wQ, VQ = geometry.eigh_trace_normalised(Kq_tr)
        row['s_Q'] = geometry.model_complexity(wQ, VQ, y_pm, lam)[0]
        for cname, (wC, VC) in eig_c.items():
            row[f'g_{cname}_to_Q'] = geometry.geometric_difference(wC, VC, wQ, VQ, lam)
            row[f'g_Q_to_{cname}'] = geometry.geometric_difference(wQ, VQ, wC, VC, lam)
            row[f's_{cname}'] = s_c[cname]
            row[f'eff_rank_{cname}'] = er_c[cname]
        row['t_kernel_s'] = t_k
        row['t_total_s'] = time.time() - tb
        rows.append(row)
        print(f'{prep} {model} q={q}({n}) seed={seed} beta={bname}={beta:.4f} N={N} '
              f'fr<1e-3={row["frac_below_1e-3"]:.3f} F1 qC1={row["qsvm_bal_test_f1"]:.3f} '
              f'qcv={row["qcv_test_f1"]:.3f}(C={C}) rbfC1={cls["rbf_bal_test_f1"]:.3f} '
              f'rbfcv={cls["rbfcv_test_f1"]:.3f} lin={cls["lin_bal_test_f1"]:.3f} '
              f'[kernels {t_k:.0f}s, beta {time.time() - tb:.0f}s]', flush=True)
    print(f'  seed {seed} done in {time.time() - t0:.0f}s (classical {t_c:.0f}s) classes={classes}', flush=True)
    return rows


def run(prep, model, q, seeds, out_dir, workers, betas):
    os.makedirs(out_dir, exist_ok=True)
    part = os.path.join(out_dir, f'{prep}__{model}_q{q}__s{min(seeds)}-{max(seeds)}.csv')
    rows = []
    if os.path.exists(part):
        old = pd.read_csv(part)
        cnt = old.groupby('seed').size()
        keep = [s for s in cnt.index if cnt[s] == len(betas)]
        rows = old[old.seed.isin(keep)].to_dict('records')
        print(f'resume: {len(keep)} finished seeds in {part}: {sorted(keep)}', flush=True)
    done = {r['seed'] for r in rows}
    for seed in seeds:
        if seed in done:
            continue
        rows.extend(run_seed(prep, model, q, seed, workers, betas))
        tmp = part + '.tmp'
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, part)                                   # atomic checkpoint after every seed
    print(f'wrote {part} ({len(rows)} rows)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', choices=PREPS)
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', help="int or 'full'")
    ap.add_argument('--index', type=int, help='0-131 -> (seed chunk, prep, model, q)')
    ap.add_argument('--seeds', default=None, help="default: the chunk of --index, or 0-9 without --index")
    ap.add_argument('--betas', default=','.join(BETAS))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.index is not None:
        nq, nm = len(Q_LIST), len(MODEL_LIST)
        if a.seeds is None:
            a.seeds = SEED_CHUNKS[a.index // (nq * nm * len(PREPS))]
        a.prep = PREPS[(a.index // (nq * nm)) % len(PREPS)]
        a.model = MODEL_LIST[(a.index // nq) % nm]
        a.q = Q_LIST[a.index % nq]
    if a.prep is None or a.model is None or a.q is None:
        sys.exit('need --prep, --model and --q, or --index')
    q = a.q if a.q == 'full' else int(a.q)
    run(a.prep, a.model, q, data.parse_seeds(a.seeds or '0-9'), a.out, a.workers, a.betas.split(','))
