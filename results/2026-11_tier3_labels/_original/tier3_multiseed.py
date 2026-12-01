#!/usr/bin/env python
"""
tier3_multiseed.py -- Experiment C: tuned balanced QSVM vs tuned balanced classical baselines,
one (model, q), seeds inside the task. Insurance label (Private = 1 = minority = positive).

Per seed:
  split_like_qsvm (80/10/10 stratified, random_state=seed); features data_prepare_cv(q, train, test)
  folds = StratifiedKFold(5, shuffle=True, random_state=seed) on the TRAIN split (test never seen)
  qsvm_tuned  : for beta in {1/4, 1/2, 1, 2}: raw fidelity kernel on beta * F (one kernel per beta);
                for C in {0.1, 0.3, 1, 3, 10, 30, 100}: 5-fold CV minority F1 (balanced SVC, precomputed
                sub-blocks). Pick (beta, C) with the best mean CV F1 (ties: first in grid order, beta
                ascending then C ascending). Refit on the full train Gram, evaluate on the raw test block.
  rbf_tuned   : GridSearchCV SVC(rbf, balanced), C same grid, gamma in {0.1, 0.3, 1, 3, 10} x scale,
                scale = 1 / (q Var(F_train)); scoring f1 (pos_label 1), same folds.
  linear_tuned: GridSearchCV SVC(linear, balanced), C same grid.
  logreg_tuned: GridSearchCV LogisticRegression(balanced, max_iter 5000), C same grid.
Rows: model, q, seed, method, hyperparams, cv_f1, test_f1, test_accuracy, test_auc_decision,
      n_pred_pos, collapse, ... Output: <out>/<model>_q<q>.csv. Aggregates only.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t3_common as T  # noqa: E402

C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]
BETA_GRID = [0.25, 0.5, 1.0, 2.0]
GAMMA_FACTORS = [0.1, 0.3, 1, 3, 10]
MODEL_LIST = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
Q_LIST = [4, 6, 8, 11, 16]


def hp_str(d):
    return ';'.join(f'{k}={v}' for k, v in d.items())


def run_classical(name, est, grid, Ftr, y_tr, Fte, y_te, cv, n_jobs):
    t0 = time.time()
    gs = GridSearchCV(est, grid, scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
    gs.fit(Ftr, y_tr)
    best = gs.best_estimator_
    row = T.test_metrics(y_te, best.predict(Fte), best.decision_function(Fte))
    row.update({'method': name, 'hyperparams': hp_str(gs.best_params_), 'cv_f1': float(gs.best_score_),
                'fit_sec': round(time.time() - t0, 3), 'n_sv': int(best.n_support_.sum()) if hasattr(best, 'n_support_') else -1})
    return row


def run(model, q, seeds, out_dir, n_jobs):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = T.load_xy_insurance(model, seed)
        X_tr, y_tr, _, _, X_te, y_te = T.split_like_qsvm(X, y, seed)
        del X
        Ftr, Fte = T.data_prepare_cv(q, X_tr, X_te, fix_leakage=False, pi_angles=False)
        Ftr = np.asarray(Ftr, dtype=np.float64)
        Fte = np.asarray(Fte, dtype=np.float64)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(cv.split(Ftr, y_tr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(y_tr), 'n_test': len(y_te),
                  'train_pos': int(y_tr.sum()), 'test_pos': int(y_te.sum()), 'positive_class': classes[1],
                  'source_file': fname}

        # ---- QSVM: one kernel per beta, CV over C on sub-blocks
        t1 = time.time()
        cv_table = {}
        kernels = {}
        for beta in BETA_GRID:
            K_tr, K_te = T.quantum_kernels(Ftr, Fte, beta=beta)
            kernels[beta] = (K_tr, K_te)
            for C, s in T.cv_f1_precomputed(K_tr, y_tr, folds, C_GRID).items():
                cv_table[(beta, C)] = s
        best_key = max(cv_table, key=lambda k: (cv_table[k], -BETA_GRID.index(k[0]), -C_GRID.index(k[1])))
        beta_b, C_b = best_key
        K_tr, K_te = kernels[beta_b]
        rq = T.fit_precomputed(K_tr, y_tr, K_te, y_te, C_b, seed)
        rq.update({'method': 'qsvm_tuned', 'hyperparams': hp_str({'beta': beta_b, 'C': C_b}),
                   'cv_f1': cv_table[best_key],
                   'cv_f1_beta1_C1': cv_table[(1.0, 1)],
                   'cv_table': '|'.join(f'{b}:{C}:{s:.4f}' for (b, C), s in cv_table.items()),
                   'fit_sec': round(time.time() - t1, 3)})
        rows.append({**common, **rq})
        del kernels, K_tr, K_te

        # ---- classical, same folds
        gs = T.gamma_scale(Ftr)
        rr = run_classical('rbf_tuned', SVC(kernel='rbf', class_weight='balanced', random_state=seed),
                           {'C': C_GRID, 'gamma': [f * gs for f in GAMMA_FACTORS]}, Ftr, y_tr, Fte, y_te, cv, n_jobs)
        gam = float(rr['hyperparams'].split('gamma=')[1])
        rr['hyperparams'] += f';gamma_factor={gam / gs:.4g};gamma_scale={gs:.6g}'
        rows.append({**common, **rr})
        rl = run_classical('linear_tuned', SVC(kernel='linear', class_weight='balanced', random_state=seed),
                           {'C': C_GRID}, Ftr, y_tr, Fte, y_te, cv, n_jobs)
        rows.append({**common, **rl})
        rg = run_classical('logreg_tuned', LogisticRegression(class_weight='balanced', max_iter=5000),
                           {'C': C_GRID}, Ftr, y_tr, Fte, y_te, cv, n_jobs)
        rows.append({**common, **rg})
        print(f'{model} q={q} seed={seed} n_train={len(y_tr)} n_test={len(y_te)} test_pos={int(y_te.sum())} '
              f'| qsvm beta={beta_b} C={C_b} cv={cv_table[best_key]:.4f} f1={rq["test_f1"]:.4f} '
              f'| rbf {rr["hyperparams"].split(";gamma_scale")[0]} f1={rr["test_f1"]:.4f} '
              f'| lin {rl["hyperparams"]} f1={rl["test_f1"]:.4f} | logreg {rg["hyperparams"]} f1={rg["test_f1"]:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--index', type=int, help='array index 0-14 -> (model, q), model-major')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(T.REPO, 'results/2026-11_tier3_labels/parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    a = ap.parse_args()
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    if a.index is not None:
        a.model = MODEL_LIST[a.index // len(Q_LIST)]
        a.q = Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --model and --q, or --index')
    run(a.model, a.q, T.parse_seeds(a.seeds), a.out, a.n_jobs)
