#!/usr/bin/env python
"""
run_xgb.py -- follow-up XGB1 of issue #60 (RUNBOOK.md row XGB1; blind spot B09, "one learner, partial tuning", and the open reviewer point of an XGBoost baseline): gradient-boosted trees
(XGBoost 2.1.4, installed with `pip install --target ~/orcd/pool/envs/xgb_pkg`, the shared environment is untouched) as one more classical comparator on the cells of follow-up B.

  xgb_pca   on the same q PCA + MinMax features the kernels see, q = 4, 8, 12, 64, 128, 256
  xgb_full  on the whole embedding (as `lr_full` of run_b.py); stored once per (model, seed) with q = 0

Both are tuned by 5-fold cross-validated AUC on the training rows (the criterion of every tuned choice of follow-up B) over a small grid (max_depth 2 or 4; 100 or 300 trees; learning rate 0.1, subsample 0.8,
column sample 0.5, lambda 1 fixed), with the class balance handled by scale_pos_weight (the balanced weighting of every other method). Same split (qml_exact.data.split_like_qsvm / split_and_prepare), same
fold seeds as run_b.py, main label (insurance), both encoders, seeds 0 to 19. aggregate_xgb.py pairs the results with the stored results of B (parts_b/).

  python run_xgb.py compute --model rad-dino --seeds 0 --out parts_xgb
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser('~/orcd/pool/envs/xgb_pkg'))
import run as s1  # noqa: E402,F401  (puts qml_exact on the path, as run_b.py does)
import run_b as RB  # noqa: E402
from qml_exact import data  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

Q_LIST = [4, 8, 12, 64, 128, 256]
GRID = [dict(max_depth=d, n_estimators=n) for d in (2, 4) for n in (100, 300)]
GRID_WIDE = [dict(max_depth=d, n_estimators=n, learning_rate=lr) for d in (1, 2, 4) for n in (50, 100, 300) for lr in (0.05, 0.1)]      # second pass (RUNBOOK addendum): a superset of GRID
FIXED = dict(learning_rate=0.1, subsample=0.8, colsample_bytree=0.5, min_child_weight=1.0, reg_lambda=1.0, tree_method='hist', eval_metric='auc')


def make(params, ytr, seed, threads):
    spw = float((ytr == 0).sum()) / max(1.0, float((ytr == 1).sum()))
    return xgb.XGBClassifier(**{**FIXED, **params}, scale_pos_weight=spw, random_state=seed, n_jobs=threads, verbosity=0)


def tune_and_test(Xtr, ytr, Xte, yte, seed, threads, grid=None):
    """5-fold CV-AUC over GRID on the training rows; refit the best configuration on all training rows; test metrics at the 0.5 threshold of the class-balanced model."""
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xtr, ytr))
    best = None
    for p in (GRID if grid is None else grid):
        oof = np.zeros(len(ytr))
        for tr, va in folds:
            oof[va] = make(p, ytr[tr], seed, threads).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[va])[:, 1]
        sc = float(roc_auc_score(ytr, oof))
        if best is None or sc > best[0]:
            best = (sc, p)
    clf = make(best[1], ytr, seed, threads).fit(Xtr, ytr)
    pr = clf.predict_proba(Xte)[:, 1]
    pred = (pr > 0.5).astype(int)
    return dict(f1=float(f1_score(yte, pred, zero_division=0)), auc=float(roc_auc_score(yte, pr)), acc=float(accuracy_score(yte, pred)), npp=int(pred.sum()), cv_auc=best[0]), best[1]


def run_cell(model, seeds, out_dir, threads, wide=False):
    grid, sfx = (GRID_WIDE, '_wide') if wide else (None, '')
    os.makedirs(out_dir, exist_ok=True)
    for seed in seeds:
        dst = os.path.join(out_dir, f'res_{model}_s{seed}.csv')
        if os.path.exists(dst):
            continue
        t0 = time.time()
        X, y = RB.load_xy(model, seed, 'insurance')
        Xtr_full, ytr_full, _, _, Xte_full, yte_full = data.split_like_qsvm(X, y, seed)
        rows = []
        for q in Q_LIST:
            Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
            assert np.array_equal(np.asarray(ytr), np.asarray(ytr_full)) and np.array_equal(np.asarray(yte), np.asarray(yte_full)), 'the two feature sets must be on the same rows'
            tt = time.time()
            r, p = tune_and_test(Ftr, np.asarray(ytr), Fte, np.asarray(yte), seed, threads, grid)
            rows.append(dict(model=model, q=q, seed=seed, n_train=len(ytr), n_test=len(yte), method='xgb_pca' + sfx, **r, detail=json.dumps(p)))
            print(f'   {model} seed={seed} q={q}: xgb_pca{sfx} auc {r["auc"]:.4f} cv_auc {r["cv_auc"]:.4f} {p} ({time.time() - tt:.0f}s)', flush=True)
        tt = time.time()
        r, p = tune_and_test(np.asarray(Xtr_full, dtype=np.float32), np.asarray(ytr_full), np.asarray(Xte_full, dtype=np.float32), np.asarray(yte_full), seed, threads, grid)
        rows.append(dict(model=model, q=0, seed=seed, n_train=len(ytr_full), n_test=len(yte_full), method='xgb_full' + sfx, **r, detail=json.dumps(p)))
        print(f'   {model} seed={seed}: xgb_full{sfx} auc {r["auc"]:.4f} cv_auc {r["cv_auc"]:.4f} {p} ({time.time() - tt:.0f}s)', flush=True)
        pd.DataFrame(rows).to_csv(dst, index=False)
        print(f'{model} seed={seed} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_xgb'))
    ap.add_argument('--grid', choices=['base', 'wide'], default='base', help='wide = the second pass declared in the RUNBOOK addendum of XGB1')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    run_cell(a.model, data.parse_seeds(a.seeds), a.out, a.threads, a.grid == 'wide')
