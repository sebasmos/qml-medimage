#!/usr/bin/env python
"""
balanced_qsvm_multiseed.py -- Rebuild the paper's QSVM on CPU (exact statevector
kernel) for one (model, q) and seeds 0-9, in two variants:

  A  unweighted  : SVC(kernel="precomputed", C=1, probability=True, random_state=seed)
                   -> reproduction check against tests/analysis/multiseed_aggregate/master_long.csv
  B  balanced    : same + class_weight="balanced"

The path mirrors scripts/qsvm_cuda_embeddings_insurance.py::run_qsvm_splits for the
TEST metrics exactly as the stored 10-seed runs were produced
(slurm/multiseed_{medsig,raddino,vit}_dt9.sh: --normalize_method trace --c_values 1.0):

  * stratified 80/10/10 split, random_state=seed (scripts/classical_baselines_multiseed.py::split_like_qsvm)
  * features = qve.process.data_prepare_cv(q, X_train, X_test, fix_leakage=False, pi_angles=False)
    (StandardScaler, PCA-q, MinMaxScaler[-1,1] fitted on train+test) -> data_train_full, data_test
  * quantum kernel of qve.core.make_bsp as exact statevector:
      K_train = |<psi_i|psi_j>|^2 on the training rows, rounded to 8 dp, unit diagonal
                (qve/core.py::get_kernel_matrix, mode="train")
      K_test  = |<psi_test|psi_train>|^2, rounded to 8 dp
    (results/2026-11_effrank/effrank_multiseed.py::bsp_statevectors, validated against the
     saved cuTensorNet kernels)
  * apply_hybrid_kernel(use_hybrid=False, normalize_method="trace"):
      K_train <- K_train / trace(K_train); K_test unchanged (rectangular -> returned as is)
  * svc_full = SVC(precomputed, C=1.0, probability=True, random_state=seed, class_weight=cw)
    fit on (K_train, y_train); test metrics from predict / predict_proba[:, 1]
    (compute_metrics: f1/precision/recall with pos_label=1 = Private, auc from predict_proba[:, 1])

Additional columns (both variants): auc_decision from decision_function, n_pred_pos, collapse (F1 == 0).

Outputs: <out>/<model>_q<q>.csv   (20 rows = 10 seeds x 2 variants). Aggregates only, no patient data.
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.svm import SVC

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse the repo's validated pieces, loaded from their files.
_cb = load_module('classical_baselines_multiseed', 'scripts/classical_baselines_multiseed.py')
_er = load_module('effrank_multiseed', 'results/2026-11_effrank/effrank_multiseed.py')
MODELS = _cb.MODELS
find_input_file = _cb.find_input_file
load_xy = _cb.load_xy
split_like_qsvm = _cb.split_like_qsvm
data_prepare_cv = _er.data_prepare_cv          # qve/process.py::data_prepare_cv
bsp_statevectors = _er.bsp_statevectors        # exact statevector of qve.core.make_bsp


def gram_abs2(psi_a, psi_b, chunk=256):
    """|psi_a psi_b^dagger|^2 in row chunks (psi_a: (A, D), psi_b: (B, D)) -> (A, B) float64."""
    A = psi_a.shape[0]
    K = np.empty((A, psi_b.shape[0]), dtype=np.float64)
    psi_b_H = psi_b.conj().T
    for a in range(0, A, chunk):
        G = psi_a[a:a + chunk] @ psi_b_H
        K[a:a + chunk] = np.abs(G) ** 2
    return K


def quantum_kernels(Ftr, Fte):
    """K_train (unit diagonal) and K_test, both rounded to 8 dp as qve.core.get_kernel_matrix."""
    psi_tr = bsp_statevectors(Ftr)
    psi_te = bsp_statevectors(Fte)
    K_train = np.round(gram_abs2(psi_tr, psi_tr), 8)
    np.fill_diagonal(K_train, 1.0)
    K_test = np.round(gram_abs2(psi_te, psi_tr), 8)
    return K_train, K_test


def metrics(y_true, y_pred, proba, decision):
    return {
        'test_accuracy':  float(accuracy_score(y_true, y_pred)),
        'test_precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'test_recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'test_f1':        float(f1_score(y_true, y_pred, zero_division=0)),
        'auc_proba':      float(roc_auc_score(y_true, proba)),
        'auc_decision':   float(roc_auc_score(y_true, decision)),
        'n_pred_pos':     int(np.sum(y_pred == 1)),
        'collapse':       int(np.sum(y_pred == 1) == 0 or f1_score(y_true, y_pred, zero_division=0) == 0.0),
    }


def fit_eval(K_train_n, y_train, K_test, y_test, seed, cw):
    t0 = time.time()
    svc = SVC(kernel='precomputed', C=1.0, probability=True, random_state=seed, class_weight=cw)
    svc.fit(K_train_n, y_train)
    fit_s = time.time() - t0
    y_pred = svc.predict(K_test)
    proba = svc.predict_proba(K_test)[:, 1]
    dec = svc.decision_function(K_test)
    row = metrics(y_test, y_pred, proba, dec)
    row['fit_sec'] = round(fit_s, 3)
    row['n_sv'] = int(svc.n_support_.sum())
    return row


def run(model, q, seeds, out_dir):
    base_dir, data_filter = MODELS[model]
    rows = []
    for seed in seeds:
        t0 = time.time()
        path = find_input_file(os.path.join(base_dir, f'seed_{seed}'), data_filter)
        X, y, classes = load_xy(path)
        X_train, y_train, X_val, y_val, X_test, y_test = split_like_qsvm(X, y, seed)
        Ftr, Fte = data_prepare_cv(q, X_train, X_test, fix_leakage=False, pi_angles=False)
        Ftr = np.asarray(Ftr, dtype=np.float64)
        Fte = np.asarray(Fte, dtype=np.float64)
        t1 = time.time()
        K_train, K_test = quantum_kernels(Ftr, Fte)
        kernel_s = time.time() - t1
        tr = float(np.trace(K_train))
        K_train_n = K_train / tr                     # normalize_kernel_trace (square only)
        # K_test stays unnormalised (normalize_kernel_trace returns rectangular matrices unchanged)
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(y_train), 'n_test': len(y_test),
                  'test_pos': int(y_test.sum()), 'positive_class': classes[1], 'trace_train': tr,
                  'kernel_sec': round(kernel_s, 1), 'source_file': os.path.basename(path)}
        rA = fit_eval(K_train_n, y_train, K_test, y_test, seed, None)
        rB = fit_eval(K_train_n, y_train, K_test, y_test, seed, 'balanced')
        rows.append({**common, 'variant': 'unweighted', **rA})
        rows.append({**common, 'variant': 'balanced', **rB})
        print(f'{model} q={q} seed={seed} n_train={len(y_train)} n_test={len(y_test)} '
              f'A: f1={rA["test_f1"]:.4f} acc={rA["test_accuracy"]:.4f} auc={rA["auc_proba"]:.4f} | '
              f'B: f1={rB["test_f1"]:.4f} acc={rB["test_accuracy"]:.4f} auc_p={rB["auc_proba"]:.4f} '
              f'auc_d={rB["auc_decision"]:.4f} npos={rB["n_pred_pos"]} '
              f'(kernel {kernel_s:.0f}s, total {time.time() - t0:.0f}s)', flush=True)
        del K_train, K_test, K_train_n
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_balanced_qsvm/parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(',')]
    run(a.model, a.q, seeds, a.out)
