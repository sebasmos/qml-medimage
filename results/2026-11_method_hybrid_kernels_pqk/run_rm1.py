#!/usr/bin/env python3
"""RM1 (RUNBOOK row RM1): the rank-matched RBF control of the original paper on the corrected pipeline. One task = one (model, q, seed).
Original: scripts/rbf_rank_matched_multiseed.py of the paper repository (find_gamma, eff_rank); changes are listed in the RUNBOOK row.
Usage: python run_rm1.py <task index 0..159>   (index = (encoder * 4 + q index) * 20 + seed)"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402,F401  (registers the re-extracted MedSigLIP v2 in qml_exact.data.MODELS, as run_b.py does)
from qml_exact import data, geometry, kernels  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 11, 16]
NSEED = 20


def rbf_eff_rank(F, gamma):
    return geometry.eff_rank(rbf_kernel(F, gamma=gamma))


def find_gamma(F, target, tol=0.01, max_iter=60):
    """The original bisection (bounds 1e-6 and 1e3, geometric midpoint), tolerance 1 percent instead of its 5."""
    lo, hi = 1e-6, 1e3
    er_lo, er_hi = rbf_eff_rank(F, lo), rbf_eff_rank(F, hi)
    if target <= er_lo:
        return lo, er_lo
    if target >= er_hi:
        return hi, er_hi
    for _ in range(max_iter):
        mid = float(np.sqrt(lo * hi))
        er = rbf_eff_rank(F, mid)
        if abs(er - target) / target < tol:
            return mid, er
        if er < target:
            lo = mid
        else:
            hi = mid
    mid = float(np.sqrt(lo * hi))
    return mid, rbf_eff_rank(F, mid)


def evaluate(Ktr, ytr, Kte, yte):
    svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Ktr, ytr)
    dec = svc.decision_function(Kte)
    pred = (dec > 0).astype(int)
    return dict(f1=float(f1_score(yte, pred, zero_division=0)), auc=float(roc_auc_score(yte, dec)), acc=float(accuracy_score(yte, pred)), npp=int(pred.sum()))


def main(idx):
    seed = idx % NSEED
    q = QS[(idx // NSEED) % len(QS)]
    model = MODELS[idx // (NSEED * len(QS))]
    out = os.path.join(HERE, 'parts_rm1', f'res_{model}_q{q}_s{seed}.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        print('exists', out)
        return
    X, y, classes, fname = data.load_xy_model(model, seed)
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
    Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)               # the paper's kernel: 8 dp, unit diagonal
    target = geometry.eff_rank(Kq_tr)
    g_star, er_star = find_gamma(Ftr, target)
    g_scale = kernels.gamma_scale(Ftr)
    Ks = kernels.rbf_kernels(Ftr, Fte, g_scale)
    rows = []
    for name, (Ktr, Kte), info in [('qsvm', (Kq_tr, Kq_te), dict(eff_rank=target, gamma=np.nan)),
                                   ('rbf_matched', kernels.rbf_kernels(Ftr, Fte, g_star), dict(eff_rank=er_star, gamma=g_star)),
                                   ('rbf_scale', Ks, dict(eff_rank=geometry.eff_rank(Ks[0]), gamma=g_scale))]:
        rows.append(dict(model=model, q=q, seed=seed, method=name, n_train=len(ytr), n_test=len(yte), target_rank=target, **evaluate(Ktr, ytr, Kte, yte), **info))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(model, q, seed, 'target', round(target, 2), 'matched', round(er_star, 2), 'gamma', round(g_star, 4), [round(r['auc'], 4) for r in rows], flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
