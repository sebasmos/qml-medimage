#!/usr/bin/env python3
"""R5b part A, last step: assemble the authors' kernel from the rank parts exactly as their get_kernel_matrix does (8 dp, symmetric training kernel with unit diagonal, validation-by-training kernel),
compare it with the exact matrix-product-state kernel of the same features (qml_exact.kernels.mps_kernel), and read the accuracy of SVC(kernel="precomputed", C=1) for d = 20 .. n_train
next to linear, RBF (C=1, gamma=scale), cross-validated RBF and logistic regression on the same features.
Usage: python nv_merge.py --feat nv_feat_q128.npz --q 128 --size 6 --tag nv --out out_nv"""
import argparse
import glob
import json
import os
import sys
from itertools import chain, combinations, product

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from qml_exact import kernels
from qml_exact.svm import RBF_GRID
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

ap = argparse.ArgumentParser()
ap.add_argument('--feat', required=True)
ap.add_argument('--q', type=int, required=True)
ap.add_argument('--size', type=int, default=6)
ap.add_argument('--tag', default='nv')
ap.add_argument('--out', default='out_nv')
a = ap.parse_args()
z = np.load(a.feat)
A, B, ya, yb = z['a'], z['b'], z['ya'], z['yb']
nt, nv = len(A), len(B)
list_tr = list(combinations(range(1, nt + 1), 2))
list_va = list(product(range(1, nv + 1), range(1, nt + 1)))


def amps(name):
    out = []
    for r in range(a.size):
        fs = sorted(glob.glob(f'{a.out}/chunks/{a.tag}_q{a.q}_nt{nt}_nv{nv}_{name}_r{r}of{a.size}_c*.npy'))
        out.append(np.concatenate([np.load(f) for f in fs]) if fs else np.array([]))
    return np.concatenate(out)


def kernel_matrix(n1, n2, amp, indices_list, mode=None):                  # their get_kernel_matrix
    K = np.zeros((n1, n2))
    for i, (i1, i2) in enumerate(indices_list):
        K[i1 - 1][i2 - 1] = np.round(amp[i], 8)
    if mode == 'train':
        K = K + K.T + np.diag(np.ones(n2))
    return K


at, av = amps('tr'), amps('va')
assert len(at) == len(list_tr) and len(av) == len(list_va), (len(at), len(list_tr), len(av), len(list_va))
Ktr, Kva = kernel_matrix(nt, nt, at, list_tr, 'train'), kernel_matrix(nv, nt, av, list_va)
Mtr = kernels.mps_kernel(A, A, workers=1, unit_diag=True)
Mva = kernels.mps_kernel(B, A, workers=1)
d_tr, d_va = float(np.abs(Ktr - Mtr).max()), float(np.abs(Kva - Mva).max())
off = Ktr[np.triu_indices(nt, 1)]
info = dict(q=a.q, n_train=nt, n_val=nv, max_abs_diff_train=d_tr, max_abs_diff_val=d_va, offdiag_share_below_1e3=float(np.mean(off < 1e-3)), offdiag_mean=float(off.mean()))
print(json.dumps(info))

rows = []
DS = [d for d in (20, 40, 60, 80, 100, 200, 400, 600, 800) if d <= nt]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for d in DS:
    base = dict(q=a.q, d=d, n_val=nv)

    def add(method, pred, **kw):
        rows.append({**base, 'method': method, 'acc': float(np.mean(pred == yb)), 'acc_first5': float(np.mean(pred[:5] == yb[:5])), **kw})
    add('their_kernel', SVC(kernel='precomputed', C=1.0).fit(Ktr[:d, :d], ya[:d]).predict(Kva[:, :d]), max_abs_diff_to_mps=float(max(np.abs(Ktr[:d, :d] - Mtr[:d, :d]).max(), np.abs(Kva[:, :d] - Mva[:, :d]).max())))
    add('mps_kernel', SVC(kernel='precomputed', C=1.0).fit(Mtr[:d, :d], ya[:d]).predict(Mva[:, :d]))
    add('linear', SVC(kernel='linear', C=1.0).fit(A[:d], ya[:d]).predict(B))
    add('rbf', SVC(kernel='rbf', C=1.0, gamma='scale').fit(A[:d], ya[:d]).predict(B))
    if d >= 20 and len(np.unique(ya[:d])) == 2 and min(np.bincount(ya[:d])) >= 5:
        add('rbf_cv', GridSearchCV(SVC(kernel='rbf'), RBF_GRID, scoring='accuracy', cv=cv, n_jobs=1).fit(A[:d], ya[:d]).predict(B))
    add('logreg', LogisticRegression(C=1.0, max_iter=3000).fit(A[:d], ya[:d]).predict(B))
R = pd.DataFrame(rows)
R.to_csv(f'{a.out}/nv_results_q{a.q}.csv', index=False)
json.dump(info, open(f'{a.out}/nv_info_q{a.q}.json', 'w'))
print(R.pivot_table(index='d', columns='method', values='acc').round(3).to_string())
