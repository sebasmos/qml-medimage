#!/usr/bin/env python3
"""R5b check (4 Nov 2026, after an independent review): does the PCA solver of their MPI scripts (svd_solver="auto", a randomized solver for 800 x 784 inputs, random_state not fixed) change the accuracy of their kernel at 128 qubits?
Same split as nv_prep.py (MNIST 7 against 9, 800 training and 200 validation samples, random_state 255, StandardScaler -> PCA(128) -> MinMax(-1, 1) fitted on train + validation); only the PCA solver differs: full (ours) and auto with random_state 0, 1, 2.
The kernel is the exact matrix-product-state kernel, which equals their kernel to the 8 decimals of its rounding at 128 qubits (largest difference 0.0, see README R5b). Output: pca_auto_check.csv (accuracy of SVC(kernel="precomputed", C=1) at d = 100, 400, 800).
Usage: python check_pca_auto.py"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import run
from qml_exact import kernels
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

X, y = run.load('mnist')
Xa, Xb, ya, yb = run.theirs_split(X, y, (7, 9), 800, 255)
ya, yb = run.relabel(ya, (7, 9)), run.relabel(yb, (7, 9))
rows = []
for solver, rs in (('full', 0), ('auto', 0), ('auto', 1), ('auto', 2)):
    sc = StandardScaler().fit(Xa)
    a, b = sc.transform(Xa), sc.transform(Xb)
    pca = PCA(n_components=128, svd_solver=solver, random_state=rs).fit(a)
    a, b = pca.transform(a), pca.transform(b)
    mm = MinMaxScaler((-1, 1)).fit(np.vstack([a, b]))
    a, b = mm.transform(a), mm.transform(b)
    Mtr = kernels.mps_kernel(a, a, workers=4, unit_diag=True)
    Mva = kernels.mps_kernel(b, a, workers=4)
    for d in (100, 400, 800):
        pred = SVC(kernel='precomputed', C=1.0).fit(Mtr[:d, :d], ya[:d]).predict(Mva[:, :d])
        rows.append(dict(solver=solver, random_state=rs, d=d, acc=float(np.mean(pred == yb)), acc_first5=float(np.mean(pred[:5] == yb[:5]))))
    print(solver, rs, [r['acc'] for r in rows[-3:]], flush=True)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(HERE, 'pca_auto_check.csv'), index=False)
print(R.pivot_table(index=['solver', 'random_state'], columns='d', values='acc').round(3).to_string())
