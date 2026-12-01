#!/usr/bin/env python
"""
probe.py: results/2026-11_scale_v3_widegrid, timing probe run before the runbook was written.

Question: how long does one SVM fit take at C above the stored grid (100), on kernels at and below the
stored ends of the bandwidth grids?  The answer bounds the C ladder that can be fixed in the runbook.
One seed (seed 0, train_only) of two cells; every fit on all training rows; class_weight balanced as in
the runner.  Only seconds, solver iterations and convergence are printed and written: no score of any
fit is computed.

  python probe.py --out probe_timing.csv
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
sys.path.insert(0, REPO)
spec = importlib.util.spec_from_file_location('stored_run', os.path.join(RES, '2026-11_scale_v3', 'run.py'))
stored = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stored)
from joblib import Parallel, delayed  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics.pairwise import euclidean_distances  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from qml_exact import data, kernels  # noqa: E402

CS = [100, 300, 1000, 3000, 10000]
CAP = 30_000_000


def one(K, y, C, label, kind):
    clf = SVC(kernel=kind, C=C, class_weight='balanced', max_iter=CAP) if kind == 'precomputed' else \
        SVC(kernel='rbf', gamma=kind, C=C, class_weight='balanced', max_iter=CAP)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        clf.fit(K, y)
    return {'kernel': label, 'C': C, 'seconds': round(time.time() - t0, 2), 'iterations': int(np.max(clf.n_iter_)),
            'converged': not any(issubclass(x.category, ConvergenceWarning) for x in w)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    rows = []
    for model, q in (('rad-dino', 32), ('medsiglip-448', 512)):
        X, y, _, _ = data.load_xy_model(model, 0)
        X_tr, y_tr, _, _, X_te, _ = data.split_like_qsvm(X, y, 0)
        y_tr = np.asarray(y_tr)
        F_tr, _ = stored.prepare(q, X_tr, X_te, 'train_only')
        N, n = F_tr.shape
        gamma = 1.0 / (n * F_tr.var())
        D2 = euclidean_distances(F_tr, squared=True)
        jobs = []
        for m in (0.01, 0.0003):
            K = np.exp(-m * gamma * D2)
            jobs += [(K, C, f'RBF precomputed, gamma = {m} x scale', 'precomputed') for C in CS]
        for bname, beta in (('1/4', 0.25), ('1/32', 1.0 / 32)):
            K = np.round(kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=a.workers, round8=False), 8)
            np.fill_diagonal(K, 1.0)
            jobs += [(K, C, f'quantum, beta = {bname}', 'precomputed') for C in CS]
        jobs += [(F_tr, C, 'RBF on the features (SVC kernel rbf), gamma = 0.0003', 0.0003) for C in CS]
        res = Parallel(n_jobs=a.workers)(delayed(one)(K, y_tr, C, label, kind) for K, C, label, kind in jobs)
        for r in res:
            r.update({'model': model, 'q': q, 'N_train': N})
            rows.append(r)
            print(f'{model} q={q} N={N} | {r["kernel"]:55s} C={r["C"]:6d} {r["seconds"]:8.2f} s {r["iterations"]:10d} iterations converged={r["converged"]}', flush=True)
    pd.DataFrame(rows)[['model', 'q', 'N_train', 'kernel', 'C', 'seconds', 'iterations', 'converged']].to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
