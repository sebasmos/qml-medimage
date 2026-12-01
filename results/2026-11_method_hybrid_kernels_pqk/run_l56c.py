#!/usr/bin/env python
"""
run_l56c.py -- row L56c of RUNBOOK.md (7 Nov 2026): the L56b pipeline with unsupervised projection arms.
  --arm rand : StandardScaler, random orthogonal projection to q components (QR of a seeded Gaussian matrix), MinMax[-1, 1]
  --arm pca  : StandardScaler, PCA(q) nested in every fold, MinMax[-1, 1]
run_l56b.py is imported unchanged; only its projection function, output folder and score folder are replaced.

  python run_l56c.py compute --arm rand --model rad-dino --q 8 --seeds 0-3
  python run_l56c.py oor --arm rand|pca|pls --model rad-dino --q 8 --seeds 0-19     (out-of-range share only)
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_l56b as L  # noqa: E402
from qml_exact import data  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402

L.PRIVATE = os.environ.get('L56C_SCORES', os.path.expanduser('~/orcd/pool/data_private/l56c_scores'))
ARM = {'arm': None, 'seed': None}


def project_c(Xfit, ypls, others):
    """Label-free projection (the labels argument is ignored); all fitted on the fit rows only."""
    q = L.Q['q']
    sc = StandardScaler().fit(Xfit)
    A = sc.transform(Xfit)
    if ARM['arm'] == 'rand':
        G = np.random.RandomState(92000 + 1000 * ARM['seed'] + q).standard_normal((A.shape[1], q))
        W, _ = np.linalg.qr(G)
        tf = lambda M: M @ W
    else:
        pca = PCA(n_components=q, svd_solver='full').fit(A)
        tf = pca.transform
    Z = tf(A)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(Z)
    out = [np.asarray(mm.transform(tf(sc.transform(O))), float) for O in others]
    return np.asarray(mm.transform(Z), float), out


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    out = a.out or os.path.join(HERE, f'parts_l56c_{a.arm}')
    os.makedirs(out, exist_ok=True)
    L.project = project_c
    ARM['arm'] = a.arm
    for s in seeds:
        path = os.path.join(out, f'res_{a.arm}_{a.model}_q{a.q}_s{s}.csv')
        if os.path.exists(path):
            print('already done', path, flush=True)
            continue
        ARM['seed'] = s
        rows = L.one_seed(a.arm, a.model, a.q, s)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
    print('done', flush=True)


def oor(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    out = a.out or os.path.join(HERE, 'parts_l56c_oor')
    os.makedirs(out, exist_ok=True)
    L.Q['q'] = a.q
    ARM['arm'] = a.arm
    for s in seeds:
        path = os.path.join(out, f'oor_{a.arm}_{a.model}_q{a.q}_s{s}.csv')
        if os.path.exists(path):
            continue
        ARM['seed'] = s
        X, y = L.RB.load_xy(a.model, s, 'insurance')
        Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, s)
        Xtr, Xte, ytr = np.asarray(Xtr), np.asarray(Xte), np.asarray(ytr).astype(int)
        proj = L.project if a.arm == 'pls' else project_c
        _, (Fte,) = proj(Xtr, ytr, [Xte])
        bad = np.abs(Fte) > 1.0 + 1e-9
        pd.DataFrame([dict(arm=a.arm, model=a.model, q=a.q, seed=s, n_test=len(Fte), share_rows=float(bad.any(1).mean()), share_entries=float(bad.mean()),
                           max_abs=float(np.abs(Fte).max()))]).to_csv(path, index=False)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'oor'])
    ap.add_argument('--arm', required=True, choices=['rand', 'pca', 'pls'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    assert a.cmd == 'oor' or a.arm != 'pls'
    (compute if a.cmd == 'compute' else oor)(a)
