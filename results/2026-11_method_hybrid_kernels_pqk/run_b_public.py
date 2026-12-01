#!/usr/bin/env python
"""B01: run_b.py (follow-ups B and C1 of issue #60: bandwidth-matched, tuned and planted-signal comparisons) on PUBLIC NON-MEDICAL data. Only the data loader is replaced; the splits,
kernels, grids, comparators and the planted-label construction are those of run_b.py, imported as a module.
  --model dyrk1a                : the 1,036 DYRK1A molecules curated from public ChEMBL data (results/2026-11_method_q2sar_replication/data: 204 RDKit descriptors, active = pIC50 >= 6.0, 76.6 percent active);
                                  one fixed data set, the seed changes the split only
  --model fmnist_coat_pullover  : Fashion-MNIST coat against pullover (public): per seed a stratified random draw of 1,500 images (750 per class, seed 20000 + s) from the 14,000 of the pair, raw pixels
Usage: python run_b_public.py compute --model dyrk1a --q 8 --seeds 0-99 [--planted pqk] --out parts_b01
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_b  # noqa: E402

DYRK = os.path.join(HERE, '..', '2026-11_method_q2sar_replication', 'data')
FM = '/orcd/pool/005/sebasmos/r5_datasets/fmnist.npz'
_CACHE = {}


def load_xy_public(model, seed, label):
    if model == 'dyrk1a':
        if 'dyrk1a' not in _CACHE:
            g = pd.read_csv(os.path.join(DYRK, 'dyrk1a_curated.csv'))
            D = pd.read_csv(os.path.join(DYRK, 'dyrk1a_descriptors.csv.gz'))
            _CACHE['dyrk1a'] = (D.values.astype(np.float64), g.active.values.astype(int))
        return _CACHE['dyrk1a']
    if model == 'fmnist_coat_pullover':
        if 'fm' not in _CACHE:
            z = np.load(FM)
            X, y = z['X'].astype(np.float64), z['y'].astype(int)
            m = (y == 2) | (y == 4)
            _CACHE['fm'] = (X[m], (y[m] == 4).astype(int))
        X, y = _CACHE['fm']
        rs = np.random.RandomState(20000 + seed)
        sel = np.sort(np.concatenate([rs.choice(np.where(y == c)[0], 750, replace=False) for c in (0, 1)]))
        return X[sel], y[sel]
    raise ValueError(model)


run_b.load_xy = load_xy_public

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='dyrk1a', choices=['dyrk1a', 'fmnist_coat_pullover'])
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='public')
    ap.add_argument('--planted', default='none', choices=['none', 'pqk', 'fid', 'rbf', 'shuffle'])
    ap.add_argument('--ntrain', type=int, default=0)
    ap.add_argument('--draw', type=int, default=0)
    ap.add_argument('--flip', type=float, default=0.10)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_b01'))
    run_b.compute(ap.parse_args())
