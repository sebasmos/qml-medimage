#!/usr/bin/env python3
"""R5b part A, step 1: the features of the authors' literal protocol (MNIST 7 vs 9, first 1000 rows in OpenML order, train_test_split random_state 255 -> 800 / 200,
StandardScaler -> PCA(q) -> MinMax(-1, 1) fitted on train + validation, as their data_prepare) at q = 128, and raw pixels (no PCA) at q = 784 for the first 100 training
and 20 validation samples. Public data (MNIST). Writes nv_feat_q128.npz and nv_feat_q784.npz (a = training features, b = validation features, ya, yb = labels, 1 = digit 9)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run
from sklearn.preprocessing import MinMaxScaler

X, y = run.load('mnist')
Xa, Xb, ya, yb = run.theirs_split(X, y, (7, 9), 800, 255)      # MAX = 1000 rows -> 800 train / 200 validation
ya, yb = run.relabel(ya, (7, 9)), run.relabel(yb, (7, 9))
print('train', Xa.shape, 'validation', Xb.shape, 'share of digit 9 in validation', float(yb.mean()))

a, b = run.prep(Xa, Xb, 128, True)                               # leak=True: MinMax on train + validation (the authors' data_prepare)
np.savez(os.path.join(HERE, 'nv_feat_q128.npz'), a=a, b=b, ya=ya, yb=yb)
print('q128', a.shape, b.shape, float(a.min()), float(a.max()))

mm = MinMaxScaler((-1, 1)).fit(np.vstack([Xa, Xb]))
a, b = mm.transform(Xa)[:100], mm.transform(Xb)[:20]
np.savez(os.path.join(HERE, 'nv_feat_q784.npz'), a=a, b=b, ya=ya[:100], yb=yb[:20])
print('q784', a.shape, b.shape, float(a.min()), float(a.max()))
