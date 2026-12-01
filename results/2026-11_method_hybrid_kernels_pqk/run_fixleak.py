#!/usr/bin/env python
"""
run_fixleak.py -- control L1 of issue #60 (RUNBOOK.md, specified before it was run).

Question: the feature preparation of the whole study (`qve.process.data_prepare_cv` with fix_leakage=False, kept for comparability with the published pipeline) fits StandardScaler and PCA on the
training rows only, but fits the final MinMax step on the training and the test features together (no labels). Does fitting it on the training rows only change the results?

This driver runs run_b.py unchanged except that data_prepare_cv is called with fix_leakage=True (MinMax fitted on the training rows only). Same cells, seeds, splits and folds as B.
  python run_fixleak.py compute --model rad-dino --q 8 --seeds 0-4 --out parts_fixleak
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402,F401  (installs qve.process.data_prepare_cv into qml_exact.data)
import run_b as RB  # noqa: E402
from qml_exact import data  # noqa: E402

_orig = data.data_prepare_cv


def _train_only(n_dim, sample_train, sample_test, fix_leakage=False, pi_angles=False):
    return _orig(n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=pi_angles)


data.data_prepare_cv = _train_only

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='insurance')
    ap.add_argument('--planted', default='none')
    ap.add_argument('--ntrain', type=int, default=0)
    ap.add_argument('--draw', type=int, default=0)
    ap.add_argument('--flip', type=float, default=0.10)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_fixleak'))
    RB.compute(ap.parse_args())
