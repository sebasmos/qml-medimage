#!/usr/bin/env python
"""
run_b01b.py -- B01b (RUNBOOK.md, specified before it was run): the matched-classical controls H1 (C12) and H2 (C7m) on the public Fashion-MNIST cell of B01.

`run_b_public` is imported first: it replaces only the data loader of run_b.py (run_b.load_xy), which run_c12.py and run_c7m.py call through the module, so both controls run unchanged on the
Fashion-MNIST coat/pullover draws of B01 (same seeds, same splits, same folds). Both controls recompute C7t and rbf_cv so that the pipeline can be checked against the stored B01 values.

  python run_b01b.py compute --ctrl c12 --q 64 --seeds 0-4 --out parts_b01b_c12
  python run_b01b.py compute --ctrl c7m --q 64 --seeds 0-4 --out parts_b01b_c7m
Public data only.
"""
import argparse
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_b_public  # noqa: E402,F401  (patches run_b.load_xy)
import run_c12  # noqa: E402
import run_c7m  # noqa: E402

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--ctrl', required=True, choices=['c12', 'c7m'])
    ap.add_argument('--model', default='fmnist_coat_pullover')
    ap.add_argument('--q', type=int, default=64)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='public')
    ap.add_argument('--ntrain', type=int, default=0)
    ap.add_argument('--draw', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, 'parts_b01b_' + a.ctrl)
    (run_c12 if a.ctrl == 'c12' else run_c7m).compute(a)
