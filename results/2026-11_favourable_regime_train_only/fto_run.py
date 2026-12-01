#!/usr/bin/env python
"""
fto_run.py -- results/2026-11_favourable_regime_train_only: the engineered-label experiment for the lead map
(bsp_r2) with the MinMax step fitted on the training rows only.  Design and rule: RUNBOOK.md (committed before the
first job).

  python fto_run.py --seed 0                      one array task: both encoders, the five q, one seed
  python fto_run.py --model rad-dino --q 4 --seed 0

The unit code is results/2026-11_favourable_regime/fv_run.py::run_seed, imported unchanged.  The one change is the
feature preparation: data_prepare_cv(..., fix_leakage=True), i.e. MinMax to [-1, 1] fitted on the training rows and
applied to the test rows without clipping.  One CSV of per-seed aggregates per unit under parts/ (no rows, labels,
kernels, scores or identifiers are written).  A finished unit is skipped.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FV_DIR = os.path.join(REPO, 'results', '2026-11_favourable_regime')
sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location('fv_run_original', os.path.join(FV_DIR, 'fv_run.py'))
fv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fv)

VARIANT = 'bsp_r2'
_RANGE = {}


def prepare_features_train_only(q, X_tr, X_te):
    """The paper features with the MinMax scaler fitted on the training rows only (fix_leakage=True)."""
    F_tr, F_te = fv.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    _RANGE['test_rows_outside_range'] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE['max_abs_test_angle'] = float(np.abs(F_te).max())
    _RANGE['max_abs_train_angle'] = float(np.abs(F_tr).max())
    return F_tr, F_te


fv.data.prepare_features = prepare_features_train_only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--model', choices=fv.MODEL_LIST, help='one encoder; default both')
    ap.add_argument('--q', type=int, help='one q; default the five of the original run')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    models = [a.model] if a.model is not None else fv.MODEL_LIST
    qs = [a.q] if a.q is not None else fv.Q_LIST
    os.makedirs(a.out, exist_ok=True)
    for model in models:
        for q in qs:
            dest = os.path.join(a.out, f'{fv.MODEL_LABEL[model]}_{VARIANT}_q{q}_s{a.seed}.csv')
            if os.path.exists(dest):
                print(f'skip (done): {os.path.basename(dest)}', flush=True)
                continue
            _RANGE.clear()
            rows = fv.run_seed(model, VARIANT, q, a.seed, a.n_jobs)
            for r in rows:
                r['prep'] = 'train_only'
                r.update(_RANGE)
            tmp = dest + f'.tmp{os.getpid()}'
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, dest)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
