#!/usr/bin/env python
"""
fst_run.py -- results/2026-11_finite_shot_train_only: arm S of results/2026-11_finite_shot with the MinMax
step fitted on the training rows only.  Design and readings: RUNBOOK.md in this folder (committed before
any run).

The stored fs_run.py is imported unchanged.  The only replacement is qml_exact.data.prepare_features
(fix_leakage=False -> True).  Units, cells, seeds, random streams, kernels, classifiers and the columns of
the part files are those of the stored sweep.

  python fst_run.py --task T [--smoke]      T = 60 * encoder + 10 * cell + seed, 0 to 119
  writes parts/S_<tag>.csv and parts/K_<tag>.csv (stored format) and parts/R_<tag>.csv (counts of test
  values outside the training range, and whether the features equal those of the transductive variant)

No kernel, feature, label, prediction or identifier of a row is written or printed.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FS_DIR = os.path.join(REPO, 'results', '2026-11_finite_shot')
_spec = importlib.util.spec_from_file_location('fs_run_stored', os.path.join(FS_DIR, 'fs_run.py'))
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)

_CTX = {}


def prepare_features_train_only(q, X_tr, X_te):
    """Angle features with every step fitted on the training rows (fix_leakage=True).  The transductive
    features of the stored sweep are computed beside them, in memory, for the counts of the R file."""
    F_tr, F_te = fs.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    G_tr, G_te = fs.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=False, pi_angles=False)
    G_tr, G_te = np.asarray(G_tr, dtype=np.float64), np.asarray(G_te, dtype=np.float64)
    outside = np.abs(F_te) > 1.0
    row = dict(_CTX['common'])
    row.update({'n_train': int(F_tr.shape[0]), 'n_test': int(F_te.shape[0]),
                'test_rows_outside_range': int(outside.any(axis=1).sum()),
                'test_values_outside_range': int(outside.sum()),
                'max_abs_test_feature': float(np.abs(F_te).max()),
                'features_equal_train': int(np.array_equal(F_tr, G_tr)),
                'features_equal_test': int(np.array_equal(F_te, G_te)),
                'max_abs_feature_diff_train': float(np.abs(F_tr - G_tr).max()),
                'max_abs_feature_diff_test': float(np.abs(F_te - G_te).max())})
    fs.write_atomic(pd.DataFrame([row]), _CTX['dest_r'])
    print(f"{_CTX['tag']}: test rows outside the training range {row['test_rows_outside_range']} of {row['n_test']}, "
          f"features equal to the transductive variant: train {row['features_equal_train']} test {row['features_equal_test']}",
          flush=True)
    return F_tr, F_te


fs.data.prepare_features = prepare_features_train_only


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    if not 0 <= a.task < fs.N_TASKS_S:
        sys.exit(f'no unit {a.task}: arm S only, 0 to {fs.N_TASKS_S - 1}')
    out = os.path.join(HERE, 'smoke' if a.smoke else 'parts')
    e, rest = divmod(a.task, len(fs.CELLS) * len(fs.SEEDS))
    c, seed = divmod(rest, len(fs.SEEDS))
    model, (q, bname) = fs.ENCODERS[e], fs.CELLS[c]
    tag = f'{model}_q{q}_{fs.BETA_TAG[bname]}_s{seed}'
    _CTX.update(tag=tag, common={'model': model, 'q': q, 'beta_name': bname, 'seed': seed},
                dest_r=os.path.join(out, f'R_{tag}.csv'))
    print(f'task={a.task} unit={tag} smoke={a.smoke} n_jobs={a.n_jobs} numpy={np.__version__} pid={os.getpid()}', flush=True)
    fs.run_s(a.task, out, a.n_jobs, a.smoke)
