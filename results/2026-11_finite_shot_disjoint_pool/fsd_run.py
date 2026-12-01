#!/usr/bin/env python3
"""fsd_run.py -- results/2026-11_finite_shot_disjoint_pool:
12 cells of results/2026-11_finite_shot on the 18 patient-disjoint pool subsets
(SHUFFLE_SEED = 20261125) with training-only MinMax rescaling (fix_leakage=True).

Imports results/2026-11_finite_shot/fs_run.py and results/2026-11_bands_disjoint_pool/dp_run.py
unchanged. Writes S_, K_, and R_ part files atomically to parts/ (or smoke/ when --smoke).
Aggregates and counts only; zero per-row output.
"""

import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)

_spec_fs = importlib.util.spec_from_file_location('fs_run_stored', os.path.join(RES, '2026-11_finite_shot', 'fs_run.py'))
fs = importlib.util.module_from_spec(_spec_fs)
_spec_fs.loader.exec_module(fs)

_spec_dp = importlib.util.spec_from_file_location('dp_run_stored', os.path.join(RES, '2026-11_bands_disjoint_pool', 'dp_run.py'))
dp = importlib.util.module_from_spec(_spec_dp)
_spec_dp.loader.exec_module(dp)

# Configure fs for 18 patient-disjoint subsets
SUBSETS = dp.make_subsets()
fs.SEEDS = list(range(len(SUBSETS)))  # 0..17
fs.N_TASKS_S = len(fs.ENCODERS) * len(fs.CELLS) * len(fs.SEEDS)  # 216

_POOL_CACHE = {}
_CTX = {}


def load_xy_disjoint(model, subset_k):
    """Load the k-th patient-disjoint subset from the 42,837-patient pool."""
    dp_model = 'medsiglip-v2' if model == 'medsiglip-v2' else 'rad-dino'
    if dp_model not in _POOL_CACHE:
        _POOL_CACHE[dp_model] = dp.load_pool(dp_model)
    X, y = _POOL_CACHE[dp_model]
    idx = SUBSETS[int(subset_k)]
    return X[idx], y[idx], ['Medicaid_Medicare', 'Private'], None


def prepare_features_train_only(q, X_tr, X_te):
    """Training-only StandardScaler, seeded PCA-q, and MinMax[-1, 1] (fix_leakage=True)."""
    F_tr, F_te = fs.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    outside = np.abs(F_te) > 1.0
    row = dict(_CTX['common'])
    row.update({
        'n_train': int(F_tr.shape[0]),
        'n_test': int(F_te.shape[0]),
        'test_rows_outside_range': int(outside.any(axis=1).sum()),
        'test_values_outside_range': int(outside.sum()),
        'max_abs_test_feature': float(np.abs(F_te).max()),
    })
    fs.write_atomic(pd.DataFrame([row]), _CTX['dest_r'])
    return F_tr, F_te


fs.data.load_xy_model = load_xy_disjoint
fs.data.prepare_features = prepare_features_train_only


def main():
    ap = argparse.ArgumentParser(description='Finite shots on 18 patient-disjoint subsets (train_only).')
    ap.add_argument('--task', type=int, required=True, help='Unit index 0..215.')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()

    if not 0 <= a.task < fs.N_TASKS_S:
        sys.exit(f'invalid task {a.task} (expected 0..{fs.N_TASKS_S - 1})')

    e, rest = divmod(a.task, len(fs.CELLS) * len(fs.SEEDS))
    c, seed = divmod(rest, len(fs.SEEDS))
    model = fs.ENCODERS[e]
    q, bname = fs.CELLS[c]
    out = os.path.join(HERE, 'smoke' if a.smoke else 'parts')
    os.makedirs(out, exist_ok=True)
    tag = f'{model}_q{q}_{fs.BETA_TAG[bname]}_s{seed}'

    s_path = os.path.join(out, f'S_{tag}.csv')
    k_path = os.path.join(out, f'K_{tag}.csv')
    r_path = os.path.join(out, f'R_{tag}.csv')
    if (not a.smoke) and os.path.exists(s_path) and os.path.exists(k_path) and os.path.exists(r_path):
        print(f'SKIP completed unit {tag}', flush=True)
        return

    _CTX.update(
        tag=tag,
        common={'model': model, 'q': int(q), 'beta_name': bname, 'subset': int(seed)},
        dest_r=r_path,
    )
    print(f'task={a.task} unit={tag} smoke={a.smoke} n_jobs={a.n_jobs} pid={os.getpid()}', flush=True)
    t0 = time.time()
    fs.run_s(a.task, out, a.n_jobs, a.smoke)
    print(f'task {a.task} ({tag}) done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
