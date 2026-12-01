#!/usr/bin/env python3
"""fslqd_run.py -- results/2026-11_finite_shot_large_q_disjoint_pool:
10 cells above 64 qubits (q in {96, 128, 256, 512, full}, beta = 1/sqrt(q/16))
on the 18 patient-disjoint pool subsets (SHUFFLE_SEED = 20261125) with train_only scaling.

Imports results/2026-11_finite_shot_large_q/fsl_run.py and
results/2026-11_bands_disjoint_pool/dp_run.py unchanged.
Unit index u in 0..179 maps to (encoder e in 0..1, size ci in 0..4, subset s in 0..17).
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

_spec_fsl = importlib.util.spec_from_file_location('fsl_run_stored', os.path.join(RES, '2026-11_finite_shot_large_q', 'fsl_run.py'))
fsl = importlib.util.module_from_spec(_spec_fsl)
_spec_fsl.loader.exec_module(fsl)
fs = fsl.fs

_spec_dp = importlib.util.spec_from_file_location('dp_run_stored', os.path.join(RES, '2026-11_bands_disjoint_pool', 'dp_run.py'))
dp = importlib.util.module_from_spec(_spec_dp)
_spec_dp.loader.exec_module(dp)

SUBSETS = dp.make_subsets()
K_SUBSETS = len(SUBSETS)  # 18
fs.SEEDS = list(range(K_SUBSETS))
fsl.N_PER_ENC = len(fsl.CELLS) * len(fs.SEEDS)  # 11 * 18 = 198
fs.N_TASKS_S = len(fs.ENCODERS) * fsl.N_PER_ENC  # 396

_POOL_CACHE = {}
_CTX = {}


def load_xy_disjoint(model, subset_k):
    dp_model = 'medsiglip-v2' if model == 'medsiglip-v2' else 'rad-dino'
    if dp_model not in _POOL_CACHE:
        _POOL_CACHE[dp_model] = dp.load_pool(dp_model)
    X, y = _POOL_CACHE[dp_model]
    idx = SUBSETS[int(subset_k)]
    return X[idx], y[idx], ['Medicaid_Medicare', 'Private'], None


def prepare_features_train_only(q, X_tr, X_te):
    if q == 'full':
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        std = StandardScaler().fit(X_tr)
        S_tr, S_te = std.transform(X_tr), std.transform(X_te)
        mm_tr = MinMaxScaler(feature_range=(-1, 1)).fit(S_tr)
        F_tr = np.asarray(mm_tr.transform(S_tr), dtype=np.float64)
        F_te = np.asarray(mm_tr.transform(S_te), dtype=np.float64)
    else:
        F_tr, F_te = fs.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
        F_tr = np.asarray(F_tr, dtype=np.float64)
        F_te = np.asarray(F_te, dtype=np.float64)
    outside = np.abs(F_te) > 1.0
    row = dict(_CTX['common'])
    row.update({
        'n_train': int(F_tr.shape[0]),
        'n_test': int(F_te.shape[0]),
        'n_features': int(F_tr.shape[1]),
        'test_rows_outside_range': int(outside.any(axis=1).sum()),
        'test_values_outside_range': int(outside.sum()),
        'max_abs_test_feature': float(np.abs(F_te).max()),
    })
    fs.write_atomic(pd.DataFrame([row]), _CTX['dest_r'])
    return F_tr, F_te


fsl.data.load_xy_model = load_xy_disjoint
fsl.data.prepare_features = prepare_features_train_only


def main():
    ap = argparse.ArgumentParser(description='Large-q finite shots on 18 patient-disjoint subsets (train_only).')
    ap.add_argument('--unit', type=int, required=True, help='Compact unit index 0..179.')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()

    if not 0 <= a.unit < 180:
        sys.exit(f'invalid unit {a.unit} (expected 0..179)')

    e, rem = divmod(a.unit, 90)
    ci, subset = divmod(rem, K_SUBSETS)
    c = 6 + ci
    task = e * fsl.N_PER_ENC + c * K_SUBSETS + subset

    model = fs.ENCODERS[e]
    q, bname = fsl.CELLS[c]
    out = os.path.join(HERE, 'smoke' if a.smoke else 'parts')
    os.makedirs(out, exist_ok=True)
    tag = f'{model}_q{q}_{fs.BETA_TAG[bname]}_s{subset}'

    s_path = os.path.join(out, f'S_{tag}.csv')
    k_path = os.path.join(out, f'K_{tag}.csv')
    r_path = os.path.join(out, f'R_{tag}.csv')
    if (not a.smoke) and os.path.exists(s_path) and os.path.exists(k_path) and os.path.exists(r_path):
        print(f'SKIP completed unit {tag}', flush=True)
        return

    _CTX.update(
        tag=tag,
        common={'model': model, 'q': str(q), 'beta_name': bname, 'subset': int(subset)},
        dest_r=r_path,
    )
    print(f'unit={a.unit} task={task} tag={tag} smoke={a.smoke} n_jobs={a.n_jobs} pid={os.getpid()}', flush=True)
    t0 = time.time()
    fs.run_s(task, out, a.n_jobs, a.smoke)
    print(f'unit {a.unit} ({tag}) done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
