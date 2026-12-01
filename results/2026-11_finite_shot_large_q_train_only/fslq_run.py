#!/usr/bin/env python3
"""fslq_run.py -- results/2026-11_finite_shot_large_q_train_only:
10 cells above 64 qubits (q in {96, 128, 256, 512, full}, beta = 1/sqrt(q/16))
with training-only MinMax rescaling (fix_leakage=True).

Imports results/2026-11_finite_shot_large_q/fsl_run.py unchanged and replaces only
qml_exact.data.prepare_features. Writes S_, K_, and R_ part files atomically to
parts/ (or smoke/ when --smoke). Aggregates and counts only; zero per-row output.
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
FSL_DIR = os.path.join(RES, '2026-11_finite_shot_large_q')

_spec = importlib.util.spec_from_file_location('fsl_run_stored', os.path.join(FSL_DIR, 'fsl_run.py'))
fsl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fsl)
fs = fsl.fs

_CTX = {}


def prepare_features_train_only(q, X_tr, X_te):
    """Fit StandardScaler, PCA-q (or full without PCA), and MinMax[-1, 1] on training rows only.
    Also computes transductive features in memory for aggregate range/equality counts."""
    if q == 'full':
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        std = StandardScaler().fit(X_tr)
        S_tr, S_te = std.transform(X_tr), std.transform(X_te)
        mm_tr = MinMaxScaler(feature_range=(-1, 1)).fit(S_tr)
        F_tr = np.asarray(mm_tr.transform(S_tr), dtype=np.float64)
        F_te = np.asarray(mm_tr.transform(S_te), dtype=np.float64)
        mm_trans = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(S_tr, S_te, axis=0))
        G_tr = np.asarray(mm_trans.transform(S_tr), dtype=np.float64)
        G_te = np.asarray(mm_trans.transform(S_te), dtype=np.float64)
    else:
        F_tr, F_te = fs.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
        F_tr = np.asarray(F_tr, dtype=np.float64)
        F_te = np.asarray(F_te, dtype=np.float64)
        G_tr, G_te = fs.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=False, pi_angles=False)
        G_tr = np.asarray(G_tr, dtype=np.float64)
        G_te = np.asarray(G_te, dtype=np.float64)

    outside = np.abs(F_te) > 1.0
    row = dict(_CTX['common'])
    row.update({
        'n_train': int(F_tr.shape[0]),
        'n_test': int(F_te.shape[0]),
        'n_features': int(F_tr.shape[1]),
        'test_rows_outside_range': int(outside.any(axis=1).sum()),
        'test_values_outside_range': int(outside.sum()),
        'max_abs_test_feature': float(np.abs(F_te).max()),
        'features_equal_train': int(np.array_equal(F_tr, G_tr)),
        'features_equal_test': int(np.array_equal(F_te, G_te)),
        'max_abs_feature_diff_train': float(np.abs(F_tr - G_tr).max()),
        'max_abs_feature_diff_test': float(np.abs(F_te - G_te).max()),
    })
    fs.write_atomic(pd.DataFrame([row]), _CTX['dest_r'])
    print(
        f"{_CTX['tag']}: test rows outside [-1,1] {row['test_rows_outside_range']}/{row['n_test']}, "
        f"features equal transductive: train={row['features_equal_train']} test={row['features_equal_test']}",
        flush=True,
    )
    return F_tr, F_te


fsl.data.prepare_features = prepare_features_train_only


def main():
    ap = argparse.ArgumentParser(description='Finite shots above 64 qubits with train-only scaling.')
    ap.add_argument('--task', type=int, required=True, help='Task index: 110*encoder + 10*cell + seed (cell in 6..10).')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()

    if not 0 <= a.task < len(fs.ENCODERS) * fsl.N_PER_ENC:
        sys.exit(f'invalid task {a.task}')
    e, rest = divmod(a.task, fsl.N_PER_ENC)
    c, seed = divmod(rest, len(fs.SEEDS))
    if not 6 <= c <= 10:
        sys.exit(f'cell {c} out of range 6..10 for large-q train_only')

    model = fs.ENCODERS[e]
    q, bname = fsl.CELLS[c]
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
        common={'model': model, 'q': str(q), 'beta_name': bname, 'seed': int(seed)},
        dest_r=r_path,
    )
    print(
        f'task={a.task} unit={tag} smoke={a.smoke} n_jobs={a.n_jobs} numpy={np.__version__} pid={os.getpid()}',
        flush=True,
    )
    t0 = time.time()
    fs.run_s(a.task, out, a.n_jobs, a.smoke)
    print(f'task {a.task} ({tag}) done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
