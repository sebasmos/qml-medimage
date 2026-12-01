#!/usr/bin/env python
"""
pc_entry.py -- results/2026-11_proposition_classifier, amendment 2 of RUNBOOK.md (descriptive, written after
the results): the entry-level summaries of every unit arm, recomputed with exact differences.

In pc_run.py the exponent of the Gaussian form comes from sklearn's euclidean_distances
(|a|^2 + |b|^2 - 2 a.b).  That is exact enough for the kernels fed to the SVM, which are rounded to 8
decimals, but for two rows with equal features it leaves a residue of a few units in the last place, and a
relative error taken on such a pair is a ratio of rounding residues.  Here the exponent is computed by direct
subtraction, the pairs whose exponent is below 1e-9 are counted and left out of the two ratios, and the
difference between the two formulas is reported.  Kernels, classifiers and readings are not touched.

One unit = (encoder, q, seed): training pairs i < j, the kernel recomputed as in pc_run.py (unrounded).
Output: entry/E_<model>_q<q>_s<seed>.csv, one row per bandwidth arm, aggregates only (no kernel, feature,
label or identifier of a row is written or printed).

  python pc_entry.py --index I [--seeds 0-9] --workers 8 --out entry      I = 11 * encoder + q_index, 0 to 32
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels  # noqa: E402

_spec = importlib.util.spec_from_file_location('pc_run_stored', os.path.join(HERE, 'pc_run.py'))
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

Q_FLOOR = 1e-9                    # below this the exponent and -ln K are both at rounding level


def exact_exponents(F, beta):
    """Exponents of the pairs i < j (row-major, the order of numpy.triu_indices) by direct subtraction:
    5/4 D_1^2 + 3/4 sum_{d>=2} D_d^2 and |D|^2, D = beta (u_j - u_i)."""
    A = beta * F
    N = A.shape[0]
    qw = np.empty(N * (N - 1) // 2)
    n2 = np.empty_like(qw)
    pos = 0
    for i in range(N - 1):
        D = A[i + 1:] - A[i]
        s = np.einsum('ij,ij->i', D, D)
        k = len(s)
        n2[pos:pos + k] = s
        qw[pos:pos + k] = pc.W_BULK * s + (pc.W_FIRST - pc.W_BULK) * D[:, 0] ** 2
        pos += k
    return qw, n2


def run_unit(model, q, seed, workers):
    t0 = time.time()
    X, y, classes, _ = data.load_xy_model(model, seed)
    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
    del X
    F_tr, _ = pc.sc.prepare(q, X_tr, X_te, pc.PREP)
    del X_tr, X_te
    N, n = F_tr.shape
    iu = np.triu_indices(N, 1)
    rows = []
    for bname in [pc.RULE] + (['1'] if n <= pc.BETA1_MAX_Q else []):
        beta = kernels.beta_value(bname, n)
        kq = kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)[iu]
        first = pc.exponents(F_tr, None, beta)[0][iu]
        qw, n2 = exact_exponents(F_tr, beta)
        eta = float(beta * np.abs(F_tr).max())
        keep = (qw >= Q_FLOOR) & (kq > 1e-250)
        out = ~keep
        R = np.abs(-np.log(kq[keep]) - qw[keep])
        row = {'model': model, 'q_label': str(q), 'q': n, 'seed': seed, 'beta_name': bname, 'beta': beta, 'eta_train': eta,
               'n_pairs': int(len(qw)), 'n_pairs_exponent_zero': int((qw == 0).sum()),
               'n_pairs_exponent_below_floor': int((qw < Q_FLOOR).sum()),
               'n_pairs_kernel_below_1e-250': int((kq <= 1e-250).sum()), 'n_pairs_used': int(keep.sum()),
               'mean_rel_err_exponent': float((R / qw[keep]).mean()), 'max_rel_err_exponent': float((R / qw[keep]).max()),
               'max_ratio_eta_D2': float((R / (eta * n2[keep])).max()),
               'mean_abs_dK_G': float(np.abs(kq - np.exp(-qw)).mean()), 'max_abs_dK_G': float(np.abs(kq - np.exp(-qw)).max()),
               'max_abs_neglnK_left_out_pairs': float(np.abs(np.log(kq[out])).max()) if out.any() else 0.0,
               'max_exponent_left_out_pairs': float(qw[out].max()) if out.any() else 0.0,
               'max_abs_exponent_diff_first_formula': float(np.abs(first - qw).max()),
               'max_abs_kernel_diff_first_formula': float(np.abs(np.exp(-first) - np.exp(-qw)).max())}
        rows.append(row)
        print(f'{model} q={q}({n}) seed={seed} beta={bname}: pairs {row["n_pairs"]}, exponent below 1e-9 in '
              f'{row["n_pairs_exponent_below_floor"]} (exactly zero {row["n_pairs_exponent_zero"]}); rel.err exponent mean '
              f'{row["mean_rel_err_exponent"]:.4g} max {row["max_rel_err_exponent"]:.4g}; constant {row["max_ratio_eta_D2"]:.4g}; '
              f'first formula differs by at most {row["max_abs_exponent_diff_first_formula"]:.3g} in the exponent', flush=True)
    print(f'  unit done in {time.time() - t0:.0f}s', flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, required=True, help='0-32 -> (encoder, q): index = 11 * encoder + q_index')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if not 0 <= a.index < len(pc.MODEL_LIST) * len(pc.Q_LIST):
        sys.exit(f'no index {a.index}')
    model, q = pc.MODEL_LIST[a.index // len(pc.Q_LIST)], pc.Q_LIST[a.index % len(pc.Q_LIST)]
    os.makedirs(a.out, exist_ok=True)
    print(f'model={model} q={q} seeds={a.seeds} workers={a.workers} numpy={np.__version__} pid={os.getpid()}', flush=True)
    for seed in data.parse_seeds(a.seeds):
        dest = os.path.join(a.out, f'E_{model}_q{q}_s{seed}.csv')
        if os.path.exists(dest):
            print(f'{os.path.basename(dest)} present, skipping', flush=True)
            continue
        rows = run_unit(model, q, seed, a.workers)
        tmp = dest + f'.tmp{os.getpid()}'
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, dest)
