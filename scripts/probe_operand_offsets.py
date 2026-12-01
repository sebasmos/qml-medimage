#!/usr/bin/env python3
"""
probe_operand_offsets.py — Empirically determine BSP reps=1/2/3 tensor operand
positions in the cuTensorNet operand list.

For each circuit (reps=1,2,3) and each qubit count (n=2,4,6), builds the
kernel circuit U(y)U†(x), calls CircuitToEinsum.amplitude(), then perturbs
each y[i] and x[i] parameter to identify which operand indices are parametric.

This output is used to write renew_operand_reps() in qve/core.py.

Usage:
    python scripts/probe_operand_offsets.py
"""
import os
os.environ["CUQUANTUM_LOG_LEVEL"] = "OFF"
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cupy as cp
from cuquantum import CircuitToEinsum
from qve.core import make_bsp, make_bsp_reps, make_zz_featuremap, build_qsvm_qc


def get_oper(feat_qc, n_dim, y, x):
    """Build kernel circuit and return (exp, oper_as_numpy_list)."""
    kernel_qc = build_qsvm_qc(feat_qc, n_dim, tuple(float(v) for v in y),
                               tuple(float(v) for v in x))
    converter = CircuitToEinsum(kernel_qc, dtype='complex128', backend='cupy')
    a = '0' * n_dim
    exp, oper = converter.amplitude(a)
    return exp, [cp.asnumpy(o) if isinstance(o, cp.ndarray) else np.array(o)
                 for o in oper]


def probe(feat_qc, n_dim, label):
    print(f"\n=== {label} n={n_dim} ===")
    y0 = np.ones(n_dim) * 1.23
    x0 = np.ones(n_dim) * 0.87

    exp0, oper0 = get_oper(feat_qc, n_dim, y0, x0)
    n_ops = len(oper0)
    print(f"  Total operands: {n_ops}   (expected 2*reps*(5n-1) for BSP)")
    print(f"  Shapes: {[o.shape for o in oper0]}")

    y_changed_per_dim = {}
    for i in range(n_dim):
        y_test = y0.copy()
        y_test[i] = 3.14 + i * 0.1
        _, oper_t = get_oper(feat_qc, n_dim, y_test, x0)
        changed = [j for j, (a, b) in enumerate(zip(oper0, oper_t))
                   if not np.allclose(a, b, atol=1e-12)]
        y_changed_per_dim[i] = changed

    x_changed_per_dim = {}
    for i in range(n_dim):
        x_test = x0.copy()
        x_test[i] = 2.71 + i * 0.1
        _, oper_t = get_oper(feat_qc, n_dim, y0, x_test)
        changed = [j for j, (a, b) in enumerate(zip(oper0, oper_t))
                   if not np.allclose(a, b, atol=1e-12)]
        x_changed_per_dim[i] = changed

    all_y = sorted(set(idx for lst in y_changed_per_dim.values() for idx in lst))
    all_x = sorted(set(idx for lst in x_changed_per_dim.values() for idx in lst))

    print(f"  y-parametric indices: {all_y}")
    print(f"  x-parametric indices: {all_x}")
    print(f"  fixed indices:        {sorted(set(range(n_ops)) - set(all_y) - set(all_x))}")

    print(f"  Per-dim breakdown (y):")
    for i in range(n_dim):
        print(f"    y[{i}]: {y_changed_per_dim[i]}")
    print(f"  Per-dim breakdown (x):")
    for i in range(n_dim):
        print(f"    x[{i}]: {x_changed_per_dim[i]}")

    return all_y, all_x


print("=" * 60)
print("BSP operand structure probe")
print("=" * 60)

for n in [2, 4]:
    # reps=1 (known, should match existing renew_operand offsets)
    probe(make_bsp(n), n, "BSP reps=1")

    # reps=2 (the target for renew_operand_reps)
    probe(make_bsp_reps(n, 2), n, "BSP reps=2")

    # reps=3
    probe(make_bsp_reps(n, 3), n, "BSP reps=3")

print("\n" + "=" * 60)
print("ZZ operand structure probe")
print("=" * 60)
for n in [2, 4]:
    probe(make_zz_featuremap(n, 1), n, "ZZ reps=1")

print("\nDone.")
