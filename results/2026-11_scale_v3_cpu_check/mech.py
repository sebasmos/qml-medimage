#!/usr/bin/env python
"""
mech.py: results/2026-11_scale_v3_cpu_check, cheap test of the guessed mechanism of the CPU-type dependence.

Guess (amendment 1 of ../2026-11_scale_v3_seeds10to19/RUNBOOK.md, not tested there): the embeddings are
float32, the scaler and the PCA keep that precision, and the two OpenBLAS kernel families then differ at
about 1e-5 in the angle features.

Test, on one task and seed (train_only, RAD-DINO, q = 32, seed 0): the three preprocessing steps of
qve/process.py::data_prepare_cv (StandardScaler, PCA with the full SVD, MinMax to [-1, 1], all fitted on
the training rows) are run once on the float32 embeddings as stored and once on the same embeddings cast
to float64.  The script is run under each kernel family (--save), and the two results are compared
(--compare): largest absolute and relative difference of every step, per input precision.

  OPENBLAS_CORETYPE=Haswell  python mech.py --save <scratch>/mech_haswell.npz
  OPENBLAS_CORETYPE=SkylakeX python mech.py --save <scratch>/mech_skylakex.npz
  python mech.py --compare <scratch>/mech_haswell.npz <scratch>/mech_skylakex.npz --out mechanism.csv

The saved arrays are features of MIMIC rows: they stay in the scratch folder on the cluster and are
deleted by the job after the comparison.  Only the differences are printed and written.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
MODEL, Q, SEED = 'rad-dino', 32, 0


def steps(X_tr):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    out = {}
    a = StandardScaler().fit(X_tr).transform(X_tr)
    out['1_scaled'] = a
    a = PCA(n_components=Q, svd_solver='full', random_state=0).fit(a).transform(a)
    out['2_pca'] = a
    a = MinMaxScaler(feature_range=(-1, 1)).fit(a).transform(a)
    out['3_angles'] = a
    return out


def save(path):
    sys.path.insert(0, REPO)
    from qml_exact import data
    X, y, _, _ = data.load_xy_model(MODEL, SEED)
    X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y, SEED)
    ref, _ = data.data_prepare_cv(Q, X_tr, X_te, fix_leakage=True, pi_angles=False)
    arrays = {}
    for name, dtype in (('float32', np.float32), ('float64', np.float64)):
        s = steps(np.asarray(X_tr, dtype=dtype))
        for k, v in s.items():
            arrays[f'{name}__{k}'] = v
            print(f'input {name} ({np.asarray(X_tr).dtype} as stored), step {k}: dtype {v.dtype}, shape {v.shape}')
    print('float32 path equals data_prepare_cv of the runner (train angles):', bool(np.array_equal(arrays['float32__3_angles'], ref)))
    np.savez(path, **arrays)


def compare(pa, pb, out):
    a, b = np.load(pa), np.load(pb)
    rows = []
    for k in a.files:
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        d = np.abs(x - y)
        name, step = k.split('__')
        rows.append({'input_precision': name, 'step': step, 'dtype_of_step_output': str(a[k].dtype), 'values': int(x.size),
                     'values_that_differ': int((d > 0).sum()), 'max_abs_diff': float(d.max()),
                     'max_abs_diff_over_max_abs_value': float(d.max() / np.abs(x).max())})
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    print(t.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--save')
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.save:
        save(a.save)
    else:
        compare(a.compare[0], a.compare[1], a.out)
