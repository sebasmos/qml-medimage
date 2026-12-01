#!/usr/bin/env python
"""
scaling_qsvm_multiseed.py -- A2: effect of the train/test kernel-scaling mismatch.

qve/core.py::normalize_kernel_trace divides the square training kernel by its trace and returns the
rectangular test kernel unchanged, so the paper's SVM is trained on K_train / 1896 and evaluated on
raw K_test.  For one (model, q) and seeds 0-9 this script fits, from the same statevector kernel as
balanced_qsvm_multiseed.py, the two alternative scalings

  consistent : K_train / tr, K_test / tr        (tr = trace(K_train) = n_train)  [= C/tr on the raw kernel]
  raw        : K_train, K_test                   (no normalisation; the C = 1 the paper claims)

each for class_weight None (unweighted) and "balanced", C = 1, probability=True, random_state=seed.
The paper path (train/tr, test raw) is variant (i) and is taken from parts/<model>_q<q>.csv at aggregation.

Output: <out>/<model>_q<q>.csv, 40 rows (10 seeds x 2 scalings x 2 variants). Aggregates only.
"""
import argparse
import importlib.util
import os
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('balanced_qsvm_multiseed', os.path.join(HERE, 'balanced_qsvm_multiseed.py'))
bq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bq)


def run(model, q, seeds, out_dir):
    base_dir, data_filter = bq.MODELS[model]
    rows = []
    for seed in seeds:
        t0 = time.time()
        path = bq.find_input_file(os.path.join(base_dir, f'seed_{seed}'), data_filter)
        X, y, classes = bq.load_xy(path)
        X_train, y_train, X_val, y_val, X_test, y_test = bq.split_like_qsvm(X, y, seed)
        Ftr, Fte = bq.data_prepare_cv(q, X_train, X_test, fix_leakage=False, pi_angles=False)
        Ftr = np.asarray(Ftr, dtype=np.float64)
        Fte = np.asarray(Fte, dtype=np.float64)
        K_train, K_test = bq.quantum_kernels(Ftr, Fte)
        tr = float(np.trace(K_train))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(y_train), 'n_test': len(y_test),
                  'test_pos': int(y_test.sum()), 'positive_class': classes[1], 'trace_train': tr}
        msg = []
        for scaling, (Ktr, Kte) in [('consistent', (K_train / tr, K_test / tr)), ('raw', (K_train, K_test))]:
            for variant, cw in [('unweighted', None), ('balanced', 'balanced')]:
                r = bq.fit_eval(Ktr, y_train, Kte, y_test, seed, cw)
                rows.append({**common, 'scaling': scaling, 'variant': variant, **r})
                msg.append(f'{scaling[:4]}/{variant[:3]} f1={r["test_f1"]:.3f} acc={r["test_accuracy"]:.3f} '
                           f'aucd={r["auc_decision"]:.3f} aucp={r["auc_proba"]:.3f} npos={r["n_pred_pos"]} nsv={r["n_sv"]}')
        print(f'{model} q={q} seed={seed} | ' + ' | '.join(msg) + f' ({time.time() - t0:.0f}s)', flush=True)
        del K_train, K_test
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(bq.MODELS))
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(bq.REPO, 'results/2026-11_balanced_qsvm/parts_scaling'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(',')]
    run(a.model, a.q, seeds, a.out)
