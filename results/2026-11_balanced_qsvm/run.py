#!/usr/bin/env python
"""
run.py -- results/2026-11_balanced_qsvm, through qml_exact.  Originals in _original/.

  A/B  python run.py balanced --model medsiglip-448 --q 4 --seeds 0-9 [--out parts]
       unweighted (A, reproduction of master_long.csv) and class_weight='balanced' (B) QSVM on the PAPER
       kernel scaling: SVC(precomputed, C=1, probability=True) trained on K_train / trace(K_train),
       evaluated on the RAW K_test (qve/core.py:346 normalize_kernel_trace leaves rectangular matrices
       unchanged).  20 rows per file.
  A2   python run.py scaling  --model medsiglip-448 --q 4 --seeds 0-9 [--out parts_scaling]
       the two alternative scalings, consistent (both / trace) and raw (neither), x {unweighted, balanced}.
  python run.py aggregate-balanced [args of _original/aggregate_balanced.py]
  python run.py aggregate-scaling  [args of _original/aggregate_scaling.py]
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, svm  # noqa: E402


def load_cell(model, q, seed):
    path = data.model_path(model, seed)
    X, y, classes = data.load_xy(path)
    X_train, y_train, X_val, y_val, X_test, y_test = data.split_like_qsvm(X, y, seed)
    Ftr, Fte = data.prepare_features(q, X_train, X_test)
    t1 = time.time()
    K_train, K_test = kernels.quantum_kernels(Ftr, Fte)
    kernel_s = time.time() - t1
    common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(y_train), 'n_test': len(y_test),
              'test_pos': int(y_test.sum()), 'positive_class': classes[1], 'trace_train': float(np.trace(K_train))}
    return K_train, K_test, np.asarray(y_train), np.asarray(y_test), common, kernel_s, os.path.basename(path)


def run_balanced(model, q, seeds, out_dir):
    rows = []
    for seed in seeds:
        t0 = time.time()
        K_train, K_test, y_train, y_test, common, kernel_s, fname = load_cell(model, q, seed)
        common.update({'kernel_sec': round(kernel_s, 1), 'source_file': fname})
        K_train_n = K_train / common['trace_train']          # paper path: train / trace, test raw
        rA = svm.fit_eval_proba(K_train_n, y_train, K_test, y_test, seed, None)
        rB = svm.fit_eval_proba(K_train_n, y_train, K_test, y_test, seed, 'balanced')
        rows.append({**common, 'variant': 'unweighted', **rA})
        rows.append({**common, 'variant': 'balanced', **rB})
        print(f'{model} q={q} seed={seed} n_train={common["n_train"]} n_test={common["n_test"]} '
              f'A: f1={rA["test_f1"]:.4f} acc={rA["test_accuracy"]:.4f} auc={rA["auc_proba"]:.4f} | '
              f'B: f1={rB["test_f1"]:.4f} acc={rB["test_accuracy"]:.4f} auc_p={rB["auc_proba"]:.4f} '
              f'auc_d={rB["auc_decision"]:.4f} npos={rB["n_pred_pos"]} '
              f'(kernel {kernel_s:.0f}s, total {time.time() - t0:.0f}s)', flush=True)
        del K_train, K_test, K_train_n
    return write(rows, out_dir, model, q)


def run_scaling(model, q, seeds, out_dir):
    rows = []
    for seed in seeds:
        t0 = time.time()
        K_train, K_test, y_train, y_test, common, kernel_s, fname = load_cell(model, q, seed)
        tr = common['trace_train']
        msg = []
        for scaling, (Ktr, Kte) in [('consistent', (K_train / tr, K_test / tr)), ('raw', (K_train, K_test))]:
            for variant, cw in [('unweighted', None), ('balanced', 'balanced')]:
                r = svm.fit_eval_proba(Ktr, y_train, Kte, y_test, seed, cw)
                rows.append({**common, 'scaling': scaling, 'variant': variant, **r})
                msg.append(f'{scaling[:4]}/{variant[:3]} f1={r["test_f1"]:.3f} acc={r["test_accuracy"]:.3f} '
                           f'aucd={r["auc_decision"]:.3f} aucp={r["auc_proba"]:.3f} npos={r["n_pred_pos"]} nsv={r["n_sv"]}')
        print(f'{model} q={q} seed={seed} | ' + ' | '.join(msg) + f' ({time.time() - t0:.0f}s)', flush=True)
        del K_train, K_test
    return write(rows, out_dir, model, q)


def write(rows, out_dir, model, q):
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)
    return df


def run_original_aggregate(script, argv):
    """Run _original/<script> main() unchanged (it reads parts/ and parts_scaling/ of this folder)."""
    spec = importlib.util.spec_from_file_location(script[:-3], os.path.join(HERE, '_original', script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = [script] + argv
    mod.main()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['balanced', 'scaling', 'aggregate-balanced', 'aggregate-scaling'])
    ap.add_argument('--model', choices=data.MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out')
    a, rest = ap.parse_known_args()
    warnings.filterwarnings('ignore')
    if a.mode.startswith('aggregate'):
        run_original_aggregate('aggregate_balanced.py' if a.mode == 'aggregate-balanced' else 'aggregate_scaling.py', rest)
        sys.exit(0)
    if a.model is None or a.q is None:
        sys.exit('need --model and --q')
    seeds = data.parse_seeds(a.seeds)
    if a.mode == 'balanced':
        run_balanced(a.model, a.q, seeds, a.out or os.path.join(HERE, 'parts'))
    else:
        run_scaling(a.model, a.q, seeds, a.out or os.path.join(HERE, 'parts_scaling'))
