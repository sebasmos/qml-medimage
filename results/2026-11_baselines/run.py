#!/usr/bin/env python
"""
run.py -- results/2026-11_baselines: class-balanced classical baselines on the paper's features,
through qml_exact.  Thin driver; the scripts that produced the stored numbers are in _original/
(copies of scripts/classical_baselines_multiseed.py and scripts/aggregate_baselines.py, which stay
tracked in scripts/).

  python run.py --model medsiglip-448 --seed 0 --qubits 2,3,4,5,6,8,9,10,11,12,16 --output_dir parts
  python run.py --aggregate            # scripts/aggregate_baselines.py -> all_baselines.csv, comparison.csv
Output columns identical to the original (one CSV per (model, seed)).
"""
import argparse
import os
import sys
import time
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, svm  # noqa: E402


def run(model, seed, qubits, output_dir, n_jobs):
    path = data.model_path(model, seed)
    X, y, classes = data.load_xy(path)
    X_train, y_train, X_val, y_val, X_test, y_test = data.split_like_qsvm(X, y, seed)
    print(f'[{model} seed {seed}] file={os.path.basename(path)} X={X.shape} classes={classes} '
          f'train/val/test={len(y_train)}/{len(y_val)}/{len(y_test)} test_pos={int(y_test.sum())}', flush=True)
    rows = []
    for q in qubits:
        t0 = time.time()
        Ftr, Fte = data.prepare_features(q, X_train, X_test)
        rows += svm.classical_baselines_for_q(Ftr, y_train, Fte, y_test, q, seed, n_jobs)
        print(f'  q={q:2d} done in {time.time() - t0:6.1f}s  ' +
              '  '.join(f"{r['method']}={r['test_f1']:.3f}" for r in rows[-4:]), flush=True)
    row = svm.full_embedding_ceiling(X_train, y_train, X_test, y_test, seed)
    rows.append(row)
    print(f"  full-dim ceiling f1={row['test_f1']:.3f} acc={row['test_accuracy']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.insert(0, 'seed', seed)
    out.insert(0, 'model', model)
    out['positive_class'] = classes[1]
    out['n_train'], out['n_test'], out['emb_dim'] = len(y_train), len(y_test), X.shape[1]
    out['source_file'] = os.path.basename(path)
    os.makedirs(output_dir, exist_ok=True)
    dest = os.path.join(output_dir, f'{model}_seed{seed}.csv')
    out.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(out)} rows)')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=data.MODEL_LIST)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--qubits', default='2,3,4,5,6,8,9,10,11,12,16')
    ap.add_argument('--output_dir', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    ap.add_argument('--aggregate', action='store_true', help='run scripts/aggregate_baselines.py (unchanged)')
    a, rest = ap.parse_known_args()
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    if a.aggregate:
        import runpy
        os.chdir(REPO)
        sys.argv = ['aggregate_baselines.py'] + rest
        runpy.run_path(os.path.join(REPO, 'scripts/aggregate_baselines.py'), run_name='__main__')
        sys.exit(0)
    if a.model is None or a.seed is None:
        sys.exit('need --model and --seed')
    run(a.model, a.seed, [int(v) for v in a.qubits.split(',')], a.output_dir, a.n_jobs)
