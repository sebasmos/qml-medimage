#!/usr/bin/env python
"""
fsl_run.py -- results/2026-11_finite_shot_large_q: the finite-shot sweep of results/2026-11_finite_shot at
qubit counts above 64 (96, 128, 256, 512 and the full embedding dimension) with the bandwidth rule
beta = 1/sqrt(q/16).  Design and fixed readings: RUNBOOK.md of this folder.

Nothing of the stored sweep is rewritten.  The stored worker results/2026-11_finite_shot/fs_run.py is loaded
from its file and its run_s is called as it is.  This file only
  (1) appends five cells to the stored cell list.  The six stored cells keep their index, so their random
      streams and their numbers are unchanged; that is what the smoke reproduction checks (cell 5 = q 64
      with the rule);
  (2) lets the 'full' cell through.  The stored feature code already skips PCA for q == 'full'
      (qml_exact.data.prepare_features); the bandwidth rule is evaluated with the number of features
      (768 or 1,152), as results/2026-11_scale_v3/run.py does (beta_value(name, n));
  (3) writes the part files outside git.
Exact kernels above 16 qubits: qml_exact.kernels.mps_kernel (matrix product state contraction on CPU),
called by the stored exact_kernels.  It is the function results/2026-11_scale_v3/run.py calls.

  python fsl_run.py --task T [--smoke] [--out DIR]
      T = 110 * encoder + 10 * cell + seed
      encoder 0 rad-dino, 1 medsiglip-v2 (the clean v2 folder)
      cell 0 to 5   the stored cells (only cell 5 is run here, for the smoke reproduction)
      cell 6 to 10  q 96, 128, 256, 512, full, all with beta = 1/sqrt(q/16)
      --smoke       2 replicates, shots 256 and 4,096 (timing only, never read by the aggregator)
Part files: <out>/S_<encoder>_q<q>_brule_s<seed>.csv (test metrics per arm, shot count and replicate) and
<out>/K_<same>.csv (kernel summaries).  No kernel, feature, label, prediction or identifier is written.
"""
import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED = os.path.join(RES, '2026-11_finite_shot', 'fs_run.py')
OUT = os.environ.get('QSEC_FSL_OUT', '/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q')

_spec = importlib.util.spec_from_file_location('fs_run_stored', STORED)
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)
data, kernels = fs.data, fs.kernels

RULE = '1/sqrt(q/16)'
N_STORED = len(fs.CELLS)                                   # 6
NEW = [(96, RULE), (128, RULE), (256, RULE), (512, RULE), ('full', RULE)]
fs.CELLS = list(fs.CELLS) + NEW                            # stored indices 0 to 5 unchanged, new 6 to 10
CELLS = fs.CELLS
N_PER_ENC = len(CELLS) * len(fs.SEEDS)                     # 110

# --- the 'full' cell: remember the number of features of the task and use it in the bandwidth rule
_dim = {}
_split_and_prepare = data.split_and_prepare
_beta_value = kernels.beta_value


def split_and_prepare(X, y, q, seed):
    out = _split_and_prepare(X, y, q, seed)
    _dim['n'] = int(out[0].shape[1])
    if q != 'full':
        assert _dim['n'] == int(q), (_dim, q)
    return out


def beta_value(name, n):
    return _beta_value(name, _dim['n'] if n == 'full' else n)


data.split_and_prepare = split_and_prepare
kernels.beta_value = beta_value


def task_of(encoder, cell, seed):
    return N_PER_ENC * encoder + len(fs.SEEDS) * cell + seed


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    if not 0 <= a.task < len(fs.ENCODERS) * N_PER_ENC:
        sys.exit(f'no task {a.task}')
    e, rest = divmod(a.task, N_PER_ENC)
    c, seed = divmod(rest, len(fs.SEEDS))
    out = a.out or os.path.join(OUT, 'smoke_timing' if a.smoke else 'parts')
    print(f'task={a.task} encoder={fs.ENCODERS[e]} cell={c} {CELLS[c]} seed={seed} smoke={a.smoke} '
          f'n_jobs={a.n_jobs} out={out} stored_worker={STORED}', flush=True)
    t0 = time.time()
    fs.run_s(a.task, out, a.n_jobs, a.smoke)
    print(f'task {a.task} done: features {_dim.get("n")} wall {time.time() - t0:.0f}s', flush=True)
