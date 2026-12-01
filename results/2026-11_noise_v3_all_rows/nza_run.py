#!/usr/bin/env python
"""
nza_run.py -- results/2026-11_noise_v3_all_rows: the noise-model experiment of results/2026-11_noise_v3 at
8 qubits on every training row of each unit (about 1,896 rows instead of the stored subsample of 400).
Design and fixed readings: RUNBOOK.md of this folder.

Nothing of the stored experiment is rewritten.  The stored worker results/2026-11_noise_v3/nz_run.py is
loaded from its file; its level_values (noisy kernel entries, chunked and resumable) and its run_task
(noiseless kernel, classical arms, exact-expectation and 4,096-shot arms, kernel summaries, part files) are
called as they are.  This file only
  (1) points the stored module at a work directory outside git (QNZ_WORK is read by the stored module);
  (2) restricts the noise levels to those named on the command line (the level index of the random streams
      comes from the stored LEVEL_ORDER and does not change);
  (3) with --rows all, replaces the last step of the stored data preparation, the stratified subsample of
      400 training rows, by "keep every training row": prepare_all below is
      results/2026-11_noise/run.py::prepare without that one step.  With --rows 400 the stored preparation
      is used untouched (the smoke reproduction);
  (4) can stop after the kernel entries of one level (--stage chunks), so that the levels of a unit run as
      separate jobs; --stage fits then finds every chunk on disk and only fits and summarises.

  python nza_run.py --task T --rows all|400 --levels base[,double,half] [--stage all|chunks|fits] [--level L]
      T = 30 * encoder + 10 * q index + seed (the stored numbering); 8 qubits: T 20 to 29 (rad-dino) and
      50 to 59 (medsiglip-448)
  python nza_run.py --timing          seconds per 1,000 pairs at 8 qubits, base level, for 1, 2, 4, 8 threads
Per-pair probabilities go to <work>/chunks (per row, outside git, never printed); part files hold test
metrics per arm and replicate and kernel summaries per level only.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
WORK = os.environ.get('QSEC_NZA_WORK', '/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/work')
os.environ['QNZ_WORK'] = WORK                    # read by the stored module when it is loaded
STORED = os.path.join(RES, '2026-11_noise_v3', 'nz_run.py')
_spec = importlib.util.spec_from_file_location('nz_run_stored', STORED)
nz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nz)
assert nz.WORK == WORK, (nz.WORK, WORK)
v1 = nz.v1
from qml_exact import data  # noqa: E402  (the module the stored preparation uses)

STORED_LEVELS = dict(nz.LEVELS)
_stored_prepare = v1.prepare


def prepare_all(q, seed, n_sub=None):
    """results/2026-11_noise/run.py::prepare without its subsample step: the paper split, the features fitted
    as in the stored run, every training row in the stored row order; the full test split."""
    path = data.model_path(v1.MODEL, seed)
    X, y, classes = data.load_xy(path)
    X_train, y_train, X_val, y_val, X_test, y_test = data.split_like_qsvm(X, y, seed)
    Ftr, Fte = data.prepare_features(q, X_train, X_test)
    return Ftr, np.asarray(y_train), Fte, np.asarray(y_test), classes, os.path.basename(path)


def unit(task):
    e, rest = divmod(task, len(nz.QS) * len(nz.SEEDS))
    qi, seed = divmod(rest, len(nz.SEEDS))
    return e, qi, seed, nz.ENCODERS[e], nz.QS[qi]


def subsample_is_subset(task):
    """Aggregate check: the stored 400-row subsample of the unit is a set of rows of prepare_all with equal
    features and labels (so --rows all extends the stored cell and replaces nothing else)."""
    from sklearn.model_selection import train_test_split
    e, qi, seed, model, q = unit(task)
    v1.MODEL = model
    Fs, ys, Fte_s, yte_s, _, _ = _stored_prepare(q, seed, 400)
    Fa, ya, Fte_a, yte_a, _, _ = prepare_all(q, seed)
    sub, _ = train_test_split(np.arange(len(ya)), train_size=400, stratify=ya, random_state=seed)
    sub = np.sort(sub)
    ok = bool(np.array_equal(Fa[sub], Fs) and np.array_equal(ya[sub], ys) and np.array_equal(Fte_a, Fte_s)
              and np.array_equal(yte_a, yte_s))
    print(f'subset check {model} q{q} seed {seed}: all rows {len(ya)}, stored subsample {len(ys)}, test {len(yte_a)}; '
          f'stored subsample rows and test rows identical inside the all-row preparation: {ok}', flush=True)
    return ok


def chunks_only(task, level, threads, batch):
    """The head of the stored run_task (unit, preparation, pair list), then the stored level_values for one
    level.  Writes the chunk files the stored run_task reads; prints and stores the timing only."""
    e, qi, seed, model, q = unit(task)
    tag = f'{model}_q{q}_s{seed}'
    chunk_dir = os.path.join(nz.WORK, 'chunks')
    os.makedirs(chunk_dir, exist_ok=True)
    v1.MODEL = model
    Fsub, ysub, Fte, yte, classes, src = v1.prepare(q, seed, nz.N_SUB)
    n, n_te = len(Fsub), len(Fte)
    F_all = np.vstack([Fsub, Fte])
    pairs, n_tri = v1.pair_list(n, n_te)
    t0 = time.time()
    vals, t_sim, n_sim = nz.level_values(q, level, F_all, Fsub, pairs, chunk_dir, tag, threads, batch)
    rate = round(1000 * t_sim / n_sim, 3) if n_sim else None
    print(f'{tag} {level}: {len(pairs)} pairs ({n} training rows, {n_te} test rows), simulated now {n_sim} in '
          f'{t_sim:.0f}s ({rate} s per 1,000 pairs, {threads} threads), wall {time.time() - t0:.0f}s', flush=True)
    tdir = os.path.join(nz.WORK, 'timing')
    os.makedirs(tdir, exist_ok=True)
    rec = {'tag': tag, 'level': level, 'n_train': n, 'n_test': n_te, 'pairs': int(len(pairs)), 'pairs_simulated': int(n_sim),
           'sim_seconds': round(t_sim, 1), 'sec_per_1000_pairs': rate, 'threads': threads,
           'host': os.uname().nodename, 'job': os.environ.get('SLURM_JOB_ID')}
    with open(os.path.join(tdir, f'{tag}_{level}_{os.environ.get("SLURM_JOB_ID", "0")}.json'), 'w') as f:
        json.dump(rec, f)


def timing(n_time=2000):
    """Seconds per 1,000 pairs at 8 qubits and the base level for several thread counts (no result is read)."""
    v1.MODEL = 'medsiglip-448'
    q = 8
    Fsub, ysub, Fte, yte, classes, src = _stored_prepare(q, 0, 400)
    F_all = np.vstack([Fsub, Fte])
    pairs, n_tri = v1.pair_list(len(Fsub), len(Fte))
    rng = np.random.default_rng(1)
    sel = pairs[rng.choice(len(pairs), n_time, replace=False)]
    XA, YB = F_all[sel[:, 0]], Fsub[sel[:, 1]]
    qc, px, py = v1.kernel_circuit(q, measure=False)
    p1, p2, ro = STORED_LEVELS['base']
    ref = None
    for threads in [8, 4, 2, 1]:
        sim = nz.make_sim(nz.gate_noise(p1, p2), threads)
        tqc = v1.transpile_once(qc, sim)
        t0 = time.time()
        pr = nz.outcome_probs(sim, tqc, px, py, XA, YB, 2000)
        el = time.time() - t0
        ref = pr if ref is None else ref
        print(f'timing q=8 base level threads={threads}: {n_time} pairs in {el:.1f}s = {1000 * el / n_time:.2f} s per 1,000 '
              f'pairs; largest difference to the 8-thread distribution {np.abs(pr - ref).max():.2e}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int)
    ap.add_argument('--rows', choices=['all', '400'], default='all')
    ap.add_argument('--levels', default='base', help='comma separated subset of half, base, double')
    ap.add_argument('--stage', choices=['all', 'chunks', 'fits'], default='all')
    ap.add_argument('--level', default=None, help='the one level of --stage chunks')
    ap.add_argument('--timing', action='store_true')
    ap.add_argument('--subset-check', action='store_true')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    ap.add_argument('--batch', type=int, default=2000)
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    print(f'task={a.task} rows={a.rows} levels={a.levels} stage={a.stage} level={a.level} threads={a.threads} '
          f'work={WORK} numpy={np.__version__} host={os.uname().nodename} pid={os.getpid()}', flush=True)
    if a.timing:
        timing()
        sys.exit(0)
    if a.task is None or not 0 <= a.task < len(nz.ENCODERS) * len(nz.QS) * len(nz.SEEDS):
        sys.exit(f'no task {a.task}')
    if a.subset_check:
        sys.exit(0 if subsample_is_subset(a.task) else 1)
    levels = [x for x in a.levels.split(',') if x]
    assert all(x in STORED_LEVELS for x in levels), levels
    nz.LEVELS = {k: v for k, v in STORED_LEVELS.items() if k in levels}      # stored order kept
    if a.rows == 'all':
        v1.prepare = prepare_all
        nz.N_SUB = None
    if a.stage == 'chunks':
        assert a.level in nz.LEVELS, a.level
        chunks_only(a.task, a.level, a.threads, a.batch)
    else:
        if a.stage == 'fits':                     # every chunk must be on disk: this stage simulates nothing
            e, qi, seed, model, q = unit(a.task)
            miss = [f'{lv}_k{k:02d}' for lv in nz.LEVELS for k in range(nz.N_CHUNKS)
                    if not os.path.exists(os.path.join(nz.WORK, 'chunks', f'{model}_q{q}_s{seed}_{lv}_k{k:02d}.npy'))]
            if miss:
                sys.exit(f'chunks missing for task {a.task}: {miss}')
        nz.run_task(a.task, a.threads, a.batch, False)
