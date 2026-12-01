#!/usr/bin/env python
"""time_mps.py -- reference timing of the exact MPS kernel against the cuTensorNet timings (aggregates only).
Same protocol as crosscheck_mps.py (8 worker processes on one node, 500 x 500 train block plus the test block), run on its own with one
warm-up and 3 timed repeats per task, intended for an exclusive node (see time_mps.sbatch).  Writes timing_reference.csv (median, min, max).
Usage: python time_mps.py [--workers 8] [--repeats 3]"""
import argparse
import glob
import os
import platform
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(GPU))
sys.path.insert(0, GPU); sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import scale_gpu as sg  # noqa: E402
from qml_exact.kernels import mps_kernel  # noqa: E402
import crosscheck_mps as cm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--repeats', type=int, default=3)
    a = ap.parse_args()
    done = sorted(glob.glob(os.path.join(GPU, 'kernels/*/seed*/q*_beta*/done.json')))
    print(f'{len(done)} finished tasks, node {platform.node()}, {a.workers} workers, {a.repeats} repeats (+1 warm-up)', flush=True)
    rows, feats = [], {}
    for dj in done:
        tdir = os.path.dirname(dj)
        model = tdir.split('/')[-3]; seed = int(tdir.split('/')[-2][4:])
        qb = tdir.split('/')[-1]; q = int(qb.split('_beta')[0][1:]); beta = qb.split('_beta')[1].replace('over', '/')
        if (model, seed, q) not in feats:
            feats.clear(); feats[(model, seed, q)] = sg.prepare(model, seed, q)
        F_tr, F_te, y_tr, y_te, sub, _ = feats[(model, seed, q)]
        b = sg.BETAS[beta]; A_tr, A_te = F_tr * b, F_te * b
        secs = []
        for rep in range(a.repeats + 1):                      # repeat 0 = warm-up, not recorded
            t0 = time.time()
            cm.gram_from_upper(mps_kernel(A_tr, A_tr, row_chunk=32, workers=a.workers))
            mps_kernel(A_te, A_tr, row_chunk=32, workers=a.workers)
            if rep > 0:
                secs.append(time.time() - t0)
        n_tr, n_te = A_tr.shape[0], A_te.shape[0]
        n_gpu = n_tr * (n_tr - 1) // 2 + n_te * n_tr           # pairs the GPU run needs
        ms_g, gpus, _ = cm.gpu_timing(tdir)
        sec = float(np.median(secs))
        rows.append(dict(encoder=model, seed=seed, q=q, beta=beta, gpu=gpus, cutn_ms_per_pair=ms_g, mps_seconds_median=sec,
                         mps_seconds_min=min(secs), mps_seconds_max=max(secs), repeats=a.repeats, workers=a.workers, node=platform.node(),
                         mps_ms_per_pair_needed=1e3 * sec / n_gpu, speedup=ms_g / (1e3 * sec / n_gpu)))
        print(f'{model} s{seed} q{q} b{beta}: mps {sec:.2f}s (min {min(secs):.2f}, max {max(secs):.2f}) cutn {ms_g:.1f} ms/pair speedup {rows[-1]["speedup"]:.0f}', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(HERE, 'timing_reference.csv'), index=False)
    print(f'{len(rows)} tasks timed', flush=True)


if __name__ == '__main__':
    main()
