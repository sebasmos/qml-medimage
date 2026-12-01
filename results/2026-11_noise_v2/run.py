#!/usr/bin/env python
"""
run.py -- results/2026-11_noise_v2: results/2026-11_noise/run.py (loaded from its file) with its module
constants MODEL -> 'medsiglip-448-v2' and OUT / PARTS -> this folder.  Same modes and CLI as v1
(time, kernel, assemble, aggregate, exact); q = 4 and 6, seeds 0-2, 400 training rows, 4096 shots,
depolarizing p1 = 0.001 / p2 = 0.01, readout 0.02.  Environment for time/kernel: ~/orcd/pool/envs/qml-medimage-aer.
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(HERE), '2026-11_noise')
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1 = load('noise_v1', os.path.join(V1, 'run.py'))

import warnings  # noqa: E402

v1.MODEL = 'medsiglip-448-v2'
v1.OUT = HERE
v1.PARTS = os.path.join(HERE, 'parts')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['time', 'kernel', 'assemble', 'aggregate', 'exact'])
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', choices=v1.VARIANTS)
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--n-chunks', type=int, default=1)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    ap.add_argument('--batch', type=int, default=2000)
    ap.add_argument('--device', default='CPU')
    ap.add_argument('--n-pairs', type=int, default=1000)
    ap.add_argument('--qs', default='4,6')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--out', default=os.path.join(HERE, 'smoke'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.mode == 'time':
        v1.timing(a.q, a.seed, a.n_pairs, a.threads, a.batch, a.device)
    elif a.mode == 'kernel':
        v1.run_chunk(a.q, a.seed, a.variant, a.chunk, a.n_chunks, a.threads, a.batch, a.device)
    elif a.mode == 'assemble':
        v1.assemble(a.q, a.seed, a.n_chunks)
    elif a.mode == 'exact':
        v1.exact_only(a.q, a.seed, a.out)
    else:
        v1.aggregate([int(x) for x in a.qs.split(',')], [int(x) for x in a.seeds.split(',')])
