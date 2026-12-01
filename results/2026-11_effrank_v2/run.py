#!/usr/bin/env python
"""
run.py -- results/2026-11_effrank_v2: results/2026-11_effrank/run.py (loaded from its file, same code path)
on the clean MedSigLIP-448 v2 embeddings, qml_exact.data.MODELS['medsiglip-448-v2'].  Only the encoder
folder and the output folder change.

  python run.py --q 4 --seeds 0-9 [--out .]      -> effrank_<q>.csv
  python run.py --aggregate --qs 4,6,8,11,16      -> effrank_all.csv, effrank_summary.csv
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(HERE), '2026-11_effrank')
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1 = load('effrank_v1', os.path.join(V1, 'run.py'))

MODEL = 'medsiglip-448-v2'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--aggregate', action='store_true')
    ap.add_argument('--qs', default='4,6,8,11,16')
    a = ap.parse_args()
    if a.aggregate:
        v1.aggregate(a.out, [int(x) for x in a.qs.split(',')])
        sys.exit(0)
    v1.run_q(a.q, data.parse_seeds(a.seeds), a.out, model=MODEL)
