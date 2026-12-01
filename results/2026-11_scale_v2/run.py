#!/usr/bin/env python
"""
run.py -- results/2026-11_scale_v2: results/2026-11_scale/run.py (loaded from its file; MPS kernel, raw kernels
in the SVMs) with MedSigLIP-448 replaced by the clean v2 embeddings (medsiglip-448-v2); rad-dino unchanged.
Reduced grid vs v1 to save time: q in {20, 32, 64, 128, 256, 512, full}, beta in {1, 1/4, 1/sqrt(q/16)},
seeds 0-2 (v1: 11 q, 4 betas, seeds 0-9, three encoders).

  python run.py --model medsiglip-448-v2 --q 20 --seeds 0-2 --workers 8 [--out parts]   (or --index 0-13)
  python run.py --aggregate            (v1 _original/aggregate_scale.py pointed at this folder)
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(HERE), '2026-11_scale')
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1 = load('scale_v1', os.path.join(V1, 'run.py'))

MODEL_LIST = ['medsiglip-448-v2', 'rad-dino']
Q_LIST = [20, 32, 64, 128, 256, 512, 'full']
BETAS = ['1', '1/4', '1/sqrt(q/16)']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', help="int or 'full'")
    ap.add_argument('--index', type=int, help='SLURM array index 0-13 -> (model, q), model-major')
    ap.add_argument('--seeds', default='0-2')
    ap.add_argument('--betas', default=','.join(BETAS))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        mod = load('aggregate_scale', os.path.join(V1, '_original', 'aggregate_scale.py'))
        mod.OUT = HERE
        mod.main()
        sys.exit(0)
    if a.index is not None:
        a.model = MODEL_LIST[a.index // len(Q_LIST)]
        a.q = Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --model and --q, or --index')
    q = a.q if a.q == 'full' else int(a.q)
    v1.run(a.model, q, data.parse_seeds(a.seeds), a.out, a.workers, a.betas.split(','))
