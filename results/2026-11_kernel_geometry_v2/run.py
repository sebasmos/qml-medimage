#!/usr/bin/env python
"""
run.py -- results/2026-11_kernel_geometry_v2: results/2026-11_kernel_geometry/run.py (loaded from its file)
with MedSigLIP-448 replaced by the clean v2 embeddings (medsiglip-448-v2); rad-dino and vit-patch32-cls
unchanged (their rerun doubles as a reproducibility check of v1).  D, E, F exactly as in v1.

  python run.py --model medsiglip-448-v2 --q 4 --seeds 0-9 [--out parts]   (or --index 0-32)
  python run.py --aggregate            (v1 _original/aggregate_geometry.py pointed at this folder)
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(HERE), '2026-11_kernel_geometry')
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1 = load('kgeom_v1', os.path.join(V1, 'run.py'))

MODEL_LIST = ['medsiglip-448-v2', 'rad-dino', 'vit-patch32-cls']
Q_LIST = v1.Q_LIST

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--index', type=int, help='SLURM array index 0-32 -> (model, q), model-major')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        mod = load('aggregate_geometry', os.path.join(V1, '_original', 'aggregate_geometry.py'))
        mod.OUT, mod.PARTS, mod.MODELS = HERE, os.path.join(HERE, 'parts'), MODEL_LIST
        mod.main()
        sys.exit(0)
    if a.index is not None:
        a.model = MODEL_LIST[a.index // len(Q_LIST)]
        a.q = Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --model and --q, or --index')
    v1.run(a.model, a.q, data.parse_seeds(a.seeds), a.out)
