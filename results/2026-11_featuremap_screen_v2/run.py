#!/usr/bin/env python
"""
run.py -- results/2026-11_featuremap_screen_v2: results/2026-11_featuremap_screen/run.py (loaded from its
file) with MedSigLIP-448 replaced by the clean v2 embeddings (medsiglip-448-v2); rad-dino unchanged.
12 maps x q in {4, 6, 8, 11, 16} x seeds 0-2, synthetic-label check included, as in v1.

  python run.py --model medsiglip-448-v2 --variant bsp_b1 --q 4 --seeds 0-2 [--out parts]   (or --index 0-119)
  python run.py --aggregate            (v1 _original/aggregate_screen.py pointed at this folder)
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(HERE), '2026-11_featuremap_screen')
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1 = load('fmap_v1', os.path.join(V1, 'run.py'))

MODEL_LIST = ['medsiglip-448-v2', 'rad-dino']
Q_LIST, VARIANTS, VARIANT_NAMES = v1.Q_LIST, v1.VARIANTS, v1.VARIANT_NAMES

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--variant', choices=VARIANT_NAMES)
    ap.add_argument('--q', type=int)
    ap.add_argument('--index', type=int, help='SLURM array index: model-major, then variant, then q; 60 per model')
    ap.add_argument('--seeds', default='0-2')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        mod = load('aggregate_screen', os.path.join(V1, '_original', 'aggregate_screen.py'))
        mod.HERE, mod.PARTS = HERE, os.path.join(HERE, 'parts')
        mod.main()
        sys.exit(0)
    if a.index is not None:
        per_model = len(VARIANTS) * len(Q_LIST)
        a.model = MODEL_LIST[a.index // per_model]
        rem = a.index % per_model
        a.variant = VARIANT_NAMES[rem // len(Q_LIST)]
        a.q = Q_LIST[rem % len(Q_LIST)]
    if a.model is None or a.variant is None or a.q is None:
        sys.exit('need --model, --variant and --q, or --index')
    v1.run(a.model, a.variant, a.q, data.parse_seeds(a.seeds), a.out)
