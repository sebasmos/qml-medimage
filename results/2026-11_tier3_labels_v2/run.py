#!/usr/bin/env python
"""
run.py: results/2026-11_tier3_labels_v2. Other labels (sex_F, age_ge65, view_PA, race_nonwhite,
mortality) on clean embeddings, seeds 0 to 9, medsiglip-448 (v2 folder) and rad-dino. See RUNBOOK.md.

The computation is run_labels of results/2026-11_tier3_labels/run.py, imported and called unchanged.
This wrapper only sets the seed list and the output folder, refuses a medsiglip-448 key that does not
resolve to the v2 folder, and skips a task whose two part files already exist (requeue safe).

  python run.py --index 0..29 [--seeds 0-9] [--out parts]      (index: encoder-major, then q, then label)
  python run.py --model rad-dino --q 4 --label sex_F [--seeds 0-9] [--out parts]
Aggregation: python aggregate_labels_v2.py
"""
import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(os.path.dirname(HERE), '2026-11_tier3_labels', 'run.py')
spec = importlib.util.spec_from_file_location('tier3_labels_run', V1)
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
data = v1.data

MODEL_LIST = ['medsiglip-448', 'rad-dino']
Q_LIST = [4, 8, 16]
assert MODEL_LIST == v1.MODEL_LIST_G and Q_LIST == v1.Q_LIST_G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', type=int, choices=Q_LIST)
    ap.add_argument('--label', choices=data.LABEL_LIST)
    ap.add_argument('--index', type=int)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.index is not None:
        nl, nq = len(data.LABEL_LIST), len(Q_LIST)
        a.model = MODEL_LIST[a.index // (nq * nl)]
        a.q = Q_LIST[(a.index // nl) % nq]
        a.label = data.LABEL_LIST[a.index % nl]
    if a.model is None or a.q is None or a.label is None:
        sys.exit('need --model, --q and --label, or --index')
    root = data.resolve_model('medsiglip-448')[0]
    if 'medsiglip-448-embeddings-v2' not in root:
        sys.exit(f'medsiglip-448 resolves to {root}, not the v2 folder; refusing to run')
    seeds = data.parse_seeds(a.seeds)
    tag = f'{a.model}_q{a.q}_{a.label}'
    finals = [os.path.join(a.out, f'{tag}.csv'), os.path.join(a.out, f'{tag}_complexity.csv')]
    if all(os.path.exists(p) for p in finals):
        print(f'{tag}: both part files exist, skipping', flush=True)
        return
    import numpy, pandas, scipy, sklearn
    print(f'python {sys.version.split()[0]} numpy {numpy.__version__} scipy {scipy.__version__} '
          f'sklearn {sklearn.__version__} pandas {pandas.__version__}', flush=True)
    print(f'task {tag} seeds {seeds} medsiglip root {root}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f'.tmp_{tag}_', dir=a.out)
    try:
        v1.run_labels(a.model, a.q, a.label, seeds, tmp)
        for p in finals:
            os.replace(os.path.join(tmp, os.path.basename(p)), p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f'done {tag}', flush=True)


if __name__ == '__main__':
    main()
