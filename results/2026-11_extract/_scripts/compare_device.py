#!/usr/bin/env python
"""Device check of the ViT-B/16 embeddings (README.md, section 'Device check'): compares the CPU-extracted copies of seeds 1 to 3 with the GPU-extracted originals.
(1) embeddings: relative difference per image (median, largest) for the CLS and mean-patch files; (2) screen: the quantum-minus-RBF F1 contrast per (variant, q, seed) from the copies against the original.
Pre-registered reading: the device does not matter if the contrast differs by at most 0.01 in every one of the 18 cells and by at most 0.003 on average (mean absolute difference).
Usage: python compare_device.py --results . --w ~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='.')
ap.add_argument('--w', default=os.path.expanduser('~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders'))
a = ap.parse_args()
ROOT = '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-in21k-embeddings/20-seeds'
CHK = f'{a.w}/embeddings_device_check/vit-base-patch16-224-in21k-embeddings/20-seeds'
L = ['# Device check of the ViT-B/16 embeddings: CPU re-extraction of seeds 1 to 3 against the GPU originals', '']
rows = []
for seed in (1, 2, 3):
    for var in ('cls', 'mean'):
        fo = sorted(glob.glob(f'{ROOT}/seed_{seed}/*{var}_embedding.parquet'))
        fn = sorted(glob.glob(f'{CHK}/seed_{seed}/*{var}_embedding.parquet'))
        if not (fo and fn):
            continue
        o, n = pd.read_parquet(fo[0]), pd.read_parquet(fn[0])
        A, B = np.vstack(o['embedding'].values).astype(float), np.vstack(n['embedding'].values).astype(float)      # the embedding is one array-valued column of 768 numbers per image
        rel = np.linalg.norm(A - B, axis=1) / np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        rows.append(dict(seed=seed, variant=var, n_rows=len(o), same_rows=bool(len(o) == len(n)), n_embedding_columns=A.shape[1], rel_median=float(np.median(rel)), rel_max=float(rel.max())))
E = pd.DataFrame(rows)
L += ['## Embeddings (relative L2 difference per image, CPU copy against GPU original)', '', '| seed | variant | rows | embedding columns | median | largest |', '|---|---|---|---|---|---|']
for r in E.itertuples():
    L.append(f'| {r.seed} | {r.variant} | {r.n_rows} | {r.n_embedding_columns} | {r.rel_median:.2e} | {r.rel_max:.2e} |')
cells = []
for var in ('cls', 'mean'):
    orig = pd.read_csv(f'{a.results}/vit16-in21k-{var}/screen.csv')
    for q in (4, 8, 16):
        fs = f'{a.w}/screen_device_check/vit16-in21k-{var}/screen_q{q}.csv'
        if not os.path.exists(fs):
            continue
        new = pd.read_csv(fs)
        for seed in (1, 2, 3):
            o = orig[(orig.q == q) & (orig.seed == seed)]
            n = new[(new.q == q) & (new.seed == seed)]
            if len(o) and len(n):
                co, cn = float(o.f1_qsvm.iloc[0] - o.f1_rbf.iloc[0]), float(n.f1_qsvm.iloc[0] - n.f1_rbf.iloc[0])
                cells.append(dict(variant=var, q=q, seed=seed, contrast_gpu=co, contrast_cpu=cn, abs_diff=abs(co - cn), f1_qsvm_diff=float(n.f1_qsvm.iloc[0] - o.f1_qsvm.iloc[0])))
C = pd.DataFrame(cells)
C.to_csv(f'{a.results}/device_check_cells.csv', index=False)
if len(C):
    ok = (C.abs_diff.max() <= 0.01) and (C.abs_diff.mean() <= 0.003) and len(C) == 18
    L += ['', f'## Screen: quantum-minus-RBF F1 contrast, CPU copy against GPU original ({len(C)} cells)', '',
          f'Largest absolute difference {C.abs_diff.max():.4f}, mean absolute difference {C.abs_diff.mean():.4f}; largest difference of the quantum-kernel F1 itself {C.f1_qsvm_diff.abs().max():.4f}.', '',
          f"**Reading (pre-registered): the extraction device {'does not matter' if ok else 'matters (or the check is incomplete)'} for the screen** (rule: at most 0.01 in every one of the 18 cells and at most 0.003 on average; cells present: {len(C)}).", '']
txt = '\n'.join(L) + '\n'
assert chr(0x2014) not in txt
open(f'{a.results}/device_check.md', 'w', encoding='utf-8').write(txt)
print(txt)
