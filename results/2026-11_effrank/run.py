#!/usr/bin/env python
"""
run.py -- results/2026-11_effrank: Shannon effective rank of the train Gram (quantum / linear / RBF),
MedSigLIP-448, through qml_exact.  The script that produced the stored CSVs is _original/effrank_multiseed.py.

  python run.py --q 4 --seeds 0-9 [--out .]      -> effrank_<q>.csv
  python run.py --aggregate --qs 4,6,8,11,16      -> effrank_all.csv, effrank_summary.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels  # noqa: E402

MODEL = 'medsiglip-448'


def run_q(q, seeds, out_dir, model=MODEL):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Xf, _, _, _ = data.split_and_prepare(X, y, q, seed)
        n_train = Xf.shape[0]
        K_q = kernels.quantum_kernel(Xf)
        K_lin = Xf @ Xf.T
        gamma_scale = 1.0 / (Xf.shape[1] * Xf.var())
        K_rbf = rbf_kernel(Xf, gamma=gamma_scale)
        note = kernels.validate_vs_saved(model, q, seed, K_q, None).split(';')[0] if model == MODEL else ''
        for kern, K in [('quantum', K_q), ('linear', K_lin), ('rbf_scale', K_rbf)]:
            rows.append({'model': model, 'q': q, 'seed': seed, 'kernel': kern,
                         'eff_rank': geometry.eff_rank(K), 'n_train': n_train,
                         'gamma_scale': gamma_scale if kern == 'rbf_scale' else '',
                         'note': note if kern == 'quantum' else ''})
        print(f'q={q} seed={seed} n_train={n_train} X={Xf.shape} '
              f'ER quantum={rows[-3]["eff_rank"]:.2f} linear={rows[-2]["eff_rank"]:.2f} rbf={rows[-1]["eff_rank"]:.2f} '
              f'{note} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f'effrank_{q}.csv'), index=False)
    return df


def aggregate(out_dir, qs):
    parts = [pd.read_csv(os.path.join(out_dir, f'effrank_{q}.csv')) for q in qs
             if os.path.exists(os.path.join(out_dir, f'effrank_{q}.csv'))]
    df = pd.concat(parts, ignore_index=True)
    df[['model', 'q', 'seed', 'kernel', 'eff_rank', 'n_train']].to_csv(
        os.path.join(out_dir, 'effrank_all.csv'), index=False)
    summ = (df.groupby(['model', 'q', 'kernel'])['eff_rank']
            .agg(n_seeds='count', mean='mean', sd='std', min='min', max='max').reset_index())
    seed0 = df[df.seed == 0].set_index(['model', 'q', 'kernel'])['eff_rank']
    summ['seed0'] = [seed0.get(tuple(r), np.nan) for r in summ[['model', 'q', 'kernel']].itertuples(index=False)]
    summ.to_csv(os.path.join(out_dir, 'effrank_summary.csv'), index=False)
    print(summ.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--aggregate', action='store_true')
    ap.add_argument('--qs', default='4,6,8,11,16')
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.out, [int(x) for x in a.qs.split(',')])
        sys.exit(0)
    run_q(a.q, data.parse_seeds(a.seeds), a.out)
