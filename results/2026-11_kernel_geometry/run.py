#!/usr/bin/env python
"""
run.py -- results/2026-11_kernel_geometry (D geometric difference / model complexity, E learning curves,
F kernel-target alignment), through qml_exact.  Original: _original/kernel_geometry_multiseed.py,
_original/aggregate_geometry.py.

  python run.py --model medsiglip-448 --q 4 --seeds 0-9 [--out parts]      (or --index 0-32)
  python run.py --aggregate                                                 (_original/aggregate_geometry.py)
Writes <model>_q<q>_{geometric_difference,model_complexity,learning_curves,alignment,label_variance_topk}.csv
with the original columns.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, svm  # noqa: E402

MODEL_LIST = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
Q_LIST = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
KERNELS = ['quantum', 'linear', 'rbf_scale']
CLASSICAL = ['linear', 'rbf_scale']


def run(model, q, seeds, out_dir):
    gd_rows, mc_rows, lc_rows, al_rows, vk_rows = [], [], [], [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
        del X
        N = len(y_tr)
        y_pm = (2 * y_tr - 1).astype(np.float64)              # Private (class 1) = +1
        kern, gamma = kernels.all_kernels(F_tr, F_te)
        note = kernels.validate_vs_saved(model, q, seed, *kern['quantum'])
        t_k = time.time() - t0

        # ---- D: trace-normalised kernels, eigendecompositions
        eig = {k: geometry.eigh_trace_normalised(kern[k][0]) for k in KERNELS}
        for lr in geometry.LAMBDA_REL:
            lam = lr * N
            for c in CLASSICAL:
                g = geometry.geometric_differences_both(eig, c, lam)
                for direction in ['C->Q', 'Q->C']:
                    gd_rows.append({'model': model, 'q': q, 'seed': seed, 'lambda_rel': lr, 'lambda': lam,
                                    'direction': direction, 'classical_kernel': c, 'g': g[direction], 'N': N,
                                    'sqrtN': float(np.sqrt(N))})
            for k in KERNELS:
                s_K, s_simple = geometry.model_complexity(*eig[k], y_pm, lam)
                mc_rows.append({'model': model, 'q': q, 'seed': seed, 'lambda_rel': lr, 'lambda': lam,
                                'kernel': k, 's_K': s_K, 's_simple': s_simple, 'N': N})
        del eig
        t_d = time.time() - t0 - t_k

        # ---- F
        for k in KERNELS:
            kta, v_k = geometry.kta_and_label_variance(kern[k][0], y_pm)
            al_rows.append({'model': model, 'q': q, 'seed': seed, 'kernel': k, 'kta': kta, 'N': N})
            for i, v in enumerate(v_k, start=1):
                vk_rows.append({'model': model, 'q': q, 'seed': seed, 'kernel': k, 'k': i, 'v_k': float(v)})
        t_f = time.time() - t0 - t_k - t_d

        # ---- E
        lc_rows += svm.learning_curves(kern, y_tr, y_te, model, q, seed)
        t_e = time.time() - t0 - t_k - t_d - t_f

        g01 = {r['classical_kernel']: r['g'] for r in gd_rows
               if r['seed'] == seed and r['lambda_rel'] == 1e-2 and r['direction'] == 'C->Q'}
        kta_s = {r['kernel']: r['kta'] for r in al_rows if r['seed'] == seed}
        print(f'{model} q={q} seed={seed} file={fname} classes={classes} N={N} n_test={len(y_te)} '
              f'pos_train={int(y_tr.sum())} gamma={gamma:.4g} '
              f'g(lin->Q)={g01["linear"]:.3f} g(rbf->Q)={g01["rbf_scale"]:.3f} '
              f'KTA q/lin/rbf={kta_s["quantum"]:.4f}/{kta_s["linear"]:.4f}/{kta_s["rbf_scale"]:.4f} '
              f'{note} [kernels {t_k:.0f}s, D {t_d:.0f}s, F {t_f:.0f}s, E {t_e:.0f}s]', flush=True)
        del kern

    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_q{q}'
    pd.DataFrame(gd_rows).to_csv(os.path.join(out_dir, f'{tag}_geometric_difference.csv'), index=False)
    pd.DataFrame(mc_rows).to_csv(os.path.join(out_dir, f'{tag}_model_complexity.csv'), index=False)
    pd.DataFrame(lc_rows).to_csv(os.path.join(out_dir, f'{tag}_learning_curves.csv'), index=False)
    pd.DataFrame(al_rows).to_csv(os.path.join(out_dir, f'{tag}_alignment.csv'), index=False)
    pd.DataFrame(vk_rows).to_csv(os.path.join(out_dir, f'{tag}_label_variance_topk.csv'), index=False)
    print(f'wrote {tag}_*.csv to {out_dir}', flush=True)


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
        spec = importlib.util.spec_from_file_location('aggregate_geometry', os.path.join(HERE, '_original', 'aggregate_geometry.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.OUT, mod.PARTS = HERE, os.path.join(HERE, 'parts')
        mod.main()
        sys.exit(0)
    if a.index is not None:
        a.model = MODEL_LIST[a.index // len(Q_LIST)]
        a.q = Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --model and --q, or --index')
    run(a.model, a.q, data.parse_seeds(a.seeds), a.out)
