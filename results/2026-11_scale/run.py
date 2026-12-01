#!/usr/bin/env python
"""
run.py -- results/2026-11_scale (experiment K, scale regime q = 20 .. full with bandwidth beta), through
qml_exact (MPS kernel, O(q) per pair).  Original: _original/scale_regime_multiseed.py, _original/aggregate_scale.py.

  python run.py --model medsiglip-448 --q 20 --seeds 0-9 --workers 8 [--betas 1,1/2,1/4,1/sqrt(q/16)] [--out parts]
  python run.py --index 0-32 --models medsiglip-448,rad-dino,vit-patch32-cls ...
  python run.py --validate --model medsiglip-448 --qs 4,6,11,16 --seeds 0    (MPS vs statevector vs saved kernels)
  python run.py --time --model medsiglip-448 --q 128 --seeds 0
  python run.py --aggregate                                                   (_original/aggregate_scale.py)
Kernels are used RAW in every SVM; trace-normalised copies only for g and s_K.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, svm  # noqa: E402

Q_LIST = [20, 24, 28, 32, 48, 64, 96, 128, 256, 512, 'full']
MODEL_LIST = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
LAMBDA_REL = 1e-2


def run(model, q, seeds, out_dir, workers, betas=kernels.BETAS):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
        D = X.shape[1]
        del X
        N, n = F_tr.shape
        lam = LAMBDA_REL * N
        y_pm = (2 * y_tr - 1).astype(np.float64)

        # classical kernels on the beta = 1 features
        K_lin_tr, K_lin_te = F_tr @ F_tr.T, F_te @ F_tr.T
        gamma = 1.0 / (n * F_tr.var())
        K_rbf_tr, K_rbf_te = rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma)
        cls = {}
        for name, Ktr, Kte in [('lin', K_lin_tr, K_lin_te), ('rbf', K_rbf_tr, K_rbf_te)]:
            cls.update({f'{name}_bal_{k}': v for k, v in svm.fit_eval_raw(Ktr, y_tr, Kte, y_te, 'balanced').items()})
        eig_c = {name: geometry.eigh_trace_normalised(K) for name, K in [('lin', K_lin_tr), ('rbf', K_rbf_tr)]}
        s_c = {name: geometry.model_complexity(w, V, y_pm, lam)[0] for name, (w, V) in eig_c.items()}
        er_c = {name: geometry.eff_rank(K) for name, K in [('lin', K_lin_tr), ('rbf', K_rbf_tr)]}
        t_c = time.time() - t0

        for bname in betas:
            tb = time.time()
            beta = kernels.beta_value(bname, n)
            Kq_raw = kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)
            Kq_tr = np.round(Kq_raw, 8)
            np.fill_diagonal(Kq_tr, 1.0)
            Kq_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)
            t_k = time.time() - tb
            row = {'model': model, 'q_label': str(q), 'q': n, 'embedding_dim': D, 'seed': seed,
                   'beta_name': bname, 'beta': beta, 'N_train': N, 'N_test': len(y_te),
                   'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()), 'gamma_scale': gamma,
                   'lambda': lam}
            row.update(geometry.concentration_full(Kq_tr, Kq_raw))
            del Kq_raw
            row.update({f'qsvm_bal_{k}': v for k, v in svm.fit_eval_raw(Kq_tr, y_tr, Kq_te, y_te, 'balanced').items()})
            row.update({f'qsvm_unbal_{k}': v for k, v in svm.fit_eval_raw(Kq_tr, y_tr, Kq_te, y_te, None).items()})
            row.update(cls)
            wQ, VQ = geometry.eigh_trace_normalised(Kq_tr)
            row['s_Q'] = geometry.model_complexity(wQ, VQ, y_pm, lam)[0]
            for cname, (wC, VC) in eig_c.items():
                row[f'g_{cname}_to_Q'] = geometry.geometric_difference(wC, VC, wQ, VQ, lam)
                row[f'g_Q_to_{cname}'] = geometry.geometric_difference(wQ, VQ, wC, VC, lam)
                row[f's_{cname}'] = s_c[cname]
                row[f'eff_rank_{cname}'] = er_c[cname]
            row['t_kernel_s'] = t_k
            row['t_total_s'] = time.time() - tb
            rows.append(row)
            print(f'{model} q={q}({n}) seed={seed} beta={bname}={beta:.4f} N={N} '
                  f'offmean={row["offdiag_mean"]:.4f} fr<1e-3={row["frac_below_1e-3"]:.3f} ER={row["eff_rank"]:.1f} '
                  f'F1 qbal={row["qsvm_bal_test_f1"]:.3f} (tr {row["qsvm_bal_train_f1"]:.3f}) '
                  f'qunb={row["qsvm_unbal_test_f1"]:.3f} lin={cls["lin_bal_test_f1"]:.3f} rbf={cls["rbf_bal_test_f1"]:.3f} '
                  f'g(rbf->Q)={row["g_rbf_to_Q"]:.3f} sQ/sRBF={row["s_Q"]:.1f}/{row["s_rbf"]:.1f} '
                  f'[kernels {t_k:.0f}s, beta {time.time() - tb:.0f}s]', flush=True)
        print(f'  seed {seed} done in {time.time() - t0:.0f}s (classical {t_c:.0f}s) file={fname} classes={classes}',
              flush=True)
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{model}_q{q}.csv'), index=False)   # checkpoint
    print(f'wrote {model}_q{q}.csv ({len(rows)} rows) to {out_dir}', flush=True)


def validate(model, qs, seed, max_rows_sv, workers):
    """MPS kernel vs exact statevector (unrounded) and vs saved cuTensorNet kernels."""
    for q in qs:
        X, y, _, _ = data.load_xy_model(model, seed)
        F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
        t0 = time.time()
        Kq_tr = kernels.mps_kernel(F_tr, F_tr, workers=workers, round8=False)
        Kq_te = kernels.mps_kernel(F_te, F_tr, workers=workers, round8=False)
        t_mps = time.time() - t0
        r = min(F_tr.shape[0], max_rows_sv)
        t0 = time.time()
        psi_tr = kernels.statevectors_chunked(F_tr[:r])
        psi_te = kernels.statevectors_chunked(F_te)
        K_sv_tr = kernels.gram_abs2(psi_tr, psi_tr)
        K_sv_te = kernels.gram_abs2(psi_te, psi_tr)
        t_sv = time.time() - t0
        d_tr = np.abs(K_sv_tr - Kq_tr[:r, :r]).max()
        d_te = np.abs(K_sv_te - Kq_te[:, :r]).max()
        Kr_tr = np.round(Kq_tr, 8); np.fill_diagonal(Kr_tr, 1.0)
        Kr_te = np.round(Kq_te, 8)
        print(f'VALIDATE {model} q={q} seed={seed}: vs statevector (unrounded, {r} train rows) '
              f'max|dK| train={d_tr:.2e} test={d_te:.2e} [mps {t_mps:.1f}s, sv {t_sv:.1f}s] | '
              f'{kernels.validate_vs_saved(model, q, seed, Kr_tr, Kr_te)}', flush=True)


def timing(model, q, seed, workers):
    X, y, _, _ = data.load_xy_model(model, seed)
    F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
    t0 = time.time()
    K = kernels.mps_kernel(F_tr, F_tr, workers=workers, round8=False)
    print(f'TIMING {model} q={q} n={F_tr.shape[1]} N={F_tr.shape[0]} workers={workers}: '
          f'train Gram {time.time() - t0:.1f}s; offdiag mean (unrounded) {K[~np.eye(len(K), dtype=bool)].mean():.3e}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', help="int or 'full'")
    ap.add_argument('--index', type=int, help='SLURM array index -> (model, q), model-major over --models')
    ap.add_argument('--models', default='medsiglip-448,rad-dino')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--betas', default=','.join(kernels.BETAS))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--qs', default='4,6,11,16')
    ap.add_argument('--max_rows_sv', type=int, default=100000)
    ap.add_argument('--time', action='store_true')
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        spec = importlib.util.spec_from_file_location('aggregate_scale', os.path.join(HERE, '_original', 'aggregate_scale.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.OUT = HERE
        mod.main()
        sys.exit(0)
    seeds = data.parse_seeds(a.seeds)
    if a.validate:
        validate(a.model or 'medsiglip-448', [int(x) for x in a.qs.split(',')], seeds[0], a.max_rows_sv, a.workers)
        sys.exit(0)
    if a.index is not None:
        models = a.models.split(',')
        a.model = models[a.index // len(Q_LIST)]
        a.q = Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --model and --q, or --index')
    q = a.q if a.q == 'full' else int(a.q)
    if a.time:
        timing(a.model, q, seeds[0], a.workers)
        sys.exit(0)
    run(a.model, q, seeds, a.out, a.workers, a.betas.split(','))
