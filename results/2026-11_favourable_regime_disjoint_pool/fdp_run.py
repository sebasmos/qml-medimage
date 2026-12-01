#!/usr/bin/env python
"""fdp_run.py: Tier 2a engineered-label lead (bsp_r2 and bsp_b1) on 18 patient-disjoint pool subsets.

Design and fixed rules: RUNBOOK.md of this folder (committed before any Slurm job).
Imports stored scripts directly without editing them:
  - results/2026-11_bands_disjoint_pool/dp_run.py (exact 18 disjoint subsets, SHUFFLE_SEED = 20261125)
  - results/2026-11_favourable_regime/fv_run.py (run_seed, engineered labels, original comparator grids)

Outputs: one atomic aggregate CSV per (prep, model, variant, q, subset) under parts/ (or smoke/ when --smoke).
Zero patient IDs, row indices, embeddings, labels, kernels, or per-row predictions are written or printed.
Completed units are skipped so requeued tasks resume cleanly.
"""
import argparse
import gc
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
sys.path.insert(0, REPO)

VARIANTS = ['bsp_r2', 'bsp_b1']
PREPS = ['train_only', 'transductive']
MODEL_TO_DP = {'medsiglip-448': 'medsiglip-v2', 'rad-dino': 'rad-dino'}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Preserve BLAS thread environment variables when importing dp_run.py (which sets them to '1' at import time).
_SAVED_ENV = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
dp = _load_module('dp_run_ref', os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'dp_run.py'))
for _k, _v in _SAVED_ENV.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v

fv = _load_module('fv_run_original', os.path.join(RESULTS, '2026-11_favourable_regime', 'fv_run.py'))
_ORIG_LOAD_XY_MODEL = fv.data.load_xy_model

POOL_DIR = os.environ.get('FDP_POOL_DIR', dp.POOL_DIR)
SUBSETS = dp.make_subsets(dp.N_POOL)
_POOL_CACHE = {}
_RANGE = {}


def load_pool_cached(model):
    dp_key = MODEL_TO_DP[model]
    if dp_key not in _POOL_CACHE:
        path = os.path.join(POOL_DIR, dp.POOL_FILES[dp_key])
        p = np.load(path)
        X = p['X'].astype(np.float64)
        y = p['y'].astype(np.int64)
        assert len(X) == dp.N_POOL and len(y) == dp.N_POOL, (model, X.shape, y.shape)
        _POOL_CACHE[dp_key] = (X, y)
    return _POOL_CACHE[dp_key]


def load_xy_disjoint(model, subset_id):
    X_pool, y_pool = load_pool_cached(model)
    k = int(subset_id)
    assert 0 <= k < dp.K_SUBSETS, f'subset_id out of range: {k}'
    idx = SUBSETS[k]
    return X_pool[idx], y_pool[idx], ['Medicaid_Medicare', 'Private'], f'disjoint_pool_k{k:02d}'


def make_prepare_features(prep):
    assert prep in PREPS, prep
    fix_leakage = (prep == 'train_only')

    def _prepare(q, X_tr, X_te):
        F_tr, F_te = fv.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=fix_leakage, pi_angles=False)
        F_tr = np.asarray(F_tr, dtype=np.float64)
        F_te = np.asarray(F_te, dtype=np.float64)
        _RANGE['test_rows_outside_range'] = int((np.abs(F_te) > 1.0 + 1e-12).any(axis=1).sum())
        _RANGE['max_abs_test_angle'] = float(np.abs(F_te).max())
        _RANGE['max_abs_train_angle'] = float(np.abs(F_tr).max())
        return F_tr, F_te

    return _prepare


def check_partition_and_compare():
    orig_pool_dir = dp.POOL_DIR
    try:
        dp.POOL_DIR = POOL_DIR
        out_json = os.path.join(HERE, 'step0_partition_check.json')
        res = dp.check_partition(out_json=out_json)
    finally:
        dp.POOL_DIR = orig_pool_dir
    ref_path = os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'step0_partition_check.json')
    with open(ref_path) as f:
        ref = json.load(f)
    assert res == ref, f'partition check mismatch vs bands_disjoint_pool: {res} != {ref}'
    print('partition equality vs 2026-11_bands_disjoint_pool/step0_partition_check.json: EXACT MATCH', flush=True)
    return res


def verify_stored_code_path():
    """Verify exact feature-prep equality vs dp_run.py and exact kernel/geometry/label equality vs stored fto parts."""
    from sklearn.metrics.pairwise import rbf_kernel

    # 1. Disjoint subset 0 feature-prep equality vs dp_run.py (train_only)
    X_sub, y_sub, _, _ = load_xy_disjoint('rad-dino', 0)
    X_tr, _, _, _, X_te, _ = fv.data.split_like_qsvm(X_sub, y_sub, 0)
    F_tr_new, F_te_new = make_prepare_features('train_only')(4, X_tr, X_te)
    F_tr_dp, F_te_dp = dp.TQ.prepare(4, X_tr, X_te, 'train_only')
    diff_tr = float(np.max(np.abs(F_tr_new - F_tr_dp)))
    diff_te = float(np.max(np.abs(F_te_new - F_te_dp)))
    assert diff_tr == 0.0 and diff_te == 0.0, (diff_tr, diff_te)
    print(f'code-path check 1 (vs dp_run train_only features, k=0, q=4): max_abs_diff_tr={diff_tr:.1e} te={diff_te:.1e} PASS', flush=True)

    # 2. Stored seed 0 kernel/geometry/label equality vs 2026-11_favourable_regime_train_only/parts/rad-dino_bsp_r2_q4_s0.csv
    fto_part = os.path.join(RESULTS, '2026-11_favourable_regime_train_only', 'parts', 'rad-dino_bsp_r2_q4_s0.csv')
    ref = pd.read_csv(fto_part)
    ref_h = ref[ref.label == 'huang'].iloc[0]
    try:
        fv.data.load_xy_model = _ORIG_LOAD_XY_MODEL
        Xs, ys, _, _ = fv.data.load_xy_model('rad-dino', 0)
        Xtr, _, _, _, Xte, _ = fv.data.split_like_qsvm(Xs, ys, 0)
        _RANGE.clear()
        Ftr, Fte = make_prepare_features('train_only')(4, Xtr, Xte)
        N = len(Ftr)
        Fu = np.vstack([Ftr, Fte])
        Kq_u, _, _ = fv.kernels.featuremap_kernels(fv.kernels.variant_by_name('bsp_r2'), Fu, Fu[:1])
        gamma = fv.kernels.gamma_scale(Ftr)
        Kr_u = rbf_kernel(Fu, gamma=gamma)
        eig_q = fv.geometry.eigh_trace_normalised(Kq_u[:N, :N])
        eig_r = fv.geometry.eigh_trace_normalised(Kr_u[:N, :N])
        g_rq = fv.geometry.geometric_difference(*eig_r, *eig_q, fv.LAMBDA_MAIN * N)
        syn = fv.geometry.synthetic_labels(Kq_u, Kr_u, fv.LAMBDA_MAIN)
        y01 = fv.canonical(syn['huang'])
        checks = {
            'n_train': abs(N - int(ref_h['n_train'])),
            'n_test': abs(len(Fte) - int(ref_h['n_test'])),
            'pos_frac_train': abs(float(y01[:N].mean()) - float(ref_h['pos_frac_train'])),
            'pos_frac_test': abs(float(y01[N:].mean()) - float(ref_h['pos_frac_test'])),
            'g_rbf_to_q': abs(float(g_rq) - float(ref_h['g_rbf_to_q'])),
            'g_centred_rbf_to_q_union': abs(float(syn['g_centred_rbf_to_q']) - float(ref_h['g_centred_rbf_to_q_union'])),
            'test_rows_outside_range': abs(int(_RANGE['test_rows_outside_range']) - int(ref_h['test_rows_outside_range'])),
            'max_abs_test_angle': abs(float(_RANGE['max_abs_test_angle']) - float(ref_h['max_abs_test_angle'])),
        }
        exact_keys = ('n_train', 'n_test', 'pos_frac_train', 'pos_frac_test', 'test_rows_outside_range')
        f32_keys = ('g_rbf_to_q', 'g_centred_rbf_to_q_union', 'max_abs_test_angle')
        worst_exact = max(checks[k] for k in exact_keys)
        worst_f32 = max(checks[k] for k in f32_keys)
        assert worst_exact < 1e-12 and worst_f32 < 1e-6, checks
        print(f'code-path check 2 (vs stored fto rad-dino bsp_r2 q=4 s=0): exact_diff={worst_exact:.2e} f32_svd_diff={worst_f32:.2e} PASS', flush=True)
    finally:
        fv.data.load_xy_model = load_xy_disjoint


def run_one(prep, model, variant, q, subset, n_jobs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f't2a_{prep}_{fv.MODEL_LABEL[model]}_{variant}_q{int(q)}_k{int(subset):02d}.csv')
    if os.path.exists(dest):
        print(f'skip (done): {os.path.basename(dest)}', flush=True)
        return
    fv.data.load_xy_model = load_xy_disjoint
    fv.data.prepare_features = make_prepare_features(prep)
    _RANGE.clear()
    rows = fv.run_seed(model, variant, int(q), int(subset), int(n_jobs))
    host = os.uname().nodename
    for r in rows:
        r['prep'] = prep
        r['subset'] = int(subset)
        r['shuffle_seed'] = int(dp.SHUFFLE_SEED)
        r['host'] = host
        r.update(_RANGE)
    tmp = dest + f'.tmp{os.getpid()}'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    gc.collect()


def run_task(task_id, n_jobs, out_dir):
    assert 0 <= task_id < 72, f'task_id out of range: {task_id}'
    v_idx = task_id // 36
    rem = task_id % 36
    m_idx = rem // dp.K_SUBSETS
    k = rem % dp.K_SUBSETS
    variant = VARIANTS[v_idx]
    model = fv.MODEL_LIST[m_idx]
    print(f'task={task_id} variant={variant} model={model} subset={k:02d} n_jobs={n_jobs} host={os.uname().nodename}', flush=True)
    for prep in PREPS:
        for q in fv.Q_LIST:
            run_one(prep, model, variant, q, k, n_jobs, out_dir)


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-partition', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--task', type=int)
    ap.add_argument('--prep', choices=PREPS)
    ap.add_argument('--model', choices=fv.MODEL_LIST)
    ap.add_argument('--variant', choices=VARIANTS)
    ap.add_argument('--q', type=int)
    ap.add_argument('--subset', type=int)
    ap.add_argument('--pool-dir', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    a = ap.parse_args()

    global POOL_DIR
    if a.pool_dir:
        POOL_DIR = a.pool_dir

    if a.check_partition:
        check_partition_and_compare()
    if a.smoke:
        check_partition_and_compare()
        verify_stored_code_path()
        smoke_dir = os.path.join(HERE, 'smoke')
        for prep, model, variant, q, k in [
            ('train_only', 'rad-dino', 'bsp_r2', 4, 0),
            ('train_only', 'rad-dino', 'bsp_r2', 8, 0),
            ('train_only', 'rad-dino', 'bsp_b1', 4, 0),
            ('transductive', 'rad-dino', 'bsp_r2', 4, 0),
        ]:
            run_one(prep, model, variant, q, k, a.n_jobs, smoke_dir)
    elif a.task is not None:
        run_task(a.task, a.n_jobs, a.out)
    elif a.subset is not None:
        preps = [a.prep] if a.prep else PREPS
        models = [a.model] if a.model else fv.MODEL_LIST
        variants = [a.variant] if a.variant else VARIANTS
        qs = [a.q] if a.q else fv.Q_LIST
        for prep in preps:
            for variant in variants:
                for model in models:
                    for q in qs:
                        run_one(prep, model, variant, q, a.subset, a.n_jobs, a.out)
    elif not a.check_partition:
        sys.exit('specify --check-partition, --smoke, --task <0..71>, or --subset <0..17>')
    print('fdp_run finished', flush=True)


if __name__ == '__main__':
    main()
