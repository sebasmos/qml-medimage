#!/usr/bin/env python
"""scale_dp_run.py: Scale concentration and bandwidth rule (33 cells of scale_v3) on 18 patient-disjoint pool subsets.

Design, arms, partition, and fixed rules: RUNBOOK.md of this folder.
Imports results/2026-11_scale_v3/run.py directly without modifying any stored file.

Outputs: one atomic CSV per (prep, model, q_label, subset) unit in parts/ (or smoke/ when --smoke).
Each unit CSV has 4 rows (the 4 bandwidth factors beta in {1, 1/2, 1/4, 1/sqrt(q/16)}) with per-subset
aggregate metrics only. Zero patient IDs, DICOM IDs, row indices, embeddings, labels, kernels, or
per-row predictions or scores are written or printed.
Resumable: existing unit CSVs are skipped cleanly on --requeue.
"""
import argparse
import importlib.util
import json
import os
import platform
import sys
import time
import warnings

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
POOL_DIR = os.path.join(REPO, 'work', 's5_scale')
META = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
REF_PART_JSON = os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'step0_partition_check.json')

SHUFFLE_SEED = 20261125
N_POOL = 42837
N_SUB = 2370
K_SUBSETS = N_POOL // N_SUB  # 18


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SV3 = load_script('scale_v3_run', '2026-11_scale_v3/run.py')
data, geometry, kernels, svm = SV3.data, SV3.geometry, SV3.kernels, SV3.svm

PREPS = list(SV3.PREPS)          # ['train_only', 'transductive']
MODEL_LIST = list(SV3.MODEL_LIST)  # ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
Q_LIST = list(SV3.Q_LIST)        # [20, 24, 28, 32, 48, 64, 96, 128, 256, 512, 'full']
Q_SMALL = [20, 24, 28, 32, 48, 64, 96, 128, 256]
FULL_CHUNKS = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 16, 17]]
BETAS = list(SV3.BETAS)          # ['1', '1/2', '1/4', '1/sqrt(q/16)']
C_GRID = list(SV3.C_GRID)
LAMBDA_REL = SV3.LAMBDA_REL
N_FOLDS = SV3.N_FOLDS

DEFAULT_POOL_FILES = {
    'medsiglip-448': os.environ.get('SCALE_DP_POOL_MEDSIGLIP', os.path.join(POOL_DIR, 'pool_medsiglip.npz')),
    'rad-dino': os.environ.get('SCALE_DP_POOL_RADDINO', os.path.join(POOL_DIR, 'pool_rad-dino.npz')),
    'vit-patch32-cls': os.environ.get('SCALE_DP_POOL_VIT', os.path.join(POOL_DIR, 'pool_vit-patch32-cls.npz')),
}


def cpu_model():
    try:
        with open('/proc/cpuinfo', 'r', encoding='utf-8') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def make_subsets(n_pool=N_POOL):
    rng = np.random.RandomState(SHUFFLE_SEED)
    perm = rng.permutation(n_pool)
    return [np.sort(perm[k * N_SUB:(k + 1) * N_SUB]) for k in range(K_SUBSETS)]


def load_pool(model, pool_files=None):
    pf = pool_files or DEFAULT_POOL_FILES
    path = pf[model]
    if not os.path.exists(path):
        raise FileNotFoundError(f'pool file missing for {model}: {path}')
    p = np.load(path)
    X = p['X']
    y = p['y'].astype(np.int64)
    assert len(X) == N_POOL and len(y) == N_POOL, (model, X.shape, y.shape)
    return X, y


def atomic_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def check_partition(out_json=None, pool_files=None):
    pf = pool_files or DEFAULT_POOL_FILES
    p_ms = np.load(pf['medsiglip-448'])
    p_rd = np.load(pf['rad-dino'])
    assert len(p_ms['y']) == N_POOL and len(p_rd['y']) == N_POOL
    assert np.array_equal(p_ms['y'], p_rd['y']), 'pool labels differ between medsiglip-448 and rad-dino'
    assert np.array_equal(p_ms['dicom_id'], p_rd['dicom_id']), 'pool dicom_id differs between medsiglip-448 and rad-dino'

    avail = ['medsiglip-448', 'rad-dino']
    dims = {'medsiglip_dim': int(p_ms['X'].shape[1]), 'raddino_dim': int(p_rd['X'].shape[1])}
    vit_path = pf['vit-patch32-cls']
    if os.path.exists(vit_path):
        p_vit = np.load(vit_path)
        assert len(p_vit['y']) == N_POOL, f'vit pool len mismatch: {len(p_vit["y"])}'
        assert np.array_equal(p_ms['y'], p_vit['y']), 'pool labels differ for vit-patch32-cls'
        assert np.array_equal(p_ms['dicom_id'], p_vit['dicom_id']), 'pool dicom_id differs for vit-patch32-cls'
        avail.append('vit-patch32-cls')
        dims['vit_dim'] = int(p_vit['X'].shape[1])

    meta = pd.read_csv(META, usecols=['dicom_id', 'subject_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub_ids = meta.loc[p_ms['dicom_id'], 'subject_id']
    assert int(sub_ids.isna().sum()) == 0, 'missing subject_id in metadata lookup'
    sub_arr = sub_ids.to_numpy(np.int64)
    n_unique_pool = int(len(np.unique(sub_arr)))
    assert n_unique_pool == N_POOL, f'expected {N_POOL} unique patients, got {n_unique_pool}'

    subsets = make_subsets(N_POOL)
    sub_sets = [set(sub_arr[idx].tolist()) for idx in subsets]
    max_ov, tot_ov = 0, 0
    for i in range(K_SUBSETS):
        assert len(sub_sets[i]) == N_SUB
        for j in range(i + 1, K_SUBSETS):
            ov = len(sub_sets[i].intersection(sub_sets[j]))
            if ov > max_ov:
                max_ov = ov
            tot_ov += ov
    union_n = len(set().union(*sub_sets))
    assert max_ov == 0 and tot_ov == 0 and union_n == K_SUBSETS * N_SUB

    y = p_ms['y'].astype(np.int64)
    prevs = [float(y[idx].mean()) for idx in subsets]
    res = {
        'shuffle_seed': SHUFFLE_SEED,
        'pool_rows': N_POOL,
        'pool_unique_patients': n_unique_pool,
        'pool_pos_count': int(y.sum()),
        'pool_pos_rate': round(float(y.mean()), 6),
        'n_subsets': K_SUBSETS,
        'subset_size': N_SUB,
        'assigned_patients': int(union_n),
        'unused_patients': int(N_POOL - union_n),
        'pairwise_pairs_checked': int(K_SUBSETS * (K_SUBSETS - 1) // 2),
        'max_pairwise_patient_overlap': int(max_ov),
        'total_pairwise_patient_overlap': int(tot_ov),
        'subset_pos_rate_min': round(float(min(prevs)), 6),
        'subset_pos_rate_mean': round(float(np.mean(prevs)), 6),
        'subset_pos_rate_max': round(float(max(prevs)), 6),
        'encoders_checked': avail,
        'pool_files_checked': {m: os.path.basename(pf[m]) for m in avail},
        **dims,
    }

    if os.path.exists(REF_PART_JSON):
        with open(REF_PART_JSON, 'r', encoding='utf-8') as f:
            ref = json.load(f)
        for key in (
            'shuffle_seed', 'pool_rows', 'pool_unique_patients', 'pool_pos_count',
            'pool_pos_rate', 'n_subsets', 'subset_size', 'assigned_patients',
            'unused_patients', 'pairwise_pairs_checked', 'max_pairwise_patient_overlap',
            'total_pairwise_patient_overlap', 'subset_pos_rate_min',
            'subset_pos_rate_mean', 'subset_pos_rate_max', 'medsiglip_dim', 'raddino_dim',
        ):
            assert res[key] == ref[key], f'mismatch vs bands_disjoint_pool step0 on {key}: {res[key]} != {ref[key]}'
        res['matches_bands_disjoint_pool_step0'] = True
    else:
        res['matches_bands_disjoint_pool_step0'] = False

    if out_json is None:
        out_json = os.path.join(HERE, 'step0_partition_check.json')
    tmp = f'{out_json}.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, out_json)
    print('partition check OK:', json.dumps(res), flush=True)
    return res


def unit_path(out_dir, prep, model, q, subset):
    return os.path.join(out_dir, f'unit_{prep}__{model}__q{q}__k{subset:02d}.csv')


def run_unit(prep, model, q, subset, X_pool, y_pool, subsets, workers, out_dir):
    out_p = unit_path(out_dir, prep, model, q, subset)
    if os.path.exists(out_p):
        old = pd.read_csv(out_p)
        if len(old) == len(BETAS) and set(old['beta_name'].astype(str)) == set(BETAS):
            print(f'skip existing: {os.path.basename(out_p)}', flush=True)
            return

    t0 = time.time()
    idx = subsets[subset]
    X_sub = np.asarray(X_pool[idx], dtype=np.float64)
    y_sub = np.asarray(y_pool[idx], dtype=np.int64)
    D = int(X_sub.shape[1])

    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X_sub, y_sub, seed=subset)
    y_tr, y_te = np.asarray(y_tr, dtype=np.int64), np.asarray(y_te, dtype=np.int64)
    del X_sub, y_sub

    F_tr, F_te = SV3.prepare(q, X_tr, X_te, prep)
    if prep == 'transductive':
        G_tr, G_te = data.prepare_features(q, X_tr, X_te)
        assert np.array_equal(F_tr, G_tr) and np.array_equal(F_te, G_te), 'transductive prepare mismatch'
        del G_tr, G_te
    del X_tr, X_te

    N, n = F_tr.shape
    lam = LAMBDA_REL * N
    y_pm = (2 * y_tr - 1).astype(np.float64)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=subset).split(np.zeros(N), y_tr))

    cls, gamma, eig_c, er_c = SV3.classical_block(F_tr, F_te, y_tr, y_te, subset, workers, folds)
    s_c = {name: geometry.model_complexity(w, V, y_pm, lam)[0] for name, (w, V) in eig_c.items()}
    t_c = time.time() - t0
    host = platform.node()
    cpu = cpu_model()

    rows = []
    for bname in BETAS:
        tb = time.time()
        beta = kernels.beta_value(bname, n)
        Kq_raw = kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)
        Kq_tr = np.round(Kq_raw, 8)
        np.fill_diagonal(Kq_tr, 1.0)
        Kq_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)
        t_k = time.time() - tb

        row = {
            'prep': prep, 'model': model, 'q_label': str(q), 'q': int(n),
            'embedding_dim': D, 'seed': int(subset), 'subset': int(subset),
            'beta_name': bname, 'beta': float(beta),
            'N_train': int(N), 'N_test': int(len(y_te)),
            'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()),
            'gamma_scale': float(gamma),
            'gamma_gaussian_over_gamma_scale': float(0.75 * (beta ** 2) / gamma),
            'lambda': float(lam),
            'test_abs_angle_max': float(np.abs(F_te).max()),
            'test_frac_outside_unit': float((np.abs(F_te) > 1.0).mean()),
        }
        row.update(geometry.concentration_full(Kq_tr, Kq_raw))
        del Kq_raw

        row.update({f'qsvm_bal_{k}': v for k, v in svm.fit_eval_raw(Kq_tr, y_tr, Kq_te, y_te, 'balanced').items()})
        row.update({f'qsvm_unbal_{k}': v for k, v in svm.fit_eval_raw(Kq_tr, y_tr, Kq_te, y_te, None).items()})

        sw = SV3.c_sweep(Kq_tr, y_tr, Kq_te, y_te, folds, workers)
        for C in C_GRID:
            row[f'qsvm_bal_cvf1_C{C}'] = sw[C]['cv_f1']
            row[f'qsvm_bal_testf1_C{C}'] = sw[C]['test_f1']
            row[f'qsvm_bal_testauc_C{C}'] = sw[C]['test_auc']
            row[f'qsvm_bal_collapse_C{C}'] = sw[C]['collapse']
            row[f'qsvm_bal_npos_C{C}'] = sw[C]['n_pred_pos']
        assert abs(row['qsvm_bal_testf1_C1'] - row['qsvm_bal_test_f1']) < 1e-12, 'C=1 sweep mismatch'

        C, d = SV3.pick(sw)
        row.update({
            'qcv_test_f1': d['test_f1'], 'qcv_test_auc': d['test_auc'],
            'qcv_collapse': d['collapse'], 'qcv_n_pred_pos': d['n_pred_pos'],
            'qcv_C': C, 'qcv_cv_f1': d['cv_f1'],
        })
        row.update(cls)

        wQ, VQ = geometry.eigh_trace_normalised(Kq_tr)
        row['s_Q'] = geometry.model_complexity(wQ, VQ, y_pm, lam)[0]
        for cname, (wC, VC) in eig_c.items():
            row[f'g_{cname}_to_Q'] = geometry.geometric_difference(wC, VC, wQ, VQ, lam)
            row[f'g_Q_to_{cname}'] = geometry.geometric_difference(wQ, VQ, wC, VC, lam)
            row[f's_{cname}'] = s_c[cname]
            row[f'eff_rank_{cname}'] = er_c[cname]

        row['t_kernel_s'] = float(t_k)
        row['t_total_s'] = float(time.time() - tb)
        row['host'] = host
        row['cpu'] = cpu
        rows.append(row)

    df_out = pd.DataFrame(rows)
    assert len(df_out) == len(BETAS)
    atomic_csv(df_out, out_p)
    r_b1 = rows[0]
    r_rule = rows[-1]
    print(
        f'{prep} {model} q={q}({n}) k={subset:02d} | '
        f'fr<1e-3(b1)={r_b1["frac_below_1e-3"]:.3f} '
        f'qcv(rule)={r_rule["qcv_test_f1"]:.3f} rbfcv={r_rule["rbfcv_test_f1"]:.3f} '
        f'qcv(b1)={r_b1["qcv_test_f1"]:.3f} | {time.time() - t0:.1f}s (cls {t_c:.1f}s)',
        flush=True,
    )


def task_spec(task_id):
    """Map task_id in 0..89 -> (model, prep, q, subset_ids).

    0..29: medsiglip-448 (396 units)
    30..59: rad-dino (396 units)
    60..89: vit-patch32-cls (396 units)
    """
    assert 0 <= task_id < 90, f'task_id out of range (0..89): {task_id}'
    enc_idx = task_id // 30
    local = task_id % 30
    model = MODEL_LIST[enc_idx]
    if local < 18:
        prep = PREPS[local // 9]
        q = Q_SMALL[local % 9]
        subset_ids = list(range(K_SUBSETS))
    elif local < 22:
        idx = local - 18
        prep = PREPS[idx // 2]
        q = 512
        half = idx % 2
        subset_ids = list(range(0, 9)) if half == 0 else list(range(9, 18))
    else:
        idx = local - 22
        prep = PREPS[idx // 4]
        q = 'full'
        subset_ids = list(FULL_CHUNKS[idx % 4])
    return model, prep, q, subset_ids


def run_task(task_id, workers, out_dir, pool_files=None):
    model, prep, q, subset_ids = task_spec(task_id)
    print(f'task={task_id} model={model} prep={prep} q={q} subsets={subset_ids}', flush=True)
    subsets = make_subsets(N_POOL)
    X_pool, y_pool = None, None
    for k in subset_ids:
        out_p = unit_path(out_dir, prep, model, q, k)
        if os.path.exists(out_p):
            old = pd.read_csv(out_p)
            if len(old) == len(BETAS) and set(old['beta_name'].astype(str)) == set(BETAS):
                print(f'skip existing: {os.path.basename(out_p)}', flush=True)
                continue
        if X_pool is None:
            X_pool, y_pool = load_pool(model, pool_files)
        run_unit(prep, model, q, k, X_pool, y_pool, subsets, workers, out_dir)


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-partition', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--task', type=int)
    ap.add_argument('--prep', choices=PREPS)
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', help="int in Q_LIST or 'full'")
    ap.add_argument('--subsets', help='comma-separated subset indices 0..17 (for single-unit runs)')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    ap.add_argument('--out', default=None)
    ap.add_argument('--pool-medsiglip', default=DEFAULT_POOL_FILES['medsiglip-448'])
    ap.add_argument('--pool-raddino', default=DEFAULT_POOL_FILES['rad-dino'])
    ap.add_argument('--pool-vit', default=DEFAULT_POOL_FILES['vit-patch32-cls'])
    a = ap.parse_args()

    pool_files = {
        'medsiglip-448': a.pool_medsiglip,
        'rad-dino': a.pool_raddino,
        'vit-patch32-cls': a.pool_vit,
    }
    print(f'scale_dp_run host={platform.node()} cpu={cpu_model()} workers={a.workers}', flush=True)

    if a.check_partition:
        check_partition(pool_files=pool_files)

    if a.smoke:
        check_partition(pool_files=pool_files)
        smoke_dir = a.out or os.path.join(HERE, 'smoke')
        subsets = make_subsets(N_POOL)
        X_rd, y_rd = load_pool('rad-dino', pool_files)
        run_unit('train_only', 'rad-dino', 32, 0, X_rd, y_rd, subsets, a.workers, smoke_dir)
        del X_rd, y_rd
        X_ms, y_ms = load_pool('medsiglip-448', pool_files)
        run_unit('transductive', 'medsiglip-448', 'full', 0, X_ms, y_ms, subsets, a.workers, smoke_dir)
        del X_ms, y_ms
    elif a.task is not None:
        out_dir = a.out or os.path.join(HERE, 'parts')
        run_task(a.task, a.workers, out_dir, pool_files=pool_files)
    elif a.prep and a.model and a.q and a.subsets is not None:
        out_dir = a.out or os.path.join(HERE, 'parts')
        q = 'full' if a.q == 'full' else int(a.q)
        subsets = make_subsets(N_POOL)
        X_pool, y_pool = load_pool(a.model, pool_files)
        for s_tok in a.subsets.split(','):
            run_unit(a.prep, a.model, q, int(s_tok), X_pool, y_pool, subsets, a.workers, out_dir)
    elif not a.check_partition:
        sys.exit('specify --check-partition, --smoke, --task <0..89>, or --prep/--model/--q/--subsets')

    print('scale_dp_run finished', flush=True)


if __name__ == '__main__':
    main()
