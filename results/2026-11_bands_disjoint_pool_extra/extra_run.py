#!/usr/bin/env python
"""extra_run.py: Section 4 and Table 1 extra analyses on 18 patient-disjoint pool subsets (post hoc).

Design, grids, split-half seed, and fixed rules: RUNBOOK.md of this folder.
Imports stored scripts directly without modifying any stored file:
  - results/2026-11_rerun_v2/run.py
  - results/2026-11_method_best_classical/run.py
  - results/2026-11_bands_tuned_quantum/run.py
  - results/2026-11_bands_tuned_quantum_widegrid/run.py
  - results/2026-11_method_interpretability/s8_run.py
  - qml_exact.geometry

Outputs: aggregate metrics only per (prep, model, q, subset, classifier/grid/lambda) in parts/
(or smoke/ when --smoke). Zero patient IDs, row indices, embeddings, labels, kernels, or
per-row predictions or decision scores are written or printed.
Resumable: completed units are skipped cleanly on --requeue.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import warnings

N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
DEFAULT_POOL_DIR = os.path.join(REPO, 'work', 's5_scale')
META = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
REF_PARTITION_JSON = os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'step0_partition_check.json')

SHUFFLE_SEED = 20261125
SPLIT_HALF_SEED = 20261126
HALF_A = [3, 6, 8, 10, 12, 13, 15, 16, 17]
HALF_B = [0, 1, 2, 4, 5, 7, 9, 11, 14]
N_POOL = 42837
N_SUB = 2370
K_SUBSETS = N_POOL // N_SUB  # 18

MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
DEFAULT_POOL_FILES = {
    'medsiglip-v2': 'pool_medsiglip.npz',
    'rad-dino': 'pool_rad-dino.npz',
    'vit-b32-timm': 'pool_vit-patch32-cls.npz',
}
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
Q_GROUPS = [
    [2, 3, 4, 5, 6],
    [8, 9, 10, 11, 12],
    [16],
]
PREPS = ['train_only', 'transductive']

UNIT_CLASSIFIERS = [
    'qsvm_paper_unbal', 'qsvm_paper_bal', 'qsvm_unbal', 'q_C1_b1', 'q_C1_b0.25',
    'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal', 'logreg_bal',
    'q_base', 'q_rep', 'q_wide', 'rbf_rep', 'rbf_ext', 'rbf_wide42', 'rbf_wide',
    'nocx_C1_b1', 'nocx_C1_b0.25', 'nocx_base', 'nocx_rep', 'q_s8auc', 'nocx_s8auc',
]


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Load rerun_v2 first so qml_exact.data.data_prepare_cv is pinned to this worktree's seeded PCA
R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')
B = load_script('best_classical_run', '2026-11_method_best_classical/run.py')
TQ = load_script('tq_run', '2026-11_bands_tuned_quantum/run.py')
WG = load_script('wg_run', '2026-11_bands_tuned_quantum_widegrid/run.py')
S8 = load_script('s8_run', '2026-11_method_interpretability/s8_run.py')

from qml_exact import geometry  # noqa: E402

data, kernels, svm = R.data, R.kernels, R.svm
assert TQ.data.data_prepare_cv is R.data.data_prepare_cv, 'data_prepare_cv mismatch across imported scripts'

GAMMA_WIDE42 = ['scale', 0.0001, 0.001, 0.01, 0.1, 1]
R_WIDE42 = WG.order(WG.C_WIDE, GAMMA_WIDE42, WG.R_EXT)
assert len(R_WIDE42) == 42 and set(R_WIDE42).issubset(set(WG.R_WIDE))
S8_C_GRID = [float(c) for c in S8.C_GRID]
S8_BETA_GRID = [float(b) for b in S8.BETA_GRID]
assert set(S8_BETA_GRID).issubset(set(WG.BETA_WIDE))


def resolve_pool_files(overrides=None):
    pf = dict(DEFAULT_POOL_FILES)
    if overrides:
        for item in overrides:
            k, v = item.split('=', 1)
            assert k in MODELS, f'unknown encoder in pool override: {k}'
            pf[k] = v
    return pf


def make_subsets(n_pool=N_POOL):
    rng = np.random.RandomState(SHUFFLE_SEED)
    perm = rng.permutation(n_pool)
    return [np.sort(perm[k * N_SUB:(k + 1) * N_SUB]) for k in range(K_SUBSETS)]


def verify_split_half():
    perm = np.random.RandomState(SPLIT_HALF_SEED).permutation(K_SUBSETS)
    ha = sorted(perm[:9].tolist())
    hb = sorted(perm[9:].tolist())
    assert ha == HALF_A and hb == HALF_B, (ha, hb)
    assert len(set(ha).intersection(set(hb))) == 0 and sorted(ha + hb) == list(range(K_SUBSETS))
    return ha, hb


def load_pool(model, pool_dir, pool_files):
    fname = pool_files[model]
    path = fname if os.path.isabs(fname) else os.path.join(pool_dir, fname)
    p = np.load(path)
    X = p['X'].astype(np.float64)
    y = p['y'].astype(np.int64)
    assert len(X) == N_POOL and len(y) == N_POOL, (model, X.shape, y.shape)
    return X, y


def nocx_single_qubit_states(F, beta):
    """Exact single-qubit states of the BSP circuit with the CX chain removed (H; Rz; Ry; Rz).
    Matches results/2026-11_method_interpretability/s8_lib.py::prod_states in complex128 NumPy."""
    half = (float(beta) * np.asarray(F, dtype=np.float64)) / 2.0
    c, s = np.cos(half), np.sin(half)
    em, ep = np.exp(-1j * half), np.exp(1j * half)
    phi0 = (c * em - s * ep) / np.sqrt(2.0)
    phi1 = (s * em + c * ep) / np.sqrt(2.0)
    return np.stack([phi0 * em, phi1 * ep], axis=2)


def nocx_gram(Ua, Ub, unit_diag=False, round_dp=8):
    """Product-state fidelity kernel K = prod_k |<u_k(a)|u_k(b)>|^2, rounded to 8 dp."""
    A, q, _ = Ua.shape
    B = Ub.shape[0]
    logk = np.zeros((A, B), dtype=np.float64)
    for k in range(q):
        ov = Ua[:, k, :].conj() @ Ub[:, k, :].T
        p = np.maximum(ov.real * ov.real + ov.imag * ov.imag, 1e-300)
        logk += np.log(p)
    K = np.exp(logk)
    if round_dp is not None:
        K = np.round(K, round_dp)
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


def nocx_kernels(Ftr, Fte, beta=1.0):
    Utr = nocx_single_qubit_states(Ftr, beta)
    Ute = nocx_single_qubit_states(Fte, beta)
    Ktr = nocx_gram(Utr, Utr, unit_diag=True, round_dp=8)
    Kte = nocx_gram(Ute, Utr, unit_diag=False, round_dp=8)
    return Ktr, Kte


def verify_nocx():
    """Verify analytical noCX product-state kernel matches qml_exact.kernels.Sim BSP without CX to <1e-13."""
    rng = np.random.RandomState(42)
    F = rng.uniform(-1.0, 1.0, size=(12, 6))
    beta = 0.75
    A = beta * F
    sim = kernels.Sim(6)
    psi = sim.zero(len(A))
    psi = sim.h_all(psi)
    for q in range(6):
        psi = sim.apply_1q(psi, q, sim.rz(A[:, q]))
        psi = sim.apply_1q(psi, q, sim.ry(A[:, q]))
    for q in range(6):
        psi = sim.apply_1q(psi, q, sim.rz(A[:, q]))
    K_sim = np.abs(psi @ psi.conj().T) ** 2
    U = nocx_single_qubit_states(F, beta)
    K_prod = nocx_gram(U, U, unit_diag=False, round_dp=None)
    diff = float(np.max(np.abs(K_sim - K_prod)))
    assert diff < 1e-13, f'noCX mismatch vs Sim: {diff}'
    print(f'verify_nocx PASS: max_abs_diff={diff:.3e}', flush=True)
    return diff


def check_partition(pool_dir, pool_files, out_json=None):
    ha, hb = verify_split_half()
    nocx_diff = verify_nocx()

    loaded = {}
    for m in MODELS:
        fname = pool_files[m]
        path = fname if os.path.isabs(fname) else os.path.join(pool_dir, fname)
        if os.path.exists(path):
            loaded[m] = np.load(path)
    assert 'medsiglip-v2' in loaded and 'rad-dino' in loaded, f'missing core pool files in {pool_dir}'

    ref_m = 'medsiglip-v2'
    y_ref = loaded[ref_m]['y'].astype(np.int64)
    d_ref = loaded[ref_m]['dicom_id']
    assert len(y_ref) == N_POOL
    for m, p in loaded.items():
        assert len(p['y']) == N_POOL, (m, len(p['y']))
        assert np.array_equal(p['y'].astype(np.int64), y_ref), f'pool labels differ for {m}'
        assert np.array_equal(p['dicom_id'], d_ref), f'pool dicom_id order differs for {m}'

    meta = pd.read_csv(META, usecols=['dicom_id', 'subject_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub_ids = meta.loc[d_ref, 'subject_id']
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

    prevs = [float(y_ref[idx].mean()) for idx in subsets]
    res = {
        'shuffle_seed': SHUFFLE_SEED,
        'split_half_seed': SPLIT_HALF_SEED,
        'half_a': ha,
        'half_b': hb,
        'pool_rows': N_POOL,
        'pool_unique_patients': n_unique_pool,
        'pool_pos_count': int(y_ref.sum()),
        'pool_pos_rate': round(float(y_ref.mean()), 6),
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
        'encoders_found': sorted(loaded.keys()),
        'encoder_dims': {m: int(p['X'].shape[1]) for m, p in loaded.items()},
        'nocx_verify_max_abs_diff': nocx_diff,
    }

    if os.path.exists(REF_PARTITION_JSON):
        with open(REF_PARTITION_JSON) as f:
            ref = json.load(f)
        for key in ('shuffle_seed', 'pool_rows', 'pool_unique_patients', 'pool_pos_count',
                    'n_subsets', 'subset_size', 'assigned_patients', 'unused_patients',
                    'max_pairwise_patient_overlap', 'total_pairwise_patient_overlap'):
            assert res[key] == ref[key], f'mismatch vs bands_disjoint_pool partition check on {key}: {res[key]} vs {ref[key]}'
        res['matches_bands_disjoint_pool_partition'] = True

    target = out_json or os.path.join(HERE, 'step0_partition_check.json')
    tmp = target + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, target)
    print(f'partition check PASS: pool={N_POOL} unique={n_unique_pool} K={K_SUBSETS}x{N_SUB}={union_n} overlap={max_ov} encoders={res["encoders_found"]}', flush=True)
    return res


def atomic_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _s8_fold_auc(Ktr, ytr, tr, va, C):
    from sklearn.metrics import roc_auc_score
    from sklearn.svm import SVC
    warnings.filterwarnings('ignore')
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=WG.CAP).fit(Ktr[np.ix_(tr, tr)], ytr[tr])
    return float(roc_auc_score(ytr[va], clf.decision_function(Ktr[np.ix_(va, tr)])))


def _s8_full_fit(Ktr, ytr, Kte, C):
    from sklearn.svm import SVC
    warnings.filterwarnings('ignore')
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=WG.CAP).fit(Ktr, ytr)
    return (
        np.asarray(clf.predict(Kte)),
        np.asarray(clf.decision_function(Kte)),
        int(clf.n_support_.sum()),
        int(clf.fit_status_),
    )


def s8_cv_auc_fits(Ktr, ytr, Kte, folds, cs, n_jobs):
    from joblib import Parallel, delayed
    cs = list(cs)
    cv = Parallel(n_jobs=n_jobs)(delayed(_s8_fold_auc)(Ktr, ytr, tr, va, C) for C in cs for tr, va in folds)
    full = Parallel(n_jobs=n_jobs)(delayed(_s8_full_fit)(Ktr, ytr, Kte, C) for C in cs)
    out = {}
    nf = len(folds)
    for i, C in enumerate(cs):
        pred, score, nsv, status = full[i]
        out[float(C)] = dict(
            cv_auc=float(np.mean(cv[i * nf:(i + 1) * nf])),
            pred=pred, score=score, n_sv=nsv, full_capped=status,
        )
    return out


def fixed_pitfall_models(Ftr, Fte, ytr, yte, Kq_tr, Kq_te, seed):
    """Fixed C=1 models + Pitfall 1 trace-scaled train / raw test models, with train_f1 & test_f1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    out = {}
    Kp_tr, Kp_te, tr_val = R.paper_path_kernels(Kq_tr, Kq_te)
    specs = [
        ('qsvm_paper_unbal', SVC(kernel='precomputed', C=1.0, probability=True, random_state=seed), Kp_tr, Kp_te, 1.0, '1.0'),
        ('qsvm_paper_bal', SVC(kernel='precomputed', C=1.0, class_weight='balanced', probability=True, random_state=seed), Kp_tr, Kp_te, 1.0, '1.0'),
        ('qsvm_unbal', SVC(kernel='precomputed', C=1.0), Kq_tr, Kq_te, 1.0, '1.0'),
        ('q_C1_b1', SVC(kernel='precomputed', C=1.0, class_weight='balanced'), Kq_tr, Kq_te, 1.0, '1.0'),
        ('svm_linear_unbal', SVC(kernel='linear', C=1.0, random_state=seed), Ftr, Fte, np.nan, ''),
        ('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed), Ftr, Fte, np.nan, ''),
        ('svm_rbf_unbal', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=seed), Ftr, Fte, np.nan, 'scale'),
        ('svm_rbf_bal', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed), Ftr, Fte, np.nan, 'scale'),
        ('logreg_bal', LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000), Ftr, Fte, np.nan, ''),
    ]
    for cname, clf, Xtr_in, Xte_in, bw, bwl in specs:
        clf.fit(Xtr_in, ytr)
        m = R.row_metrics(clf, Xtr_in, ytr, Xte_in, yte)
        out[cname] = dict(
            test_f1=m['test_f1'], test_auc=m['test_auc'],
            test_precision=m['test_precision'], test_recall=m['test_recall'],
            test_accuracy=m['test_accuracy'],
            train_f1=m['train_f1'], train_accuracy=m['train_accuracy'],
            n_pred_pos=m['n_pred_pos'], no_pos_pred=int(m['n_pred_pos'] == 0),
            collapse=m['collapse'], n_sv=m['n_sv'],
            C=1.0, bw=bw, bw_label=bwl,
        )
    del Kp_tr, Kp_te
    return out, tr_val


def compute_geometry_rows(Kq_tr, Ftr, Fte, ytr, gscale, common_geom):
    """Huang geometric differences, model complexity, effective rank, and centred KTA."""
    N = len(ytr)
    y_pm = (2 * ytr - 1).astype(np.float64)
    K_lin_tr = Ftr @ Ftr.T
    K_rbf_tr = kernels.rbf_kernels(Ftr, Fte, gscale)[0]
    with threadpool_limits(limits=1):
        eig = {
            'quantum': geometry.eigh_trace_normalised(Kq_tr),
            'linear': geometry.eigh_trace_normalised(K_lin_tr),
            'rbf_scale': geometry.eigh_trace_normalised(K_rbf_tr),
        }
        eff = {
            'quantum': geometry.eff_rank(Kq_tr),
            'linear': geometry.eff_rank(K_lin_tr),
            'rbf_scale': geometry.eff_rank(K_rbf_tr),
        }
        kta = {
            'quantum': geometry.kta_and_label_variance(Kq_tr, y_pm, topk=1)[0],
            'linear': geometry.kta_and_label_variance(K_lin_tr, y_pm, topk=1)[0],
            'rbf_scale': geometry.kta_and_label_variance(K_rbf_tr, y_pm, topk=1)[0],
        }
        rows = []
        for lr in geometry.LAMBDA_REL:
            lam = float(lr) * N
            g_rbf = geometry.geometric_differences_both(eig, 'rbf_scale', lam)
            g_lin = geometry.geometric_differences_both(eig, 'linear', lam)
            sq, sq_s = geometry.model_complexity(*eig['quantum'], y_pm, lam)
            sr, sr_s = geometry.model_complexity(*eig['rbf_scale'], y_pm, lam)
            sl, sl_s = geometry.model_complexity(*eig['linear'], y_pm, lam)
            rows.append({
                **common_geom,
                'lambda_rel': float(lr), 'lambda': lam, 'N': int(N), 'sqrt_N_over_lam': float(np.sqrt(N / lam)),
                'g_rbf_to_q': g_rbf['C->Q'], 'g_q_to_rbf': g_rbf['Q->C'],
                'g_lin_to_q': g_lin['C->Q'], 'g_q_to_lin': g_lin['Q->C'],
                's_q': sq, 's_rbf': sr, 's_lin': sl,
                's_simple_q': sq_s, 's_simple_rbf': sr_s, 's_simple_lin': sl_s,
                'eff_rank_q': eff['quantum'], 'eff_rank_rbf': eff['rbf_scale'], 'eff_rank_lin': eff['linear'],
                'kta_q': kta['quantum'], 'kta_rbf': kta['rbf_scale'], 'kta_lin': kta['linear'],
                'gamma_scale': float(gscale),
            })
    del K_lin_tr, K_rbf_tr, eig
    return rows


def run_units(model, qs, subset_ids, preps, n_jobs, out_dir, pool_dir, pool_files, run_bandc=False):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC

    subsets = make_subsets(N_POOL)
    X_pool, y_pool = None, None
    host, cpu = platform.node(), TQ.cpu_model()

    for k in subset_ids:
        needed = []
        for q in qs:
            for prep in preps:
                u_path = os.path.join(out_dir, f'unit_{prep}_{model}_q{q}_k{k:02d}.csv')
                g_path = os.path.join(out_dir, f'grid_{prep}_{model}_q{q}_k{k:02d}.csv')
                m_path = os.path.join(out_dir, f'geom_{prep}_{model}_q{q}_k{k:02d}.csv')
                bc_path = os.path.join(out_dir, f'bandc_cell_{prep}_{model}_q{q}_k{k:02d}.csv')
                done = os.path.exists(u_path) and os.path.exists(g_path) and os.path.exists(m_path)
                if run_bandc:
                    done = done and os.path.exists(bc_path)
                if not done:
                    needed.append((q, prep, u_path, g_path, m_path, bc_path))
        if not needed:
            print(f'{model} k={k:02d} qs={qs}: done, skipped', flush=True)
            continue

        if X_pool is None:
            X_pool, y_pool = load_pool(model, pool_dir, pool_files)
        emb_dim = int(X_pool.shape[1])
        idx = subsets[k]
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X_pool[idx], y_pool[idx], seed=k)
        ytr, yte = np.asarray(y_tr), np.asarray(y_te)
        folds = list(StratifiedKFold(n_splits=TQ.N_FOLDS, shuffle=True, random_state=k).split(np.zeros(len(ytr)), ytr))
        h = hashlib.sha256()
        for _, va in folds:
            h.update(np.asarray(va, np.int64).tobytes())
        fold_sig = h.hexdigest()[:16]

        for q, prep, u_path, g_path, m_path, bc_path in needed:
            t0 = time.time()
            Ftr, Fte = TQ.prepare(q, X_tr, X_te, prep)
            if prep == 'transductive':
                G_tr, G_te = data.prepare_features(q, X_tr, X_te)
                assert np.array_equal(Ftr, G_tr) and np.array_equal(Fte, G_te)
                del G_tr, G_te
            gscale = float(kernels.gamma_scale(Ftr))
            common = {
                'prep': prep, 'model': model, 'q': int(q), 'subset': int(k),
                'n_train': int(len(ytr)), 'n_test': int(len(yte)),
                'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
                'emb_dim': emb_dim, 'gamma_scale': gscale,
                'test_abs_angle_max': float(np.abs(Fte).max()),
                'test_frac_outside_unit': float((np.abs(Fte) > 1.0).mean()),
                'fold_sig': fold_sig, 'host': host, 'cpu': cpu,
            }
            rows, grid_rows = [], []

            def add_grid_row(arm, C, bw, bwl, d, flags):
                m = TQ.metrics(yte, d['pred'], d['score'])
                grid_rows.append({
                    'prep': prep, 'model': model, 'q': int(q), 'subset': int(k),
                    'arm': arm, 'C': float(C), 'bw': float(bw), 'bw_label': str(bwl),
                    **flags,
                    'cv_f1': float(d['cv_f1']), 'cv_folds_capped': int(d['cv_folds_capped']),
                    'cv_max_iter': int(d['cv_max_iter']), 'full_capped': int(d['full_capped']),
                    'full_n_iter': int(d['full_n_iter']), 'full_sec': round(float(d['full_sec']), 2),
                    'n_sv': int(d['n_sv']), 'test_f1': float(m['test_f1']),
                    'test_auc': float(m['test_auc']), 'collapse': int(m['collapse']),
                })

            def add_unit_from_pred(cname, pred, score, extra):
                m = TQ.metrics(yte, pred, score)
                rec = {
                    **common, 'classifier': cname,
                    'test_f1': float(m['test_f1']), 'test_auc': float(m['test_auc']),
                    'test_precision': float(m['test_precision']), 'test_recall': float(m['test_recall']),
                    'test_accuracy': float(m['test_accuracy']),
                    'train_f1': np.nan, 'train_accuracy': np.nan,
                    'n_pred_pos': int(m['n_pred_pos']), 'no_pos_pred': int(m['n_pred_pos'] == 0),
                    'collapse': int(m['collapse']),
                    'cv_f1': np.nan, 'cv_auc': np.nan,
                    'C': np.nan, 'bw': np.nan, 'bw_label': '',
                    'n_sv': -1, 'pick_capped': 0, 'trace_train': trace_train,
                }
                rec.update(extra)
                rows.append(rec)

            # 1. Quantum widegrid + S8 AUC-CV + Pitfall 1/fixed + Geometry (sharing exact Kq_tr/Kq_te!)
            qp, qs8, fixed_out, geom_rows = {}, {}, {}, None
            trace_train = np.nan
            b025_train_metrics = None
            t_k, t_geom = 0.0, 0.0
            for beta in WG.BETA_WIDE:
                t1 = time.time()
                with threadpool_limits(limits=N_THREADS):
                    Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=beta)
                t_k += time.time() - t1

                for C, d in WG.grid_fits('q', Kq_tr, ytr, Kq_te, folds, WG.C_WIDE, None, k, n_jobs).items():
                    qp[(C, float(beta))] = d
                if float(beta) in S8_BETA_GRID:
                    for C, d in s8_cv_auc_fits(Kq_tr, ytr, Kq_te, folds, S8_C_GRID, n_jobs).items():
                        qs8[(float(beta), C)] = d
                if float(beta) == 1.0:
                    fixed_out, trace_train = fixed_pitfall_models(Ftr, Fte, ytr, yte, Kq_tr, Kq_te, k)
                    tg = time.time()
                    geom_rows = compute_geometry_rows(
                        Kq_tr, Ftr, Fte, ytr, gscale,
                        {'prep': prep, 'model': model, 'q': int(q), 'subset': int(k), 'fold_sig': fold_sig},
                    )
                    t_geom = time.time() - tg
                if float(beta) == 0.25:
                    clf_b = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Kq_tr, ytr)
                    b025_train_metrics = R.row_metrics(clf_b, Kq_tr, ytr, Kq_te, yte)
                del Kq_tr, Kq_te
            t_q = time.time() - t0

            # Verify fixed q_C1_b1 matches grid point (1.0, 1.0)
            m_grid_b1 = TQ.metrics(yte, qp[(1.0, 1.0)]['pred'], qp[(1.0, 1.0)]['score'])
            assert abs(fixed_out['q_C1_b1']['test_f1'] - m_grid_b1['test_f1']) < 1e-12, (model, q, k, prep)
            m_grid_b025 = TQ.metrics(yte, qp[(1.0, 0.25)]['pred'], qp[(1.0, 0.25)]['score'])
            assert abs(b025_train_metrics['test_f1'] - m_grid_b025['test_f1']) < 1e-12, (model, q, k, prep)

            # Fixed + pitfall rows
            for cname, fm in fixed_out.items():
                bw_val = gscale if fm['bw_label'] == 'scale' else fm['bw']
                rows.append({
                    **common, 'classifier': cname,
                    'test_f1': float(fm['test_f1']), 'test_auc': float(fm['test_auc']),
                    'test_precision': float(fm['test_precision']), 'test_recall': float(fm['test_recall']),
                    'test_accuracy': float(fm['test_accuracy']),
                    'train_f1': float(fm['train_f1']), 'train_accuracy': float(fm['train_accuracy']),
                    'n_pred_pos': int(fm['n_pred_pos']), 'no_pos_pred': int(fm['no_pos_pred']),
                    'collapse': int(fm['collapse']), 'cv_f1': np.nan, 'cv_auc': np.nan,
                    'C': float(fm['C']), 'bw': bw_val, 'bw_label': str(fm['bw_label']),
                    'n_sv': int(fm['n_sv']), 'pick_capped': 0, 'trace_train': trace_train,
                })
            # q_C1_b0.25 row (with train_f1)
            d025 = qp[(1.0, 0.25)]
            add_unit_from_pred('q_C1_b0.25', d025['pred'], d025['score'], {
                'train_f1': float(b025_train_metrics['train_f1']),
                'train_accuracy': float(b025_train_metrics['train_accuracy']),
                'cv_f1': float(d025['cv_f1']), 'C': 1.0, 'bw': 0.25, 'bw_label': '0.25',
                'n_sv': int(d025['n_sv']), 'pick_capped': int(d025['full_capped'] or d025['cv_folds_capped'] > 0),
            })

            # Quantum grid surface and picks
            for (C, b) in WG.Q_WIDE:
                d = qp[(C, b)]
                add_grid_row('quantum', C, b, str(b), d, {
                    'in_base': int((C, b) in WG.Q_BASE),
                    'in_rep': int((C, b) in WG.Q_REP),
                    'in_ext': int((C, b) in WG.Q_REP),
                    'in_wide42': int((C, b) in WG.Q_WIDE),
                })
            for tag, cand in (('q_base', WG.Q_BASE), ('q_rep', WG.Q_REP), ('q_wide', WG.Q_WIDE)):
                C, b = cand[TQ.first_argmax([qp[key]['cv_f1'] for key in cand])]
                d = qp[(C, b)]
                add_unit_from_pred(tag, d['pred'], d['score'], {
                    'cv_f1': float(d['cv_f1']), 'C': float(C), 'bw': float(b), 'bw_label': str(b),
                    'n_sv': int(d['n_sv']), 'pick_capped': int(d['full_capped'] or d['cv_folds_capped'] > 0),
                })

            # S8 AUC-tuned quantum pick
            bq = max(qs8, key=lambda pair: (qs8[pair]['cv_auc'], -S8_BETA_GRID.index(pair[0]), -S8_C_GRID.index(pair[1])))
            dq8 = qs8[bq]
            add_unit_from_pred('q_s8auc', dq8['pred'], dq8['score'], {
                'cv_auc': float(dq8['cv_auc']), 'C': float(bq[1]), 'bw': float(bq[0]), 'bw_label': str(bq[0]),
                'n_sv': int(dq8['n_sv']), 'pick_capped': int(dq8['full_capped']),
            })

            # 2. RBF widegrid (49 points, containing R_REP 20, R_EXT 30, R_WIDE42 42, R_WIDE 49)
            t1 = time.time()
            rp = {}
            for g in WG.GAMMA_WIDE:
                for C, d in WG.grid_fits('rbf', Ftr, ytr, Fte, folds, WG.C_WIDE, g, k, n_jobs).items():
                    rp[(C, g)] = d
            t_r = time.time() - t1

            for (C, g) in WG.R_WIDE:
                d = rp[(C, g)]
                add_grid_row('rbf', C, gscale if g == 'scale' else float(g), str(g), d, {
                    'in_base': int((C, g) in WG.R_REP),
                    'in_rep': int((C, g) in WG.R_REP),
                    'in_ext': int((C, g) in WG.R_EXT),
                    'in_wide42': int((C, g) in R_WIDE42),
                })
            for tag, cand in (('rbf_rep', WG.R_REP), ('rbf_ext', WG.R_EXT), ('rbf_wide42', R_WIDE42), ('rbf_wide', WG.R_WIDE)):
                C, g = cand[TQ.first_argmax([rp[key]['cv_f1'] for key in cand])]
                d = rp[(C, g)]
                add_unit_from_pred(tag, d['pred'], d['score'], {
                    'cv_f1': float(d['cv_f1']), 'C': float(C),
                    'bw': gscale if g == 'scale' else float(g), 'bw_label': str(g),
                    'n_sv': int(d['n_sv']), 'pick_capped': int(d['full_capped'] or d['cv_folds_capped'] > 0),
                })

            # 3. noCX product-state kernel (exact BSP circuit without CX chain)
            t2 = time.time()
            ncp, ncs8 = {}, {}
            for beta in WG.BETA_WIDE:
                Knc_tr, Knc_te = nocx_kernels(Ftr, Fte, beta=beta)
                for C, d in WG.grid_fits('q', Knc_tr, ytr, Knc_te, folds, WG.C_REP, None, k, n_jobs).items():
                    ncp[(C, float(beta))] = d
                if float(beta) in S8_BETA_GRID:
                    for C, d in s8_cv_auc_fits(Knc_tr, ytr, Knc_te, folds, S8_C_GRID, n_jobs).items():
                        ncs8[(float(beta), C)] = d
                del Knc_tr, Knc_te
            t_nc = time.time() - t2

            for cname, key in (('nocx_C1_b1', (1.0, 1.0)), ('nocx_C1_b0.25', (1.0, 0.25))):
                d = ncp[key]
                add_unit_from_pred(cname, d['pred'], d['score'], {
                    'cv_f1': float(d['cv_f1']), 'C': 1.0, 'bw': float(key[1]), 'bw_label': str(key[1]),
                    'n_sv': int(d['n_sv']), 'pick_capped': int(d['full_capped'] or d['cv_folds_capped'] > 0),
                })
            for tag, cand in (('nocx_base', WG.Q_BASE), ('nocx_rep', WG.Q_REP)):
                C, b = cand[TQ.first_argmax([ncp[key]['cv_f1'] for key in cand])]
                d = ncp[(C, b)]
                add_unit_from_pred(tag, d['pred'], d['score'], {
                    'cv_f1': float(d['cv_f1']), 'C': float(C), 'bw': float(b), 'bw_label': str(b),
                    'n_sv': int(d['n_sv']), 'pick_capped': int(d['full_capped'] or d['cv_folds_capped'] > 0),
                })
            bnc = max(ncs8, key=lambda pair: (ncs8[pair]['cv_auc'], -S8_BETA_GRID.index(pair[0]), -S8_C_GRID.index(pair[1])))
            dnc8 = ncs8[bnc]
            add_unit_from_pred('nocx_s8auc', dnc8['pred'], dnc8['score'], {
                'cv_auc': float(dnc8['cv_auc']), 'C': float(bnc[1]), 'bw': float(bnc[0]), 'bw_label': str(bnc[0]),
                'n_sv': int(dnc8['n_sv']), 'pick_capped': int(dnc8['full_capped']),
            })

            # Optional fallback Band C PCA candidates (only if Step 0 ever replaces a pool file)
            if run_bandc:
                brow, bstore = TQ.band_c_candidates(TQ.BC_OTHERS, Ftr, ytr, Fte, yte, k, n_jobs)
                bc_rows = []
                for r in brow:
                    cname = 'pca:' + r['classifier']
                    m = TQ.metrics(yte, bstore[r['classifier']]['pred'], bstore[r['classifier']]['score'])
                    bc_rows.append({**common, 'classifier': cname, **m, 'cv_f1': float(r['cv_f1']), 'hyperparams': r['hyperparams']})
                d_rb = rp[WG.R_REP[TQ.first_argmax([rp[key]['cv_f1'] for key in WG.R_REP])]]
                m_rb = TQ.metrics(yte, d_rb['pred'], d_rb['score'])
                bc_rows.append({**common, 'classifier': 'pca:svm_rbf', **m_rb, 'cv_f1': float(d_rb['cv_f1']), 'hyperparams': 'from_rbf_rep'})
                atomic_csv(pd.DataFrame(bc_rows), bc_path)

            assert len(rows) == len(UNIT_CLASSIFIERS)
            assert sorted(r['classifier'] for r in rows) == sorted(UNIT_CLASSIFIERS)
            assert len(grid_rows) == 91, len(grid_rows)
            assert len(geom_rows) == 4, len(geom_rows)

            atomic_csv(pd.DataFrame(grid_rows), g_path)
            atomic_csv(pd.DataFrame(geom_rows), m_path)
            atomic_csv(pd.DataFrame(rows), u_path)  # done marker written last

            got = {r['classifier']: r for r in rows}
            g01 = [r['g_rbf_to_q'] for r in geom_rows if abs(r['lambda_rel'] - 0.01) < 1e-12][0]
            print(
                f'{prep} {model} q={q} k={k:02d} | '
                f'paper={got["qsvm_paper_unbal"]["test_f1"]:.3f}(tr{got["qsvm_paper_unbal"]["train_f1"]:.3f}) '
                f'qw={got["q_wide"]["test_f1"]:.3f} rw={got["rbf_wide"]["test_f1"]:.3f} '
                f'g01={g01:.3f} dAUC_nc={got["nocx_s8auc"]["test_auc"] - got["q_s8auc"]["test_auc"]:+.4f} | '
                f'q={t_q:.0f}s(k={t_k:.0f}s,g={t_geom:.0f}s) r={t_r:.0f}s nc={t_nc:.0f}s tot={time.time() - t0:.0f}s',
                flush=True,
            )


def run_task(task_id, n_jobs, out_dir, pool_dir, pool_files, run_bandc=False):
    assert 0 <= task_id < 162, f'task_id out of range (0..161): {task_id}'
    enc_idx = task_id // 54
    rem = task_id % 54
    grp_idx = rem // K_SUBSETS
    k = rem % K_SUBSETS
    model = MODELS[enc_idx]
    qs = Q_GROUPS[grp_idx]
    run_units(model, qs, [k], PREPS, n_jobs, out_dir, pool_dir, pool_files, run_bandc=run_bandc)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-partition', action='store_true')
    ap.add_argument('--verify-nocx', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--task', type=int)
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    ap.add_argument('--pool-dir', default=DEFAULT_POOL_DIR)
    ap.add_argument('--pool-override', action='append', default=[])
    ap.add_argument('--run-bandc', action='store_true')
    a = ap.parse_args()

    pool_files = resolve_pool_files(a.pool_override)
    print(f'extra_run host={platform.node()} cpu={TQ.cpu_model()} n_jobs={a.n_jobs} n_threads={N_THREADS} pool_dir={a.pool_dir}', flush=True)
    if a.verify_nocx:
        verify_nocx()
    if a.check_partition:
        check_partition(a.pool_dir, pool_files)
    if a.smoke:
        check_partition(a.pool_dir, pool_files)
        smoke_dir = os.path.join(HERE, 'smoke')
        run_units('rad-dino', [4, 16], [0], ['train_only'], a.n_jobs, smoke_dir, a.pool_dir, pool_files, run_bandc=a.run_bandc)
    elif a.task is not None:
        parts_dir = os.path.join(HERE, 'parts')
        run_task(a.task, a.n_jobs, parts_dir, a.pool_dir, pool_files, run_bandc=a.run_bandc)
    elif not (a.check_partition or a.verify_nocx):
        sys.exit('specify --check-partition, --verify-nocx, --smoke, or --task <0..161>')
    print('extra_run finished', flush=True)
