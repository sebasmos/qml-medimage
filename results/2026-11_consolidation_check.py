#!/usr/bin/env python
"""
2026-11_consolidation_check.py -- verify that the thin drivers + qml_exact reproduce the 2026-11 folders.

Two kinds of reference, column `reference`:
  stored_csv      : the folder's run.py is executed on a smoke cell (medsiglip-448, seed 0, q = 4; q = 6 for
                    effrank; q = 20 for scale whose grid starts at 20) and compared with the folder's stored CSV.
                    Caveat: qve/process.py::data_prepare_cv uses PCA(svd_solver='auto') = randomized SVD without
                    random_state, so the stored numbers themselves move between runs (see README).
  original_code   : the ORIGINAL scripts (now in <folder>/_original/, loaded by path with a redirect shim) and
                    qml_exact are given IDENTICAL inputs (same features F, same kernels, same labels) and their
                    outputs are compared.  This isolates the consolidation from the PCA randomness and must be
                    exact.

Tolerances: 1e-6 for SVM metrics (F1, accuracy, AUC, CV scores), 1e-9 for kernel quantities (g, s_K, eff rank,
KTA, concentration statistics, kernel entries).  Login node, 1 BLAS thread, q <= 6 (plus the O(q) MPS kernel
at q = 20).  Output: results/2026-11_consolidation_check.csv.
"""
import importlib
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
RES = os.path.join(REPO, 'results')
sys.path.insert(0, REPO)
warnings.filterwarnings('ignore')

TOL_SVM, TOL_KER = 1e-6, 1e-9
ROWS = []


# ----------------------------------------------------------------------------- redirect shim for the originals
_orig_spec = importlib.util.spec_from_file_location


def _redirect(name, path, *a, **k):
    if isinstance(path, str) and not os.path.exists(path) and '/results/2026-11_' in path:
        d, f = os.path.split(path)
        alt = os.path.join(d, '_original', f)
        if os.path.exists(alt):
            path = alt
    return _orig_spec(name, path, *a, **k)


importlib.util.spec_from_file_location = _redirect


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def orig(folder, script):
    return load(f'orig_{folder}_{script[:-3]}', os.path.join(RES, f'2026-11_{folder}', '_original', script))


def driver(folder):
    return load(f'run_{folder}', os.path.join(RES, f'2026-11_{folder}', 'run.py'))


def add(folder, quantity, reference, stored, reproduced, tol):
    s, r = float(stored), float(reproduced)
    d = abs(s - r)
    ROWS.append({'folder': folder, 'quantity': quantity, 'reference': reference, 'stored': s, 'reproduced': r,
                 'abs_diff': d, 'tol': tol, 'pass': bool(d <= tol)})
    print(f'  [{"ok " if d <= tol else "DIFF"}] {folder:18s} {quantity:60s} {s:.9g} vs {r:.9g} (|d|={d:.2e})', flush=True)


def smoke_dir(folder):
    d = os.path.join(RES, f'2026-11_{folder}', 'smoke_consolidation')
    os.makedirs(d, exist_ok=True)
    return d


def sel(df, **f):
    m = pd.Series(True, index=df.index)
    for k, v in f.items():
        m &= (df[k] == v)
    out = df[m]
    assert len(out) == 1, (f, len(out))
    return out.iloc[0]


# ============================================================================= Part A: run.py vs stored CSVs
def part_a():
    M, S, Q = 'medsiglip-448', 0, 4
    ref = 'stored_csv'

    print('\n== A: baselines', flush=True)
    out = driver('baselines').run(M, S, [Q], smoke_dir('baselines'), n_jobs=1)
    st = pd.read_csv(os.path.join(RES, '2026-11_baselines/all_baselines.csv'))
    for meth in ['svm_linear_bal', 'logreg_bal', 'svm_rbf_cv', 'hgb_bal']:
        for col in ['test_f1', 'test_accuracy']:
            add('baselines', f'{meth} q4 s0 {col}', ref, sel(st, model=M, seed=S, n_params=Q, method=meth)[col],
                sel(out, method=meth, n_params=Q)[col], TOL_SVM)

    print('\n== A: effrank', flush=True)
    er = driver('effrank')
    st = pd.read_csv(os.path.join(RES, '2026-11_effrank/effrank_all.csv'))
    for q in [4, 6]:
        out = er.run_q(q, [S], smoke_dir('effrank'))
        for k in ['quantum', 'linear', 'rbf_scale']:
            add('effrank', f'eff_rank {k} q{q} s0', ref, sel(st, q=q, seed=S, kernel=k)['eff_rank'],
                sel(out, kernel=k)['eff_rank'], TOL_KER)

    print('\n== A: balanced_qsvm', flush=True)
    bq = driver('balanced_qsvm')
    out = bq.run_balanced(M, Q, [S], os.path.join(smoke_dir('balanced_qsvm'), 'parts'))
    st_b = pd.read_csv(os.path.join(RES, '2026-11_balanced_qsvm/balanced_qsvm_all.csv'))
    st_a = pd.read_csv(os.path.join(RES, '2026-11_balanced_qsvm/repro_check.csv'))
    for col in ['test_f1', 'test_accuracy']:
        add('balanced_qsvm', f'A unweighted paper-scaling q4 s0 {col}', ref, sel(st_a, model=M, q=Q, seed=S)[col],
            sel(out, variant='unweighted')[col], TOL_SVM)
        add('balanced_qsvm', f'B balanced paper-scaling q4 s0 {col}', ref, sel(st_b, model=M, q=Q, seed=S)[col],
            sel(out, variant='balanced')[col], TOL_SVM)
    out = bq.run_scaling(M, Q, [S], os.path.join(smoke_dir('balanced_qsvm'), 'parts_scaling'))
    st = pd.read_csv(os.path.join(RES, '2026-11_balanced_qsvm/scaling_check_all.csv'))
    for sc in ['consistent', 'raw']:
        for v in ['unweighted', 'balanced']:
            for col in ['test_f1', 'test_accuracy']:
                add('balanced_qsvm', f'A2 {sc}/{v} q4 s0 {col}', ref, sel(st, model=M, q=Q, seed=S, scaling=sc, variant=v)[col],
                    sel(out, scaling=sc, variant=v)[col], TOL_SVM)

    print('\n== A: kernel_geometry', flush=True)
    kg = driver('kernel_geometry')
    d = smoke_dir('kernel_geometry')
    kg.run(M, Q, [S], d)
    tag = f'{M}_q{Q}'
    gd = pd.read_csv(os.path.join(d, f'{tag}_geometric_difference.csv'))
    st = pd.read_csv(os.path.join(RES, '2026-11_kernel_geometry/geometric_difference.csv'))
    for c in ['linear', 'rbf_scale']:
        for dr in ['C->Q', 'Q->C']:
            add('kernel_geometry', f'g {dr} {c} lambda_rel=1e-2 q4 s0', ref,
                sel(st, model=M, q=Q, seed=S, lambda_rel=0.01, direction=dr, classical_kernel=c)['g'],
                sel(gd, lambda_rel=0.01, direction=dr, classical_kernel=c)['g'], TOL_KER)
    mc = pd.read_csv(os.path.join(d, f'{tag}_model_complexity.csv'))
    st = pd.read_csv(os.path.join(RES, '2026-11_kernel_geometry/model_complexity.csv'))
    al = pd.read_csv(os.path.join(d, f'{tag}_alignment.csv'))
    st_al = pd.read_csv(os.path.join(RES, '2026-11_kernel_geometry/alignment.csv'))
    vk = pd.read_csv(os.path.join(d, f'{tag}_label_variance_topk.csv'))
    st_vk = pd.read_csv(os.path.join(RES, '2026-11_kernel_geometry/label_variance_topk.csv'))
    for k in ['quantum', 'linear', 'rbf_scale']:
        add('kernel_geometry', f's_K {k} lambda_rel=1e-2 q4 s0', ref,
            sel(st, model=M, q=Q, seed=S, lambda_rel=0.01, kernel=k)['s_K'], sel(mc, lambda_rel=0.01, kernel=k)['s_K'], TOL_KER)
        add('kernel_geometry', f'kta {k} q4 s0', ref, sel(st_al, model=M, q=Q, seed=S, kernel=k)['kta'],
            sel(al, kernel=k)['kta'], TOL_KER)
        add('kernel_geometry', f'v_k k=50 {k} q4 s0', ref, sel(st_vk, model=M, q=Q, seed=S, kernel=k, k=50)['v_k'],
            sel(vk, kernel=k, k=50)['v_k'], TOL_KER)
    lc = pd.read_csv(os.path.join(d, f'{tag}_learning_curves.csv'))
    st = pd.read_csv(os.path.join(RES, '2026-11_kernel_geometry/learning_curves.csv'))
    for clf in ['qsvm_unbal', 'qsvm_bal', 'linear_bal', 'rbf_bal']:
        for col in ['f1', 'accuracy']:
            add('kernel_geometry', f'learning curve n=all {clf} q4 s0 {col}', ref,
                sel(st, model=M, q=Q, seed=S, classifier=clf, n_train_label='all')[col],
                sel(lc, classifier=clf, n_train=lc.n_train.max())[col], TOL_SVM)

    print('\n== A: scale (q = 20, beta = 1; the folder grid starts at q = 20)', flush=True)
    sc = driver('scale')
    d = smoke_dir('scale')
    sc.run(M, 20, [S], d, workers=1, betas=['1'])
    out = pd.read_csv(os.path.join(d, f'{M}_q20.csv'))
    st = pd.read_csv(os.path.join(RES, '2026-11_scale/scale_all.csv'))
    row_s, row_o = sel(st, model=M, q_label='20', seed=S, beta_name='1'), out.iloc[0]
    for col in ['offdiag_mean', 'offdiag_median', 'offdiag_std', 'frac_below_1e-3', 'eff_rank', 'eig_min', 'eig_max',
                'g_rbf_to_Q', 'g_lin_to_Q', 'g_Q_to_rbf', 's_Q', 's_rbf', 'eff_rank_rbf']:
        add('scale', f'{col} q20 beta=1 s0', ref, row_s[col], row_o[col], TOL_KER)
    for col in ['qsvm_bal_test_f1', 'qsvm_bal_test_acc', 'qsvm_unbal_test_f1', 'qsvm_unbal_test_acc',
                'lin_bal_test_f1', 'rbf_bal_test_f1', 'qsvm_bal_train_f1']:
        add('scale', f'{col} q20 beta=1 s0', ref, row_s[col], row_o[col], TOL_SVM)

    print('\n== A: featuremap_screen', flush=True)
    fs = driver('featuremap_screen')
    d = smoke_dir('featuremap_screen')
    st = pd.read_csv(os.path.join(RES, '2026-11_featuremap_screen/screen_all.csv'))
    st_syn = pd.read_csv(os.path.join(RES, '2026-11_featuremap_screen/synthetic_all.csv'))
    for var in ['bsp_b1', 'zz_r1_b1', 'proj_bsp']:
        fs.run(M, var, Q, [S], d)
        out = pd.read_csv(os.path.join(d, f'{M}_{var}_q{Q}.csv')).iloc[0]
        syn = pd.read_csv(os.path.join(d, f'{M}_{var}_q{Q}_synthetic.csv'))
        row_s = sel(st, model=M, variant=var, q=Q, seed=S)
        for col in ['offdiag_mean', 'offdiag_sd', 'offdiag_frac_lt_1e-3', 'eff_rank', 'g_rbf_to_q', 'g_lin_to_q', 'g_q_to_rbf',
                    's_q', 's_rbf', 'kta_q', 'g_centred_rbf_to_q']:
            add('featuremap_screen', f'{var} {col} q4 s0', ref, row_s[col], out[col], TOL_KER)
        for col in ['qsvm_bal_f1', 'qsvm_bal_acc', 'rbf_bal_f1', 'lin_bal_f1', 'qsvm_unbal_f1']:
            add('featuremap_screen', f'{var} {col} q4 s0', ref, row_s[col], out[col], TOL_SVM)
        for lab in ['huang', 'top1']:
            a_, b_ = sel(st_syn, model=M, variant=var, q=Q, seed=S, label=lab), sel(syn, label=lab)
            add('featuremap_screen', f'{var} synthetic {lab} pos_frac q4 s0', ref, a_['pos_frac'], b_['pos_frac'], TOL_KER)
            add('featuremap_screen', f'{var} synthetic {lab} s_q q4 s0', ref, a_['s_q'], b_['s_q'], TOL_KER)
            add('featuremap_screen', f'{var} synthetic {lab} qsvm_cv_f1 q4 s0', ref, a_['qsvm_cv_f1'], b_['qsvm_cv_f1'], TOL_SVM)

    print('\n== A: tier3_labels', flush=True)
    t3 = driver('tier3_labels')
    d = smoke_dir('tier3_labels')
    t3.run_tier3(M, Q, [S], d, n_jobs=1)
    out = pd.read_csv(os.path.join(d, f'{M}_q{Q}.csv'))
    st = pd.read_csv(os.path.join(RES, '2026-11_tier3_labels/tier3_all.csv'))
    for meth in ['qsvm_tuned', 'rbf_tuned', 'linear_tuned', 'logreg_tuned']:
        for col in ['test_f1', 'test_accuracy', 'cv_f1']:
            add('tier3_labels', f'C {meth} q4 s0 {col}', ref, sel(st, model=M, q=Q, seed=S, method=meth)[col],
                sel(out, method=meth)[col], TOL_SVM)
        print(f'    hyperparams {meth}: stored={sel(st, model=M, q=Q, seed=S, method=meth)["hyperparams"]} '
              f'reproduced={sel(out, method=meth)["hyperparams"]}')
    st = pd.read_csv(os.path.join(RES, '2026-11_tier3_labels/labels_all.csv'))
    st_c = pd.read_csv(os.path.join(RES, '2026-11_tier3_labels/labels_complexity.csv'))
    for seed in [0, 1]:   # seed 1 exercises the dicom_id join from the rad-dino parquet
        t3.run_labels(M, Q, 'sex_F', [seed], d)
        out = pd.read_csv(os.path.join(d, f'{M}_q{Q}_sex_F.csv'))
        cx = pd.read_csv(os.path.join(d, f'{M}_q{Q}_sex_F_complexity.csv'))
        for meth in ['qsvm_bal', 'linear_bal', 'rbf_bal']:
            for col in ['test_f1', 'test_accuracy']:
                add('tier3_labels', f'G sex_F {meth} q4 s{seed} {col}', ref,
                    sel(st, model=M, q=Q, seed=seed, label='sex_F', method=meth)[col], sel(out, method=meth)[col], TOL_SVM)
        add('tier3_labels', f'G sex_F q4 s{seed} train_pos (label + split)', ref,
            sel(st, model=M, q=Q, seed=seed, label='sex_F', method='qsvm_bal')['train_pos'], out.iloc[0]['train_pos'], 0)
        for k in ['quantum', 'linear', 'rbf_scale']:
            add('tier3_labels', f'G sex_F s_K {k} q4 s{seed}', ref,
                sel(st_c, model=M, q=Q, seed=seed, label='sex_F', kernel=k)['s_K'], sel(cx, kernel=k)['s_K'], TOL_KER)

    print('\n== A: noise (exact kernel part; shots/noisy need the Aer parts)', flush=True)
    nz = driver('noise')
    d = smoke_dir('noise')
    nz.exact_only(Q, S, d)
    out = pd.read_csv(os.path.join(d, f'exact_q{Q}_s{S}.csv'))
    st_k = pd.read_csv(os.path.join(RES, '2026-11_noise/noise_kernels_stats.csv'))
    st_q = pd.read_csv(os.path.join(RES, '2026-11_noise/noise_qsvm_all.csv'))
    for col in ['train_offdiag_mean', 'test_mean', 'eff_rank_train']:
        add('noise', f'exact kernel {col} q4 s0 (400 train rows)', ref, sel(st_k, q=Q, seed=S, row='kernel', kernel='exact')[col],
            sel(out, row='kernel', kernel='exact')[col], TOL_KER)
    for meth in ['qsvm_bal_exact', 'svm_linear_bal', 'svm_rbf_bal']:
        for col in ['test_f1', 'test_accuracy']:
            add('noise', f'{meth} q4 s0 {col}', ref, sel(st_q, q=Q, seed=S, method=meth)[col], sel(out, method=meth)[col], TOL_SVM)


# ============================================================================= Part B: originals vs qml_exact, same inputs
def part_b():
    from qml_exact import data, geometry, kernels, svm, stats
    ref = 'original_code'
    M, S, Q = 'medsiglip-448', 0, 4

    _cb = load('orig_scripts_classical_baselines', os.path.join(REPO, 'scripts/classical_baselines_multiseed.py'))
    _ab = load('orig_scripts_aggregate_baselines', os.path.join(REPO, 'scripts/aggregate_baselines.py'))
    _er = orig('effrank', 'effrank_multiseed.py')
    _bq = orig('balanced_qsvm', 'balanced_qsvm_multiseed.py')
    _agb = orig('balanced_qsvm', 'aggregate_balanced.py')
    _kg = orig('kernel_geometry', 'kernel_geometry_multiseed.py')
    _sc = orig('scale', 'scale_regime_multiseed.py')
    _fs = orig('featuremap_screen', 'featuremap_screen.py')
    _t3 = orig('tier3_labels', 't3_common.py')
    _nz = orig('noise', 'noise_qsvm.py')

    print('\n== B: data', flush=True)
    path = data.model_path(M, S)
    add('data', 'find_input_file path equal', ref, 1.0, float(path == _cb.find_input_file(os.path.join(_cb.MODELS[M][0], f'seed_{S}'), _cb.MODELS[M][1])), 0)
    X, y, classes = data.load_xy(path)
    X2, y2, classes2 = _cb.load_xy(path)
    add('data', 'load_xy X max|d| (classical_baselines)', ref, 0.0, np.abs(X - X2).max(), 0)
    add('data', 'load_xy y mismatches (classical_baselines)', ref, 0.0, (y != y2).sum(), 0)
    X3, y3 = _er.load_xy(S)
    add('data', 'load_xy X max|d| (effrank glob loader)', ref, 0.0, np.abs(X - X3).max(), 0)
    X4, y4, _, _ = _kg.load_xy(M, S)
    add('data', 'load_xy X max|d| (kernel_geometry)', ref, 0.0, np.abs(X - X4).max(), 0)
    X5, y5, _, _ = _t3.load_xy_insurance(M, S)
    X5b, y5b, _, _ = data.load_xy_insurance(M, S)
    add('data', 'load_xy_insurance X max|d| + y mismatches (t3_common)', ref, 0.0, np.abs(X5 - X5b).max() + (y5 != y5b).sum(), 0)
    sp = data.split_like_qsvm(X, y, S)
    sp2 = _cb.split_like_qsvm(X, y, S)
    add('data', 'split_like_qsvm all six arrays equal', ref, 0.0, sum(float(np.abs(a - b).max()) for a, b in zip(sp, sp2)), 0)
    # same global RNG state -> identical randomized PCA in both pipelines
    np.random.seed(123); F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, Q, S)
    np.random.seed(123); F_tr2, F_te2, y_tr2, y_te2 = _kg.split_and_prepare(X, y, Q, S)
    add('data', 'split_and_prepare F_tr/F_te max|d| (kernel_geometry, seeded PCA)', ref, 0.0, max(np.abs(F_tr - F_tr2).max(), np.abs(F_te - F_te2).max()), 0)
    np.random.seed(123); F_tr3 = _er.split_and_prepare(X, y, Q, S)
    add('data', 'split_and_prepare F_tr max|d| (effrank, seeded PCA)', ref, 0.0, np.abs(F_tr - F_tr3).max(), 0)
    np.random.seed(123); F_full, F_full_te, _, _ = data.split_and_prepare(X, y, 'full', S)
    np.random.seed(123); F_full2, F_full_te2, _, _ = _sc.split_and_prepare(X, y, 'full', S)
    add('data', "split_and_prepare q='full' max|d| (scale)", ref, 0.0, max(np.abs(F_full - F_full2).max(), np.abs(F_full_te - F_full_te2).max()), 0)
    del F_full, F_full2, F_full_te, F_full_te2
    Xe, meta, _ = data.load_embeddings(M, 1)
    Xe2, meta2, _ = _t3.load_embeddings(M, 1)
    meta_j, src = data.attach_metadata(M, 1, meta)
    meta_j2, src2 = _t3.attach_metadata(M, 1, meta2)
    for lab in data.LABEL_LIST:
        ya, oka = data.make_label(meta_j, lab)
        yb, okb = _t3.make_label(meta_j2, lab)
        add('data', f'attach_metadata(seed 1 join) + make_label {lab} mismatches', ref, 0.0, (ya != yb).sum() + (oka != okb).sum(), 0)
    del Xe, Xe2

    print('\n== B: kernels', flush=True)
    psi = kernels.bsp_statevectors(F_tr)
    add('kernels', 'bsp_statevectors max|d| (effrank)', ref, 0.0, np.abs(psi - _er.bsp_statevectors(F_tr)).max(), TOL_KER)
    add('kernels', 'statevectors_chunked max|d| (kernel_geometry)', ref, 0.0, np.abs(kernels.statevectors_chunked(F_tr) - _kg.statevectors_chunked(F_tr)).max(), TOL_KER)
    Kq = kernels.quantum_kernel(F_tr)
    add('kernels', 'quantum_kernel train Gram max|d| (effrank)', ref, 0.0, np.abs(Kq - _er.quantum_kernel(F_tr)).max(), TOL_KER)
    Ktr, Kte = kernels.quantum_kernels(F_tr, F_te)
    Ktr2, Kte2 = _bq.quantum_kernels(F_tr, F_te)
    add('kernels', 'quantum_kernels K_train max|d| (balanced_qsvm)', ref, 0.0, np.abs(Ktr - Ktr2).max(), TOL_KER)
    add('kernels', 'quantum_kernels K_test max|d| (balanced_qsvm)', ref, 0.0, np.abs(Kte - Kte2).max(), TOL_KER)
    Ktr3, Kte3 = _t3.quantum_kernels(F_tr, F_te, beta=0.5)
    Ktr3b, Kte3b = kernels.quantum_kernels(F_tr, F_te, beta=0.5)
    add('kernels', 'quantum_kernels beta=0.5 max|d| train+test (t3_common)', ref, 0.0, max(np.abs(Ktr3 - Ktr3b).max(), np.abs(Kte3 - Kte3b).max()), TOL_KER)
    psi_te = kernels.statevectors_chunked(F_te)
    add('kernels', 'fidelity_kernel test x train max|d| (kernel_geometry)', ref, 0.0, np.abs(kernels.fidelity_kernel(psi_te, psi) - _kg.fidelity_kernel(psi_te, psi)).max(), TOL_KER)
    ak, g1 = kernels.all_kernels(F_tr, F_te)
    ak2, g2 = _kg.all_kernels(F_tr, F_te)
    add('kernels', 'all_kernels gamma_scale', ref, g2, g1, TOL_KER)
    for k in ['quantum', 'linear', 'rbf_scale']:
        add('kernels', f'all_kernels {k} train+test max|d|', ref, 0.0, max(np.abs(ak[k][0] - ak2[k][0]).max(), np.abs(ak[k][1] - ak2[k][1]).max()), TOL_KER)
    Km = kernels.mps_kernel(F_tr, F_tr, round8=False)
    add('kernels', 'mps_kernel q4 unrounded max|d| (scale)', ref, 0.0, np.abs(Km - _sc.mps_kernel(F_tr, F_tr, round8=False)).max(), TOL_KER)
    add('kernels', 'mps_kernel q4 vs exact statevector Gram (unrounded)', ref, 0.0, np.abs(Km - kernels.gram_abs2(psi, psi)).max(), TOL_KER)
    add('kernels', 'mps_kernel q4 workers=2 == workers=1', ref, 0.0, np.abs(Km - kernels.mps_kernel(F_tr, F_tr, workers=2, round8=False)).max(), 0)
    np.random.seed(7); F20, F20te, _, _ = data.split_and_prepare(X, y, 20, S)
    Km20 = kernels.mps_kernel(F20te, F20, round8=True)
    add('kernels', 'mps_kernel q20 test x train max|d| (scale)', ref, 0.0, np.abs(Km20 - _sc.mps_kernel(F20te, F20, round8=True)).max(), TOL_KER)
    psi20 = kernels.statevectors_chunked(F20[:64]); psi20te = kernels.statevectors_chunked(F20te[:64])
    add('kernels', 'mps_kernel q20 vs exact statevector (64 x 64 block, unrounded)', ref, 0.0,
        np.abs(kernels.mps_kernel(F20te[:64], F20[:64], round8=False) - kernels.gram_abs2(psi20te, psi20)).max(), TOL_KER)
    del psi20, psi20te, F20, F20te, Km20
    for n in [16, 20, 128]:
        for b in kernels.BETAS:
            add('kernels', f'beta_value {b} n={n}', ref, _sc.beta_value(b, n), kernels.beta_value(b, n), 0)
    for var in kernels.VARIANTS:
        a_tr, a_te, ex = kernels.featuremap_kernels(var, F_tr, F_te)
        b_tr, b_te, ex2 = _fs.quantum_kernels(var, F_tr, F_te)
        add('kernels', f'featuremap_kernels {var[0]} train+test max|d| (screen)', ref, 0.0, max(np.abs(a_tr - b_tr).max(), np.abs(a_te - b_te).max()), TOL_KER)
        for k_ in ex:
            add('kernels', f'featuremap_kernels {var[0]} {k_}', ref, ex2[k_], ex[k_], TOL_KER)
    sim, sim2 = kernels.Sim(Q), _fs.Sim(Q)
    add('kernels', 'Sim.bloch max|d| (screen)', ref, 0.0, np.abs(sim.bloch(psi[:300]) - sim2.bloch(psi[:300])).max(), TOL_KER)
    add('kernels', 'validate_vs_saved note equal (kernel_geometry)', ref, 1.0, float(kernels.validate_vs_saved(M, Q, S, Ktr, Kte) == _kg.validate_vs_saved(M, Q, S, Ktr, Kte)), 0)

    print('\n== B: geometry', flush=True)
    N = len(y_tr)
    y_pm = (2 * y_tr - 1).astype(np.float64)
    lam = 1e-2 * N
    Kr, Kl = ak['rbf_scale'][0], ak['linear'][0]
    for name, K in [('quantum', Ktr), ('linear', Kl), ('rbf_scale', Kr)]:
        add('geometry', f'eff_rank {name}', ref, _er.eff_rank(K), geometry.eff_rank(K), TOL_KER)
        add('geometry', f'trace_normalise {name} max|d|', ref, 0.0, np.abs(geometry.trace_normalise(K) - _kg.trace_normalise(K)).max(), TOL_KER)
    eig = {k: geometry.eigh_trace_normalised(K) for k, K in [('quantum', Ktr), ('linear', Kl), ('rbf_scale', Kr)]}
    for c in ['linear', 'rbf_scale']:
        wC, VC = eig[c]; wQ, VQ = eig['quantum']
        add('geometry', f'geometric_difference C->Q {c}', ref, _kg.geometric_difference(wC, VC, wQ, VQ, lam), geometry.geometric_difference(wC, VC, wQ, VQ, lam), TOL_KER)
        add('geometry', f'geometric_difference Q->C {c}', ref, _kg.geometric_difference(wQ, VQ, wC, VC, lam), geometry.geometric_difference(wQ, VQ, wC, VC, lam), TOL_KER)
    for k in eig:
        a_, b_ = _kg.model_complexity(*eig[k], y_pm, lam), geometry.model_complexity(*eig[k], y_pm, lam)
        add('geometry', f'model_complexity s_K {k}', ref, a_[0], b_[0], TOL_KER)
        add('geometry', f'model_complexity s_simple {k}', ref, a_[1], b_[1], TOL_KER)
        ka, va = _kg.kta_and_label_variance(ak[k][0], y_pm)
        kb, vb = geometry.kta_and_label_variance(ak[k][0], y_pm)
        add('geometry', f'kta {k}', ref, ka, kb, TOL_KER)
        add('geometry', f'label variance v_k (k=1..50) max|d| {k}', ref, 0.0, np.abs(va - vb).max(), TOL_KER)
    ca, cb = _fs.concentration(Ktr), geometry.concentration(Ktr)
    for k_ in ca:
        add('geometry', f'concentration {k_} (screen)', ref, ca[k_], cb[k_], TOL_KER)
    Kraw = kernels.gram_abs2(psi, psi)
    ca, cb = _sc.concentration(Ktr, Kraw), geometry.concentration_full(Ktr, Kraw)
    for k_ in ca:
        add('geometry', f'concentration_full {k_} (scale)', ref, ca[k_], cb[k_], TOL_KER)
    ga, gb = _fs.geometry_block(eig, y_pm, lam, ''), geometry.geometry_block(eig, y_pm, lam, '')
    for k_ in ga:
        add('geometry', f'geometry_block {k_} (screen)', ref, ga[k_], gb[k_], TOL_KER)
    sa, sb = _fs.synthetic_labels(Ktr, Kr, 1e-2), geometry.synthetic_labels(Ktr, Kr, 1e-2)
    add('geometry', 'synthetic_labels huang label mismatches', ref, 0.0, (sa['huang'] != sb['huang']).sum(), 0)
    add('geometry', 'synthetic_labels top1 label mismatches', ref, 0.0, (sa['top1'] != sb['top1']).sum(), 0)
    add('geometry', 'synthetic_labels huang_top_eig', ref, sa['huang_top_eig'], sb['huang_top_eig'], TOL_KER)
    add('geometry', 'synthetic_labels g_centred_rbf_to_q', ref, sa['g_centred_rbf_to_q'], sb['g_centred_rbf_to_q'], TOL_KER)

    print('\n== B: svm', flush=True)
    tr = float(np.trace(Ktr))
    for cw in [None, 'balanced']:
        a_, b_ = _bq.fit_eval(Ktr / tr, y_tr, Kte, y_te, S, cw), svm.fit_eval_proba(Ktr / tr, y_tr, Kte, y_te, S, cw)
        for k_ in ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'auc_proba', 'auc_decision', 'n_pred_pos', 'collapse', 'n_sv']:
            add('svm', f'fit_eval_proba cw={cw} {k_} (balanced_qsvm)', ref, a_[k_], b_[k_], TOL_SVM)
        a_, b_ = _sc.fit_eval(Ktr, y_tr, Kte, y_te, cw), svm.fit_eval_raw(Ktr, y_tr, Kte, y_te, cw)
        for k_ in a_:
            add('svm', f'fit_eval_raw cw={cw} {k_} (scale)', ref, a_[k_], b_[k_], TOL_SVM)
        a_, b_ = _fs.fit_svc(Ktr, y_tr, Kte, y_te, cw is not None), svm.fit_svc(Ktr, y_tr, Kte, y_te, cw is not None)
        for k_ in a_:
            add('svm', f'fit_svc balanced={cw is not None} {k_} (screen)', ref, a_[k_], b_[k_], TOL_SVM)
    a_, b_ = _fs.cv_svc(Ktr, y_tr, seed=S), svm.cv_svc(Ktr, y_tr, seed=S)
    for i, k_ in enumerate(['f1', 'acc', 'auc']):
        add('svm', f'cv_svc {k_} (screen)', ref, a_[i], b_[i], TOL_SVM)
    for C in [0.1, 1, 100]:
        a_, b_ = _t3.fit_precomputed(Ktr, y_tr, Kte, y_te, C, S), svm.fit_precomputed(Ktr, y_tr, Kte, y_te, C, S)
        for k_ in ['test_f1', 'test_accuracy', 'test_auc_decision', 'n_pred_pos', 'collapse', 'n_sv']:
            add('svm', f'fit_precomputed C={C} {k_} (t3_common)', ref, a_[k_], b_[k_], TOL_SVM)
    from sklearn.model_selection import StratifiedKFold
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=S).split(F_tr, y_tr))
    a_, b_ = _t3.cv_f1_precomputed(Ktr, y_tr, folds, [0.1, 1, 10]), svm.cv_f1_precomputed(Ktr, y_tr, folds, [0.1, 1, 10])
    for C in a_:
        add('svm', f'cv_f1_precomputed C={C} (t3_common)', ref, a_[C], b_[C], TOL_SVM)
    a_, b_ = _nz.fit_precomputed(Ktr, y_tr, Kte, y_te, S), svm.fit_balanced_precomputed(Ktr, y_tr, Kte, y_te, S)
    for k_ in a_:
        add('svm', f'fit_balanced_precomputed {k_} (noise)', ref, a_[k_], b_[k_], TOL_SVM)
    for kern_ in ['linear', 'rbf']:
        a_, b_ = _nz.fit_features(kern_, F_tr, y_tr, F_te, y_te, S), svm.fit_balanced_features(kern_, F_tr, y_tr, F_te, y_te, S)
        for k_ in a_:
            add('svm', f'fit_balanced_features {kern_} {k_} (noise)', ref, a_[k_], b_[k_], TOL_SVM)
    la = pd.DataFrame(_kg.learning_curves(ak2, y_tr, y_te, M, Q, S))
    lb = pd.DataFrame(svm.learning_curves(ak, y_tr, y_te, M, Q, S))
    for col in ['f1', 'accuracy', 'auc', 'n_pred_pos', 'n_train', 'n_pos_train']:
        add('svm', f'learning_curves {col} max|d| over {len(la)} rows (kernel_geometry)', ref, 0.0, np.abs(la[col].to_numpy(float) - lb[col].to_numpy(float)).max(), TOL_SVM)
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    Xtr_, ytr_, _, _, Xte_, yte_ = sp
    ra = _cb.fit_eval('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=S), F_tr, ytr_, F_te, yte_)
    rb = svm.fit_eval_classical('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=S), F_tr, ytr_, F_te, yte_)
    for k_ in ['test_accuracy', 'test_f1', 'test_auc', 'n_pred_pos']:
        add('svm', f'fit_eval_classical svm_linear_bal {k_} same features (classical_baselines)', ref, ra[k_], rb[k_], TOL_SVM)
    sc_ = StandardScaler().fit(Xtr_)
    ra = _cb.fit_eval('svm_linear_full', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=S),
                      sc_.transform(Xtr_), ytr_, sc_.transform(Xte_), yte_)
    rb = svm.full_embedding_ceiling(Xtr_, ytr_, Xte_, yte_, S)
    for k_ in ['test_accuracy', 'test_f1', 'test_auc', 'n_pred_pos']:
        add('svm', f'full_embedding_ceiling {k_} (classical_baselines)', ref, ra[k_], rb[k_], TOL_SVM)
    # classical_baselines_for_q on the same (seeded) features as the original run_one_q
    np.random.seed(11); ra = pd.DataFrame(_cb.run_one_q(Q, Xtr_, ytr_, Xte_, yte_, S, 1))
    np.random.seed(11); Fa, Fb = data.prepare_features(Q, Xtr_, Xte_)
    rb = pd.DataFrame(svm.classical_baselines_for_q(Fa, ytr_, Fb, yte_, Q, S, 1))
    for meth in ['svm_linear_bal', 'logreg_bal', 'svm_rbf_cv', 'hgb_bal']:
        for k_ in ['test_f1', 'test_accuracy', 'test_auc']:
            add('svm', f'classical_baselines_for_q {meth} {k_} seeded PCA (classical_baselines)', ref,
                sel(ra, method=meth)[k_], sel(rb, method=meth)[k_], TOL_SVM)
        add('svm', f'classical_baselines_for_q {meth} hyperparams equal', ref, 1.0, float(sel(ra, method=meth)['hyperparams'] == sel(rb, method=meth)['hyperparams']), 0)

    print('\n== B: stats', flush=True)
    rng_a, rng_b = np.random.RandomState(42), np.random.RandomState(42)
    a = np.array([0.51, 0.55, 0.48, 0.60, 0.52, 0.49, 0.53, 0.58, 0.50, 0.54])
    b = np.array([0.50, 0.56, 0.47, 0.58, 0.52, 0.51, 0.52, 0.55, 0.49, 0.53])
    pa, pb = _ab.paired_bootstrap(a, b, 10000, rng_a), stats.paired_bootstrap(a, b, 10000, rng_b)
    for k_ in pa:
        add('stats', f'paired_bootstrap {k_} (aggregate_baselines)', ref, pa[k_], pb[k_], 0)
    rng_a, rng_b = np.random.RandomState(42), np.random.RandomState(42)
    pa, pb = _agb.paired_bootstrap(a, b, 10000, rng_a), stats.paired_bootstrap(a, b, 10000, rng_b)
    for k_ in pa:
        add('stats', f'paired_bootstrap {k_} (aggregate_balanced)', ref, pa[k_], pb[k_], 0)
    sa, sb = _agb.signflip_p(a, b), stats.signflip_p(a, b)
    add('stats', 'signflip_p one-sided', ref, sa[0], sb[0], 0)
    add('stats', 'signflip_p two-sided', ref, sa[1], sb[1], 0)


if __name__ == '__main__':
    t0 = time.time()
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'a'):
        part_a()
    if which in ('all', 'b'):
        part_b()
    df = pd.DataFrame(ROWS)
    dest = os.path.join(RES, '2026-11_consolidation_check.csv' if which == 'all' else f'2026-11_consolidation_check_{which}.csv')
    df.to_csv(dest, index=False)
    print(f'\n{len(df)} rows, {int(df["pass"].sum())} pass, {int((~df["pass"]).sum())} differ; wrote {dest} ({time.time() - t0:.0f}s)')
    print(df.groupby(['reference', 'pass']).size())
