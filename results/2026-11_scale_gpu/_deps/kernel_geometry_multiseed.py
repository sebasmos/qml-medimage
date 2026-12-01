#!/usr/bin/env python
"""
kernel_geometry_multiseed.py -- D (geometric difference / model complexity),
E (learning curves) and F (kernel-target alignment) for the QML-MedImage
quantum kernel vs linear and RBF kernels on the same preprocessed features.

One invocation = one (model, q), seeds 0-9.  Writes five CSVs to --out:
  <model>_q<q>_geometric_difference.csv
  <model>_q<q>_model_complexity.csv
  <model>_q<q>_learning_curves.csv
  <model>_q<q>_alignment.csv
  <model>_q<q>_label_variance_topk.csv

Pipeline per seed (identical to scripts/classical_baselines_multiseed.py and
results/2026-11_effrank/effrank_multiseed.py):
  parquet -> float32 embeddings, LabelEncoder on new_insurance_type
  (Medicaid_Medicare = 0, Private = 1 = positive, ~30 %)
  -> 80/10/10 stratified split (train_test_split, random_state=seed)
  -> qve/process.py::data_prepare_cv(q, X_train, X_test)  (StandardScaler, PCA-q,
     MinMax to [-1, 1] fitted on train+test, fix_leakage=False)
Kernels (train x train and test x train) on the resulting angle features F:
  quantum  : |<psi(x)|psi(y)>|^2 of qve.core.make_bsp, exact statevector
             (effrank_multiseed.bsp_statevectors), rounded to 8 dp, unit diagonal
  linear   : F F^T
  rbf_scale: exp(-gamma ||x-y||^2), gamma = 1 / (q * F_train.var())  (sklearn 'scale')

D. Huang et al. 2021 (Nat. Commun. 12, 2631).  All kernels first normalised to
   Tr K = N.  g(K_A -> K_B) = sqrt( || sqrt(K_B) (K_A + lam I)^-1 sqrt(K_B) ||_2 ),
   lam = lambda_rel * N, lambda_rel in {1e-3, 1e-2, 1e-1, 1}; both directions.
   Model complexity for y in {-1, +1}:
     s_K      = y^T (K + lam I)^-1 K (K + lam I)^-1 y
     s_simple = y^T (K + lam I)^-1 y
E. Learning curves: stratified subsamples of the training rows (n in
   {50, 100, 200, 400, 800, all}, 3 draws for n < all), Gram sub-matrices of the
   *raw* (un-normalised) kernels, SVC(kernel='precomputed', C=1), test metrics on
   the fixed test split: minority (Private) F1, accuracy, AUC of decision_function.
F. Centred kernel-target alignment (Cortes et al. 2012) and label variance
   captured by the top-k eigenvectors of the centred kernel, k = 1..50.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.linalg as sla
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
BASE = '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings'
MODELS = {
    'medsiglip-448':   (f'{BASE}/medsiglip-448-embeddings/20-seeds', 'data_type9'),
    'rad-dino':        (f'{BASE}/rad-dino-embeddings/20-seeds', 'data_type9'),
    'vit-patch32-cls': (f'{BASE}/vit-base-patch32-224-embeddings/20-seeds', 'data_type9+cls_embedding'),
}
MODEL_LIST = list(MODELS)
Q_LIST = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
LAMBDA_REL = [1e-3, 1e-2, 1e-1, 1.0]
N_TRAIN_GRID = [50, 100, 200, 400, 800]
N_DRAWS = 3
TOPK = 50
KERNELS = ['quantum', 'linear', 'rbf_scale']
CLASSICAL = ['linear', 'rbf_scale']
CLASSIFIERS = [  # name, kernel, class_weight
    ('qsvm_unbal', 'quantum', None),
    ('qsvm_bal', 'quantum', 'balanced'),
    ('linear_bal', 'linear', 'balanced'),
    ('rbf_bal', 'rbf_scale', 'balanced'),
]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# validated CPU implementation of the paper's kernel + the repo preprocessing
_effrank = load_module('effrank_multiseed', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'effrank_multiseed.py'))  # _deps copy: sibling file (only edit vs _original)
bsp_statevectors = _effrank.bsp_statevectors
data_prepare_cv = _effrank.data_prepare_cv


# ------------------------------------------------------------------ data
def find_input_file(seed_dir, data_filter):
    parts = data_filter.split('+')
    files = sorted(os.path.join(seed_dir, fn) for fn in os.listdir(seed_dir)
                   if fn.endswith('.parquet') and all(p in fn for p in parts))
    if len(files) != 1:
        raise FileNotFoundError(f'expected one file in {seed_dir} matching {data_filter}, got {files}')
    return files[0]


def load_xy(model, seed):
    base_dir, data_filter = MODELS[model]
    path = find_input_file(os.path.join(base_dir, f'seed_{seed}'), data_filter)
    df = pd.read_parquet(path)
    col = next(c for c in ['new_insurance_type', 'insurance', 'insurance_type'] if c in df.columns)
    df = df[[col, 'embedding']].dropna(subset=[col, 'embedding']).copy()
    le = LabelEncoder()
    y = le.fit_transform(df[col].astype(str).values)
    assert len(le.classes_) == 2, le.classes_
    X = np.stack([np.asarray(e, dtype=np.float32) for e in df['embedding'].values]).reshape(len(df), -1)
    return X, y, le.classes_.tolist(), os.path.basename(path)


def split_and_prepare(X, y, q, seed):
    """Paper split (80/10/10 stratified, random_state=seed) + data_prepare_cv(q, train, test)."""
    idx = np.arange(len(X))
    X_tr, X_tmp, y_tr, y_tmp, _, _ = train_test_split(X, y, idx, test_size=0.2, stratify=y, random_state=seed)
    _, X_te, _, y_te, _, _ = train_test_split(X_tmp, y_tmp, np.arange(len(X_tmp)), test_size=0.5,
                                              stratify=y_tmp, random_state=seed)
    F_tr, F_te = data_prepare_cv(q, X_tr, X_te, fix_leakage=False, pi_angles=False)
    return (np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64),
            np.asarray(y_tr), np.asarray(y_te))


# ------------------------------------------------------------------ kernels
def statevectors_chunked(F, rows=256):
    S, n = F.shape
    psi = np.empty((S, 2 ** n), dtype=np.complex128)
    for a in range(0, S, rows):
        psi[a:a + rows] = bsp_statevectors(F[a:a + rows])
    return psi


def fidelity_kernel(psi_a, psi_b, chunk=256, unit_diag=False):
    """|<psi_a_i|psi_b_j>|^2, rounded to 8 dp like qve/core.py::get_kernel_matrix."""
    K = np.empty((psi_a.shape[0], psi_b.shape[0]), dtype=np.float64)
    for a in range(0, psi_a.shape[0], chunk):
        G = psi_a[a:a + chunk].conj() @ psi_b.T
        K[a:a + chunk] = np.abs(G) ** 2
    K = np.round(K, 8)
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


def all_kernels(F_tr, F_te):
    psi_tr = statevectors_chunked(F_tr)
    psi_te = statevectors_chunked(F_te)
    Kq_tr = fidelity_kernel(psi_tr, psi_tr, unit_diag=True)
    Kq_te = fidelity_kernel(psi_te, psi_tr)
    del psi_tr, psi_te
    gamma = 1.0 / (F_tr.shape[1] * F_tr.var())
    return {
        'quantum': (Kq_tr, Kq_te),
        'linear': (F_tr @ F_tr.T, F_te @ F_tr.T),
        'rbf_scale': (rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma)),
    }, gamma


def trace_normalise(K):
    return K * (K.shape[0] / np.trace(K))


# ------------------------------------------------------------------ D
def geometric_difference(wA, VA, wB, VB, lam):
    """g(K_A -> K_B) = sqrt(|| sqrt(K_B) (K_A + lam I)^-1 sqrt(K_B) ||_2), from eigendecompositions."""
    N = len(wA)
    sqrtB = (VB * np.sqrt(np.clip(wB, 0.0, None))) @ VB.T
    invA = (VA / (np.clip(wA, 0.0, None) + lam)) @ VA.T
    M = sqrtB @ invA @ sqrtB
    M = 0.5 * (M + M.T)
    top = sla.eigh(M, eigvals_only=True, subset_by_index=[N - 1, N - 1])[0]
    return float(np.sqrt(max(top, 0.0)))


def model_complexity(w, V, y_pm, lam):
    a = V.T @ y_pm
    w = np.clip(w, 0.0, None)
    s_K = float(np.sum(a ** 2 * w / (w + lam) ** 2))        # y^T (K+lam)^-1 K (K+lam)^-1 y
    s_simple = float(np.sum(a ** 2 / (w + lam)))             # y^T (K+lam)^-1 y
    return s_K, s_simple


# ------------------------------------------------------------------ F
def kta_and_label_variance(K, y_pm, topk=TOPK):
    yc = y_pm - y_pm.mean()
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    Kc = 0.5 * (Kc + Kc.T)
    yy = float(yc @ yc)
    kta = float(yc @ Kc @ yc) / (np.linalg.norm(Kc) * yy)          # <K_c, y_c y_c^T>_F / (||K_c||_F ||y_c y_c^T||_F)
    w, V = sla.eigh(Kc)
    order = np.argsort(w)[::-1][:topk]
    coeff = (V[:, order].T @ yc) ** 2
    v_k = np.cumsum(coeff) / yy
    return kta, v_k


# ------------------------------------------------------------------ E
def learning_curves(kernels, y_tr, y_te, model, q, seed):
    rows = []
    N = len(y_tr)
    idx_all = np.arange(N)
    for n in N_TRAIN_GRID + ['all']:
        draws = range(N_DRAWS) if n != 'all' else [0]
        for d in draws:
            if n == 'all':
                sub = idx_all
            else:
                sub, _ = train_test_split(idx_all, train_size=n, stratify=y_tr, random_state=d)
                sub = np.sort(sub)
            n_tr = len(sub)
            for cname, kname, cw in CLASSIFIERS:
                Ktr, Kte = kernels[kname]
                clf = SVC(kernel='precomputed', C=1.0, class_weight=cw)
                clf.fit(Ktr[np.ix_(sub, sub)], y_tr[sub])
                dec = clf.decision_function(Kte[:, sub])
                pred = clf.predict(Kte[:, sub])
                rows.append({'model': model, 'q': q, 'seed': seed, 'draw': d, 'n_train': n_tr,
                             'n_pos_train': int(y_tr[sub].sum()), 'classifier': cname,
                             'f1': float(f1_score(y_te, pred, pos_label=1, zero_division=0)),
                             'accuracy': float(accuracy_score(y_te, pred)),
                             'auc': float(roc_auc_score(y_te, dec)),
                             'n_pred_pos': int(pred.sum()), 'n_test': len(y_te), 'n_pos_test': int(y_te.sum())})
    return rows


# ------------------------------------------------------------------ driver
def validate_vs_saved(model, q, seed, Kq_tr, Kq_te):
    notes = []
    base = os.path.join(REPO, 'tests/save_kernels', model, 'data_type9', f'q{q}', f'seed_{seed}', 'kernels')
    for fn, K in [('K_quantum_train_full.npy', Kq_tr), ('K_quantum_test_full.npy', Kq_te)]:
        p = os.path.join(base, fn)
        if os.path.exists(p):
            ref = np.load(p)
            if ref.shape == K.shape:
                notes.append(f'{fn}:maxabsdiff={np.abs(ref - K).max():.2e}')
            else:
                notes.append(f'{fn}:shape_mismatch{ref.shape}vs{K.shape}')
    return ';'.join(notes)


def run(model, q, seeds, out_dir):
    gd_rows, mc_rows, lc_rows, al_rows, vk_rows = [], [], [], [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = load_xy(model, seed)
        F_tr, F_te, y_tr, y_te = split_and_prepare(X, y, q, seed)
        del X
        N = len(y_tr)
        y_pm = (2 * y_tr - 1).astype(np.float64)              # Private (class 1) = +1
        kernels, gamma = all_kernels(F_tr, F_te)
        note = validate_vs_saved(model, q, seed, *kernels['quantum'])
        t_k = time.time() - t0

        # ---- D: trace-normalised kernels, eigendecompositions
        eig = {}
        for k in KERNELS:
            Kn = trace_normalise(kernels[k][0])
            w, V = sla.eigh(Kn)
            eig[k] = (w, V)
        for lr in LAMBDA_REL:
            lam = lr * N
            for c in CLASSICAL:
                wC, VC = eig[c]
                wQ, VQ = eig['quantum']
                g_cq = geometric_difference(wC, VC, wQ, VQ, lam)   # g(K_C -> K_Q)
                g_qc = geometric_difference(wQ, VQ, wC, VC, lam)   # g(K_Q -> K_C)
                for direction, g in [('C->Q', g_cq), ('Q->C', g_qc)]:
                    gd_rows.append({'model': model, 'q': q, 'seed': seed, 'lambda_rel': lr, 'lambda': lam,
                                    'direction': direction, 'classical_kernel': c, 'g': g, 'N': N,
                                    'sqrtN': float(np.sqrt(N))})
            for k in KERNELS:
                s_K, s_simple = model_complexity(*eig[k], y_pm, lam)
                mc_rows.append({'model': model, 'q': q, 'seed': seed, 'lambda_rel': lr, 'lambda': lam,
                                'kernel': k, 's_K': s_K, 's_simple': s_simple, 'N': N})
        del eig
        t_d = time.time() - t0 - t_k

        # ---- F
        for k in KERNELS:
            kta, v_k = kta_and_label_variance(kernels[k][0], y_pm)
            al_rows.append({'model': model, 'q': q, 'seed': seed, 'kernel': k, 'kta': kta, 'N': N})
            for i, v in enumerate(v_k, start=1):
                vk_rows.append({'model': model, 'q': q, 'seed': seed, 'kernel': k, 'k': i, 'v_k': float(v)})
        t_f = time.time() - t0 - t_k - t_d

        # ---- E
        lc_rows += learning_curves(kernels, y_tr, y_te, model, q, seed)
        t_e = time.time() - t0 - t_k - t_d - t_f

        g01 = {r['classical_kernel']: r['g'] for r in gd_rows
               if r['seed'] == seed and r['lambda_rel'] == 1e-2 and r['direction'] == 'C->Q'}
        kta_s = {r['kernel']: r['kta'] for r in al_rows if r['seed'] == seed}
        print(f'{model} q={q} seed={seed} file={fname} classes={classes} N={N} n_test={len(y_te)} '
              f'pos_train={int(y_tr.sum())} gamma={gamma:.4g} '
              f'g(lin->Q)={g01["linear"]:.3f} g(rbf->Q)={g01["rbf_scale"]:.3f} '
              f'KTA q/lin/rbf={kta_s["quantum"]:.4f}/{kta_s["linear"]:.4f}/{kta_s["rbf_scale"]:.4f} '
              f'{note} [kernels {t_k:.0f}s, D {t_d:.0f}s, F {t_f:.0f}s, E {t_e:.0f}s]', flush=True)
        del kernels

    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_q{q}'
    mc = pd.DataFrame(mc_rows)
    pd.DataFrame(gd_rows).to_csv(os.path.join(out_dir, f'{tag}_geometric_difference.csv'), index=False)
    mc.to_csv(os.path.join(out_dir, f'{tag}_model_complexity.csv'), index=False)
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
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_kernel_geometry/parts'))
    a = ap.parse_args()
    if a.index is not None:
        a.model = MODEL_LIST[a.index // len(Q_LIST)]
        a.q = Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --model and --q, or --index')
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(',')]
    run(a.model, a.q, seeds, a.out)
