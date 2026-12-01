#!/usr/bin/env python
"""
Effective rank (Shannon, exp(entropy of trace-normalised eigenvalues)) of the
training Gram matrix for MedSigLIP-448 / DT9, seeds 0-9, one consistent
definition and one consistent kernel source.

Pipeline per seed (identical to scripts/qsvm_cuda_embeddings_insurance.py):
  * load parquet, embeddings as float32, LabelEncoder on the insurance column
  * train_test_split 80/20 stratified (random_state=seed), then 50/50 val/test
  * qve/process.py::data_prepare_cv(q, X_train, X_test)  -> StandardScaler,
    PCA-q, MinMaxScaler to [-1, 1] fitted on train+test (fix_leakage=False),
    i.e. the "train_full" features used for the paper's test evaluation and for
    the saved K_quantum_train_full.npy matrices.
Kernels on the 1,896 training rows:
  * quantum : |<psi(x)|psi(y)>|^2 for the qve.core.make_bsp circuit
              (H, Rz(x) Ry(x), CX chain, Rz(x)); computed as an exact
              statevector instead of the cuTensorNet contraction, then
              rounded to 8 dp with unit diagonal exactly as
              qve/core.py::get_kernel_matrix does. Validated against the saved
              seed-0 kernels (tests/save_kernels/.../K_quantum_train_full.npy).
  * linear  : X X^T on the same features
  * rbf     : sklearn rbf_kernel, gamma = 'scale' = 1 / (q * X.var())
eff_rank : scripts/rbf_rank_matched_multiseed.py::eff_rank (loaded from file).
"""
import argparse
import glob
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
DATA_DIR = ('/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/'
            'medsiglip-448-embeddings/20-seeds')
SAVED_KERNELS = os.path.join(REPO, 'tests/save_kernels/medsiglip-448/data_type9')
MODEL = 'medsiglip-448'


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# repo functions, loaded from their files (qve/__init__ would import cuquantum)
data_prepare_cv = load_module('qve_process', 'qve/process.py').data_prepare_cv
eff_rank = load_module('rbf_rank_matched_multiseed', 'scripts/rbf_rank_matched_multiseed.py').eff_rank


def load_xy(seed):
    files = sorted(glob.glob(os.path.join(DATA_DIR, f'seed_{seed}', 'data_type9*.parquet')))
    files = [f for f in files if 'cls' not in f and 'gap' not in f] or files
    df = pd.read_parquet(files[0])
    df['emb_array'] = df['embedding'].apply(lambda x: np.array(x, dtype=np.float32))
    col = next(c for c in ['new_insurance_type', 'insurance', 'insurance_type'] if c in df.columns)
    df = df[[col, 'emb_array']].dropna(subset=[col, 'emb_array']).copy()
    y = LabelEncoder().fit_transform(df[col].astype(str).values)
    X = np.stack(df['emb_array'].values).reshape(len(df), -1).astype(np.float32)
    return X, y


def split_and_prepare(X, y, q, seed):
    idx = np.arange(len(X))
    X_tr, X_tmp, y_tr, y_tmp, idx_tr, idx_tmp = train_test_split(
        X, y, idx, test_size=0.2, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te, idx_val, idx_te = train_test_split(
        X_tmp, y_tmp, idx_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    train_full, _ = data_prepare_cv(q, X_tr, X_te, fix_leakage=False, pi_angles=False)
    return np.asarray(train_full, dtype=np.float64)


def bsp_statevectors(Xf):
    """Exact statevectors of qve.core.make_bsp for each row of Xf (angles)."""
    S, n = Xf.shape
    D = 2 ** n
    half = Xf / 2.0
    c, s = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half), np.exp(1j * half)          # Rz H|0> = (e^-i t/2, e^+i t/2)/sqrt2
    phi0 = (c * e_m - s * e_p) / np.sqrt(2.0)                  # Ry rows
    phi1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    psi = np.ones((S, 1), dtype=np.complex128)
    for qi in range(n):                                        # product state, qubit 0 slowest index
        psi = (psi[:, :, None] * np.stack([phi0[:, qi], phi1[:, qi]], axis=1)[:, None, :]).reshape(S, -1)
    idx = np.arange(D)
    bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int64)   # bits[b, q]
    # CX chain cx(i, i+1) for i = 0..n-2 : b'_{i+1} = b_{i+1} xor b'_i  (prefix xor)
    # source of destination b' is b with b_{i+1} = b'_{i+1} xor b'_i
    src_bits = bits.copy()
    src_bits[:, 1:] = bits[:, 1:] ^ bits[:, :-1]
    src = (src_bits * (1 << (n - 1 - np.arange(n)))[None, :]).sum(axis=1)
    psi = psi[:, src]
    # final Rz layer: phase exp(i * sum_q (x_q/2)(2 b'_q - 1))
    phase = np.exp(1j * (half @ bits.T.astype(np.float64) * 2.0 - half.sum(axis=1, keepdims=True)))
    return psi * phase


def quantum_kernel(Xf, chunk=256):
    psi = bsp_statevectors(Xf)
    S = psi.shape[0]
    K = np.empty((S, S), dtype=np.float64)
    for a in range(0, S, chunk):
        G = psi[a:a + chunk] @ psi.conj().T
        K[a:a + chunk] = np.abs(G) ** 2
    K = np.round(K, 8)                                          # qve/core.py::get_kernel_matrix
    np.fill_diagonal(K, 1.0)
    return K


def run_q(q, seeds, out_dir):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y = load_xy(seed)
        Xf = split_and_prepare(X, y, q, seed)
        n_train = Xf.shape[0]
        K_q = quantum_kernel(Xf)
        K_lin = Xf @ Xf.T
        gamma_scale = 1.0 / (Xf.shape[1] * Xf.var())
        K_rbf = rbf_kernel(Xf, gamma=gamma_scale)
        note = ''
        saved = os.path.join(SAVED_KERNELS, f'q{q}', f'seed_{seed}', 'kernels', 'K_quantum_train_full.npy')
        if os.path.exists(saved):
            K_ref = np.load(saved)
            if K_ref.shape == K_q.shape:
                note = f'validated_vs_saved_maxabsdiff={np.abs(K_ref - K_q).max():.2e}'
            else:
                note = f'saved_shape_mismatch={K_ref.shape}'
        for kern, K in [('quantum', K_q), ('linear', K_lin), ('rbf_scale', K_rbf)]:
            rows.append({'model': MODEL, 'q': q, 'seed': seed, 'kernel': kern,
                         'eff_rank': eff_rank(K), 'n_train': n_train,
                         'gamma_scale': gamma_scale if kern == 'rbf_scale' else '',
                         'note': note if kern == 'quantum' else ''})
        print(f'q={q} seed={seed} n_train={n_train} X={Xf.shape} '
              f'ER quantum={eff_rank(K_q):.2f} linear={eff_rank(K_lin):.2f} rbf={eff_rank(K_rbf):.2f} '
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
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_effrank'))
    ap.add_argument('--aggregate', action='store_true')
    ap.add_argument('--qs', default='4,6,8,11,16')
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.out, [int(x) for x in a.qs.split(',')])
        sys.exit(0)
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(',')]
    run_q(a.q, seeds, a.out)
