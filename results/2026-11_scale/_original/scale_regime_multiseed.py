#!/usr/bin/env python
"""
scale_regime_multiseed.py -- experiment K ("scale regime"): the paper's BSP
fidelity kernel at q = 20 ... full embedding dimension, with a bandwidth factor
beta on the encoded angles, next to linear / RBF SVMs on the same features.

Exact O(q) kernel.  qve.core.make_bsp(q) is
    H^{(x)q}  ->  Rz(x_q) Ry(x_q) per qubit  ->  cx(q, q+1), q = 0..n-2  ->  Rz(x_q).
The pre-CX state is a product state |phi(x_0)> ... |phi(x_{n-1})> with
    phi_c(t) = <c| Ry(t) Rz(t) H |0>   (c in {0, 1}).
The CX chain maps input bits b to output bits b' with b_q = b'_q xor b'_{q-1}
(b'_{-1} = 0), and the final Rz layer adds the phase z_{b'_q}(t) = exp(+-i t/2).
Hence
    <b'|psi(x)> = prod_q phi_{b'_q xor b'_{q-1}}(x_q) z_{b'_q}(x_q),
an MPS of bond dimension 2 whose bond index at site q is the previous output
bit b'_{q-1}.  The overlap <psi(x)|psi(y)> is the contraction of the two MPSs
site by site: with v_q[s] = sum over b'_0..b'_{q-1} (b'_q = s),
    v_q[s] = u_s(x_q, y_q) * sum_a v_{q-1}[a] w_{s xor a}(x_q, y_q),
    w_c = conj(phi_c(x_q)) phi_c(y_q),   u_s = conj(z_s(x_q)) z_s(y_q),
    v_{-1} = (1, 0),   <psi(x)|psi(y)> = v_{n-1}[0] + v_{n-1}[1].
Cost O(n) per pair with 2-vectors (bond dimension 2 and a diagonal transfer
structure), vectorised over blocks of pairs with numpy.  K_ij = |overlap|^2,
rounded to 8 dp with unit diagonal on the train Gram exactly like
qve/core.py::get_kernel_matrix.

Everything else is reused from the validated scripts:
  results/2026-11_effrank/effrank_multiseed.py          (bsp_statevectors, eff_rank, data_prepare_cv)
  results/2026-11_kernel_geometry/kernel_geometry_multiseed.py
        (load_xy, trace_normalise, geometric_difference, model_complexity, statevectors_chunked)

Features: paper split (80/10/10 stratified, random_state=seed), then
StandardScaler -> PCA-q -> MinMax to [-1, 1] fitted on train + test
(qve.process.data_prepare_cv, fix_leakage=False).  q = 'full' skips PCA
(StandardScaler and MinMax only).  Angles are multiplied by beta before encoding.

Kernels are used RAW (unit diagonal, no trace normalisation) in every SVM,
train and test alike (the Lin et al. cuTN-QSVM convention); trace-normalised
copies (Tr K = N) are used only for g and s_K, as in Huang et al. 2021.
"""
import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.linalg as sla
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
OUT_ROOT = os.path.join(REPO, 'results/2026-11_scale')
Q_LIST = [20, 24, 28, 32, 48, 64, 96, 128, 256, 512, 'full']
MODEL_LIST = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
LAMBDA_REL = 1e-2
BETAS = ['1', '1/2', '1/4', '1/sqrt(q/16)']


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_eff = load_module('effrank_multiseed', os.path.join(REPO, 'results/2026-11_effrank/effrank_multiseed.py'))
_kg = load_module('kernel_geometry_multiseed',
                  os.path.join(REPO, 'results/2026-11_kernel_geometry/kernel_geometry_multiseed.py'))
eff_rank = _eff.eff_rank
data_prepare_cv = _eff.data_prepare_cv
load_xy = _kg.load_xy
trace_normalise = _kg.trace_normalise
geometric_difference = _kg.geometric_difference
model_complexity = _kg.model_complexity
statevectors_chunked = _kg.statevectors_chunked


# ------------------------------------------------------------------ features
def split_and_prepare(X, y, q, seed):
    """Paper split + data_prepare_cv(q); q == 'full' -> same without PCA."""
    idx = np.arange(len(X))
    X_tr, X_tmp, y_tr, y_tmp, _, _ = train_test_split(X, y, idx, test_size=0.2, stratify=y, random_state=seed)
    _, X_te, _, y_te, _, _ = train_test_split(X_tmp, y_tmp, np.arange(len(X_tmp)), test_size=0.5,
                                              stratify=y_tmp, random_state=seed)
    if q == 'full':
        std = StandardScaler().fit(X_tr)
        F_tr, F_te = std.transform(X_tr), std.transform(X_te)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(F_tr, F_te, axis=0))
        F_tr, F_te = mm.transform(F_tr), mm.transform(F_te)
    else:
        F_tr, F_te = data_prepare_cv(int(q), X_tr, X_te, fix_leakage=False, pi_angles=False)
    return (np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64),
            np.asarray(y_tr), np.asarray(y_te))


# ------------------------------------------------------------------ MPS kernel
def site_tensors(F):
    """Per-sample, per-site quantities, laid out (n_sites, N) for contiguous site slices.
    phi0, phi1 : components of Ry(t) Rz(t) H|0>;  z0 = exp(-i t/2) (final Rz phase for bit 0)."""
    half = F.T / 2.0                                       # (n, N)
    c, s = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half), np.exp(1j * half)
    phi0 = (c * e_m - s * e_p) / np.sqrt(2.0)
    phi1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    return np.ascontiguousarray(phi0), np.ascontiguousarray(phi1), np.ascontiguousarray(e_m)


def mps_overlap_block(A, B, rows):
    """<psi(a_i)|psi(b_j)> for i in rows, all j.  A, B = site_tensors(...)."""
    pa0, pa1, za = (t[:, rows] for t in A)                 # (n, |rows|)
    pb0, pb1, zb = B
    n = pa0.shape[0]
    shape = (len(rows), pb0.shape[1])
    v0 = np.ones(shape, dtype=np.complex128)
    v1 = np.zeros(shape, dtype=np.complex128)
    w0 = np.empty(shape, dtype=np.complex128)
    w1 = np.empty(shape, dtype=np.complex128)
    u0 = np.empty(shape, dtype=np.complex128)
    t0 = np.empty(shape, dtype=np.complex128)
    t1 = np.empty(shape, dtype=np.complex128)
    ca0, ca1, cza = np.conj(pa0), np.conj(pa1), np.conj(za)
    for q in range(n):
        np.multiply(ca0[q][:, None], pb0[q][None, :], out=w0)   # w_0 = conj(phi0_x) phi0_y
        np.multiply(ca1[q][:, None], pb1[q][None, :], out=w1)   # w_1
        np.multiply(cza[q][:, None], zb[q][None, :], out=u0)    # u_0 = conj(z0_x) z0_y ; u_1 = conj(u_0)
        np.multiply(v0, w0, out=t0); t0 += v1 * w1               # t0 = v0 w0 + v1 w1
        np.multiply(v0, w1, out=t1); t1 += v1 * w0               # t1 = v0 w1 + v1 w0
        np.multiply(u0, t0, out=v0)
        np.conj(u0, out=u0)
        np.multiply(u0, t1, out=v1)
    return v0 + v1


_G = {}


def _worker(rows):
    return rows[0], mps_overlap_block(_G['A'], _G['B'], rows)


def mps_kernel(Fa, Fb, row_chunk=64, workers=1, round8=True, unit_diag=False):
    """K[i, j] = |<psi(Fa_i)|psi(Fb_j)>|^2 by MPS contraction; chunked over rows of Fa."""
    A, B = site_tensors(Fa), site_tensors(Fb)
    Na, Nb = Fa.shape[0], Fb.shape[0]
    K = np.empty((Na, Nb), dtype=np.float64)
    chunks = [np.arange(a, min(a + row_chunk, Na)) for a in range(0, Na, row_chunk)]
    if workers > 1:
        _G['A'], _G['B'] = A, B                              # inherited by forked workers
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for a, ov in ex.map(_worker, chunks):
                K[a:a + ov.shape[0]] = np.abs(ov) ** 2
        _G.clear()
    else:
        for rows in chunks:
            ov = mps_overlap_block(A, B, rows)
            K[rows[0]:rows[0] + len(rows)] = np.abs(ov) ** 2
    if round8:
        K = np.round(K, 8)                                   # qve/core.py::get_kernel_matrix
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


# ------------------------------------------------------------------ metrics
def fit_eval(Ktr, ytr, Kte, yte, cw):
    clf = SVC(kernel='precomputed', C=1.0, class_weight=cw)
    clf.fit(Ktr, ytr)
    pred = clf.predict(Kte)
    dec = clf.decision_function(Kte)
    pred_tr = clf.predict(Ktr)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {
        'test_f1': f1,
        'test_acc': float(accuracy_score(yte, pred)),
        'test_auc': float(roc_auc_score(yte, dec)),
        'collapse': int(pred.sum() == 0 or f1 == 0.0),
        'n_pred_pos': int(pred.sum()),
        'n_sv': int(clf.n_support_.sum()),
        'train_f1': float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0)),
        'train_acc': float(accuracy_score(ytr, pred_tr)),
    }


def concentration(K_round, K_raw):
    N = K_round.shape[0]
    off = ~np.eye(N, dtype=bool)
    o = K_round[off]
    w = np.linalg.eigvalsh(K_round)
    return {
        'offdiag_mean': float(o.mean()), 'offdiag_median': float(np.median(o)), 'offdiag_std': float(o.std()),
        'offdiag_mean_unrounded': float(K_raw[off].mean()),
        'offdiag_max': float(o.max()),
        'frac_below_1e-3': float((o < 1e-3).mean()), 'frac_above_0.5': float((o > 0.5).mean()),
        'eff_rank': eff_rank(K_round), 'eig_min': float(w.min()), 'eig_max': float(w.max()),
    }


def beta_value(name, n):
    return {'1': 1.0, '1/2': 0.5, '1/4': 0.25, '1/sqrt(q/16)': 1.0 / np.sqrt(n / 16.0)}[name]


# ------------------------------------------------------------------ driver
def run(model, q, seeds, out_dir, workers, betas=BETAS):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = load_xy(model, seed)
        F_tr, F_te, y_tr, y_te = split_and_prepare(X, y, q, seed)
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
            cls.update({f'{name}_bal_{k}': v for k, v in fit_eval(Ktr, y_tr, Kte, y_te, 'balanced').items()})
        eig_c = {name: sla.eigh(trace_normalise(K)) for name, K in [('lin', K_lin_tr), ('rbf', K_rbf_tr)]}
        s_c = {name: model_complexity(w, V, y_pm, lam)[0] for name, (w, V) in eig_c.items()}
        er_c = {name: eff_rank(K) for name, K in [('lin', K_lin_tr), ('rbf', K_rbf_tr)]}
        t_c = time.time() - t0

        for bname in betas:
            tb = time.time()
            beta = beta_value(bname, n)
            Kq_raw = mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)
            Kq_tr = np.round(Kq_raw, 8)
            np.fill_diagonal(Kq_tr, 1.0)
            Kq_te = mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)
            t_k = time.time() - tb
            row = {'model': model, 'q_label': str(q), 'q': n, 'embedding_dim': D, 'seed': seed,
                   'beta_name': bname, 'beta': beta, 'N_train': N, 'N_test': len(y_te),
                   'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()), 'gamma_scale': gamma,
                   'lambda': lam}
            row.update(concentration(Kq_tr, Kq_raw))
            del Kq_raw
            row.update({f'qsvm_bal_{k}': v for k, v in fit_eval(Kq_tr, y_tr, Kq_te, y_te, 'balanced').items()})
            row.update({f'qsvm_unbal_{k}': v for k, v in fit_eval(Kq_tr, y_tr, Kq_te, y_te, None).items()})
            row.update(cls)
            wQ, VQ = sla.eigh(trace_normalise(Kq_tr))
            row['s_Q'] = model_complexity(wQ, VQ, y_pm, lam)[0]
            for cname, (wC, VC) in eig_c.items():
                row[f'g_{cname}_to_Q'] = geometric_difference(wC, VC, wQ, VQ, lam)
                row[f'g_Q_to_{cname}'] = geometric_difference(wQ, VQ, wC, VC, lam)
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
        X, y, _, _ = load_xy(model, seed)
        F_tr, F_te, y_tr, y_te = split_and_prepare(X, y, q, seed)
        t0 = time.time()
        Kq_tr = mps_kernel(F_tr, F_tr, workers=workers, round8=False)
        Kq_te = mps_kernel(F_te, F_tr, workers=workers, round8=False)
        t_mps = time.time() - t0
        r = min(F_tr.shape[0], max_rows_sv)
        t0 = time.time()
        psi_tr = statevectors_chunked(F_tr[:r])
        psi_te = statevectors_chunked(F_te)
        K_sv_tr = np.abs(psi_tr.conj() @ psi_tr.T) ** 2
        K_sv_te = np.abs(psi_te.conj() @ psi_tr.T) ** 2
        t_sv = time.time() - t0
        d_tr = np.abs(K_sv_tr - Kq_tr[:r, :r]).max()
        d_te = np.abs(K_sv_te - Kq_te[:, :r]).max()
        msg = (f'VALIDATE {model} q={q} seed={seed}: vs statevector (unrounded, {r} train rows) '
               f'max|dK| train={d_tr:.2e} test={d_te:.2e} [mps {t_mps:.1f}s, sv {t_sv:.1f}s]')
        Kr_tr = np.round(Kq_tr, 8); np.fill_diagonal(Kr_tr, 1.0)
        Kr_te = np.round(Kq_te, 8)
        base = os.path.join(REPO, 'tests/save_kernels', model, 'data_type9', f'q{q}', f'seed_{seed}', 'kernels')
        for fn, K in [('K_quantum_train_full.npy', Kr_tr), ('K_quantum_test_full.npy', Kr_te)]:
            p = os.path.join(base, fn)
            if os.path.exists(p):
                ref = np.load(p)
                msg += (f' | vs {fn} ({ref.dtype}) max|dK|={np.abs(ref.astype(np.float64) - K).max():.2e}'
                        if ref.shape == K.shape else f' | {fn} shape mismatch {ref.shape} vs {K.shape}')
        print(msg, flush=True)


def timing(model, q, seed, workers):
    X, y, _, _ = load_xy(model, seed)
    F_tr, F_te, y_tr, y_te = split_and_prepare(X, y, q, seed)
    t0 = time.time()
    K = mps_kernel(F_tr, F_tr, workers=workers, round8=False)
    t1 = time.time() - t0
    print(f'TIMING {model} q={q} n={F_tr.shape[1]} N={F_tr.shape[0]} workers={workers}: '
          f'train Gram {t1:.1f}s; offdiag mean (unrounded) {K[~np.eye(len(K), dtype=bool)].mean():.3e}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', help="int or 'full'")
    ap.add_argument('--index', type=int, help='SLURM array index -> (model, q), model-major over --models')
    ap.add_argument('--models', default='medsiglip-448,rad-dino')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--betas', default=','.join(BETAS))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(OUT_ROOT, 'parts'))
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--qs', default='4,6,11,16')
    ap.add_argument('--max_rows_sv', type=int, default=100000)
    ap.add_argument('--time', action='store_true')
    a = ap.parse_args()
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(',')]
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
