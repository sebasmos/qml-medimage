#!/usr/bin/env python
"""
featuremap_screen.py -- experiment H: do alternative quantum feature maps on the
same PCA-q angle features give a geometric difference g(RBF -> Q) clearly above
1 (Huang et al. 2021, Nat. Commun. 12, 2631) without kernel concentration, and
is the insurance label (or a synthetic label built for the quantum geometry)
cheap for them?

One invocation = one (model, map variant, q), seeds inside.  Exact statevector
simulation on CPU (numpy), no qiskit_aer.

Data / split / preprocessing: results/2026-11_kernel_geometry/kernel_geometry_multiseed.py
(parquet -> LabelEncoder on new_insurance_type, Private = 1 = positive; 80/10/10
stratified split random_state=seed; qve/process.py::data_prepare_cv(q, train, test):
StandardScaler, PCA-q, MinMax to [-1, 1] fitted on train+test).  F = angle features.

Map variants (angles a = beta * F; qubit 0 = most significant basis index):
  bsp_b{beta}  : paper circuit (qve.core.make_bsp): H^n; Rz(a_i) Ry(a_i) on each qubit;
                 CX(i, i+1) chain i = 0..n-2; Rz(a_i) on each qubit.  beta in {1, 1/2, 1/4}.
  bsp_r{r}     : qve.core.make_bsp_reps -- the whole BSP block above (including H) repeated
                 r times with the same angles (#12 data re-uploading), beta = 1.
  zz_r{r}_b{beta}: qiskit ZZFeatureMap(n, reps=r, entanglement='linear'): per rep H^n;
                 P(2 a_i) on each qubit; for each (i, i+1): CX, P(2 (pi - a_i)(pi - a_{i+1})) on i+1, CX.
  proj_bsp     : projected kernel (Huang et al.) of the beta = 1 BSP state:
                 K_P(x, y) = exp(-gamma sum_k ||rho_k(x) - rho_k(y)||_F^2), rho_k = single-qubit
                 reduced density matrix (full Bloch vector), gamma = 1 / median off-diagonal squared
                 distance on the training rows.  (#13 used Pauli-Z expectations only.)
  hwe_r{r}_b{beta}: hardware-efficient map, TwoLocal convention: [Ry(a_i) layer; CZ ring (i, (i+1) mod n)] x r,
                 then a final Ry(a_i) layer; r = 2, beta in {1, 1/2}.
Fidelity kernels |<psi(x)|psi(y)>|^2 rounded to 8 dp, unit diagonal on the train Gram
(qve/core.py::get_kernel_matrix convention).

Per (variant, q, seed) the row contains:
  concentration : off-diagonal mean / sd, fraction of off-diagonal entries < 1e-3, effective rank
                  (Shannon; scripts/rbf_rank_matched_multiseed.py::eff_rank) of the train Gram
  geometry      : g(RBF->Q), g(Q->RBF), g(lin->Q), g(Q->lin) at lambda = 1e-2 N (and 1e-3 N) on
                  trace-normalised kernels; s_K for Q, RBF, lin on the insurance label; ratios
                  s_RBF / (g_RQ^2 s_Q) and s_lin / (g_LQ^2 s_Q); centred KTA
  classifiers   : SVC(precomputed, C=1, class_weight='balanced') on the RAW kernels (train Gram and
                  test-vs-train) for Q, RBF, lin: test F1 (Private), accuracy, AUC (decision_function),
                  n_pred_pos, collapse flag (F1 == 0); plus the unweighted QSVM.
Synthetic labels (training rows only, every variant):
  huang : y = sign(sqrt(K_Q) v), v = top eigenvector of sqrt(K_Q) (K_RBF + lambda I)^-1 sqrt(K_Q)
          (the label that saturates Huang's s_RBF / s_Q bound for this pair of kernels)
  top1  : y = sign(u_1), u_1 = top eigenvector of the centred K_Q
  -> s_Q, s_RBF, s_lin, ratio, 5-fold stratified CV balanced SVC F1 / acc / AUC for Q, RBF, lin.
Outputs: <out>/<model>_<variant>_q<q>.csv and <out>/<model>_<variant>_q<q>_synthetic.csv.
Aggregates only (no rows, embeddings or patient-level values are written).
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
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
Q_LIST = [4, 6, 8, 11, 16]
MODEL_LIST = ['medsiglip-448', 'rad-dino']
VARIANTS = [  # name, family, params
    ('bsp_b1', 'bsp', dict(beta=1.0, reps=1)),
    ('bsp_b0.5', 'bsp', dict(beta=0.5, reps=1)),
    ('bsp_b0.25', 'bsp', dict(beta=0.25, reps=1)),
    ('bsp_r2', 'bsp', dict(beta=1.0, reps=2)),
    ('bsp_r3', 'bsp', dict(beta=1.0, reps=3)),
    ('zz_r1_b1', 'zz', dict(beta=1.0, reps=1)),
    ('zz_r1_b0.5', 'zz', dict(beta=0.5, reps=1)),
    ('zz_r2_b1', 'zz', dict(beta=1.0, reps=2)),
    ('zz_r2_b0.5', 'zz', dict(beta=0.5, reps=2)),
    ('proj_bsp', 'proj', dict(beta=1.0, reps=1)),
    ('hwe_r2_b1', 'hwe', dict(beta=1.0, reps=2)),
    ('hwe_r2_b0.5', 'hwe', dict(beta=0.5, reps=2)),
]
VARIANT_NAMES = [v[0] for v in VARIANTS]
LAMBDA_MAIN = 1e-2
LAMBDA_EXTRA = 1e-3
ROWS = 256


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_kg = load_module('kernel_geometry_multiseed',
                  os.path.join(REPO, 'results/2026-11_kernel_geometry/kernel_geometry_multiseed.py'))
_er = load_module('effrank_multiseed', os.path.join(REPO, 'results/2026-11_effrank/effrank_multiseed.py'))
load_xy = _kg.load_xy
split_and_prepare = _kg.split_and_prepare
fidelity_kernel = _kg.fidelity_kernel
trace_normalise = _kg.trace_normalise
geometric_difference = _kg.geometric_difference
model_complexity = _kg.model_complexity
kta_and_label_variance = _kg.kta_and_label_variance
bsp_statevectors = _er.bsp_statevectors
eff_rank = _er.eff_rank


# ------------------------------------------------------------------ batched statevector simulator
class Sim:
    """Batched exact statevectors, shape (S, 2**n); qubit 0 is the most significant index
    (same convention as effrank_multiseed.bsp_statevectors)."""

    def __init__(self, n):
        self.n, self.D = n, 2 ** n
        idx = np.arange(self.D)
        self.idx = idx
        self.bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int64)  # (D, n)

    def zero(self, S):
        psi = np.zeros((S, self.D), dtype=np.complex128)
        psi[:, 0] = 1.0
        return psi

    def apply_1q(self, psi, q, U):
        """U: (2, 2) constant or (S, 2, 2) per-sample."""
        S = psi.shape[0]
        p = psi.reshape(S, 2 ** q, 2, 2 ** (self.n - 1 - q))
        x0, x1 = p[:, :, 0, :], p[:, :, 1, :]
        U = np.asarray(U)
        if U.ndim == 2:
            u00, u01, u10, u11 = U[0, 0], U[0, 1], U[1, 0], U[1, 1]
        else:
            u00, u01, u10, u11 = (U[:, a, b][:, None, None] for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)])
        out = np.empty_like(p)
        out[:, :, 0, :] = u00 * x0 + u01 * x1
        out[:, :, 1, :] = u10 * x0 + u11 * x1
        return out.reshape(S, self.D)

    def h_all(self, psi):
        H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
        for q in range(self.n):
            psi = self.apply_1q(psi, q, H)
        return psi

    @staticmethod
    def rz(theta):  # (S,) -> (S, 2, 2)
        U = np.zeros((len(theta), 2, 2), dtype=np.complex128)
        U[:, 0, 0] = np.exp(-0.5j * theta)
        U[:, 1, 1] = np.exp(0.5j * theta)
        return U

    @staticmethod
    def ry(theta):
        c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
        U = np.zeros((len(theta), 2, 2), dtype=np.complex128)
        U[:, 0, 0] = c
        U[:, 0, 1] = -s
        U[:, 1, 0] = s
        U[:, 1, 1] = c
        return U

    def cx(self, psi, c, t):
        src = self.idx ^ (self.bits[:, c] << (self.n - 1 - t))
        return psi[:, src]

    def cz(self, psi, a, b):
        sign = 1.0 - 2.0 * (self.bits[:, a] * self.bits[:, b])
        return psi * sign[None, :]

    # ---- circuits (A = angles, (S, n))
    def bsp_block(self, psi, A):
        psi = self.h_all(psi)
        for q in range(self.n):
            psi = self.apply_1q(psi, q, self.rz(A[:, q]))
            psi = self.apply_1q(psi, q, self.ry(A[:, q]))
        for i in range(self.n - 1):
            psi = self.cx(psi, i, i + 1)
        for q in range(self.n):
            psi = self.apply_1q(psi, q, self.rz(A[:, q]))
        return psi

    def bsp_reps(self, A, reps):
        psi = self.zero(A.shape[0])
        for _ in range(reps):
            psi = self.bsp_block(psi, A)
        return psi

    def zz_featuremap(self, A, reps):
        """qiskit ZZFeatureMap(n, reps, entanglement='linear'), default data map:
        per rep H^n, P(2 a_i) on qubit i, and for (i, i+1): CX, P(2 (pi-a_i)(pi-a_{i+1})) on i+1, CX
        (= diagonal phase 2 (pi-a_i)(pi-a_{i+1}) on basis states with b_i xor b_{i+1} = 1)."""
        S = A.shape[0]
        b = self.bits.astype(np.float64)                                  # (D, n)
        xor = (self.bits[:, :-1] ^ self.bits[:, 1:]).astype(np.float64)   # (D, n-1)
        pair = (np.pi - A[:, :-1]) * (np.pi - A[:, 1:])                   # (S, n-1)
        phase = 2.0 * (A @ b.T + pair @ xor.T)                             # (S, D)
        diag = np.exp(1j * phase)
        psi = self.zero(S)
        for _ in range(reps):
            psi = self.h_all(psi)
            psi = psi * diag
        return psi

    def hwe(self, A, reps):
        """[Ry(a_i) layer; CZ ring] x reps, then a final Ry(a_i) layer (TwoLocal convention)."""
        psi = self.zero(A.shape[0])
        ring = [(i, (i + 1) % self.n) for i in range(self.n)]
        for _ in range(reps):
            for q in range(self.n):
                psi = self.apply_1q(psi, q, self.ry(A[:, q]))
            for a, b in ring:
                psi = self.cz(psi, a, b)
        for q in range(self.n):
            psi = self.apply_1q(psi, q, self.ry(A[:, q]))
        return psi

    def bloch(self, psi):
        """Single-qubit Bloch vectors (<X_k>, <Y_k>, <Z_k>) for all k: (S, 3n), order [X_0..X_{n-1}, Y.., Z..]."""
        S = psi.shape[0]
        probs = np.abs(psi) ** 2
        out = np.empty((S, 3 * self.n))
        for k in range(self.n):
            pos = self.n - 1 - k
            idx0 = self.idx[self.bits[:, k] == 0]
            idx1 = idx0 | (1 << pos)
            c = np.sum(psi[:, idx0].conj() * psi[:, idx1], axis=1)
            out[:, k] = 2.0 * c.real
            out[:, self.n + k] = 2.0 * c.imag
            out[:, 2 * self.n + k] = probs @ (1.0 - 2.0 * self.bits[:, k])
        return out


def statevectors(sim, A, family, reps, rows=ROWS):
    S, n = A.shape
    psi = np.empty((S, 2 ** n), dtype=np.complex128)
    for a in range(0, S, rows):
        blk = A[a:a + rows]
        if family == 'bsp' and reps == 1:
            psi[a:a + rows] = bsp_statevectors(blk)            # validated fast path (paper circuit)
        elif family in ('bsp', 'proj'):
            psi[a:a + rows] = sim.bsp_reps(blk, reps)
        elif family == 'zz':
            psi[a:a + rows] = sim.zz_featuremap(blk, reps)
        elif family == 'hwe':
            psi[a:a + rows] = sim.hwe(blk, reps)
        else:
            raise ValueError(family)
    return psi


def quantum_kernels(variant, F_tr, F_te):
    name, family, prm = variant
    beta, reps = prm['beta'], prm['reps']
    n = F_tr.shape[1]
    sim = Sim(n)
    A_tr, A_te = beta * F_tr, beta * F_te
    extra = {}
    if family == 'proj':
        R_tr = np.concatenate([sim.bloch(bsp_statevectors(A_tr[a:a + ROWS])) for a in range(0, len(A_tr), ROWS)])
        R_te = np.concatenate([sim.bloch(bsp_statevectors(A_te[a:a + ROWS])) for a in range(0, len(A_te), ROWS)])
        # sum_k ||rho_k(x) - rho_k(y)||_F^2 = 0.5 * ||R(x) - R(y)||^2  (rho = (I + r.sigma)/2)
        D_tr = 0.5 * euclidean_distances(R_tr, squared=True)
        off = D_tr[~np.eye(len(D_tr), dtype=bool)]
        gamma = 1.0 / np.median(off)
        K_tr = np.exp(-gamma * D_tr)
        K_te = np.exp(-gamma * 0.5 * euclidean_distances(R_te, R_tr, squared=True))
        K_tr = np.round(K_tr, 8)
        np.fill_diagonal(K_tr, 1.0)
        K_te = np.round(K_te, 8)
        extra = {'proj_gamma': gamma, 'proj_median_d2': float(np.median(off))}
        return K_tr, K_te, extra
    psi_tr = statevectors(sim, A_tr, family, reps)
    psi_te = statevectors(sim, A_te, family, reps)
    K_tr = fidelity_kernel(psi_tr, psi_tr, unit_diag=True)
    K_te = fidelity_kernel(psi_te, psi_tr)
    return K_tr, K_te, extra


# ------------------------------------------------------------------ metrics
def concentration(K):
    off = K[~np.eye(len(K), dtype=bool)]
    return {'offdiag_mean': float(off.mean()), 'offdiag_sd': float(off.std()),
            'offdiag_frac_lt_1e-3': float((off < 1e-3).mean()),
            'offdiag_frac_lt_1e-2': float((off < 1e-2).mean()),
            'eff_rank': eff_rank(K)}


def fit_svc(K_tr, y_tr, K_te, y_te, balanced):
    clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced' if balanced else None)
    clf.fit(K_tr, y_tr)
    pred = clf.predict(K_te)
    dec = clf.decision_function(K_te)
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    return {'f1': f1, 'acc': float(accuracy_score(y_te, pred)),
            'auc': float(roc_auc_score(y_te, dec)) if len(np.unique(y_te)) == 2 else np.nan,
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0)}


def cv_svc(K, y, folds=5, seed=0):
    """Stratified 5-fold CV on the training Gram, balanced SVC C=1; mean F1/acc/AUC (positive = 1)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    f1s, accs, aucs = [], [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        r = fit_svc(K[np.ix_(tr, tr)], y[tr], K[np.ix_(te, tr)], y[te], balanced=True)
        f1s.append(r['f1']); accs.append(r['acc']); aucs.append(r['auc'])
    return float(np.mean(f1s)), float(np.mean(accs)), float(np.nanmean(aucs))


def geometry_block(eig, y_pm, lam, tag):
    wQ, VQ = eig['quantum']
    out = {}
    for c, short in [('rbf_scale', 'rbf'), ('linear', 'lin')]:
        wC, VC = eig[c]
        out[f'g_{short}_to_q{tag}'] = geometric_difference(wC, VC, wQ, VQ, lam)
        out[f'g_q_to_{short}{tag}'] = geometric_difference(wQ, VQ, wC, VC, lam)
    sQ, _ = model_complexity(wQ, VQ, y_pm, lam)
    sR, _ = model_complexity(*eig['rbf_scale'], y_pm, lam)
    sL, _ = model_complexity(*eig['linear'], y_pm, lam)
    out.update({f's_q{tag}': sQ, f's_rbf{tag}': sR, f's_lin{tag}': sL,
                f'ratio_rbf{tag}': sR / (out[f'g_rbf_to_q{tag}'] ** 2 * sQ) if sQ > 0 else np.nan,
                f'ratio_lin{tag}': sL / (out[f'g_lin_to_q{tag}'] ** 2 * sQ) if sQ > 0 else np.nan})
    return out


def centre(K):
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    return 0.5 * (Kc + Kc.T)


def synthetic_labels(Kq_raw, Kr_raw, lam_rel):
    """huang: y = sign(sqrt(Kc_Q) v), v = top eigenvector of sqrt(Kc_Q) (Kc_RBF + lam I)^-1 sqrt(Kc_Q), built on the
    CENTRED, trace-normalised kernels (on the raw kernels the constant offset of the fidelity kernels makes the top
    eigenvector ~ the all-ones direction and the sign label degenerates to one class); top1: sign of the top
    eigenvector of the centred K_Q.  lam = lam_rel * N on the trace-normalised centred kernels."""
    N = len(Kq_raw)
    KcQ = trace_normalise(centre(Kq_raw))
    KcR = trace_normalise(centre(Kr_raw))
    lam = lam_rel * N
    wQ, VQ = sla.eigh(KcQ)
    wR, VR = sla.eigh(KcR)
    sqrtQ = (VQ * np.sqrt(np.clip(wQ, 0.0, None))) @ VQ.T
    invR = (VR / (np.clip(wR, 0.0, None) + lam)) @ VR.T
    M = sqrtQ @ invR @ sqrtQ
    M = 0.5 * (M + M.T)
    wM, vM = sla.eigh(M, subset_by_index=[N - 1, N - 1])
    y_h = np.sign(sqrtQ @ vM[:, 0])
    y_h[y_h == 0] = 1.0
    y_t = np.sign(VQ[:, -1])
    y_t[y_t == 0] = 1.0
    return {'huang': y_h, 'top1': y_t, 'huang_top_eig': float(wM[0]), 'g_centred_rbf_to_q': float(np.sqrt(max(wM[0], 0.0)))}


# ------------------------------------------------------------------ driver
def run(model, variant_name, q, seeds, out_dir):
    variant = VARIANTS[VARIANT_NAMES.index(variant_name)]
    rows, syn_rows = [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = load_xy(model, seed)
        F_tr, F_te, y_tr, y_te = split_and_prepare(X, y, q, seed)
        del X
        N = len(y_tr)
        y_pm = (2 * y_tr - 1).astype(np.float64)
        gamma = 1.0 / (F_tr.shape[1] * F_tr.var())
        kern = {'linear': (F_tr @ F_tr.T, F_te @ F_tr.T),
                'rbf_scale': (rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma))}
        Kq_tr, Kq_te, extra = quantum_kernels(variant, F_tr, F_te)
        kern['quantum'] = (Kq_tr, Kq_te)
        t_k = time.time() - t0
        note = _kg.validate_vs_saved(model, q, seed, Kq_tr, Kq_te) if variant_name == 'bsp_b1' else ''

        row = {'model': model, 'variant': variant_name, 'family': variant[1], 'beta': variant[2]['beta'],
               'reps': variant[2]['reps'], 'q': q, 'seed': seed, 'N': N, 'n_test': len(y_te),
               'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()), 'rbf_gamma': gamma}
        row.update(extra)
        row.update(concentration(Kq_tr))
        cr = concentration(kern['rbf_scale'][0])
        row.update({'rbf_offdiag_mean': cr['offdiag_mean'], 'rbf_eff_rank': cr['eff_rank'],
                    'lin_eff_rank': eff_rank(kern['linear'][0])})
        row['test_offdiag_mean'] = float(Kq_te.mean())

        eig = {k: sla.eigh(trace_normalise(kern[k][0])) for k in kern}
        row.update(geometry_block(eig, y_pm, LAMBDA_MAIN * N, ''))
        row.update(geometry_block(eig, y_pm, LAMBDA_EXTRA * N, '_lam1e-3'))
        for k, short in [('quantum', 'q'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
            row[f'kta_{short}'] = kta_and_label_variance(kern[k][0], y_pm)[0]
        t_g = time.time() - t0 - t_k

        for k, short in [('quantum', 'qsvm'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
            r = fit_svc(kern[k][0], y_tr, kern[k][1], y_te, balanced=True)
            row.update({f'{short}_bal_{m}': v for m, v in r.items()})
        r = fit_svc(Kq_tr, y_tr, Kq_te, y_te, balanced=False)
        row.update({f'qsvm_unbal_{m}': v for m, v in r.items()})
        t_s = time.time() - t0 - t_k - t_g

        syn = synthetic_labels(Kq_tr, kern['rbf_scale'][0], LAMBDA_MAIN)
        row['g_centred_rbf_to_q'] = syn['g_centred_rbf_to_q']
        for lab in ['huang', 'top1']:
            ys = syn[lab]
            y01 = (ys > 0).astype(int)
            sr = {'model': model, 'variant': variant_name, 'q': q, 'seed': seed, 'label': lab, 'N': N,
                  'pos_frac': float(y01.mean()), 'huang_top_eig': syn['huang_top_eig'] if lab == 'huang' else np.nan,
                  'g_rbf_to_q': row['g_rbf_to_q'], 'g_centred_rbf_to_q': syn['g_centred_rbf_to_q'],
                  'agree_insurance': float(max((y01 == y_tr).mean(), 1 - (y01 == y_tr).mean()))}
            for k, short in [('quantum', 'q'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
                sr[f's_{short}'] = model_complexity(*eig[k], ys, LAMBDA_MAIN * N)[0]
            sr['ratio_rbf'] = sr['s_rbf'] / (row['g_rbf_to_q'] ** 2 * sr['s_q']) if sr['s_q'] > 0 else np.nan
            if 0 < y01.sum() < N - 5 and y01.sum() >= 5:
                for k, short in [('quantum', 'qsvm'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
                    f1, acc, auc = cv_svc(kern[k][0], y01, seed=seed)
                    sr.update({f'{short}_cv_f1': f1, f'{short}_cv_acc': acc, f'{short}_cv_auc': auc})
            syn_rows.append(sr)
        t_y = time.time() - t0 - t_k - t_g - t_s
        row.update({'note': note, 'sec_kernels': round(t_k, 1), 'sec_geometry': round(t_g, 1),
                    'sec_svm': round(t_s, 1), 'sec_synthetic': round(t_y, 1)})
        rows.append(row)
        sh = [s for s in syn_rows if s['seed'] == seed and s['label'] == 'huang'][0]
        print(f'{model} {variant_name} q={q} seed={seed} N={N} offdiag={row["offdiag_mean"]:.4f} '
              f'ER={row["eff_rank"]:.1f} g(rbf->Q)={row["g_rbf_to_q"]:.3f} g(Q->rbf)={row["g_q_to_rbf"]:.3f} '
              f'g(lin->Q)={row["g_lin_to_q"]:.3f} ratio_rbf={row["ratio_rbf"]:.3f} KTA_q={row["kta_q"]:.4f} '
              f'F1 qsvm_bal/rbf_bal/lin_bal={row["qsvm_bal_f1"]:.3f}/{row["rbf_bal_f1"]:.3f}/{row["lin_bal_f1"]:.3f} '
              f'| huang-label pos={sh["pos_frac"]:.2f} ratio={sh["ratio_rbf"]:.2f} '
              f'cvF1 q/rbf={sh.get("qsvm_cv_f1", np.nan):.3f}/{sh.get("rbf_cv_f1", np.nan):.3f} '
              f'{note} [{t_k:.0f}s/{t_g:.0f}s/{t_s:.0f}s/{t_y:.0f}s]', flush=True)
        del kern, eig, Kq_tr, Kq_te

    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_{variant_name}_q{q}'
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{tag}.csv'), index=False)
    pd.DataFrame(syn_rows).to_csv(os.path.join(out_dir, f'{tag}_synthetic.csv'), index=False)
    print(f'wrote {tag}.csv, {tag}_synthetic.csv to {out_dir}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--variant', choices=VARIANT_NAMES)
    ap.add_argument('--q', type=int)
    ap.add_argument('--index', type=int,
                    help='SLURM array index: model-major, then variant, then q; 60 per model')
    ap.add_argument('--seeds', default='0-2')
    ap.add_argument('--out', default=os.path.join(REPO, 'results/2026-11_featuremap_screen/parts'))
    a = ap.parse_args()
    if a.index is not None:
        per_model = len(VARIANTS) * len(Q_LIST)
        a.model = MODEL_LIST[a.index // per_model]
        rem = a.index % per_model
        a.variant = VARIANT_NAMES[rem // len(Q_LIST)]
        a.q = Q_LIST[rem % len(Q_LIST)]
    if a.model is None or a.variant is None or a.q is None:
        sys.exit('need --model, --variant and --q, or --index')
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(',')]
    run(a.model, a.variant, a.q, seeds, a.out)
