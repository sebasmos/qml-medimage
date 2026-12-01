#!/usr/bin/env python
"""p5_lib.py -- shared constants, circuits, density-matrix scores and metrics of results/2026-11_pos_p5_density
(RUNBOOK.md).  Exact state vectors on CPU through qml_exact.kernels.Sim; no quantum package needed."""
import importlib.util
import os

import numpy as np
import scipy.linalg as sla
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
# qml_exact/kernels.py is loaded from its file, not through the package: the package start-up reads a file through the
# home-directory link, which stalled on some nodes on 15 Nov 2026 (amendment A0).  The module is the same file.
_spec = importlib.util.spec_from_file_location('qml_exact_kernels_file', os.path.join(REPO, 'qml_exact', 'kernels.py'))
kernels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kernels)

PRIV = '/orcd/pool/005/sebasmos/p5_density'             # per-row working files, outside git
S5W = '/orcd/pool/005/sebasmos/s5_scale'                # stored pool of the larger-cohort round
BASE = '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings'
CHEX = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz'
SEED = 20261115
ENCS = ['rad-dino', 'medsiglip']
FINDINGS = ['Pleural Effusion', 'Cardiomegaly', 'Edema']
SHIFTS = ['view_pa_to_ap', 'age_adult_to_85plus']
N_TRAIN, N_VAL = 4000, 4000                              # classification cells
N_SHIFT_TRAIN, N_SHIFT_IN, N_SHIFT_OOD = 4000, 2000, 2000
AGE_LO, AGE_HI, AGE_OLD = 40, 69, 85
Q = 12
FAMILIES = ['bsp_r1', 'bsp_r2']
SCALES = [0.25, 0.5, 1.0, 2.0, 3.0]
RANKS = [16, 128, 0]                                     # 0 = full rank (the exact class density matrix)
RFF_DIM = 2 ** Q                                         # the classical density matrix lives in the same dimension
H2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
EPS = 1e-300


def slug(s):
    return s.replace(' ', '_')


def cells():
    out = [('clf', slug(f), e) for e in ENCS for f in FINDINGS]
    out += [('shift', s, e) for e in ENCS for s in SHIFTS]
    return out


# ----------------------------------------------------------------------------- circuits
def _bsp_chunk(A, reps, ent):
    """The block of qve.core.make_bsp_reps (H, Rz(a), Ry(a) on every qubit; CX chain; Rz(a) on every qubit)
    repeated `reps` times with the same angles.  ent=False drops the CX chain (a product state)."""
    S, n = A.shape
    sim = kernels.Sim(n)
    psi = sim.zero(S)
    U1 = [np.einsum('sab,sbc,cd->sad', sim.ry(A[:, q]), sim.rz(A[:, q]), H2) for q in range(n)]
    U2 = [sim.rz(A[:, q]) for q in range(n)]
    for _ in range(reps):
        for q in range(n):
            psi = sim.apply_1q(psi, q, U1[q])
        if ent:
            for i in range(n - 1):
                psi = sim.cx(psi, i, i + 1)
        for q in range(n):
            psi = sim.apply_1q(psi, q, U2[q])
    return psi


def states(family, scale, ent, F, n_jobs=1, rows=100):
    """State vectors (S, 2^n) of the circuit `family` on angles scale * F."""
    reps = int(family.split('_r')[1])
    chunks = [F[a:a + rows] for a in range(0, len(F), rows)]
    out = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_bsp_chunk)(scale * c, reps, ent) for c in chunks)
    return np.concatenate(out)


# ----------------------------------------------------------------------------- density matrices and Born-rule scores
def density_scores(Pa, Pb_list, ranks):
    """Pa: feature vectors of the stored rows (N, D), unit norm, real or complex.  rho = mean_i |a_i><a_i|.
    Returns {rank: [<b|rho_rank|b> for each block in Pb_list]}.  Rank 0 = the full matrix, computed as the mean of
    the squared overlaps (the mean fidelity kernel); rank R = the R leading eigenvectors of rho."""
    out = {}
    if 0 in ranks:
        PaH = Pa.conj().T
        out[0] = [np.concatenate([(np.abs(Pb[a:a + 500] @ PaH) ** 2).mean(axis=1) for a in range(0, len(Pb), 500)])
                  for Pb in Pb_list]
    R = sorted(r for r in ranks if r > 0)
    if R:
        N, D = Pa.shape
        if N < D:
            # fewer stored rows than dimensions: eigenvectors of rho from the N x N Gram matrix (same rho, cheaper).
            # rho = B B^dagger / N with B = Pa^T; if (B^dagger B / N) u = w u then rho (B u) = w (B u), |B u|^2 = N w.
            w, U = sla.eigh((Pa.conj() @ Pa.T) / N, driver='evd')
            w, U = w[::-1][:R[-1]], U[:, ::-1][:, :R[-1]]
            keep = w > 1e-13
            w = np.where(keep, w, 0.0)
            V = (Pa.T @ U) / np.sqrt(N * np.where(keep, w, 1.0))
        else:
            rho = (Pa.T @ Pa.conj()) / N                       # rho_jk = mean a_j conj(a_k)
            w, V = sla.eigh(rho, driver='evd')
            del rho
            w, V = w[::-1][:R[-1]], V[:, ::-1][:, :R[-1]]
            w = np.clip(w, 0.0, None)
        Vc = V.conj()
        pr = [np.abs(Pb @ Vc) ** 2 for Pb in Pb_list]      # |<v_m|b>|^2
        for r in R:
            out[r] = [p[:, :r] @ w[:r] for p in pr]
    return out


def rff_features(X, gamma, dim=RFF_DIM, seed=SEED):
    """Random Fourier features of the Gaussian kernel exp(-gamma |x - x'|^2), scaled to unit norm (the classical
    density-matrix estimator of the same dimension as the 12-qubit state)."""
    rng = np.random.RandomState(seed)
    W = rng.normal(size=(X.shape[1], dim)) * np.sqrt(2.0 * gamma)
    b = rng.uniform(0, 2 * np.pi, size=dim)
    Z = np.cos(X @ W + b)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- metrics
def auc(y, s):
    s = np.nan_to_num(np.asarray(s, float), nan=0.0, posinf=1e300, neginf=-1e300)
    return float(roc_auc_score(y, s))


def ece(y, p, bins=15):
    """Expected calibration error of the probability of class 1, `bins` equal-mass bins."""
    o = np.argsort(p, kind='stable')
    e = 0.0
    for idx in np.array_split(o, bins):
        if len(idx):
            e += len(idx) / len(y) * abs(y[idx].mean() - p[idx].mean())
    return float(e)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def risk_coverage(y, p):
    """Selective prediction with confidence max(p, 1 - p) and the label p >= 0.5.  Returns the area under the
    risk-coverage curve and the accuracy at coverage 0.7, 0.8 and 0.9."""
    conf = np.maximum(p, 1 - p)
    err = ((p >= 0.5).astype(int) != y).astype(float)
    o = np.argsort(-conf, kind='stable')
    risk = np.cumsum(err[o]) / np.arange(1, len(y) + 1)
    acc = [float(1 - risk[int(np.ceil(c * len(y))) - 1]) for c in (0.7, 0.8, 0.9)]
    return float(risk.mean()), acc


def metrics(y, p):
    a, acc = risk_coverage(y, p)
    return {'ece': ece(y, p), 'brier': brier(y, p), 'aurc': a, 'acc_cov70': acc[0], 'acc_cov80': acc[1],
            'acc_cov90': acc[2], 'acc_full': float(((p >= 0.5).astype(int) == y).mean())}


# ----------------------------------------------------------------------------- self test (no data read)
def self_test():
    rng = np.random.RandomState(0)
    out = []
    for n in (4, 6):
        A = rng.uniform(-1, 1, size=(5, n))
        sim = kernels.Sim(n)
        for reps in (1, 2):
            d = float(np.abs(_bsp_chunk(A, reps, True) - sim.bsp_reps(A, reps)).max())
            out.append((f'bsp_r{reps}_n{n}_max_abs_diff_to_repository_circuit', d, d < 1e-12))
        d = float(np.abs(_bsp_chunk(A, 1, True) - kernels.bsp_statevectors(A)).max())
        out.append((f'bsp_r1_n{n}_max_abs_diff_to_paper_circuit', d, d < 1e-12))
    n = 6
    A = rng.uniform(-2, 2, size=(40, n))
    B = rng.uniform(-2, 2, size=(7, n))
    for fam in FAMILIES:
        for ent in (True, False):
            pa, pb = states(fam, 1.0, ent, A), states(fam, 1.0, ent, B)
            d = float(np.abs((np.abs(pa) ** 2).sum(1) - 1).max())
            out.append((f'{fam}_ent{int(ent)}_norm_error', d, d < 1e-10))
            sc = density_scores(pa, [pb], [0, 2 ** n, 3])
            ref = (np.abs(pb @ pa.conj().T) ** 2).mean(axis=1)                 # mean fidelity kernel
            d = float(np.abs(sc[0][0] - ref).max())
            out.append((f'{fam}_ent{int(ent)}_born_score_equals_mean_fidelity_kernel', d, d < 1e-12))
            d = float(np.abs(sc[2 ** n][0] - ref).max())
            out.append((f'{fam}_ent{int(ent)}_all_eigenvectors_equal_full_matrix', d, d < 1e-10))
            ok = bool((sc[3][0] <= ref + 1e-12).all() and (sc[3][0] >= 0).all() and (ref <= 1 + 1e-12).all())
            out.append((f'{fam}_ent{int(ent)}_rank3_score_between_0_and_full', float(ok), ok))
        K = np.abs(states(fam, 1.0, False, A) @ states(fam, 1.0, False, A).conj().T) ** 2
        Kp = np.ones_like(K)
        for q in range(n):
            p1 = _bsp_chunk(A[:, q:q + 1], int(fam.split('_r')[1]), False)
            Kp *= np.abs(p1 @ p1.conj().T) ** 2
        d = float(np.abs(K - Kp).max())
        out.append((f'{fam}_no_entangler_equals_product_kernel_max_abs_diff', d, d < 1e-10))
        Ke = np.abs(states(fam, 1.0, True, A) @ states(fam, 1.0, True, A).conj().T) ** 2
        d = float(np.abs(Ke - K).max())
        out.append((f'{fam}_entangler_changes_kernel_max_abs_diff', d, d > 1e-3))
    pa, pb = states('bsp_r2', 1.0, True, rng.uniform(-2, 2, size=(100, n))), states('bsp_r2', 1.0, True, B)
    sc = density_scores(pa, [pb], [0, 2 ** n, 5])
    d = float(np.abs(sc[2 ** n][0] - sc[0][0]).max())
    out.append(('more_rows_than_dimensions_all_eigenvectors_equal_full_matrix', d, d < 1e-10))
    rho = (pa.T @ pa.conj()) / len(pa)
    w, V = np.linalg.eigh(rho)
    ref5 = (np.abs(pb @ V[:, ::-1][:, :5].conj()) ** 2) @ w[::-1][:5]
    d = float(np.abs(sc[5][0] - ref5).max())
    out.append(('rank5_matches_direct_eigendecomposition_rows_above_dimensions', d, d < 1e-10))
    pa = pa[:40]
    rho = (pa.T @ pa.conj()) / len(pa)
    w, V = np.linalg.eigh(rho)
    ref5 = (np.abs(pb @ V[:, ::-1][:, :5].conj()) ** 2) @ w[::-1][:5]
    d = float(np.abs(density_scores(pa, [pb], [5])[5][0] - ref5).max())
    out.append(('rank5_matches_direct_eigendecomposition_rows_below_dimensions', d, d < 1e-10))
    X = rng.uniform(-1, 1, size=(30, 12))
    Z = rff_features(X, 0.3)
    d = float(np.abs((Z ** 2).sum(1) - 1).max())
    out.append(('rff_norm_error', d, d < 1e-10))
    sc = density_scores(Z[:20], [Z[20:]], [0, 20])
    d = float(np.abs(sc[0][0] - sc[20][0]).max())
    out.append(('rff_rank_of_rows_equals_full_matrix', d, d < 1e-10))
    y = np.r_[np.zeros(500), np.ones(500)].astype(int)
    p = np.r_[np.full(500, 0.2), np.full(500, 0.8)]
    m = metrics(y, p)
    ok = abs(ece(y, p, bins=10) - 0.2) < 1e-9 and abs(m['brier'] - 0.04) < 1e-9 and m['aurc'] == 0.0   # 10 bins: no mixed bin
    out.append(('metric_toy_case', float(ok), bool(ok)))
    return out


if __name__ == '__main__':
    for name, v, ok in self_test():
        print(f'{name},{v:.3e},{int(ok)}')
