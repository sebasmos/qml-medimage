"""
qml_exact.kernels -- exact kernels of the paper's BSP circuit and of the alternative feature maps.

Conventions (qve/core.py::get_kernel_matrix): fidelity kernels |<psi(x)|psi(y)>|^2 rounded to 8 dp,
unit diagonal on the train Gram; the test block is test x train, rounded, no diagonal fix.

Validated in:
  * bsp_statevectors, quantum_kernel: results/2026-11_effrank/effrank_multiseed.py (job 27391563),
    checked against the saved cuTensorNet tests/save_kernels/.../K_quantum_train_full.npy
    (max |dK| 2e-4 at q = 4, 7e-3 at q = 16; the saved files come from a float32 contraction)
  * fidelity_kernel, statevectors_chunked, all_kernels, validate_vs_saved:
    results/2026-11_kernel_geometry/kernel_geometry_multiseed.py (job 27396517)
  * quantum_kernels (train + test, beta): results/2026-11_balanced_qsvm/balanced_qsvm_multiseed.py
    (job 27396374, reproduction of master_long.csv) and results/2026-11_tier3_labels/t3_common.py
  * site_tensors, mps_overlap_block, mps_kernel, beta_value: results/2026-11_scale/scale_regime_multiseed.py
    (job 27402049; MPS vs statevector max |dK| 3.8e-15 at q = 4..16)
  * Sim, statevectors, featuremap_kernels, VARIANTS: results/2026-11_featuremap_screen/featuremap_screen.py
    (jobs 27402414 + 27406469; Sim validated against qiskit Statevector by validate_sim.py, max |dK| 4e-15)
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # clone root, from this file (was ~/orcd/pool/code/QML-MedImage, a link to it)
ROWS = 256       # statevector chunk (rows); q = 16 -> 256 x 65,536 complex128 = 268 MB per chunk
CHUNK = 256      # Gram row chunk


# ----------------------------------------------------------------------------- BSP statevector
def bsp_statevectors(Xf):
    """Exact statevectors of qve.core.make_bsp (H; Rz(x) Ry(x); CX chain cx(i, i+1); Rz(x)) for each row
    of Xf (angles, shape (S, n)).  Qubit 0 is the most significant basis index.  Rows are independent,
    so chunking over rows does not change any amplitude.  [effrank_multiseed.py]"""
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


def statevectors_chunked(F, rows=ROWS):
    """bsp_statevectors in row chunks (memory).  [kernel_geometry_multiseed.py]"""
    S, n = F.shape
    psi = np.empty((S, 2 ** n), dtype=np.complex128)
    for a in range(0, S, rows):
        psi[a:a + rows] = bsp_statevectors(F[a:a + rows])
    return psi


def gram_abs2(psi_a, psi_b, chunk=CHUNK):
    """|psi_a psi_b^dagger|^2, unrounded, in row chunks -> (A, B) float64.  [balanced_qsvm_multiseed.py]
    (kernel_geometry used psi_a.conj() @ psi_b.T, the complex conjugate: |.|^2 is bitwise identical.)"""
    A = psi_a.shape[0]
    K = np.empty((A, psi_b.shape[0]), dtype=np.float64)
    psi_b_H = psi_b.conj().T
    for a in range(0, A, chunk):
        K[a:a + chunk] = np.abs(psi_a[a:a + chunk] @ psi_b_H) ** 2
    return K


def fidelity_kernel(psi_a, psi_b, chunk=CHUNK, unit_diag=False):
    """|<psi_a_i|psi_b_j>|^2 rounded to 8 dp; unit diagonal if requested.  [kernel_geometry_multiseed.py]"""
    K = np.round(gram_abs2(psi_a, psi_b, chunk), 8)
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


def quantum_kernel(Xf):
    """Train Gram of the BSP circuit: 8 dp, unit diagonal.  [effrank_multiseed.py::quantum_kernel]"""
    psi = statevectors_chunked(Xf)
    return fidelity_kernel(psi, psi, unit_diag=True)


def quantum_kernels(Ftr, Fte, beta=1.0):
    """K_train (8 dp, unit diagonal) and K_test (test x train, 8 dp) of qve.core.make_bsp on angles
    beta * F.  [balanced_qsvm_multiseed.py::quantum_kernels, t3_common.py::quantum_kernels]"""
    psi_tr = statevectors_chunked(beta * Ftr)
    psi_te = statevectors_chunked(beta * Fte)
    K_train = fidelity_kernel(psi_tr, psi_tr, unit_diag=True)
    K_test = fidelity_kernel(psi_te, psi_tr)
    del psi_tr, psi_te
    return K_train, K_test


# ----------------------------------------------------------------------------- classical kernels
def gamma_scale(Ftr):
    """sklearn gamma='scale' = 1 / (n_features * Var(F_train)).  [t3_common.py]"""
    return 1.0 / (Ftr.shape[1] * Ftr.var())


def linear_kernels(Ftr, Fte):
    return Ftr @ Ftr.T, Fte @ Ftr.T


def rbf_kernels(Ftr, Fte, gamma):
    return rbf_kernel(Ftr, gamma=gamma), rbf_kernel(Fte, Ftr, gamma=gamma)


def all_kernels(F_tr, F_te):
    """{'quantum', 'linear', 'rbf_scale'} -> (K_train, K_test) and gamma.  [kernel_geometry_multiseed.py]"""
    Kq_tr, Kq_te = quantum_kernels(F_tr, F_te)
    gamma = gamma_scale(F_tr)
    return {
        'quantum': (Kq_tr, Kq_te),
        'linear': linear_kernels(F_tr, F_te),
        'rbf_scale': rbf_kernels(F_tr, F_te, gamma),
    }, gamma


def validate_vs_saved(model, q, seed, Kq_tr, Kq_te):
    """max |dK| against the saved cuTensorNet kernels of tests/save_kernels, if present.
    [kernel_geometry_multiseed.py::validate_vs_saved]"""
    notes = []
    base = os.path.join(REPO, 'tests/save_kernels', model, 'data_type9', f'q{q}', f'seed_{seed}', 'kernels')
    for fn, K in [('K_quantum_train_full.npy', Kq_tr), ('K_quantum_test_full.npy', Kq_te)]:
        p = os.path.join(base, fn)
        if K is not None and os.path.exists(p):
            ref = np.load(p)
            if ref.shape == K.shape:
                notes.append(f'{fn}:maxabsdiff={np.abs(ref - K).max():.2e}')
            else:
                notes.append(f'{fn}:shape_mismatch{ref.shape}vs{K.shape}')
    return ';'.join(notes)


# ----------------------------------------------------------------------------- MPS kernel (any q)
def site_tensors(F):
    """Per-sample, per-site quantities, laid out (n_sites, N) for contiguous site slices.
    phi0, phi1 : components of Ry(t) Rz(t) H|0>;  z0 = exp(-i t/2) (final Rz phase for bit 0).
    [scale_regime_multiseed.py]"""
    half = F.T / 2.0                                       # (n, N)
    c, s = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half), np.exp(1j * half)
    phi0 = (c * e_m - s * e_p) / np.sqrt(2.0)
    phi1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    return np.ascontiguousarray(phi0), np.ascontiguousarray(phi1), np.ascontiguousarray(e_m)


def mps_overlap_block(A, B, rows):
    """<psi(a_i)|psi(b_j)> for i in rows, all j, by bond-dimension-2 MPS contraction
    (v_q[s] = u_s * sum_a v_{q-1}[a] w_{s xor a}).  A, B = site_tensors(...).  [scale_regime_multiseed.py]"""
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
    """K[i, j] = |<psi(Fa_i)|psi(Fb_j)>|^2 by MPS contraction, O(q) per pair; chunked over rows of Fa,
    optionally forked over `workers` processes.  [scale_regime_multiseed.py::mps_kernel]"""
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


BETAS = ['1', '1/2', '1/4', '1/sqrt(q/16)']


def beta_value(name, n):
    """Bandwidth factor on the angles.  [scale_regime_multiseed.py]"""
    return {'1': 1.0, '1/2': 0.5, '1/4': 0.25, '1/sqrt(q/16)': 1.0 / np.sqrt(n / 16.0)}[name]


# ----------------------------------------------------------------------------- feature-map screen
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


class Sim:
    """Batched exact statevectors, shape (S, 2**n); qubit 0 is the most significant index
    (same convention as bsp_statevectors).  [featuremap_screen.py::Sim]"""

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
        """qve.core.make_bsp_reps: the whole BSP block (incl. H) repeated with the same angles."""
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
    """Statevectors of one feature-map family on angles A, in row chunks.  [featuremap_screen.py]"""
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


def featuremap_kernels(variant, F_tr, F_te):
    """(K_train, K_test, extra) for one VARIANTS entry (name, family, params).  'proj' is the projected
    kernel exp(-gamma sum_k ||rho_k(x) - rho_k(y)||_F^2) with gamma = 1 / median off-diagonal squared
    distance on the training rows.  [featuremap_screen.py::quantum_kernels]"""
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


def variant_by_name(name):
    return VARIANTS[VARIANT_NAMES.index(name)]
