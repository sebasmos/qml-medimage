#!/usr/bin/env python
"""
p6_lib.py -- results/2026-11_pos_p6_noise_model: exact simulation of the paper's circuit under a local,
device-like noise model at any number of qubits.

The circuit (qve.core.make_bsp: H; Rz(x) Ry(x); CX chain cx(k, k+1); Rz(x)) is a staircase, so its noisy
density operator is a matrix product operator.  Written in the Pauli basis (rho = 2^-q sum_P r_P P, local
index I, X, Y, Z) every gate and every local noise channel is a real matrix, and

  * the noisy state of one data point is a chain of real tensors of bond dimension 4,
  * a one- or two-qubit expectation is one coefficient of that chain,
  * measurement outcomes are sampled exactly, site by site, from the chain,
  * the inversion-test probability P(all zero) of U^dagger(y) U(x) is a transfer contraction of width 16.

Noise model (RUNBOOK.md): depolarising channel after every physical gate (one-qubit sx pulses and the
two-qubit gate), rates per qubit and per edge from a device calibration table; readout assignment errors per
qubit, asymmetric.  Gate count per logical gate: preparation block (H, Rz, Ry) = 2 sx; each CX = the
two-qubit gate followed by one sx on the target (in U^dagger: one sx on the target, then the two-qubit gate);
Rz = virtual, no error; change of measurement basis to X or Y = 1 sx.

Aer convention for the depolarising parameter lam: E(rho) = (1 - lam) rho + lam I / d.
An average gate error e (randomised benchmarking) corresponds to lam = e d / (d - 1): 2 e for one qubit,
4 e / 3 for two qubits.

Self-test: python p6_lib.py  (noiseless limit against the repository's exact kernels, a dense
density-matrix simulation written independently in the Hilbert space, the sampler).
"""
import numpy as np

_P = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
      np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]


def ptm_1q(U):
    return np.array([[0.5 * np.trace(_P[i] @ U @ _P[j] @ U.conj().T).real for j in range(4)] for i in range(4)])


def ptm_2q(U):
    B = [np.kron(a, b) for a in _P for b in _P]
    return np.array([[0.25 * np.trace(B[i] @ U @ B[j] @ U.conj().T).real for j in range(16)] for i in range(16)])


_CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)   # control (x) target
C4 = ptm_2q(_CX).reshape(4, 4, 4, 4)            # [control out, target out, control in, target in]
ID4 = np.eye(16).reshape(4, 4, 4, 4)
E00 = np.zeros((4, 4, 4, 4))
E00[0, 0, 0, 0] = 1.0
HM = ptm_1q(np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2.0))
SDG = ptm_1q(np.diag([1.0, -1j]))
BASES = ['X', 'Y', 'Z']


def rz_ptm(t):
    """(N,) -> (N, 4, 4): rho -> Rz(t) rho Rz(t)^dagger, Rz(t) = exp(-i t Z / 2)."""
    R = np.zeros((len(t), 4, 4))
    c, s = np.cos(t), np.sin(t)
    R[:, 0, 0] = 1.0
    R[:, 3, 3] = 1.0
    R[:, 1, 1] = c
    R[:, 2, 1] = s
    R[:, 1, 2] = -s
    R[:, 2, 2] = c
    return R


def ry_ptm(t):
    """Ry(t) = exp(-i t Y / 2)."""
    R = np.zeros((len(t), 4, 4))
    c, s = np.cos(t), np.sin(t)
    R[:, 0, 0] = 1.0
    R[:, 2, 2] = 1.0
    R[:, 1, 1] = c
    R[:, 3, 1] = -s
    R[:, 1, 3] = s
    R[:, 3, 3] = c
    return R


def dep_vec(lam):
    return np.array([1.0, 1.0 - lam, 1.0 - lam, 1.0 - lam])


# ----------------------------------------------------------------------------- noise levels
def level(q, lam1=None, lam2=None, e01=None, e10=None):
    """lam1 (q,): one-qubit depolarising parameter per sx; lam2 (q-1,): two-qubit depolarising parameter per
    edge (k, k+1); e01 (q,): P(read 1 | prepared 0); e10 (q,): P(read 0 | prepared 1)."""
    z = np.zeros(q)
    return {'q': q, 'lam1': z.copy() if lam1 is None else np.asarray(lam1, float)[:q],
            'lam2': np.zeros(q - 1) if lam2 is None else np.asarray(lam2, float)[:q - 1],
            'e01': z.copy() if e01 is None else np.asarray(e01, float)[:q],
            'e10': z.copy() if e10 is None else np.asarray(e10, float)[:q]}


def level_from_table(tab, q, scale=1.0):
    """tab: dict of arrays along the chosen line of qubits (sx_error, cz_error to the next qubit,
    p_meas1_prep0, p_meas0_prep1).  scale multiplies every error (clipped)."""
    lam1 = np.clip(2.0 * scale * np.asarray(tab['sx_error'][:q], float), 0.0, 1.0)
    lam2 = np.clip(4.0 / 3.0 * scale * np.asarray(tab['cz_error'][:q - 1], float), 0.0, 1.0)
    e01 = np.clip(scale * np.asarray(tab['p_meas1_prep0'][:q], float), 0.0, 0.5)
    e10 = np.clip(scale * np.asarray(tab['p_meas0_prep1'][:q], float), 0.0, 0.5)
    return level(q, lam1, lam2, e01, e10)


# ----------------------------------------------------------------------------- noisy state as a chain
def _gate_fwd(lev, k, entangle):
    """CX on (k, k+1) of U(x): two-qubit gate, two-qubit depolarising, then one sx error on the target."""
    if not entangle:
        return ID4
    l2 = lev['lam2'][k]
    M = (1.0 - l2) * C4 + l2 * E00
    return M * dep_vec(lev['lam1'][k + 1])[None, :, None, None]


def _gate_bwd(lev, k, entangle):
    """CX on (k, k+1) of U^dagger(y): one sx error on the target, two-qubit gate, two-qubit depolarising."""
    if not entangle:
        return ID4
    l2 = lev['lam2'][k]
    M = (1.0 - l2) * C4 + l2 * E00
    return M * dep_vec(lev['lam1'][k + 1])[None, None, None, :]


def state_chain(A, lev, entangle=True):
    """A: angles (N, q).  Returns site tensors T[k] of shape (N, l, 4, r) (l = 1 at k = 0, r = 1 at k = q-1)
    of the noisy state U(x)|0> including the final Rz(x) layer."""
    N, q = A.shape
    c, s = np.cos(A), np.sin(A)
    v = np.stack([np.ones_like(A), c * c, s, -s * c], axis=2)                 # Ry Rz H |0><0|
    if entangle or True:
        v[:, :, 1:] *= ((1.0 - lev['lam1']) ** 2)[None, :, None]              # preparation block = 2 sx
    T = []
    for k in range(q - 1):
        M = _gate_fwd(lev, k, entangle)
        Ak = np.einsum('scab,nb->nasc', M, v[:, k + 1], optimize=True)        # (N, a, s, c)
        if k == 0:
            Ak = np.einsum('na,nasc->nsc', v[:, 0], Ak, optimize=True)[:, None]
        T.append(Ak)
    T.append(np.broadcast_to(np.eye(4)[None, :, :, None], (N, 4, 4, 1)).copy())
    if q == 1:
        T = [v[:, 0][:, None, :, None].copy()]
    for k in range(q):
        T[k] = np.einsum('nst,nltr->nlsr', rz_ptm(A[:, k]), T[k], optimize=True)
    return T


def _trace_vectors(T):
    q = len(T)
    N = T[0].shape[0]
    Lt = [np.ones((N, 1, 1))]
    for k in range(q - 1):
        Lt.append(Lt[k] @ T[k][:, :, 0, :])
    Rt = [None] * q
    Rt[q - 1] = np.ones((N, 1, 1))
    for k in range(q - 1, 0, -1):
        Rt[k - 1] = T[k][:, :, 0, :] @ Rt[k]
    return Lt, Rt


def _basis_map(b, lam1_k):
    """Real map applied to the physical index before a Z measurement; one sx error for X and Y."""
    if b == 'Z':
        return np.eye(4)
    d = np.diag(dep_vec(lam1_k))
    return d @ HM if b == 'X' else d @ HM @ SDG


def local_exact(T, lev):
    """Exact expectations of the measured parities, readout error included.
    Returns E1 (N, 3, q) for bases X, Y, Z and E2 (N, 3, q-1) for neighbours in the same basis."""
    q = len(T)
    N = T[0].shape[0]
    Lt, Rt = _trace_vectors(T)
    a = 1.0 - lev['e01'] - lev['e10']
    cc = lev['e10'] - lev['e01']
    E1 = np.empty((N, 3, q))
    E2 = np.empty((N, 3, max(q - 1, 0)))
    for bi, b in enumerate(BASES):
        Mk = []
        for k in range(q):
            m = np.array([cc[k], 0.0, 0.0, a[k]]) @ _basis_map(b, lev['lam1'][k])
            Mk.append(np.einsum('s,nlsr->nlr', m, T[k]))
        for k in range(q):
            E1[:, bi, k] = (Lt[k] @ Mk[k] @ Rt[k])[:, 0, 0]
        for k in range(q - 1):
            E2[:, bi, k] = (Lt[k] @ Mk[k] @ Mk[k + 1] @ Rt[k + 1])[:, 0, 0]
    return E1, E2


def local_sample(T, lev, shots, rng):
    """Exact sampling of `shots` outcomes per basis (X, Y, Z on all qubits at once: three circuits per data
    point), readout error included.  Returns the estimated E1 (N, 3, q) and E2 (N, 3, q-1)."""
    q = len(T)
    N = T[0].shape[0]
    _, Rt = _trace_vectors(T)
    a = 1.0 - lev['e01'] - lev['e10']
    cc = lev['e10'] - lev['e01']
    E1 = np.empty((N, 3, q))
    E2 = np.empty((N, 3, max(q - 1, 0)))
    for bi, b in enumerate(BASES):
        L = np.ones((N, shots, 1))
        z = np.empty((N, shots, q), dtype=np.int8)
        for k in range(q):
            B = _basis_map(b, lev['lam1'][k])
            w0 = 0.5 * np.array([1.0 + cc[k], 0.0, 0.0, a[k]]) @ B
            w1 = 0.5 * np.array([1.0 - cc[k], 0.0, 0.0, -a[k]]) @ B
            W0 = np.einsum('s,nlsr->nlr', w0, T[k])
            W1 = np.einsum('s,nlsr->nlr', w1, T[k])
            v0, v1 = L @ W0, L @ W1
            p0 = np.clip((v0 @ Rt[k])[:, :, 0], 0.0, None)
            p1 = np.clip((v1 @ Rt[k])[:, :, 0], 0.0, None)
            one = rng.random((N, shots)) * (p0 + p1) >= p0
            z[:, :, k] = 1 - 2 * one
            L = np.where(one[:, :, None], v1, v0) / np.where(one, p1, p0)[:, :, None]
        E1[:, bi] = z.mean(axis=1)
        if q > 1:
            E2[:, bi] = (z[:, :, :-1] * z[:, :, 1:]).mean(axis=1, dtype=np.float64)
    return E1, E2


def features(E1, E2, kind):
    """p1: the 3q one-qubit expectations; p2: p1 plus the 3(q-1) connected neighbour correlators
    <P_k P_k+1> - <P_k><P_k+1> (zero for every product state when there is no noise and no sampling)."""
    N = E1.shape[0]
    f1 = E1.reshape(N, -1)
    if kind == 'p1':
        return f1
    conn = E2 - E1[:, :, :-1] * E1[:, :, 1:]
    return np.concatenate([f1, conn.reshape(N, -1)], axis=1)


# ----------------------------------------------------------------------------- inversion-test probability
def fidelity_noisy(Tx, Ay, lev, entangle=True, chunk=96):
    """P(all zero is read) for the circuit U^dagger(y) U(x): rows = states of Tx (from state_chain, same
    level), columns = rows of Ay (angles).  Exact under the noise model."""
    q = len(Tx)
    Nx, Ny = Tx[0].shape[0], Ay.shape[0]
    a = 1.0 - lev['e01'] - lev['e10']
    cc = lev['e10'] - lev['e01']
    h, rzm = [], []
    for k in range(q):
        U = (np.diag(dep_vec(lev['lam1'][k]) ** 2) @ HM)[None] @ rz_ptm(-Ay[:, k]) @ ry_ptm(-Ay[:, k])
        g = 0.5 * np.array([1.0 + cc[k], 0.0, 0.0, a[k]])
        h.append(np.einsum('i,yio->yo', g, U))
        rzm.append(rz_ptm(-Ay[:, k]))
    GR = []
    for j in range(q - 1):
        M = _gate_bwd(lev, j, entangle)                                    # [e, o, t, f]
        G = np.einsum('eotf,yo->ytfe', M, h[j + 1], optimize=True)
        GR.append(np.ascontiguousarray(np.einsum('yts,ytfe->ysfe', rzm[j], G, optimize=True)))
    K = np.empty((Nx, Ny))
    for s0 in range(0, Nx, chunk):
        sl = slice(s0, min(s0 + chunk, Nx))
        X = sl.stop - sl.start
        Env = np.einsum('xls,yes->xyle', Tx[q - 1][sl, :, :, 0], rzm[q - 1], optimize=True)
        for j in range(q - 2, -1, -1):
            T1 = np.matmul(Env[:, :, None, :, :], GR[j][None])             # (X, Y, s, r, e)
            T1 = T1.reshape(X, Ny, 16, 4)
            Bx = Tx[j][sl].reshape(X, 1, Tx[j].shape[1], 16)
            Env = np.matmul(Bx, T1)
        K[sl] = np.einsum('xye,ye->xy', Env[:, :, 0, :], h[0])
    return K


# ----------------------------------------------------------------------------- independent dense check
def _dense_ops(q):
    def op(U, k):
        m = np.array([[1.0]], dtype=complex)
        for j in range(q):
            m = np.kron(m, U if j == k else _P[0])
        return m
    return op


def dense_rho(x, lev, y=None):
    """Density matrix of U(x)|0> (y None) or of U^dagger(y) U(x)|0>, by Kraus operators in the Hilbert space
    (qubit 0 = most significant).  Small q only.  Written without the Pauli-basis code above."""
    q = len(x)
    op = _dense_ops(q)
    D = 2 ** q

    def u1(rho, U, k):
        m = op(U, k)
        return m @ rho @ m.conj().T

    def dep1(rho, lam, k):
        if lam == 0:
            return rho
        return (1 - lam) * rho + lam / 4.0 * sum(u1(rho, _P[i], k) for i in range(4))

    def dep2(rho, lam, k):
        if lam == 0:
            return rho
        acc = 0
        for i in range(4):
            for j in range(4):
                m = op(_P[i], k) @ op(_P[j], k + 1)
                acc = acc + m @ rho @ m.conj().T
        return (1 - lam) * rho + lam / 16.0 * acc

    def cx(rho, k):
        P0, P1 = np.diag([1.0, 0.0]).astype(complex), np.diag([0.0, 1.0]).astype(complex)
        m = op(P0, k) + op(P1, k) @ op(_P[1], k + 1)
        return m @ rho @ m.conj().T

    Hd = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2.0)

    def rz(t):
        return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])

    def ry(t):
        return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], dtype=complex)

    rho = np.zeros((D, D), dtype=complex)
    rho[0, 0] = 1.0
    for k in range(q):
        rho = u1(rho, ry(x[k]) @ rz(x[k]) @ Hd, k)
        rho = dep1(dep1(rho, lev['lam1'][k], k), lev['lam1'][k], k)
    for k in range(q - 1):
        rho = dep2(cx(rho, k), lev['lam2'][k], k)
        rho = dep1(rho, lev['lam1'][k + 1], k + 1)
    for k in range(q):
        rho = u1(rho, rz(x[k]), k)
    if y is None:
        return rho
    for k in range(q):
        rho = u1(rho, rz(-y[k]), k)
    for k in range(q - 2, -1, -1):
        rho = dep1(rho, lev['lam1'][k + 1], k + 1)
        rho = dep2(cx(rho, k), lev['lam2'][k], k)
    for k in range(q):
        rho = u1(rho, Hd @ rz(-y[k]) @ ry(-y[k]), k)
        rho = dep1(dep1(rho, lev['lam1'][k], k), lev['lam1'][k], k)
    return rho


def dense_read_zero(rho, lev):
    """P(all zero is read) from the diagonal of rho with the per-qubit assignment errors."""
    q = lev['q']
    p = np.real(np.diag(rho))
    w = np.ones(1)
    for k in range(q):
        w = np.kron(w, np.array([1.0 - lev['e01'][k], lev['e10'][k]]))
    return float(p @ w)


def dense_outcome_probs(rho, lev, basis):
    """Distribution of the read bit strings (index: qubit 0 most significant) after the basis change."""
    q = lev['q']
    op = _dense_ops(q)
    Hd = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2.0)
    Sd = np.diag([1.0, -1j])
    for k in range(q):
        if basis == 'Z':
            continue
        U = Hd if basis == 'X' else Hd @ Sd
        m = op(U, k)
        rho = m @ rho @ m.conj().T
        lam = lev['lam1'][k]
        rho = (1 - lam) * rho + lam / 4.0 * sum(op(_P[i], k) @ rho @ op(_P[i], k).conj().T for i in range(4))
    p = np.real(np.diag(rho))
    A = np.ones((1, 1))
    for k in range(q):
        A = np.kron(A, np.array([[1.0 - lev['e01'][k], lev['e10'][k]], [lev['e01'][k], 1.0 - lev['e10'][k]]]))
    return A @ p


def self_test(verbose=True):
    """Returns a list of (name, value, passed)."""
    import os
    import sys
    out = []
    rng = np.random.default_rng(7)
    # 1 closed-form rotation maps against the generic construction
    t = rng.uniform(-3, 3, 5)
    e = 0.0
    for i in range(5):
        Rz = np.diag([np.exp(-0.5j * t[i]), np.exp(0.5j * t[i])])
        Ry = np.array([[np.cos(t[i] / 2), -np.sin(t[i] / 2)], [np.sin(t[i] / 2), np.cos(t[i] / 2)]], dtype=complex)
        e = max(e, np.abs(rz_ptm(t[i:i + 1])[0] - ptm_1q(Rz)).max(), np.abs(ry_ptm(t[i:i + 1])[0] - ptm_1q(Ry)).max())
    out.append(('rotation maps against generic construction, max abs diff', e, e < 1e-12))
    # 2 dense density matrix (independent code path), heterogeneous noise
    for q in (3, 5):
        lev = level(q, rng.uniform(0.001, 0.02, q), rng.uniform(0.005, 0.05, q - 1),
                    rng.uniform(0.0, 0.05, q), rng.uniform(0.0, 0.08, q))
        X = rng.uniform(-1.5, 1.5, (4, q))
        Y = rng.uniform(-1.5, 1.5, (3, q))
        T = state_chain(X, lev)
        K = fidelity_noisy(T, Y, lev)
        Kd = np.array([[dense_read_zero(dense_rho(x, lev, y), lev) for y in Y] for x in X])
        d = np.abs(K - Kd).max()
        out.append((f'q={q} noisy inversion-test probability against dense simulation, max abs diff', d, d < 1e-12))
        E1, E2 = local_exact(T, lev)
        d1 = d2 = 0.0
        bits = ((np.arange(2 ** q)[:, None] >> (q - 1 - np.arange(q))[None, :]) & 1)
        zz = 1 - 2 * bits
        for bi, b in enumerate(BASES):
            for n, x in enumerate(X):
                p = dense_outcome_probs(dense_rho(x, lev), lev, b)
                d1 = max(d1, np.abs(p @ zz - E1[n, bi]).max())
                d2 = max(d2, np.abs(p @ (zz[:, :-1] * zz[:, 1:]) - E2[n, bi]).max())
        out.append((f'q={q} noisy one-qubit expectations against dense simulation, max abs diff', d1, d1 < 1e-12))
        out.append((f'q={q} noisy neighbour correlators against dense simulation, max abs diff', d2, d2 < 1e-12))
    # 3 sampler: frequencies against exact expectations, z scores
    q = 6
    lev = level(q, rng.uniform(0.001, 0.02, q), rng.uniform(0.005, 0.05, q - 1),
                rng.uniform(0.0, 0.05, q), rng.uniform(0.0, 0.08, q))
    X = rng.uniform(-1.5, 1.5, (40, q))
    T = state_chain(X, lev)
    E1, E2 = local_exact(T, lev)
    S = 20000
    S1, S2 = local_sample(T, lev, S, np.random.default_rng(11))
    z1 = (S1 - E1) / np.sqrt(np.clip(1 - E1 ** 2, 1e-9, None) / S)
    z2 = (S2 - E2) / np.sqrt(np.clip(1 - E2 ** 2, 1e-9, None) / S)
    zs = np.concatenate([z1.ravel(), z2.ravel()])
    ok = abs(zs.mean()) < 0.1 and 0.9 < zs.std() < 1.1 and np.abs(zs).max() < 5.0
    out.append((f'sampler z scores (n={zs.size}): mean {zs.mean():+.3f}, sd {zs.std():.3f}, max abs', float(np.abs(zs).max()), bool(ok)))
    # 4 noiseless limit against the repository's exact kernels and Bloch vectors
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))
    try:
        from qml_exact import kernels
    except Exception as ex:                                               # pragma: no cover
        out.append((f'import of qml_exact.kernels failed ({type(ex).__name__})', float('nan'), False))
        kernels = None
    if kernels is not None:
        for q in (4, 12, 16, 20):
            X = rng.uniform(-1.0, 1.0, (6, q))
            Y = rng.uniform(-1.0, 1.0, (5, q))
            lev0 = level(q)
            T = state_chain(X, lev0)
            K = fidelity_noisy(T, Y, lev0)
            ov = kernels.mps_overlap_block(kernels.site_tensors(X), kernels.site_tensors(Y), np.arange(6))
            d = np.abs(K - np.abs(ov) ** 2).max()
            out.append((f'q={q} noiseless inversion-test probability against the exact kernel, max abs diff', d, d < 1e-10))
            if q <= 12:
                sim = kernels.Sim(q)
                bl = sim.bloch(sim.bsp_reps(X, 1))
                E1, E2 = local_exact(T, lev0)
                d = np.abs(E1.reshape(6, -1) - bl).max()
                out.append((f'q={q} noiseless one-qubit expectations against the statevector, max abs diff', d, d < 1e-10))
                psi = sim.bsp_reps(X, 1)
                zb = 1 - 2 * sim.bits
                zz = (np.abs(psi) ** 2) @ (zb[:, :-1] * zb[:, 1:])
                d = np.abs(E2[:, 2] - zz).max()
                out.append((f'q={q} noiseless ZZ neighbour correlators against the statevector, max abs diff', d, d < 1e-10))
        # product circuit: connected correlators vanish, kernel = product of one-qubit overlaps
        q = 8
        X = rng.uniform(-1.0, 1.0, (5, q))
        T = state_chain(X, level(q), entangle=False)
        E1, E2 = local_exact(T, level(q))
        d = np.abs(E2 - E1[:, :, :-1] * E1[:, :, 1:]).max()
        out.append(('product circuit: connected correlators, max abs', d, d < 1e-12))
        K = fidelity_noisy(T, X, level(q), entangle=False)
        d = np.abs(np.diag(K) - 1).max()
        out.append(('product circuit: diagonal of the kernel minus 1, max abs', d, d < 1e-12))
    if verbose:
        for name, val, ok in out:
            print(('PASS ' if ok else 'FAIL ') + f'{name}: {val:.3e}', flush=True)
    return out


if __name__ == '__main__':
    import sys
    r = self_test()
    sys.exit(0 if all(x[2] for x in r) else 1)
