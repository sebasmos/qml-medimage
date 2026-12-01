"""
mps_general.py -- batched matrix-product-state simulation of shallow nearest-neighbour feature-map circuits, for the fidelity kernel
|<psi(x)|psi(y)>|^2 and the projected kernel (one-qubit reduced states) at any qubit count, on numpy (CPU) or cupy (GPU).

Circuits (angles A of shape (S, n), one row per sample):
  zz      per repetition: H on every qubit, then the diagonal phase exp(i [ 2 sum_i a_i b_i + 2 sum_i (pi - a_i)(pi - a_{i+1}) (b_i xor b_{i+1}) ])
          (qiskit ZZFeatureMap, linear entanglement; identical to qml_exact.kernels.Sim.zz_featuremap)
  hwe     [Ry(a_i) layer; CZ chain (i, i+1)] x reps, then a final Ry(a_i) layer (open chain: the closing CZ of the ring is omitted)
Bond dimensions stay small (<= 2^layers) so a fixed padded bond dimension chi_max is exact; the discarded singular-value weight is returned
and must be ~0.  State tensors: T[k] of shape (S, chi, 2, chi).
"""
import numpy as np


def _xp(use_gpu):
    if use_gpu:
        import cupy as cp
        return cp
    return np


def zero_state(S, n, chi, xp):
    T = [xp.zeros((S, chi, 2, chi), dtype=xp.complex128) for _ in range(n)]
    for t in T:
        t[:, 0, 0, 0] = 1.0
    return T


def apply_1q(T, k, U, xp):
    """U: (S, 2, 2) or (2, 2)."""
    if U.ndim == 2:
        U = xp.broadcast_to(U, (T[k].shape[0], 2, 2))
    T[k] = xp.einsum('sab,slbr->slar', U, T[k])


def apply_diag2(T, k, f, chi, xp, forward=True):
    """Diagonal two-qubit gate on (k, k+1): amplitude factor f[s, b_k, b_{k+1}] (S, 2, 2); returns the discarded weight (S,).
    The MPS is kept in mixed canonical form by sweeping the gates of a layer in one direction: forward (k ascending) leaves the orthogonality center
    on k+1 (A = U, B = s Vh), backward (k descending) on k (A = U s, B = Vh). Then the singular values are the true Schmidt values and the
    discarded weight is the exact truncation error."""
    theta = xp.einsum('slar,srbm->slabm', T[k], T[k + 1]) * f[:, None, :, :, None]
    S, l, _, _, m = theta.shape
    M = theta.reshape(S, l * 2, 2 * m)
    U, s, Vh = xp.linalg.svd(M, full_matrices=False)
    keep = min(chi, s.shape[1])
    disc = (s[:, keep:] ** 2).sum(axis=1)
    U, s, Vh = U[:, :, :keep], s[:, :keep], Vh[:, :keep, :]
    if forward:
        A = U.reshape(S, l, 2, keep)
        B = (s[:, :, None] * Vh).reshape(S, keep, 2, m)
    else:
        A = (U * s[:, None, :]).reshape(S, l, 2, keep)
        B = Vh.reshape(S, keep, 2, m)
    if keep < chi:                                                  # pad back to the fixed bond dimension
        A = xp.concatenate([A, xp.zeros((S, l, 2, chi - keep), dtype=A.dtype)], axis=3)
        B = xp.concatenate([B, xp.zeros((S, chi - keep, 2, m), dtype=B.dtype)], axis=1)
    T[k], T[k + 1] = A, B
    return disc


def _h(xp):
    return xp.asarray(np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0))


def _ry(theta, xp):
    c, s = xp.cos(theta / 2.0), xp.sin(theta / 2.0)
    U = xp.zeros((len(theta), 2, 2), dtype=xp.complex128)
    U[:, 0, 0] = c; U[:, 0, 1] = -s; U[:, 1, 0] = s; U[:, 1, 1] = c
    return U


def build(A, circuit, reps, chi, use_gpu=False):
    """Returns (T, max_discarded_weight)."""
    xp = _xp(use_gpu)
    A = xp.asarray(A, dtype=xp.float64)
    S, n = A.shape
    T = zero_state(S, n, chi, xp)
    worst = 0.0
    fwd = True                                                       # sweep direction; the product state is canonical with the center anywhere
    if circuit == 'zz':
        H = _h(xp)
        for _ in range(reps):
            for k in range(n):
                apply_1q(T, k, H, xp)
            for k in range(n):                                       # P(2 a_k): amplitude exp(2 i a_k b_k)
                U = xp.zeros((S, 2, 2), dtype=xp.complex128)
                U[:, 0, 0] = 1.0; U[:, 1, 1] = xp.exp(2j * A[:, k])
                apply_1q(T, k, U, xp)
            order = range(n - 1) if fwd else range(n - 2, -1, -1)
            for k in order:                                          # ZZ phase 2 (pi - a_k)(pi - a_{k+1}) when b_k xor b_{k+1} = 1
                phi = 2.0 * (np.pi - A[:, k]) * (np.pi - A[:, k + 1])
                f = xp.ones((S, 2, 2), dtype=xp.complex128)
                f[:, 0, 1] = xp.exp(1j * phi); f[:, 1, 0] = xp.exp(1j * phi)
                worst = max(worst, float(apply_diag2(T, k, f, chi, xp, forward=fwd).max()))
            fwd = not fwd
    elif circuit == 'hwe':
        cz = xp.ones((S, 2, 2), dtype=xp.complex128); cz[:, 1, 1] = -1.0
        for _ in range(reps):
            for k in range(n):
                apply_1q(T, k, _ry(A[:, k], xp), xp)
            order = range(n - 1) if fwd else range(n - 2, -1, -1)
            for k in order:
                worst = max(worst, float(apply_diag2(T, k, cz, chi, xp, forward=fwd).max()))
            fwd = not fwd
        for k in range(n):
            apply_1q(T, k, _ry(A[:, k], xp), xp)
    else:
        raise ValueError(circuit)
    return T, worst


def norms(T, xp=None):
    """<psi|psi> per sample (should be 1 when nothing was truncated)."""
    xp = xp or (np if isinstance(T[0], np.ndarray) else _xp(True))
    S, chi = T[0].shape[0], T[0].shape[1]
    L = xp.zeros((S, chi, chi), dtype=xp.complex128); L[:, 0, 0] = 1.0
    for t in T:
        L = xp.einsum('sab,sapc,sbpd->scd', L, xp.conj(t), t)
    return L[:, 0, 0].real


def bloch(T, xp=None):
    """(S, 3 n) [<X_k>.., <Y_k>.., <Z_k>..] from one-qubit reduced states (same layout as Sim.bloch)."""
    xp = xp or (np if isinstance(T[0], np.ndarray) else _xp(True))
    n = len(T); S, chi = T[0].shape[0], T[0].shape[1]
    Ls = []
    L = xp.zeros((S, chi, chi), dtype=xp.complex128); L[:, 0, 0] = 1.0
    for k in range(n):
        Ls.append(L)
        L = xp.einsum('sab,sapc,sbpd->scd', L, xp.conj(T[k]), T[k])
    R = xp.zeros((S, chi, chi), dtype=xp.complex128); R[:, 0, 0] = 1.0   # right boundary: the last bond index is 0
    out = xp.empty((S, 3 * n))
    for k in range(n - 1, -1, -1):
        # rho_k[p, p'] = sum L[a, b] conj(T[a, p, c]) T[b, p', d] R[c, d]   (p = bra index of the first factor)
        W = xp.einsum('sab,sapc->sbpc', Ls[k], xp.conj(T[k]))
        rho = xp.einsum('sbpc,sbqd,scd->spq', W, T[k], R)
        c = rho[:, 0, 1]                                              # sum conj(psi_0) psi_1 = Sim.bloch's c
        out[:, k] = 2.0 * c.real
        out[:, n + k] = 2.0 * c.imag
        out[:, 2 * n + k] = (rho[:, 0, 0] - rho[:, 1, 1]).real
        R = xp.einsum('sapc,sbpd,scd->sab', xp.conj(T[k]), T[k], R)
    return out


def fidelity_gram(TA, TB, row_block=256, col_block=256, unit_diag=False, symmetric=False):
    """|<A_i|B_j>|^2 for all pairs (float64, same array module as the tensors)."""
    xp = np if isinstance(TA[0], np.ndarray) else _xp(True)
    SA, SB, chi = TA[0].shape[0], TB[0].shape[0], TA[0].shape[1]
    n = len(TA)
    K = xp.empty((SA, SB), dtype=xp.float64)
    for a in range(0, SA, row_block):
        a1 = min(a + row_block, SA)
        Ac = [xp.conj(t[a:a1]) for t in TA]
        for b in range(0, SB, col_block):
            if symmetric and b + col_block <= a:          # block below the diagonal: filled by mirroring (needs row_block == col_block, TA is TB)
                continue
            b1 = min(b + col_block, SB)
            L = xp.zeros((a1 - a, b1 - b, chi, chi), dtype=xp.complex128); L[:, :, 0, 0] = 1.0
            for k in range(n):
                M = xp.einsum('ijab,jbsd->ijasd', L, TB[k][b:b1])
                L = xp.einsum('ijasd,iasc->ijcd', M, Ac[k])
            K[a:a1, b:b1] = xp.abs(L[:, :, 0, 0]) ** 2
            if symmetric and b > a:
                K[b:b1, a:a1] = K[a:a1, b:b1].T
    if unit_diag and SA == SB:
        xp.fill_diagonal(K, 1.0)
    return K
