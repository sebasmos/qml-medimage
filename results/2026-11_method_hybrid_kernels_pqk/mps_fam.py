"""
mps_fam.py -- a third feature-map family for the matrix-product-state simulator of mps_general.py (blind spot B07 of issue #60, follow-up F1), without touching mps_general.py.

  tfi   Hamiltonian evolution of a transverse-field Ising chain with DATA-DEPENDENT couplings, open chain, angles A of shape (S, n):
        per repetition: Rx(2 a_i) = exp(-i a_i X_i) on every qubit, then exp(-i a_i a_{i+1} Z_i Z_{i+1}) on every neighbouring pair; after the last repetition a final Rx(2 a_i) layer.
        Unlike the zz circuit the layers do not commute; unlike the hwe circuit the entangling angle is not fixed (hwe has a CZ) but depends on the data.

build(A, circuit, reps, chi, use_gpu): 'tfi' is built here, any other circuit is passed on to mps_general.build, so this module can replace mps_general in a driver.
The bond dimension of tfi after r repetitions is at most 2**r (r nearest-neighbour entangling layers), so chi = 2**reps is exact; the discarded weight is returned and must be ~0.
State tensors T[k] have shape (S, chi, 2, chi), as in mps_general.
"""
import numpy as np

import mps_general as M


def _rx(theta, xp):
    """Rx(theta) = exp(-i theta X / 2), shape (S, 2, 2)."""
    c, s = xp.cos(theta / 2.0), xp.sin(theta / 2.0)
    U = xp.zeros((len(theta), 2, 2), dtype=xp.complex128)
    U[:, 0, 0] = c
    U[:, 1, 1] = c
    U[:, 0, 1] = -1j * s
    U[:, 1, 0] = -1j * s
    return U


def build(A, circuit, reps, chi, use_gpu=False):
    """Returns (T, max_discarded_weight)."""
    if circuit != 'tfi':
        return M.build(A, circuit, reps, chi, use_gpu)
    xp = M._xp(use_gpu)
    A = xp.asarray(A, dtype=xp.float64)
    S, n = A.shape
    T = M.zero_state(S, n, chi, xp)
    worst, fwd = 0.0, True                                           # sweep direction of the diagonal gates (mixed canonical form, as in mps_general.build)
    for _ in range(reps):
        for k in range(n):
            M.apply_1q(T, k, _rx(2.0 * A[:, k], xp), xp)
        order = range(n - 1) if fwd else range(n - 2, -1, -1)
        for k in order:                                              # exp(-i th Z Z): phase exp(-i th) for equal bits, exp(+i th) for different bits
            th = A[:, k] * A[:, k + 1]
            f = xp.zeros((S, 2, 2), dtype=xp.complex128)
            f[:, 0, 0] = xp.exp(-1j * th)
            f[:, 1, 1] = f[:, 0, 0]
            f[:, 0, 1] = xp.exp(1j * th)
            f[:, 1, 0] = f[:, 0, 1]
            worst = max(worst, float(M.apply_diag2(T, k, f, chi, xp, forward=fwd).max()))
        fwd = not fwd
    for k in range(n):
        M.apply_1q(T, k, _rx(2.0 * A[:, k], xp), xp)
    return T, worst
