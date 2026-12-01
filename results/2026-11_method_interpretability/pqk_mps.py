"""
pqk_mps.py -- exact one-qubit reduced states (X, Y, Z expectations) of the paper's BSP circuit at any
qubit count, from the bond-dimension-2 structure of its state.  Used by run_scale.py (issue #60, stage 2).

State: H; Rz(t) Ry(t); CX chain cx(i, i+1); Rz(t).  After the CX chain bit i is the prefix parity
b'_i = b_0 xor ... xor b_i, so in the b' basis the amplitude is a product of nearest-neighbour factors
    amp(b') = prod_i T_i[b'_{i-1}, b'_i],   T_i[l, s] = phi_{l xor s}(t_i) * z_i(s),  b'_{-1} = 0,
with phi, z as in qml_exact.kernels.site_tensors (phi0, phi1 = components of Ry Rz H|0>, z_i(0) = e^{-i t/2},
z_i(1) = e^{+i t/2}).  The reduced state of qubit k is
    rho_k[s, s'] = sum_l L_k[l] T_k[l, s] conj(T_k[l, s']) R_{k+1}[s, s'],
L_k = probability-like left vector (diagonal only, since every earlier site is traced), R_{k+1} the right
environment (R_n = 1).  Output layout matches qml_exact.kernels.Sim.bloch: [x (n), y (n), z (n)].
"""
import numpy as np


def pqk_bloch_mps(F):
    """F: angles (S, n) -> (S, 3n) float64 [<X_k>, <Y_k>, <Z_k>]."""
    half = F.T / 2.0                                         # (n, S)
    c, s = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half), np.exp(1j * half)
    p0 = (c * e_m - s * e_p) / np.sqrt(2.0)
    p1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    z0 = e_m                                                 # z_k(0); z_k(1) = conj(z0)
    n, S = p0.shape
    A0, A1 = np.abs(p0) ** 2, np.abs(p1) ** 2
    # right diagonal d[i][l] = sum_t |phi_{l xor t}(i)|^2 d[i+1][t],  d[n] = 1
    d = np.ones((n + 2, 2, S))
    for i in range(n - 1, -1, -1):
        d[i, 0] = A0[i] * d[i + 1, 0] + A1[i] * d[i + 1, 1]
        d[i, 1] = A1[i] * d[i + 1, 0] + A0[i] * d[i + 1, 1]
    out = np.empty((S, 3 * n))
    L0 = np.ones(S)                                          # left vector over l = b'_{k-1}, starts at l = 0
    L1 = np.zeros(S)
    for k in range(n):
        if k == n - 1:
            R00 = R11 = np.ones(S)
            R10 = np.ones(S, dtype=np.complex128)
        else:
            k1 = k + 1
            dd0, dd1 = d[k + 2, 0], d[k + 2, 1]
            R00 = A0[k1] * dd0 + A1[k1] * dd1
            R11 = A1[k1] * dd0 + A0[k1] * dd1
            R10 = p1[k1] * np.conj(p0[k1]) * dd0 + p0[k1] * np.conj(p1[k1]) * dd1
        rho00 = (L0 * A0[k] + L1 * A1[k]) * R00
        rho11 = (L0 * A1[k] + L1 * A0[k]) * R11
        zz = np.conj(z0[k]) * np.conj(z0[k])                 # z_k(1) conj(z_k(0)) = conj(z0) conj(z0)
        rho10 = (L0 * p1[k] * np.conj(p0[k]) + L1 * p0[k] * np.conj(p1[k])) * zz * R10
        out[:, k] = 2.0 * rho10.real
        out[:, n + k] = 2.0 * rho10.imag
        out[:, 2 * n + k] = rho00 - rho11
        # left update: L'[s] = sum_l L[l] |phi_{l xor s}|^2
        L0, L1 = L0 * A0[k] + L1 * A1[k], L0 * A1[k] + L1 * A0[k]
    return out
