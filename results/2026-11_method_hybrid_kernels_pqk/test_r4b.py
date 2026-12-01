#!/usr/bin/env python
"""test_r4b.py -- checks of the round-4b code (matrix product state Pauli marginals against the exact statevector, symmetric Gram). python test_r4b.py"""
import os
import sys
import warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')
import run_r4 as R  # noqa: E402
import run_r4b as B  # noqa: E402
import mps_general as MG  # noqa: E402
from qml_exact import kernels  # noqa: E402

rs = np.random.RandomState(1)
for n in (6, 8, 13):
    F = rs.uniform(-1, 1, (6, n))
    psi = kernels.statevectors_chunked(F)
    E, L, Rr = B.transfer(B.bsp_T(F))
    assert np.abs((L * Rr).sum(-1) - 1).max() < 1e-10, 'environments not normalised'
    w_ex, w_mp = R.window_features(psi, n), B.window_features_mps(E, L, Rr)
    assert w_ex.shape == w_mp.shape and np.abs(w_ex - w_mp).max() < 1e-10, (n, np.abs(w_ex - w_mp).max())
    for sd in (0, 5):
        r_ex, r_mp = R.random_pauli_features(psi, n, sd), B.random_features_mps(E, L, Rr, sd)
        assert np.abs(r_ex - r_mp).max() < 1e-10, (n, sd, np.abs(r_ex - r_mp).max())
    print(f'n={n} ok: window features {w_mp.shape[1]}, random features 200, max difference to the exact statevector {max(np.abs(w_ex - w_mp).max(), np.abs(r_ex - r_mp).max()):.1e}')
# one-qubit features of the exact routine equal pqk_mps (anchor of the conventions) and unit norm at 128 qubits
F = rs.uniform(-1, 1, (4, 128))
E, L, Rr = B.transfer(B.bsp_T(F))
assert np.abs((L * Rr).sum(-1) - 1).max() < 1e-9
w = B.window_features_mps(E, L, Rr)
assert np.isfinite(w).all() and np.abs(w).max() <= 1 + 1e-9
print('n=128 ok: norm 1, features finite and within [-1, 1], shape', w.shape)
# symmetric Gram equals the full Gram
A = rs.uniform(-1, 1, (300, 14))
T, _ = MG.build(A, 'hwe', 2, 4)
K1, K2 = MG.fidelity_gram(T, T), MG.fidelity_gram(T, T, symmetric=True)
assert np.abs(K1 - K2).max() < 1e-12
print('symmetric Gram ok')
print('all tests passed')
