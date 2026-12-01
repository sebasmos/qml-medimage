"""Test mps_general against the exact simulator (qml_exact.kernels.Sim): norms, fidelity Gram, Bloch vectors. Usage: python test_mps_general.py [gpu]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import mps_general as M
from qml_exact.kernels import Sim

GPU = len(sys.argv) > 1 and sys.argv[1] == 'gpu'
xp = M._xp(GPU)
rng = np.random.RandomState(0)


def hwe_open_reference(sim, A, reps):
    psi = sim.zero(A.shape[0])
    for _ in range(reps):
        for q in range(sim.n):
            psi = sim.apply_1q(psi, q, sim.ry(A[:, q]))
        for a in range(sim.n - 1):
            psi = sim.cz(psi, a, a + 1)
    for q in range(sim.n):
        psi = sim.apply_1q(psi, q, sim.ry(A[:, q]))
    return psi


worst = 0.0
for n in (6, 8, 10):
    A = rng.uniform(-1, 1, size=(12, n)) * 1.3
    sim = Sim(n)
    for name, circ, reps in [('zz_r1', 'zz', 1), ('zz_r2', 'zz', 2), ('hwe_r2', 'hwe', 2), ('hwe_r3', 'hwe', 3)]:
        psi = sim.zz_featuremap(A, reps) if circ == 'zz' else hwe_open_reference(sim, A, reps)
        ref_K = np.abs(psi @ psi.conj().T) ** 2
        ref_b = sim.bloch(psi)
        res = []
        for chi in (4, 8, 16):
            T, disc = M.build(A, circ, reps, chi, use_gpu=GPU)
            res.append((chi, disc))
            if disc < 1e-20:
                break
        chi, disc = res[-1]
        nrm = M.norms(T, xp)
        K = M.fidelity_gram(T, T, 8, 8)
        Ks = M.fidelity_gram(T, T, 5, 5, symmetric=True)
        assert float(np.abs((Ks.get() if GPU else Ks) - (K.get() if GPU else K)).max()) < 1e-12, 'symmetric shortcut differs'
        b = M.bloch(T, xp)
        eK = float(np.abs((K.get() if GPU else K) - ref_K).max()); eb = float(np.abs((b.get() if GPU else b) - ref_b).max()); en = float(np.abs((nrm.get() if GPU else nrm) - 1).max())
        if name != 'hwe_r3':                                         # hwe_r3 needs chi > 16: shown only to illustrate truncation
            worst = max(worst, eK, eb, en)
        print(f'n={n} {name}: chi needed {chi} (discarded {disc:.1e}) | max |norm-1| {en:.1e} | max |dK| {eK:.1e} | max |dBloch| {eb:.1e}')
assert worst < 1e-9, worst
print('OK, worst', worst)
