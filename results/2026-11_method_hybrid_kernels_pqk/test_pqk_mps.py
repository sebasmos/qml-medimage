"""Check pqk_bloch_mps against the statevector simulator (qml_exact.kernels.Sim.bloch). Run from this folder."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from qml_exact import kernels
from pqk_mps import pqk_bloch_mps

rng = np.random.RandomState(0)
worst = 0.0
for n in (1, 2, 3, 6, 8, 10):
    F = rng.uniform(-1, 1, size=(40, n)) * np.pi
    sim = kernels.Sim(n)
    ref = sim.bloch(kernels.bsp_statevectors(F))
    got = pqk_bloch_mps(F)
    err = float(np.abs(ref - got).max())
    worst = max(worst, err)
    print(f'n={n}: max |diff| = {err:.2e}')
big = pqk_bloch_mps(rng.uniform(-1, 1, size=(5, 256)))
print('n=256 finite:', bool(np.isfinite(big).all()), 'range', float(big.min()), float(big.max()))
assert worst < 1e-10, worst
print('OK')
