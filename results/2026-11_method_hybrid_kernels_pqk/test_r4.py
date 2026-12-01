#!/usr/bin/env python
"""test_r4.py -- checks of the round-4 code (run before any run of RUNBOOK rows L55 to X03). python test_r4.py"""
import itertools
import os
import sys
import warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')
import run_r4 as R  # noqa: E402
import mps_general as MG  # noqa: E402
from qml_exact import kernels  # noqa: E402
from scipy.optimize import check_grad  # noqa: E402

rs = np.random.RandomState(0)
# 1. Pauli expectation formula against Sim.bloch (random states) and window features against dense matrices
n = 5
sim = kernels.Sim(n)
A = rs.uniform(-1, 1, (7, n))
psi = R.hwe_open(sim, A)
bl = sim.bloch(psi)
feats = R.window_features(psi, n)
col = 0
seen = set()
pt = [p for p in itertools.product(range(4), repeat=3) if any(p)]
for i in range(n - 2):
    for p in pt:
        key = tuple((i + j, l) for j, l in enumerate(p) if l)
        if key in seen:
            continue
        seen.add(key)
        mats = [np.eye(2, dtype=complex)] * n
        for j, l in enumerate(p):
            mats[i + j] = R.PAU[l]
        M = mats[0]
        for m_ in mats[1:]:
            M = np.kron(M, m_)
        ref = np.einsum('si,ij,sj->s', psi.conj(), M, psi).real
        assert np.allclose(feats[:, col], ref, atol=1e-10), key
        col += 1
assert col == feats.shape[1] == 3 * n + 9 * (n - 1) + 9 * (n - 2) + 27 * (n - 2), (col, feats.shape)
# random Pauli features against dense matrices (rebuild the same strings)
rf = R.random_pauli_features(psi, n, seed=3, M=20)
r2 = np.random.RandomState(91003)
for j in range(20):
    w = int(r2.choice([1, 2, 3])); sup = sorted(r2.choice(n, w, replace=False).tolist()); let = r2.randint(1, 4, size=w)
    mats = [np.eye(2, dtype=complex)] * n
    for k, l in zip(sup, let):
        mats[k] = R.PAU[l]
    M = mats[0]
    for m_ in mats[1:]:
        M = np.kron(M, m_)
    assert np.allclose(rf[:, j], np.einsum('si,ij,sj->s', psi.conj(), M, psi).real, atol=1e-10), j
# one-qubit Paulis of the first window equal Sim.bloch: X_0 is column of key ((0,1),) -> check via dense formula on qubit 0
M = np.kron(R.PAU[1], np.eye(2 ** (n - 1)))
assert np.allclose(bl[:, 0], np.einsum('si,ij,sj->s', psi.conj(), M, psi).real, atol=1e-10)
print('1 ok: Pauli features')
# 2. open-chain hwe simulator against mps_general
q = 6
A = rs.uniform(-1, 1, (5, q))
sim = kernels.Sim(q)
ps = R.sv_open(sim, A)
K1 = kernels.gram_abs2(ps, ps)
T, worst = MG.build(A, 'hwe', 2, 4)
K2 = MG.fidelity_gram(T, T)
assert worst < 1e-12 and np.abs(K1 - K2).max() < 1e-10, (worst, np.abs(K1 - K2).max())
assert np.abs(sim.bloch(ps) - MG.bloch(T)).max() < 1e-10
print('2 ok: hwe_open equals mps_general, max diff', float(np.abs(K1 - K2).max()))
# 3. learned weights: gradient and simplex
a = rs.normal(size=4); Mx = rs.normal(size=(4, 4)); Mx = Mx @ Mx.T + np.eye(4)
w = R.solve_w(a, Mx, 2.0, 0.1)
assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
# numerical gradient of the objective used in solve_w
def obj(th, lam=0.1, nY=2.0):
    e = np.exp(th - th.max()); ww = e / e.sum(); s = np.sqrt(ww @ Mx @ ww)
    return -((ww @ a) / (s * nY) - lam * np.sum(ww * np.log(ww * len(a))))
th = rs.normal(size=4)
g_num = np.array([(obj(th + 1e-6 * e_) - obj(th - 1e-6 * e_)) / 2e-6 for e_ in np.eye(4)])
e = np.exp(th - th.max()); ww = e / e.sum(); s = np.sqrt(ww @ Mx @ ww)
gw = a / (s * 2.0) - (ww @ a) * (Mx @ ww) / (s ** 3 * 2.0) - 0.1 * (np.log(ww * 4) + 1.0)
g_an = -(ww * (gw - ww @ gw))
assert np.abs(g_num - g_an).max() < 1e-6, (g_num, g_an)
print('3 ok: weight gradient')
# 4. tie-break rule
os.environ['TB_DIR'] = 'first'
import subprocess
subprocess.check_call([sys.executable, os.path.join(HERE, 'make_run_b_tb.py')])
import run_b_tb as T1  # noqa: E402
T1.TB_DIR = 'first'
assert T1.tb_pick({'a': 0.70, 'b': 0.7005, 'c': 0.6999, 'd': 0.60}) == 'a'
T1.TB_DIR = 'last'
assert T1.tb_pick({'a': 0.70, 'b': 0.7005, 'c': 0.6999, 'd': 0.60}) == 'c'
print('4 ok: tie-break')
print('all tests passed')
