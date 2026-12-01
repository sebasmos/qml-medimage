#!/usr/bin/env python
"""Validate featuremap_screen.Sim against qiskit.quantum_info.Statevector on random angles (q = 4, 5).
Compares fidelity kernels |<psi_i|psi_j>|^2 (basis-order independent) and single-qubit reduced density
matrices (Bloch vectors) for every map family.  Writes nothing except stdout."""
import importlib.util
import os
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector, partial_trace

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('fs', os.path.join(HERE, 'featuremap_screen.py'))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


def qc_bsp_reps(n, reps):
    p = ParameterVector('p', n)
    qc = QuantumCircuit(n)
    for _ in range(reps):
        qc.h(range(n))
        for q in range(n):
            qc.rz(p[q], q)
            qc.ry(p[q], q)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        for q in range(n):
            qc.rz(p[q], q)
    return qc


def qc_hwe(n, reps):
    p = ParameterVector('p', n)
    qc = QuantumCircuit(n)
    for _ in range(reps):
        for q in range(n):
            qc.ry(p[q], q)
        for i in range(n):
            qc.cz(i, (i + 1) % n)
    for q in range(n):
        qc.ry(p[q], q)
    return qc


def qiskit_states(qc, A):
    return np.stack([Statevector(qc.assign_parameters([float(v) for v in a])).data for a in A])


def fid(psi):
    G = psi.conj() @ psi.T
    return np.abs(G) ** 2


rng = np.random.default_rng(0)
worst = 0.0
for n in [4, 5]:
    S = 12
    A = rng.uniform(-1, 1, size=(S, n))
    sim = fs.Sim(n)
    cases = {
        'bsp_r1_fast': (fs.bsp_statevectors(A), qiskit_states(qc_bsp_reps(n, 1), A)),
        'bsp_r1_sim': (sim.bsp_reps(A, 1), qiskit_states(qc_bsp_reps(n, 1), A)),
        'bsp_r2': (sim.bsp_reps(A, 2), qiskit_states(qc_bsp_reps(n, 2), A)),
        'bsp_r3': (sim.bsp_reps(A, 3), qiskit_states(qc_bsp_reps(n, 3), A)),
        'zz_r1': (sim.zz_featuremap(A, 1), qiskit_states(ZZFeatureMap(n, reps=1, entanglement='linear'), A)),
        'zz_r2': (sim.zz_featuremap(A, 2), qiskit_states(ZZFeatureMap(n, reps=2, entanglement='linear'), A)),
        'hwe_r2': (sim.hwe(A, 2), qiskit_states(qc_hwe(n, 2), A)),
    }
    for name, (mine, ref) in cases.items():
        d = np.abs(fid(mine) - fid(ref)).max()
        norm = np.abs((np.abs(mine) ** 2).sum(axis=1) - 1).max()
        worst = max(worst, d, norm)
        print(f'n={n} {name:12s} max|dK|={d:.2e} max|norm-1|={norm:.1e}')
    # fast path == general sim exactly (same convention)
    d = np.abs(fs.bsp_statevectors(A) - sim.bsp_reps(A, 1)).max()
    worst = max(worst, d)
    print(f'n={n} bsp fast vs sim (amplitudes) max|dpsi|={d:.2e}')
    # Bloch vectors vs partial_trace (qiskit qubit k = little-endian index k)
    mine = sim.bloch(sim.bsp_reps(A, 1))
    ref = qiskit_states(qc_bsp_reps(n, 1), A)
    X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.array([[1, 0], [0, -1]])
    dmax = 0.0
    for i in range(S):
        sv = Statevector(ref[i])
        for k in range(n):
            rho = partial_trace(sv, [j for j in range(n) if j != k]).data
            r = np.array([np.trace(rho @ X).real, np.trace(rho @ Y).real, np.trace(rho @ Z).real])
            dmax = max(dmax, np.abs(r - mine[i, [k, n + k, 2 * n + k]]).max())
    worst = max(worst, dmax)
    print(f'n={n} bloch vs partial_trace max|dr|={dmax:.2e}')
    # projected distance identity: sum_k ||rho_k(x)-rho_k(y)||_F^2 == 0.5 ||R(x)-R(y)||^2
    i, j = 0, 1
    svi, svj = Statevector(ref[i]), Statevector(ref[j])
    tot = 0.0
    for k in range(n):
        tr = [m for m in range(n) if m != k]
        d_ = partial_trace(svi, tr).data - partial_trace(svj, tr).data
        tot += np.linalg.norm(d_, 'fro') ** 2
    mine_d = 0.5 * np.sum((mine[i] - mine[j]) ** 2)
    print(f'n={n} projected distance qiskit={tot:.6f} mine={mine_d:.6f} diff={abs(tot - mine_d):.1e}')
    worst = max(worst, abs(tot - mine_d))
print('WORST', worst, 'PASS' if worst < 1e-9 else 'FAIL')
sys.exit(0 if worst < 1e-9 else 1)
