"""test_mps_fam.py -- the `tfi` circuit of mps_fam.py against an INDEPENDENT qiskit statevector simulation (SYNTHETIC angles only, no patient data).

For n = 4, 6, 8, 10 qubits and 1, 2, 3 repetitions, 8 random angle rows each: the norm of every MPS state, the largest difference of the fidelity Gram |<psi_i|psi_j>|^2 and of the one-qubit
Bloch vectors (<X_k>, <Y_k>, <Z_k>; layout of mps_general.bloch) against qiskit's Statevector, the discarded weight at the bond dimension used in production (2**reps: must be exactly 0),
and a smaller bond dimension (2**(reps-1)) which must report a non-zero discarded weight (the truncation bookkeeping works). The circuit under test is the one written in mps_fam.py:
Rx(2 a_i) layer, then exp(-i a_i a_{i+1} Z_i Z_{i+1}) on every neighbouring pair (qiskit: rzz(2 a_i a_{i+1})), repeated, then a final Rx(2 a_i) layer.
Usage: python test_mps_fam.py          (CPU path)
       python test_mps_fam.py gpu      (also the GPU path; needs one GPU)
Passes if every difference is below 1e-12.
"""
import os
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mps_fam as F  # noqa: E402
import mps_general as M  # noqa: E402


def qiskit_state(a, reps):
    n = len(a)
    qc = QuantumCircuit(n)
    for _ in range(reps):
        for i in range(n):
            qc.rx(2.0 * a[i], i)
        for i in range(n - 1):
            qc.rzz(2.0 * a[i] * a[i + 1], i, i + 1)          # RZZ(phi) = exp(-i phi Z Z / 2), so phi = 2 a_i a_{i+1} gives exp(-i a_i a_{i+1} Z Z)
    for i in range(n):
        qc.rx(2.0 * a[i], i)
    return Statevector(qc)


def bloch_qiskit(sv, n):
    out = np.zeros(3 * n)
    for k in range(n):
        rho = np.asarray(partial_trace(sv, [j for j in range(n) if j != k]).data)     # rho = (I + xX + yY + zZ) / 2
        out[k] = 2.0 * rho[0, 1].real
        out[n + k] = -2.0 * rho[0, 1].imag
        out[2 * n + k] = (rho[0, 0] - rho[1, 1]).real
    return out


def main(use_gpu):
    rng = np.random.RandomState(7)
    worst = 0.0
    for n in (4, 6, 8, 10):
        for reps in (1, 2, 3):
            A = rng.uniform(0, np.pi, size=(8, n)) * rng.choice([1.0, 0.5, 0.25])
            svs = [qiskit_state(A[s], reps) for s in range(len(A))]
            V = np.array([sv.data for sv in svs])
            K_ref = np.abs(V.conj() @ V.T) ** 2
            B_ref = np.array([bloch_qiskit(sv, n) for sv in svs])
            chi = 2 ** reps
            for gpu in ([False, True] if use_gpu else [False]):
                T, disc = F.build(A, 'tfi', reps, chi, gpu)
                xp = M._xp(gpu)
                nrm = M.norms(T, xp)
                K = M.fidelity_gram(T, T, 8, 8, symmetric=True)
                B = M.bloch(T, xp)
                if gpu:
                    nrm, K, B = nrm.get(), K.get(), B.get()
                d_norm, d_K, d_B = float(np.abs(nrm - 1).max()), float(np.abs(K - K_ref).max()), float(np.abs(B - B_ref).max())
                worst = max(worst, d_norm, d_K, d_B, disc)
                print(f'n={n:2d} reps={reps} chi={chi} {"gpu" if gpu else "cpu"}: discarded {disc:.1e} | max |norm-1| {d_norm:.1e} | max |dK| {d_K:.1e} | max |dBloch| {d_B:.1e}', flush=True)
            if reps >= 2 and n >= 6:                          # a bond dimension below the exact one must report a discarded weight
                _, disc_small = F.build(A, 'tfi', reps, chi // 2, False)
                assert disc_small > 1e-8, f'truncation not reported at n={n} reps={reps}: {disc_small}'
                print(f'      chi={chi // 2} (too small): discarded weight {disc_small:.1e} (reported, as it must be)', flush=True)
    assert worst < 1e-12, f'largest difference {worst:.1e} is not below 1e-12'
    print(f'OK, worst {worst:.1e}')


if __name__ == '__main__':
    main('gpu' in sys.argv[1:])
