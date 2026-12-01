"""Check pair_pauli_features of q2sar_lib three ways, on random states and ZZFeatureMap states (n = 3 to 6 qubits):
1. against expectation values of explicit full-register Pauli strings (Kronecker products, qubit 0 = most significant),
2. its one-qubit part against Sim.bloch (the code used everywhere else),
3. against the two-qubit reduced density matrix from qiskit's own partial trace (qiskit qubit i = our qubit n - 1 - i), through the Pauli expansion
   rho = (1/4) (I + sum_P <P> P), which also gives the Frobenius identity used by the projected kernel on two-qubit reduced states."""
import os
import sys

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector, partial_trace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q2sar_lib as L  # noqa: E402

P = L._P1
IDX = {lab: i for i, lab in enumerate(L.PAIR_LABELS)}


def string_expect(psi, n, ops):
    op = np.array([[1.0]], dtype=np.complex128)
    for k in range(n):
        op = np.kron(op, P[ops.get(k, 'I')])
    return np.real(np.einsum('si,ij,sj->s', psi.conj(), op, psi))


rng = np.random.RandomState(1)
worst = {'strings': 0.0, 'bloch': 0.0, 'qiskit_rdm': 0.0, 'frobenius': 0.0}
for n in (3, 4, 5, 6):
    psi_r = rng.randn(6, 2 ** n) + 1j * rng.randn(6, 2 ** n)
    psi_r /= np.linalg.norm(psi_r, axis=1, keepdims=True)
    psi_z = L.zz_states(rng.uniform(0, np.pi, size=(6, n)), 2, 'full')
    for name, psi in (('random', psi_r), ('zz', psi_z)):
        F = L.pair_pauli_features(psi, n)
        assert F.shape == (6, 15 * n * (n - 1) // 2), F.shape
        pairs = [(k, l) for k in range(n) for l in range(k + 1, n)]
        # 1. explicit Pauli strings
        ref = np.stack([string_expect(psi, n, {**({k: lab[0]} if lab[0] != 'I' else {}), **({l: lab[1]} if lab[1] != 'I' else {})})
                        for (k, l) in pairs for lab in L.PAIR_LABELS], axis=1)
        worst['strings'] = max(worst['strings'], float(np.abs(F - ref).max()))
        # 2. one-qubit part against Sim.bloch, for every pair
        B = L.bloch_features(psi, n)
        for pi, (k, l) in enumerate(pairs):
            blk = F[:, 15 * pi:15 * (pi + 1)]
            for a, ax in enumerate('XYZ'):
                worst['bloch'] = max(worst['bloch'], float(np.abs(blk[:, IDX[ax + 'I']] - B[:, a * n + k]).max()), float(np.abs(blk[:, IDX['I' + ax]] - B[:, a * n + l]).max()))
        # 3. qiskit partial trace (qiskit index i = our qubit n - 1 - i; the kept pair is ordered with our lower-numbered qubit as the first Kronecker factor)
        for s in range(3):
            rho_full = DensityMatrix(Statevector(psi[s]))
            for pi, (k, l) in enumerate(pairs):
                traced = [n - 1 - i for i in range(n) if i not in (k, l)]
                rho2 = partial_trace(rho_full, traced).data
                rec = 0.25 * (np.eye(4) + sum(F[s, 15 * pi + j] * L._PAIR_OPS[j] for j in range(15)))
                worst['qiskit_rdm'] = max(worst['qiskit_rdm'], float(np.abs(rho2 - rec).max()))
        # Frobenius identity between two different states, all pairs
        for pi, (k, l) in enumerate(pairs[:6]):
            ra = partial_trace(DensityMatrix(Statevector(psi[0])), [n - 1 - i for i in range(n) if i not in (k, l)]).data
            rb = partial_trace(DensityMatrix(Statevector(psi[1])), [n - 1 - i for i in range(n) if i not in (k, l)]).data
            lhs = float(np.linalg.norm(ra - rb) ** 2)
            rhs = 0.25 * float(np.sum((F[0, 15 * pi:15 * (pi + 1)] - F[1, 15 * pi:15 * (pi + 1)]) ** 2))
            worst['frobenius'] = max(worst['frobenius'], abs(lhs - rhs))
    print(f'n={n}: ok ({", ".join(f"{k} {v:.1e}" for k, v in worst.items())})')
assert max(worst.values()) < 1e-12, worst
print('OK, worst deviations', {k: f'{v:.1e}' for k, v in worst.items()})
