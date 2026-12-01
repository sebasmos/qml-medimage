"""Check the feature maps of q2sar_lib against independently built qiskit circuits (fidelity Gram matrices, n = 4 and 5 qubits)."""
import os
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q2sar_lib as L

rng = np.random.RandomState(0)
worst = 0.0
for n in (4, 5):
    A = rng.uniform(0, np.pi, size=(6, n))
    for name, spec in L.FEATURE_MAPS:
        svs = []
        for x in A:
            qc = QuantumCircuit(n)
            for _ in range(spec['reps']):
                if spec['rot'] == 'Z':
                    qc.h(range(n))
                for q in range(n):
                    {'X': qc.rx, 'Y': qc.ry, 'Z': qc.rz}[spec['rot']](float(x[q]), q)
                for i in range(n - 1):
                    qc.cx(i, i + 1)
                if spec['ent'] == 'ring' and n > 2:
                    qc.cx(n - 1, 0)
            svs.append(Statevector(qc).data)
        sv = np.array(svs)
        ref = np.abs(sv @ sv.conj().T) ** 2
        mine = L.fidelity(L.embed_states(A, **spec), L.embed_states(A, **spec))
        err = float(np.abs(ref - mine).max()); worst = max(worst, err)
        print(f'n={n} {name}: max |dK| = {err:.1e}')
    for ent in ('linear', 'full'):
        fm = ZZFeatureMap(n, reps=2, entanglement=ent)
        sv = np.array([Statevector(fm.assign_parameters(list(map(float, x)))).data for x in A])
        ref = np.abs(sv @ sv.conj().T) ** 2
        mine = L.fidelity(L.zz_states(A, 2, ent), L.zz_states(A, 2, ent))
        err = float(np.abs(ref - mine).max()); worst = max(worst, err)
        print(f'n={n} ZZFeatureMap reps=2 {ent}: max |dK| = {err:.1e}')
assert worst < 1e-10, worst
print('OK, worst', worst)
