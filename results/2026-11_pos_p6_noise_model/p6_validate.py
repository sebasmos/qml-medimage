#!/usr/bin/env python
"""
p6_validate.py -- results/2026-11_pos_p6_noise_model: checks of the noise simulation before any production job.

1. p6_lib.self_test(): rotation maps, an independent dense density-matrix simulation (q 3 and 5), the sampler,
   the noiseless limit against the repository's exact kernel (q 4, 12, 16, 20) and statevector (q 4, 12).
2. Qiskit Aer density-matrix simulation of the same circuits with the depolarising channels inserted as
   explicit instructions at the places the model puts them, q 4, 6 and 8, error rates of the calibration line
   at 1 and 3 times: inversion-test probability with readout error, one-qubit expectations and neighbour
   correlators in the three bases.
3. Timing of the inversion-test contraction and of the sampler at q 12, 16 and 20.

Writes validation.md (aggregates of synthetic angles only; no data set is read).  Exit code 1 on any failure.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p6_lib as L  # noqa: E402
import p6_run as R  # noqa: E402

TOL = 1e-9


def aer_checks(lines):
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import depolarizing_error
    import qiskit
    import qiskit_aer
    lines.append(f'Qiskit {qiskit.__version__}, Qiskit Aer {qiskit_aer.__version__}, method density_matrix.')
    lines.append('')
    lines.append('| q | error scale | pairs | inversion test, max abs diff | one-qubit expectations, max abs diff | neighbour correlators, max abs diff |')
    lines.append('|---|---|---|---|---|---|')
    sim = AerSimulator(method='density_matrix')
    tab = R.load_table()
    ok = True

    def dep(qc, lam, qubits):
        if lam > 0:
            qc.append(depolarizing_error(float(lam), len(qubits)).to_instruction(), qubits)

    def U(qc, x, lev):
        q = len(x)
        for k in range(q):
            qc.h(k)
            qc.rz(float(x[k]), k)
            qc.ry(float(x[k]), k)
            dep(qc, lev['lam1'][k], [k])
            dep(qc, lev['lam1'][k], [k])
        for k in range(q - 1):
            qc.cx(k, k + 1)
            dep(qc, lev['lam2'][k], [k, k + 1])
            dep(qc, lev['lam1'][k + 1], [k + 1])
        for k in range(q):
            qc.rz(float(x[k]), k)

    def Udg(qc, y, lev):
        q = len(y)
        for k in range(q):
            qc.rz(-float(y[k]), k)
        for k in range(q - 2, -1, -1):
            dep(qc, lev['lam1'][k + 1], [k + 1])
            qc.cx(k, k + 1)
            dep(qc, lev['lam2'][k], [k, k + 1])
        for k in range(q):
            qc.ry(-float(y[k]), k)
            qc.rz(-float(y[k]), k)
            qc.h(k)
            dep(qc, lev['lam1'][k], [k])
            dep(qc, lev['lam1'][k], [k])

    def probs(qc):
        qc.save_probabilities()
        res = sim.run(qc, shots=1).result()
        if not res.success:
            raise RuntimeError(res.status)
        return np.asarray(res.data(0)['probabilities'], float)      # index: qubit 0 = least significant bit

    rng = np.random.default_rng(3)
    for q in (4, 6, 8):
        bits = (np.arange(2 ** q)[:, None] >> np.arange(q)[None, :]) & 1          # bits[b, k], qubit k
        for scale in (1.0, 3.0):
            lev = L.level_from_table(tab, q, scale)
            n_x, n_y = 5, 4
            X = rng.uniform(-1.0, 1.0, (n_x, q))
            Y = rng.uniform(-1.0, 1.0, (n_y, q))
            T = L.state_chain(X, lev)
            K = L.fidelity_noisy(T, Y, lev)
            w = np.prod(np.where(bits == 0, 1.0 - lev['e01'][None, :], lev['e10'][None, :]), axis=1)
            dK = 0.0
            for i in range(n_x):
                for j in range(n_y):
                    qc = QuantumCircuit(q)
                    U(qc, X[i], lev)
                    Udg(qc, Y[j], lev)
                    dK = max(dK, abs(float(probs(qc) @ w) - K[i, j]))
            E1, E2 = L.local_exact(T, lev)
            a, c = 1.0 - lev['e01'] - lev['e10'], lev['e10'] - lev['e01']
            d1 = d2 = 0.0
            for bi, b in enumerate(L.BASES):
                for i in range(n_x):
                    qc = QuantumCircuit(q)
                    U(qc, X[i], lev)
                    for k in range(q):
                        if b == 'Y':
                            qc.sdg(k)
                        if b != 'Z':
                            qc.h(k)
                            dep(qc, lev['lam1'][k], [k])
                    p = probs(qc)
                    z = 1 - 2 * bits
                    # read parity of qubit k given the true bit: a_k z + c_k
                    r = a[None, :] * z + c[None, :]
                    d1 = max(d1, np.abs(p @ r - E1[i, bi]).max())
                    d2 = max(d2, np.abs(p @ (r[:, :-1] * r[:, 1:]) - E2[i, bi]).max())
            good = max(dK, d1, d2) < TOL
            ok = ok and good
            lines.append(f'| {q} | {scale:g} | {n_x * n_y} | {dK:.2e} | {d1:.2e} | {d2:.2e} |')
    return ok


def timing(lines):
    tab = R.load_table()
    lines.append('| q | inversion test, microseconds per pair | sampler, seconds per 256 data points (3 bases, 1,024 shots) |')
    lines.append('|---|---|---|')
    rng = np.random.default_rng(5)
    for q in (12, 16, 20):
        lev = L.level_from_table(tab, q, 1.0)
        X = rng.uniform(-1, 1, (256, q))
        T = L.state_chain(X, lev)
        t0 = time.time()
        L.fidelity_noisy(T, X, lev)
        tf = time.time() - t0
        t0 = time.time()
        L.local_sample(T, lev, 1024, rng)
        ts = time.time() - t0
        lines.append(f'| {q} | {1e6 * tf / 256 ** 2:.1f} | {ts:.1f} |')


def main():
    lines = ['# Checks of the noise simulation (written by p6_validate.py; synthetic angles, no data set read)', '']
    st = L.self_test()
    lines += ['## Self-test of p6_lib.py', '', '| check | value | passed |', '|---|---|---|']
    lines += [f'| {n} | {v:.3e} | {"yes" if p else "NO"} |' for n, v, p in st]
    ok = all(p for _, _, p in st)
    lines += ['', '## Against Qiskit Aer (explicit noise instructions, calibration line, tolerance 1e-9)', '']
    try:
        ok_aer = aer_checks(lines)
    except Exception as ex:
        ok_aer = False
        lines.append(f'Aer check did not run: {type(ex).__name__}: {ex}')
    lines += ['', '## Timing on this node (' + str(os.cpu_count()) + ' cores visible, threads as set by the job)', '']
    timing(lines)
    lines += ['', f'Result: self-test {"passed" if ok else "FAILED"}; Aer comparison {"passed" if ok_aer else "FAILED"}.']
    with open(os.path.join(HERE, 'validation.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    sys.exit(0 if ok and ok_aer else 1)


if __name__ == '__main__':
    main()
