#!/usr/bin/env python3
"""Builds run_big.py (R5b part B) from run.py of the same folder by exact text substitutions (every substitution is asserted to match once)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(HERE, 'run.py'), encoding='utf-8').read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:70])
    s = s.replace(old, new)


rep('"""R5 run: one (task, seed).', '"""R5b run (part B, the NVIDIA qubit range): one (task, seed), exact matrix-product-state kernel at q = 32 to 784. Derived from run.py by make_run_big.py.\nR5 run: one (task, seed).')
rep('NS = [200, 1000, 2000]\nQS = [8, 16]', 'NS = [1000, 2000]\nQS = [32, 64, 128, 256, 784]   # 784 = raw pixels (no PCA)')
# features: raw pixels for q = 784
rep('    sc = StandardScaler().fit(Ftr); a, b = sc.transform(Ftr), sc.transform(Fte)\n',
    '    if q == 784:   # one qubit per pixel: MinMax(-1, 1) on the raw pixels (fitted on train + test when leak, as the authors do)\n'
    '        mm = MinMaxScaler((-1, 1)).fit(np.vstack([Ftr, Fte]) if leak else Ftr)\n'
    '        return mm.transform(Ftr), mm.transform(Fte)\n'
    '    sc = StandardScaler().fit(Ftr); a, b = sc.transform(Ftr), sc.transform(Fte)\n')
# exact MPS kernels, both angle factors at every q, concentration share
rep('    betas = [("qsvm_b1", 1.0)] + ([("qsvm_bw", kernels.beta_value("1/sqrt(q/16)", q))] if q != 16 else [])\n',
    '    betas = [("qsvm_b1", 1.0), ("qsvm_bw", kernels.beta_value("1/sqrt(q/16)", q))]\n')
rep('Kcache[name] = kernels.quantum_kernels(Ftr, Fte, beta=beta)',
    'Kcache[name] = (kernels.mps_kernel(beta * Ftr, beta * Ftr, workers=NJ, unit_diag=True), kernels.mps_kernel(beta * Fte, beta * Ftr, workers=NJ))')
rep('            rows[-1]["sec"] = round(Kcache[name + "_sec"], 2)\n',
    '            rows[-1]["sec"] = round(Kcache[name + "_sec"], 2)\n'
    '            rows[-1]["conc"] = float(np.mean(Ktr[np.triu_indices_from(Ktr, 1)] < 1e-3))   # share of off-diagonal training-Gram entries below 1e-3\n')
# protocols: fair for every task, their only for 7 vs 9
rep('        for proto, (A, ay, B, by, leak) in {"their": (Xa, ya, Xb, yb, True), "fair": (Xf, yf, Xg, yg, False)}.items():',
    '        protos = {"fair": (Xf, yf, Xg, yg, False)}\n'
    '        if ti == 0:\n'
    '            protos["their"] = (Xa, ya, Xb, yb, True)\n'
    '        for proto, (A, ay, B, by, leak) in protos.items():')
# the literal reproduction block belongs to part A (the authors code on GPUs): remove it here
i = s.index('    # ---- literal reproduction of the authors')
j = s.index('if __name__ == "__main__":')
s = s[:i].rstrip('\n') + '\n\n\n' + s[j:]
rep('os.path.join(HERE, "raw"', 'os.path.join(HERE, "raw_big"', count=2)
assert chr(0x2014) not in s
open(os.path.join(HERE, 'run_big.py'), 'w', encoding='utf-8').write(s)
print('run_big.py written,', len(s.splitlines()), 'lines')
