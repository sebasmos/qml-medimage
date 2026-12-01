"""GPU against CPU matrix-product-state kernels for the entangling circuits of follow-up C4, on SYNTHETIC angles (no patient data).
For each circuit and size: fidelity Gram of 20 random rows from both paths, the discarded weight of both, the largest absolute difference, the largest relative difference among
entries above 1e-6 and 1e-3, and the one-qubit Bloch vectors. Also the effect of a larger bond dimension (chi) than production uses on the CPU path.
Usage: python test_gpu_vs_cpu.py   (needs one GPU)"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import mps_general as M  # noqa: E402

rng = np.random.RandomState(1)
for q in (16, 64, 128, 256):
    for beta in (0.5, 0.125, 0.03125):
        A = rng.uniform(0, np.pi, size=(20, q)) * beta
        off = ~np.eye(20, dtype=bool)
        for name, circ, reps, chi in [('zz2', 'zz', 2, 4), ('hwe2', 'hwe', 2, 4), ('hwe3', 'hwe', 3, 8)]:
            t0 = time.time()
            TG, dG = M.build(A, circ, reps, chi, True)
            KG = M.fidelity_gram(TG, TG, 8, 8, symmetric=True).get()
            BG = M.bloch(TG, M._xp(True)).get()
            tg = time.time() - t0
            t0 = time.time()
            TC, dC = M.build(A, circ, reps, chi, False)
            KC = M.fidelity_gram(TC, TC, 8, 8, symmetric=True)
            BC = M.bloch(TC, M._xp(False))
            tc = time.time() - t0
            d = np.abs(KG - KC)[off]
            kc = KC[off]
            rel = lambda thr: float((d[kc > thr] / kc[kc > thr]).max()) if (kc > thr).any() else float('nan')
            line = (f'q={q} beta={beta} {name} chi={chi}: discarded gpu {dG:.1e} cpu {dC:.1e} | max|dK| {d.max():.1e} | max rel dK (K>1e-6) {rel(1e-6):.1e} (K>1e-3) {rel(1e-3):.1e} '
                    f'| median K {np.median(kc):.1e} | max|dBloch| {np.abs(BG - BC).max():.1e} | {tg:.0f}s gpu {tc:.0f}s cpu')
            print(line, flush=True)
            if name == 'hwe3':
                TC2, dC2 = M.build(A, circ, reps, 16, False)
                KC2 = M.fidelity_gram(TC2, TC2, 8, 8, symmetric=True)
                print(f'      cpu chi=16 against cpu chi=8: discarded {dC2:.1e} | max|dK| {np.abs(KC2 - KC)[off].max():.1e}', flush=True)
