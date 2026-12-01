#!/usr/bin/env python
"""F3c steps 2 and 3 (CPU): solvers on the gradients captured on GPU.  See RUNBOOK_F3c.md.
  python f3c_cpu.py fast DRAW           S6 fast solver (omp_fast) on CPU, both classes
  python f3c_cpu.py exact DRAW CLASS    original DeepCore numpy solver (scipy lstsq every step, scipy nnls at the end), resumable (F3 library)"""
import os, sys, time
import numpy as np, torch
import f3c_lib as C
S, F = C.S, C.F
mode, d = sys.argv[1], int(sys.argv[2]); out = f"{C.PRIV}/draw{d}"
log = lambda m: print(time.strftime("%H:%M:%S"), f"d{d}", m, flush=True)
z = np.load(f"{out}/classes.npz")
if mode == "fast":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for c in range(2):
        if os.path.exists(f"{out}/cpu_fast_x{c}.npz"): log(f"class {c} done already"); continue
        A = torch.from_numpy(z[f"A{c}"]); b = torch.from_numpy(z[f"b{c}"]); assert A.device.type == "cpu"
        S.SHORT.clear(); t = time.time(); x = S.omp_fast(None, A, b, int(z[f"budget{c}"]))
        C.save_atomic(f"{out}/cpu_fast_x{c}.npz", x=np.asarray(x, dtype=np.float32), shortcut=np.array(S.SHORT[-1] if S.SHORT else False), seconds=np.array(time.time() - t))
        log(f"class {c} fast solver on cpu seconds {time.time() - t:.0f} shortcut {S.SHORT[-1] if S.SHORT else None} threads {torch.get_num_threads()}")
else:
    c = int(sys.argv[3])
    if os.path.exists(f"{out}/cpu_exact_x{c}.npz"): log("done already"); sys.exit(0)
    A = z[f"A{c}"]; b = z[f"b{c}"]; budget = int(z[f"budget{c}"]); log(f"c{c} A {A.shape} budget {budget}")
    ind = F.omp_exact_ckpt(A, b, budget, ckpt=f"{out}/ckpt_exact_class{c}.npz", every=50, log=log)
    log(f"c{c} omp loop done, {len(ind)} indices; starting scipy nnls")
    t = time.time(); x = F.nnls_stage(A, b, ind); log(f"c{c} nnls seconds {time.time() - t:.0f}; nonzero {int((x != 0).sum())} of {budget}")
    C.save_atomic(f"{out}/cpu_exact_x{c}.npz", x=x, indices=np.array(ind), nnls_seconds=np.array(time.time() - t))
