"""F3 step 2: exact original OMP (scipy lstsq every step, scipy nnls at the end) for one class of one draw, resumable.  python f3_run_class.py DRAW CLASS"""
import os, sys, time, numpy as np
import f3_lib as F
d, c = int(sys.argv[1]), int(sys.argv[2]); out = f"{F.PRIV}/draw{d}"
if os.path.exists(f"{out}/exact_x{c}.npz"): print("done already"); sys.exit(0)
z = np.load(f"{out}/classes.npz"); A = z[f"A{c}"]; b = z[f"b{c}"]; budget = int(z[f"budget{c}"])
log = lambda m: print(time.strftime("%H:%M:%S"), f"d{d} c{c}", m, flush=True)
log(f"A {A.shape} budget {budget}")
ind = F.omp_exact_ckpt(A, b, budget, ckpt=f"{out}/ckpt_class{c}.npz", every=50, log=log)
log(f"omp loop done, {len(ind)} indices; starting scipy nnls")
t = time.time(); x = F.nnls_stage(A, b, ind); log(f"nnls seconds {time.time() - t:.0f}; nonzero {int((x != 0).sum())} of {budget}")
F.save_atomic(f"{out}/exact_x{c}.npz", x=x, indices=np.array(ind), nnls_seconds=np.array(time.time() - t))
