"""F3 control (pre-registered in RUNBOOK_F3.md): the S6 fast solver (omp_fast: Cholesky + NNLS shortcut) on the SAME captured gradients as the exact run, on CPU.
python f3_control.py DRAW"""
import os, sys, json, time, numpy as np, torch
import f3_lib as F
sys.path.insert(0, F.S6)
import s6_select as S
d = int(sys.argv[1]); out = f"{F.PRIV}/draw{d}"
if os.path.exists(f"{out}/fast_x1.npz"): print("done already"); sys.exit(0)
z = np.load(f"{out}/classes.npz"); S.SHORT.clear(); secs = []
for c in range(2):
    t = time.time(); x = S.omp_fast(None, torch.from_numpy(z[f"A{c}"]), torch.from_numpy(z[f"b{c}"]), int(z[f"budget{c}"])); secs.append(time.time() - t)
    F.save_atomic(f"{out}/fast_x{c}.npz", x=np.asarray(x, dtype=np.float32), shortcut=np.array(S.SHORT[-1]), seconds=np.array(secs[-1])); print("class", c, "seconds", round(secs[-1]), "shortcut", S.SHORT[-1], flush=True)
