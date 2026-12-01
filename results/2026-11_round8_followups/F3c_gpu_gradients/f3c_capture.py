#!/usr/bin/env python
"""F3c step 1 (GPU): the S6 production GradMatch selection at N rows, draw D, with the per-class gradient matrix, target and budget handed to the solver
stored privately; the fast solver then runs on GPU as in production.  See RUNBOOK_F3c.md.  python f3c_capture.py DRAW
F3C_SMOKE=1 (with F3C_N=400) writes to the private smoke folder only."""
import json, os, sys, time, socket
import numpy as np, torch
import f3c_lib as C
S = C.S; d = int(sys.argv[1]); out = f"{C.PRIV}/draw{d}"; os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/capture.json"): print("exists"); sys.exit(0)
assert torch.cuda.is_available()
CAP = []
def cap(self, A, b, budget, lam=1.):
    S.SHORT.clear(); t = time.time(); x = S.omp_fast(self, A, b, budget, lam)
    CAP.append(dict(A=np.ascontiguousarray(A.detach().cpu().numpy(), dtype=np.float32), b=np.asarray(b.detach().cpu().numpy(), dtype=np.float32), budget=int(budget),
                    x=np.asarray(x, dtype=np.float32), shortcut=(bool(S.SHORT[-1]) if S.SHORT else None), sec=time.time() - t, device=str(A.device), dtype=str(A.dtype)))
    return x
S.methods.GradMatch.orthogonal_matching_pursuit = cap
L = S.L; enc = "rad-dino"; p = np.load(f"{L.WORK}/pool_{enc}.npz"); X = p["X"].astype(np.float32); dic = p["dicom_id"]; pth = np.load(f"{L.WORK}/labels.npz")["path"]
trp = np.load(f"{L.WORK}/split.npz")["train_pool"]; ds = S.ArrayDS(X[trp], pth[trp], dic[trp])
t0 = time.time(); ix = np.asarray(S.run_method("GradMatch", ds, C.N / len(trp), d)); sec = time.time() - t0
assert len(CAP) == 2, len(CAP)
arrs = {}
for c in range(2):
    ci = np.arange(len(ds.targets))[ds.targets == c]; assert CAP[c]["A"].shape[1] == len(ci)
    arrs[f"A{c}"] = CAP[c]["A"]; arrs[f"b{c}"] = CAP[c]["b"]; arrs[f"budget{c}"] = np.array(CAP[c]["budget"]); arrs[f"class_index{c}"] = ci
    C.save_atomic(f"{out}/gpu_fast_x{c}.npz", x=CAP[c]["x"], shortcut=np.array(CAP[c]["shortcut"]), seconds=np.array(CAP[c]["sec"]))
C.save_atomic(f"{out}/classes.npz", **arrs)
g = trp[ix]; r = dict(draw=d, N=C.N, n_gpu_rerun=int(len(g)), seconds_total=round(sec, 1), solver_device=CAP[0]["device"], gradient_dtype=CAP[0]["dtype"],
                      gradient_shape_per_class=[list(CAP[c]["A"].shape) for c in range(2)], budget_per_class=[CAP[c]["budget"] for c in range(2)],
                      gpu_shortcut_used_per_class=[CAP[c]["shortcut"] for c in range(2)], host=socket.gethostname(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
json.dump(r, open(f"{out}/capture.json", "w")); print("F3C capture", r, flush=True)
