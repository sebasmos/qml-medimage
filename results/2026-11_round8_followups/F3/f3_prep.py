"""F3 step 1: run the ORIGINAL GradMatch.select (DeepCore, device cpu, same pool/args/seed as S6 s6_select.select) up to the OMP call and capture the per-class
gradient matrix A, target b and budget the original passes to orthogonal_matching_pursuit_np.  Usage: python f3_prep.py DRAW.   Private output: private/draw<D>/classes.npz"""
import os, sys, time, numpy as np, torch
import f3_lib as F
sys.path.insert(0, F.S6)
import s6_select as S
d = int(sys.argv[1]); out = f"{F.PRIV}/draw{d}"; os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/classes.npz"): print("exists"); sys.exit(0)
_orig_make_args = S.make_args
def make_args_cpu(n):
    a = _orig_make_args(n); a.device = "cpu"; return a
S.make_args = make_args_cpu
cap = []
def stub(self, A, b, budget, lam=1.):
    cap.append(dict(A=np.ascontiguousarray(A, dtype=np.float32), b=np.asarray(b, dtype=np.float32), budget=int(budget)))
    return np.zeros(A.shape[1], dtype=np.float32)
S.methods.GradMatch.orthogonal_matching_pursuit_np = stub
S.methods.GradMatch.orthogonal_matching_pursuit = stub
enc = "rad-dino"; p = np.load(f"{S.L.WORK}/pool_{enc}.npz"); X = p["X"].astype(np.float32); dic = p["dicom_id"]; pth = np.load(f"{S.L.WORK}/labels.npz")["path"]
trp = np.load(f"{S.L.WORK}/split.npz")["train_pool"]; ds = S.ArrayDS(X[trp], pth[trp], dic[trp])
t = time.time(); S.run_method("GradMatch", ds, F.N / len(trp), d); print("model + gradients seconds", round(time.time() - t), "threads", torch.get_num_threads(), flush=True)
assert len(cap) == 2, len(cap)
arrs = {}
for c in range(2):
    arrs[f"A{c}"] = cap[c]["A"]; arrs[f"b{c}"] = cap[c]["b"]; arrs[f"budget{c}"] = np.array(cap[c]["budget"]); arrs[f"class_index{c}"] = np.arange(len(ds.targets))[ds.targets == c]
    print("class", c, "A shape", cap[c]["A"].shape, "budget", cap[c]["budget"], "n_class", len(arrs[f"class_index{c}"]), flush=True)
F.save_atomic(f"{out}/classes.npz", **arrs)
