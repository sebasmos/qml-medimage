#!/usr/bin/env python
"""F3c aggregation: overlap SHARES and counts only (no id list leaves the private folder).  Writes results_f3c.json and results_f3c.csv."""
import os, json, csv
import numpy as np
import f3c_lib as C
L = C.S.L; trp = np.load(f"{L.WORK}/split.npz")["train_pool"]; rows = []
def sel(d, kind):
    ids = []
    for c in range(2):
        f = f"{C.PRIV}/draw{d}/{kind}_x{c}.npz"
        if not os.path.exists(f): return None
        ci = np.load(f"{C.PRIV}/draw{d}/classes.npz")[f"class_index{c}"]; ids.append(trp[ci[np.nonzero(np.load(f)["x"])[0]]])
    return np.concatenate(ids)
def sh(a, b): return float(len(np.intersect1d(a, b)) / len(b))
f3 = {}
p3 = os.path.join(C.F3, "results_f3.csv")
if os.path.exists(p3):
    for r in csv.DictReader(open(p3)):
        if r.get("status") == "finished": f3[int(r["draw"])] = float(r["overlap_share_exact_vs_production"])
for d in (0, 1):
    cj = f"{C.PRIV}/draw{d}/capture.json"
    if not os.path.exists(cj): rows.append(dict(draw=d, status="gradients not captured")); continue
    cap = json.load(open(cj)); pf = f"{C.PROD}/sel_GradMatch_N{C.N}_d{d}.npy"
    gpu = sel(d, "gpu_fast"); fa = sel(d, "cpu_fast"); ex = sel(d, "cpu_exact")
    r = dict(draw=d, status="captured", n_gpu_rerun=int(len(gpu)), gpu=cap["gpu"], gpu_shortcut_used_per_class=cap["gpu_shortcut_used_per_class"], gradient_shape_per_class=cap["gradient_shape_per_class"])
    prod = np.load(pf) if os.path.exists(pf) else None      # absent only in the smoke test
    if prod is not None:
        r.update(n_production=int(len(prod)), overlap_share_gpu_rerun_vs_production=sh(gpu, prod), gate_capture_reproduces_production=bool(sh(gpu, prod) >= 0.98))
    for name, s in (("fast_cpu", fa), ("exact_cpu", ex)):
        if s is None: r[f"status_{name}"] = "not finished"; continue
        r[f"status_{name}"] = "finished"; r[f"n_{name}"] = int(len(s)); r[f"overlap_share_{name}_vs_gpu_rerun"] = sh(s, gpu)
        if prod is not None:
            r[f"overlap_share_{name}_vs_production"] = sh(s, prod); r[f"production_rows_not_selected_by_{name}"] = int(len(prod) - len(np.intersect1d(s, prod)))
            r[f"{name}_at_least_098"] = bool(sh(s, prod) >= 0.98)
    if fa is not None:
        r["cpu_fast_shortcut_used_per_class"] = [bool(np.load(f"{C.PRIV}/draw{d}/cpu_fast_x{c}.npz")["shortcut"]) for c in range(2)]
        r["cpu_fast_seconds_per_class"] = [round(float(np.load(f"{C.PRIV}/draw{d}/cpu_fast_x{c}.npz")["seconds"]), 1) for c in range(2)]
    if fa is not None and ex is not None:
        r["rows_differing_exact_cpu_vs_fast_cpu"] = int(len(fa) - len(np.intersect1d(ex, fa)))
    if ex is not None:
        r["exact_nnls_seconds_per_class"] = [round(float(np.load(f"{C.PRIV}/draw{d}/cpu_exact_x{c}.npz")["nnls_seconds"]), 1) for c in range(2)]
    else:
        r["exact_cpu_checkpoint_steps_per_class"] = [int(len(np.load(f)["indices"])) if os.path.exists(f) else 0 for f in (f"{C.PRIV}/draw{d}/ckpt_exact_class{c}.npz" for c in range(2))]
    if d in f3: r["F3_share_cpu_rerun_vs_production"] = f3[d]
    g3 = f"{C.F3PRIV}/draw{d}/classes.npz"
    if os.path.exists(g3) and not C.SMOKE:
        z3 = np.load(g3); z = np.load(f"{C.PRIV}/draw{d}/classes.npz"); rel = []; relb = []; same = []
        for c in range(2):
            same.append(bool(np.array_equal(z3[f"class_index{c}"], z[f"class_index{c}"]) and int(z3[f"budget{c}"]) == int(z[f"budget{c}"])))
            a3 = z3[f"A{c}"].astype(np.float64); a = z[f"A{c}"].astype(np.float64)
            rel.append(float(np.linalg.norm(a - a3) / np.linalg.norm(a3)) if a.shape == a3.shape else None)
            relb.append(float(np.linalg.norm(z[f"b{c}"].astype(np.float64) - z3[f"b{c}"].astype(np.float64)) / np.linalg.norm(z3[f"b{c}"].astype(np.float64))) if a.shape == a3.shape else None)
        r.update(same_class_rows_and_budget_as_F3_cpu_capture=same, relative_difference_gradients_gpu_vs_F3_cpu_per_class=rel, relative_difference_target_gpu_vs_F3_cpu_per_class=relb)
    rows.append(r)
json.dump(rows, open(C.OUT + "/results_f3c.json", "w"), indent=1)
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
w = csv.DictWriter(open(C.OUT + "/results_f3c.csv", "w", newline=""), fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
print(json.dumps(rows, indent=1))
