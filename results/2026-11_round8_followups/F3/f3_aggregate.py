"""F3 final aggregation: row-id overlap SHARES only (no id list leaves private/).  Writes results_f3.json and results_f3.csv."""
import os, sys, json, glob, numpy as np, pandas as pd
import f3_lib as F
S5 = os.path.expanduser("~/orcd/pool/s5_scale"); trp = np.load(f"{S5}/split.npz")["train_pool"]; rows = []
def sel(d, kind):
    ids = []
    for c in range(2):
        f = f"{F.PRIV}/draw{d}/{kind}_x{c}.npz"
        if not os.path.exists(f): return None
        ci = np.load(f"{F.PRIV}/draw{d}/classes.npz")[f"class_index{c}"]; x = np.load(f)["x"]; ids.append(trp[ci[np.nonzero(x)[0]]])
    return np.concatenate(ids)
def sh(a, b): return float(len(np.intersect1d(a, b)) / len(b))
for d in range(2):
    prod = np.load(f"{F.PROD}/sel_GradMatch_N{F.N}_d{d}.npy"); ex = sel(d, "exact"); fa = sel(d, "fast")
    if ex is None: rows.append(dict(draw=d, status="exact run not finished")); continue
    r = dict(draw=d, status="finished", n_exact=int(len(ex)), n_production=int(len(prod)), overlap_share_exact_vs_production=sh(ex, prod), rows_differing_from_production=int(len(prod) - len(np.intersect1d(ex, prod))),
             passes_098=bool(sh(ex, prod) >= 0.98))
    if fa is not None:
        r.update(n_fast_cpu=int(len(fa)), overlap_share_exact_vs_fast_same_gradients=sh(ex, fa), rows_differing_exact_vs_fast=int(len(fa) - len(np.intersect1d(ex, fa))), overlap_share_fast_cpu_vs_production=sh(fa, prod),
                 shortcut_used_per_class=[bool(np.load(f"{F.PRIV}/draw{d}/fast_x{c}.npz")["shortcut"]) for c in range(2)])
    r["exact_nnls_seconds_per_class"] = [float(np.load(f"{F.PRIV}/draw{d}/exact_x{c}.npz")["nnls_seconds"]) for c in range(2)]
    rows.append(r)
json.dump(rows, open(F.HERE + "/results_f3.json", "w"), indent=1); pd.DataFrame(rows).to_csv(F.HERE + "/results_f3.csv", index=False); print(json.dumps(rows, indent=1))
