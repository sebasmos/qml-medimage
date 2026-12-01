import os, sys, time, numpy as np
os.environ["S6_FAST_OMP"] = "1"; os.environ["S6_TAG"] = "fast_"
import s6_select as S
for N in (2000, 8000):
    t = time.time(); S.select("GradMatch", N, 0); dt = time.time() - t
    a = np.load(f"{S.SEL}/fast_sel_GradMatch_N{N}_d0.npy"); b = np.load(f"{S.SEL}/sel_GradMatch_N{N}_d0.npy")
    print(f"OMPTEST N={N} fast_sec={dt:.0f} n_fast={len(a)} n_orig={len(b)} overlap_share_of_orig={len(np.intersect1d(a,b))/len(b):.4f}", flush=True)
    R = globals().setdefault("R", []); R.append(dict(N=N, fast_sec=round(dt), n_fast=int(len(a)), n_orig=int(len(b)), overlap_share_of_orig=float(len(np.intersect1d(a, b)) / len(b))))
    import json; json.dump(dict(results=R, rule="fast solver adopted if overlap_share_of_orig >= 0.98 at both N", **{"pass": bool(len(R) == 2 and all(r["overlap_share_of_orig"] >= 0.98 for r in R))}), open(os.path.join(S.HERE, "omptest.json"), "w"))
