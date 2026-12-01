"""Check of the NNLS shortcut in omp_fast (amendment of 10 Nov 2026 in RUNBOOK_S6.md).  Pass rule, written before reading any result:
overlap share >= 0.98 between the selection with the shortcut and the selection of the same draw with scipy nnls (the fast_ files of s6_omptest), at N = 2,000
and at N = 8,000, draw 0.  Fail: the GradMatch N = 16,000 arm is reported as using a non-exact solver."""
import os, json, time, numpy as np
os.environ["S6_FAST_OMP"] = "1"; os.environ["S6_TAG"] = "nnls_"
import s6_select as S
R = []
for N in (2000, 8000):
    t = time.time(); S.SHORT.clear(); S.select("GradMatch", N, 0); dt = time.time() - t
    a = np.load(f"{S.SEL}/nnls_sel_GradMatch_N{N}_d0.npy"); b = np.load(f"{S.SEL}/fast_sel_GradMatch_N{N}_d0.npy"); c = np.load(f"{S.SEL}/sel_GradMatch_N{N}_d0.npy")
    R.append(dict(N=N, sec=round(dt), shortcut_used_per_class=list(S.SHORT), n_shortcut=len(a), n_scipy_nnls=len(b), overlap_share_vs_scipy_nnls=float(len(np.intersect1d(a, b)) / len(b)), overlap_share_vs_original_solver=float(len(np.intersect1d(a, c)) / len(c))))
    print("NNLSCHECK", R[-1], flush=True)
    json.dump(dict(results=R, rule="pass if overlap_share_vs_scipy_nnls >= 0.98 at both N", **{"pass": bool(len(R) == 2 and all(r["overlap_share_vs_scipy_nnls"] >= 0.98 for r in R))}), open(os.path.join(S.HERE, "nnls_shortcut_check.json"), "w"))
