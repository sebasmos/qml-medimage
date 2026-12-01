"""Partial check of the NNLS shortcut at N = 16,000 (added 10 Nov 2026 after the independent review).  Pass rule, written before reading any result:
rerunning GradMatch N = 16,000, draw 0 with the shortcut reproduces the stored production selection with overlap share >= 0.98; the per-class flags of whether the
shortcut was used (unconstrained solution strictly positive) are recorded.  A comparison with scipy NNLS at this size is not attempted (hours)."""
import os, json, numpy as np
os.environ["S6_FAST_OMP"] = "1"; os.environ["S6_TAG"] = "chk16_"
import s6_select as S
S.SHORT.clear(); S.select("GradMatch", 16000, 0)
a = np.load(f"{S.SEL}/chk16_sel_GradMatch_N16000_d0.npy"); b = np.load(f"{S.SEL}/sel_GradMatch_N16000_d0.npy")
r = dict(N=16000, draw=0, shortcut_used_per_class=list(S.SHORT), n_rerun=int(len(a)), n_production=int(len(b)), overlap_share_vs_production=float(len(np.intersect1d(a, b)) / len(b)))
r["pass"] = bool(r["overlap_share_vs_production"] >= 0.98); r["rule"] = "pass if overlap_share_vs_production >= 0.98; flags recorded; no scipy NNLS comparison at this size"
json.dump(r, open(os.path.join(S.HERE, "chk16_shortcut_flags.json"), "w")); print("CHK16", r, flush=True)
