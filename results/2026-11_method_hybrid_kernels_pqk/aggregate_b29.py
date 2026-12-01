#!/usr/bin/env python
"""B29a aggregator (RUNBOOK row B29a, reading applied mechanically). Part 1: parts_b + geo files, runs with a near-zero share (below 1e-3) under 0.5 for fid_cv, fid_exp and pqk_rule. Part 2: parts_b29 against the stored parts_b of the same runs."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import ENC, HEADLINE, load_res, write  # noqa: E402

QS = (64, 128, 256)
RULES = ["avg", "cka_select", "cv_select", "alignf"]
P1 = HEADLINE + [("HB_alignf", "C7t_alignf")]
res = load_res("parts_b")
res = res[(res.label == "insurance") & res.q.isin(QS)]
geo = pd.concat([pd.read_csv(f, usecols=["model", "q", "seed", "kernel", "frac_below_1e-3", "planted"]) for f in sorted(glob.glob("parts_b/geo_*insurance_none_n0_d0_s*.csv"))], ignore_index=True)
geo = geo[geo.q.isin(QS)].pivot_table(index=["model", "q", "seed"], columns="kernel", values="frac_below_1e-3")
good = geo[(geo.fid_cv < 0.5) & (geo.fid_exp < 0.5) & (geo.pqk_rule < 0.5)].index


def cmean(df, a, b, mask_idx=None):
    P = df.pivot_table(index=["model", "q", "seed"], columns="method", values="auc")
    if mask_idx is not None:
        P = P.loc[P.index.intersection(mask_idx)]
    d = (P[a] - P[b]).groupby(level=["model", "seed"]).mean()      # per seed the mean over the kept q
    return d.groupby(level="model").mean()


L = ["# B29a summary: degenerate kernels at 64 to 256 qubits (reading of RUNBOOK row B29a applied mechanically)", ""]
rows1, moved = [], []
share = len(good) / max(1, len(geo))
L += [f"**Part 1.** Runs kept (near-zero share under 0.5 for `fid_cv`, `fid_exp`, `pqk_rule`): {len(good)} of {len(geo)} ({share:.3f}).", "",
      "| encoder | contrast | mean, all runs | mean, kept runs | change |", "|---|---|---|---|---|"]
ok1 = True
for a_, b_ in P1:
    A, K = cmean(res, a_, b_), cmean(res, a_, b_, good)
    for m in ENC:
        if m in A and m in K:
            ch = K[m] - A[m]
            if abs(ch) > 0.001 or np.sign(K[m]) != np.sign(A[m]):
                ok1 = False
                moved.append(f"{m} {a_} minus {b_}: {A[m]:+.4f} to {K[m]:+.4f}")
            L.append(f"| {m} | {a_} minus {b_} | {A[m]:+.4f} | {K[m]:+.4f} | {ch:+.4f} |")
            rows1.append(dict(part=1, model=m, a=a_, b=b_, all_runs=A[m], kept_runs=K[m]))
L += ["", f"Part 1: **{'robust' if ok1 else 'not robust'}** (every change at most 0.001 and sign kept)." + ("" if ok1 else " Moved: " + "; ".join(moved) + "."), ""]
r29 = load_res("parts_b29")
n29 = len(r29.drop_duplicates(["model", "q", "seed"])) if len(r29) else 0
ok2, moved2, rows2 = True, [], []
x = pd.concat([pd.read_csv(f) for f in glob.glob("parts_b29/x29_*.csv")], ignore_index=True) if glob.glob("parts_b29/x29_*.csv") else pd.DataFrame()
L += [f"**Part 2** (members with a near-zero share of 0.5 or more removed from every set before the rules): runs {n29} of 120{'' if n29 == 120 else ' PARTIAL, not final'}."]
if len(x):
    L += [f"Set evaluations with at least one member removed: {int(x.with_drop.sum())} of {int(x.evals.sum())}; members removed: {int(x.dropped.sum())} of {int(x.members.sum())}.", ""]
if n29:
    stored = res.merge(r29[["model", "q", "seed"]].drop_duplicates(), on=["model", "q", "seed"])
    L += ["| encoder | contrast | stored | members removed | change |", "|---|---|---|---|---|"]
    for rule in RULES:
        for a_, b_ in ((f"HB_{rule}", f"C7_{rule}"), (f"H7_{rule}", f"C7_{rule}"), (f"HB_{rule}", f"C7t_{rule}")):
            S, N = cmean(stored, a_, b_), cmean(r29, a_, b_)
            for m in ENC:
                if m in S and m in N:
                    ch = N[m] - S[m]
                    if abs(ch) > 0.001:
                        ok2 = False
                        moved2.append(f"{m} {a_} minus {b_}: {S[m]:+.4f} to {N[m]:+.4f}")
                    L.append(f"| {m} | {a_} minus {b_} | {S[m]:+.4f} | {N[m]:+.4f} | {ch:+.4f} |")
                    rows2.append(dict(part=2, model=m, a=a_, b=b_, all_runs=S[m], kept_runs=N[m]))
    L += ["", f"Part 2: **{'robust' if ok2 else 'not robust'}** (every change at most 0.001)." + ("" if ok2 else " Moved: " + "; ".join(moved2) + ".")]
pd.DataFrame(rows1 + rows2).to_csv("b29_contrasts.csv", index=False)
print(write(".", "b29_summary.md", L))
