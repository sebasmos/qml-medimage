#!/usr/bin/env python
"""B33a aggregator (RUNBOOK row B33a, reading applied mechanically): parts_b33 (SVC tol 1e-6) against the stored parts_b values of the same runs."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import ENC, HEADLINE, load_res, write  # noqa: E402

r = load_res("parts_b33")
r = r[r.label == "insurance"]
st = load_res("parts_b")
st = st[st.label == "insurance"].merge(r[["model", "q", "seed"]].drop_duplicates(), on=["model", "q", "seed"])
m = r.merge(st, on=["model", "q", "seed", "method"], suffixes=("_tol", "_old"))
m["diff"] = (m.auc_tol - m.auc_old).abs()
n = len(r.drop_duplicates(["model", "q", "seed"]))
rows = []
Pn, Po = r.pivot_table(index=["model", "q", "seed"], columns="method", values="auc"), st.pivot_table(index=["model", "q", "seed"], columns="method", values="auc")
for a_, b_ in HEADLINE:
    for e in ENC:
        for q in sorted(r.q.unique()):
            try:
                dn, do = (Pn[a_] - Pn[b_]).xs(e, level="model").xs(q, level="q").mean(), (Po[a_] - Po[b_]).xs(e, level="model").xs(q, level="q").mean()
            except KeyError:
                continue
            rows.append(dict(model=e, q=q, a=a_, b=b_, stored=float(do), tol1e6=float(dn), change=float(dn - do)))
C = pd.DataFrame(rows)
C.to_csv("b33_contrasts.csv", index=False)
big = m[m["diff"] > 0.001]
imm = bool(m["diff"].max() <= 0.001 and (C.change.abs() <= 0.0005).all())
L = ["# B33a summary: SVC tolerance 1e-6 against the default 1e-3 (reading of RUNBOOK row B33a applied mechanically)", "",
     f"Runs: {n} of 20{'' if n == 20 else ' PARTIAL, not final'}; method-by-run pairs compared: {len(m)}; largest absolute AUC difference {m['diff'].max():.2e}; pairs above 0.001: {len(big)}; largest change of a contrast cell mean {C.change.abs().max():.2e}.", "",
     f"**Reading: the tolerance is {'immaterial' if imm else 'NOT immaterial'}** (largest AUC difference at most 0.001 and no contrast cell mean changes by more than 0.0005)." + ("" if imm else " Methods above 0.001: " + ", ".join(sorted(big.method.unique())[:30]) + "."), ""]
print(write(".", "b33_summary.md", L))
