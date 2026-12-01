#!/usr/bin/env python
"""B30a aggregator (RUNBOOK row B30a, reading applied mechanically): parts_b30 (auc at C = 1 and auc_Ccv with C chosen by CV) -> b30_contrasts.csv, b30_summary.md."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import ENC, load_res, write  # noqa: E402

RULES = ["avg", "cka_select", "cv_select", "alignf"]
r = load_res("parts_b30")
r = r[r.label == "insurance"]
st = load_res("parts_b")
st = st[st.label == "insurance"].merge(r[["model", "q", "seed"]].drop_duplicates(), on=["model", "q", "seed"])
chk = r.merge(st, on=["model", "q", "seed", "method"], suffixes=("", "_stored"))
maxdiff = float((chk.auc - chk.auc_stored).abs().max()) if len(chk) else float("nan")
valid = bool(len(chk) and maxdiff <= 1e-9)
n = len(r.drop_duplicates(["model", "q", "seed"]))
PA = r.pivot_table(index=["model", "q", "seed"], columns="method", values="auc")
PC = r.pivot_table(index=["model", "q", "seed"], columns="method", values="auc_Ccv")
rows = []
for rule in RULES:
    for a_, b_ in ((f"HB_{rule}", f"C7t_{rule}"), (f"H7_{rule}", f"C7_{rule}"), (f"HB_{rule}", f"C7_{rule}")):
        for m in ENC:
            def cm(P):
                d = (P[a_] - P[b_]).xs(m, level="model")
                return float(d.groupby(level="q").mean().mean())      # mean over the cells (q), each a mean over seeds
            rows.append(dict(model=m, a=a_, b=b_, at_C1=cm(PA), C_chosen=cm(PC)))
C = pd.DataFrame(rows)
C["shift"] = C.C_chosen - C.at_C1
C["flip"] = (np.sign(C.C_chosen) != np.sign(C.at_C1)) & (C.at_C1.abs() > 0.001)
C.to_csv("b30_contrasts.csv", index=False)
robust = bool((C["shift"].abs() <= 0.002).all() and not C.flip.any())
L = ["# B30a summary: set contrasts with C chosen by cross-validation (reading of RUNBOOK row B30a applied mechanically)", "",
     f"Runs: {n} of 120{'' if n == 120 else ' PARTIAL, not final'}. Validity: C = 1 columns against the stored values, largest absolute AUC difference {maxdiff:.2e} ({'valid' if valid else 'INVALID, no reading'}).", ""]
if valid:
    L += [f"**Reading: the set comparisons are {'robust' if robust else 'not robust'} to the choice of C** (every shift at most 0.002 and no sign flip above 0.001)." + ("" if robust else " Moved: " + "; ".join(f"{x.model} {x.a} minus {x.b}: {x.at_C1:+.4f} to {x.C_chosen:+.4f}" for x in C[(C['shift'].abs() > 0.002) | C.flip].itertuples()) + "."), "",
          "| encoder | contrast | C = 1 | C by CV | shift |", "|---|---|---|---|---|"]
    for x in C.itertuples():
        L.append(f"| {x.model} | {x.a} minus {x.b} | {x.at_C1:+.4f} | {x.C_chosen:+.4f} | {x.shift:+.4f} |")
print(write(".", "b30_summary.md", L))
