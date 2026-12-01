#!/usr/bin/env python
"""B27a aggregator (RUNBOOK row B27a, reading applied mechanically): parts_b27/x27_*.csv -> b27_cells.csv, b27_summary.md."""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import write  # noqa: E402

fs = sorted(glob.glob("parts_b27/x27_*.csv"))
X = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
C = X.groupby(["model", "q"]).agg(seeds=("seed", "nunique"), align=("align", "mean"), spearman=("spearman", "mean"),
                                   pqk_share_le025=("pqk_beta", lambda s: float((s <= 0.25 + 1e-9).mean())), fid_share_le025=("fid_beta", lambda s: float((s <= 0.25 + 1e-9).mean()))).reset_index()
C["cls"] = ["near-equivalent" if (r.align >= 0.95 and r.spearman >= 0.95) else "distinct" if (r.align < 0.8 or r.spearman < 0.8) else "intermediate" for r in C.itertuples()]
C["pqk_narrow"] = C.pqk_share_le025 >= 0.5
C["fid_narrow"] = C.fid_share_le025 >= 0.5
C.to_csv("b27_cells.csv", index=False)
n = len(C)
L = ["# B27a summary: tuned projected kernel against the tuned RBF (readings of RUNBOOK row B27a applied mechanically)", "",
     f"Cells: {n} of 12 (runs: {len(X)} of 240){'' if (n == 12 and len(X) == 240) else ' PARTIAL, not final'}.", "",
     "Classes: " + ", ".join(f"{k} {int((C.cls == k).sum())}" for k in ("near-equivalent", "intermediate", "distinct")) + ".",
     f"CV picks at the narrow end (share of seeds at angle scale 0.25 or smaller at least 0.5): `pqk_cv` in {int(C.pqk_narrow.sum())} of {n} cells, `fid_cv` in {int(C.fid_narrow.sum())} of {n}.", "",
     "| encoder | q | seeds | alignment | Spearman | class | pqk_cv share <= 0.25 | fid_cv share <= 0.25 |", "|---|---|---|---|---|---|---|---|"]
for r in C.itertuples():
    L.append(f"| {r.model} | {r.q} | {r.seeds} | {r.align:.3f} | {r.spearman:.3f} | {r.cls} | {r.pqk_share_le025:.2f} | {r.fid_share_le025:.2f} |")
print(write(".", "b27_summary.md", L))
