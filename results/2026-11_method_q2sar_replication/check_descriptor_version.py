#!/usr/bin/env python
"""check_descriptor_version.py -- does the RDKit version that builds the nine 3D shape descriptors matter for the replicated result?
Runs task 0 of tasks.tsv (regime n354_p35, 4 qubits, angle scale pi, tuned, splits 0 to 39) on the descriptors of a fresh curation
(the scratch folder written by replay_curate.sbatch) and compares it split by split with the stored run
parts/res_n354_p35_q4_pi_tuned_s0-39.csv. Reading (fixed before the run, see README.md): insensitive if (1) the mean of H_cka minus gb over the
40 splits changes by less than 0.005 AUC and (2) no method's mean AUC changes by 0.01 or more; otherwise sensitive.
Public data only. Usage: python check_descriptor_version.py FRESH_DATA_DIR [OUT_DIR]"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_q2sar as R  # noqa: E402

fresh = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(fresh, "parts")
R.DATA = fresh  # compute() reads the module-level DATA when it is called
R.compute(argparse.Namespace(mode="n354_p35", q=4, seeds="0-39", tuned=True, leak=False, angle="pi", out=out))
name = "res_n354_p35_q4_pi_tuned_s0-39.csv"
a = pd.read_csv(os.path.join(HERE, "parts", name))
b = pd.read_csv(os.path.join(out, name))
assert not a.duplicated(["seed", "method"]).any() and not b.duplicated(["seed", "method"]).any()
m = a.merge(b, on=["seed", "method"], suffixes=("_stored", "_fresh"))
assert len(m) == len(a) == len(b), (len(m), len(a), len(b))
m["d"] = m.auc_fresh - m.auc_stored
T = m.groupby("method").agg(stored=("auc_stored", "mean"), fresh=("auc_fresh", "mean"), mean_abs_split_change=("d", lambda x: x.abs().mean()), max_abs_split_change=("d", lambda x: x.abs().max()))
T["change_in_mean"] = T.fresh - T.stored
T = T.sort_values("change_in_mean", key=lambda s: s.abs(), ascending=False)
T.to_csv(os.path.join(HERE, "descriptor_check.csv"), float_format="%.6f")


def contrast(suffix, x, y):
    p = m.pivot(index="seed", columns="method", values=f"auc_{suffix}")
    return float((p[x] - p[y]).mean())


L = ["# Descriptor version check: stored descriptors against a fresh curation (RDKit 2026.09.1), 40 splits, regime n354_p35, 4 qubits", ""]
rows = []
for x, y in (("H_cka", "gb"), ("C_cka", "gb"), ("H_cka", "C_cka")):
    s, f = contrast("stored", x, y), contrast("fresh", x, y)
    rows.append((x, y, s, f, f - s))
L += ["| contrast (test AUC, mean over 40 splits) | stored descriptors | fresh descriptors | change |", "|---|---|---|---|"]
L += [f"| {x} minus {y} | {s:+.4f} | {f:+.4f} | {d:+.4f} |" for x, y, s, f, d in rows]
head_change = abs(rows[0][4])
worst = T.change_in_mean.abs().max()
L += ["", f"Largest change in the mean AUC of any method: {worst:.4f} ({T.change_in_mean.abs().idxmax()}). Largest change of one method on one split: {T.max_abs_split_change.max():.4f}.",
      f"Reading (1) |change of H_cka minus gb| = {head_change:.4f} (threshold 0.005): {'met' if head_change < 0.005 else 'NOT met'}. Reading (2) largest change in a method mean = {worst:.4f} (threshold 0.01): {'met' if worst < 0.01 else 'NOT met'}.",
      f"**Verdict: the replicated result is {'insensitive' if head_change < 0.005 and worst < 0.01 else 'SENSITIVE'} to the RDKit version of the 3D shape descriptors.**", ""]
txt = "\n".join(L)
assert chr(0x2014) not in txt
open(os.path.join(HERE, "descriptor_check.md"), "w", encoding="utf-8").write(txt)
print(txt)
print(T.to_string(float_format=lambda v: f"{v:.4f}"))
