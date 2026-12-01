#!/usr/bin/env python3
"""R7h: same-node repeats of the multi-GPU scaling. usage: python aggregate_r7g.py h200|h100.
Applies the reading pre-registered in README (R7h) mechanically; writes r7h_summary_<label>.md."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
L = sys.argv[1]
OUT = f"out_r7h_{L}"
recs = {}
for line in open(f"{OUT}/results.jsonl"):
    r = json.loads(line)
    if r["tag"].startswith(L + "_"):
        recs[r["tag"]] = r                      # last record of a tag wins (requeue)


def sel(q, n, g):
    return sorted([r for r in recs.values() if (r["q"], r["n"], r["ranks"]) == (q, n, g)], key=lambda r: r["tag"])


rows = ["| q | N | GPUs | rep | node (GPU) | total s | speed-up vs same-node 1-GPU median | efficiency | note |",
        "|---|---|---|---|---|---|---|---|---|"]
verd = {}
txt = []
for (q, n) in ((64, 400), (128, 200)):
    one = sel(q, n, 1)
    med1 = float(np.median([r["total_s"] for r in one])) if one else float("nan")
    spread = (max(r["total_s"] for r in one) / min(r["total_s"] for r in one)) if one else float("nan")
    meds = {}
    for g in (1, 2, 4):
        rs = sel(q, n, g)
        if rs:
            meds[g] = float(np.median([r["total_s"] for r in rs]))
        for r in rs:
            sp = med1 / r["total_s"]
            ef = sp / g
            note = "efficiency above 1" if (ef > 1.0005 and g > 1) else ""
            rep = r["tag"].rsplit("rep", 1)[1]
            rows.append(f"| {q} | {n} | {g} | {rep} | {r['host']} ({r['gpu']}) | {r['total_s']:.1f} | {sp:.2f} | {ef:.3f} | {note} |")
    nodes = sorted({r["host"] for r in recs.values() if (r["q"], r["n"]) == (q, n)})
    if 4 in meds and one:
        sp4 = med1 / meds[4]
        stable = spread <= 1.15
        v = "not decided (1-GPU repeats differ by more than 15 percent)" if not stable else ("holds" if sp4 >= 3.6 else "fails")
        verd[(q, n)] = (sp4, v)
        sp2 = med1 / meds[2] if 2 in meds else float("nan")
        txt.append(f"q = {q}, N = {n}: nodes {', '.join(nodes)}; 1-GPU median {med1:.1f} s (n = {len(one)}, largest/smallest {spread:.3f}), "
                   f"2-GPU median {meds.get(2, float('nan')):.1f} s, 4-GPU median {meds[4]:.1f} s; same-node 4-GPU speed-up {sp4:.2f} "
                   f"(efficiency {sp4 / 4:.3f}), 2-GPU speed-up {sp2:.2f}; 3.6 rule: {v}.")
    else:
        verd[(q, n)] = (float("nan"), "not run")
        txt.append(f"q = {q}, N = {n}: runs missing, not decided.")
if all(v[1] == "holds" for v in verd.values()):
    final = "holds"
elif any(v[1] == "fails" for v in verd.values()):
    final = "does not hold (fails in at least one configuration)"
else:
    final = "not decided"
out = [f"# R7h {L.upper()}: same-node repeats (their MPI scheme, synthetic data)", "", *rows, "", *txt, "",
       f"**Reading by the pre-registered rule: the 3.6x rule at 4 GPUs {final} on {L.upper()}.**"]
open(f"r7h_summary_{L}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
