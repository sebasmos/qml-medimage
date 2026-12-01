#!/usr/bin/env python3
"""R7h-b: same-node 1-GPU and 2-GPU repeats. usage: python aggregate_r7hb.py l40s. Applies the reading pre-registered in README (R7h-b); writes r7hb_summary_<label>.md."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
L = sys.argv[1]
OUT = f"out_r7hb_{L}"
recs = {}
for line in open(f"{OUT}/results.jsonl"):
    r = json.loads(line)
    if r["tag"].startswith(L + "_"):
        recs[r["tag"]] = r


def sel(q, n, g):
    return sorted([r for r in recs.values() if (r["q"], r["n"], r["ranks"]) == (q, n, g)], key=lambda r: r["tag"])


rows = ["| q | N | GPUs | rep | node (GPU) | total s | speed-up vs same-node 1-GPU median | efficiency | note |", "|---|---|---|---|---|---|---|---|---|"]
verd = {}
txt = []
for (q, n) in ((64, 400), (128, 200)):
    one, two = sel(q, n, 1), sel(q, n, 2)
    med1 = float(np.median([r["total_s"] for r in one])) if one else float("nan")
    spread = (max(r["total_s"] for r in one) / min(r["total_s"] for r in one)) if one else float("nan")
    for g, rs in ((1, one), (2, two)):
        for r in rs:
            sp = med1 / r["total_s"]
            ef = sp / g
            note = "efficiency above 1.05, unexplained by the scheme" if (ef > 1.05 and g > 1) else ("efficiency above 1" if ef > 1.0005 and g > 1 else "")
            rows.append(f"| {q} | {n} | {g} | {r['tag'].rsplit('rep', 1)[1]} | {r['host']} ({r['gpu']}) | {r['total_s']:.1f} | {sp:.2f} | {ef:.3f} | {note} |")
    nodes = sorted({r["host"] for r in recs.values() if (r["q"], r["n"]) == (q, n)})
    if one and two:
        med2 = float(np.median([r["total_s"] for r in two]))
        sp2 = med1 / med2
        v = "not decided (1-GPU repeats differ by more than 15 percent)" if spread > 1.15 else ("holds" if sp2 >= 1.8 else "fails")
        verd[(q, n)] = v
        txt.append(f"q = {q}, N = {n}: nodes {', '.join(nodes)}; 1-GPU median {med1:.1f} s (n = {len(one)}, largest/smallest {spread:.3f}), 2-GPU median {med2:.1f} s (n = {len(two)}); same-node 2-GPU speed-up {sp2:.2f} (efficiency {sp2 / 2:.3f}); 2-GPU rule (at least 1.8): {v}.")
    else:
        verd[(q, n)] = "not run"
        txt.append(f"q = {q}, N = {n}: runs missing, not decided.")
if all(v == "holds" for v in verd.values()):
    final = "holds"
elif any(v == "fails" for v in verd.values()):
    final = "does not hold (fails in at least one configuration)"
else:
    final = "not decided"
out = [f"# R7h-b {L.upper()}: same-node 1-GPU and 2-GPU repeats (their MPI scheme, synthetic data)", "", *rows, "", *txt, "",
       f"**Reading by the pre-registered rule: 2-GPU scaling (at least 1.8 in both configurations) {final} on {L.upper()}. This tests 2-GPU scaling only, not the 4-GPU rule.**"]
open(f"r7hb_summary_{L}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
