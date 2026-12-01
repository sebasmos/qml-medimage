#!/usr/bin/env python3
"""R7g slow-baseline test: the 1-GPU q = 128, N = 200 repeats on node4500 and node4300 against the R7f baseline (301.6 s, node4500)
and the R7f 2-GPU (125.9 s, node2434) and 4-GPU (66.3 s, node4300) times. Writes r7g_summary_h200_node_repeats.md."""
import json
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
R7F = dict(g1=301.64, g2=125.86, g4=66.312)
rows = ["| node | rep | total s | operand s | contraction s | GPU |", "|---|---|---|---|---|---|"]
meds = {}
for node in ("node4500", "node4300"):
    rs = sorted([json.loads(l) for l in open(f"out_r7g_h200_{node}/results.jsonl")], key=lambda r: r["tag"])
    for r in rs:
        rows.append(f"| {r['host']} | {r['tag'].rsplit('rep', 1)[1]} | {r['total_s']:.1f} | {r['operand_s']:.1f} | {r['contract_s']:.1f} | {r['gpu']} |")
    t = [r["total_s"] for r in rs]
    meds[node] = (float(np.median(t)), max(t) / min(t), len(t), sorted({r["host"] for r in rs}))
m45, sp45, n45, h45 = meds["node4500"]
m43, sp43, n43, h43 = meds["node4300"]
slow = m45 < 256.0 and True
rej = abs(m45 - R7F["g1"]) / R7F["g1"] <= 0.15
txt = [f"node4500 repeats: median {m45:.1f} s (n = {n45}, largest/smallest {sp45:.3f}), R7f baseline {R7F['g1']:.1f} s ({R7F['g1'] / m45:.2f} times the median).",
       f"node4300 repeats: median {m43:.1f} s (n = {n43}, largest/smallest {sp43:.3f}).",
       f"Speed-ups against the node4500 median: R7f 2-GPU (node2434) {m45 / R7F['g2']:.2f}, R7f 4-GPU (node4300) {m45 / R7F['g4']:.2f}; against the node4300 median: 4-GPU {m43 / R7F['g4']:.2f} (same node).",
       f"Reading, part 1 (the suspicion is rejected if the node4500 median is within 15 percent of 301.6 s): {'rejected' if rej else 'not rejected'}.",
       f"Reading, part 2 (confirmed if the medians of node4500 and node4801 at q = 128 are below 256 s; the node4801 series is not run, so only node4500 is available): node4500 median below 256 s: {slow}."]
out = ["# R7g: was the R7f H200 q = 128 1-GPU baseline slow? (1-GPU q = 128, N = 200 repeats, synthetic data)", "", *rows, "", *txt]
open("r7g_summary_h200_node_repeats.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
