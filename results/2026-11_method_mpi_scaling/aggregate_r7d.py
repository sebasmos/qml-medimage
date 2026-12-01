#!/usr/bin/env python
"""R7d aggregator: out_r7d/results.jsonl -> r7d_summary.csv, r7d_summary.md. Applies the pre-registered readings of README.md section R7d mechanically.
Per-pair time of a method at q: tn_cutn, oe_gpu, oe_cpu = contraction with the path reused (contract_s); aer_cpu, aer_gpu = transpile + run (their accounting);
sv_cupy = Gram estimate for N = 1000 points, t_overlap + 2 t_state / B with B = min(1000, floor(4e10 / 2^(q + 4))) states per tile (single pair: 2 t_state + t_overlap).
Usage: python aggregate_r7d.py [--tag a100] [--in out_r7d/results.jsonl] [--out .] [--r7b r7b_timings.csv]"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="a100")
ap.add_argument("--in", dest="inp", default="out_r7d/results.jsonl")
ap.add_argument("--out", default=".")
ap.add_argument("--r7b", default="r7b_timings.csv")
a = ap.parse_args()
R = pd.DataFrame([json.loads(l) for l in open(a.inp)])
R = R[R.tag == a.tag]
ok = R[R.status == "ok"].copy()
N_GRAM, TILE_BYTES, TOL = 1000, 4e10, 1e-9


def gram_pair(r):
    B = max(1, min(N_GRAM, int(TILE_BYTES // 2 ** (r.q + 4))))
    return r.overlap_s + 2 * r.state_s / B


ok["per_pair_s"] = np.nan
for m in ("tn_cutn", "oe_gpu", "oe_cpu"):
    ok.loc[ok.method == m, "per_pair_s"] = ok.loc[ok.method == m, "contract_s"]
for m in ("aer_cpu", "aer_gpu"):
    ok.loc[ok.method == m, "per_pair_s"] = ok.loc[ok.method == m, "transpile_s"] + ok.loc[ok.method == m, "run_s"]
sv = ok.method == "sv_cupy"
ok.loc[sv, "per_pair_s"] = [gram_pair(r) for r in ok[sv].itertuples()]
ok.loc[sv, "single_pair_s"] = 2 * ok.loc[sv, "state_s"] + ok.loc[sv, "overlap_s"]
A = ok[ok.pair == "a"]
P = A.pivot_table(index="q", columns="method", values="per_pair_s")
qs = sorted(A.q.unique())

# ---- reading 0: validity (both pairs)
bad = {}
worst = 0.0
for (q, pair), g in ok.groupby(["q", "pair"]):
    if len(g) < 2:
        continue
    ref = float(np.median(g.entry))
    for r in g.itertuples():
        d = abs(r.entry - ref)
        worst = max(worst, d)
        if d > TOL:
            bad.setdefault(r.method, []).append((int(q), pair, d))
n_cmp = sum(1 for _, g in ok.groupby(["q", "pair"]) if len(g) >= 2)
L = ["# R7d summary: state-vector and CPU baselines for one kernel entry (tag " + a.tag + ")", ""]
env = R.iloc[0]
L += [f"Node {env.host}, GPU {env.gpu}, CPU {env.cpu} ({int(env.threads)} threads); qiskit {env.qiskit}, qiskit-aer {env.aer}, cupy {env.cupy}, opt_einsum {env.opt_einsum}.", ""]
L += [f"**Reading 0 (validity): {'holds' if not bad else 'does NOT hold for ' + ', '.join(sorted(bad))}.** Over {n_cmp} (q, pair) groups with at least two methods, the largest absolute difference of an entry to the median of the methods is {worst:.1e} (threshold {TOL:.0e}).", ""]
excluded = set(bad)


def crossover(sv_m, tn_m="tn_cutn"):
    """smallest q from which tn_m is faster than sv_m at every larger q where both ran; ratio = sv time / tn time"""
    if sv_m not in P or tn_m not in P:
        return None, {}
    both = P[[sv_m, tn_m]].dropna()
    if both.empty:
        return None, {}
    ratio = both[sv_m] / both[tn_m]
    qstar = None
    for q in sorted(ratio.index, reverse=True):
        if ratio[q] > 1:
            qstar = int(q)
        else:
            break
    return qstar, ratio.to_dict()


def fmt_ratio(ratio, q):
    return f"{ratio[q]:.3g}x" if q in ratio else "n/a"


names = {"aer_cpu": "Reading 1 (their state-vector baseline, Aer on the CPU)", "aer_gpu": "Reading 2 (Aer on the same GPU)", "sv_cupy": "Reading 3 (our own state-vector Gram on the GPU, the strongest baseline)"}
for m in ("aer_cpu", "aer_gpu", "sv_cupy"):
    if m in excluded:
        L.append(f"- **{names[m]}: excluded (disagrees with the other methods in reading 0).**")
        continue
    qstar, ratio = crossover(m)
    if not ratio:
        L.append(f"- **{names[m]}: not available** (the method or the tensor-network reference did not run).")
        continue
    qmax = int(max(ratio))
    q30 = 30 if 30 in ratio else qmax
    holds = ratio[q30] >= 10
    L.append(f"- **{names[m]}: a 10-fold speed-up of the GPU tensor network {'holds' if holds else 'does not hold'} at q = {q30}"
             + ("" if q30 == 30 else " (the largest q this method reached; it did not reach 30)") + f".** Crossover q* = {qstar if qstar is not None else 'none (the tensor network is not faster at the largest q run)'}; "
             + "speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: " + ", ".join(fmt_ratio(ratio, q) for q in (20, 24, 28, 30)) + f"; largest q run {qmax}.")
L.append("")
# ---- reading 4: memory wall
fail = R[R.status != "ok"]
L.append("**Reading 4 (largest q completed):** " + "; ".join(
    f"{m}: q = {int(ok[ok.method == m].q.max())}" + (f" (next failure: {fail[fail.method == m].status.iloc[0][:90]})" if len(fail[fail.method == m]) else "")
    for m in ("aer_cpu", "aer_gpu", "sv_cupy", "tn_cutn", "oe_gpu", "oe_cpu") if len(ok[ok.method == m])) + ".")
L.append("")
# ---- reading 5: CPU tensor-network baseline
bits = []
for m, lab in (("oe_cpu", "opt_einsum on the CPU (numpy)"), ("oe_gpu", "opt_einsum on the GPU (cupy, their released script)")):
    if m in excluded:
        bits.append(f"{lab}: excluded (disagrees in reading 0)")
        continue
    qstar, ratio = crossover(m)
    if not ratio:
        bits.append(f"{lab}: not available")
        continue
    qmax = int(max(ratio))
    bits.append(f"{lab}: crossover q* = {qstar if qstar is not None else 'none'}, factor at the largest q both ran (q = {qmax}) {ratio[qmax]:.3g}x, at q = 128: {fmt_ratio(ratio, 128)}")
L.append("**Reading 5 (their tensor-network baselines, cuTensorNet against):** " + "; ".join(bits) + ".")
L.append("")
# ---- reading 6: consistency with R7b
cons = []
if os.path.exists(a.r7b):
    T = pd.read_csv(a.r7b)
    T = T[T.gpu == a.tag].set_index("q")
    for q in (16, 32):
        if q in T.index and "tn_cutn" in P and q in P.index and not math.isnan(P.loc[q, "tn_cutn"]):
            r = P.loc[q, "tn_cutn"] / T.loc[q, "contract_s"]
            cons.append((q, P.loc[q, "tn_cutn"], T.loc[q, "contract_s"], r))
if cons:
    good = all(0.5 <= c[3] <= 2 for c in cons)
    L.append(f"**Reading 6 (consistency with R7b): {'holds' if good else 'does not hold'}.** " + "; ".join(f"q = {q}: {a_ * 1e3:.2f} ms here against {b_ * 1e3:.2f} ms printed by their unchanged script ({r:.2f}x)" for q, a_, b_, r in cons) + ".")
else:
    L.append("**Reading 6 (consistency with R7b): not available.**")
L.append("")
# ---- table
show = [q for q in (2, 4, 8, 12, 16, 20, 22, 24, 26, 28, 29, 30, 32, 33, 52, 102, 128, 192, 256) if q in P.index]
L += ["Per-pair time (pair a, one kernel entry; seconds unless marked):", "",
      "| q | cuTensorNet contraction, ms | cuTensorNet incl. path search, s | opt_einsum GPU, ms | opt_einsum CPU, ms | Aer CPU, s | Aer GPU, s | own state vector, one pair, s | own state vector, Gram per pair, ms |", "|---|---|---|---|---|---|---|---|---|"]
tot = A[A.method == "tn_cutn"].set_index("q")
one = A[A.method == "sv_cupy"].set_index("q")


def cell(m, q, scale=1.0, nd=3):
    return f"{P.loc[q, m] * scale:.{nd}g}" if (m in P and q in P.index and not math.isnan(P.loc[q, m])) else "n/a"


for q in show:
    totq = f"{tot.loc[q, 'exp_s'] + tot.loc[q, 'path_s'] + tot.loc[q, 'contract_s']:.3g}" if q in tot.index else "n/a"
    onep = f"{one.loc[q, 'single_pair_s']:.3g}" if q in one.index else "n/a"
    L.append(f"| {q} | {cell('tn_cutn', q, 1e3)} | {totq} | {cell('oe_gpu', q, 1e3)} | {cell('oe_cpu', q, 1e3)} | {cell('aer_cpu', q)} | {cell('aer_gpu', q)} | {onep} | {cell('sv_cupy', q, 1e3)} |")
txt = "\n".join(L) + "\n"
assert chr(0x2014) not in txt
open(os.path.join(a.out, f"r7d_summary_{a.tag}.md"), "w", encoding="utf-8").write(txt)
cols = ["q", "pair", "method", "entry", "per_pair_s", "contract_s", "path_s", "exp_s", "transpile_s", "run_s", "state_s", "overlap_s", "single_pair_s", "state_bytes", "wall_s"]
ok[[c for c in cols if c in ok]].sort_values(["q", "pair", "method"]).to_csv(os.path.join(a.out, f"r7d_summary_{a.tag}.csv"), index=False)
print(txt)
