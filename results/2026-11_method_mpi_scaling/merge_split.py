"""merge_split.py -- assemble the kernel from the parts written by bench_split.py (one per rank), exactly as `get_kernel_matrix(..., "train")` of Chen et al. does after the MPI gather,
compare it with the 1-GPU kernel of the MPI run (out/K_main_q<q>_n<n>_g1.npy) and report the timings of the split.

  python merge_split.py --q 64 --n 400 --size 6 --tag split6 [--out out_split --ref out]

Prints one markdown row and appends a JSON record to out_split/merged.jsonl. Timings: `slowest rank` is the largest total of any rank; `MPI-equivalent` is the sum over the phases (circuit and expression, operands,
contraction path with autotuning, contraction) of the slowest rank in each phase, which is what the barriers of the MPI run measure (without the gather, whose time in the 4-GPU run is quoted from out/results.jsonl).
The speed-up is against the 1-GPU MPI run of the same problem (its total time).
"""
import argparse
import json
from itertools import chain, combinations

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--q", type=int, required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--size", type=int, required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--out", default="out_split")
ap.add_argument("--ref", default="out")
a = ap.parse_args()

lst = list(combinations(range(1, a.n + 1), 2))
amps = [np.load(f"{a.out}/amp_{a.tag}_q{a.q}_n{a.n}_r{r}of{a.size}.npy") for r in range(a.size)]
assert sum(len(x) for x in amps) == len(lst), "the parts do not cover all pairs"
amp_m = list(chain.from_iterable(amps))
K = np.zeros((a.n, a.n))
for i, (i1, i2) in enumerate(lst):
    K[i1 - 1][i2 - 1] = np.round(amp_m[i], 8)               # their rounding to 8 decimals
K = K + K.T + np.diag(np.ones(a.n))
ref = np.load(f"{a.ref}/K_main_q{a.q}_n{a.n}_g1.npy")
dmax = float(np.abs(K - ref).max())

recs = [json.loads(line) for line in open(f"{a.out}/results_split.jsonl")]
by = {}
for r in recs:
    if r["tag"] == a.tag and r["size"] == a.size and r["q"] == a.q and r["n"] == a.n:
        by[r["rank"]] = r                                    # the last record of a rank wins (a rerun replaces it)
assert sorted(by) == list(range(a.size)), f"ranks present: {sorted(by)}"
ph = {k: max(by[r][k + "_s"] for r in by) for k in ("exp", "operand", "path", "contract")}
slowest = max(by[r]["total_s"] for r in by)
mpi_equiv = sum(ph.values())
mpi = [json.loads(line) for line in open(f"{a.ref}/results.jsonl")]
one = [m for m in mpi if m["q"] == a.q and m["n"] == a.n and m["ranks"] == 1][-1]
four = [m for m in mpi if m["q"] == a.q and m["n"] == a.n and m["ranks"] == 4]
pairs = [by[r]["pairs_rank"] for r in range(a.size)]
res = dict(q=a.q, n=a.n, size=a.size, tag=a.tag, pairs=len(lst), pairs_per_rank_min=min(pairs), pairs_per_rank_max=max(pairs), max_abs_diff_to_1gpu=dmax,
           slowest_rank_total_s=round(slowest, 1), mpi_equivalent_total_s=round(mpi_equiv, 1), one_gpu_mpi_total_s=one["total_s"],
           speedup_slowest=round(one["total_s"] / slowest, 2), speedup_mpi_equiv=round(one["total_s"] / mpi_equiv, 2), efficiency_mpi_equiv=round(one["total_s"] / mpi_equiv / a.size, 3),
           gather_s_4gpu=four[-1]["gather_s"] if four else None, gpus=sorted({by[r]["gpu"] for r in by}), hosts=len({by[r]["host"] for r in by}))
print(json.dumps(res))
print(f"| {a.q} | {a.n} ({len(lst):,}) | {a.size} (split) | {res['mpi_equivalent_total_s']} | {res['speedup_mpi_equiv']} | {res['efficiency_mpi_equiv']} | {dmax} |")
open(f"{a.out}/merged.jsonl", "a").write(json.dumps(res) + "\n")
