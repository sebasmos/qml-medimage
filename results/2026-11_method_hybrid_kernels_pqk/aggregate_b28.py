#!/usr/bin/env python
"""B28a aggregator (RUNBOOK row B28a, reading applied mechanically): t-intervals of the real and planted pqk_cv minus rbf_cv (and fid_cv minus rbf_cv) at q = 64, 128, 256; one-sided t-test of planted mean <= real upper end."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import ENC, load_res, per_seed, write  # noqa: E402

QS = (64, 128, 256)
PAIRS = [("pqk_cv", "rbf_cv"), ("fid_cv", "rbf_cv")]
real = load_res("parts_b")
real = real[real.label == "insurance"]
R = per_seed(real, QS, PAIRS)
pl = load_res("parts_p1", full_only=False)
pl = pl[(pl.planted == "pqk") & (pl.flip == 0.0)]
P = per_seed(pl, QS, PAIRS)
rows = []
for m in ENC:
    for a_, b_ in PAIRS:
        k = f"{a_}-{b_}"
        dr, dp = R[(m, "insurance")][k].dropna().values, P[(m, "insurance")][k].dropna().values
        tr, tp = stats.t.ppf(0.95, len(dr) - 1), stats.t.ppf(0.95, len(dp) - 1)
        ser, sep = dr.std(ddof=1) / np.sqrt(len(dr)), dp.std(ddof=1) / np.sqrt(len(dp))
        ur = dr.mean() + tr * ser
        tt = (dp.mean() - ur) / sep
        pv = float(1 - stats.t.cdf(tt, len(dp) - 1))
        rows.append(dict(model=m, contrast=k, n_real=len(dr), real_mean=dr.mean(), real_lo90=dr.mean() - tr * ser, real_hi90=ur, n_planted=len(dp), planted_mean=dp.mean(),
                         planted_lo90=dp.mean() - tp * sep, planted_hi90=dp.mean() + tp * sep, margin=dp.mean() - ur, p_one_sided=pv))
C = pd.DataFrame(rows)
C["reading"] = ["narrow" if (r.p_one_sided < 0.05 and r.margin < 0.001) else "excluded-real-above-it" if r.p_one_sided < 0.05 else "not supported" for r in C.itertuples()]
C.to_csv("b28_intervals.csv", index=False)
L = ["# B28a summary: t-intervals of the real and planted advantage at 64 to 256 qubits (reading of RUNBOOK row B28a applied mechanically)", "",
     "| encoder | contrast | real mean | real 90% t-interval | planted mean | planted 90% t-interval | margin (planted mean minus real upper end) | one-sided p | reading |", "|---|---|---|---|---|---|---|---|---|"]
for r in C.itertuples():
    L.append(f"| {r.model} | {r.contrast} | {r.real_mean:+.4f} | [{r.real_lo90:+.4f}, {r.real_hi90:+.4f}] | {r.planted_mean:+.4f} | [{r.planted_lo90:+.4f}, {r.planted_hi90:+.4f}] | {r.margin:+.4f} | {r.p_one_sided:.4f} | {r.reading} |")
print(write(".", "b28_summary.md", L))
