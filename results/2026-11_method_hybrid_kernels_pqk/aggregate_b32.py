#!/usr/bin/env python
"""B32a aggregator (RUNBOOK row B32a, reading applied mechanically): per-seed correlation between the two encoders' contrast deltas."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import ENC, HEADLINE, load_res, per_seed, write  # noqa: E402

PAIRS = HEADLINE[:]
KEYS = [f"{a}-{b}" for a, b in PAIRS]
res = load_res("parts_b")
b02 = load_res("parts_b02")
complete = len(b02) and len(b02.drop_duplicates(["model", "label", "q", "seed"])) == 720
regimes = [("main q4-12", res[res.label == "insurance"], (4, 8, 12)), ("main q64-256", res[res.label == "insurance"], (64, 128, 256)), ("C3 labels q4-12", res[res.label != "insurance"], (4, 8, 12))]
if complete:
    regimes.append(("B02 labels q64-256", b02, (64, 128, 256)))


def cls(r, lo, hi):
    return "dependent" if (r >= 0.3 and lo > 0) else "independent" if (abs(r) < 0.3 and lo <= 0 <= hi) else "inconclusive or negative"


rows = []
for name, df, qs in regimes:
    S = per_seed(df, qs, PAIRS)
    labs = sorted({lab for (_, lab) in S})
    for k in KEYS:
        per = {}
        for lab in labs:
            if (ENC[0], lab) in S and (ENC[1], lab) in S and k in S[(ENC[0], lab)] and k in S[(ENC[1], lab)]:
                d = pd.concat([S[(ENC[0], lab)][k], S[(ENC[1], lab)][k]], axis=1, keys=ENC).dropna()
                per[lab] = d
        if not per:
            continue
        def rr(ds):
            return float(np.mean([np.corrcoef(d[ENC[0]], d[ENC[1]])[0, 1] for d in ds]))
        r0 = rr(list(per.values()))
        rng = np.random.default_rng(0)
        seeds = sorted(set.intersection(*[set(d.index) for d in per.values()]))
        bs = []
        for _ in range(2000):
            ss = rng.choice(seeds, size=len(seeds), replace=True)
            bs.append(rr([d.loc[ss] for d in per.values()]))
        lo, hi = np.percentile(bs, [5, 95])
        rows.append(dict(regime=name, contrast=k, n_labels=len(per), n_seeds=len(seeds), r=r0, lo90=float(lo), hi90=float(hi), reading=cls(r0, lo, hi), n_eff=2 / (1 + max(r0, 0.0))))
C = pd.DataFrame(rows)
C.to_csv("b32_corr.csv", index=False)
L = ["# B32a summary: correlation of the two encoders' per-seed deltas (reading of RUNBOOK row B32a applied mechanically)", "",
     f"Regimes: {', '.join(r[0] for r in regimes)}{'' if complete else ' (the large-q regime of the other labels, parts_b02, was not complete when this was run and is not included)'}. r is the mean over labels of the Pearson correlation over seeds (one label for the main regime), interval by bootstrap of the seeds (2,000 resamples).", "",
     "| regime | contrast | labels | seeds | r | 90% interval | reading | n_eff encoders |", "|---|---|---|---|---|---|---|---|"]
for x in C.itertuples():
    L.append(f"| {x.regime} | {x.contrast} | {x.n_labels} | {x.n_seeds} | {x.r:+.2f} | [{x.lo90:+.2f}, {x.hi90:+.2f}] | {x.reading} | {x.n_eff:.2f} |")
print(write(".", "b32_summary.md", L))
