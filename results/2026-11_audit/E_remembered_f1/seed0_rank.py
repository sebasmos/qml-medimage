"""Check E: per (method, model, n_params) in master_long.csv: seed-0 F1, 10-seed mean, rank of
seed 0 (1 = best), seeds with F1 >= 0.45, and per-seed F1. Aggregates of stored results only.
Usage: python -I seed0_rank.py <master_long.csv> <out_csv>"""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
rows = []
for (m, mod, q), g in d.groupby(["method", "model", "n_params"]):
    g = g.drop_duplicates("seed").set_index("seed").sort_index()
    if 0 not in g.index or len(g) < 5:
        continue
    f = g.test_f1
    others = f.drop(0)
    rows.append({"method": m, "model": mod, "q": q, "n_seeds": len(f),
                 "f1_seed0": round(f.loc[0], 3), "f1_mean": round(f.mean(), 3),
                 "f1_mean_excl0": round(others.mean(), 3), "f1_sd": round(f.std(), 3),
                 "rank_seed0": int((f > f.loc[0]).sum() + 1),
                 "n_ge_0.45": int((f >= 0.45).sum()),
                 "z_seed0_vs_others": round((f.loc[0] - others.mean()) / others.std(), 2) if others.std() > 0 else np.nan,
                 "auc_seed0": round(g.test_auc.loc[0], 3), "auc_mean": round(g.test_auc.mean(), 3),
                 "per_seed_f1": " ".join(f"{v:.2f}" for v in f.values)})
r = pd.DataFrame(rows)
r.to_csv(sys.argv[2], index=False)
pd.set_option("display.width", 250)
print(r.drop(columns="per_seed_f1").to_string(index=False))
q = r[r.method == "qsvm"]
print("\nqsvm cells:", len(q), "| seed0 rank 1 in", int((q.rank_seed0 == 1).sum()),
      "| rank<=2 in", int((q.rank_seed0 <= 2).sum()),
      "| mean seed0 F1", round(q.f1_seed0.mean(), 3), "| mean 10-seed F1", round(q.f1_mean.mean(), 3),
      "| mean excl0", round(q.f1_mean_excl0.mean(), 3))
for m, g in r.groupby("method"):
    print(m, "cells", len(g), "mean rank seed0", round(g.rank_seed0.mean(), 2),
          "seed0 F1", round(g.f1_seed0.mean(), 3), "mean", round(g.f1_mean.mean(), 3))
