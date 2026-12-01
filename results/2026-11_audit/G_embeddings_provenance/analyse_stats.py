"""Check G(c) analysis: flag seeds whose DT9 stats sit outside the range of seeds 1-19, and correlate
per-seed stats with stored QSVM F1 (master_long.csv) for MedSigLIP q8 and RAD-DINO q16.
Usage: python -I analyse_stats.py <seed_file_stats.csv> <master_long.csv> <out_dir>"""
import os
import sys

import numpy as np
import pandas as pd

st, ml, out = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), sys.argv[3]
st = st[st.data_type == 9]
STATS = ["rows", "cols", "size_bytes", "pos_rate", "l2_mean", "l2_std", "dim_std_mean", "emb_mean",
         "evr_pc1", "evr_cum4", "evr_cum8", "evr_cum16", "frac_overlap_seed0"]
pd.set_option("display.width", 250)
flags = []
for enc, g in st.groupby("encoder"):
    g = g.set_index("seed").sort_index()
    print(f"\n=== {enc} DT9 per-seed stats (seeds 0-9 shown)")
    print(g.loc[g.index < 10, ["rows", "cols", "size_bytes", "created_by", "pos_rate", "l2_mean", "l2_std",
                               "dim_std_mean", "evr_pc1", "evr_cum8", "evr_cum16", "n_overlap_seed0",
                               "overlap_max_abs_diff"]].to_string())
    for s in g.index:
        rest = g.drop(s)
        for c in STATS:
            if c not in g or g[c].isna().all() or c == "frac_overlap_seed0":
                continue
            v, lo, hi = g.loc[s, c], rest[c].min(), rest[c].max()
            sd = rest[c].std()
            if (v < lo or v > hi) and sd > 0 and abs(v - rest[c].mean()) / sd > 3:
                flags.append({"encoder": enc, "seed": s, "stat": c, "value": v, "others_min": lo,
                              "others_max": hi, "z": (v - rest[c].mean()) / sd})
fl = pd.DataFrame(flags)
fl.to_csv(os.path.join(out, "outlier_flags_dt9.csv"), index=False)
print("\n=== flags (outside other seeds' range and |z| > 3)")
print(fl.to_string(index=False) if len(fl) else "none")

rows = []
for enc, model, q in [("medsiglip-448", "medsiglip-448", 8), ("rad-dino", "rad-dino", 16)]:
    f = ml[(ml.method == "qsvm") & (ml.model == model) & (ml.n_params == q)].set_index("seed").test_f1
    g = st[st.encoder == enc].set_index("seed")
    j = g.join(f.rename("f1"), how="inner")
    for c in ["pos_rate", "l2_mean", "l2_std", "dim_std_mean", "evr_pc1", "evr_cum8", "evr_cum16", "frac_overlap_seed0"]:
        x = j[c].astype(float)
        r_all = np.corrcoef(x, j.f1)[0, 1] if x.std() > 0 else np.nan
        x1 = j.drop(0)
        r_ex0 = np.corrcoef(x1[c].astype(float), x1.f1)[0, 1] if x1[c].std() > 0 else np.nan
        rows.append({"encoder": enc, "q": q, "stat": c, "pearson_r_seeds0to9": r_all, "pearson_r_seeds1to9": r_ex0,
                     "seed1": j.loc[1, c], "seed5": j.loc[5, c], "seeds_2to9_mean": j.drop([0, 1, 5])[c].mean(),
                     "seed0": j.loc[0, c]})
    print(f"\n=== {enc} q{q}: per-seed F1 with stats")
    print(j[["f1", "pos_rate", "l2_mean", "dim_std_mean", "evr_pc1", "evr_cum8", "n_overlap_seed0"]].round(4).to_string())
co = pd.DataFrame(rows)
co.to_csv(os.path.join(out, "f1_vs_seed_stats.csv"), index=False)
print("\n", co.round(3).to_string(index=False))
