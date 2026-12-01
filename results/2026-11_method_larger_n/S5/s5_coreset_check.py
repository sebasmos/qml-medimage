#!/usr/bin/env python
"""S5: properties of the earlier study's coreset rows (seeds 0 to 4, data types 5, 9, 11) versus the pool, and of the S5 replications at N = 2,370.
Aggregates only.  Reports: Private fraction, has_pathology fraction, mean proxy-entropy percentile within the pool, mean pairwise Jaccard overlap
between seeds, and the overlap of each replication (type 9 GradMatch greedy, type 11 Uncertainty) with the earlier rows of the same type."""
import glob, os, sys, itertools
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s5_lib as L
enc = "rad-dino"
p_ = np.load(f"{L.WORK}/pool_{enc}.npz"); dic = p_["dicom_id"]; X = p_["X"].astype(np.float64); ins = p_["y"]; pth = np.load(f"{L.WORK}/labels.npz")["path"]
pool = np.arange(len(dic)); print("pool n", len(pool), "Private %.3f" % ins.mean(), "has_pathology %.3f" % pth.mean())
prob, Z = L.proxy_probs(X, pth, pool, 0); ent = -(prob * np.log(prob) + (1 - prob) * np.log(1 - prob)); pct = pd.Series(ent).rank(pct=True).values
rows = []; sets = {}
for t, nm in ((9, "GradMatch"), (11, "Uncertainty"), (5, "PathologyStratifiedClean")):
    S = []
    for s in range(5):
        f = glob.glob(f"{L.BASE}/{L.ENC_DIR[enc]}/20-seeds/seed_{s}/data_type{t}*.parquet")[0]
        ids = set(pd.read_parquet(f, columns=["dicom_id"]).dicom_id); ix = np.where(np.isin(dic, list(ids)))[0]; S.append(set(ix))
        rows.append(dict(source=f"earlier type {t} {nm} seed {s}", n=len(ix), private=ins[ix].mean(), has_pathology=pth[ix].mean(), entropy_pctile=pct[ix].mean()))
    sets[t] = S
    j = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(S, 2)])
    rows.append(dict(source=f"earlier type {t} {nm}: mean pairwise Jaccard over seeds 0-4", n=np.nan, private=j))
for nm, fn, t in (("GradMatch replication", "gm", 9), ("Uncertainty replication", "un", 11)):
    for d in range(3):
        pr, Zd = L.proxy_probs(X, pth, pool, d)
        sel = L.select_gradmatch(pr, Zd, pth, pool, 2370) if fn == "gm" else L.select_uncertainty(pr, pool, 2370)
        ov = np.mean([len(set(sel) & S) / len(S) for S in sets[t]])
        rows.append(dict(source=f"{nm} N=2370 draw {d}", n=len(sel), private=ins[sel].mean(), has_pathology=pth[sel].mean(), entropy_pctile=pct[sel].mean(), overlap_with_earlier_same_type=ov))
out = pd.DataFrame(rows); out.to_csv(f"{HERE}/coreset_check.csv", index=False); print(out.round(3).to_string())
