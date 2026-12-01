#!/usr/bin/env python
"""J2 step 1: list the unique images over the 38 stored files (seeds 1-19 x types 5, 11), split into shards."""
import glob, os, json
import numpy as np, pandas as pd
ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J2_medsiglip_types5_11")
NSHARD = 10
frames, per = [], []
for t in (5, 11):
    for s in range(1, 20):
        f = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_{s}/data_type{t}_n*.parquet"))
        assert len(f) == 1, (s, t, f)
        d = pd.read_parquet(f[0], columns=["dicom_id", "subject_id", "study_id"])
        per.append((s, t, len(d)))
        frames.append(d)
u = pd.concat(frames).astype({"dicom_id": str})
u = u.drop_duplicates("dicom_id").sort_values("dicom_id").reset_index(drop=True)
u["path"] = [f"{IMG}/p{str(a)[:2]}/p{a}/s{b}/{c}.jpg" for a, b, c in zip(u.subject_id, u.study_id, u.dicom_id)]
u["exists"] = [os.path.exists(p) for p in u.path]
u["shard"] = np.arange(len(u)) % NSHARD
u.to_parquet(f"{W}/cache/unique_images.parquet", index=False)
print("files", len(per), "total rows", sum(r[2] for r in per))
print("unique images", len(u), "missing JPG", int((~u.exists).sum()))
for t in (5, 11):
    print("type", t, "rows", sum(r[2] for r in per if r[1] == t))
print("shards", NSHARD, u.groupby("shard").size().tolist())
