#!/usr/bin/env python
"""N5 cohort: 20,000 random MIMIC-CXR studies, one frontal (PA/AP) image each, CheXpert labels for Pleural Effusion
and Support Devices (1.0 -> 1; 0 or blank -> 0; -1 uncertain -> study dropped from the candidate pool).
Output stays on ORCD (ids!).  Only aggregates are printed."""
import os
import numpy as np
import pandas as pd

LAB = "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
OUT = os.path.expanduser("~/orcd/pool/n5_larger_n")
SEED, N, SHARD = 2026, 20000, 2000
os.makedirs(OUT, exist_ok=True)

meta = pd.read_csv(f"{LAB}/mimic-cxr-2.0.0-metadata.csv.gz", usecols=["dicom_id", "subject_id", "study_id", "ViewPosition"])
chex = pd.read_csv(f"{LAB}/mimic-cxr-2.0.0-chexpert.csv.gz", usecols=["subject_id", "study_id", "Pleural Effusion", "Support Devices"])
print("metadata rows", len(meta), "chexpert studies", len(chex))
print("view counts (top):", meta["ViewPosition"].value_counts().head(5).to_dict())
fr = meta[meta["ViewPosition"].isin(["PA", "AP"])].drop_duplicates("study_id", keep="first")   # first frontal dicom_id per study (file order)
print("studies with a frontal image:", len(fr))
df = fr.merge(chex, on=["subject_id", "study_id"], how="inner")
print("with CheXpert row:", len(df))
for c in ["Pleural Effusion", "Support Devices"]:
    print(f"  {c}: uncertain {(df[c] == -1).sum()}, positive {(df[c] == 1).sum()}, 0 {(df[c] == 0).sum()}, blank {df[c].isna().sum()}")
df = df[(df["Pleural Effusion"] != -1) & (df["Support Devices"] != -1)].copy()
print("after dropping studies uncertain on either label:", len(df))
df["pe"] = (df["Pleural Effusion"] == 1).astype(int)
df["sd"] = (df["Support Devices"] == 1).astype(int)
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)          # fixed-seed random order
keep, n_missing = [], 0
for i, (s, st, d) in enumerate(zip(df["subject_id"], df["study_id"], df["dicom_id"])):
    if os.path.exists(f"{IMG}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg"):
        keep.append(i)
        if len(keep) == N:
            break
    else:
        n_missing += 1
df = df.loc[keep].reset_index(drop=True)
assert len(df) == N, len(df)
print("images skipped (no JPG):", n_missing)
df["shard"] = np.arange(N) // SHARD                                          # prefix of any length is a random subset
df["ViewPosition"] = df["ViewPosition"].astype(str)
df[["dicom_id", "subject_id", "study_id", "pe", "sd", "shard", "ViewPosition"]].to_parquet(f"{OUT}/cohort.parquet", index=False)
print("cohort", len(df), "studies, patients", df["subject_id"].nunique(), "shards", df["shard"].nunique())
print("prevalence pleural effusion %.4f, support devices %.4f" % (df["pe"].mean(), df["sd"].mean()))
print("views:", df["ViewPosition"].value_counts().to_dict())
