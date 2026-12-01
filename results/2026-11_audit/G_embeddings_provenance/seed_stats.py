"""Check G(a)+(c): per-file provenance and aggregate embedding statistics.
AGGREGATES ONLY: no rows, ids or embeddings are written.
Usage: python -I seed_stats.py <dataset_root> <out_dir>
"""
import datetime as dt
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ENC = {"medsiglip-448": "*.parquet", "rad-dino": "*.parquet",
       "vit-base-patch32-224": "*cls_embedding.parquet"}
rows, evr_rows = [], []
ref = {}  # (enc, dt) -> (dicom_id -> embedding) of seed 0, kept in memory only


def load(fp):
    pf = pq.ParquetFile(fp)
    md = pf.schema_arrow.metadata or {}
    pmeta = json.loads(md.get(b"pandas", b"{}") or b"{}")
    df = pf.read().to_pandas()
    return pf, pmeta, df


for enc, pat in ENC.items():
    seeds = sorted(glob.glob(f"{root}/{enc}-embeddings/20-seeds/seed_*"),
                   key=lambda p: int(p.rsplit("_", 1)[1]))
    for sd in seeds:
        seed = int(sd.rsplit("_", 1)[1])
        for fp in sorted(glob.glob(os.path.join(sd, pat))):
            m = re.search(r"data_type(\d+)_n(\d+)", os.path.basename(fp))
            dtype, n_name = int(m.group(1)), int(m.group(2))
            pf, pmeta, df = load(fp)
            X = np.stack(df["embedding"].values).astype(np.float64)
            lab_col = next(c for c in ["new_insurance_type", "insurance", "insurance_type"] if c in df.columns)
            sub = df[[lab_col]].copy()
            ok = df[lab_col].notna().values
            le = LabelEncoder().fit(df.loc[ok, lab_col].astype(str))
            y = le.transform(df.loc[ok, lab_col].astype(str))
            vc = df[lab_col].astype(str).value_counts(dropna=False).to_dict()
            norms = np.linalg.norm(X, axis=1)
            Xs = StandardScaler().fit_transform(X[ok])
            evr = PCA(n_components=16).fit(Xs).explained_variance_ratio_
            ids = df["dicom_id"].astype(str).values
            rec = {
                "encoder": enc, "seed": seed, "data_type": dtype, "file": os.path.basename(fp),
                "size_bytes": os.path.getsize(fp),
                "mtime": dt.datetime.fromtimestamp(os.path.getmtime(fp)).isoformat(timespec="minutes"),
                "rows": len(df), "n_in_filename": n_name, "cols": df.shape[1],
                "has_dicom_path_col": "dicom_path" in df.columns,
                "created_by": pf.metadata.created_by,
                "pandas_version": pmeta.get("pandas_version"),
                "creator": json.dumps(pmeta.get("creator")),
                "emb_dim": X.shape[1], "emb_storage": str(pf.schema_arrow.field("embedding").type),
                "label_col": lab_col, "n_label_nan": int((~ok).sum()),
                "classes": "|".join(le.classes_), "pos_class": le.classes_[1],
                "pos_rate": float(y.mean()), "label_counts": json.dumps(vc),
                "dup_dicom_ids": int(pd.Series(ids).duplicated().sum()),
                "n_subjects": int(df["subject_id"].nunique()),
                "l2_mean": float(norms.mean()), "l2_std": float(norms.std()),
                "dim_std_mean": float(X.std(axis=0).mean()), "emb_mean": float(X.mean()),
                "evr_pc1": float(evr[0]), "evr_cum4": float(evr[:4].sum()),
                "evr_cum8": float(evr[:8].sum()), "evr_cum16": float(evr.sum()),
            }
            key = (enc, dtype)
            emb_by_id = dict(zip(ids, X))
            if seed == 0:
                ref[key] = emb_by_id
            r0 = ref.get(key)
            if r0 is not None:
                common = [i for i in emb_by_id if i in r0]
                rec["n_overlap_seed0"] = len(common)
                rec["frac_overlap_seed0"] = len(common) / len(ids)
                if common:
                    A = np.stack([emb_by_id[i] for i in common]); B = np.stack([r0[i] for i in common])
                    rec["overlap_max_abs_diff"] = float(np.abs(A - B).max())
                    cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
                    rec["overlap_cos_mean"] = float(cos.mean()); rec["overlap_cos_min"] = float(cos.min())
            rows.append(rec)
            evr_rows.append({"encoder": enc, "seed": seed, "data_type": dtype,
                             **{f"pc{k+1}": float(v) for k, v in enumerate(evr)}})
            print(enc, seed, dtype, len(df), flush=True)

pd.DataFrame(rows).to_csv(os.path.join(out, "seed_file_stats.csv"), index=False)
pd.DataFrame(evr_rows).to_csv(os.path.join(out, "pca_evr16.csv"), index=False)
print("done")
