#!/usr/bin/env python
"""Step 1: per-encoder, per-seed statistics of the stored embeddings (aggregates only).

Writes stats_per_seed.csv, shared_id_consistency.csv (stored vectors of the same dicom_id
across seeds), schema_metadata.txt. No patient-level values are written.
"""
import os, sys, glob, re, json, hashlib, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.decomposition import PCA

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
ENC = {
    "medsiglip": ("medsiglip-448-embeddings", "data_type9_*.parquet"),
    "rad-dino": ("rad-dino-embeddings", "data_type9_*.parquet"),
    "vit32-cls": ("vit-base-patch32-224-embeddings", "data_type9_*_cls_embedding.parquet"),
    "vit32-gap": ("vit-base-patch32-224-embeddings", "data_type9_*_gap_embedding.parquet"),
}
LABEL = "new_insurance_type"

def find(enc, seed):
    d, pat = ENC[enc]
    fs = sorted(glob.glob(f"{ROOT}/{d}/20-seeds/seed_{seed}/{pat}"))
    assert len(fs) == 1, (enc, seed, fs)
    return fs[0]

def load(path):
    df = pd.read_parquet(path)
    if "embedding" in df.columns:
        X = np.stack(df["embedding"].to_numpy()).astype(np.float64)
        emb_cols = ["embedding"]
    else:
        emb_cols = [c for c in df.columns if re.fullmatch(r"(emb(edding)?_?)?\d+", str(c))]
        X = df[emb_cols].to_numpy(dtype=np.float64)
    return df, X, emb_cols

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

rows, cons, schema_lines = [], [], []
ref = {}
for enc in ENC:
    for seed in range(20):
        p = find(enc, seed)
        df, X, emb_cols = load(p)
        pf = pq.ParquetFile(p)
        meta = pf.schema_arrow.metadata or {}
        created_by = pf.metadata.created_by
        pandas_meta = meta.get(b"pandas", b"{}").decode()[:300]
        schema_lines.append(f"{enc} seed_{seed} {os.path.basename(p)} created_by={created_by} ncols={len(df.columns)} emb_cols={emb_cols[:3]}{'...' if len(emb_cols)>3 else ''} dtype={X.dtype} pandas_meta={pandas_meta}")
        if seed == 0:
            schema_lines.append(f"  columns: {list(df.columns)[:60]}")
        ids = set(df["dicom_id"].astype(str))
        norms = np.linalg.norm(X, axis=1)
        pca = PCA(n_components=16, random_state=0).fit(X)
        evr = pca.explained_variance_ratio_
        lab = df[LABEL].value_counts(dropna=False) if LABEL in df.columns else pd.Series(dtype=int)
        lab_str = ";".join(f"{k}={v}" for k, v in lab.items())
        # drop any ids with nan embeddings
        nan_rows = int(np.isnan(X).any(axis=1).sum())
        r = dict(encoder=enc, seed=seed, file=os.path.basename(p), mtime=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))),
                 n_rows=len(df), n_unique_dicom=len(ids), dim=X.shape[1], n_cols=len(df.columns), nan_rows=nan_rows,
                 label_balance=lab_str, label_frac_pos=(float((df[LABEL] == lab.index[0]).mean()) if len(lab) else np.nan), label_major=(str(lab.index[0]) if len(lab) else ""),
                 norm_mean=norms.mean(), norm_std=norms.std(), norm_min=norms.min(), norm_max=norms.max(),
                 dimmean_mean=X.mean(0).mean(), dimmean_absmean=np.abs(X.mean(0)).mean(), dimstd_mean=X.std(0).mean(),
                 global_min=X.min(), global_max=X.max(), frac_zero=float((X == 0).mean()),
                 evr1=evr[0], evr2=evr[1], evr3=evr[2], evr4=evr[3], evr_top16=evr.sum(),
                 evr_all16=";".join(f"{v:.4f}" for v in evr))
        if seed == 0:
            ref[enc] = (df.set_index(df["dicom_id"].astype(str)), X, ids)
            r["overlap_with_seed0"] = len(ids)
            # byte-compare with the top-level seed0 copy where it exists
            top = glob.glob(f"{ROOT}/{ENC[enc][0]}/data_type9_*seed0*{'_cls_embedding' if enc=='vit32-cls' else '_gap_embedding' if enc=='vit32-gap' else ''}.parquet")
            r["toplevel_seed0_md5_equal"] = (md5(top[0]) == md5(p)) if top else "n/a"
        else:
            df0, X0, ids0 = ref[enc]
            shared = sorted(ids & ids0)
            r["overlap_with_seed0"] = len(shared)
            r["toplevel_seed0_md5_equal"] = ""
            if shared:
                A = X[df["dicom_id"].astype(str).isin(shared).to_numpy()]
                dfi = df[df["dicom_id"].astype(str).isin(shared)].set_index(df["dicom_id"].astype(str)[df["dicom_id"].astype(str).isin(shared)])
                A = np.stack([X[i] for i in np.where(df["dicom_id"].astype(str).isin(shared))[0]])
                order_s = df["dicom_id"].astype(str)[df["dicom_id"].astype(str).isin(shared)].tolist()
                pos0 = {d: i for i, d in enumerate(df0.index)}
                B = np.stack([X0[pos0[d]] for d in order_s])
                cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
                l2 = np.linalg.norm(A - B, axis=1)
                cons.append(dict(encoder=enc, seed=seed, n_shared=len(shared), cos_mean=cos.mean(), cos_min=cos.min(),
                                 frac_cos_below_0_99=float((cos < 0.99).mean()), frac_cos_below_0_999=float((cos < 0.999).mean()),
                                 l2_mean=l2.mean(), l2_max=l2.max(), frac_exact_equal=float((l2 == 0).mean())))
        rows.append(r)
        print(f"{enc:10s} seed {seed:2d} n={len(df)} dim={X.shape[1]} norm={norms.mean():.3f}+-{norms.std():.3f} evr1={evr[0]:.3f} overlap0={r['overlap_with_seed0']} nan={nan_rows}", flush=True)

S = pd.DataFrame(rows)
S.to_csv(f"{W}/stats_per_seed.csv", index=False)
C = pd.DataFrame(cons)
C.to_csv(f"{W}/shared_id_consistency.csv", index=False)
with open(f"{W}/schema_metadata.txt", "w") as f:
    f.write("\n".join(schema_lines))

# outlier flags: seed whose value lies outside [min,max] of the other 19 seeds, per metric
print("\n== outlier flags (value outside range of the other seeds)")
flags = []
for enc, g in S.groupby("encoder"):
    for m in ["n_rows", "norm_mean", "norm_std", "dimstd_mean", "dimmean_absmean", "evr1", "evr_top16", "label_frac_pos"]:
        v = g.set_index("seed")[m].astype(float)
        for s in v.index:
            others = v.drop(s)
            if v[s] < others.min() or v[s] > others.max():
                z = (v[s] - others.mean()) / (others.std() + 1e-12)
                flags.append(dict(encoder=enc, seed=s, metric=m, value=v[s], others_min=others.min(), others_max=others.max(), z_vs_others=z))
F = pd.DataFrame(flags)
F.to_csv(f"{W}/outlier_flags.csv", index=False)
print(F[F.z_vs_others.abs() > 2.5].to_string() if len(F) else "none")
print("\n== shared-id consistency (stored seed s vs stored seed 0, same dicom_id)")
print(C.to_string())
