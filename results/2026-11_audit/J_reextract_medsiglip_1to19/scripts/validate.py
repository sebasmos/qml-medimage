#!/usr/bin/env python
"""J step 4: validate the re-extracted MedSigLIP parquets (seeds 1-19) against the stored seed-0 MedSigLIP file.

Per seed: rows, missing images, norm mean/std, per-dimension stats (mean |dim mean|, mean dim std, min/max value),
schema check against the stored seed-0 file, and on the images shared with stored seed 0 the cosine / L2 between
the new vector and the stored seed-0 vector (expect >= 0.9999). Also cosine vs the stored seed-s SigLIP vector
(expect ~0.14: different model) and vs H's medsiglip/pooler re-extraction of seeds 1 and 5 (expect ~1).
Writes validation.csv (aggregates only). Exit code 1 if any seed has mean shared cosine < 0.999.
"""
import os, sys, glob, json
import numpy as np, pandas as pd, pyarrow.parquet as pq

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19")
H = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else ",".join(map(str, range(1, 20)))).split(",")]

def load(fn):
    df = pd.read_parquet(fn)
    df["dicom_id"] = df["dicom_id"].astype(str)
    E = np.stack(df["embedding"].values).astype(np.float64)
    return df, E

def cos_rows(A, B):
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))

ref0_fn = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_0/data_type9_*.parquet"))[0]
ref_cols = pq.read_schema(ref0_fn).names
d0, E0 = load(ref0_fn)
s0 = pd.Series(np.arange(len(d0)), index=d0["dicom_id"])
n0 = np.linalg.norm(E0, axis=1)
rows = [dict(seed=0, source="stored seed 0 (reference)", n_rows=len(d0), n_stored=len(d0), n_missing_images=np.nan, norm_mean=n0.mean(), norm_std=n0.std(),
             mean_abs_dim_mean=np.abs(E0.mean(0)).mean(), mean_dim_std=E0.std(0).mean(), vmin=E0.min(), vmax=E0.max(), dim=E0.shape[1])]
fail = []
for s in seeds:
    fns = [f for f in glob.glob(f"{W}/embeddings/medsiglip/seed_{s}/data_type9_*.parquet") if not os.path.basename(f).startswith("limit")]
    if not fns:
        print(f"seed {s}: no parquet yet"); continue
    df, E = load(fns[0])
    done = json.load(open(f"{W}/embeddings/medsiglip/seed_{s}/done.json")) if os.path.exists(f"{W}/embeddings/medsiglip/seed_{s}/done.json") else {}
    st_fn = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_{s}/data_type9_*.parquet"))[0]
    ds, Es = load(st_fn)
    nrm = np.linalg.norm(E, axis=1)
    r = dict(seed=s, source=os.path.basename(fns[0]), n_rows=len(df), n_stored=len(ds), n_missing_images=len(ds) - len(df),
             norm_mean=nrm.mean(), norm_std=nrm.std(), mean_abs_dim_mean=np.abs(E.mean(0)).mean(), mean_dim_std=E.std(0).mean(),
             vmin=E.min(), vmax=E.max(), dim=E.shape[1],
             schema_ok=(pq.read_schema(fns[0]).names == ref_cols), emb_dtype=str(pq.read_schema(fns[0]).field("embedding").type),
             ids_subset_of_stored=set(df["dicom_id"]).issubset(set(ds["dicom_id"])),
             order_matches_stored=(ds[ds["dicom_id"].isin(set(df["dicom_id"]))]["dicom_id"].values == df["dicom_id"].values).all(),
             n_null_meta_cells=int(df.drop(columns=["embedding"]).isna().sum().sum()),
             n_meta_fallback=done.get("n_meta_fallback"),
             label_match_stored=bool((df["new_insurance_type"].values == ds.set_index("dicom_id").loc[df["dicom_id"], "new_insurance_type"].values).all()),
             pos_frac=float((df["new_insurance_type"] == "Private").mean()))
    # shared images with stored seed 0
    sh = df["dicom_id"].isin(s0.index).values
    if sh.sum():
        c = cos_rows(E[sh], E0[s0.loc[df["dicom_id"][sh]].values])
        l2 = np.linalg.norm(E[sh] - E0[s0.loc[df["dicom_id"][sh]].values], axis=1)
        r.update(n_shared_seed0=int(sh.sum()), cos_seed0_mean=c.mean(), cos_seed0_min=c.min(), cos_seed0_frac_below_0999=(c < 0.999).mean(), l2_seed0_mean=l2.mean())
        if c.mean() < 0.999:
            fail.append(s)
    # vs stored seed-s (SigLIP-384): should be ~0.14
    ss = pd.Series(np.arange(len(ds)), index=ds["dicom_id"])
    c2 = cos_rows(E, Es[ss.loc[df["dicom_id"]].values])
    r.update(cos_stored_seed_s_mean=c2.mean(), cos_stored_seed_s_max=c2.max())
    # vs H's re-extraction (seeds 1, 5)
    hf = glob.glob(f"{H}/embeddings/medsiglip/seed_{s}/data_type9_*_medsiglip_pooler.parquet")
    if hf:
        dh, Eh = load(hf[0]); sh_ = pd.Series(np.arange(len(dh)), index=dh["dicom_id"])
        m = df["dicom_id"].isin(sh_.index).values
        c3 = cos_rows(E[m], Eh[sh_.loc[df["dicom_id"][m]].values])
        r.update(n_shared_H=int(m.sum()), cos_H_mean=c3.mean(), cos_H_min=c3.min())
    r.update(gpu=done.get("gpu"), t_extract_s=done.get("t_extract_s"), slurm_job=done.get("slurm_job"))
    rows.append(r)
    print(f"seed {s:2d}: n={len(df)} (stored {len(ds)}, missing {len(ds)-len(df)}) norm {nrm.mean():.4f}+-{nrm.std():.4f} "
          f"shared0={r.get('n_shared_seed0')} cos0={r.get('cos_seed0_mean', np.nan):.6f} (min {r.get('cos_seed0_min', np.nan):.6f}) "
          f"cos_storedS={c2.mean():.4f} schema_ok={r['schema_ok']} nulls={r['n_null_meta_cells']}", flush=True)
V = pd.DataFrame(rows)
V.to_csv(f"{W}/validation.csv", index=False)
print(f"\nwrote validation.csv ({len(V)} rows); failures (mean shared cosine < 0.999): {fail or 'none'}")
sys.exit(1 if fail else 0)
