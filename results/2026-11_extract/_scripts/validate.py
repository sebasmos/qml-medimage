#!/usr/bin/env python
"""K step 3: validate the extracted parquets of one encoder folder (all seeds, all variants).

Per seed x variant: rows written vs reference rows (medsiglip-448-embeddings-v2 seed s), missing images, dim, norm mean/sd,
value range, schema identical to the reference (49 columns, embedding list<double>), dicom_ids and order equal to the
reference minus the missing images, label column identical to the reference, and the cross-seed consistency test: for the
images that seed s shares with seed 0 (6-8 % of the rows), cosine / L2 between the seed-s and the seed-0 vector of the same
image (expect cosine >= 0.9999: same model, fp32, possibly different GPU).  Writes validation.csv (aggregates only).
Exit code 1 if any seed fails (schema, ids, order, label, or shared-image cosine mean < 0.999).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
REF = f"{ROOT}/medsiglip-448-embeddings-v2/20-seeds"


def load(fn):
    df = pd.read_parquet(fn)
    df["dicom_id"] = df["dicom_id"].astype(str)
    E = np.stack(df["embedding"].values).astype(np.float64)
    return df, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="e.g. vit-base-patch32-224-in21k-embeddings")
    ap.add_argument("--seeds", default=",".join(map(str, range(20))))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    base = f"{ROOT}/{a.folder}/20-seeds"
    ref_cols = pq.read_schema(sorted(glob.glob(f"{REF}/seed_0/data_type9_*.parquet"))[0]).names
    import re

    def variant_of(fn):
        m = re.match(r"data_type9_n\d+(?:_(\w+)_embedding)?\.parquet$", os.path.basename(fn))
        return None if m is None else (m.group(1) or "embedding")

    def files(sd, v):
        return [f for f in glob.glob(f"{sd}/data_type9_*.parquet") if variant_of(f) == v]

    variants = sorted({variant_of(f) for f in glob.glob(f"{base}/seed_*/data_type9_*.parquet") if variant_of(f)})
    print("variants:", variants)
    rows, fail = [], []
    seed0 = {}
    for v in variants:
        fns = files(f"{base}/seed_0", v)
        if fns:
            d0, E0 = load(fns[0])
            seed0[v] = (pd.Series(np.arange(len(d0)), index=d0["dicom_id"]), E0)
    for s in seeds:
        sd = f"{base}/seed_{s}"
        prov = json.load(open(f"{sd}/provenance.json")) if os.path.exists(f"{sd}/provenance.json") else {}
        ref_fn = sorted(glob.glob(f"{REF}/seed_{s}/data_type9_*.parquet"))[0]
        ref = pd.read_parquet(ref_fn, columns=[c for c in ref_cols if c != "embedding"])
        ref["dicom_id"] = ref["dicom_id"].astype(str)
        for v in variants:
            fns = files(sd, v)
            if not fns:
                print(f"seed {s} {v}: no parquet yet"); continue
            df, E = load(fns[0])
            nrm = np.linalg.norm(E, axis=1)
            ids_ok = set(df["dicom_id"]).issubset(set(ref["dicom_id"]))
            order_ok = bool((ref[ref["dicom_id"].isin(set(df["dicom_id"]))]["dicom_id"].values == df["dicom_id"].values).all())
            rr = ref.set_index("dicom_id").loc[df["dicom_id"]]
            label_ok = bool((rr["new_insurance_type"].values == df["new_insurance_type"].values).all())
            meta_ok = all(((rr[c].values == df[c].values) | (pd.isna(rr[c].values) & pd.isna(df[c].values))).all() for c in ref.columns if c != "dicom_id")
            r = dict(encoder=prov.get("encoder"), seed=s, variant=v, file=os.path.basename(fns[0]), n_rows=len(df), n_ref=len(ref), n_missing_images=prov.get("n_images_missing", len(ref) - len(df)),
                     dim=E.shape[1], norm_mean=nrm.mean(), norm_std=nrm.std(), mean_abs_dim_mean=np.abs(E.mean(0)).mean(), mean_dim_std=E.std(0).mean(),
                     vmin=E.min(), vmax=E.max(), n_nonfinite=int((~np.isfinite(E)).sum()),
                     schema_ok=(pq.read_schema(fns[0]).names == ref_cols), emb_dtype=str(pq.read_schema(fns[0]).field("embedding").type),
                     ids_subset_of_ref=ids_ok, order_matches_ref=order_ok, label_match_ref=label_ok, meta_match_ref=meta_ok,
                     pos_frac=float((df["new_insurance_type"] == "Private").mean()),
                     revision=prov.get("revision"), library=prov.get("library"), gpu=prov.get("gpu"), slurm_job=prov.get("slurm_job"), t_extract_s=prov.get("t_extract_s"))
            if s != 0 and v in seed0:
                s0, E0 = seed0[v]
                sh = df["dicom_id"].isin(s0.index).values
                if sh.sum():
                    A, B = E[sh], E0[s0.loc[df["dicom_id"][sh]].values]
                    c = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
                    r.update(n_shared_seed0=int(sh.sum()), cos_seed0_mean=c.mean(), cos_seed0_min=c.min(), l2_seed0_mean=np.linalg.norm(A - B, axis=1).mean())
                    if c.mean() < 0.999:
                        fail.append((s, v, "cos"))
            if not (r["schema_ok"] and ids_ok and order_ok and label_ok and meta_ok) or r["n_nonfinite"]:
                fail.append((s, v, "schema/ids/order/label/meta/nonfinite"))
            rows.append(r)
            print(f"seed {s:2d} {v:9s}: n={len(df)} (ref {len(ref)}, missing {r['n_missing_images']}) dim={E.shape[1]} norm {nrm.mean():.3f}+-{nrm.std():.3f} "
                  f"schema={r['schema_ok']} ids={ids_ok} order={order_ok} label={label_ok} meta={meta_ok} "
                  f"shared0={r.get('n_shared_seed0', '-')} cos0={r.get('cos_seed0_mean', float('nan')):.6f} (min {r.get('cos_seed0_min', float('nan')):.6f})", flush=True)
    V = pd.DataFrame(rows)
    V.to_csv(a.out, index=False)
    print(f"\nwrote {a.out} ({len(V)} rows); failures: {fail or 'none'}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
