#!/usr/bin/env python
"""J2 step 3 (CPU): assemble the data_type5 / data_type11 MedSigLIP files for seeds 1-19 from the per-image cache and validate.
Same rules as J (extract_medsiglip.py): rows = dicom_ids of the stored seed-s type-t parquet (stored order), JPG-less rows dropped,
49-column schema of the stored seed-0 type-t file, 48 metadata columns joined from the RAD-DINO seed-s type-t parquet on dicom_id
(fallback: the 14 metadata columns of the stored seed-s file), new_insurance_type from the stored seed-s file, embedding list<double>.
Writes embeddings/seed_<s>/<stored basename> + provenance_<type>.json and appends validation_types5_11.csv. Aggregates only."""
import os, glob, json, time, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J2_medsiglip_types5_11")
NSHARD = 10
u = pd.read_parquet(f"{W}/cache/unique_images.parquet")
ids, embs = [], []
shard_meta = []
for k in range(NSHARD):
    E = np.load(f"{W}/cache/emb_shard{k}.npy"); I = np.load(f"{W}/cache/emb_shard{k}_ids.npy", allow_pickle=True)
    assert len(E) == len(I); ids.append(I); embs.append(E)
    shard_meta.append(json.load(open(f"{W}/cache/shard_{k}.done.json")))
ids = np.concatenate(ids); embs = np.concatenate(embs).astype(np.float64)
assert len(set(ids)) == len(ids) == int(u.exists.sum()), (len(ids), int(u.exists.sum()))
pos = {d: i for i, d in enumerate(ids)}
revs = sorted({m["revision"] for m in shard_meta}); gpus = sorted({m["gpu"] for m in shard_meta})
jobs = sorted({m["slurm_job"] for m in shard_meta})
only = [int(x) for x in sys.argv[1:]]  # optional seed subset
rows = []
for t in (5, 11):
    ref0 = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_0/data_type{t}_n*.parquet"))[0]
    ref_schema = pq.read_schema(ref0); ref_cols = ref_schema.names; meta_cols = [c for c in ref_cols if c != "embedding"]
    r0 = pd.read_parquet(ref0, columns=["dicom_id", "embedding"]); r0["dicom_id"] = r0.dicom_id.astype(str)
    r0e = {d: np.asarray(e, dtype=np.float64) for d, e in zip(r0.dicom_id, r0.embedding)}
    for s in range(1, 20):
        if only and s not in only: continue
        src = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_{s}/data_type{t}_n*.parquet"))[0]
        rd = sorted(glob.glob(f"{ROOT}/rad-dino-embeddings/20-seeds/seed_{s}/data_type{t}_n*.parquet"))[0]
        outdir = f"{W}/embeddings/seed_{s}"; os.makedirs(outdir, exist_ok=True)
        outfn = f"{outdir}/{os.path.basename(src)}"
        df = pd.read_parquet(src.replace("", ""), columns=[c for c in pq.read_schema(src).names if c != "embedding"])
        df["dicom_id"] = df.dicom_id.astype(str); assert df.dicom_id.is_unique
        old_emb = pd.read_parquet(src, columns=["dicom_id", "embedding"]); old_emb["dicom_id"] = old_emb.dicom_id.astype(str)
        rdf = pd.read_parquet(rd, columns=[c for c in pq.read_schema(rd).names if c in meta_cols]); rdf["dicom_id"] = rdf.dicom_id.astype(str)
        rdf = rdf.drop_duplicates("dicom_id")
        meta = df[["dicom_id"]].merge(rdf, on="dicom_id", how="left")
        in_rd = meta["subject_id"].notna().values; n_fb = int((~in_rd).sum())
        for c in meta_cols:
            if c not in meta.columns: meta[c] = pd.Series([None] * len(meta), dtype=object)
            if n_fb and c in df.columns and c != "dicom_id":
                vals = meta[c].values.astype(object); fill = df[c].values[~in_rd]
                if c in ("StudyDate", "StudyTime"): fill = np.array([str(v) for v in fill], dtype=object)
                vals[~in_rd] = fill; meta[c] = vals
        meta["new_insurance_type"] = df["new_insurance_type"].values
        lab_mis = int((rdf.set_index("dicom_id").reindex(df.dicom_id)["new_insurance_type"].values[in_rd] != df["new_insurance_type"].values[in_rd]).sum())
        meta = meta[meta_cols]
        for c in ("subject_id", "study_id", "Rows", "Columns"): meta[c] = pd.to_numeric(meta[c]).astype("int64")
        assert (meta.subject_id.values == df.subject_id.values).all() and (meta.study_id.values == df.study_id.values).all()
        have = np.array([d in pos for d in df.dicom_id]); n_missing = int((~have).sum())
        keep = np.where(have)[0]
        E = embs[[pos[d] for d in df.dicom_id.values[keep]]]
        out = meta.iloc[keep].reset_index(drop=True).copy(); out["embedding"] = list(E); out = out[ref_cols]
        tbl = pa.Table.from_pandas(out, preserve_index=False)
        tbl = tbl.cast(ref_schema.remove_metadata()) if [f.name for f in tbl.schema] == ref_cols else tbl   # string, not large_string, as in the stored file
        schema_ok = [(f.name, str(f.type)) for f in tbl.schema] == [(f.name, str(f.type)) for f in ref_schema]
        pq.write_table(tbl, outfn)
        back = pq.read_schema(outfn); schema_file_ok = [(f.name, str(f.type)) for f in back] == [(f.name, str(f.type)) for f in ref_schema]
        nrm = np.linalg.norm(E, axis=1)
        sh = [i for i, d in enumerate(df.dicom_id.values[keep]) if d in r0e]
        cos0 = np.array([E[i] @ r0e[df.dicom_id.values[keep][i]] / (np.linalg.norm(E[i]) * np.linalg.norm(r0e[df.dicom_id.values[keep][i]])) for i in sh]) if sh else np.array([np.nan])
        l2 = np.array([np.linalg.norm(E[i] - r0e[df.dicom_id.values[keep][i]]) for i in sh]) if sh else np.array([np.nan])
        oe = old_emb.set_index("dicom_id").embedding
        oc = np.array([np.dot(E[j], np.asarray(oe[d], dtype=np.float64)) / (np.linalg.norm(E[j]) * np.linalg.norm(np.asarray(oe[d], dtype=np.float64))) for j, d in enumerate(df.dicom_id.values[keep][:300])])
        nulls = int(out.drop(columns="embedding").isna().sum().sum())
        rec = dict(seed=s, type=t, file=os.path.basename(outfn), rows=len(out), rows_stored=len(df), missing_jpg=n_missing,
                   norm_mean=float(nrm.mean()), norm_std=float(nrm.std()), n_shared_seed0=len(sh),
                   cos_seed0_mean=float(np.nanmean(cos0)), cos_seed0_min=float(np.nanmin(cos0)), l2_seed0_mean=float(np.nanmean(l2)),
                   cos_vs_stored_seed_s_mean=float(oc.mean()), schema_equals_stored_seed0=bool(schema_ok and schema_file_ok),
                   n_meta_from_raddino=int(in_rd.sum()), n_meta_fallback=n_fb, label_mismatch_vs_raddino=lab_mis, null_meta_cells=nulls)
        rows.append(rec)
        prov = dict(encoder="medsiglip", seed=s, data_type=t, checkpoint="google/medsiglip-448", revision=revs[0] if len(revs) == 1 else revs,
                    pooling="pooler_output (attention-pool head, 1152-d)",
                    preprocessing="SiglipImageProcessor: resize 448x448 bicubic (resample 3), rescale 1/255, mean=std=0.5; PIL convert RGB",
                    dtype="float32 compute, stored as float64 list<double>", batch=32, transformers=shard_meta[0]["transformers"], torch=shard_meta[0]["torch"],
                    env="/home/sebasmos/orcd/pool/envs/qml-embed", gpus=gpus, slurm_jobs=jobs,
                    stored_file=os.path.basename(src), n_rows_stored=len(df), n_images_missing=n_missing, n_rows=len(out),
                    n_meta_from_raddino=int(in_rd.sum()), n_meta_fallback=n_fb, label_mismatch_vs_raddino=lab_mis,
                    audit="J2_medsiglip_types5_11 (2026-11-01), follow-up of J_reextract_medsiglip_1to19",
                    reference=f"stored seed-0 MedSigLIP data_type{t} file (google/medsiglip-448)",
                    extraction="one embedding per unique dicom_id over the 38 files, cached, then assembled per file",
                    validation={k: rec[k] for k in ("n_shared_seed0", "cos_seed0_mean", "cos_seed0_min", "l2_seed0_mean", "norm_mean", "norm_std", "cos_vs_stored_seed_s_mean", "schema_equals_stored_seed0")},
                    date=time.strftime("%Y-%m-%d %H:%M"),
                    note="rows = dicom_ids of the stored seed-s type-t parquet (stored order), JPG-less rows dropped, 49-column schema of stored seed-0 type-t file; metadata from RAD-DINO seed-s type-t on dicom_id; fallback rows carry only the stored file's metadata columns")
        json.dump(prov, open(f"{outdir}/provenance_data_type{t}.json", "w"), indent=1)
        print(f"seed {s} type {t}: rows {len(out)}/{len(df)} norm {nrm.mean():.3f}+-{nrm.std():.3f} cos0 {np.nanmean(cos0):.6f} min {np.nanmin(cos0):.6f} (n={len(sh)}) schema {schema_ok and schema_file_ok}", flush=True)
pd.DataFrame(rows).to_csv(f"{W}/validation_types5_11.csv", index=False)
