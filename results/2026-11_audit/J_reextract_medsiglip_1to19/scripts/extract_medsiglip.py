#!/usr/bin/env python
"""J step 2: re-extract the MedSigLIP (google/medsiglip-448) embeddings for one seed, data_type9 rows.

Recipe copied from H_reextract_embeddings/scripts/extract_embeddings.py --encoder medsiglip (the one that
reproduced the stored seed-0 file at cosine 0.99999): SiglipImageProcessor of google/medsiglip-448 (resize
448x448 bicubic, /255, mean = std = 0.5), SiglipVisionModel fp32, torch.no_grad(), PIL .convert("RGB"),
batch 32, pooler_output (attention-pool head, 1152-d). Only the pooler variant is written here.

Output schema = the stored seed-0 MedSigLIP parquet (48 metadata columns + `embedding`, list<double>):
rows are the dicom_ids of the stored seed-s type-9 parquet, in the stored order; the 48 metadata columns are
joined from the RAD-DINO seed-s type-9 parquet on dicom_id (as the earlier agents did), and rows absent from
the RAD-DINO file fall back to the 14 metadata columns of the stored seed-s MedSigLIP file (the rest null).
`new_insurance_type` is always taken from the stored seed-s MedSigLIP file. A row whose JPG is missing is
left out (count logged, never the id). Writes <outdir>/<stored basename> and <outdir>/done.json.
Skips if the parquet already exists (resumable array). No patient-level value is printed.
"""
import os, sys, glob, time, argparse, json
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19")
CKPT = "google/medsiglip-448"

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

t_start = time.time()
src = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_{a.seed}/data_type9_*.parquet"))[0]
ref0 = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_0/data_type9_*.parquet"))[0]
rd = sorted(glob.glob(f"{ROOT}/rad-dino-embeddings/20-seeds/seed_{a.seed}/data_type9_*.parquet"))[0]
outdir = f"{W}/embeddings/medsiglip/seed_{a.seed}"
outfn = f"{outdir}/{os.path.basename(src)}"
if not a.limit and os.path.exists(outfn):
    print(f"[medsiglip seed {a.seed}] {os.path.basename(outfn)} exists, skipping", flush=True)
    sys.exit(0)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))

df = pd.read_parquet(src)
df["dicom_id"] = df["dicom_id"].astype(str)
assert df["dicom_id"].is_unique
if a.limit:
    df = df.head(a.limit)
import pyarrow.parquet as pq
ref_cols = pq.read_schema(ref0).names                      # 49 columns of the stored seed-0 file
meta_cols = [c for c in ref_cols if c != "embedding"]
print(f"[medsiglip seed {a.seed}] stored file {os.path.basename(src)} rows={len(df)} cols={len(df.columns)}; "
      f"target schema {len(ref_cols)} cols from {os.path.basename(ref0)}", flush=True)

# --- metadata: RAD-DINO seed-s file (49 metadata cols) joined on dicom_id, stored seed-s file as fallback
rdf = pd.read_parquet(rd, columns=[c for c in pq.read_schema(rd).names if c in meta_cols])
rdf["dicom_id"] = rdf["dicom_id"].astype(str)
rdf = rdf.drop_duplicates("dicom_id")
meta = df[["dicom_id"]].merge(rdf, on="dicom_id", how="left")
in_rd = meta["subject_id"].notna().values
n_fallback = int((~in_rd).sum())
for c in meta_cols:
    if c not in meta.columns:
        meta[c] = pd.Series([None] * len(meta), dtype=object)
    if n_fallback and c in df.columns and c != "dicom_id":
        vals = meta[c].values.astype(object)
        fill = df[c].values[~in_rd]
        if c in ("StudyDate", "StudyTime"):                # int64 / double in seeds 1-19, string in seed 0
            fill = np.array([str(v) for v in fill], dtype=object)
        vals[~in_rd] = fill
        meta[c] = vals
meta["new_insurance_type"] = df["new_insurance_type"].values            # label from the stored seed-s file
label_mismatch = int((rdf.set_index("dicom_id").reindex(df["dicom_id"])["new_insurance_type"].values[in_rd] != df["new_insurance_type"].values[in_rd]).sum())
meta = meta[meta_cols]
for c in ("subject_id", "study_id", "Rows", "Columns"):
    meta[c] = pd.to_numeric(meta[c]).astype("int64")
print(f"  metadata: {int(in_rd.sum())} rows from RAD-DINO seed {a.seed}, {n_fallback} fallback rows from the stored file; "
      f"label mismatches vs RAD-DINO: {label_mismatch}", flush=True)
assert (meta["subject_id"].values == df["subject_id"].values).all() and (meta["study_id"].values == df["study_id"].values).all()

def img_path(i):
    s = str(df["subject_id"].iloc[i]); st = str(df["study_id"].iloc[i]); dc = df["dicom_id"].iloc[i]
    return f"{IMG}/p{s[:2]}/p{s}/s{st}/{dc}.jpg"

paths = [img_path(i) for i in range(len(df))]
exists = np.array([os.path.exists(p) for p in paths])
n_missing = int((~exists).sum())
print(f"  images found: {exists.sum()} / {len(paths)} (missing {n_missing})", flush=True)
if exists.sum() == 0:
    sys.exit("no images found; check IMG root")

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  device={dev} torch={torch.__version__}", flush=True)
import transformers
from transformers import SiglipImageProcessor, SiglipVisionModel
proc = SiglipImageProcessor.from_pretrained(CKPT)
model = SiglipVisionModel.from_pretrained(CKPT, dtype=torch.float32).to(dev).eval()
try:
    from huggingface_hub import snapshot_download
    rev = os.path.basename(snapshot_download(CKPT, local_files_only=True))
except Exception:
    rev = getattr(model.config, "_commit_hash", None)
pdict = {k: v for k, v in proc.to_dict().items() if k in ('size', 'crop_size', 'do_center_crop', 'do_resize', 'resample', 'image_mean', 'image_std', 'do_normalize', 'do_rescale', 'rescale_factor')}
print(f"  checkpoint={CKPT} revision={rev} transformers={transformers.__version__}", flush=True)
print("  processor:", json.dumps(pdict, default=str), flush=True)

chunks = []
t0 = time.time()
idx = np.where(exists)[0]
with torch.no_grad():
    for b in range(0, len(idx), a.batch):
        bi = idx[b:b + a.batch]
        ims = [Image.open(paths[i]).convert("RGB") for i in bi]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
        out = model(pixel_values=px, output_hidden_states=False)
        chunks.append(out.pooler_output.float().cpu().numpy())
        if (b // a.batch) % 10 == 0:
            print(f"  {b + len(bi)}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)
t_extract = time.time() - t0
E = np.concatenate(chunks, 0).astype(np.float64)       # stored files are list<double>

os.makedirs(outdir, exist_ok=True)
out = meta.iloc[idx].reset_index(drop=True).copy()
out["embedding"] = list(E)
out = out[ref_cols]
if a.limit:
    outfn = f"{outdir}/limit{a.limit}_{os.path.basename(src)}"
out.to_parquet(outfn, index=False)
norms = np.linalg.norm(E, axis=1)
print(f"  saved {os.path.basename(outfn)} shape={E.shape} norm_mean={norms.mean():.4f} norm_std={norms.std():.4f}", flush=True)
done = dict(encoder="medsiglip", seed=a.seed, checkpoint=CKPT, revision=rev, pooling="pooler_output (attention-pool head, 1152-d)",
            preprocessing=pdict, dtype="float32 compute, stored as float64", batch=a.batch,
            transformers=transformers.__version__, torch=torch.__version__, env=os.environ.get("CONDA_PREFIX", ""),
            stored_file=os.path.basename(src), n_rows_stored=int(len(df)), n_images_found=int(exists.sum()), n_images_missing=n_missing,
            n_meta_from_raddino=int(in_rd.sum()), n_meta_fallback=n_fallback, label_mismatch_vs_raddino=label_mismatch,
            norm_mean=float(norms.mean()), norm_std=float(norms.std()), out_file=os.path.basename(outfn), n_cols=len(ref_cols),
            date=time.strftime("%Y-%m-%d %H:%M"), device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else ""),
            host=os.uname().nodename, slurm_job=os.environ.get("SLURM_JOB_ID", ""), t_extract_s=round(t_extract, 1), t_total_s=round(time.time() - t_start, 1))
if not a.limit:
    json.dump(done, open(f"{outdir}/done.json", "w"), indent=1)
print(f"  done in {time.time() - t_start:.0f}s", flush=True)
