#!/usr/bin/env python
"""Step 2: re-extract MIMIC-CXR embeddings for one encoder and one seed (data_type9 rows).

Recipe (model cards; the dataset card does not state preprocessing):
  medsiglip : google/medsiglip-448, AutoProcessor (resize 448x448 bilinear, rescale 1/255,
              normalize mean=std=0.5). Variants saved: pooler (attention-pool head =
              get_image_features, 1152), tok0 (last_hidden_state[:,0], 1152), mean (patch mean).
  rad-dino  : microsoft/rad-dino, AutoImageProcessor (resize short side 518, center crop 518,
              ImageNet mean/std). Variants: pooler (= CLS token after layernorm, 768), mean (patch mean).
  vit32     : google/vit-base-patch32-224-in21k, ViTImageProcessor (resize 224x224, mean=std=0.5).
              Variants: cls (last_hidden_state[:,0]), pooler (tanh dense head),
              gap (mean over last-4-layer patch tokens, as described in the dataset card).
Images: /orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/p<xx>/p<subject>/s<study>/<dicom>.jpg,
converted to RGB. No patient-level data is printed.
"""
import os, sys, glob, time, argparse, json
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
STORED = {
    "medsiglip": ("medsiglip-448-embeddings", "data_type9_*.parquet"),
    "rad-dino": ("rad-dino-embeddings", "data_type9_*.parquet"),
    "vit32": ("vit-base-patch32-224-embeddings", "data_type9_*_cls_embedding.parquet"),
    "siglip384": ("medsiglip-448-embeddings", "data_type9_*.parquet"),   # what stored seeds 1-19 actually are
}
CKPT = {"medsiglip": "google/medsiglip-448", "rad-dino": "microsoft/rad-dino", "vit32": "google/vit-base-patch32-224-in21k",
        "siglip384": "google/siglip-so400m-patch14-384"}

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", required=True, choices=list(CKPT))
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

outdir = f"{W}/embeddings/{a.encoder}/seed_{a.seed}"
if not a.limit and os.path.exists(f"{outdir}/provenance.json"):
    print(f"[{a.encoder} seed {a.seed}] already done ({outdir}/provenance.json exists), skipping", flush=True)
    sys.exit(0)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
d, pat = STORED[a.encoder]
src = sorted(glob.glob(f"{ROOT}/{d}/20-seeds/seed_{a.seed}/{pat}"))[0]
df = pd.read_parquet(src)
meta_cols = [c for c in df.columns if c != "embedding"]
if a.limit:
    df = df.head(a.limit)
print(f"[{a.encoder} seed {a.seed}] stored file {os.path.basename(src)} rows={len(df)} cols={len(df.columns)}", flush=True)

def img_path(r):
    s = str(r["subject_id"]); st = str(r["study_id"]); dc = str(r["dicom_id"])
    return f"{IMG}/p{s[:2]}/p{s}/s{st}/{dc}.jpg"

paths = [img_path(r) for _, r in df.iterrows()]
exists = np.array([os.path.exists(p) for p in paths])
print(f"  images found: {exists.sum()} / {len(paths)}", flush=True)
if exists.sum() == 0:
    sys.exit("no images found; check IMG root")

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  device={dev} torch={torch.__version__}", flush=True)
from transformers import AutoModel, AutoImageProcessor, SiglipImageProcessor, SiglipVisionModel
import transformers
ck = CKPT[a.encoder]
if a.encoder in ("medsiglip", "siglip384"):
    proc = SiglipImageProcessor.from_pretrained(ck)
    model = SiglipVisionModel.from_pretrained(ck, dtype=torch.float32).to(dev).eval()
    vision = model
else:
    proc = AutoImageProcessor.from_pretrained(ck)
    model = AutoModel.from_pretrained(ck, dtype=torch.float32).to(dev).eval()
    vision = model
try:
    from huggingface_hub import snapshot_download
    rev = os.path.basename(snapshot_download(ck, local_files_only=True))
except Exception:
    rev = getattr(model.config, "_commit_hash", None)
print(f"  checkpoint={ck} revision={rev} transformers={transformers.__version__}", flush=True)
try:
    print("  processor:", json.dumps({k: v for k, v in proc.image_processor.to_dict().items() if k in ('size','crop_size','do_center_crop','do_resize','resample','image_mean','image_std','do_normalize','do_rescale','rescale_factor')} if hasattr(proc,'image_processor') else {k: v for k, v in proc.to_dict().items() if k in ('size','crop_size','do_center_crop','do_resize','resample','image_mean','image_std','do_normalize','do_rescale','rescale_factor')}, default=str), flush=True)
except Exception as e:
    print("  processor dict failed", e)

variants = {}
def add(name, t):
    variants.setdefault(name, []).append(t.float().cpu().numpy())

t0 = time.time()
idx = np.where(exists)[0]
with torch.no_grad():
    for b in range(0, len(idx), a.batch):
        bi = idx[b:b + a.batch]
        ims = [Image.open(paths[i]).convert("RGB") for i in bi]
        if a.encoder in ("medsiglip", "siglip384"):
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            out = vision(pixel_values=px, output_hidden_states=False)
            add("pooler", out.pooler_output)
            add("tok0", out.last_hidden_state[:, 0])
            add("mean", out.last_hidden_state.mean(1))
        elif a.encoder == "rad-dino":
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            out = vision(pixel_values=px)
            add("pooler", out.pooler_output)              # CLS token (layernormed)
            add("mean", out.last_hidden_state[:, 1:].mean(1))
            add("tok0_raw", out.last_hidden_state[:, 0])
        else:
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            out = vision(pixel_values=px, output_hidden_states=True)
            add("cls", out.last_hidden_state[:, 0])        # final layernormed CLS
            add("pooler", out.pooler_output)
            hs = torch.stack(out.hidden_states[-4:])[:, :, 1:, :]  # [4,B,49,768] pre-final-layernorm
            add("gap", hs.mean(0).mean(1))
            add("gap_lastlayer", out.last_hidden_state[:, 1:].mean(1))
            add("cls_prenorm", out.hidden_states[-1][:, 0])
        if (b // a.batch) % 10 == 0:
            print(f"  {b + len(bi)}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)

outdir = f"{W}/embeddings/{a.encoder}/seed_{a.seed}"
os.makedirs(outdir, exist_ok=True)
base = df.iloc[idx][meta_cols].reset_index(drop=True)
for name, chunks in variants.items():
    E = np.concatenate(chunks, 0)
    out = base.copy()
    out["embedding"] = list(E.astype(np.float32))
    fn = f"{outdir}/data_type9_n{len(out)}_seed{a.seed}_{a.encoder}_{name}.parquet"
    out.to_parquet(fn, index=False)
    print(f"  saved {os.path.basename(fn)} shape={E.shape} norm_mean={np.linalg.norm(E,axis=1).mean():.3f}", flush=True)
json.dump(dict(encoder=a.encoder, seed=a.seed, checkpoint=ck, revision=rev, transformers=transformers.__version__, torch=torch.__version__,
               n_rows_stored=len(df), n_images_found=int(exists.sum()), variants=list(variants), date=time.strftime("%Y-%m-%d %H:%M"),
               device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "")),
          open(f"{outdir}/provenance.json", "w"), indent=1)
print(f"  done in {time.time() - t0:.0f}s", flush=True)
