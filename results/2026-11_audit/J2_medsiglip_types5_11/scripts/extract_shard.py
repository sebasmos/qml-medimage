#!/usr/bin/env python
"""J2 step 2: extract google/medsiglip-448 pooler_output for one shard of the unique images (recipe of J/H, unchanged).
Writes cache/emb_shard<k>.npy (float32, n x 1152, order of the shard rows in cache/unique_images.parquet) + shard_<k>.done.json.
Resumable: exits if the npy exists. No patient-level value printed."""
import os, sys, time, json, argparse
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J2_medsiglip_types5_11")
CKPT = "google/medsiglip-448"
ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, required=True); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
out = f"{W}/cache/emb_shard{a.shard}.npy"
if not a.limit and os.path.exists(out):
    print("exists, skipping"); sys.exit(0)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
u = pd.read_parquet(f"{W}/cache/unique_images.parquet")
u = u[(u.shard == a.shard) & u.exists].reset_index(drop=True)
if a.limit: u = u.head(a.limit)
print(f"shard {a.shard}: {len(u)} images", flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
import transformers
from transformers import SiglipImageProcessor, SiglipVisionModel
from huggingface_hub import snapshot_download
proc = SiglipImageProcessor.from_pretrained(CKPT)
model = SiglipVisionModel.from_pretrained(CKPT, dtype=torch.float32).to(dev).eval()
rev = os.path.basename(snapshot_download(CKPT, local_files_only=True))
print(f"device={dev} revision={rev} transformers={transformers.__version__} torch={torch.__version__}", flush=True)
from concurrent.futures import ThreadPoolExecutor
ex = ThreadPoolExecutor(4)
def load(p): return Image.open(p).convert("RGB")
chunks = []; t0 = time.time(); paths = u.path.tolist()
with torch.no_grad():
    for b in range(0, len(paths), a.batch):
        ims = list(ex.map(load, paths[b:b + a.batch]))
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
        chunks.append(model(pixel_values=px, output_hidden_states=False).pooler_output.float().cpu().numpy())
        if (b // a.batch) % 20 == 0: print(f"  {b + len(ims)}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
E = np.concatenate(chunks, 0).astype(np.float32)
nm = np.linalg.norm(E, axis=1)
if a.limit: out = f"{W}/cache/limit{a.limit}_shard{a.shard}.npy"
np.save(out, E)
np.save(out.replace(".npy", "_ids.npy"), u.dicom_id.values.astype(str))
json.dump(dict(shard=a.shard, n=int(len(E)), revision=rev, transformers=transformers.__version__, torch=torch.__version__,
               gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else ""), host=os.uname().nodename,
               slurm_job=os.environ.get("SLURM_JOB_ID", ""), norm_mean=float(nm.mean()), norm_std=float(nm.std()),
               t_extract_s=round(time.time() - t0, 1), date=time.strftime("%Y-%m-%d %H:%M")),
          open(f"{W}/cache/shard_{a.shard}.done.json" if not a.limit else f"{W}/cache/limit_done.json", "w"), indent=1)
print(f"saved n={len(E)} norm {nm.mean():.4f}+-{nm.std():.4f} in {time.time()-t0:.0f}s", flush=True)
