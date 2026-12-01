#!/usr/bin/env python
"""N5 extraction: embeddings of one shard (2,000 images) of the N5 cohort for rad-dino or medsiglip.

Pinned recipes (same as the stored files; K/J audit READMEs): fp32, torch.no_grad(), PIL .convert("RGB"), batch 32, stored float64.
  rad-dino : microsoft/rad-dino @ 110cbc18d5133582e320b43d53bf5c44e410c936, AutoImageProcessor (BitImageProcessor, short side 518
             bicubic, centre crop 518, mean .5307 std .2583) + AutoModel, pooler_output (768-d)
  medsiglip: google/medsiglip-448 @ 9cea28a1a1195f665105faa6e8544c112fd960a4, SiglipImageProcessor (448x448 bicubic, mean = std = .5)
             + SiglipVisionModel, pooler_output (1152-d)
Only the loading of images is parallelised (DataLoader workers run the checkpoint's own processor); values are unchanged.
--shard k : cohort rows with shard == k -> <OUT>/embeddings/<encoder>/shard_<k>.parquet (dicom_id, embedding), done.json updated.
--validate: first 200 images of the stored seed-0 type-9 parquet (also validates throughput); prints aggregate cosines only.
Images and embeddings stay on ORCD (PhysioNet DUA); no id is printed."""
import argparse, json, os, time, fcntl
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
STORE = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
OUT = os.path.expanduser("~/orcd/pool/n5_larger_n")
ENC = {
    "rad-dino": dict(mid="microsoft/rad-dino", rev="110cbc18d5133582e320b43d53bf5c44e410c936",
                     stored=f"{STORE}/rad-dino-embeddings/20-seeds/seed_0/data_type9_n2370_seed0_rad_dino.parquet"),
    "medsiglip": dict(mid="google/medsiglip-448", rev="9cea28a1a1195f665105faa6e8544c112fd960a4",
                      stored=f"{STORE}/medsiglip-448-embeddings-v2/20-seeds/seed_0/data_type9_n2371.parquet"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--encoder", required=True, choices=sorted(ENC))
ap.add_argument("--shard", type=int, default=-1)
ap.add_argument("--validate", action="store_true")
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()
spec = ENC[a.encoder]
odir = f"{OUT}/embeddings/{a.encoder}"
os.makedirs(odir, exist_ok=True)
fn = f"{odir}/shard_{a.shard}.parquet"
if not a.validate and os.path.exists(fn):
    print(f"[{a.encoder} shard {a.shard}] exists, skipping", flush=True); raise SystemExit

if a.validate:
    ref = pd.read_parquet(spec["stored"])
    ref["dicom_id"] = ref["dicom_id"].astype(str)
    paths = [f"{IMG}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg" for s, st, d in zip(ref["subject_id"], ref["study_id"], ref["dicom_id"])]
    ok = [i for i, p in enumerate(paths) if os.path.exists(p)][:200]
    paths = [paths[i] for i in ok]
    stored = np.stack([np.asarray(ref["embedding"].iloc[i], dtype=np.float64) for i in ok])
    ids = None
else:
    co = pd.read_parquet(f"{OUT}/cohort.parquet")
    co = co[co["shard"] == a.shard].reset_index(drop=True)
    ids = co["dicom_id"].astype(str).values
    paths = [f"{IMG}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg" for s, st, d in zip(co["subject_id"], co["study_id"], co["dicom_id"])]

from transformers import AutoImageProcessor, AutoModel, SiglipImageProcessor, SiglipVisionModel
t_load = time.time()
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 10:
    print("Blackwell GPU, torch build unsupported -> abort", flush=True); raise SystemExit(3)
if a.encoder == "rad-dino":
    proc = AutoImageProcessor.from_pretrained(spec["mid"], revision=spec["rev"])
    model = AutoModel.from_pretrained(spec["mid"], revision=spec["rev"], dtype=torch.float32).to(dev).eval()
else:
    proc = SiglipImageProcessor.from_pretrained(spec["mid"], revision=spec["rev"])
    model = SiglipVisionModel.from_pretrained(spec["mid"], revision=spec["rev"], dtype=torch.float32).to(dev).eval()
t_load = time.time() - t_load
print(f"device={dev} {torch.cuda.get_device_name(0) if dev == 'cuda' else ''} torch={torch.__version__} images={len(paths)} load_sec={t_load:.1f}", flush=True)


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(paths)
    def __getitem__(self, i): return Image.open(paths[i]).convert("RGB")


def collate(ims): return proc(images=ims, return_tensors="pt")["pixel_values"]


dl = torch.utils.data.DataLoader(DS(), batch_size=a.batch, shuffle=False, num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) - 1,
                                 collate_fn=collate, prefetch_factor=2)
chunks, t0 = [], time.time()
with torch.no_grad():
    for b, px in enumerate(dl):
        chunks.append(model(pixel_values=px.to(dev)).pooler_output.float().cpu().numpy())
        if b % 10 == 0:
            print(f"  batch {b} {time.time() - t0:.0f}s", flush=True)
E = np.concatenate(chunks).astype(np.float64)
t_ext = time.time() - t0
print(f"extracted {E.shape} in {t_ext:.1f}s = {len(E) / t_ext:.2f} img/s (excl. model load)", flush=True)
assert np.isfinite(E).all()

if a.validate:
    cos = (E * stored).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(stored, axis=1))
    res = dict(encoder=a.encoder, n=int(len(cos)), cos_mean=float(cos.mean()), cos_min=float(cos.min()), n_below_0_9999=int((cos < 0.9999).sum()),
               norm_new=float(np.linalg.norm(E, axis=1).mean()), norm_stored=float(np.linalg.norm(stored, axis=1).mean()),
               extract_sec=round(t_ext, 1), img_per_sec=round(len(E) / t_ext, 2), load_sec=round(t_load, 1),
               gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    print("VALIDATION", json.dumps(res), flush=True)
    json.dump(res, open(f"{odir}/validation.json", "w"))
else:
    df = pd.DataFrame({"dicom_id": ids, "embedding": list(E)})
    df.to_parquet(fn + ".tmp", index=False); os.replace(fn + ".tmp", fn)
    rec = dict(shard=a.shard, n=int(len(E)), extract_sec=round(t_ext, 1), load_sec=round(t_load, 1), img_per_sec=round(len(E) / t_ext, 2),
               gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", job=os.environ.get("SLURM_JOB_ID"))
    dj = f"{odir}/done.json"
    with open(f"{odir}/.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = json.load(open(dj)) if os.path.exists(dj) else {"shards": {}}
        d["shards"][str(a.shard)] = rec
        json.dump(d, open(dj, "w"), indent=1)
    print("DONE", json.dumps(rec), flush=True)
