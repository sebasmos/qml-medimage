#!/usr/bin/env python
"""Step 2b: re-extract the ViT-B/32 embeddings with the recipe identified by probe_timm_vit32.py:
timm `vit_base_patch32_224.augreg_in21k_ft_in1k` (HF hub timm/vit_base_patch32_224.augreg_in21k_ft_in1k),
timm eval transform (resize 248 bicubic, center crop 224, /255, mean = std = 0.5), fp32,
  cls  = forward_features(x)[:, 0]  (CLS token after the final LayerNorm)   -> matches *_cls_embedding
  gap  = mean over the last 4 blocks of the patch tokens (pre final norm), then over patches -> matches *_gap_embedding
Rows in the stored order; same metadata columns. Env: ~/orcd/pool/envs/qml-embed (timm 1.0.30).
"""
import os, sys, glob, time, json, argparse
import numpy as np, pandas as pd, torch, timm
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
MODEL = "vit_base_patch32_224.augreg_in21k_ft_in1k"
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
dev = "cuda" if torch.cuda.is_available() else "cpu"
src = sorted(glob.glob(f"{ROOT}/seed_{a.seed}/data_type9_*_cls_embedding.parquet"))[0]
df = pd.read_parquet(src); meta_cols = [c for c in df.columns if c != "embedding"]
paths = [f"{IMG}/p{str(r.subject_id)[:2]}/p{r.subject_id}/s{r.study_id}/{r.dicom_id}.jpg" for r in df.itertuples()]
exists = np.array([os.path.exists(p) for p in paths]); idx = np.where(exists)[0]
print(f"[vit32-timm seed {a.seed}] stored {os.path.basename(src)} rows={len(df)} images found {exists.sum()} device={dev}", flush=True)
m = timm.create_model(MODEL, pretrained=True, num_classes=0).eval().to(dev)
cfg = timm.data.resolve_data_config({}, model=m); tf = timm.data.create_transform(**cfg)
print("  data_config:", {k: cfg[k] for k in ("input_size", "interpolation", "mean", "std", "crop_pct", "crop_mode")}, flush=True)
try:
    from huggingface_hub import snapshot_download
    rev = os.path.basename(snapshot_download(f"timm/{MODEL}", local_files_only=True))
except Exception:
    rev = None
cls_out, gap_out = [], []
t0 = time.time()
with torch.no_grad():
    for b in range(0, len(idx), a.batch):
        bi = idx[b:b + a.batch]
        x = torch.stack([tf(Image.open(paths[i]).convert("RGB")) for i in bi]).to(dev)
        feats = []
        hooks = [blk.register_forward_hook(lambda mod, inp, out: feats.append(out)) for blk in m.blocks[-4:]]
        f = m.forward_features(x)
        for h in hooks: h.remove()
        npre = m.num_prefix_tokens
        cls_out.append(f[:, 0].float().cpu().numpy())
        gap_out.append(torch.stack([t[:, npre:] for t in feats]).mean(0).mean(1).float().cpu().numpy())
        if (b // a.batch) % 10 == 0:
            print(f"  {b + len(bi)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
outdir = f"{W}/embeddings/vit32-timm/seed_{a.seed}"; os.makedirs(outdir, exist_ok=True)
base = df.iloc[idx][meta_cols].reset_index(drop=True)
for name, chunks in [("cls", cls_out), ("gap", gap_out)]:
    E = np.concatenate(chunks, 0); out = base.copy(); out["embedding"] = list(E.astype(np.float32))
    fn = f"{outdir}/data_type9_n{len(out)}_seed{a.seed}_vit32-timm_{name}.parquet"; out.to_parquet(fn, index=False)
    print(f"  saved {os.path.basename(fn)} shape={E.shape} norm_mean={np.linalg.norm(E, axis=1).mean():.3f}", flush=True)
json.dump(dict(encoder="vit32-timm", seed=a.seed, checkpoint=f"timm/{MODEL}", revision=rev, timm=timm.__version__, torch=torch.__version__,
               preprocessing={k: str(cfg[k]) for k in ("input_size", "interpolation", "mean", "std", "crop_pct", "crop_mode")},
               n_rows_stored=len(df), n_images_found=int(exists.sum()), variants=["cls", "gap"], date=time.strftime("%Y-%m-%d %H:%M"), device=dev,
               gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "")), open(f"{outdir}/provenance.json", "w"), indent=1)
print(f"  done in {time.time() - t0:.0f}s", flush=True)
