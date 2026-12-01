#!/usr/bin/env python
"""Probe which checkpoint / pooling reproduces the stored vectors, on a small subset (CPU, login node).
For N images of a stored file, compute candidate embeddings and report cosine to the stored vector of the same
dicom_id (mean over images) plus best single-scale residual. Aggregates only.
"""
import os, sys, glob, argparse, time
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True, choices=["vit32-cls", "vit32-gap", "medsiglip", "rad-dino"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--candidates", default="")
a = ap.parse_args()
PAT = {"vit32-cls": ("vit-base-patch32-224-embeddings", "data_type9_*_cls_embedding.parquet"),
       "vit32-gap": ("vit-base-patch32-224-embeddings", "data_type9_*_gap_embedding.parquet"),
       "medsiglip": ("medsiglip-448-embeddings", "data_type9_*.parquet"),
       "rad-dino": ("rad-dino-embeddings", "data_type9_*.parquet")}
d, pat = PAT[a.target]
df = pd.read_parquet(sorted(glob.glob(f"{ROOT}/{d}/20-seeds/seed_{a.seed}/{pat}"))[0])
df = df.head(a.n * 2)
paths = [f"{IMG}/p{str(r.subject_id)[:2]}/p{r.subject_id}/s{r.study_id}/{r.dicom_id}.jpg" for r in df.itertuples()]
ok = [i for i, p in enumerate(paths) if os.path.exists(p)][: a.n]
S = np.stack(df["embedding"].iloc[ok].to_numpy()).astype(np.float64)
ims = [Image.open(paths[i]).convert("RGB") for i in ok]
print(f"target={a.target} seed={a.seed} n={len(ok)} stored norm={np.linalg.norm(S,axis=1).mean():.2f} dim={S.shape[1]}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev)
_from = {}
def _load(cls, ck):
    return cls.from_pretrained(ck, dtype=torch.float32).eval().to(dev).to(dev)
def report(name, E):
    if torch.is_tensor(E):
        E = E.detach().float().cpu().numpy()
    E = np.asarray(E, dtype=np.float64)
    if E.shape[1] != S.shape[1]:
        print(f"  {name:45s} dim {E.shape[1]} != {S.shape[1]}"); return
    cos = (E * S).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(S, axis=1))
    sc = (E * S).sum() / (E * E).sum(); resid = np.linalg.norm(S - sc * E) / np.linalg.norm(S)
    # L2-normalised stored? compare to unit-norm version
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    print(f"  {name:45s} cos={cos.mean():.4f} min={cos.min():.4f} norm_new={np.linalg.norm(E,axis=1).mean():8.2f} scale={sc:.3f} resid={resid:.3f}", flush=True)

from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel, CLIPImageProcessor, SiglipVisionModel, SiglipImageProcessor, ViTModel, ViTImageProcessor
cands = a.candidates.split(",") if a.candidates else {
    "vit32-cls": ["google/vit-base-patch32-224-in21k", "google/vit-base-patch32-384", "openai/clip-vit-base-patch32", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"],
    "vit32-gap": ["google/vit-base-patch32-224-in21k", "google/vit-base-patch32-384", "openai/clip-vit-base-patch32", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"],
    "medsiglip": ["google/medsiglip-448", "google/siglip-so400m-patch14-384", "google/siglip-so400m-patch14-224", "google/siglip2-so400m-patch14-384"],
    "rad-dino": ["microsoft/rad-dino", "facebook/dinov2-base"],
}[a.target]

with torch.no_grad():
    for ck in cands:
        t0 = time.time()
        try:
            if "clip" in ck.lower() and "siglip" not in ck.lower():
                proc = CLIPImageProcessor.from_pretrained(ck); m = CLIPVisionModel.from_pretrained(ck, dtype=torch.float32).eval().to(dev)
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev); o = m(pixel_values=px, output_hidden_states=True)
                report(f"{ck} pooler(post_ln CLS)", o.pooler_output); report(f"{ck} tok0(pre_ln)", o.last_hidden_state[:, 0])
                hs = torch.stack(o.hidden_states[-4:])[:, :, 1:, :]; report(f"{ck} gap_last4", hs.mean(0).mean(1)); report(f"{ck} gap_lastlayer", o.last_hidden_state[:, 1:].mean(1))
                # projected image embeds (512) will not match dim 768; skip
            elif "siglip" in ck.lower():
                proc = SiglipImageProcessor.from_pretrained(ck); m = SiglipVisionModel.from_pretrained(ck, dtype=torch.float32).eval().to(dev)
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev); o = m(pixel_values=px, output_hidden_states=True)
                report(f"{ck} pooler(attn-pool head)", o.pooler_output); report(f"{ck} tok0", o.last_hidden_state[:, 0]); report(f"{ck} mean", o.last_hidden_state.mean(1))
                report(f"{ck} mean_prenorm", o.hidden_states[-1].mean(1)); report(f"{ck} tok0_prenorm", o.hidden_states[-1][:, 0])
                report(f"{ck} gap_last4", torch.stack(o.hidden_states[-4:]).mean(0).mean(1))
            elif "dino" in ck.lower():
                proc = AutoImageProcessor.from_pretrained(ck); m = AutoModel.from_pretrained(ck, dtype=torch.float32).eval().to(dev)
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev); o = m(pixel_values=px, output_hidden_states=True)
                report(f"{ck} pooler(CLS post-ln)", o.pooler_output); report(f"{ck} patch_mean(post-ln)", o.last_hidden_state[:, 1:].mean(1)); report(f"{ck} all_mean(post-ln)", o.last_hidden_state.mean(1))
                report(f"{ck} cls_prenorm", o.hidden_states[-1][:, 0]); report(f"{ck} patch_mean_prenorm", o.hidden_states[-1][:, 1:].mean(1)); report(f"{ck} gap_last4", torch.stack(o.hidden_states[-4:])[:, :, 1:, :].mean(0).mean(1))
                report(f"{ck} cls+patchmean concat/2?", (o.pooler_output + o.last_hidden_state[:, 1:].mean(1)) / 2)
            else:
                proc = ViTImageProcessor.from_pretrained(ck); m = ViTModel.from_pretrained(ck, dtype=torch.float32).eval().to(dev)
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev); o = m(pixel_values=px, output_hidden_states=True)
                report(f"{ck} cls(post-ln)", o.last_hidden_state[:, 0]); report(f"{ck} pooler(tanh)", o.pooler_output); report(f"{ck} cls_prenorm", o.hidden_states[-1][:, 0])
                hs = torch.stack(o.hidden_states[-4:])[:, :, 1:, :]; report(f"{ck} gap_last4(prenorm)", hs.mean(0).mean(1)); report(f"{ck} gap_lastlayer(post-ln)", o.last_hidden_state[:, 1:].mean(1))
                report(f"{ck} all_mean(post-ln)", o.last_hidden_state.mean(1))
                # grayscale input variant
                px2 = proc(images=[im.convert("L").convert("RGB") for im in ims], return_tensors="pt")["pixel_values"].to(dev); o2 = m(pixel_values=px2)
                report(f"{ck} cls(post-ln) gray", o2.last_hidden_state[:, 0])
            print(f"  [{ck} {time.time()-t0:.0f}s]", flush=True)
        except Exception as e:
            print(f"  FAIL {ck}: {type(e).__name__} {str(e)[:150]}", flush=True)
