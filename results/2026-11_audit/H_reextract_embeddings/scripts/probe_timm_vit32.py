#!/usr/bin/env python
"""Probe timm ViT-B/32 weight sets against the stored vit-base-patch32-224 CLS and GAP vectors (64-image subset).
Variants per model: cls (post final norm), cls_prenorm, patch_mean (post norm), gap_last4 (mean over the last 4 blocks'
patch tokens, pre-norm, as the dataset card describes), pre_logits (timm pooled head), and the same with the
HF-style preprocessing (resize 224 bilinear, mean=std=0.5) instead of timm's data config. Aggregates only.
"""
import os, sys, glob, argparse, time
import numpy as np, pandas as pd, torch, timm
from PIL import Image, ImageFile
from torchvision import transforms as T
ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=64)
ap.add_argument("--models", default="vit_base_patch32_224.augreg_in21k_ft_in1k,vit_base_patch32_224.augreg_in21k,vit_base_patch32_224.sam_in1k,vit_base_patch32_224.augreg_in1k,vit_base_patch32_clip_224.openai,vit_base_patch32_clip_224.laion2b,vit_base_patch32_224.orig_in21k")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dfc = pd.read_parquet(glob.glob(f"{ROOT}/seed_{a.seed}/data_type9_*_cls_embedding.parquet")[0]).head(a.n * 2)
dfg = pd.read_parquet(glob.glob(f"{ROOT}/seed_{a.seed}/data_type9_*_gap_embedding.parquet")[0]).set_index("dicom_id")
paths = [f"{IMG}/p{str(r.subject_id)[:2]}/p{r.subject_id}/s{r.study_id}/{r.dicom_id}.jpg" for r in dfc.itertuples()]
ok = [i for i, p in enumerate(paths) if os.path.exists(p)][: a.n]
S_cls = np.stack(dfc["embedding"].iloc[ok].to_numpy()).astype(np.float64)
S_gap = np.stack(dfg.loc[dfc["dicom_id"].iloc[ok], "embedding"].to_numpy()).astype(np.float64)
ims = [Image.open(paths[i]).convert("RGB") for i in ok]
print(f"timm {timm.__version__} torch {torch.__version__} device {dev} n={len(ok)} stored cls norm={np.linalg.norm(S_cls,axis=1).mean():.2f} gap norm={np.linalg.norm(S_gap,axis=1).mean():.2f}")

def rep(name, E, S, tag):
    E = E.detach().float().cpu().numpy().astype(np.float64)
    cos = (E * S).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(S, axis=1))
    sc = (E * S).sum() / (E * E).sum(); resid = np.linalg.norm(S - sc * E) / np.linalg.norm(S)
    flag = "  <== MATCH" if cos.mean() > 0.98 else ""
    print(f"  vs {tag}: {name:55s} cos={cos.mean():.4f} min={cos.min():.4f} norm_new={np.linalg.norm(E,axis=1).mean():8.2f} scale={sc:.3f} resid={resid:.3f}{flag}", flush=True)

hf_tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
with torch.no_grad():
    for name in a.models.split(","):
        t0 = time.time()
        try:
            m = timm.create_model(name, pretrained=True, num_classes=0).eval().to(dev)
            cfg = timm.data.resolve_data_config({}, model=m); tf = timm.data.create_transform(**cfg)
            print(f"[{name}] data_config: input {cfg['input_size']} interp {cfg['interpolation']} mean {tuple(round(x,3) for x in cfg['mean'])} std {tuple(round(x,3) for x in cfg['std'])} crop_pct {cfg.get('crop_pct')}")
            for tfname, tfm in [("timm_tf", tf), ("hf_tf", hf_tf)]:
                x = torch.stack([tfm(im) for im in ims]).to(dev)
                feats = []
                hooks = [b.register_forward_hook(lambda mod, inp, out: feats.append(out)) for b in m.blocks[-4:]]
                f = m.forward_features(x)  # post-norm tokens [B, 1+49, 768]
                for h in hooks: h.remove()
                npre = m.num_prefix_tokens
                rep(f"{name} {tfname} cls(post-norm)", f[:, 0], S_cls, "CLS")
                rep(f"{name} {tfname} cls_prenorm", feats[-1][:, 0], S_cls, "CLS")
                rep(f"{name} {tfname} pre_logits(head pool)", m.forward_head(f, pre_logits=True), S_cls, "CLS")
                rep(f"{name} {tfname} patch_mean(post-norm)", f[:, npre:].mean(1), S_gap, "GAP")
                rep(f"{name} {tfname} gap_last4(prenorm)", torch.stack([t[:, npre:] for t in feats]).mean(0).mean(1), S_gap, "GAP")
                rep(f"{name} {tfname} gap_last4_incl_cls(prenorm)", torch.stack(feats).mean(0).mean(1), S_gap, "GAP")
                rep(f"{name} {tfname} gap_last4(prenorm) vs CLS", torch.stack([t[:, npre:] for t in feats]).mean(0).mean(1), S_cls, "CLS")
                rep(f"{name} {tfname} cls(post-norm) vs GAP", f[:, 0], S_gap, "GAP")
            print(f"  [{name} {time.time()-t0:.0f}s]", flush=True)
        except Exception as e:
            print(f"  FAIL {name}: {type(e).__name__} {str(e)[:200]}", flush=True)
