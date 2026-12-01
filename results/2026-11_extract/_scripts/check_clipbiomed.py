#!/usr/bin/env python
"""K step 2 (encoder 3 pre-check): is the HF folder `clip-biomed-embeddings` (78 GB) BiomedCLIP?

Reads the first 64 rows of the downloaded clip-biomed seed-0 type-9 file (tmp/clipbiomed_stored/...), reports the per-row
shape of its `embedding` column, extracts the 64 same images with open_clip
hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (encode_image, 512-d), and compares: if the stored vectors
are 512-d, row-wise cosine; otherwise the dimensions do not match and no cosine is defined (we also report the cosine of the
64 x 64 Gram matrices, i.e. whether the stored features and BiomedCLIP's induce the same similarity structure, as a weak
check).  Writes clipbiomed_check.json (aggregates only).
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image

W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders")
IMG = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
N = 64

fn = glob.glob(f"{W}/tmp/clipbiomed_stored/clip-biomed-embeddings/20-seeds/seed_0/data_type9_*.parquet")[0]
pf = pq.ParquetFile(fn)
tab = pf.read_row_group(0, columns=["dicom_id", "subject_id", "study_id", "new_insurance_type", "embedding"]).slice(0, N).to_pandas()
tab["dicom_id"] = tab["dicom_id"].astype(str)
col = tab["embedding"]          # nested list<list<list<double>>> -> object arrays of arrays
S = np.stack([np.stack([np.stack(list(plane)) for plane in col.iloc[i]]) for i in range(N)]).astype(np.float64)
shape = S.shape[1:]
print("stored clip-biomed per-row shape:", shape, "rows in file:", pf.metadata.num_rows, "cols:", len(pf.schema_arrow.names))
ref0 = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_0/data_type9_*.parquet"))[0]
ids0 = pd.read_parquet(ref0, columns=["dicom_id"])["dicom_id"].astype(str)
same_ids = bool(set(pd.read_parquet(fn, columns=["dicom_id"])["dicom_id"].astype(str)) == set(ids0))

paths = [f"{IMG}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg" for s, st, d in zip(tab["subject_id"], tab["study_id"], tab["dicom_id"])]
ok = np.array([os.path.exists(p) for p in paths])
import open_clip
model, _, pre = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
model = model.eval().float()
t0 = time.time()
with torch.no_grad():
    B = torch.cat([model.encode_image(torch.stack([pre(Image.open(p).convert("RGB")) for p in paths[i:i + 16]])) for i in range(0, N, 16)]).numpy().astype(np.float64)
print("BiomedCLIP shape:", B.shape, f"({time.time() - t0:.0f}s)")

res = dict(stored_file=os.path.relpath(fn, W), stored_rows=int(pf.metadata.num_rows), stored_per_row_shape=list(map(int, shape)),
           stored_values_per_row=int(np.prod(shape)), stored_norm_mean=float(np.linalg.norm(S.reshape(N, -1), axis=1).mean()),
           stored_frac_zero=float((S == 0).mean()), stored_min=float(S.min()), stored_max=float(S.max()),
           stored_ids_equal_medsiglip_seed0=same_ids, n_images=int(ok.sum()),
           biomedclip_dim=int(B.shape[1]), biomedclip_norm_mean=float(np.linalg.norm(B, axis=1).mean()),
           biomedclip_revision="9f341de24bfb00180f1b847274256e9b65a3a32e", open_clip=open_clip.__version__)
Sf = S.reshape(N, -1)
if Sf.shape[1] == B.shape[1]:
    c = (Sf * B).sum(1) / (np.linalg.norm(Sf, axis=1) * np.linalg.norm(B, axis=1))
    res.update(rowwise_cosine_mean=float(c.mean()), rowwise_cosine_min=float(c.min()))
else:
    res["rowwise_cosine"] = "undefined: dimensions differ"
# weak check: similarity structure (centred, normalised Gram matrices) for the flattened and the spatially pooled stored features
def gram_cos(A, Bm):
    def cg(X):
        X = X - X.mean(0)
        G = X @ X.T
        return G / np.linalg.norm(G)
    return float((cg(A) * cg(Bm)).sum())
res["gram_cosine_flattened_vs_biomedclip"] = gram_cos(Sf, B)
if len(shape) == 3:
    res["gram_cosine_spatialmean_vs_biomedclip"] = gram_cos(S.mean(axis=(1, 2)), B)
# same statistic between two unrelated-but-related encoders for scale: BiomedCLIP vs stored MedSigLIP seed 0 on the same images
m0 = pd.read_parquet(ref0, columns=["dicom_id", "embedding"]); m0["dicom_id"] = m0["dicom_id"].astype(str)
M = np.stack(m0.set_index("dicom_id").loc[tab["dicom_id"], "embedding"].values).astype(np.float64)
res["gram_cosine_medsiglip_vs_biomedclip_for_scale"] = gram_cos(M, B)
res["gram_cosine_medsiglip_vs_stored_clipbiomed_for_scale"] = gram_cos(M, Sf)
json.dump(res, open(f"{W}/clipbiomed_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
