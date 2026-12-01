#!/usr/bin/env python
"""K step 4: geometric-difference screen of one embedding set (Table 11 step 2b / Table 9 row EXT).

Per seed and q: qml_exact.data.load_xy -> split_and_prepare (paper split 80/10/10, StandardScaler, PCA-q, MinMax[-1, 1])
-> kernels.all_kernels (BSP fidelity kernel 8 dp unit diagonal, linear, RBF gamma = 'scale') -> on the trace-normalised
train Grams: Huang et al. g(RBF -> Q), g(linear -> Q), g(Q -> RBF), g(Q -> linear), model complexities s_Q, s_RBF, s_lin
for the insurance label (y in {-1, +1}), lambda = 1e-2 N (the headline value of results/2026-11_kernel_geometry) and 1e-3 N;
concentration statistics of the quantum train Gram (off-diagonal mean/sd, fraction < 1e-3, effective rank); and balanced
SVC C = 1 (class_weight = 'balanced', random_state = seed) on the raw precomputed kernels: QSVM, linear, RBF -> minority-class
(Private = 1) F1, accuracy, AUC on the 10 % test split.  Writes one CSV row per (seed, q).  Aggregates only.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.expanduser("~/orcd/pool/code/QML-MedImage-draft")
sys.path.insert(0, REPO)
from qml_exact import data as qd, kernels as qk, geometry as qg, svm as qs  # noqa: E402

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
# name -> (folder under ROOT, '+'-separated filename filter, model id)
SETS = {
    "vit32-in21k-cls":  ("vit-base-patch32-224-in21k-embeddings", "data_type9+cls_embedding",  "google/vit-base-patch32-224-in21k (CLS)"),
    "vit32-in21k-mean": ("vit-base-patch32-224-in21k-embeddings", "data_type9+mean_embedding", "google/vit-base-patch32-224-in21k (mean patch)"),
    "vit16-in21k-cls":  ("vit-base-patch16-224-in21k-embeddings", "data_type9+cls_embedding",  "google/vit-base-patch16-224-in21k (CLS)"),
    "vit16-in21k-mean": ("vit-base-patch16-224-in21k-embeddings", "data_type9+mean_embedding", "google/vit-base-patch16-224-in21k (mean patch)"),
    "dinov2-base-cls":  ("dinov2-base-embeddings",                "data_type9+cls_embedding",  "facebook/dinov2-base (CLS)"),
    "dinov2-base-mean": ("dinov2-base-embeddings",                "data_type9+mean_embedding", "facebook/dinov2-base (mean patch)"),
    "biomedclip":       ("biomedclip-embeddings",                 "data_type9",                "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (image proj)"),
    "xraysiglip":       ("xraysiglip-embeddings",                 "data_type9",                "StanfordAIMI/XraySigLIP__vit-b-16-siglip-512__webli (pooler)"),
    "medsiglip-v2":     ("medsiglip-448-embeddings-v2",           "data_type9",                "google/medsiglip-448 (pooler) [reference]"),
    "rad-dino":         ("rad-dino-embeddings",                   "data_type9",                "microsoft/rad-dino (pooler) [reference]"),
    "vit32-timm-cls":   ("vit-base-patch32-224-embeddings",       "data_type9+cls_embedding",  "timm vit_base_patch32_224.augreg_in21k_ft_in1k (CLS) [stored ViT, reference]"),
    "medgemma-4b-it-vision": ("medgemma-4b-it-embeddings",    "data_type9+vision_embedding", "google/medgemma-4b-it (MedSigLIP + projector, mean of 256 image tokens)"),
    "medgemma-4b-it-lm":     ("medgemma-4b-it-embeddings",    "data_type9+lm_embedding",     "google/medgemma-4b-it (language-model hidden state at the image tokens)"),
}
LAM_MAIN, LAM_EXTRA = 1e-2, 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--qs", default="4,8,16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folder, filt, model_id = SETS[a.set]
    seeds = qd.parse_seeds(a.seeds)
    qs_ = [int(q) for q in a.qs.split(",")]
    try:
        ghash = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        ghash = ""
    rows = []
    if os.path.exists(a.out):                                    # resumable
        rows = pd.read_csv(a.out).to_dict("records")
    done = {(int(r["seed"]), int(r["q"])) for r in rows}
    for seed in seeds:
        path = qd.find_input_file(f"{ROOT}/{folder}/20-seeds/seed_{seed}", filt)
        X, y, classes = qd.load_xy(path)
        for q in qs_:
            if (seed, q) in done:
                continue
            t0 = time.time()
            Ftr, Fte, ytr, yte = qd.split_and_prepare(X, y, q, seed)
            kern, gamma = qk.all_kernels(Ftr, Fte)
            N = len(Ftr)
            y_pm = 2.0 * ytr - 1.0
            row = dict(set=a.set, model=model_id, file=os.path.basename(path), seed=seed, q=q, n=len(X), dim=X.shape[1],
                       n_train=N, n_test=len(yte), pos_frac_train=float(ytr.mean()), gamma_scale=gamma, qml_exact_git=ghash)
            Kq_tr = kern["quantum"][0]
            row.update({f"conc_{k}": v for k, v in qg.concentration(Kq_tr).items()})
            row["conc_rbf_offdiag_mean"] = qg.concentration(kern["rbf_scale"][0])["offdiag_mean"]
            eig = {k: qg.eigh_trace_normalised(kern[k][0]) for k in kern}
            row.update(qg.geometry_block(eig, y_pm, LAM_MAIN * N, ""))
            row.update(qg.geometry_block(eig, y_pm, LAM_EXTRA * N, "_lam1e-3"))
            for k, short in [("quantum", "qsvm"), ("linear", "lin"), ("rbf_scale", "rbf")]:
                r = qs.fit_balanced_precomputed(kern[k][0], ytr, kern[k][1], yte, seed)
                row.update({f"f1_{short}": r["test_f1"], f"acc_{short}": r["test_accuracy"], f"auc_{short}": r["auc_decision"],
                            f"npos_{short}": r["n_pred_pos"], f"nsv_{short}": r["n_sv"]})
            row["t_s"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f"{a.set} seed {seed} q {q}: g_rbf->q={row['g_rbf_to_q']:.3f} g_lin->q={row['g_lin_to_q']:.3f} "
                  f"s_q={row['s_q']:.1f} s_rbf={row['s_rbf']:.1f} effrank={row['conc_eff_rank']:.1f} "
                  f"F1 qsvm/lin/rbf={row['f1_qsvm']:.3f}/{row['f1_lin']:.3f}/{row['f1_rbf']:.3f} ({row['t_s']}s)", flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
