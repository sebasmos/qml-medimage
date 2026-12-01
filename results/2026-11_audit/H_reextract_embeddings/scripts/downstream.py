#!/usr/bin/env python
"""Step 4: downstream F1 on stored vs re-extracted embeddings, same recipe as the paper via qml_exact.

For each encoder, seed in {0,1,5}, source in {stored, new:<variant>}:
  * split_and_prepare(X, y, q, seed) -> paper 80/10/10 split + StandardScaler/PCA-q/MinMax[-1,1] angles
  * balanced linear SVM (C=1) on the PCA-q features            [svm.fit_balanced_features('linear')]
  * balanced QSVM (C=1) on the raw BSP fidelity kernels         [kernels.quantum_kernels + svm.fit_balanced_precomputed]
  * balanced linear SVM (C=1) on the full standardised embedding [svm.full_embedding_ceiling]
q in {4, 8, 16}. Minority-class (Private = 1) F1. Writes downstream.csv (aggregates only).
Rows with no embedding or label are dropped exactly as qml_exact.data.load_xy does.
"""
import os, sys, glob, re, time, argparse
import numpy as np, pandas as pd
REPO = os.path.expanduser("~/orcd/pool/code/QML-MedImage-draft")
sys.path.insert(0, REPO)
from qml_exact import data as qd, kernels as qk, svm as qs

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
STORED = {
    "medsiglip": ("medsiglip-448-embeddings", "data_type9_*.parquet"),
    "rad-dino": ("rad-dino-embeddings", "data_type9_*.parquet"),
    "vit32-cls": ("vit-base-patch32-224-embeddings", "data_type9_*_cls_embedding.parquet"),
    "vit32-gap": ("vit-base-patch32-224-embeddings", "data_type9_*_gap_embedding.parquet"),
}
STORED["vit32-timm-cls"] = STORED["vit32-cls"]; STORED["vit32-timm-gap"] = STORED["vit32-gap"]; STORED["siglip384"] = STORED["medsiglip"]
NEWDIR = {"medsiglip": "medsiglip", "rad-dino": "rad-dino", "vit32-cls": "vit32", "vit32-gap": "vit32", "vit32-timm-cls": "vit32-timm", "vit32-timm-gap": "vit32-timm",
          "siglip384": "siglip384"}
# which re-extracted variants to evaluate per stored encoder (all cheap ones for linear; QSVM on all too)
VARIANTS = {"medsiglip": ["pooler", "tok0", "mean"], "rad-dino": ["pooler", "mean"], "vit32-cls": ["cls", "pooler"], "vit32-gap": ["gap", "gap_lastlayer"],
            "vit32-timm-cls": ["cls"], "vit32-timm-gap": ["gap"], "siglip384": ["pooler"]}

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0,1,5")
ap.add_argument("--qs", default="4,8,16")
ap.add_argument("--encoders", default="medsiglip,rad-dino,vit32-cls,vit32-gap")
ap.add_argument("--variants", default="", help="comma list restricting new variants (default: all in VARIANTS)")
ap.add_argument("--matched", action="store_true", help="also evaluate the stored vectors restricted to the rows of the first new variant")
ap.add_argument("--no-qsvm", action="store_true")
ap.add_argument("--out", default="downstream.csv")
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]; qs_ = [int(q) for q in a.qs.split(",")]
only = set(a.variants.split(",")) if a.variants else None

def sources(enc, seed):
    d, pat = STORED[enc]
    sp = sorted(glob.glob(f"{ROOT}/{d}/20-seeds/seed_{seed}/{pat}"))[0]
    yield "stored", sp
    first = None
    for v in VARIANTS[enc]:
        if only and v not in only:
            continue
        fs = glob.glob(f"{W}/embeddings/{NEWDIR[enc]}/seed_{seed}/data_type9_*_{v}.parquet")
        if fs:
            first = first or fs[0]
            yield f"new:{v}", fs[0]
    if a.matched and first:
        # stored rows restricted to the dicom_ids of the re-extracted file, in the stored order (ORCD-only temp file)
        ids = set(pd.read_parquet(first, columns=["dicom_id"])["dicom_id"].astype(str))
        sdf = pd.read_parquet(sp); sdf = sdf[sdf["dicom_id"].astype(str).isin(ids)]
        os.makedirs(f"{W}/tmp", exist_ok=True); tp = f"{W}/tmp/stored_matched_{enc}_seed{seed}.parquet"; sdf.to_parquet(tp, index=False)
        yield "stored_matched", tp

rows = []
out = f"{W}/{a.out}"
for enc in a.encoders.split(","):
    for seed in seeds:
        for src, path in sources(enc, seed):
            X, y, classes = qd.load_xy(path)
            t0 = time.time()
            Xtr, ytr, _, _, Xte, yte = qd.split_like_qsvm(X, y, seed)
            base = dict(encoder=enc, seed=seed, source=src, n=len(X), n_train=len(ytr), n_test=len(yte), pos_frac=float(y.mean()), classes="|".join(classes))
            r = qs.full_embedding_ceiling(Xtr, ytr, Xte, yte, seed)
            rows.append(dict(base, q="full", clf="svm_linear_full_bal", f1=r["test_f1"], acc=r["test_accuracy"], auc=r.get("test_auc", np.nan), prec=r["test_precision"], rec=r["test_recall"]))
            for q in qs_:
                Ftr, Fte, ytr_, yte_ = qd.split_and_prepare(X, y, q, seed)
                r = qs.fit_balanced_features("linear", Ftr, ytr_, Fte, yte_, seed)
                rows.append(dict(base, q=q, clf="svm_linear_pca_bal", f1=r["test_f1"], acc=r.get("test_accuracy", np.nan), auc=r.get("test_auc", np.nan), prec=r.get("test_precision", np.nan), rec=r.get("test_recall", np.nan)))
                if not a.no_qsvm:
                    Ktr, Kte = qk.quantum_kernels(Ftr, Fte)
                    r = qs.fit_balanced_precomputed(Ktr, ytr_, Kte, yte_, seed)
                    rows.append(dict(base, q=q, clf="qsvm_raw_bal", f1=r["test_f1"], acc=r.get("test_accuracy", np.nan), auc=r.get("test_auc", np.nan), prec=r.get("test_precision", np.nan), rec=r.get("test_recall", np.nan), n_sv=r.get("n_sv")))
            print(f"{enc:10s} s{seed} {src:14s} n={len(X)} " + " ".join(f"{d['clf'][:9]}q{d['q']}={d['f1']:.3f}" for d in rows if d['encoder']==enc and d['seed']==seed and d['source']==src) + f"  ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)

D = pd.DataFrame(rows)
D.to_csv(out, index=False)
P = D.pivot_table(index=["encoder", "clf", "q"], columns=["seed", "source"], values="f1")
pd.set_option("display.width", 250)
print("\n== F1 table (rows encoder/clf/q, columns seed/source)")
print(P.round(3).to_string())
P.round(4).to_csv(f"{W}/{a.out.replace('.csv', '')}_f1_pivot.csv")
