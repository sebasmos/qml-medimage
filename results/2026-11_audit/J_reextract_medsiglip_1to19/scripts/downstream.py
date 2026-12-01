#!/usr/bin/env python
"""J step 5: downstream F1, new MedSigLIP (google/medsiglip-448) vs stored "MedSigLIP" (really SigLIP-so400m-384),
seeds 1-9, q in {4, 8, 16}, same recipe as the paper via qml_exact (copied from H_reextract_embeddings/scripts/downstream.py).

Per seed and source: qml_exact.data.load_xy -> split_and_prepare(X, y, q, seed) (80/10/10 stratified split, StandardScaler,
PCA-q, MinMax[-1, 1]) -> balanced linear SVC C = 1 on the PCA-q features, balanced QSVM C = 1 on the raw BSP fidelity kernels.
The stored file is restricted to the dicom_ids of the new file ("same split": identical rows, identical order, so the
random_state = seed split picks the same images). Minority-class (Private = 1) F1 on the 10 % test split.
Writes downstream.csv (per seed, q, classifier: F1 new, F1 stored, delta) with summary rows (mean over seeds and q).
"""
import os, sys, glob, time, argparse
import numpy as np, pandas as pd
REPO = os.path.expanduser("~/orcd/pool/code/QML-MedImage-draft")
sys.path.insert(0, REPO)
from qml_exact import data as qd, kernels as qk, svm as qs

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19")
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default=",".join(map(str, range(1, 10))))
ap.add_argument("--qs", default="4,8,16")
ap.add_argument("--out", default="downstream.csv")
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]; qs_ = [int(q) for q in a.qs.split(",")]

def evaluate(path, seed):
    X, y, classes = qd.load_xy(path)
    res = {}
    for q in qs_:
        Ftr, Fte, ytr, yte = qd.split_and_prepare(X, y, q, seed)
        r = qs.fit_balanced_features("linear", Ftr, ytr, Fte, yte, seed)
        res[(q, "svm_linear_pca_bal")] = r["test_f1"]
        Ktr, Kte = qk.quantum_kernels(Ftr, Fte)
        r = qs.fit_balanced_precomputed(Ktr, ytr, Kte, yte, seed)
        res[(q, "qsvm_raw_bal")] = r["test_f1"]
    return res, len(X), len(yte), float(y.mean()), "|".join(classes)

rows = []
os.makedirs(f"{W}/tmp", exist_ok=True)
for seed in seeds:
    new = [f for f in glob.glob(f"{W}/embeddings/medsiglip/seed_{seed}/data_type9_*.parquet") if not os.path.basename(f).startswith("limit")][0]
    sp = sorted(glob.glob(f"{ROOT}/medsiglip-448-embeddings/20-seeds/seed_{seed}/data_type9_*.parquet"))[0]
    ids = pd.read_parquet(new, columns=["dicom_id"])["dicom_id"].astype(str).tolist()
    sdf = pd.read_parquet(sp); sdf["dicom_id"] = sdf["dicom_id"].astype(str)
    sdf = sdf.set_index("dicom_id").loc[ids].reset_index()        # stored rows in the new file's order (ORCD-only temp file)
    tp = f"{W}/tmp/stored_matched_medsiglip_seed{seed}.parquet"; sdf.to_parquet(tp, index=False)
    t0 = time.time()
    rn, n_new, n_test, pos, classes = evaluate(new, seed)
    rs, n_st, _, _, _ = evaluate(tp, seed)
    assert n_new == n_st
    for (q, clf) in rn:
        rows.append(dict(seed=seed, q=q, clf=clf, f1_new_medsiglip=rn[(q, clf)], f1_stored_siglip384=rs[(q, clf)], delta=rn[(q, clf)] - rs[(q, clf)],
                         n=n_new, n_test=n_test, pos_frac=pos, classes=classes))
    print(f"seed {seed} n={n_new} " + " ".join(f"{clf[:4]}q{q}: new={rn[(q, clf)]:.3f} stored={rs[(q, clf)]:.3f}" for (q, clf) in rn) + f" ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{W}/{a.out}", index=False)

D = pd.DataFrame(rows)
summ = []
for clf, g in D.groupby("clf"):
    summ.append(dict(seed="mean(seeds %s)" % ",".join(map(str, seeds)), q="mean(%s)" % ",".join(map(str, qs_)), clf=clf,
                     f1_new_medsiglip=g["f1_new_medsiglip"].mean(), f1_stored_siglip384=g["f1_stored_siglip384"].mean(), delta=g["delta"].mean(),
                     n=np.nan, n_test=np.nan, pos_frac=np.nan, classes=f"delta_std={g['delta'].std():.4f} delta_min={g['delta'].min():.3f} delta_max={g['delta'].max():.3f} n_pos_delta={(g['delta']>0).sum()}/{len(g)}"))
    for q, gq in g.groupby("q"):
        summ.append(dict(seed="mean(seeds)", q=q, clf=clf, f1_new_medsiglip=gq["f1_new_medsiglip"].mean(), f1_stored_siglip384=gq["f1_stored_siglip384"].mean(), delta=gq["delta"].mean(),
                         n=np.nan, n_test=np.nan, pos_frac=np.nan, classes=f"delta_std={gq['delta'].std():.4f}"))
summ.append(dict(seed="mean(all)", q="mean", clf="both", f1_new_medsiglip=D["f1_new_medsiglip"].mean(), f1_stored_siglip384=D["f1_stored_siglip384"].mean(), delta=D["delta"].mean(),
                 n=np.nan, n_test=np.nan, pos_frac=np.nan, classes=f"delta_std={D['delta'].std():.4f}"))
pd.concat([D, pd.DataFrame(summ)]).to_csv(f"{W}/{a.out}", index=False)
pd.set_option("display.width", 250)
print("\n== F1 per seed (rows seed, columns clf/q): new | stored")
print(D.pivot_table(index="seed", columns=["clf", "q"], values=["f1_new_medsiglip", "f1_stored_siglip384"]).round(3).to_string())
print("\n== summary"); print(pd.DataFrame(summ).round(4).to_string())
