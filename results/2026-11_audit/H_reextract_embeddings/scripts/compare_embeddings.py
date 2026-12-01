#!/usr/bin/env python
"""Step 3: stored vs re-extracted embeddings, per encoder / seed / pooling variant. Aggregates only.

Per pair (aligned on dicom_id): cosine (mean, min, frac < 0.99, < 0.999), L2, then whether a global
transform explains the gap: (a) single scale a = argmin ||a*new - stored||; (b) per-dimension Pearson
correlation stored_j ~ new_j (sign/scale per dim); (c) permutation: for each stored dim the best-matching
new dim, fraction where it is the identity; (d) general linear map fitted on half the rows (ridge),
held-out R^2 and cosine. Also cross-checks medsiglip stored seed 0 against new seeds 1/5 for shared ids.
"""
import os, glob, re, json
import numpy as np, pandas as pd

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
STORED = {
    "medsiglip": ("medsiglip-448-embeddings", "data_type9_*.parquet"),
    "rad-dino": ("rad-dino-embeddings", "data_type9_*.parquet"),
    "vit32-cls": ("vit-base-patch32-224-embeddings", "data_type9_*_cls_embedding.parquet"),
    "vit32-gap": ("vit-base-patch32-224-embeddings", "data_type9_*_gap_embedding.parquet"),
    "vit32-timm-cls": ("vit-base-patch32-224-embeddings", "data_type9_*_cls_embedding.parquet"),
    "vit32-timm-gap": ("vit-base-patch32-224-embeddings", "data_type9_*_gap_embedding.parquet"),
    "siglip384": ("medsiglip-448-embeddings", "data_type9_*.parquet"),
}
NEWDIR = {"medsiglip": "medsiglip", "rad-dino": "rad-dino", "vit32-cls": "vit32", "vit32-gap": "vit32",
          "vit32-timm-cls": "vit32-timm", "vit32-timm-gap": "vit32-timm", "siglip384": "siglip384"}
SEEDS = [0, 1, 5]

def load(path):
    df = pd.read_parquet(path)
    X = np.stack(df["embedding"].to_numpy()).astype(np.float64)
    return pd.Series(np.arange(len(df)), index=df["dicom_id"].astype(str)), X

def transform_tests(A, B):
    """A = new, B = stored, aligned rows. Returns dict."""
    out = {}
    a = float((A * B).sum() / (A * A).sum())
    out["scale_fit"] = a
    R = B - a * A
    out["rel_resid_after_scale"] = float(np.linalg.norm(R) / np.linalg.norm(B))
    # per-dim correlation
    Ac = A - A.mean(0); Bc = B - B.mean(0)
    sa = Ac.std(0) + 1e-12; sb = Bc.std(0) + 1e-12
    diag_corr = (Ac * Bc).mean(0) / (sa * sb)
    out["perdim_corr_mean"] = float(diag_corr.mean()); out["perdim_abscorr_mean"] = float(np.abs(diag_corr).mean())
    out["frac_dims_negcorr"] = float((diag_corr < 0).mean())
    # permutation test (on <= 1200 rows for speed)
    n = min(len(A), 1200)
    C = (Ac[:n] / sa).T @ (Bc[:n] / sb) / n  # d_new x d_stored correlation matrix
    best = np.abs(C).argmax(0)
    out["perm_identity_frac"] = float((best == np.arange(C.shape[1])).mean())
    out["perm_best_abscorr_mean"] = float(np.abs(C).max(0).mean())
    # general linear map, fit on first half, evaluate on second
    h = len(A) // 2
    lam = 1e-3 * np.trace(A[:h].T @ A[:h]) / A.shape[1]
    Wm = np.linalg.solve(A[:h].T @ A[:h] + lam * np.eye(A.shape[1]), A[:h].T @ B[:h])
    P = A[h:] @ Wm
    out["linear_heldout_R2"] = float(1 - ((B[h:] - P) ** 2).sum() / ((B[h:] - B[h:].mean(0)) ** 2).sum())
    out["linear_heldout_cos"] = float(((P * B[h:]).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(B[h:], axis=1))).mean())
    return out

def pair_stats(A, B):
    cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    l2 = np.linalg.norm(A - B, axis=1)
    return dict(cos_mean=float(cos.mean()), cos_median=float(np.median(cos)), cos_min=float(cos.min()),
                frac_cos_below_0_99=float((cos < 0.99).mean()), frac_cos_below_0_999=float((cos < 0.999).mean()),
                l2_mean=float(l2.mean()), l2_max=float(l2.max()), rel_l2=float(l2.mean() / np.linalg.norm(B, axis=1).mean()),
                norm_stored=float(np.linalg.norm(B, axis=1).mean()), norm_new=float(np.linalg.norm(A, axis=1).mean()))

rows = []
newcache = {}
for enc, (d, pat) in STORED.items():
    for seed in SEEDS:
        sp = sorted(glob.glob(f"{ROOT}/{d}/20-seeds/seed_{seed}/{pat}"))[0]
        sidx, SX = load(sp)
        files = sorted(glob.glob(f"{W}/embeddings/{NEWDIR[enc]}/seed_{seed}/data_type9_*.parquet"))
        if not files:
            print(f"no re-extracted files for {enc} seed {seed}"); continue
        for f in files:
            var = re.sub(r".*_seed\d+_[a-z0-9-]+_", "", os.path.basename(f)).replace(".parquet", "")
            nidx, NX = load(f)
            newcache[(enc, seed, var)] = (nidx, NX)
            shared = sidx.index.intersection(nidx.index)
            A = NX[nidx[shared].to_numpy()]; B = SX[sidx[shared].to_numpy()]
            r = dict(encoder=enc, seed=seed, variant=var, n_stored=len(SX), n_new=len(NX), n_matched=len(shared), dim=SX.shape[1])
            r.update(pair_stats(A, B)); r.update(transform_tests(A, B))
            rows.append(r)
            print(f"{enc:10s} s{seed} {var:13s} n={len(shared)} cos={r['cos_mean']:.5f} min={r['cos_min']:.4f} f<.99={r['frac_cos_below_0_99']:.3f} l2={r['l2_mean']:.3f} scale={r['scale_fit']:.3f} resid={r['rel_resid_after_scale']:.3f} linR2={r['linear_heldout_R2']:.3f}", flush=True)

C = pd.DataFrame(rows)
C.to_csv(f"{W}/comparison.csv", index=False)

# best variant per encoder/seed and the seed-0-vs-others question
print("\n== best-matching variant per encoder and seed")
best = C.loc[C.groupby(["encoder", "seed"])["cos_mean"].idxmax(), ["encoder", "seed", "variant", "cos_mean", "cos_min", "frac_cos_below_0_99", "l2_mean"]]
print(best.to_string(index=False))
best.to_csv(f"{W}/comparison_best_variant.csv", index=False)

# cross-seed: stored seed-0 medsiglip vs NEW seed-1/5 variants on shared ids (does any variant explain seed 0?)
print("\n== medsiglip: stored seed 0 vs re-extracted seeds 1 and 5 on shared dicom_ids")
d, pat = STORED["medsiglip"]
sidx0, SX0 = load(sorted(glob.glob(f"{ROOT}/{d}/20-seeds/seed_0/{pat}"))[0])
xrows = []
for (enc, seed, var), (nidx, NX) in newcache.items():
    if enc not in ("medsiglip", "siglip384") or seed == 0: continue
    shared = sidx0.index.intersection(nidx.index)
    A = NX[nidx[shared].to_numpy()]; B = SX0[sidx0[shared].to_numpy()]
    r = dict(stored="seed_0", new_seed=seed, variant=var, n_matched=len(shared)); r.update(pair_stats(A, B)); r.update(transform_tests(A, B)); xrows.append(r)
    print(f"  new s{seed} {var:8s} n={len(shared)} cos={r['cos_mean']:.4f} scale={r['scale_fit']:.3f} resid={r['rel_resid_after_scale']:.3f} linR2={r['linear_heldout_R2']:.3f}")
pd.DataFrame(xrows).to_csv(f"{W}/comparison_medsiglip_seed0_vs_new_other_seeds.csv", index=False)
