#!/usr/bin/env python
"""Build the markdown tables of the README from the aggregate CSVs (no patient-level data)."""
import os, pandas as pd, numpy as np
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
pd.set_option("display.width", 300)

def md(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("" if isinstance(v, float) and np.isnan(v) else str(v)) for v in r.values) + " |")
    return "\n".join(out)

print("### comparison.csv — stored vs re-extracted, all rows of each file\n")
C = pd.read_csv(f"{W}/comparison.csv")
keep = C[C.apply(lambda r: (r.encoder, r.variant) in {("medsiglip", "pooler"), ("siglip384", "pooler"), ("rad-dino", "pooler"), ("vit32-cls", "cls"), ("vit32-gap", "gap"), ("vit32-timm-cls", "cls"), ("vit32-timm-gap", "gap"), ("medsiglip", "mean"), ("medsiglip", "tok0")}, axis=1)]
keep = keep[["encoder", "seed", "variant", "n_matched", "cos_mean", "cos_min", "frac_cos_below_0_99", "l2_mean", "norm_stored", "norm_new", "scale_fit", "rel_resid_after_scale", "perm_identity_frac", "linear_heldout_R2"]]
keep = keep.rename(columns={"frac_cos_below_0_99": "frac<0.99", "rel_resid_after_scale": "resid_after_scale", "perm_identity_frac": "perm_identity", "linear_heldout_R2": "linear_R2_heldout"})
print(md(keep.sort_values(["encoder", "seed", "variant"])))
print("\n### comparison_medsiglip_seed0_vs_new_other_seeds.csv — stored seed-0 'medsiglip' vs re-extracted seeds 1/5 (shared dicom_ids)\n")
X = pd.read_csv(f"{W}/comparison_medsiglip_seed0_vs_new_other_seeds.csv")
print(md(X[["new_seed", "variant", "n_matched", "cos_mean", "cos_min", "l2_mean", "norm_new", "norm_stored", "linear_heldout_R2"]]))

for fn in ["downstream_v2.csv", "downstream_pass1.csv"]:
    if not os.path.exists(f"{W}/{fn}"):
        continue
    print(f"\n### {fn} — minority-class (Private) F1, paper split and preprocessing (seed = split seed)\n")
    D = pd.read_csv(f"{W}/{fn}")
    D["q"] = D["q"].astype(str)
    P = D.pivot_table(index=["encoder", "clf", "q"], columns=["seed", "source"], values="f1").reset_index()
    P.columns = [f"{a}" if b == "" else f"s{a}:{b}" for a, b in P.columns]
    print(md(P, "{:.3f}"))
    # summary: mean over seeds and q of (new - stored_matched) where available
    if "stored_matched" in set(D.source):
        rows = []
        for (enc, clf), g in D.groupby(["encoder", "clf"]):
            pv = g.pivot_table(index=["seed", "q"], columns="source", values="f1")
            newcols = [c for c in pv.columns if c.startswith("new:")]
            for nc in newcols:
                d = (pv[nc] - pv["stored_matched"]).dropna()
                d0 = (pv[nc] - pv["stored"]).dropna()
                rows.append(dict(encoder=enc, clf=clf, new=nc, n_pairs=len(d), mean_f1_stored_matched=pv["stored_matched"].mean(), mean_f1_new=pv[nc].mean(),
                                 mean_diff_new_minus_matched=d.mean(), max_abs_diff_matched=d.abs().max(), mean_diff_new_minus_stored=d0.mean(), max_abs_diff_stored=d0.abs().max()))
        print(f"\n### {fn} — summary over seeds 0/1/5 and q in 4/8/16 (full embedding counted once)\n")
        print(md(pd.DataFrame(rows), "{:.3f}"))

print("\n### stats_per_seed.csv (condensed)\n")
S = pd.read_csv(f"{W}/stats_per_seed.csv")
S2 = S[["encoder", "seed", "n_rows", "n_cols", "label_balance", "norm_mean", "norm_std", "dimmean_absmean", "dimstd_mean", "evr1", "evr_top16", "overlap_with_seed0"]]
print(md(S2, "{:.4f}"))
