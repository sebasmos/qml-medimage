import os, pandas as pd
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
d = pd.read_csv(f"{W}/downstream_v2.csv"); d = d[d.q.astype(str) != "full"]
rows = []
for enc in ["medsiglip", "siglip384", "rad-dino", "vit32-timm-cls", "vit32-timm-gap"]:
    for seed in [0, 1, 5]:
        g = d[(d.encoder == enc) & (d.seed == seed)]
        pv = g.pivot_table(index=["clf", "q"], columns="source", values="f1")
        new = [c for c in pv.columns if c.startswith("new:")][0]
        for clf in ["svm_linear_pca_bal", "qsvm_raw_bal"]:
            p = pv.loc[clf]
            diff = p[new] - p["stored_matched"]
            rows.append(dict(encoder=enc, seed=seed, clf=clf, f1_stored=p["stored"].mean(), f1_stored_matched=p["stored_matched"].mean(), f1_new=p[new].mean(),
                             new_minus_matched_mean=diff.mean(), new_minus_matched_maxabs=diff.abs().max(),
                             new_q4_q8_q16="/".join(f"{v:.3f}" for v in p[new].values), matched_q4_q8_q16="/".join(f"{v:.3f}" for v in p["stored_matched"].values)))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
R.round(4).to_csv(f"{W}/downstream_v2_per_seed_summary.csv", index=False)
