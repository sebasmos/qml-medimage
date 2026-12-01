"""Check G(c) extra: for images present in two seed files of the same encoder (DT9), how similar are
their embeddings? Pairs: seed 0 vs seeds 1-9, and seed 1 vs seeds 2-9. Aggregates only.
Usage: python -I same_image_check.py <dataset_root> <out_csv>"""
import glob, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
root, out = sys.argv[1], sys.argv[2]
def load(enc, s):
    f = [x for x in glob.glob(f"{root}/{enc}-embeddings/20-seeds/seed_{s}/data_type9_n*.parquet") if "gap" not in x][0]
    d = pq.read_table(f, columns=["dicom_id", "embedding"]).to_pandas().drop_duplicates("dicom_id")
    return dict(zip(d.dicom_id.astype(str), np.stack(d.embedding.values).astype(np.float64)))
rows = []
for enc in ["medsiglip-448", "rad-dino", "vit-base-patch32-224"]:
    E = {s: load(enc, s) for s in range(10)}
    for a, bs in [(0, range(1, 10)), (1, range(2, 10))]:
        for b in bs:
            ids = sorted(set(E[a]) & set(E[b]))
            A = np.stack([E[a][i] for i in ids]); B = np.stack([E[b][i] for i in ids])
            cos = (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
            ratio = np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
            rows.append(dict(encoder=enc, seed_a=a, seed_b=b, n_shared=len(ids), cos_mean=cos.mean(), cos_min=cos.min(),
                             norm_ratio_mean=ratio.mean(), max_abs_diff=np.abs(A - B).max()))
r = pd.DataFrame(rows); r.to_csv(out, index=False)
print(r.groupby(["encoder", "seed_a"]).agg(pairs=("seed_b", "size"), shared=("n_shared", "sum"), cos_mean=("cos_mean", "mean"),
      cos_min=("cos_min", "min"), norm_ratio=("norm_ratio_mean", "mean"), max_abs_diff=("max_abs_diff", "max")).round(4).to_string())
