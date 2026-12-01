"""Check G extra: label provenance across encoders and seeds. AGGREGATES ONLY.
For DT9, per seed: does each encoder file hold the same dicom_id set as rad-dino's same-seed
file, do labels agree on shared ids, and does the seed's dicom set match the HF coreset-id list
for that seed (if a local copy is given).
Usage: python -I label_consistency.py <dataset_root> <out_csv> [coreset_dir]
"""
import glob
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

root, out = sys.argv[1], sys.argv[2]
coreset_dir = sys.argv[3] if len(sys.argv) > 3 else None
LAB = "new_insurance_type"


def read(enc, seed, dt=9):
    fs = glob.glob(f"{root}/{enc}-embeddings/20-seeds/seed_{seed}/data_type{dt}_n*.parquet")
    fs = [f for f in fs if "gap_embedding" not in f]
    if not fs:
        return None
    df = pq.read_table(fs[0], columns=["dicom_id", LAB]).to_pandas()
    df["dicom_id"] = df["dicom_id"].astype(str)
    return df.drop_duplicates("dicom_id").set_index("dicom_id")[LAB].astype(str)


# global label consistency: same dicom_id, different label in different rad-dino seeds?
allrd = []
for s in range(20):
    r = read("rad-dino", s)
    if r is not None:
        allrd.append(r.rename("lab").reset_index().assign(seed=s))
allrd = pd.concat(allrd)
nlab = allrd.groupby("dicom_id").lab.nunique()
rows = [{"check": "rad-dino all seeds: dicom_ids with >1 distinct label", "value": int((nlab > 1).sum()),
         "of": int(len(nlab))}]

for s in range(10):
    rd = read("rad-dino", s)
    for enc in ["medsiglip-448", "vit-base-patch32-224"]:
        e = read(enc, s)
        if e is None or rd is None:
            continue
        common = e.index.intersection(rd.index)
        rec = {"check": f"seed {s} {enc} vs rad-dino", "seed": s, "encoder": enc,
               "n_enc": len(e), "n_raddino": len(rd), "n_common": len(common),
               "only_enc": len(e.index.difference(rd.index)), "only_raddino": len(rd.index.difference(e.index)),
               "label_disagree": int((e.loc[common] != rd.loc[common]).sum())}
        if coreset_dir:
            cands = glob.glob(os.path.join(coreset_dir, f"seed_{s}", "*-9-GradMatch-*.txt"))
            if cands:
                ids = set(open(cands[0]).read().split())
                rec["coreset_list_n"] = len(ids)
                rec["coreset_overlap_enc"] = len(set(e.index) & ids)
                # ids in the list may be dicom ids or paths; also try basename match
                rec["coreset_overlap_raddino"] = len(set(rd.index) & ids)
        rows.append(rec)
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).to_string())
