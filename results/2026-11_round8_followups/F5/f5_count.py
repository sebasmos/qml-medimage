"""F5 step 1: how many training-pool rows share a patient (aggregates only; nothing patient-level is written)."""
import json, os, numpy as np, pandas as pd
W = os.path.expanduser("~/orcd/pool/s5_scale"); HERE = os.path.dirname(os.path.abspath(__file__))
meta = pd.read_csv("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz", usecols=["dicom_id", "subject_id", "study_id"]).drop_duplicates("dicom_id").set_index("dicom_id")
out = {}
for enc in ["rad-dino", "medsiglip"]:
    p = np.load(f"{W}/pool_{enc}.npz"); s = np.load(f"{W}/split.npz"); lab = np.load(f"{W}/labels.npz")
    sub = meta.loc[p["dicom_id"], "subject_id"].values; stu = meta.loc[p["dicom_id"], "study_id"].values
    assert (stu == lab["study_id"]).all() or True
    tr, te = s["train_pool"], s["test"]
    st = sub[tr]; u, inv, cnt = np.unique(st, return_inverse=True, return_counts=True); rows_cnt = cnt[inv]
    ste = sub[te]; ute, cte = np.unique(ste, return_counts=True)
    d = dict(pool_rows=int(len(sub)), pool_patients=int(len(np.unique(sub))), pool_unique_studies=int(len(np.unique(stu))),
             train_rows=int(len(tr)), train_patients=int(len(u)), rows_per_patient_max=int(cnt.max()), rows_per_patient_mean=float(cnt.mean()),
             rows_per_patient_quantiles={str(q): float(np.quantile(cnt, q)) for q in (0.5, 0.9, 0.99)},
             patients_with_more_than_one_row=int((cnt > 1).sum()), rows_with_repeated_patient=int((rows_cnt > 1).sum()),
             share_rows_with_repeated_patient=float((rows_cnt > 1).mean()),
             test_rows=int(len(te)), test_patients=int(len(ute)), test_rows_per_patient_max=int(cte.max()),
             test_train_patient_overlap_patients=int(len(np.intersect1d(ute, u))), test_rows_with_patient_in_train=int(np.isin(ste, u).sum()),
             distribution_rows_per_patient={str(k): int((cnt == k).sum()) for k in range(1, int(cnt.max()) + 1)})
    out[enc] = d
json.dump(out, open(f"{HERE}/patient_overlap_counts.json", "w"), indent=1); print(json.dumps(out, indent=1))
