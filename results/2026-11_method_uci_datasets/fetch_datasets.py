"""Download the target binary datasets from OpenML on the login node, save one parquet per dataset
(features + column _y, 1 = minority class) under DEST, write datasets.csv with checksums.
Nominal features are one-hot encoded (missing nominal -> all-zero indicators); numeric NaN are kept
(median imputation is fitted on train inside run.py)."""
import hashlib, os, sys, json
import numpy as np, pandas as pd
from sklearn.datasets import fetch_openml

DEST = "/orcd/pool/005/sebasmos/r2_datasets"
OUT = os.path.dirname(os.path.abspath(__file__))
# (short name, OpenML data_id, label)
TARGETS = [("breast_cancer_wdbc", 1510), ("ionosphere", 59), ("sonar", 40), ("spambase", 44),
           ("banknote", 1462), ("pima_diabetes", 37), ("statlog_heart", 53), ("statlog_australian", 29),
           ("statlog_german", 31), ("ilpd", 1480), ("blood_transfusion", 1464), ("mushroom", 24)]
MAXN = 10
rows, fails = [], []
for name, did in TARGETS:
    if len(rows) >= MAXN:
        break
    try:
        b = fetch_openml(data_id=did, as_frame=True, parser="auto", data_home=os.path.join(DEST, "_openml_cache"))
        X, y = b.data.copy(), b.target
        nom = [c for c in X.columns if str(X[c].dtype) in ("category", "object")]
        if nom:
            X = pd.get_dummies(X, columns=nom, dtype=float)
        X = X.astype(float)
        yv = pd.Series(y).astype(str).values
        cls, cnt = np.unique(yv, return_counts=True)
        assert len(cls) == 2, cls
        minority = cls[np.argmin(cnt)]
        X["_y"] = (yv == minority).astype(int)
        X = X.loc[:, ~X.columns.duplicated()]
        p = os.path.join(DEST, name + ".parquet")
        X.columns = [str(c) for c in X.columns]
        X.to_parquet(p)
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
        rows.append(dict(name=name, openml_id=did, openml_name=b.details.get("name"), version=b.details.get("version"),
                         n_rows=len(X), n_features=X.shape[1] - 1, n_nominal_raw=len(nom),
                         n_missing_cells=int(X.drop(columns="_y").isna().sum().sum()), minority_label=minority,
                         minority_frac=round(float(X["_y"].mean()), 4), parquet_sha256=sha))
        print("OK", rows[-1], flush=True)
    except Exception as e:
        fails.append((name, did, repr(e)[:200]))
        print("FAIL", name, did, repr(e)[:200], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "datasets.csv"), index=False)
json.dump(fails, open(os.path.join(OUT, "fetch_failures.json"), "w"))
print(len(rows), "datasets,", len(fails), "failures")
