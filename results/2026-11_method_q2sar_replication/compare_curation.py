#!/usr/bin/env python
"""compare_curation.py -- compares a fresh curation (curate.py run on the stored raw ChEMBL activities) with the stored tables.
Public data only. Usage: python compare_curation.py STORED_DIR FRESH_DIR"""
import json
import sys

import numpy as np
import pandas as pd

a, b = sys.argv[1], sys.argv[2]
ca, cb = json.load(open(f"{a}/curation_counts.json")), json.load(open(f"{b}/curation_counts.json"))
print("curation_counts.json identical:", ca == cb)
if ca != cb:
    for k in sorted(set(ca) | set(cb)):
        if ca.get(k) != cb.get(k):
            print("  differs:", k, ca.get(k), cb.get(k))
ta, tb = pd.read_csv(f"{a}/dyrk1a_curated.csv"), pd.read_csv(f"{b}/dyrk1a_curated.csv")
print("dyrk1a_curated.csv: shapes", ta.shape, tb.shape, "; identical:", ta.equals(tb))
da, db = pd.read_csv(f"{a}/dyrk1a_descriptors.csv.gz"), pd.read_csv(f"{b}/dyrk1a_descriptors.csv.gz")
print("descriptors: shapes", da.shape, db.shape, "; same columns:", list(da.columns) == list(db.columns))
if da.shape == db.shape and list(da.columns) == list(db.columns):
    num = da.select_dtypes(include=[np.number]).columns
    x, y = da[num].to_numpy(float), db[num].to_numpy(float)
    same = np.isclose(x, y, rtol=1e-6, atol=1e-8, equal_nan=True)
    bad_cols = [c for c, ok in zip(num, same.all(axis=0)) if not ok]
    print(f"numeric cells equal within 1e-6 relative: {same.mean():.6f}; columns with any difference: {len(bad_cols)} of {len(num)}")
    print("largest absolute difference:", float(np.nanmax(np.abs(x - y))))
    if bad_cols:
        print("first differing columns:", ", ".join(bad_cols[:12]))
    nonnum = [c for c in da.columns if c not in num]
    print("non-numeric columns identical:", all(da[c].equals(db[c]) for c in nonnum) if nonnum else "none")
