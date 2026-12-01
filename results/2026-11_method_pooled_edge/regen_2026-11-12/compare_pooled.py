#!/usr/bin/env python3
"""Compare a regenerated pooled_tests.csv with the tracked one, column by column (12 Nov 2026).
Usage: python compare_pooled.py <tracked pooled_tests.csv> <regenerated pooled_tests.csv> <out compare.csv>"""
import sys
import numpy as np, pandas as pd
a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
assert list(a.columns) == list(b.columns) and len(a) == len(b), (a.shape, b.shape)
rows = []
for c in a.columns:
    if pd.api.types.is_numeric_dtype(a[c]):
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        both_nan = np.isnan(x) & np.isnan(y)
        d = np.where(both_nan, 0.0, np.abs(x - y))
        rows.append(dict(column=c, kind='numeric', rows=len(a), identical=int((d == 0).sum()), max_abs_diff=float(np.nanmax(d)), nan_mismatch=int((np.isnan(x) != np.isnan(y)).sum())))
    else:
        rows.append(dict(column=c, kind='text', rows=len(a), identical=int((a[c].astype(str) == b[c].astype(str)).sum()), max_abs_diff=0.0, nan_mismatch=0))
out = pd.DataFrame(rows)
out.to_csv(sys.argv[3], index=False)
print(out.to_string(index=False))
