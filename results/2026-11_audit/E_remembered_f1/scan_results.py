"""Scan historical result folders for per-run test F1 (aggregates only).
Usage: python scan_results.py <root> <out_csv>
Collects every metrics_summary.csv / summary_runs.csv / metrics_over_seeds.csv row that
has a test F1 column, with path, file date, and any config columns present."""
import os
import sys
import datetime as dt

import pandas as pd

root, out = sys.argv[1], sys.argv[2]
rows = []
for dp, _, fns in os.walk(root):
    for fn in fns:
        if fn not in ("metrics_summary.csv", "summary_runs.csv"):
            continue
        p = os.path.join(dp, fn)
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        f1c = [c for c in df.columns if c.lower() in ("test_f1", "f1_test", "test_f1_score")]
        if not f1c:
            continue
        keep = [c for c in df.columns if c in (
            "seed", "n_qubits", "qubits", "test_accuracy", "test_auc", "best_c", "C",
            "normalize_method", "alpha", "use_hybrid", "balanced", "classical_kernel",
            "n_train", "n_test", "alpha_sweep")]
        for _, r in df.iterrows():
            rec = {"path": os.path.relpath(dp, root), "file": fn,
                   "date": dt.date.fromtimestamp(os.path.getmtime(p)).isoformat(),
                   "test_f1": r[f1c[0]]}
            rec.update({k: r[k] for k in keep})
            rows.append(rec)
pd.DataFrame(rows).to_csv(out, index=False)
print(len(rows), "rows ->", out)
