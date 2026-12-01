#!/usr/bin/env python
"""
eqx4_clean_export.py -- results/2026-11_method_equivalence_x4_train_only: evaluate the 100%
clean-export cross-node re-aggregation check against production outputs (tol <= 1e-12, 0 flips).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-12


def max_num_diff(p_path, c_path):
    dp, dc = pd.read_csv(p_path), pd.read_csv(c_path)
    assert len(dp) == len(dc) and list(dp.columns) == list(dc.columns), (p_path, dp.shape, dc.shape)
    worst = 0.0
    for col in dp.columns:
        if pd.api.types.is_bool_dtype(dp[col]):
            assert (dp[col].values == dc[col].values).all(), f"Bool mismatch in {p_path}:{col}"
        elif pd.api.types.is_numeric_dtype(dp[col]):
            a, b = dp[col].to_numpy(dtype=float), dc[col].to_numpy(dtype=float)
            mask = ~(np.isnan(a) & np.isnan(b))
            if mask.any():
                worst = max(worst, float(np.max(np.abs(a[mask] - b[mask]))))
        else:
            assert (dp[col].astype(str).values == dc[col].astype(str).values).all(), f"Str mismatch in {p_path}:{col}"
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-dir", default=HERE)
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    pd_dec = json.load(open(os.path.join(a.prod_dir, "decision.json")))
    cd_dec = json.load(open(os.path.join(a.clean_dir, "decision.json")))
    prod_node = str(pd_dec["prod_host"])
    clean_node = str(cd_dec["prod_host"])
    if prod_node == clean_node:
        raise SystemExit(f"Cross-node check failed: both ran on {prod_node}")

    files = ["paper_rows_x4.csv", "equivalence_summary_x4.csv", "equivalence_by_cell_x4.csv", "counts_by_set_x4.csv"]
    rows = []
    max_all = 0.0
    for fn in files:
        d = max_num_diff(os.path.join(a.prod_dir, fn), os.path.join(a.clean_dir, fn))
        max_all = max(max_all, d)
        rows.append(dict(file=fn, prod_node=prod_node, clean_node=clean_node, different_node=1, max_abs_diff=d))

    vp = pd.read_csv(os.path.join(a.prod_dir, "variant_comparison.csv"))
    vc = pd.read_csv(os.path.join(a.clean_dir, "variant_comparison.csv"))
    n_flips = int((vp["verdict_to"] != vc["verdict_to"]).sum())
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    if n_flips > 0:
        verdict = "NOT REPRODUCED"
    elif max_all > TOL:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = dict(
        export_commit=a.export_commit,
        prod_node=prod_node,
        clean_node=clean_node,
        different_node=True,
        tolerance=TOL,
        max_abs_diff=max_all,
        file_diffs={r["file"]: r["max_abs_diff"] for r in rows},
        verdict_flips=n_flips,
        verdict=verdict,
    )
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} prod={prod_node} clean={clean_node} max_diff={max_all:.3e} flips={n_flips}")


if __name__ == "__main__":
    main()
