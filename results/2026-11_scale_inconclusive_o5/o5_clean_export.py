#!/usr/bin/env python3
"""Compare O5 production outputs against path-scoped cross-node clean-export outputs."""
import argparse
import json
import os
import pandas as pd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-dir", required=True)
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    prod_meta = json.load(open(os.path.join(args.prod_dir, "run_meta.json"), encoding="utf-8"))
    clean_meta = json.load(open(os.path.join(args.clean_dir, "run_meta.json"), encoding="utf-8"))
    prod_node = prod_meta["slurm_node"]
    clean_node = clean_meta["slurm_node"]
    disjoint = prod_node != clean_node

    tables = [
        "scale_inconclusive_11_side_by_side.csv",
        "scale_all_33_side_by_side.csv",
        "scale_secondary_contrasts_side_by_side.csv",
    ]
    rows = []
    global_max_diff = 0.0
    total_verdict_changes = 0
    for tbl in tables:
        p = pd.read_csv(os.path.join(args.prod_dir, tbl))
        c = pd.read_csv(os.path.join(args.clean_dir, tbl))
        assert list(p.columns) == list(c.columns) and len(p) == len(c), f"Shape mismatch in {tbl}"
        num_cols = [col for col in p.columns if pd.api.types.is_numeric_dtype(p[col]) and not pd.api.types.is_bool_dtype(p[col])]
        str_cols = [col for col in p.columns if col not in num_cols]
        t_max = 0.0
        for col in num_cols:
            a = p[col].to_numpy(dtype=np.float64)
            b = c[col].to_numpy(dtype=np.float64)
            mask = ~(np.isnan(a) & np.isnan(b))
            d = float(np.max(np.abs(a[mask] - b[mask]))) if mask.any() else 0.0
            t_max = max(t_max, d)
        v_changes = 0
        for col in str_cols:
            v_changes += int((p[col].astype(str) != c[col].astype(str)).sum())
        global_max_diff = max(global_max_diff, t_max)
        total_verdict_changes += v_changes
        rows.append({
            "table": tbl,
            "n_rows": int(len(p)),
            "prod_node": prod_node,
            "clean_node": clean_node,
            "node_disjoint": bool(disjoint),
            "max_abs_diff": t_max,
            "string_or_verdict_changes": v_changes,
            "pass": bool(disjoint and t_max <= 1e-12 and v_changes == 0),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(args.out_dir, "clean_export_check.csv"), index=False)

    summary = {
        "status": "REPRODUCED" if (disjoint and global_max_diff <= 1e-12 and total_verdict_changes == 0) else "FAILED",
        "export_commit": args.export_commit,
        "coverage_pct": 100.0,
        "prod_job_id": prod_meta["slurm_job_id"],
        "prod_node": prod_node,
        "clean_job_id": clean_meta["slurm_job_id"],
        "clean_node": clean_node,
        "node_disjoint": bool(disjoint),
        "max_abs_diff": global_max_diff,
        "total_string_or_verdict_changes": total_verdict_changes,
        "tables_checked": len(tables),
    }
    with open(os.path.join(args.out_dir, "clean_export_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    assert summary["status"] == "REPRODUCED", summary
    print(f"O5_CLEAN_EXPORT_OK status={summary['status']} prod={prod_node} clean={clean_node} max_diff={global_max_diff:.3e}")


if __name__ == "__main__":
    main()
