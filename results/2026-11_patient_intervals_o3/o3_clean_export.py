#!/usr/bin/env python3
"""Compare O3 production shards against path-scoped cross-node clean-export shards (Shards 0 and 2, 18.2%)."""
import argparse
import json
import os
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", required=True)
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ce_shards = [(0, "t07c_to"), (2, "hybrid_b_c13")]
    rows = []
    global_max = 0.0
    total_vchg = 0
    all_disjoint = True

    for sid, tag in ce_shards:
        fn = f"shard_{sid:02d}_{tag}.csv"
        p = pd.read_csv(os.path.join(args.prod_parts, fn))
        c = pd.read_csv(os.path.join(args.clean_parts, fn))
        assert list(p.columns) == list(c.columns) and len(p) == len(c), f"Shape mismatch in {fn}"
        p_node = str(p["slurm_node"].iloc[0])
        c_node = str(c["slurm_node"].iloc[0])
        disjoint = p_node != c_node
        all_disjoint = all_disjoint and disjoint

        skip = {"slurm_job_id", "slurm_node"}
        num_cols = [col for col in p.columns if col not in skip and pd.api.types.is_numeric_dtype(p[col]) and not pd.api.types.is_bool_dtype(p[col])]
        str_cols = [col for col in p.columns if col not in skip and col not in num_cols]
        s_max = 0.0
        for col in num_cols:
            a = p[col].to_numpy(dtype=np.float64)
            b = c[col].to_numpy(dtype=np.float64)
            mask = ~(np.isnan(a) & np.isnan(b))
            d = float(np.max(np.abs(a[mask] - b[mask]))) if mask.any() else 0.0
            s_max = max(s_max, d)
        vchg = 0
        for col in str_cols:
            vchg += int((p[col].astype(str) != c[col].astype(str)).sum())
        global_max = max(global_max, s_max)
        total_vchg += vchg
        rows.append({
            "shard_id": sid,
            "shard_tag": tag,
            "n_rows": int(len(p)),
            "prod_job_id": str(p["slurm_job_id"].iloc[0]),
            "prod_node": p_node,
            "clean_job_id": str(c["slurm_job_id"].iloc[0]),
            "clean_node": c_node,
            "node_disjoint": bool(disjoint),
            "max_abs_diff": s_max,
            "verdict_or_string_changes": vchg,
            "pass": bool(disjoint and s_max <= 1e-12 and vchg == 0),
        })

    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "clean_export_check.csv"), index=False)
    summary = {
        "status": "REPRODUCED" if (all_disjoint and global_max <= 1e-12 and total_vchg == 0) else "FAILED",
        "export_commit": args.export_commit,
        "shards_checked": len(ce_shards),
        "total_shards": 11,
        "coverage_pct": round(100.0 * len(ce_shards) / 11.0, 2),
        "all_nodes_disjoint": bool(all_disjoint),
        "max_abs_diff": global_max,
        "total_verdict_or_string_changes": total_vchg,
        "per_shard": rows,
    }
    with open(os.path.join(args.out_dir, "clean_export_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    assert summary["status"] == "REPRODUCED", summary
    print(f"O3_CLEAN_EXPORT_OK status={summary['status']} coverage={summary['coverage_pct']}% max_diff={global_max:.3e} vchg={total_vchg}")


if __name__ == "__main__":
    main()
