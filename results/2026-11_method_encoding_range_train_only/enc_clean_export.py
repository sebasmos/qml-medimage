#!/usr/bin/env python
"""
enc_clean_export.py -- results/2026-11_method_encoding_range_train_only: evaluate the pre-specified
10% clean-export cross-node check (12/120 units: seed 0 across all 12 cells).
"""
import argparse
import json
import os

import pandas as pd

import enc_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    prod_df = agg.load_parts(a.prod_parts)
    clean_df = agg.load_parts(a.clean_parts)
    p0 = prod_df[prod_df["seed"] == 0].set_index(["dataset", "model", "q", "kind", "variant"])
    c0 = clean_df[clean_df["seed"] == 0].set_index(["dataset", "model", "q", "kind", "variant"])
    if len(c0) != len(p0) or set(c0.index) != set(p0.index):
        raise SystemExit(f"Key mismatch: clean={len(c0)} vs prod_seed0={len(p0)}")

    m = p0[["test_f1", "test_auc", "slurm_node"]].join(c0[["test_f1", "test_auc", "slurm_node"]], lsuffix="_prod", rsuffix="_clean").reset_index()
    m["different_node"] = (m["slurm_node_prod"] != m["slurm_node_clean"]).astype(int)
    m["abs_diff_f1"] = (m["test_f1_clean"] - m["test_f1_prod"]).abs()
    m["abs_diff_auc"] = (m["test_auc_clean"] - m["test_auc_prod"]).abs()
    m.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    u = m.groupby(["dataset", "model", "q"]).agg(
        prod_node=("slurm_node_prod", "first"),
        clean_node=("slurm_node_clean", "first"),
        different_node=("different_node", "min"),
    ).reset_index()
    n_diff = int(u["different_node"].sum())
    if n_diff != 12:
        raise SystemExit(f"Cross-node check failed: {n_diff}/12 on different nodes")

    sub_df = pd.concat([prod_df[prod_df["seed"] != 0], clean_df[clean_df["seed"] == 0]], ignore_index=True)
    _, _, vc_prod, _ = agg.evaluate(prod_df, out_dir=None)
    _, _, vc_sub, _ = agg.evaluate(sub_df, out_dir=None)
    vchanges = []
    for (_, rp), (_, rs) in zip(vc_prod.iterrows(), vc_sub.iterrows()):
        if rp["verdict_to"] != rs["verdict_to"]:
            vchanges.append({"cell": f"{rp['dataset']}:{rp['model']}:{rp['q']}:{rp['family']}:{rp['check']}", "prod": rp["verdict_to"], "sub": rs["verdict_to"]})

    mean_f1 = float(m["abs_diff_f1"].mean())
    mean_auc = float(m["abs_diff_auc"].mean())
    max_f1 = float(m["abs_diff_f1"].max())
    max_auc = float(m["abs_diff_auc"].max())

    if len(vchanges) > 0:
        verdict = "NOT REPRODUCED"
    elif max(mean_f1, mean_auc) > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = dict(
        export_commit=a.export_commit,
        n_units_checked=12,
        n_rows_checked=int(len(m)),
        n_different_nodes=n_diff,
        prod_nodes=sorted(u["prod_node"].unique().tolist()),
        clean_nodes=sorted(u["clean_node"].unique().tolist()),
        tolerance=TOLERANCE,
        mean_abs_diff_f1=mean_f1,
        mean_abs_diff_auc=mean_auc,
        max_abs_diff_f1=max_f1,
        max_abs_diff_auc=max_auc,
        substituted_verdict_changes=len(vchanges),
        verdict_changes_detail=vchanges,
        verdict=verdict,
    )
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff}/12 max_f1={max_f1:.6e} max_auc={max_auc:.6e}")


if __name__ == "__main__":
    main()
