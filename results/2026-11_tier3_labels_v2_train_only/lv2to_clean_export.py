#!/usr/bin/env python
"""
lv2to_clean_export.py -- compare 10% clean-export cross-node check (seed 0 across all 30 cells)
against production parts/ for results/2026-11_tier3_labels_v2_train_only.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("lv2to_agg", os.path.join(HERE, "lv2to_aggregate.py"))
agg_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg_mod)

TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    c_files = sorted(f for f in glob.glob(os.path.join(a.clean_parts, "*_q*_*.csv"))
                     if not f.endswith("_complexity.csv"))
    assert len(c_files) == 30, f"expected 30 clean part files, got {len(c_files)}"
    clean_df = pd.concat([pd.read_csv(f) for f in c_files], ignore_index=True)
    assert set(clean_df["seed"].unique()) == {0}
    assert len(clean_df) == 90

    p_files = sorted(f for f in glob.glob(os.path.join(a.prod_parts, "*_q*_*.csv"))
                     if not f.endswith("_complexity.csv"))
    prod_full = pd.concat([pd.read_csv(f) for f in p_files], ignore_index=True)
    prod_s0 = prod_full[prod_full["seed"] == 0].copy()

    keys = ["model", "q", "label", "seed", "method"]
    m = prod_s0.merge(clean_df, on=keys, suffixes=("_prod", "_clean"))
    assert len(m) == 90
    m["abs_diff_f1"] = (m["test_f1_prod"] - m["test_f1_clean"]).abs()
    m["abs_diff_auc"] = (m["test_auc_decision_prod"] - m["test_auc_decision_clean"]).abs()
    m["diff_node"] = m["prod_node_prod"] != m["prod_node_clean"]

    unit_chk = m.groupby(["model", "q", "label", "seed"]).agg(
        prod_node=("prod_node_prod", "first"),
        clean_node=("prod_node_clean", "first"),
        diff_node=("diff_node", "all"),
        max_abs_diff_f1=("abs_diff_f1", "max"),
        max_abs_diff_auc=("abs_diff_auc", "max"),
    ).reset_index()
    assert len(unit_chk) == 30
    n_diff_nodes = int(unit_chk["diff_node"].sum())
    if n_diff_nodes != 30:
        raise RuntimeError(f"Cross-node requirement violated: only {n_diff_nodes}/30 units on different nodes")

    m[["model", "q", "label", "seed", "method", "prod_node_prod", "prod_node_clean",
       "test_f1_prod", "test_f1_clean", "abs_diff_f1", "abs_diff_auc"]].to_csv(
        os.path.join(a.out, "clean_export_diff.csv"), index=False
    )

    mean_by_clf = m.groupby("method")["abs_diff_f1"].mean().to_dict()
    max_by_clf = m.groupby("method")["abs_diff_f1"].max().to_dict()
    max_mean_diff = float(max(mean_by_clf.values()))

    sub_full = pd.concat([
        prod_full[prod_full["seed"] != 0][agg_mod.ORIG_ALL_COLS],
        clean_df[agg_mod.ORIG_ALL_COLS],
    ], ignore_index=True).sort_values(["model", "q", "label", "seed", "method"]).reset_index(drop=True)
    prod_orig = prod_full[agg_mod.ORIG_ALL_COLS].sort_values(["model", "q", "label", "seed", "method"]).reset_index(drop=True)

    comp_prod, pool_prod = agg_mod.compute_level1_and_level2(prod_orig)
    comp_sub, pool_sub = agg_mod.compute_level1_and_level2(sub_full)

    l2_changes = pool_prod.merge(pool_sub, on=["model", "label", "baseline"], suffixes=("_p", "_s"))
    l2_diff = l2_changes[l2_changes["verdict_holm20_p"] != l2_changes["verdict_holm20_s"]]
    l1_changes = comp_prod.merge(comp_sub, on=["model", "q", "label", "baseline"], suffixes=("_p", "_s"))
    l1_diff = l1_changes[l1_changes["verdict_cell_holm30_p"] != l1_changes["verdict_cell_holm30_s"]]

    n_v_changes = len(l2_diff) + len(l1_diff)
    if n_v_changes > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean_diff > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "check_seeds": [0],
        "n_units_checked": 30,
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(unit_chk["prod_node"].unique().tolist()),
        "clean_nodes": sorted(unit_chk["clean_node"].unique().tolist()),
        "tolerance": TOLERANCE,
        "mean_abs_diff_f1_by_method": {k: float(v) for k, v in mean_by_clf.items()},
        "max_abs_diff_f1_by_method": {k: float(v) for k, v in max_by_clf.items()},
        "max_mean_abs_diff": max_mean_diff,
        "substituted_level2_verdict_changes": int(len(l2_diff)),
        "substituted_level1_verdict_changes": int(len(l1_diff)),
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"lv2 clean_export verdict={verdict} diff_nodes={n_diff_nodes}/30 max_mean_abs_diff={max_mean_diff:.6e}")


if __name__ == "__main__":
    main()
