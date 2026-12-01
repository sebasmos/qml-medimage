#!/usr/bin/env python
"""
r4to_clean_export.py -- compare 10% clean-export cross-node check (seed 0 across all 16 cells)
against production parts/ for results/2026-11_method_chexpert_insurance_train_only.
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

_spec = importlib.util.spec_from_file_location("r4to_agg", os.path.join(HERE, "r4to_aggregate.py"))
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

    c_files = sorted(f for f in glob.glob(os.path.join(a.clean_parts, "*_q*.csv"))
                     if not os.path.basename(f).startswith("geom_"))
    assert len(c_files) == 16, f"expected 16 clean part files, got {len(c_files)}"
    clean_df = pd.concat([pd.read_csv(f) for f in c_files], ignore_index=True)
    assert set(clean_df["seed"].unique()) == {0}, clean_df["seed"].unique()
    assert len(clean_df) == 16 * 9, len(clean_df)

    p_files = sorted(f for f in glob.glob(os.path.join(a.prod_parts, "*_q*.csv"))
                     if not os.path.basename(f).startswith("geom_"))
    prod_full = pd.concat([pd.read_csv(f) for f in p_files], ignore_index=True)
    prod_s0 = prod_full[prod_full["seed"] == 0].copy()

    keys = ["model", "q", "seed", "classifier"]
    m = prod_s0.merge(clean_df, on=keys, suffixes=("_prod", "_clean"))
    assert len(m) == 144, len(m)
    m["abs_diff_f1"] = (m["test_f1_prod"] - m["test_f1_clean"]).abs()
    m["abs_diff_auc"] = (m["test_auc_prod"] - m["test_auc_clean"]).abs()
    m["diff_node"] = m["prod_node_prod"] != m["prod_node_clean"]

    unit_chk = m.groupby(["model", "q", "seed"]).agg(
        prod_node=("prod_node_prod", "first"),
        clean_node=("prod_node_clean", "first"),
        diff_node=("diff_node", "all"),
        max_abs_diff_f1=("abs_diff_f1", "max"),
        max_abs_diff_auc=("abs_diff_auc", "max"),
    ).reset_index()
    assert len(unit_chk) == 16
    n_diff_nodes = int(unit_chk["diff_node"].sum())
    if n_diff_nodes != 16:
        raise RuntimeError(f"Cross-node requirement violated: only {n_diff_nodes}/16 units on different nodes")

    m[["model", "q", "seed", "classifier", "prod_node_prod", "prod_node_clean",
       "test_f1_prod", "test_f1_clean", "abs_diff_f1", "abs_diff_auc"]].to_csv(
        os.path.join(a.out, "clean_export_diff.csv"), index=False
    )

    mean_by_clf = m.groupby("classifier")["abs_diff_f1"].mean().to_dict()
    max_by_clf = m.groupby("classifier")["abs_diff_f1"].max().to_dict()
    max_mean_diff = float(max(mean_by_clf.values()))
    det_clfs = [c for c in mean_by_clf if c != "svm_rbf_cv"]
    det_max_abs = float(max(max_by_clf[c] for c in det_clfs))

    # Substitute seed 0 clean rows into full 10-seed table and re-evaluate all primary verdicts
    sub_full = pd.concat([
        prod_full[prod_full["seed"] != 0][agg_mod.ORIG_ALL_COLS],
        clean_df[agg_mod.ORIG_ALL_COLS],
    ], ignore_index=True)
    prod_orig = prod_full[agg_mod.ORIG_ALL_COLS].copy()

    comp_prod = pd.DataFrame(agg_mod.r4.paired_rows(prod_orig, "test_f1") + agg_mod.r4.paired_rows(prod_orig, "test_auc"))
    comp_sub = pd.DataFrame(agg_mod.r4.paired_rows(sub_full, "test_f1") + agg_mod.r4.paired_rows(sub_full, "test_auc"))
    eq_both = agg_mod.compute_encoder_equiv({"prod": prod_orig, "sub": sub_full})
    ev_prod = agg_mod.evaluate_all_verdicts(comp_prod, eq_both["prod"])
    ev_sub = agg_mod.evaluate_all_verdicts(comp_sub, eq_both["sub"])

    verdict_changes = []
    if ev_prod["q1_bandA_vs_linear"]["verdict"] != ev_sub["q1_bandA_vs_linear"]["verdict"]:
        verdict_changes.append("q1_bandA_vs_linear")
    if ev_prod["q2_bandA_vs_rbf"]["verdict"] != ev_sub["q2_bandA_vs_rbf"]["verdict"]:
        verdict_changes.append("q2_bandA_vs_rbf")
    for k in ev_prod["pooled"]:
        if ev_prod["pooled"][k]["verdict"] != ev_sub["pooled"][k]["verdict"]:
            verdict_changes.append(f"pooled_{k}")
    for k in ev_prod["encoder_equiv"]:
        if ev_prod["encoder_equiv"][k] != ev_sub["encoder_equiv"][k]:
            verdict_changes.append(f"encoder_equiv_{k}")

    if verdict_changes:
        verdict = "NOT REPRODUCED"
    elif max_mean_diff > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "check_seeds": [0],
        "n_units_checked": 16,
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(unit_chk["prod_node"].unique().tolist()),
        "clean_nodes": sorted(unit_chk["clean_node"].unique().tolist()),
        "tolerance": TOLERANCE,
        "mean_abs_diff_f1_by_classifier": {k: float(v) for k, v in mean_by_clf.items()},
        "max_abs_diff_f1_by_classifier": {k: float(v) for k, v in max_by_clf.items()},
        "deterministic_fixed_c_max_abs_diff_f1": det_max_abs,
        "max_mean_abs_diff": max_mean_diff,
        "substituted_verdict_changes": verdict_changes,
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"r4 clean_export verdict={verdict} diff_nodes={n_diff_nodes}/16 max_mean_abs_diff={max_mean_diff:.6e} det_max={det_max_abs:.6e}")


if __name__ == "__main__":
    main()
