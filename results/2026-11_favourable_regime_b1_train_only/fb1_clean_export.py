#!/usr/bin/env python
"""
fb1_clean_export.py -- results/2026-11_favourable_regime_b1_train_only: evaluate the pre-specified
10% clean-export cross-node check (20/200 units: seeds 0 and 10 across 2 encoders x 5 q) against
production parts/ using the fixed tolerance and verdict rule of RUNBOOK.md Section 7.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import fb1_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_SEEDS = [0, 10]
TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    prod_df = agg.load(a.prod_parts)
    clean_df = agg.load(a.clean_parts)
    if prod_df.empty or clean_df.empty:
        raise SystemExit("Missing production or clean-export parts")

    expected_keys = [(m, q, s) for m in agg.MODELS for q in agg.QS for s in CHECK_SEEDS]
    ph = prod_df[prod_df.label == "huang"].set_index(["model", "q", "seed"])
    ch = clean_df[clean_df.label == "huang"].set_index(["model", "q", "seed"])

    rows = []
    for key in expected_keys:
        if key not in ph.index:
            raise SystemExit(f"Missing production unit {key}")
        if key not in ch.index:
            raise SystemExit(f"Missing clean-export unit {key}")
        pr, cr = ph.loc[key], ch.loc[key]
        prod_node = str(pr["slurm_node"])
        clean_node = str(cr["slurm_node"])
        r = {
            "model": key[0],
            "q": int(key[1]),
            "seed": int(key[2]),
            "prod_node": prod_node,
            "clean_node": clean_node,
            "different_node": int(prod_node != clean_node),
            "abs_diff_pos_frac_train": abs(float(cr["pos_frac_train"]) - float(pr["pos_frac_train"])),
            "abs_diff_q_tuned_acc": abs(float(cr["q_tuned_acc"]) - float(pr["q_tuned_acc"])),
            "abs_diff_rbf_tuned_acc": abs(float(cr["pca_svm_rbf_acc"]) - float(pr["pca_svm_rbf_acc"])),
            "abs_diff_lin_tuned_acc": abs(float(cr["lin_tuned_acc"]) - float(pr["lin_tuned_acc"])),
            "abs_diff_bestpooled_acc": abs(float(cr["bestpooled_acc"]) - float(pr["bestpooled_acc"])),
        }
        for cname, pref in agg.COMPARATORS.items():
            d_prod = float(pr["q_tuned_acc"]) - float(pr[f"{pref}_acc"])
            d_clean = float(cr["q_tuned_acc"]) - float(cr[f"{pref}_acc"])
            r[f"abs_diff_delta_{cname}"] = abs(d_clean - d_prod)
        rows.append(r)

    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff_nodes = int(chk["different_node"].sum())
    if n_diff_nodes != len(expected_keys):
        raise SystemExit(f"Cross-node check failed: only {n_diff_nodes}/{len(expected_keys)} ran on different nodes")

    # Substitute the 20 clean-export units into the 200-unit dataset and recompute all 18 contrasts
    sub_df = prod_df.copy()
    mask_keep = ~sub_df.apply(lambda r: (r["model"], int(r["q"]), int(r["seed"])) in set(expected_keys), axis=1)
    sub_df = pd.concat([sub_df[mask_keep], clean_df], ignore_index=True)
    sub_df = sub_df.sort_values(["model", "q", "seed", "label"]).reset_index(drop=True)

    old_df = agg.load(os.path.join(agg.STORED, "parts"))
    ml_all = pd.read_csv(os.path.join(agg.STORED, "map_level.csv"))
    r2_to_path = os.path.join(agg.STORED_R2_TO, "contrasts.csv")
    r2_to_con = pd.read_csv(r2_to_path) if os.path.exists(r2_to_path) else None

    con_prod = agg.build_contrasts(prod_df, old_df, ml_all, r2_to_con)
    con_sub = agg.build_contrasts(sub_df, old_df, ml_all, r2_to_con)
    cp = con_prod[con_prod.prep == "train_only"].set_index(["seedset", "model", "comparator"])
    cs = con_sub[con_sub.prep == "train_only"].set_index(["seedset", "model", "comparator"])

    verdict_changes_adj12 = []
    verdict_changes_holm = []
    for idx in cp.index:
        if cp.loc[idx, "reading_adj_12"] != cs.loc[idx, "reading_adj_12"]:
            verdict_changes_adj12.append({
                "contrast": list(idx),
                "prod": str(cp.loc[idx, "reading_adj_12"]),
                "clean_sub": str(cs.loc[idx, "reading_adj_12"]),
            })
        if cp.loc[idx, "reading_holm_12"] != cs.loc[idx, "reading_holm_12"]:
            verdict_changes_holm.append({
                "contrast": list(idx),
                "prod": str(cp.loc[idx, "reading_holm_12"]),
                "clean_sub": str(cs.loc[idx, "reading_holm_12"]),
            })

    metric_cols = [
        "abs_diff_q_tuned_acc",
        "abs_diff_rbf_tuned_acc",
        "abs_diff_lin_tuned_acc",
        "abs_diff_bestpooled_acc",
        "abs_diff_delta_rbf_tuned",
        "abs_diff_delta_lin_tuned",
        "abs_diff_delta_bestpooled",
    ]
    mean_diffs = {c: float(chk[c].mean()) for c in metric_cols}
    max_diffs = {c: float(chk[c].max()) for c in metric_cols}
    max_mean_diff = max(mean_diffs.values())

    kernel_nonzero = chk[
        (chk["abs_diff_q_tuned_acc"] > 1e-12)
        | (chk["abs_diff_rbf_tuned_acc"] > 1e-12)
        | (chk["abs_diff_lin_tuned_acc"] > 1e-12)
    ][["model", "q", "seed", "abs_diff_q_tuned_acc", "abs_diff_rbf_tuned_acc", "abs_diff_lin_tuned_acc"]].to_dict(orient="records")

    n_v_changes = len(verdict_changes_adj12) + len(verdict_changes_holm)
    if n_v_changes > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean_diff > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "check_seeds": CHECK_SEEDS,
        "n_units_checked": int(len(chk)),
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(chk["prod_node"].unique().tolist()),
        "clean_nodes": sorted(chk["clean_node"].unique().tolist()),
        "tolerance": TOLERANCE,
        "mean_abs_diffs": mean_diffs,
        "max_abs_diffs": max_diffs,
        "max_mean_abs_diff": float(max_mean_diff),
        "max_abs_diff_pos_frac_train": float(chk["abs_diff_pos_frac_train"].max()),
        "kernel_arms_nonzero_units": kernel_nonzero,
        "substituted_verdict_changes_adj12": len(verdict_changes_adj12),
        "substituted_verdict_changes_holm_sub": len(verdict_changes_holm),
        "verdict_changes_adj12_detail": verdict_changes_adj12,
        "verdict_changes_holm_detail": verdict_changes_holm,
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff_nodes}/{len(chk)} max_mean_abs_diff={max_mean_diff:.6f}")


if __name__ == "__main__":
    main()
