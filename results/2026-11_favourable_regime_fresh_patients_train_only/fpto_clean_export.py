#!/usr/bin/env python
"""
fpto_clean_export.py -- evaluates the 10/70 (14.3% >= 10%, draw:0) path-scoped
cross-node clean-export check for GAP-5c.
"""
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402

import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TOL_MEAN = 0.005
TOL_DET = 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("fpto_agg", os.path.join(HERE, "fpto_aggregate.py"))
    agg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agg)

    prod_df = agg.load_parts(a.prod_parts)
    c_files = sorted(glob.glob(os.path.join(a.clean_parts, "*_bsp_r2_q*_d0.csv")))
    if len(c_files) != 10:
        raise SystemExit(f"Expected 10 clean-export files for draw:0, found {len(c_files)}")
    clean_df = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in c_files], ignore_index=True)
    clean_df["draw"] = clean_df["draw_or_seed"].astype(int)
    clean_df["q"] = clean_df["q"].astype(int)
    clean_df = clean_df.sort_values(["model", "q", "draw"]).reset_index(drop=True)

    rows = []
    det_cols = ["pos_frac_train", "pos_frac_test", "q_A_acc", "rbf_A_acc", "lin_A_acc", "krr_rbf_acc", "k4_pca_logreg_acc", "k4_full_logreg_acc"]
    for _, cr in clean_df.iterrows():
        pr = prod_df[(prod_df.model == cr.model) & (prod_df.q == cr.q) & (prod_df.draw == cr.draw)].iloc[0]
        r = {
            "model": cr["model"],
            "q": int(cr["q"]),
            "draw": int(cr["draw"]),
            "prod_node": str(pr["slurm_node"]),
            "clean_node": str(cr["slurm_node"]),
            "different_node": int(str(pr["slurm_node"]) != str(cr["slurm_node"])),
            "abs_diff_q_nc_acc": abs(float(cr["q_nc_acc"]) - float(pr["q_nc_acc"])),
            "abs_diff_best_acc": abs(float(cr["best_acc"]) - float(pr["best_acc"])),
            "abs_diff_lead": abs(float(cr["lead"]) - float(pr["lead"])),
            "max_det_arm_abs_diff": max(abs(float(cr[c]) - float(pr[c])) for c in det_cols),
        }
        rows.append(r)

    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff_nodes = int(chk["different_node"].sum())
    if n_diff_nodes != 10:
        raise SystemExit(f"Cross-node requirement failed: {n_diff_nodes}/10 on different nodes")

    # Substitute draw:0 clean-export units into 70-unit production dataset and verify 0 verdict changes
    sub_df = pd.concat([prod_df[prod_df.draw != 0], clean_df], ignore_index=True).sort_values(["model", "q", "draw"]).reset_index(drop=True)
    _, _, con_prod, _, _, _, _, _, dec_prod = agg.compute_all(prod_df)
    _, _, con_sub, _, _, _, _, _, dec_sub = agg.compute_all(sub_df)

    verdict_changes = []
    if dec_prod["outcome_train_only_primary_matched_to_ref"] != dec_sub["outcome_train_only_primary_matched_to_ref"]:
        verdict_changes.append({"scope": "headline", "prod": dec_prod["outcome_train_only_primary_matched_to_ref"], "clean_sub": dec_sub["outcome_train_only_primary_matched_to_ref"]})
    for m in agg.MODELS:
        vp = str(con_prod[con_prod.model == m].iloc[0]["reading"])
        vs = str(con_sub[con_sub.model == m].iloc[0]["reading"])
        if vp != vs:
            verdict_changes.append({"scope": m, "prod": vp, "clean_sub": vs})

    metric_cols = ["abs_diff_q_nc_acc", "abs_diff_best_acc", "abs_diff_lead"]
    mean_diffs = {c: float(chk[c].mean()) for c in metric_cols}
    max_diffs = {c: float(chk[c].max()) for c in metric_cols}
    max_mean_diff = max(mean_diffs.values())

    if verdict_changes:
        verdict = "NOT REPRODUCED"
    elif max_mean_diff > TOL_MEAN:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "check_draw": 0,
        "n_units_checked": int(len(chk)),
        "fraction_of_production_units": round(len(chk) / 70.0, 4),
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(chk["prod_node"].unique().tolist()),
        "clean_nodes": sorted(chk["clean_node"].unique().tolist()),
        "tolerance_mean_abs_diff": TOL_MEAN,
        "mean_abs_diffs": mean_diffs,
        "max_abs_diffs": max_diffs,
        "max_mean_abs_diff": float(max_mean_diff),
        "max_deterministic_arm_abs_diff": float(chk["max_det_arm_abs_diff"].max()),
        "substituted_verdict_changes": len(verdict_changes),
        "verdict_changes_detail": verdict_changes,
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff_nodes}/10 max_mean_diff={max_mean_diff:.6f}")


if __name__ == "__main__":
    main()
