#!/usr/bin/env python
"""
flqto_clean_export.py -- evaluates the 16/160 (10.0% exact: seeds 0 and 10 across
both encoders and q in {20, 24, 28, 32}) path-scoped cross-node clean-export check
for GAP-5d.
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
CHECK_SEEDS = [0, 10]
TOL_MEAN = 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("flqto_agg", os.path.join(HERE, "flqto_aggregate.py"))
    agg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agg)

    prod_df = agg.load_parts(a.prod_parts)
    conc_q4_16 = pd.read_csv(os.path.join(a.prod_parts, "conc_q4_16.csv"), float_precision="round_trip")
    svspot_df = pd.read_csv(os.path.join(a.prod_parts, "sv_spot_check.csv"), float_precision="round_trip")

    c_files = sorted(glob.glob(os.path.join(a.clean_parts, "*_bsp_r2_q*_s*.csv")))
    if len(c_files) != 16:
        raise SystemExit(f"Expected 16 clean-export files (seeds 0, 10), found {len(c_files)}")
    clean_df = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in c_files], ignore_index=True)
    clean_df["q"] = clean_df["q"].astype(int)
    clean_df["seed"] = clean_df["seed"].astype(int)
    clean_df = clean_df.sort_values(["model", "q", "seed"]).reset_index(drop=True)

    det_cols = ["pos_frac_train", "pos_frac_test", "offdiag_mean", "q_A_acc", "rbf_A_acc", "lin_A_acc", "krr_rbf_acc", "k4_pca_logreg_acc", "k4_full_logreg_acc"]
    rows = []
    for _, cr in clean_df.iterrows():
        pr = prod_df[(prod_df.model == cr.model) & (prod_df.q == cr.q) & (prod_df.seed == cr.seed)].iloc[0]
        rows.append(
            {
                "model": cr["model"],
                "q": int(cr["q"]),
                "seed": int(cr["seed"]),
                "prod_node": str(pr["slurm_node"]),
                "clean_node": str(cr["slurm_node"]),
                "different_node": int(str(pr["slurm_node"]) != str(cr["slurm_node"])),
                "abs_diff_q_A_acc": abs(float(cr["q_A_acc"]) - float(pr["q_A_acc"])),
                "abs_diff_best_all_acc": abs(float(cr["best_all_acc"]) - float(pr["best_all_acc"])),
                "abs_diff_lead_best": abs(float(cr["lead_best"]) - float(pr["lead_best"])),
                "max_det_arm_abs_diff": max(abs(float(cr[c]) - float(pr[c])) for c in det_cols),
            }
        )
    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff_nodes = int(chk["different_node"].sum())
    if n_diff_nodes != 16:
        raise SystemExit(f"Cross-node requirement failed: {n_diff_nodes}/16 on different nodes")

    # Substitute 16 clean-export units into 160-unit dataset and verify 0 verdict changes
    keys = {(r["model"], int(r["q"]), int(r["seed"])) for _, r in clean_df.iterrows()}
    keep_mask = ~prod_df.apply(lambda r: (r["model"], int(r["q"]), int(r["seed"])) in keys, axis=1)
    sub_df = pd.concat([prod_df[keep_mask], clean_df], ignore_index=True).sort_values(["model", "q", "seed"]).reset_index(drop=True)

    _, _, _, _, _, _, _, _, _, _, _, vc_prod, dec_prod = agg.compute_all(prod_df, conc_q4_16, svspot_df)
    _, _, _, _, _, _, _, _, _, _, _, vc_sub, dec_sub = agg.compute_all(sub_df, conc_q4_16, svspot_df)

    verdict_changes = []
    if dec_prod["headline"]["both encoders"] != dec_sub["headline"]["both encoders"]:
        verdict_changes.append({"scope": "headline", "prod": dec_prod["headline"]["both encoders"], "clean_sub": dec_sub["headline"]["both encoders"]})
    for m in agg.MODELS:
        for q in agg.Q_NEW:
            cp = dec_prod["per_qubit_count"][m][str(q)]["outcome"]
            cs = dec_sub["per_qubit_count"][m][str(q)]["outcome"]
            if cp != cs:
                verdict_changes.append({"scope": f"{m}:q{q}", "prod": cp, "clean_sub": cs})
    for idx in range(len(vc_prod)):
        if vc_prod.loc[idx, "reading_TO"] != vc_sub.loc[idx, "reading_TO"]:
            verdict_changes.append(
                {
                    "scope": f"{vc_prod.loc[idx, 'model']}:q{vc_prod.loc[idx, 'q']}:{vc_prod.loc[idx, 'seedset']}",
                    "prod": str(vc_prod.loc[idx, "reading_TO"]),
                    "clean_sub": str(vc_sub.loc[idx, "reading_TO"]),
                }
            )

    metric_cols = ["abs_diff_q_A_acc", "abs_diff_best_all_acc", "abs_diff_lead_best"]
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
        "check_seeds": CHECK_SEEDS,
        "n_units_checked": int(len(chk)),
        "fraction_of_production_units": round(len(chk) / 160.0, 4),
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
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff_nodes}/16 max_mean_diff={max_mean_diff:.6f}")


if __name__ == "__main__":
    main()
