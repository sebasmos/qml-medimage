#!/usr/bin/env python
"""
b01_clean_export.py -- results/2026-11_public_b01_train_only: evaluate the pre-specified 10%
clean-export cross-node check (120/1,200 B01 + 20/200 B01b units: seeds 0,10,..,90).
"""
import argparse
import json
import os

import pandas as pd

import b01_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
CE_SEEDS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-root", default=HERE)
    ap.add_argument("--clean-root", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    pr, pg = agg.load_res_geo(os.path.join(a.prod_root, "parts_b01"))
    cr, cg = agg.load_res_geo(os.path.join(a.clean_root, "parts_b01"))
    pc12, cc12 = agg.load_b01b_parts(os.path.join(a.prod_root, "parts_b01b_c12")), agg.load_b01b_parts(os.path.join(a.clean_root, "parts_b01b_c12"))
    pc7m, cc7m = agg.load_b01b_parts(os.path.join(a.prod_root, "parts_b01b_c7m")), agg.load_b01b_parts(os.path.join(a.clean_root, "parts_b01b_c7m"))

    p10 = pr[pr["seed"].isin(CE_SEEDS)].merge(
        cr[cr["seed"].isin(CE_SEEDS)],
        on=["model", "q", "planted", "seed", "method"], suffixes=("_prod", "_clean"),
    )
    p10["different_node"] = (p10["slurm_node_prod"] != p10["slurm_node_clean"]).astype(int)
    p10["abs_diff_auc"] = (p10["auc_clean"] - p10["auc_prod"]).abs()

    b12 = pc12[pc12["seed"].isin(CE_SEEDS)].merge(cc12[cc12["seed"].isin(CE_SEEDS)], on=["model", "q", "seed", "method"], suffixes=("_prod", "_clean"))
    b12["planted"] = "b01b_c12"
    b12["different_node"] = (b12["slurm_node_prod"] != b12["slurm_node_clean"]).astype(int)
    b12["abs_diff_auc"] = (b12["auc_clean"] - b12["auc_prod"]).abs()

    b7m = pc7m[pc7m["seed"].isin(CE_SEEDS)].merge(cc7m[cc7m["seed"].isin(CE_SEEDS)], on=["model", "q", "seed", "method"], suffixes=("_prod", "_clean"))
    b7m["planted"] = "b01b_c7m"
    b7m["different_node"] = (b7m["slurm_node_prod"] != b7m["slurm_node_clean"]).astype(int)
    b7m["abs_diff_auc"] = (b7m["auc_clean"] - b7m["auc_prod"]).abs()

    all_chk = pd.concat([
        p10[["model", "q", "planted", "seed", "method", "slurm_node_prod", "slurm_node_clean", "different_node", "auc_prod", "auc_clean", "abs_diff_auc"]],
        b12[["model", "q", "planted", "seed", "method", "slurm_node_prod", "slurm_node_clean", "different_node", "auc_prod", "auc_clean", "abs_diff_auc"]],
        b7m[["model", "q", "planted", "seed", "method", "slurm_node_prod", "slurm_node_clean", "different_node", "auc_prod", "auc_clean", "abs_diff_auc"]],
    ], ignore_index=True)
    all_chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    u = all_chk.groupby(["model", "q", "planted", "seed"]).agg(
        prod_node=("slurm_node_prod", "first"),
        clean_node=("slurm_node_clean", "first"),
        different_node=("different_node", "min"),
    ).reset_index()
    n_diff = int(u["different_node"].sum())
    if len(u) != 140 or n_diff != 140:
        raise SystemExit(f"Cross-node check failed: {n_diff}/{len(u)} on different nodes (expected 140)")

    # Substitute the 10% clean-export seeds into the full 1,200 + 200 dataset
    sub = lambda p, c: pd.concat([p[~p["seed"].isin(CE_SEEDS)], c[c["seed"].isin(CE_SEEDS)]], ignore_index=True)
    _, _, vc_prod, _ = agg.evaluate(pr, pg, pc12, pc7m, out_dir=None)
    _, _, vc_sub, _ = agg.evaluate(sub(pr, cr), sub(pg, cg), sub(pc12, cc12), sub(pc7m, cc7m), out_dir=None)
    vchanges = []
    for (_, rp), (_, rs) in zip(vc_prod.iterrows(), vc_sub.iterrows()):
        if rp["verdict_to"] != rs["verdict_to"]:
            vchanges.append({"group": rp["group"], "item": rp["item"], "prod": rp["verdict_to"], "sub": rs["verdict_to"]})

    key_methods = ["fid_cv", "pqk_cv", "rbf_cv", "bar_cvsel", "HB_avg", "C7t_avg", "HB_alignf", "C7t_alignf", "C12_avg", "C7m_avg"]
    mean_by_m = {m: float(all_chk[all_chk["method"] == m]["abs_diff_auc"].mean()) for m in key_methods if (all_chk["method"] == m).any()}
    max_by_m = {m: float(all_chk[all_chk["method"] == m]["abs_diff_auc"].max()) for m in key_methods if (all_chk["method"] == m).any()}
    max_mean = max(mean_by_m.values())

    if len(vchanges) > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = dict(
        export_commit=a.export_commit,
        check_seeds=CE_SEEDS,
        n_units_checked=int(len(u)),
        n_different_nodes=n_diff,
        prod_nodes=sorted(u["prod_node"].unique().tolist()),
        clean_nodes=sorted(u["clean_node"].unique().tolist()),
        tolerance=TOLERANCE,
        mean_abs_auc_by_method=mean_by_m,
        max_abs_auc_by_method=max_by_m,
        max_mean_abs_auc_diff=float(max_mean),
        overall_max_abs_auc_diff=float(all_chk["abs_diff_auc"].max()),
        substituted_verdict_changes=len(vchanges),
        verdict_changes_detail=vchanges,
        verdict=verdict,
    )
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff}/140 max_mean={max_mean:.6e} max_all={all_chk['abs_diff_auc'].max():.6e}")


if __name__ == "__main__":
    main()
