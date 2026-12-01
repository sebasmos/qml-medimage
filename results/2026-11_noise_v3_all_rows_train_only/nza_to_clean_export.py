#!/usr/bin/env python
"""
nza_to_clean_export.py -- results/2026-11_noise_v3_all_rows_train_only:
Evaluate the pre-specified 10% clean-export cross-node check (2/20 units: seed 0, tasks 20 and 50).
"""
import argparse
import json
import os

import pandas as pd

import nza_to_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
TOL_METRIC = 0.0042
TOL_KERN = 1e-10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    pM, pK = agg.load_parts(a.prod_parts)
    cM, cK = agg.load_parts(a.clean_parts)

    _, p_ps, _, _, _, _, _, _, _ = agg.compute_all_tables(pM, pK)
    _, c_ps, _, _, _, _, _, _, _ = agg.compute_all_tables(cM, cK)

    p0 = p_ps[p_ps["seed"] == 0].merge(
        c_ps[c_ps["seed"] == 0],
        on=["model", "q", "seed", "arm", "level", "mode", "proj", "key"],
        suffixes=("_prod", "_clean"),
    )
    k0 = pK[pK["seed"] == 0].merge(
        cK[cK["seed"] == 0],
        on=["model", "q", "seed", "level"],
        suffixes=("_prod", "_clean"),
    )

    hosts = k0[k0["level"] == "noiseless"][["model", "q", "slurm_node_prod", "slurm_node_clean"]].copy()
    hosts["different_node"] = (hosts["slurm_node_prod"] != hosts["slurm_node_clean"]).astype(int)
    n_diff = int(hosts["different_node"].sum())
    if len(hosts) != 2 or n_diff != 2:
        raise SystemExit(f"Cross-node check failed: {n_diff}/{len(hosts)} on different nodes (expected 2)")

    p0 = p0.merge(hosts, on=["model", "q"])
    p0["abs_diff_f1"] = (p0["test_f1_clean"] - p0["test_f1_prod"]).abs()
    p0["abs_diff_auc"] = (p0["test_auc_clean"] - p0["test_auc_prod"]).abs()
    p0.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    k_noisy = k0[k0["level"] != "noiseless"]
    max_k_off = float((k0["train_offdiag_mean_clean"] - k0["train_offdiag_mean_prod"]).abs().max())
    max_k_slope = float((k_noisy["affine_slope_clean"] - k_noisy["affine_slope_prod"]).abs().max())
    max_k_r2 = float((k_noisy["affine_r2_clean"] - k_noisy["affine_r2_prod"]).abs().max())
    max_kern = max(max_k_off, max_k_slope, max_k_r2)

    subM = pd.concat([pM[pM["seed"] != 0], cM[cM["seed"] == 0]], ignore_index=True)
    subK = pd.concat([pK[pK["seed"] != 0], cK[cK["seed"] == 0]], ignore_index=True)
    con_prod, _, _ = agg.evaluate(pM, pK, out_dir=None)
    con_sub, _, _ = agg.evaluate(subM, subK, out_dir=None)

    vchanges = []
    for (_, rp), (_, rs) in zip(con_prod.iterrows(), con_sub.iterrows()):
        if str(rp["reading"]) != str(rs["reading"]):
            vchanges.append({
                "cell": f"{rp['contrast']}:{rp['metric']}:{rp['model']}:q{int(rp['q'])}:{rp['level']}:{rp['mode']}:{rp['proj']}",
                "prod": str(rp["reading"]),
                "sub": str(rs["reading"]),
            })

    checked_keys = {"q|noiseless|exp|raw", "q|base|exp|psd", "q|base|shots|psd", "rbf_cv|classical|features|none"}
    p0_chk = p0[p0["key"].isin(checked_keys)]
    mean_f1 = float(p0_chk["abs_diff_f1"].mean())
    mean_auc = float(p0_chk["abs_diff_auc"].mean())
    max_f1 = float(p0_chk["abs_diff_f1"].max())
    max_auc = float(p0_chk["abs_diff_auc"].max())

    if len(vchanges) > 0:
        verdict = "NOT REPRODUCED"
    elif max(mean_f1, mean_auc) > TOL_METRIC or max_kern > TOL_KERN:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "n_tasks_checked": 2,
        "n_different_nodes": n_diff,
        "prod_nodes": sorted(hosts["slurm_node_prod"].unique().tolist()),
        "clean_nodes": sorted(hosts["slurm_node_clean"].unique().tolist()),
        "tolerance_metric": TOL_METRIC,
        "tolerance_kernel": TOL_KERN,
        "mean_abs_diff_f1": mean_f1,
        "mean_abs_diff_auc": mean_auc,
        "max_abs_diff_f1": max_f1,
        "max_abs_diff_auc": max_auc,
        "max_abs_diff_kernel_offdiag": max_k_off,
        "max_abs_diff_kernel_slope": max_k_slope,
        "max_abs_diff_kernel_r2": max_k_r2,
        "substituted_verdict_changes": len(vchanges),
        "verdict_changes_detail": vchanges,
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff}/2 mean_f1={mean_f1:.3e} mean_auc={mean_auc:.3e} max_kern={max_kern:.3e}")


if __name__ == "__main__":
    main()
