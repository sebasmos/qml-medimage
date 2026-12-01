#!/usr/bin/env python
"""
wgto_clean_export.py -- evaluates the 10% path-scoped cross-node clean-export check for GAP-5b
(80 of 800 newly refitted units: seeds 0 and 10 across all 4 newly refitted maps, both encoders, 5 q).

Verifies clean_node != prod_node on all 80 units, computes per-unit absolute differences at k*,
substitutes the 80 clean-export units into the 800-unit dataset (combined with stored TO bsp_r2),
recomputes k*, headline outcome, per-map holds, and all 90 stage-k* Holm-12 contrasts, and writes
clean_export_check.csv, clean_export_summary.json, and export_commit.txt.
"""
import argparse
import glob
import json
import os

import pandas as pd

import wgto_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_SEEDS = [0, 10]
TOLERANCE = 0.0042  # 1 / 237 test rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    prod_df4 = agg.load_parts4(a.prod_parts)
    clean_files = sorted(glob.glob(os.path.join(a.clean_parts, "*_clean.csv")))
    if len(clean_files) != len(agg.MAPS_4):
        raise SystemExit(f"Expected {len(agg.MAPS_4)} clean-export files, found {len(clean_files)}")
    clean_df4 = pd.concat([pd.read_csv(f) for f in clean_files], ignore_index=True)
    clean_df4 = clean_df4.sort_values(["model", "variant", "q", "seed"]).reset_index(drop=True)

    expected_keys = sorted(
        (m, v, q, s)
        for m in agg.MODELS for v in agg.MAPS_4 for q in agg.QS for s in CHECK_SEEDS
    )

    _, ok_prod = agg.assemble_5map_df(prod_df4)
    key_set = set(expected_keys)
    mask_keep = ~prod_df4.apply(lambda r: (r["model"], r["variant"], int(r["q"]), int(r["seed"])) in key_set, axis=1)
    sub_df4 = pd.concat([prod_df4[mask_keep], clean_df4], ignore_index=True).sort_values(["model", "variant", "q", "seed"]).reset_index(drop=True)
    _, ok_sub = agg.assemble_5map_df(sub_df4)

    om_to = pd.read_csv(os.path.join(agg.STORED_GAP5A_TO, "map_level.csv"))
    om_to = om_to[(om_to.label == "huang") & (om_to.quantum_arm == "q_tuned")]
    oc_to = pd.read_csv(os.path.join(agg.STORED_GAP5A_TO, "cells.csv"))
    oc_to = oc_to[(oc_to.label == "huang") & (oc_to.quantum_arm == "q_tuned")]

    _, maps_prod, _, k_prod, _, pm_prod, oc_prod, _, _ = agg.evaluate_widegrid(ok_prod, om_to, oc_to)
    _, maps_sub, _, k_sub, _, pm_sub, oc_sub, _, _ = agg.evaluate_widegrid(ok_sub, om_to, oc_to)

    # Per-unit comparison at k_prod (both prod and clean assembled with identical TO RF/HGB/MLP baselines)
    ph = ok_prod[ok_prod.variant.isin(agg.MAPS_4)].set_index(["model", "variant", "q", "seed"])
    ch = ok_sub[ok_sub.variant.isin(agg.MAPS_4)].set_index(["model", "variant", "q", "seed"])
    clean_raw_idx = clean_df4.set_index(["model", "variant", "q", "seed"])
    if sorted(clean_raw_idx.index.tolist()) != expected_keys:
        raise SystemExit(f"Clean-export keys mismatch: got {len(clean_raw_idx)} vs {len(expected_keys)}")

    rows = []
    for key in expected_keys:
        pr = ph.loc[key]
        cr = ch.loc[key]
        pnode = str(pr["slurm_node"])
        cnode = str(clean_raw_idx.loc[key, "slurm_node"])
        r = {
            "model": key[0], "variant": key[1], "q": int(key[2]), "seed": int(key[3]),
            "prod_node": pnode, "clean_node": cnode, "different_node": int(pnode != cnode),
            "abs_diff_pos_frac_train": abs(float(cr["pos_frac_train"]) - float(pr["pos_frac_train"])),
            "abs_diff_q_acc": abs(float(cr[f"k{k_prod}_q_acc"]) - float(pr[f"k{k_prod}_q_acc"])),
            "abs_diff_rbf_acc": abs(float(cr[f"k{k_prod}_rbf_acc"]) - float(pr[f"k{k_prod}_rbf_acc"])),
            "abs_diff_lin_acc": abs(float(cr[f"k{k_prod}_lin_acc"]) - float(pr[f"k{k_prod}_lin_acc"])),
            "abs_diff_bestpooled_acc": abs(float(cr[f"k{k_prod}_bestpooled_acc"]) - float(pr[f"k{k_prod}_bestpooled_acc"])),
        }
        for cname, pref in agg.COMP_PREFIX.items():
            dp = float(pr[f"k{k_prod}_q_acc"]) - float(pr[f"k{k_prod}_{pref}_acc"])
            dc = float(cr[f"k{k_prod}_q_acc"]) - float(cr[f"k{k_prod}_{pref}_acc"])
            r[f"abs_diff_delta_{cname}"] = abs(dc - dp)
        rows.append(r)

    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff_nodes = int(chk["different_node"].sum())
    if n_diff_nodes != len(expected_keys):
        raise SystemExit(f"Cross-node check failed: only {n_diff_nodes}/{len(expected_keys)} ran on different nodes")

    mp = maps_prod[(maps_prod.stage == k_prod) & (maps_prod.metric == "acc")].set_index(["seedset", "model", "variant", "comparator"])
    ms = maps_sub[(maps_sub.stage == k_sub) & (maps_sub.metric == "acc")].set_index(["seedset", "model", "variant", "comparator"])

    verdict_changes = []
    for idx in mp.index:
        vp = agg.verdict_3way(float(mp.loc[idx, "delta_mean"]), float(mp.loc[idx, "p_holm"]))
        vs = agg.verdict_3way(float(ms.loc[idx, "delta_mean"]), float(ms.loc[idx, "p_holm"]))
        if vp != vs:
            verdict_changes.append({"contrast": list(idx), "prod": vp, "clean_sub": vs})

    rule_changes = []
    if k_prod != k_sub:
        rule_changes.append({"field": "stage_used", "prod": k_prod, "clean_sub": k_sub})
    if oc_prod != oc_sub:
        rule_changes.append({"field": "outcome_class", "prod": oc_prod, "clean_sub": oc_sub})
    for v in agg.MAPS_5:
        for fld in ["holds_s0-9", "holds_s10-19", "favourable_vs_rbf_tuned_both_encoders_s0-9", "favourable_vs_rbf_tuned_both_encoders_s10-19"]:
            if pm_prod[v][fld] != pm_sub[v][fld]:
                rule_changes.append({"field": f"{v}.{fld}", "prod": pm_prod[v][fld], "clean_sub": pm_sub[v][fld]})

    metric_cols = [
        "abs_diff_q_acc", "abs_diff_rbf_acc", "abs_diff_lin_acc", "abs_diff_bestpooled_acc",
        "abs_diff_delta_rbf_tuned", "abs_diff_delta_lin_tuned", "abs_diff_delta_bestpooled",
    ]
    mean_diffs = {c: float(chk[c].mean()) for c in metric_cols}
    max_diffs = {c: float(chk[c].max()) for c in metric_cols}
    max_mean_diff = max(mean_diffs.values())

    kernel_nonzero = chk[
        (chk["abs_diff_q_acc"] > 1e-12) | (chk["abs_diff_rbf_acc"] > 1e-12) | (chk["abs_diff_lin_acc"] > 1e-12)
    ][["model", "variant", "q", "seed", "abs_diff_q_acc", "abs_diff_rbf_acc", "abs_diff_lin_acc"]].to_dict(orient="records")

    if len(verdict_changes) > 0 or len(rule_changes) > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean_diff > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "check_seeds": CHECK_SEEDS,
        "stage_checked": int(k_prod),
        "n_units_checked": int(len(chk)),
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(chk["prod_node"].unique().tolist()),
        "clean_nodes": sorted(chk["clean_node"].unique().tolist()),
        "tolerance": TOLERANCE,
        "mean_abs_diffs": mean_diffs,
        "max_abs_diffs": max_diffs,
        "max_mean_abs_diff": float(max_mean_diff),
        "max_abs_diff_pos_frac_train": float(chk["abs_diff_pos_frac_train"].max()),
        "kernel_arms_nonzero_units_count": len(kernel_nonzero),
        "kernel_arms_nonzero_units": kernel_nonzero[:50],
        "substituted_verdict_changes_all5": len(verdict_changes),
        "substituted_rule_changes": len(rule_changes),
        "verdict_changes_detail": verdict_changes,
        "rule_changes_detail": rule_changes,
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(
        f"wgto_clean_export verdict={verdict} diff_nodes={n_diff_nodes}/{len(chk)} "
        f"max_mean_abs_diff={max_mean_diff:.6f} v_chg={len(verdict_changes)} r_chg={len(rule_changes)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
