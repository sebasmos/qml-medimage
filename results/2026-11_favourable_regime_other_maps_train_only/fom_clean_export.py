#!/usr/bin/env python
"""
fom_clean_export.py -- evaluates the 10% path-scoped cross-node clean-export check for GAP-5a
(200 of 2,000 units: seeds 0 and 10 across all 10 newly refitted maps, both encoders, 5 q).

Verifies clean_node != prod_node on all 200 units, measures per-unit absolute differences, substitutes
the 200 clean-export units into the 2,000-unit dataset (combined with stored TO bsp_r2 and bsp_b1),
recomputes all 216 Holm-12 contrasts and R1/R2/P_R1/P_R2/headline outcomes, and writes
clean_export_check.csv, clean_export_summary.json, and export_commit.txt.
"""
import argparse
import glob
import json
import os

import pandas as pd

import fom_aggregate as agg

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

    prod_df = agg.load_parts(a.prod_parts)
    clean_files = sorted(glob.glob(os.path.join(a.clean_parts, "*_clean.csv")))
    if len(clean_files) != len(agg.OTHER_10):
        raise SystemExit(f"Expected {len(agg.OTHER_10)} clean-export files, found {len(clean_files)}")
    clean_df = pd.concat([pd.read_csv(f) for f in clean_files], ignore_index=True)
    clean_df = clean_df.sort_values(["model", "variant", "q", "seed", "label"]).reset_index(drop=True)

    expected_keys = sorted(
        (m, v, q, s)
        for m in agg.MODELS for v in agg.OTHER_10 for q in agg.QS for s in CHECK_SEEDS
    )
    ph = prod_df[prod_df.label == "huang"].set_index(["model", "variant", "q", "seed"])
    ch = clean_df[clean_df.label == "huang"].set_index(["model", "variant", "q", "seed"])
    if sorted(ch.index.tolist()) != expected_keys:
        raise SystemExit(f"Clean-export huang keys mismatch: got {len(ch)} vs expected {len(expected_keys)}")

    rows = []
    for key in expected_keys:
        pr = ph.loc[key]
        cr = ch.loc[key]
        pnode = str(pr["slurm_node"])
        cnode = str(cr["slurm_node"])
        r = {
            "model": key[0],
            "variant": key[1],
            "q": int(key[2]),
            "seed": int(key[3]),
            "prod_node": pnode,
            "clean_node": cnode,
            "different_node": int(pnode != cnode),
            "abs_diff_pos_frac_train": abs(float(cr["pos_frac_train"]) - float(pr["pos_frac_train"])),
            "abs_diff_q_tuned_acc": abs(float(cr["q_tuned_acc"]) - float(pr["q_tuned_acc"])),
            "abs_diff_rbf_tuned_acc": abs(float(cr["pca_svm_rbf_acc"]) - float(pr["pca_svm_rbf_acc"])),
            "abs_diff_lin_tuned_acc": abs(float(cr["lin_tuned_acc"]) - float(pr["lin_tuned_acc"])),
            "abs_diff_bestpooled_acc": abs(float(cr["bestpooled_acc"]) - float(pr["bestpooled_acc"])),
        }
        for cname in agg.DECISION_COMPARATORS:
            pref = agg.COMPARATORS[cname]
            d_prod = float(pr["q_tuned_acc"]) - float(pr[f"{pref}_acc"])
            d_clean = float(cr["q_tuned_acc"]) - float(cr[f"{pref}_acc"])
            r[f"abs_diff_delta_{cname}"] = abs(d_clean - d_prod)
        rows.append(r)

    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff_nodes = int(chk["different_node"].sum())
    if n_diff_nodes != len(expected_keys):
        raise SystemExit(f"Cross-node check failed: only {n_diff_nodes}/{len(expected_keys)} ran on different nodes")

    key_set = set(expected_keys)
    mask_keep = ~prod_df.apply(lambda r: (r["model"], r["variant"], int(r["q"]), int(r["seed"])) in key_set, axis=1)
    sub_gap5a = pd.concat([prod_df[mask_keep], clean_df], ignore_index=True)
    sub_gap5a = sub_gap5a.sort_values(["model", "variant", "q", "seed", "label"]).reset_index(drop=True)

    df12_prod = agg.load_all12_to(prod_df)
    df12_sub = agg.load_all12_to(sub_gap5a)
    _, maps_prod = agg.build_cells_and_maps(df12_prod)
    _, maps_sub = agg.build_cells_and_maps(df12_sub)

    mp = maps_prod[
        (maps_prod.label == "huang") & (maps_prod.quantum_arm == "q_tuned")
        & (maps_prod.metric == "acc") & maps_prod.comparator.isin(agg.DECISION_COMPARATORS)
    ].set_index(["seedset", "model", "variant", "comparator"])
    ms = maps_sub[
        (maps_sub.label == "huang") & (maps_sub.quantum_arm == "q_tuned")
        & (maps_sub.metric == "acc") & maps_sub.comparator.isin(agg.DECISION_COMPARATORS)
    ].set_index(["seedset", "model", "variant", "comparator"])

    verdict_changes = []
    for idx in mp.index:
        vp = agg.verdict_3way(float(mp.loc[idx, "delta_mean"]), float(mp.loc[idx, "p_holm"]))
        vs = agg.verdict_3way(float(ms.loc[idx, "delta_mean"]), float(ms.loc[idx, "p_holm"]))
        if vp != vs:
            verdict_changes.append({"contrast": list(idx), "prod": vp, "clean_sub": vs})

    rp = agg.evaluate_screen_rules(maps_prod)
    rs = agg.evaluate_screen_rules(maps_sub)
    rule_changes = []
    for field in [
        ("outcome_used_for_title",),
        ("primary_s0-9", "R1_maps"),
        ("primary_s0-9", "R2_maps"),
        ("primary_s0-9", "P_R1_maps"),
        ("primary_s0-9", "P_R2_maps"),
        ("replication_s10-19", "R1_maps"),
        ("replication_s10-19", "R2_maps"),
        ("replication_s10-19", "P_R1_maps"),
        ("replication_s10-19", "P_R2_maps"),
    ]:
        vp = rp[field[0]] if len(field) == 1 else rp[field[0]][field[1]]
        vs = rs[field[0]] if len(field) == 1 else rs[field[0]][field[1]]
        if vp != vs:
            rule_changes.append({"field": ".".join(field), "prod": vp, "clean_sub": vs})

    metric_cols = [
        "abs_diff_q_tuned_acc", "abs_diff_rbf_tuned_acc", "abs_diff_lin_tuned_acc",
        "abs_diff_bestpooled_acc", "abs_diff_delta_rbf_tuned", "abs_diff_delta_lin_tuned",
        "abs_diff_delta_bestpooled",
    ]
    mean_diffs = {c: float(chk[c].mean()) for c in metric_cols}
    max_diffs = {c: float(chk[c].max()) for c in metric_cols}
    max_mean_diff = max(mean_diffs.values())

    kernel_nonzero = chk[
        (chk["abs_diff_q_tuned_acc"] > 1e-12)
        | (chk["abs_diff_rbf_tuned_acc"] > 1e-12)
        | (chk["abs_diff_lin_tuned_acc"] > 1e-12)
    ][["model", "variant", "q", "seed", "abs_diff_q_tuned_acc", "abs_diff_rbf_tuned_acc", "abs_diff_lin_tuned_acc"]].to_dict(orient="records")

    if len(verdict_changes) > 0 or len(rule_changes) > 0:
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
        "kernel_arms_nonzero_units_count": len(kernel_nonzero),
        "kernel_arms_nonzero_units": kernel_nonzero[:50],
        "substituted_verdict_changes_all12": len(verdict_changes),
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
        f"fom_clean_export verdict={verdict} diff_nodes={n_diff_nodes}/{len(chk)} "
        f"max_mean_abs_diff={max_mean_diff:.6f} v_chg={len(verdict_changes)} r_chg={len(rule_changes)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
