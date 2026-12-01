#!/usr/bin/env python
"""
dme_clean_export.py -- Compare 10% clean-export (seed 0, 6/60 units) against production for GAP-10a.
Writes clean_export_check.csv, clean_export_summary.json, and export_commit.txt.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import dme_aggregate as agg  # noqa: E402

TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    prod_files = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(a.prod_parts, "*.csv")))}
    ce_files = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(a.clean_parts, "*.csv")))}
    if len(prod_files) != 60 or len(ce_files) != 6:
        raise RuntimeError(f"Expected 60 prod and 6 clean-export files, got {len(prod_files)} and {len(ce_files)}")

    chk_rows = []
    prod_nodes = set()
    clean_nodes = set()
    for name, ce_path in sorted(ce_files.items()):
        if name not in prod_files:
            raise RuntimeError(f"Clean-export file {name} missing in prod parts")
        dp = pd.read_csv(prod_files[name])
        dc = pd.read_csv(ce_path)
        pn = str(dp["slurm_node"].iloc[0])
        cn = str(dc["slurm_node"].iloc[0])
        prod_nodes.add(pn)
        clean_nodes.add(cn)
        key = ["model", "q", "seed", "graph", "draw", "beta"]
        dp_k = dp.copy()
        dc_k = dc.copy()
        dp_k["beta_key"] = dp_k["beta"].fillna(-1.0)
        dc_k["beta_key"] = dc_k["beta"].fillna(-1.0)
        m = dp_k.merge(dc_k, on=["model", "q", "seed", "graph", "draw", "beta_key"], suffixes=("_p", "_c"))
        if len(m) != len(dp):
            raise RuntimeError(f"Row merge mismatch on {name}: {len(m)} vs {len(dp)}")
        f1_diff = np.abs(m["f1_p"] - m["f1_c"])
        auc_diff = np.abs(m["auc_p"] - m["auc_c"])
        chk_rows.append({
            "file": name,
            "model": str(dp["model"].iloc[0]),
            "q": int(dp["q"].iloc[0]),
            "seed": int(dp["seed"].iloc[0]),
            "n_rows": int(len(m)),
            "prod_node": pn,
            "clean_node": cn,
            "different_node": int(pn != cn),
            "mean_abs_diff_f1": float(f1_diff.mean()),
            "max_abs_diff_f1": float(f1_diff.max()),
            "mean_abs_diff_auc": float(auc_diff.mean()),
            "max_abs_diff_auc": float(auc_diff.max()),
        })

    chk = pd.DataFrame(chk_rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    # Substituted dataset
    prod_df = pd.concat([pd.read_csv(f) for f in prod_files.values()], ignore_index=True)
    sub_files = {**prod_files, **ce_files}
    sub_df = pd.concat([pd.read_csv(f) for f in sub_files.values()], ignore_index=True)

    comp_prod = agg.build_comparison(agg.per_seed_f1(prod_df))
    comp_sub = agg.build_comparison(agg.per_seed_f1(sub_df))
    crit_prod = agg.evaluate_criterion(comp_prod)
    crit_sub = agg.evaluate_criterion(comp_sub)

    crit_changes = [
        {"cell": cp, "clean_sub": cs}
        for cp, cs in zip(crit_prod, crit_sub)
        if cp["met"] != cs["met"]
    ]

    key = ["model", "q", "beta", "family", "reference"]
    cp_i = comp_prod.set_index(key)
    cs_i = comp_sub.set_index(key)
    contrast_changes = []
    for k in cp_i.index:
        vp = agg.classify_verdict(float(cp_i.loc[k, "delta"]), float(cp_i.loc[k, "p_holm_two_sided"]))
        vs = agg.classify_verdict(float(cs_i.loc[k, "delta"]), float(cs_i.loc[k, "p_holm_two_sided"]))
        if vp != vs:
            contrast_changes.append({"key": list(k), "prod": vp, "clean_sub": vs})

    n_diff_nodes = int(chk["different_node"].sum())
    mean_f1 = float(chk["mean_abs_diff_f1"].mean())
    max_f1 = float(chk["max_abs_diff_f1"].max())
    mean_auc = float(chk["mean_abs_diff_auc"].mean())
    max_auc = float(chk["max_abs_diff_auc"].max())
    max_mean = max(mean_f1, mean_auc)

    if n_diff_nodes != len(chk):
        verdict = "NOT REPRODUCED"
    elif len(crit_changes) > 0 or len(contrast_changes) > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "gap_id": "GAP-10a",
        "export_commit": a.export_commit,
        "check_seeds": [0],
        "n_units_checked": int(len(chk)),
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(prod_nodes),
        "clean_nodes": sorted(clean_nodes),
        "tolerance": TOLERANCE,
        "mean_abs_diff_f1": mean_f1,
        "max_abs_diff_f1": max_f1,
        "mean_abs_diff_auc": mean_auc,
        "max_abs_diff_auc": max_auc,
        "max_mean_abs_diff": max_mean,
        "substituted_criterion_verdict_changes": len(crit_changes),
        "substituted_contrast_verdict_changes": len(contrast_changes),
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(
        f"GAP-10a clean_export_verdict={verdict} diff_nodes={n_diff_nodes}/{len(chk)} "
        f"mean_f1={mean_f1:.6f} max_f1={max_f1:.6f} mean_auc={mean_auc:.6f}"
    )


if __name__ == "__main__":
    main()
