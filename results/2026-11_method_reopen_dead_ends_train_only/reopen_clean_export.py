#!/usr/bin/env python
"""
reopen_clean_export.py -- Compare 10% clean-export (seed 0, 6/60 units) against production for GAP-10b.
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
import reopen_aggregate as agg  # noqa: E402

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
        dp = pd.read_csv(prod_files[name])
        dc = pd.read_csv(ce_path)
        pn = str(dp["slurm_node"].iloc[0])
        cn = str(dc["slurm_node"].iloc[0])
        prod_nodes.add(pn)
        clean_nodes.add(cn)
        m = dp.merge(dc, on=["model", "q", "n_feat", "seed", "variant"], suffixes=("_p", "_c"))
        if len(m) != len(dp):
            raise RuntimeError(f"Row merge mismatch on {name}: {len(m)} vs {len(dp)}")
        f1_diff = np.abs(m["test_f1_p"] - m["test_f1_c"])
        auc_diff = np.abs(m["test_auc_p"] - m["test_auc_c"])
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

    prod_df = pd.concat([pd.read_csv(f) for f in prod_files.values()], ignore_index=True)
    sub_files = {**prod_files, **ce_files}
    sub_df = pd.concat([pd.read_csv(f) for f in sub_files.values()], ignore_index=True)

    _, m_prod = agg.build_comparison(prod_df)
    _, m_sub = agg.build_comparison(sub_df)
    gs_prod = agg.build_group_summary(m_prod).set_index("experiment")
    gs_sub = agg.build_group_summary(m_sub).set_index("experiment")

    group_changes = [
        {"experiment": ex, "prod": str(gs_prod.loc[ex, "verdict"]), "clean_sub": str(gs_sub.loc[ex, "verdict"])}
        for ex in agg.GROUPS
        if gs_prod.loc[ex, "verdict"] != gs_sub.loc[ex, "verdict"]
    ]

    key = ["model", "q", "variant"]
    mp_i = m_prod.set_index(key)
    ms_i = m_sub.set_index(key)
    holm_changes = []
    for k in mp_i.index:
        vp = agg.classify_cell_vs_rbf(float(mp_i.loc[k, "d_rbf"]), float(mp_i.loc[k, "p_holm6_rbf_two"]))
        vs = agg.classify_cell_vs_rbf(float(ms_i.loc[k, "d_rbf"]), float(ms_i.loc[k, "p_holm6_rbf_two"]))
        if vp != vs:
            holm_changes.append({"key": list(k), "prod": vp, "clean_sub": vs})

    n_diff_nodes = int(chk["different_node"].sum())
    mean_f1 = float(chk["mean_abs_diff_f1"].mean())
    max_f1 = float(chk["max_abs_diff_f1"].max())
    mean_auc = float(chk["mean_abs_diff_auc"].mean())
    max_auc = float(chk["max_abs_diff_auc"].max())
    max_mean = max(mean_f1, mean_auc)

    if n_diff_nodes != len(chk) or len(group_changes) > 0 or len(holm_changes) > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "gap_id": "GAP-10b",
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
        "substituted_group_verdict_changes": len(group_changes),
        "substituted_holm_verdict_changes": len(holm_changes),
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(
        f"GAP-10b clean_export_verdict={verdict} diff_nodes={n_diff_nodes}/{len(chk)} "
        f"mean_f1={mean_f1:.6f} max_f1={max_f1:.6f} mean_auc={mean_auc:.6f}"
    )


if __name__ == "__main__":
    main()
