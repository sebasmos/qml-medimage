#!/usr/bin/env python
"""
stack_clean_export.py -- Compare 10% clean-export (seed 0, 8/80 units) against production for GAP-10c.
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
import stack_aggregate as agg  # noqa: E402

TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    prod_res = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(a.prod_parts, "res_*.csv")))}
    prod_div = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(a.prod_parts, "div_*.csv")))}
    ce_res = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(a.clean_parts, "res_*.csv")))}
    ce_div = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(a.clean_parts, "div_*.csv")))}
    if len(prod_res) != 80 or len(ce_res) != 8 or len(prod_div) != 80 or len(ce_div) != 8:
        raise RuntimeError("Unexpected file count for GAP-10c clean export")

    chk_rows = []
    prod_nodes = set()
    clean_nodes = set()
    for name, ce_path in sorted(ce_res.items()):
        dp = pd.read_csv(prod_res[name])
        dc = pd.read_csv(ce_path)
        pn = str(dp["slurm_node"].iloc[0])
        cn = str(dc["slurm_node"].iloc[0])
        prod_nodes.add(pn)
        clean_nodes.add(cn)
        m = dp.merge(dc, on=["model", "q", "seed", "method", "kind"], suffixes=("_p", "_c"))
        if len(m) != len(dp):
            raise RuntimeError(f"Row merge mismatch on {name}")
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

    res_prod = pd.concat([pd.read_csv(f) for f in prod_res.values()], ignore_index=True)
    div_prod = pd.concat([pd.read_csv(f) for f in prod_div.values()], ignore_index=True)
    div_prod["pair"] = div_prod.a + "|" + div_prod.b

    sub_res = {**prod_res, **ce_res}
    sub_div = {**prod_div, **ce_div}
    res_sub = pd.concat([pd.read_csv(f) for f in sub_res.values()], ignore_index=True)
    div_sub = pd.concat([pd.read_csv(f) for f in sub_div.values()], ignore_index=True)
    div_sub["pair"] = div_sub.a + "|" + div_sub.b

    comp_prod = agg.build_comparison(res_prod, div_prod)
    comp_sub = agg.build_comparison(res_sub, div_sub)

    key = ["model", "q", "kind", "metric", "a", "b"]
    cp = comp_prod[comp_prod.kind == "stack"].set_index(key)
    cs = comp_sub[comp_sub.kind == "stack"].set_index(key)
    stack_changes = []
    for k in cp.index:
        vp = agg.classify_verdict(float(cp.loc[k, "delta_mean"]), float(cp.loc[k, "p_signflip_two_sided"]))
        vs = agg.classify_verdict(float(cs.loc[k, "delta_mean"]), float(cs.loc[k, "p_signflip_two_sided"]))
        if vp != vs:
            stack_changes.append({"key": list(k), "prod": vp, "clean_sub": vs})

    n_diff_nodes = int(chk["different_node"].sum())
    mean_f1 = float(chk["mean_abs_diff_f1"].mean())
    max_f1 = float(chk["max_abs_diff_f1"].max())
    mean_auc = float(chk["mean_abs_diff_auc"].mean())
    max_auc = float(chk["max_abs_diff_auc"].max())
    max_mean = max(mean_f1, mean_auc)

    if n_diff_nodes != len(chk) or len(stack_changes) > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "gap_id": "GAP-10c",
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
        "substituted_stack_verdict_changes": len(stack_changes),
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(
        f"GAP-10c clean_export_verdict={verdict} diff_nodes={n_diff_nodes}/{len(chk)} "
        f"mean_f1={mean_f1:.6f} max_f1={max_f1:.6f} mean_auc={mean_auc:.6f}"
    )


if __name__ == "__main__":
    main()
