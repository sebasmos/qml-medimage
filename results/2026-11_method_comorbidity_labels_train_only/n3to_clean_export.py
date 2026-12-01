#!/usr/bin/env python
"""
n3to_clean_export.py -- compare 10% clean-export cross-node check (seed 0 across 27 core + 27 null = 54 units)
against production parts for results/2026-11_method_comorbidity_labels_train_only.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("n3to_agg", os.path.join(HERE, "n3to_aggregate.py"))
agg_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg_mod)

TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-core", default=os.path.join(HERE, "parts"))
    ap.add_argument("--prod-null", default=os.path.join(HERE, "parts_null"))
    ap.add_argument("--clean-core", required=True)
    ap.add_argument("--clean-null", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    labels = json.load(open(os.path.join(a.out, "testable.json")))["testable"]

    cc_files = sorted(f for f in glob.glob(os.path.join(a.clean_core, "*_q*.csv"))
                      if not os.path.basename(f).startswith(("geo_", "null_")))
    assert len(cc_files) == 27, len(cc_files)
    cc_df = pd.concat([pd.read_csv(f) for f in cc_files], ignore_index=True)
    assert set(cc_df["seed"].unique()) == {0} and len(cc_df) == 135

    pc_files = sorted(f for f in glob.glob(os.path.join(a.prod_core, "*_q*.csv"))
                      if not os.path.basename(f).startswith(("geo_", "null_")))
    pc_full = pd.concat([pd.read_csv(f) for f in pc_files], ignore_index=True)
    pc_s0 = pc_full[pc_full["seed"] == 0].copy()

    mc = pc_s0.merge(cc_df, on=["model", "q", "label", "seed", "classifier"], suffixes=("_prod", "_clean"))
    assert len(mc) == 135
    mc["abs_diff_f1"] = (mc["test_f1_prod"] - mc["test_f1_clean"]).abs()
    mc["diff_node"] = mc["prod_node_prod"] != mc["prod_node_clean"]

    cn_files = sorted(glob.glob(os.path.join(a.clean_null, "null_*_q*.csv")))
    assert len(cn_files) == 27, len(cn_files)
    cn_df = pd.concat([pd.read_csv(f) for f in cn_files], ignore_index=True)
    assert set(cn_df["seed"].unique()) == {0} and len(cn_df) == 81

    pn_files = sorted(glob.glob(os.path.join(a.prod_null, "null_*_q*.csv")))
    pn_full = pd.concat([pd.read_csv(f) for f in pn_files], ignore_index=True)
    pn_s0 = pn_full[pn_full["seed"] == 0].copy()

    mn = pn_s0.merge(cn_df, on=["model", "q", "label", "seed", "classifier"], suffixes=("_prod", "_clean"))
    assert len(mn) == 81
    mn["abs_diff_f1"] = (mn["test_f1_prod"] - mn["test_f1_clean"]).abs()
    mn["diff_node"] = mn["prod_node_prod"] != mn["prod_node_clean"]

    uc = mc.groupby(["model", "q", "label", "seed"])["diff_node"].all()
    un = mn.groupby(["model", "q", "label", "seed"])["diff_node"].all()
    n_checked = int(len(uc) + len(un))
    n_diff_nodes = int(uc.sum() + un.sum())
    if n_diff_nodes != n_checked:
        raise RuntimeError(f"Cross-node requirement violated: {n_diff_nodes}/{n_checked}")

    diff_out = pd.concat([
        mc.assign(stage="core")[["stage", "model", "q", "label", "seed", "classifier", "prod_node_prod", "prod_node_clean", "test_f1_prod", "test_f1_clean", "abs_diff_f1"]],
        mn.assign(stage="null")[["stage", "model", "q", "label", "seed", "classifier", "prod_node_prod", "prod_node_clean", "test_f1_prod", "test_f1_clean", "abs_diff_f1"]],
    ], ignore_index=True)
    diff_out.to_csv(os.path.join(a.out, "clean_export_diff.csv"), index=False)

    mean_core = {f"core_{k}": float(v) for k, v in mc.groupby("classifier")["abs_diff_f1"].mean().items()}
    mean_null = {f"null_{k}": float(v) for k, v in mn.groupby("classifier")["abs_diff_f1"].mean().items()}
    all_means = {**mean_core, **mean_null}
    max_mean_diff = float(max(all_means.values()))
    det_max = float(max(
        mc[mc["classifier"] != "svm_rbf_cv"]["abs_diff_f1"].max(),
        mn["abs_diff_f1"].max(),
    ))

    cols_c = [c for c in agg_mod.ORIG_ALL_COLS if c in pc_full.columns]
    sub_core = pd.concat([pc_full[pc_full["seed"] != 0][cols_c], cc_df[cols_c]], ignore_index=True)
    prod_core = pc_full[cols_c].copy()
    comp_prod = agg_mod.n3.compare(prod_core, agg_mod.n3.QSVMS, agg_mod.n3.BASELINES + ["svm_rbf_cv"], labels)
    comp_sub = agg_mod.n3.compare(sub_core, agg_mod.n3.QSVMS, agg_mod.n3.BASELINES + ["svm_rbf_cv"], labels)

    cols_n = [c for c in agg_mod.ORIG_ALL_COLS if c in pn_full.columns]
    sub_null = pd.concat([pn_full[pn_full["seed"] != 0][cols_n], cn_df[cols_n]], ignore_index=True)
    prod_null = pn_full[cols_n].copy()
    nc_prod = agg_mod.n3.compare(prod_null, ["qsvm_bal"], agg_mod.n3.BASELINES, labels)
    nc_sub = agg_mod.n3.compare(sub_null, ["qsvm_bal"], agg_mod.n3.BASELINES, labels)

    cm_chk = comp_prod.merge(comp_sub, on=["model", "q", "label", "qsvm", "baseline"], suffixes=("_p", "_s"))
    core_v_changes = int((cm_chk["sig_p"] != cm_chk["sig_s"]).sum())
    nm_chk = nc_prod.merge(nc_sub, on=["model", "q", "label", "qsvm", "baseline"], suffixes=("_p", "_s"))
    null_v_changes = int((nm_chk["sig_p"] != nm_chk["sig_s"]).sum())
    fav_diff = abs(int(agg_mod.n3.favourable(comp_prod, "qsvm_bal")["favourable"].sum()) - int(agg_mod.n3.favourable(comp_sub, "qsvm_bal")["favourable"].sum()))
    cen_diff = int(agg_mod.census_counts(comp_prod) != agg_mod.census_counts(comp_sub))

    total_v_changes = core_v_changes + null_v_changes + fav_diff + cen_diff
    if total_v_changes > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean_diff > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = {
        "export_commit": a.export_commit,
        "check_seeds": [0],
        "n_units_checked": n_checked,
        "n_core_checked": int(len(uc)),
        "n_null_checked": int(len(un)),
        "n_different_nodes": n_diff_nodes,
        "prod_nodes": sorted(diff_out["prod_node_prod"].unique().tolist()),
        "clean_nodes": sorted(diff_out["prod_node_clean"].unique().tolist()),
        "tolerance": TOLERANCE,
        "mean_abs_diff_f1_by_arm": all_means,
        "deterministic_fixed_c_max_abs_diff_f1": det_max,
        "max_mean_abs_diff": max_mean_diff,
        "substituted_core_cell_verdict_changes": core_v_changes,
        "substituted_null_cell_verdict_changes": null_v_changes,
        "substituted_census_changes": cen_diff,
        "substituted_favourable_changes": fav_diff,
        "verdict": verdict,
    }
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"n3 clean_export verdict={verdict} diff_nodes={n_diff_nodes}/{n_checked} max_mean_abs_diff={max_mean_diff:.6e}")


if __name__ == "__main__":
    main()
