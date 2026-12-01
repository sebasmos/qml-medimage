#!/usr/bin/env python
"""
ext_clean_export.py -- results/2026-11_extract_train_only: evaluate the pre-specified 10%
clean-export cross-node check (71/710 units: seed 0 across all 71 cells) against production parts/.
"""
import argparse
import json
import os

import pandas as pd

import ext_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
TOLERANCE = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    prod_df = agg.load_parts(a.prod_parts)
    clean_df = agg.load_parts(a.clean_parts)
    p0 = prod_df[prod_df["seed"] == 0].set_index(["set", "q"])
    c0 = clean_df[clean_df["seed"] == 0].set_index(["set", "q"])
    if len(c0) != 71 or set(c0.index) != set(p0.index):
        raise SystemExit(f"Clean-export key mismatch: clean={len(c0)} vs prod_seed0={len(p0)}")

    rows = []
    for key in sorted(p0.index):
        pr, cr = p0.loc[key], c0.loc[key]
        pn, cn = str(pr["slurm_node"]), str(cr["slurm_node"])
        rows.append(dict(
            set=key[0], q=int(key[1]), seed=0, prod_node=pn, clean_node=cn,
            different_node=int(pn != cn),
            abs_diff_f1_qsvm=abs(float(cr["f1_qsvm"]) - float(pr["f1_qsvm"])),
            abs_diff_f1_rbf=abs(float(cr["f1_rbf"]) - float(pr["f1_rbf"])),
            abs_diff_f1_lin=abs(float(cr["f1_lin"]) - float(pr["f1_lin"])),
            abs_diff_auc_qsvm=abs(float(cr["auc_qsvm"]) - float(pr["auc_qsvm"])),
            abs_diff_auc_rbf=abs(float(cr["auc_rbf"]) - float(pr["auc_rbf"])),
            abs_diff_delta_rbf=abs((float(cr["f1_qsvm"]) - float(cr["f1_rbf"])) - (float(pr["f1_qsvm"]) - float(pr["f1_rbf"]))),
            abs_diff_delta_lin=abs((float(cr["f1_qsvm"]) - float(cr["f1_lin"])) - (float(pr["f1_qsvm"]) - float(pr["f1_lin"]))),
            abs_diff_g_rbf_to_q=abs(float(cr["g_rbf_to_q"]) - float(pr["g_rbf_to_q"])),
            abs_diff_eff_rank=abs(float(cr["conc_eff_rank"]) - float(pr["conc_eff_rank"])),
        ))
    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff = int(chk["different_node"].sum())
    if n_diff != len(chk):
        raise SystemExit(f"Cross-node check failed: {n_diff}/{len(chk)} on different nodes")

    sub_df = pd.concat([prod_df[prod_df["seed"] != 0], clean_df[clean_df["seed"] == 0]], ignore_index=True)
    _, _, vc_prod, _ = agg.evaluate(prod_df, out_dir=None)
    _, _, vc_sub, _ = agg.evaluate(sub_df, out_dir=None)
    vchanges = []
    for (_, rp), (_, rs) in zip(vc_prod.iterrows(), vc_sub.iterrows()):
        assert rp["item"] == rs["item"]
        if rp["verdict_to"] != rs["verdict_to"]:
            vchanges.append({"group": rp["group"], "item": rp["item"], "prod": rp["verdict_to"], "sub": rs["verdict_to"]})

    mcols = [
        "abs_diff_f1_qsvm", "abs_diff_f1_rbf", "abs_diff_f1_lin",
        "abs_diff_auc_qsvm", "abs_diff_auc_rbf", "abs_diff_delta_rbf", "abs_diff_delta_lin",
    ]
    mean_diffs = {c: float(chk[c].mean()) for c in mcols}
    max_diffs = {c: float(chk[c].max()) for c in mcols + ["abs_diff_g_rbf_to_q", "abs_diff_eff_rank"]}
    max_mean = max(mean_diffs.values())

    if len(vchanges) > 0:
        verdict = "NOT REPRODUCED"
    elif max_mean > TOLERANCE:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = dict(
        export_commit=a.export_commit,
        n_units_checked=int(len(chk)),
        n_different_nodes=n_diff,
        prod_nodes=sorted(chk["prod_node"].unique().tolist()),
        clean_nodes=sorted(chk["clean_node"].unique().tolist()),
        tolerance=TOLERANCE,
        mean_abs_diffs=mean_diffs,
        max_abs_diffs=max_diffs,
        max_mean_abs_diff=float(max_mean),
        substituted_verdict_changes=len(vchanges),
        verdict_changes_detail=vchanges,
        verdict=verdict,
    )
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff}/{len(chk)} max_mean={max_mean:.6e} max_g={max_diffs['abs_diff_g_rbf_to_q']:.6e}")


if __name__ == "__main__":
    main()
