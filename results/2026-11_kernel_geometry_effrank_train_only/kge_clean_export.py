#!/usr/bin/env python
"""
kge_clean_export.py -- results/2026-11_kernel_geometry_effrank_train_only: evaluate the
pre-specified 10% clean-export cross-node check (seed 0 across all 33 geometry cells = 33/330
and all 5 medsiglip effrank cells = 5/50).
"""
import argparse
import json
import os

import pandas as pd

import kge_aggregate as agg

HERE = os.path.dirname(os.path.abspath(__file__))
TOL_SPEC = 1e-10
TOL_LC = 0.0042


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    p_gd, c_gd = agg.cat(a.prod_parts, "geometric_difference"), agg.cat(a.clean_parts, "geometric_difference")
    p_mc, c_mc = agg.cat(a.prod_parts, "model_complexity"), agg.cat(a.clean_parts, "model_complexity")
    p_lc, c_lc = agg.cat(a.prod_parts, "learning_curves"), agg.cat(a.clean_parts, "learning_curves")
    p_al, c_al = agg.cat(a.prod_parts, "alignment"), agg.cat(a.clean_parts, "alignment")
    p_vk, c_vk = agg.cat(a.prod_parts, "label_variance_topk"), agg.cat(a.clean_parts, "label_variance_topk")
    p_er, c_er = agg.cat(a.prod_parts, "effrank"), agg.cat(a.clean_parts, "effrank")

    g0_p = p_gd[p_gd["seed"] == 0].merge(c_gd[c_gd["seed"] == 0], on=["model", "q", "seed", "lambda_rel", "direction", "classical_kernel"], suffixes=("_p", "_c"))
    mc0_p = p_mc[p_mc["seed"] == 0].merge(c_mc[c_mc["seed"] == 0], on=["model", "q", "seed", "lambda_rel", "kernel"], suffixes=("_p", "_c"))
    al0_p = p_al[p_al["seed"] == 0].merge(c_al[c_al["seed"] == 0], on=["model", "q", "seed", "kernel"], suffixes=("_p", "_c"))
    vk0_p = p_vk[p_vk["seed"] == 0].merge(c_vk[c_vk["seed"] == 0], on=["model", "q", "seed", "kernel", "k"], suffixes=("_p", "_c"))
    er0_p = p_er[p_er["seed"] == 0].merge(c_er[c_er["seed"] == 0], on=["model", "q", "seed", "kernel"], suffixes=("_p", "_c"))
    lc0_p = p_lc[p_lc["seed"] == 0].merge(c_lc[c_lc["seed"] == 0], on=["model", "q", "seed", "n_train", "draw", "classifier"], suffixes=("_p", "_c"))

    rows = []
    for (m, q), gg in g0_p.groupby(["model", "q"]):
        pn = str(gg["slurm_node_p"].iloc[0])
        cn = str(gg["slurm_node_c"].iloc[0])
        mm = mc0_p[(mc0_p["model"] == m) & (mc0_p["q"] == q)]
        aa = al0_p[(al0_p["model"] == m) & (al0_p["q"] == q)]
        vv = vk0_p[(vk0_p["model"] == m) & (vk0_p["q"] == q)]
        ee = er0_p[(er0_p["model"] == m) & (er0_p["q"] == q)]
        ll = lc0_p[(lc0_p["model"] == m) & (lc0_p["q"] == q)]
        rows.append(dict(
            model=m, q=int(q), seed=0, prod_node=pn, clean_node=cn, different_node=int(pn != cn),
            max_abs_diff_g=float((gg["g_c"] - gg["g_p"]).abs().max()),
            max_abs_diff_sK=float((mm["s_K_c"] - mm["s_K_p"]).abs().max()),
            max_abs_diff_kta=float((aa["kta_c"] - aa["kta_p"]).abs().max()),
            max_abs_diff_vk=float((vv["v_k_c"] - vv["v_k_p"]).abs().max()),
            max_abs_diff_effrank=float((ee["eff_rank_c"] - ee["eff_rank_p"]).abs().max()),
            mean_abs_diff_lc_f1=float((ll["f1_c"] - ll["f1_p"]).abs().mean()),
            max_abs_diff_lc_f1=float((ll["f1_c"] - ll["f1_p"]).abs().max()),
            mean_abs_diff_lc_auc=float((ll["auc_c"] - ll["auc_p"]).abs().mean()),
        ))
    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, "clean_export_check.csv"), index=False)

    n_diff = int(chk["different_node"].sum())
    if len(chk) != 33 or n_diff != 33:
        raise SystemExit(f"Cross-node check failed: {n_diff}/{len(chk)} on different nodes")

    sub = lambda p, c: pd.concat([p[p["seed"] != 0], c[c["seed"] == 0]], ignore_index=True)
    vc_prod, _ = agg.evaluate(p_gd, p_mc, p_lc, p_al, p_vk, p_er, out_dir=None)
    vc_sub, _ = agg.evaluate(sub(p_gd, c_gd), sub(p_mc, c_mc), sub(p_lc, c_lc), sub(p_al, c_al), sub(p_vk, c_vk), sub(p_er, c_er), out_dir=None)
    vchanges = []
    for (_, rp), (_, rs) in zip(vc_prod.iterrows(), vc_sub.iterrows()):
        if rp["verdict_to"] != rs["verdict_to"]:
            vchanges.append({"check": rp["check"], "prod": rp["verdict_to"], "sub": rs["verdict_to"]})

    max_spec = float(max(
        chk["max_abs_diff_g"].max(), chk["max_abs_diff_sK"].max(),
        chk["max_abs_diff_kta"].max(), chk["max_abs_diff_vk"].max(),
        chk["max_abs_diff_effrank"].max(),
    ))
    mean_lc = float(max(chk["mean_abs_diff_lc_f1"].mean(), chk["mean_abs_diff_lc_auc"].mean()))

    if len(vchanges) > 0:
        verdict = "NOT REPRODUCED"
    elif max_spec > TOL_SPEC or mean_lc > TOL_LC:
        verdict = "VERDICTS REPRODUCED, TOLERANCE EXCEEDED"
    else:
        verdict = "REPRODUCED"

    summary = dict(
        export_commit=a.export_commit,
        n_geometry_units_checked=33,
        n_effrank_v2_units_checked=5,
        n_different_nodes=n_diff,
        prod_nodes=sorted(chk["prod_node"].unique().tolist()),
        clean_nodes=sorted(chk["clean_node"].unique().tolist()),
        tolerance_spectral=TOL_SPEC,
        tolerance_learning_curve=TOL_LC,
        max_abs_diff_spectral=max_spec,
        max_abs_diff_g=float(chk["max_abs_diff_g"].max()),
        max_abs_diff_sK=float(chk["max_abs_diff_sK"].max()),
        max_abs_diff_effrank=float(chk["max_abs_diff_effrank"].max()),
        mean_abs_diff_lc_f1=float(chk["mean_abs_diff_lc_f1"].mean()),
        mean_abs_diff_lc_auc=float(chk["mean_abs_diff_lc_auc"].mean()),
        max_abs_diff_lc_f1=float(chk["max_abs_diff_lc_f1"].max()),
        substituted_verdict_changes=len(vchanges),
        verdict_changes_detail=vchanges,
        verdict=verdict,
    )
    with open(os.path.join(a.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "export_commit.txt"), "w", encoding="utf-8") as fh:
        fh.write(a.export_commit + "\n")
    print(f"clean_export_verdict={verdict} diff_nodes={n_diff}/33 max_spec={max_spec:.3e} mean_lc={mean_lc:.3e}")


if __name__ == "__main__":
    main()
