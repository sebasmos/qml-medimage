#!/usr/bin/env python
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_kernel_geometry_effrank_train_only directly from raw parts/*.csv.
"""
import ast
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ER_QS = [4, 6, 8, 11, 16]
ORDER = ["50", "100", "200", "400", "800", "all"]
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    allowed = {"ast", "glob", "json", "os", "numpy", "pandas"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, f"Disallowed from-import: {node.module}"


def load_suffix(suffix):
    fs = sorted(glob.glob(os.path.join(HERE, "parts", f"*_{suffix}.csv")))
    assert len(fs) == 330, f"Expected 330 {suffix} files, got {len(fs)}"
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def main():
    assert_zero_repo_imports()
    gd = load_suffix("geometric_difference")
    mc = load_suffix("model_complexity")
    lc = load_suffix("learning_curves")
    al = load_suffix("alignment")
    vk = load_suffix("label_variance_topk")
    er = load_suffix("effrank")

    gds = pd.read_csv(os.path.join(HERE, "geometric_difference_summary.csv")).set_index(["model", "q", "lambda_rel", "direction", "classical_kernel"])
    mcs = pd.read_csv(os.path.join(HERE, "model_complexity_summary.csv")).set_index(["model", "q", "lambda_rel", "kernel"])
    hcs = pd.read_csv(os.path.join(HERE, "huang_check_summary.csv")).set_index(["model", "q", "lambda_rel", "classical_kernel"])
    lcs = pd.read_csv(os.path.join(HERE, "learning_curves_summary.csv")).set_index(["model", "q", "n_train_label", "classifier"])
    lcc = pd.read_csv(os.path.join(HERE, "learning_curves_crossing.csv")).set_index(["model", "q", "classical"])
    als = pd.read_csv(os.path.join(HERE, "alignment_summary.csv")).set_index(["model", "q", "kernel"])
    k50 = pd.read_csv(os.path.join(HERE, "label_variance_k50.csv")).set_index(["model", "q", "kernel"])
    ers = pd.read_csv(os.path.join(HERE, "effrank_summary.csv")).set_index(["model", "q", "kernel"])

    max_diff = 0.0
    for key, g in gd.groupby(["model", "q", "lambda_rel", "direction", "classical_kernel"]):
        r = gds.loc[key]
        max_diff = max(max_diff, abs(float(g["g"].mean()) - float(r["g_mean"])), abs(float(g["g"].std(ddof=1)) - float(r["g_sd"])))
    for key, g in mc.groupby(["model", "q", "lambda_rel", "kernel"]):
        r = mcs.loc[key]
        max_diff = max(max_diff, abs(float(g["s_K"].mean()) - float(r["s_K_mean"])), abs(float(g["s_simple"].mean()) - float(r["s_simple_mean"])))
    for key, g in al.groupby(["model", "q", "kernel"]):
        r = als.loc[key]
        max_diff = max(max_diff, abs(float(g["kta"].mean()) - float(r["kta_mean"])))

    # Independently check huang_check_summary
    gcq = gd[gd["direction"] == "C->Q"][["model", "q", "seed", "lambda_rel", "classical_kernel", "g"]]
    sq = mc[mc["kernel"] == "quantum"][["model", "q", "seed", "lambda_rel", "s_K"]].rename(columns={"s_K": "s_Q"})
    sc = mc[mc["kernel"] != "quantum"][["model", "q", "seed", "lambda_rel", "kernel", "s_K"]].rename(columns={"kernel": "classical_kernel", "s_K": "s_C"})
    hc = gcq.merge(sq, on=["model", "q", "seed", "lambda_rel"]).merge(sc, on=["model", "q", "seed", "lambda_rel", "classical_kernel"])
    hc["ratio"] = hc["s_C"] / (hc["g"] ** 2 * hc["s_Q"])
    for key, g in hc.groupby(["model", "q", "lambda_rel", "classical_kernel"]):
        r = hcs.loc[key]
        max_diff = max(max_diff, abs(float(g["ratio"].mean()) - float(r["ratio_mean"])))

    # Independently check learning_curves_summary and learning_curves_crossing
    lc = lc.copy()
    lc["n_train_label"] = np.where(lc["n_train"] > 800, "all", lc["n_train"].astype(str))
    for key, g in lc.groupby(["model", "q", "n_train_label", "classifier"]):
        r = lcs.loc[key]
        max_diff = max(max_diff, abs(float(g["f1"].mean()) - float(r["f1_mean"])), abs(float(g["auc"].mean()) - float(r["auc_mean"])))
    for (m, q), sub in lc.groupby(["model", "q"]):
        piv = sub.groupby(["n_train_label", "classifier"])["f1"].mean().unstack().reindex(ORDER)
        leads = ";".join([n for n in ORDER if piv.loc[n, "qsvm_bal"] > max(piv.loc[n, "linear_bal"], piv.loc[n, "rbf_bal"])]) or "never"
        for c in ["linear_bal", "rbf_bal"]:
            cross = next((n for n in ORDER if piv.loc[n, c] > piv.loc[n, "qsvm_bal"]), "never")
            r = lcc.loc[(m, q, c)]
            assert str(r["crossing_n"]) == cross, f"crossing mismatch {(m, q, c)}: {r[crossing_n]} vs {cross}"
            assert str(r["qsvm_bal_leads_both_at"]) == leads, f"leads mismatch {(m, q, c)}: {r[qsvm_bal_leads_both_at]} vs {leads}"

    # Independently check label_variance_k50 v50_mean
    for key, g in vk[vk["k"] == 50].groupby(["model", "q", "kernel"]):
        r = k50.loc[key]
        max_diff = max(max_diff, abs(float(g["v_k"].mean()) - float(r["v50_mean"])))

    er_v2 = er[(er["model"] == "medsiglip-448-v2") & (er["q"].isin(ER_QS))]
    assert len(ers) == 15
    for key, g in er_v2.groupby(["model", "q", "kernel"]):
        r = ers.loc[key]
        max_diff = max(max_diff, abs(float(g["eff_rank"].mean()) - float(r["mean"])), abs(float(g["eff_rank"].std(ddof=1)) - float(r["sd"])))

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    g01 = gd[(gd["lambda_rel"] == 0.01) & (gd["direction"] == "C->Q") & (gd["classical_kernel"] == "rbf_scale")].groupby(["model", "q"])["g"].mean()
    max_diff = max(max_diff, abs(float(g01.max()) - float(dec["s20_max_g_rbf_to_q_to"])))

    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent PASS: n_units=330 max_g01={float(g01.max()):.4f} max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
