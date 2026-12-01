#!/usr/bin/env python
"""
kge_aggregate.py -- results/2026-11_kernel_geometry_effrank_train_only: aggregate all 330 units
into the exact schemas of kernel_geometry_v2 and effrank_v2, compare TO against stored T and
companion g18 TO (results/2026-11_bands_disjoint_pool_extra/geometry_summary.csv).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED_KG = os.path.join(REPO, "results", "2026-11_kernel_geometry_v2")
STORED_ER = os.path.join(REPO, "results", "2026-11_effrank_v2")
G18_GEO = os.path.join(REPO, "results", "2026-11_bands_disjoint_pool_extra", "geometry_summary.csv")
MODEL_LIST = ["medsiglip-448-v2", "rad-dino", "vit-patch32-cls"]
Q_LIST = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
ER_QS = [4, 6, 8, 11, 16]
N_GRID = [50, 100, 200, 400, 800]


def cat(parts_dir, suffix):
    files = sorted(glob.glob(os.path.join(parts_dir, f"*_{suffix}.csv")))
    if not files:
        raise SystemExit(f"No parts for {suffix} in {parts_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def agg(df, keys, cols):
    g = df.groupby(keys)
    out = g.size().rename("n").reset_index()
    for c in cols:
        s = g[c].agg(["mean", "std", "min", "max"]).reset_index()
        s.columns = keys + [f"{c}_mean", f"{c}_sd", f"{c}_min", f"{c}_max"]
        out = out.merge(s, on=keys)
    return out


def compute_crossings(lc):
    order = [str(n) for n in N_GRID] + ["all"]
    order_map = {str(n): n for n in N_GRID}
    order_map["all"] = 10 ** 6
    lcs = agg(lc, ["model", "q", "n_train_label", "classifier"], ["f1", "accuracy", "auc"])
    lcs["n_order"] = lcs["n_train_label"].map(order_map)
    lcs = lcs.sort_values(["model", "q", "n_order", "classifier"]).drop(columns="n_order").reset_index(drop=True)

    rows = []
    for (m, q), sub in lcs.groupby(["model", "q"]):
        piv = sub.pivot(index="n_train_label", columns="classifier", values="f1_mean").reindex(order)
        leads = [n for n in order if piv.loc[n, "qsvm_bal"] > max(piv.loc[n, "linear_bal"], piv.loc[n, "rbf_bal"])]
        for c in ["linear_bal", "rbf_bal"]:
            cross = next((n for n in order if piv.loc[n, c] > piv.loc[n, "qsvm_bal"]), None)
            rows.append(dict(
                model=m, q=int(q), classical=c,
                crossing_n=cross if cross else "never",
                f1_classical_at_cross=float(piv.loc[cross, c]) if cross else np.nan,
                f1_qsvm_bal_at_cross=float(piv.loc[cross, "qsvm_bal"]) if cross else np.nan,
                qsvm_bal_leads_both_at=";".join(leads) if leads else "never",
                f1_qsvm_bal_50=float(piv.loc["50", "qsvm_bal"]),
                f1_classical_50=float(piv.loc["50", c]),
                f1_qsvm_bal_all=float(piv.loc["all", "qsvm_bal"]),
                f1_classical_all=float(piv.loc["all", c]),
            ))
    return lcs, pd.DataFrame(rows)


def compute_k50(vk):
    def k50_fn(s):
        hit = s[s >= 0.5]
        return int(hit.index.min()) if len(hit) else np.nan

    per_seed = (
        vk.set_index("k").groupby(["model", "q", "seed", "kernel"])["v_k"].apply(k50_fn)
        .rename("k50").reset_index()
    )
    k50s = agg(per_seed, ["model", "q", "kernel"], ["k50"])
    k50s["n_seeds_reaching_0.5_within_50"] = (
        per_seed.groupby(["model", "q", "kernel"])["k50"]
        .apply(lambda s: int(s.notna().sum())).values
    )
    mean_curve = vk.groupby(["model", "q", "kernel", "k"])["v_k"].mean().reset_index()
    k50_mean = (
        mean_curve.set_index("k").groupby(["model", "q", "kernel"])["v_k"].apply(k50_fn)
        .rename("k50_of_mean_curve").reset_index()
    )
    v_at = mean_curve[mean_curve["k"].isin([1, 5, 10, 20, 50])].pivot_table(
        index=["model", "q", "kernel"], columns="k", values="v_k"
    ).reset_index()
    v_at.columns = ["model", "q", "kernel"] + [f"v{k}_mean" for k in [1, 5, 10, 20, 50]]
    return k50s.merge(k50_mean, on=["model", "q", "kernel"]).merge(v_at, on=["model", "q", "kernel"])


def evaluate(gd, mc, lc, al, vk, er, out_dir=None):
    gd = gd.sort_values(["model", "q", "seed", "lambda_rel", "direction", "classical_kernel"]).reset_index(drop=True)
    mc = mc.sort_values(["model", "q", "seed", "lambda_rel", "kernel"]).reset_index(drop=True)
    lc = lc.copy()
    lc["n_train_label"] = np.where(lc["n_train"] > 800, "all", lc["n_train"].astype(str))
    lc = lc.sort_values(["model", "q", "seed", "n_train", "draw", "classifier"]).reset_index(drop=True)
    al = al.sort_values(["model", "q", "seed", "kernel"]).reset_index(drop=True)
    vk = vk.sort_values(["model", "q", "seed", "kernel", "k"]).reset_index(drop=True)
    er = er.sort_values(["model", "q", "seed", "kernel"]).reset_index(drop=True)

    gds = agg(gd, ["model", "q", "lambda_rel", "direction", "classical_kernel"], ["g"])
    mcs = agg(mc, ["model", "q", "lambda_rel", "kernel"], ["s_K", "s_simple"])
    g_cq = gd[gd["direction"] == "C->Q"][["model", "q", "seed", "lambda_rel", "classical_kernel", "g", "N"]]
    g_qc = gd[gd["direction"] == "Q->C"][["model", "q", "seed", "lambda_rel", "classical_kernel", "g"]].rename(columns={"g": "g_reverse"})
    sq = mc[mc["kernel"] == "quantum"][["model", "q", "seed", "lambda_rel", "s_K", "s_simple"]].rename(columns={"s_K": "s_Q", "s_simple": "s_Q_simple"})
    sc = mc[mc["kernel"] != "quantum"][["model", "q", "seed", "lambda_rel", "kernel", "s_K", "s_simple"]].rename(columns={"kernel": "classical_kernel", "s_K": "s_C", "s_simple": "s_C_simple"})
    hc = g_cq.merge(g_qc, on=["model", "q", "seed", "lambda_rel", "classical_kernel"])
    hc = hc.merge(sq, on=["model", "q", "seed", "lambda_rel"]).merge(sc, on=["model", "q", "seed", "lambda_rel", "classical_kernel"])
    hc["ratio"] = hc["s_C"] / (hc["g"] ** 2 * hc["s_Q"])
    hc["ratio_simple"] = hc["s_C_simple"] / (hc["g"] ** 2 * hc["s_Q_simple"])
    hc["g_over_sqrtN"] = hc["g"] / np.sqrt(hc["N"])
    hc = hc.sort_values(["model", "q", "seed", "lambda_rel", "classical_kernel"]).reset_index(drop=True)
    hcs = agg(hc, ["model", "q", "lambda_rel", "classical_kernel"], ["g", "g_reverse", "s_Q", "s_C", "ratio", "ratio_simple"])

    lcs, cross = compute_crossings(lc)
    als = agg(al, ["model", "q", "kernel"], ["kta"])
    k50 = compute_k50(vk)

    er_v2 = er[(er["model"] == "medsiglip-448-v2") & (er["q"].isin(ER_QS))].copy()
    ers = er_v2.groupby(["model", "q", "kernel"])["eff_rank"].agg(n_seeds="count", mean="mean", sd="std", min="min", max="max").reset_index()
    seed0 = er_v2[er_v2["seed"] == 0].set_index(["model", "q", "kernel"])["eff_rank"]
    ers["seed0"] = [seed0.get(tuple(r), np.nan) for r in ers[["model", "q", "kernel"]].itertuples(index=False)]

    gds_t = pd.read_csv(os.path.join(STORED_KG, "geometric_difference_summary.csv"))
    hcs_t = pd.read_csv(os.path.join(STORED_KG, "huang_check_summary.csv"))
    cross_t = pd.read_csv(os.path.join(STORED_KG, "learning_curves_crossing.csv"))
    ers_t = pd.read_csv(os.path.join(STORED_ER, "effrank_summary.csv"))
    gd_t_raw = pd.read_csv(os.path.join(STORED_KG, "geometric_difference.csv"))

    def geo_screen_verdict(mx):
        if mx < 2.0:
            return "no separation"
        if mx < 10.0:
            return "borderline"
        return "potential separation"

    g01_to = gds[(gds["lambda_rel"] == 0.01) & (gds["direction"] == "C->Q") & (gds["classical_kernel"] == "rbf_scale")]
    g01_t = gds_t[(gds_t["lambda_rel"] == 0.01) & (gds_t["direction"] == "C->Q") & (gds_t["classical_kernel"] == "rbf_scale")]
    max_g_to, max_g_t = float(g01_to["g_mean"].max()), float(g01_t["g_mean"].max())

    vrows = []
    v1_to, v1_t = geo_screen_verdict(max_g_to), geo_screen_verdict(max_g_t)
    vrows.append(dict(
        check="T1C-Geo-g:screen_max_g_rbf_to_q", value_to=max_g_to, value_t=max_g_t,
        diff_to_minus_t=max_g_to - max_g_t,
        verdict_to=v1_to, verdict_t=v1_t, same_or_changed="SAME" if v1_to == v1_t else "CHANGED",
    ))
    b150_to = "<= 1.50" if max_g_to <= 1.50 else "> 1.50"
    b150_t = "<= 1.50" if max_g_t <= 1.50 else "> 1.50"
    vrows.append(dict(
        check="T1C-Geo-g:literal_bound_1.50", value_to=max_g_to, value_t=max_g_t,
        diff_to_minus_t=max_g_to - max_g_t,
        verdict_to=b150_to, verdict_t=b150_t, same_or_changed="SAME" if b150_to == b150_t else "CHANGED",
    ))

    h01_to = hcs[(hcs["lambda_rel"] == 0.01) & (hcs["classical_kernel"] == "rbf_scale")]
    h01_t = hcs_t[(hcs_t["lambda_rel"] == 0.01) & (hcs_t["classical_kernel"] == "rbf_scale")]
    max_rat_to, max_rat_t = float(h01_to["ratio_mean"].max()), float(h01_t["ratio_mean"].max())
    hc_v_to = "no quantum advantage signal" if (max_g_to < 2.0 and max_rat_to < 2.0) else "signal"
    hc_v_t = "no quantum advantage signal" if (max_g_t < 2.0 and max_rat_t < 2.0) else "signal"
    vrows.append(dict(
        check="huang_complexity_ratio_rbf", value_to=max_rat_to, value_t=max_rat_t,
        diff_to_minus_t=max_rat_to - max_rat_t,
        verdict_to=hc_v_to, verdict_t=hc_v_t, same_or_changed="SAME" if hc_v_to == hc_v_t else "CHANGED",
    ))

    for q in [4, 6, 11, 16]:
        r_to = cross[(cross["model"] == "medsiglip-448-v2") & (cross["q"] == q)].iloc[0]["qsvm_bal_leads_both_at"]
        r_t = cross_t[(cross_t["model"] == "medsiglip-448-v2") & (cross_t["q"] == q)].iloc[0]["qsvm_bal_leads_both_at"]
        vt_to = "never" if r_to == "never" else f"leads at {r_to}"
        vt_t = "never" if r_t == "never" else f"leads at {r_t}"
        vrows.append(dict(
            check=f"learning_curve_leads_both:medsiglip_q{q}", value_to=np.nan, value_t=np.nan, diff_to_minus_t=np.nan,
            verdict_to=vt_to, verdict_t=vt_t, same_or_changed="SAME" if vt_to == vt_t else "CHANGED",
        ))

    def er_verdict(df_er):
        qvals = df_er[df_er["kernel"] == "quantum"].sort_values("q")["mean"].values
        r16 = float(df_er[(df_er["kernel"] == "rbf_scale") & (df_er["q"] == 16)]["mean"].iloc[0])
        q16 = float(df_er[(df_er["kernel"] == "quantum") & (df_er["q"] == 16)]["mean"].iloc[0])
        mono = bool(np.all(np.diff(qvals) > 0))
        return "holds" if (mono and q16 > r16) else "fails"

    erv_to, erv_t = er_verdict(ers), er_verdict(ers_t)
    q16_to = float(ers[(ers["kernel"] == "quantum") & (ers["q"] == 16)]["mean"].iloc[0])
    q16_t = float(ers_t[(ers_t["kernel"] == "quantum") & (ers_t["q"] == 16)]["mean"].iloc[0])
    vrows.append(dict(
        check="effrank_v2_monotonic_and_crosses_rbf_q16", value_to=q16_to, value_t=q16_t,
        diff_to_minus_t=q16_to - q16_t,
        verdict_to=erv_to, verdict_t=erv_t, same_or_changed="SAME" if erv_to == erv_t else "CHANGED",
    ))

    gcell = g01_to.merge(g01_t[["model", "q", "g_mean"]], on=["model", "q"], suffixes=("_to", "_t"))
    gcell["diff"] = gcell["g_mean_to"] - gcell["g_mean_t"]
    gd01_to = gd[(gd["lambda_rel"] == 0.01) & (gd["direction"] == "C->Q") & (gd["classical_kernel"] == "rbf_scale")]
    gd01_t = gd_t_raw[(gd_t_raw["lambda_rel"] == 0.01) & (gd_t_raw["direction"] == "C->Q") & (gd_t_raw["classical_kernel"] == "rbf_scale")]
    gseed = gd01_to.merge(gd01_t[["model", "q", "seed", "g"]], on=["model", "q", "seed"], suffixes=("_to", "_t"))
    gseed["diff"] = gseed["g_to"] - gseed["g_t"]
    ers_m = ers.merge(ers_t[["model", "q", "kernel", "mean"]], on=["model", "q", "kernel"], suffixes=("_to", "_t"))
    ers_m["diff"] = ers_m["mean_to"] - ers_m["mean_t"]

    VC = pd.DataFrame(vrows)
    n_changed = int((VC["same_or_changed"] == "CHANGED").sum())
    g18_max_g = None
    if os.path.exists(G18_GEO):
        g18 = pd.read_csv(G18_GEO)
        r18 = g18[(g18["prep"] == "train_only") & (g18["encoder_group"] == "3enc") & (g18["lambda_rel"] == 0.01)]
        if len(r18):
            g18_max_g = float(r18["g_rbf_to_q_max_cell_mean"].iloc[0])

    decision = dict(
        n_geometry_units=int(gd.groupby(["model", "q", "seed"]).ngroups),
        n_effrank_v2_units=int(er_v2.groupby(["model", "q", "seed"]).ngroups),
        s20_max_g_rbf_to_q_to=max_g_to,
        s20_max_g_rbf_to_q_t=max_g_t,
        g18_max_g_rbf_to_q_to=g18_max_g,
        max_abs_cell_diff_g01=float(gcell["diff"].abs().max()),
        max_abs_seed_diff_g01=float(gseed["diff"].abs().max()),
        max_abs_cell_diff_effrank=float(ers_m["diff"].abs().max()),
        total_test_rows_outside_range=int(al[al["kernel"] == "quantum"]["test_rows_outside_range"].sum()),
        max_abs_test_angle=float(al[al["kernel"] == "quantum"]["max_abs_test_angle"].max()),
        n_verdicts_checked=int(len(VC)),
        n_changed=n_changed,
        overall_status="SAME" if n_changed == 0 else "CHANGED",
        changed_items=VC[VC["same_or_changed"] == "CHANGED"].to_dict("records"),
    )

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        gd[["model", "q", "seed", "lambda", "lambda_rel", "direction", "classical_kernel", "g", "N", "sqrtN"]].to_csv(os.path.join(out_dir, "geometric_difference.csv"), index=False)
        mc[["model", "q", "seed", "lambda", "lambda_rel", "kernel", "s_K", "s_simple", "N"]].to_csv(os.path.join(out_dir, "model_complexity.csv"), index=False)
        lc.to_csv(os.path.join(out_dir, "learning_curves.csv"), index=False)
        al.to_csv(os.path.join(out_dir, "alignment.csv"), index=False)
        vk.to_csv(os.path.join(out_dir, "label_variance_topk.csv"), index=False)
        gds.to_csv(os.path.join(out_dir, "geometric_difference_summary.csv"), index=False)
        mcs.to_csv(os.path.join(out_dir, "model_complexity_summary.csv"), index=False)
        hc.to_csv(os.path.join(out_dir, "huang_check.csv"), index=False)
        hcs.to_csv(os.path.join(out_dir, "huang_check_summary.csv"), index=False)
        lcs.to_csv(os.path.join(out_dir, "learning_curves_summary.csv"), index=False)
        cross.to_csv(os.path.join(out_dir, "learning_curves_crossing.csv"), index=False)
        als.to_csv(os.path.join(out_dir, "alignment_summary.csv"), index=False)
        k50.to_csv(os.path.join(out_dir, "label_variance_k50.csv"), index=False)
        er_v2[["model", "q", "seed", "kernel", "eff_rank", "n_train"]].to_csv(os.path.join(out_dir, "effrank_all.csv"), index=False)
        ers.to_csv(os.path.join(out_dir, "effrank_summary.csv"), index=False)
        er[["model", "q", "seed", "kernel", "eff_rank", "n_train"]].to_csv(os.path.join(out_dir, "effrank_all_33cells.csv"), index=False)
        VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
        with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2)
    return VC, decision


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parts", default=os.path.join(HERE, "parts"))
    p.add_argument("--out", default=HERE)
    a = p.parse_args()
    gd = cat(a.parts, "geometric_difference")
    mc = cat(a.parts, "model_complexity")
    lc = cat(a.parts, "learning_curves")
    al = cat(a.parts, "alignment")
    vk = cat(a.parts, "label_variance_topk")
    er = cat(a.parts, "effrank")
    vc, dec = evaluate(gd, mc, lc, al, vk, er, out_dir=a.out)
    print(f"Aggregated {dec['n_geometry_units']} geometry units, {dec['n_effrank_v2_units']} effrank_v2 units")
    print(f"s20 max g(RBF->Q, 0.01): TO={dec['s20_max_g_rbf_to_q_to']:.4f} vs T={dec['s20_max_g_rbf_to_q_t']:.4f} (g18 TO={dec['g18_max_g_rbf_to_q_to']})")
    print(f"Verdicts: {dec['n_verdicts_checked']} checked, {dec['n_changed']} CHANGED -> {dec['overall_status']}")
    print(vc.to_string(index=False))


if __name__ == "__main__":
    main()
