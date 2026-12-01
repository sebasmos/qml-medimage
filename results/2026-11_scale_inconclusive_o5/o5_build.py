#!/usr/bin/env python3
"""o5_build.py: Post hoc side-by-side audit of the 11 inconclusive s20 scale cells vs g18 (O5).

Reads ONLY committed aggregate CSV/JSON files (zero new model fits, zero per-row data):
  - results/2026-11_scale_v3/scale_all.csv & paired_tests.csv
  - results/2026-11_scale_v3_seeds10to19/scale_all_s10to19.csv & paired_tests_s0to19.csv
  - results/2026-11_scale_disjoint_pool/scale_all.csv, paired_tests.csv, & decision.json
  - results/2026-11_main_analysis_ledger/numbers_for_paper_extended.csv

Recomputes every paired statistic, Holm-adjusted p-value (m = 11 q-values per encoder),
exact 2^18 one-sided sign-flip TOST p-value, and g18 bootstrap CI directly from raw
per-seed / per-group scale_all*.csv tables, asserts exact agreement (<= 1e-12) against
stored paired_tests*.csv, and writes the O5 side-by-side tables and decision.json.
"""
import argparse
import json
import os
import socket
import sys

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ["medsiglip-448", "rad-dino", "vit-patch32-cls"]
Q_ORDER = ["20", "24", "28", "32", "48", "64", "96", "128", "256", "512", "full"]
BETAS = ["1", "1/2", "1/4", "1/sqrt(q/16)"]
RULE = "1/sqrt(q/16)"
C_GRID = [0.01, 0.1, 1, 10, 100]
MARGIN = 0.03
ALPHA = 0.05
R_BOOT = 2000

CONTRAST_SPECS = [
    ("C2_primary_Qcv_rule_minus_RBFcv", "q_cv_rule", "rbfcv"),
    ("S3_Qsel_minus_RBFwide", "q_sel", "rbfwide"),
    ("C3_Qcv_beta1_minus_RBFcv", "q_cv_beta1", "rbfcv"),
]


def holm(p):
    p = np.asarray(p, dtype=np.float64)
    out = np.full(len(p), np.nan, dtype=np.float64)
    ok = np.where(~np.isnan(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def _half_sums(v):
    k = len(v)
    signs = ((np.arange(1 << k, dtype=np.int64)[:, None] >> np.arange(k, dtype=np.int64)) & 1) * 2 - 1
    return (signs * v[None, :]).sum(axis=1)


def signflip_two_sided_exact(d):
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0 or n > 24:
        return np.nan
    s1 = _half_sums(d[: n // 2])
    s2 = _half_sums(d[n // 2 :])
    means = np.abs(np.add.outer(s1, s2)) / n
    return float((means >= abs(float(d.mean())) - 1e-12).mean())


def signflip_one_sided_gt(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0 or n > 24:
        return np.nan
    obs = float(x.mean())
    s1 = _half_sums(x[: n // 2])
    s2 = _half_sums(x[n // 2 :])
    means = np.add.outer(s1, s2) / n
    return float((means >= obs - 1e-12).mean())


def signflip_tost_exact(d, margin=MARGIN):
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    return float(max(signflip_one_sided_gt(d + margin), signflip_one_sided_gt(margin - d)))


def paired_stats(d, compute_sf_exact=False, boot_G=None):
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    if se == 0.0:
        ci90_lo, ci90_hi, ci95_lo, ci95_hi = m, m, m, m
        p_ttest = 1.0 if m == 0.0 else 0.0
        p_tost = 0.0 if abs(m) < MARGIN else 1.0
    else:
        t90 = float(stats.t.ppf(0.95, n - 1))
        t95 = float(stats.t.ppf(0.975, n - 1))
        ci90_lo, ci90_hi = m - t90 * se, m + t90 * se
        ci95_lo, ci95_hi = m - t95 * se, m + t95 * se
        p_ttest = float(2.0 * stats.t.sf(abs(m) / se, n - 1))
        p_tost = float(max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1)))
    res = {
        "n_seeds": int(n),
        "mean_diff": m,
        "sd_diff": sd,
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "p_ttest": p_ttest,
        "p_tost": p_tost,
        "n_neg": int((d < 0).sum()),
        "n_pos": int((d > 0).sum()),
    }
    if compute_sf_exact:
        res["p_signflip"] = signflip_two_sided_exact(d)
        res["p_tost_signflip"] = signflip_tost_exact(d, MARGIN)
    else:
        res["p_signflip"] = signflip_two_sided_exact(d) if n <= 16 else np.nan
        res["p_tost_signflip"] = np.nan
    if boot_G is not None:
        bm = d[boot_G].mean(axis=1)
        q025, q05, q95, q975 = np.percentile(bm, [2.5, 5.0, 95.0, 97.5])
        res["boot_ci90_lo"] = float(q05)
        res["boot_ci90_hi"] = float(q95)
        res["boot_ci95_lo"] = float(q025)
        res["boot_ci95_hi"] = float(q975)
    return res


def classify_verdict(mean_diff, p_tost_holm, p_test_holm):
    if np.isnan(p_tost_holm):
        return "NO DATA"
    sig = p_test_holm < ALPHA
    if p_tost_holm < ALPHA:
        if sig:
            side = "lower" if mean_diff < 0 else "higher"
            return f"PARITY (small difference, quantum {side})"
        return "PARITY"
    if sig:
        return "QUANTUM LOWER" if mean_diff < 0 else "QUANTUM HIGHER"
    return "NOT SHOWN"


def base_verdict(v):
    v = str(v)
    if v.startswith("PARITY"):
        return "PARITY"
    return v


def build_per_seed(df, seed_col="seed"):
    rows = []
    for (prep, model, q_label, s), g in df.groupby(["prep", "model", "q_label", seed_col], sort=False):
        g = g.set_index("beta_name")
        if not all(b in g.index for b in BETAS):
            continue
        r0 = g.iloc[0]
        row = {
            "prep": prep,
            "model": model,
            "q_label": str(q_label),
            "q": int(r0["q"]),
            "seed": int(s),
            "rbfcv_f1": float(r0["rbfcv_test_f1"]),
            "rbfcv_auc": float(r0["rbfcv_test_auc"]),
            "rbfwide_f1": float(r0["rbfwide_test_f1"]),
            "rbfwide_auc": float(r0["rbfwide_test_auc"]),
            "q_cv_rule_f1": float(g.loc[RULE, "qcv_test_f1"]),
            "q_cv_rule_auc": float(g.loc[RULE, "qcv_test_auc"]),
            "q_cv_beta1_f1": float(g.loc["1", "qcv_test_f1"]),
            "q_cv_beta1_auc": float(g.loc["1", "qcv_test_auc"]),
        }
        best = None
        for b in BETAS:
            for C in C_GRID:
                sc = float(g.loc[b, f"qsvm_bal_cvf1_C{C}"])
                if best is None or sc > best[0]:
                    best = (sc, b, C)
        _, bb, cc = best
        row["q_sel_f1"] = float(g.loc[bb, f"qsvm_bal_testf1_C{cc}"])
        row["q_sel_auc"] = float(g.loc[bb, f"qsvm_bal_testauc_C{cc}"])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_table(per_seed_df, compute_sf_exact=False, use_boot=False):
    n_seeds_unique = int(per_seed_df["seed"].nunique())
    boot_G = None
    if use_boot:
        rng = np.random.RandomState(0)
        boot_G = rng.randint(0, n_seeds_unique, size=(R_BOOT, n_seeds_unique))
    q_rank = {ql: idx for idx, ql in enumerate(Q_ORDER)}
    rows = []
    for prep in ["train_only", "transductive"]:
        for cname, q_stem, c_stem in CONTRAST_SPECS:
            for metric in ["f1", "auc"]:
                sub_p = per_seed_df[per_seed_df["prep"] == prep]
                for model in MODELS:
                    sub_m = sub_p[sub_p["model"] == model]
                    cell_rows = []
                    for ql in Q_ORDER:
                        g = sub_m[sub_m["q_label"] == ql].sort_values("seed")
                        qa = g[f"{q_stem}_{metric}"].to_numpy(dtype=np.float64)
                        ca = g[f"{c_stem}_{metric}"].to_numpy(dtype=np.float64)
                        d = qa - ca
                        st = paired_stats(d, compute_sf_exact=compute_sf_exact, boot_G=boot_G)
                        rec = {
                            "prep": prep,
                            "contrast": cname,
                            "metric": metric,
                            "model": model,
                            "q_label": ql,
                            "q": int(g["q"].iloc[0]),
                            "q_order": q_rank[ql],
                            "mean_quantum": float(qa.mean()),
                            "mean_classical": float(ca.mean()),
                        }
                        rec.update(st)
                        cell_rows.append(rec)
                    cdf = pd.DataFrame(cell_rows)
                    # Holm over m = 11 q-values within each encoder (prep, contrast, metric, model)
                    cdf["p_tost_holm"] = holm(cdf["p_tost"].to_numpy())
                    cdf["p_ttest_holm"] = holm(cdf["p_ttest"].to_numpy())
                    cdf["verdict"] = [
                        classify_verdict(md, pt, pp)
                        for md, pt, pp in zip(cdf["mean_diff"], cdf["p_tost_holm"], cdf["p_ttest_holm"])
                    ]
                    if compute_sf_exact:
                        cdf["p_signflip_holm"] = holm(cdf["p_signflip"].to_numpy())
                        cdf["p_tost_signflip_holm"] = holm(cdf["p_tost_signflip"].to_numpy())
                        cdf["verdict_signflip"] = [
                            classify_verdict(md, pt, pp)
                            for md, pt, pp in zip(cdf["mean_diff"], cdf["p_tost_signflip_holm"], cdf["p_signflip_holm"])
                        ]
                    else:
                        cdf["p_signflip_holm"] = np.nan
                        cdf["p_tost_signflip_holm"] = np.nan
                        cdf["verdict_signflip"] = ""
                    rows.append(cdf)
    return pd.concat(rows, ignore_index=True)


def verify_against_stored(recomp, stored, label, check_cols, is_g18=False):
    st = stored.copy()
    if is_g18 and "reading" in st.columns:
        st = st[st["reading"] == "full_18"].copy()
    st["q_label"] = st["q_label"].astype(str)
    m = recomp.merge(st, on=["prep", "contrast", "metric", "model", "q_label"], suffixes=("_new", "_ref"))
    assert len(m) == len(recomp), f"{label}: merge length mismatch {len(m)} != {len(recomp)}"
    max_diff = 0.0
    for col in check_cols:
        a = m[f"{col}_new"].to_numpy(dtype=np.float64)
        b = m[f"{col}_ref"].to_numpy(dtype=np.float64)
        mask = ~(np.isnan(a) & np.isnan(b))
        diff = float(np.max(np.abs(a[mask] - b[mask]))) if mask.any() else 0.0
        assert diff <= 1e-12, f"{label} col={col} max_diff={diff:.3e} > 1e-12"
        max_diff = max(max_diff, diff)
    assert (m["verdict_new"] == m["verdict_ref"]).all(), f"{label}: verdict mismatch"
    if is_g18:
        assert (m["verdict_signflip_new"] == m["verdict_signflip_ref"]).all(), f"{label}: verdict_signflip mismatch"
    return max_diff


def classify_s20_vs_g18(v_s20, v_g18):
    b20 = base_verdict(v_s20)
    b18 = base_verdict(v_g18)
    if b20 == "NOT SHOWN":
        if b18 == "NOT SHOWN":
            return "STILL_INCONCLUSIVE", "STILL_INCONCLUSIVE"
        if b18 == "PARITY":
            return "RESOLVED", "RESOLVED_PARITY"
        if b18 == "QUANTUM LOWER":
            return "RESOLVED", "RESOLVED_QUANTUM_LOWER"
        if b18 == "QUANTUM HIGHER":
            return "RESOLVED", "RESOLVED_QUANTUM_HIGHER"
        return "RESOLVED", f"RESOLVED_{b18}"
    if b20 == b18:
        return "SAME", f"SAME_{b20.replace(' ', '_')}"
    return "CHANGED", f"CHANGED_{b20.replace(' ', '_')}_TO_{b18.replace(' ', '_')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out-dir", default="results/2026-11_scale_inconclusive_o5")
    args = ap.parse_args()

    root = os.path.abspath(args.repo_root)
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)

    p_s10_raw = os.path.join(root, "results/2026-11_scale_v3/scale_all.csv")
    p_s10_pt = os.path.join(root, "results/2026-11_scale_v3/paired_tests.csv")
    p_s19_raw = os.path.join(root, "results/2026-11_scale_v3_seeds10to19/scale_all_s10to19.csv")
    p_s20_pt = os.path.join(root, "results/2026-11_scale_v3_seeds10to19/paired_tests_s0to19.csv")
    p_g18_raw = os.path.join(root, "results/2026-11_scale_disjoint_pool/scale_all.csv")
    p_g18_pt = os.path.join(root, "results/2026-11_scale_disjoint_pool/paired_tests.csv")
    p_g18_dec = os.path.join(root, "results/2026-11_scale_disjoint_pool/decision.json")
    p_ledger = os.path.join(root, "results/2026-11_main_analysis_ledger/numbers_for_paper_extended.csv")

    df_s10_raw = pd.read_csv(p_s10_raw)
    df_s19_raw = pd.read_csv(p_s19_raw)
    df_s20_raw = pd.concat([df_s10_raw, df_s19_raw], ignore_index=True)
    df_g18_raw = pd.read_csv(p_g18_raw)
    if "subset_k" in df_g18_raw.columns and "seed" not in df_g18_raw.columns:
        df_g18_raw = df_g18_raw.rename(columns={"subset_k": "seed"})

    assert len(df_s10_raw) == 2640, len(df_s10_raw)
    assert len(df_s19_raw) == 2640, len(df_s19_raw)
    assert len(df_s20_raw) == 5280, len(df_s20_raw)
    assert len(df_g18_raw) == 4752, len(df_g18_raw)

    ps_s10 = build_per_seed(df_s10_raw, "seed")
    ps_s20 = build_per_seed(df_s20_raw, "seed")
    ps_g18 = build_per_seed(df_g18_raw, "seed")

    pt_s10 = compute_paired_table(ps_s10, compute_sf_exact=False, use_boot=False)
    pt_s20 = compute_paired_table(ps_s20, compute_sf_exact=False, use_boot=False)
    pt_g18 = compute_paired_table(ps_g18, compute_sf_exact=True, use_boot=True)

    # Exact cross-check against stored paired_tests*.csv (<= 1e-12)
    base_cols = ["mean_diff", "sd_diff", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "p_ttest", "p_tost", "p_tost_holm", "p_ttest_holm"]
    g18_cols = base_cols + ["p_signflip", "p_tost_signflip", "p_signflip_holm", "p_tost_signflip_holm", "boot_ci90_lo", "boot_ci90_hi", "boot_ci95_lo", "boot_ci95_hi"]
    d_s10 = verify_against_stored(pt_s10, pd.read_csv(p_s10_pt), "s10", base_cols, is_g18=False)
    d_s20 = verify_against_stored(pt_s20, pd.read_csv(p_s20_pt), "s20", base_cols, is_g18=False)
    d_g18 = verify_against_stored(pt_g18, pd.read_csv(p_g18_pt), "g18", g18_cols, is_g18=True)
    max_stored_diff = max(d_s10, d_s20, d_g18)

    # Merge s10, s20, g18 across all contrasts/metrics/preps
    key_cols = ["prep", "contrast", "metric", "model", "q_label", "q", "q_order"]
    s10_keep = key_cols + ["n_seeds", "mean_diff", "sd_diff", "ci90_lo", "ci90_hi", "p_tost_holm", "p_ttest_holm", "verdict"]
    s20_keep = key_cols + ["n_seeds", "mean_quantum", "mean_classical", "mean_diff", "sd_diff", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "p_ttest", "p_tost", "p_tost_holm", "p_ttest_holm", "n_neg", "n_pos", "verdict"]
    g18_keep = key_cols + ["n_seeds", "mean_quantum", "mean_classical", "mean_diff", "sd_diff", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "boot_ci90_lo", "boot_ci90_hi", "boot_ci95_lo", "boot_ci95_hi", "p_ttest", "p_tost", "p_tost_holm", "p_ttest_holm", "p_signflip", "p_tost_signflip", "p_signflip_holm", "p_tost_signflip_holm", "n_neg", "n_pos", "verdict", "verdict_signflip"]

    merged = (
        pt_s10[s10_keep]
        .rename(columns={c: f"{c}_s10" for c in s10_keep if c not in key_cols})
        .merge(
            pt_s20[s20_keep].rename(columns={c: f"{c}_s20" for c in s20_keep if c not in key_cols}),
            on=key_cols,
        )
        .merge(
            pt_g18[g18_keep].rename(columns={c: f"{c}_g18" for c in g18_keep if c not in key_cols}),
            on=key_cols,
        )
        .sort_values(["prep", "contrast", "metric", "model", "q_order"])
        .reset_index(drop=True)
    )

    statuses, details = zip(*[classify_s20_vs_g18(v20, v18) for v20, v18 in zip(merged["verdict_s20"], merged["verdict_g18"])])
    merged["status_s20_vs_g18"] = list(statuses)
    merged["resolution_detail"] = list(details)
    merged["signflip_agrees_g18"] = [
        base_verdict(a) == base_verdict(b)
        for a, b in zip(merged["verdict_g18"], merged["verdict_signflip_g18"])
    ]
    merged["delta_g18_minus_s20"] = merged["mean_diff_g18"] - merged["mean_diff_s20"]
    merged["ci90_width_s20"] = merged["ci90_hi_s20"] - merged["ci90_lo_s20"]
    merged["ci90_width_g18"] = merged["ci90_hi_g18"] - merged["ci90_lo_g18"]
    merged["ci90_width_ratio_g18_over_s20"] = merged["ci90_width_g18"] / merged["ci90_width_s20"]

    # Primary 33-cell table: C2 F1 train_only
    prim33 = merged[
        (merged["prep"] == "train_only")
        & (merged["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv")
        & (merged["metric"] == "f1")
    ].drop(columns=["q_order"]).reset_index(drop=True)
    assert len(prim33) == 33, len(prim33)

    # Primary 11 inconclusive s20 cells table
    inconc11 = prim33[prim33["verdict_s20"] == "NOT SHOWN"].reset_index(drop=True)
    assert len(inconc11) == 11, len(inconc11)

    # Secondary contrasts side-by-side (C2 AUC TO, S3 F1/AUC TO, C3 F1/AUC TO, C2 F1 transductive)
    sec_mask = (
        ((merged["prep"] == "train_only") & (merged["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv") & (merged["metric"] == "auc"))
        | ((merged["prep"] == "train_only") & (merged["contrast"] == "S3_Qsel_minus_RBFwide") & (merged["metric"].isin(["f1", "auc"])))
        | ((merged["prep"] == "train_only") & (merged["contrast"] == "C3_Qcv_beta1_minus_RBFcv") & (merged["metric"].isin(["f1", "auc"])))
        | ((merged["prep"] == "transductive") & (merged["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv") & (merged["metric"] == "f1"))
    )
    sec_df = merged[sec_mask].drop(columns=["q_order"]).reset_index(drop=True)
    assert len(sec_df) == 6 * 33, len(sec_df)

    inconc11.to_csv(os.path.join(out, "scale_inconclusive_11_side_by_side.csv"), index=False)
    prim33.to_csv(os.path.join(out, "scale_all_33_side_by_side.csv"), index=False)
    sec_df.to_csv(os.path.join(out, "scale_secondary_contrasts_side_by_side.csv"), index=False)

    # Ledger audit
    led = pd.read_csv(p_ledger)
    row_20s = led[led["row_id"] == "T2C-rule-20s"].iloc[0]
    ledger_audit = {
        "ledger_file": "results/2026-11_main_analysis_ledger/numbers_for_paper_extended.csv",
        "row_id": "T2C-rule-20s",
        "where_printed": str(row_20s["where_printed"]),
        "value_today": str(row_20s["value_today"]),
        "value_18_groups": str(row_20s["value_18_groups"]),
        "difference": str(row_20s["difference"]),
        "ledger_lists_11_cells_side_by_side": False,
        "finding": "Ledger row T2C-rule-20s reports only the aggregate inconclusive counts (11/33 on s20 vs 4/33 on g18) and does not tabulate the 11 individual inconclusive cells side by side. This O5 audit supplies the complete 11-cell and 33-cell side-by-side tables.",
    }
    with open(os.path.join(out, "ledger_audit.json"), "w", encoding="utf-8") as f:
        json.dump(ledger_audit, f, indent=2)
        f.write("\n")

    # Cross-check scale_disjoint_pool decision.json counts
    g18_dec = json.load(open(p_g18_dec, encoding="utf-8"))
    assert g18_dec["c2_f1_stored_rule"]["not_shown"] == int((prim33["verdict_g18"] == "NOT SHOWN").sum()) == 4
    assert g18_dec["c2_f1_stored_rule"]["parity"] == int(prim33["verdict_g18"].str.startswith("PARITY").sum()) == 21
    assert g18_dec["c2_f1_stored_rule"]["quantum_lower"] == int((prim33["verdict_g18"] == "QUANTUM LOWER").sum()) == 8
    assert g18_dec["c2_f1_stored_rule"]["quantum_higher"] == int((prim33["verdict_g18"] == "QUANTUM HIGHER").sum()) == 0

    g18_not_shown_cells = [
        f"{r.model}:q={r.q_label} (s20={r.verdict_s20})"
        for r in prim33[prim33["verdict_g18"] == "NOT SHOWN"].itertuples()
    ]

    decision = {
        "status": "COMPLETE",
        "post_hoc": True,
        "zero_new_model_fits": True,
        "primary_contrast": "C2_primary_Qcv_rule_minus_RBFcv",
        "primary_metric": "f1",
        "primary_prep": "train_only",
        "margin": MARGIN,
        "alpha": ALPHA,
        "holm_family_size_per_encoder": 11,
        "max_abs_diff_vs_stored_paired_tests": max_stored_diff,
        "s10_counts_33": {k: int(v) for k, v in prim33["verdict_s10"].value_counts().to_dict().items()},
        "s20_counts_33": {k: int(v) for k, v in prim33["verdict_s20"].value_counts().to_dict().items()},
        "g18_counts_33_stored_rule": {k: int(v) for k, v in prim33["verdict_g18"].value_counts().to_dict().items()},
        "g18_counts_33_signflip_rule": {k: int(v) for k, v in prim33["verdict_signflip_g18"].value_counts().to_dict().items()},
        "inconclusive_11_summary": {
            "total_s20_inconclusive": int(len(inconc11)),
            "resolved_total": int((inconc11["status_s20_vs_g18"] == "RESOLVED").sum()),
            "resolved_parity": int((inconc11["resolution_detail"] == "RESOLVED_PARITY").sum()),
            "resolved_quantum_lower": int((inconc11["resolution_detail"] == "RESOLVED_QUANTUM_LOWER").sum()),
            "resolved_quantum_higher": int((inconc11["resolution_detail"] == "RESOLVED_QUANTUM_HIGHER").sum()),
            "still_inconclusive": int((inconc11["status_s20_vs_g18"] == "STILL_INCONCLUSIVE").sum()),
            "signflip_agrees_all_11": bool(inconc11["signflip_agrees_g18"].all()),
            "all_11_g18_mean_diff_negative": bool((inconc11["mean_diff_g18"] < 0).all()),
            "resolved_parity_cells": [f"{r.model}:q={r.q_label}" for r in inconc11[inconc11["resolution_detail"] == "RESOLVED_PARITY"].itertuples()],
            "resolved_quantum_lower_cells": [f"{r.model}:q={r.q_label}" for r in inconc11[inconc11["resolution_detail"] == "RESOLVED_QUANTUM_LOWER"].itertuples()],
            "still_inconclusive_cells": [f"{r.model}:q={r.q_label}" for r in inconc11[inconc11["status_s20_vs_g18"] == "STILL_INCONCLUSIVE"].itertuples()],
        },
        "all_33_status_counts": {k: int(v) for k, v in prim33["status_s20_vs_g18"].value_counts().to_dict().items()},
        "all_33_g18_not_shown_reconciliation": g18_not_shown_cells,
        "ledger_lists_11_cells_side_by_side": False,
        "headline_verdict": "8 of 11 s20 inconclusive cells resolve on g18 (6 PARITY, 2 QUANTUM LOWER, 0 QUANTUM HIGHER); 3 remain STILL_INCONCLUSIVE (all ViT-B/32 CLS with negative point estimates); exact 2^18 sign-flip agrees 11/11.",
    }
    with open(os.path.join(out, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)
        f.write("\n")

    run_meta = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "slurm_node": os.environ.get("SLURMD_NODENAME", socket.gethostname()),
        "python": sys.executable,
        "max_abs_diff_vs_stored": max_stored_diff,
        "rows_inconc11": int(len(inconc11)),
        "rows_prim33": int(len(prim33)),
        "rows_secondary": int(len(sec_df)),
    }
    with open(os.path.join(out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)
        f.write("\n")

    print(
        f"O5_BUILD_OK node={run_meta['slurm_node']} job={run_meta['slurm_job_id']} "
        f"max_stored_diff={max_stored_diff:.3e} "
        f"resolved={decision['inconclusive_11_summary']['resolved_total']}/11 "
        f"(parity={decision['inconclusive_11_summary']['resolved_parity']}, "
        f"lower={decision['inconclusive_11_summary']['resolved_quantum_lower']}, "
        f"higher={decision['inconclusive_11_summary']['resolved_quantum_higher']}, "
        f"still={decision['inconclusive_11_summary']['still_inconclusive']})"
    )


if __name__ == "__main__":
    main()
