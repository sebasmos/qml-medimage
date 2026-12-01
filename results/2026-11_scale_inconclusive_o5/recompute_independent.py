#!/usr/bin/env python3
"""Standalone AST-clean zero-repo-import independent recomputation for O5."""
import ast
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ALLOWED_TOP = {"ast", "json", "math", "os", "sys", "numpy", "pandas", "scipy"}


def check_ast_zero_repo_imports():
    src = open(os.path.abspath(__file__), "r", encoding="utf-8").read()
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module.split(".")[0])
    disallowed = sorted(mods - ALLOWED_TOP)
    assert not disallowed, f"Disallowed imports found: {disallowed}"
    return sorted(mods)


def holm_adjust(pvals):
    n = len(pvals)
    idx = sorted(range(n), key=lambda i: pvals[i])
    out = [0.0] * n
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (n - rank) * pvals[i])
        prev = max(prev, val)
        out[i] = prev
    return out


def sf_exact_one_sided_gt(arr):
    v = np.asarray(arr, dtype=np.float64)
    n = len(v)
    obs = float(v.mean())
    k1 = n // 2
    k2 = n - k1
    s1 = (((np.arange(1 << k1)[:, None] >> np.arange(k1)) & 1) * 2 - 1) @ v[:k1]
    s2 = (((np.arange(1 << k2)[:, None] >> np.arange(k2)) & 1) * 2 - 1) @ v[k1:]
    cnt = int(np.sum((s1[:, None] + s2[None, :]) / n >= obs - 1e-12))
    return cnt / float(1 << n)


def sf_exact_two_sided(arr):
    v = np.asarray(arr, dtype=np.float64)
    n = len(v)
    obs = abs(float(v.mean()))
    k1 = n // 2
    k2 = n - k1
    s1 = (((np.arange(1 << k1)[:, None] >> np.arange(k1)) & 1) * 2 - 1) @ v[:k1]
    s2 = (((np.arange(1 << k2)[:, None] >> np.arange(k2)) & 1) * 2 - 1) @ v[k1:]
    cnt = int(np.sum(np.abs(s1[:, None] + s2[None, :]) / n >= obs - 1e-12))
    return cnt / float(1 << n)


def verdict_label(md, pt_h, p_h, alpha=0.05):
    sig = p_h < alpha
    if pt_h < alpha:
        if sig:
            return f"PARITY (small difference, quantum {'lower' if md < 0 else 'higher'})"
        return "PARITY"
    if sig:
        return "QUANTUM LOWER" if md < 0 else "QUANTUM HIGHER"
    return "NOT SHOWN"


def base_v(v):
    return "PARITY" if str(v).startswith("PARITY") else str(v)


def extract_c2_diffs(raw_df, prep, metric, seed_col="seed"):
    sub = raw_df[(raw_df["prep"] == prep) & (raw_df["beta_name"] == "1/sqrt(q/16)")].copy()
    sub["q_label"] = sub["q_label"].astype(str)
    qcol = "qcv_test_f1" if metric == "f1" else "qcv_test_auc"
    ccol = "rbfcv_test_f1" if metric == "f1" else "rbfcv_test_auc"
    out = {}
    for (m, ql), g in sub.groupby(["model", "q_label"]):
        g = g.sort_values(seed_col)
        out[(m, ql)] = g[qcol].to_numpy(dtype=np.float64) - g[ccol].to_numpy(dtype=np.float64)
    return out


def compute_group_stats(diffs_map, models, q_order, margin=0.03, do_sf=False, do_boot=False):
    res = {}
    boot_G = None
    if do_boot:
        first_len = len(next(iter(diffs_map.values())))
        boot_G = np.random.RandomState(0).randint(0, first_len, size=(2000, first_len))
    for m in models:
        raw_list = []
        for ql in q_order:
            d = diffs_map[(m, ql)]
            n = len(d)
            md = float(np.mean(d))
            sd = float(np.std(d, ddof=1))
            se = sd / math.sqrt(n)
            t90 = float(student_t.ppf(0.95, n - 1))
            t95 = float(student_t.ppf(0.975, n - 1))
            p_tt = float(2.0 * student_t.sf(abs(md) / se, n - 1))
            p_to = float(max(student_t.sf((md + margin) / se, n - 1), student_t.cdf((md - margin) / se, n - 1)))
            rec = {
                "mean_diff": md,
                "sd_diff": sd,
                "ci90_lo": md - t90 * se,
                "ci90_hi": md + t90 * se,
                "ci95_lo": md - t95 * se,
                "ci95_hi": md + t95 * se,
                "p_ttest": p_tt,
                "p_tost": p_to,
            }
            if do_sf:
                rec["p_signflip"] = sf_exact_two_sided(d)
                rec["p_tost_signflip"] = max(sf_exact_one_sided_gt(d + margin), sf_exact_one_sided_gt(margin - d))
            if do_boot:
                bm = d[boot_G].mean(axis=1)
                rec["boot_ci90_lo"] = float(np.percentile(bm, 5.0))
                rec["boot_ci90_hi"] = float(np.percentile(bm, 95.0))
            raw_list.append((ql, rec))
        pt_h = holm_adjust([r["p_tost"] for _, r in raw_list])
        pp_h = holm_adjust([r["p_ttest"] for _, r in raw_list])
        if do_sf:
            sft_h = holm_adjust([r["p_tost_signflip"] for _, r in raw_list])
            sfp_h = holm_adjust([r["p_signflip"] for _, r in raw_list])
        for i, (ql, r) in enumerate(raw_list):
            r["p_tost_holm"] = pt_h[i]
            r["p_ttest_holm"] = pp_h[i]
            r["verdict"] = verdict_label(r["mean_diff"], pt_h[i], pp_h[i])
            if do_sf:
                r["p_tost_signflip_holm"] = sft_h[i]
                r["p_signflip_holm"] = sfp_h[i]
                r["verdict_signflip"] = verdict_label(r["mean_diff"], sft_h[i], sfp_h[i])
            res[(m, ql)] = r
    return res


def main():
    imports = check_ast_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))

    s10_raw = pd.read_csv(os.path.join(root, "results/2026-11_scale_v3/scale_all.csv"))
    s19_raw = pd.read_csv(os.path.join(root, "results/2026-11_scale_v3_seeds10to19/scale_all_s10to19.csv"))
    s20_raw = pd.concat([s10_raw, s19_raw], ignore_index=True)
    g18_raw = pd.read_csv(os.path.join(root, "results/2026-11_scale_disjoint_pool/scale_all.csv"))
    g18_seed = "subset_k" if "subset_k" in g18_raw.columns else "seed"

    models = ["medsiglip-448", "rad-dino", "vit-patch32-cls"]
    q_order = ["20", "24", "28", "32", "48", "64", "96", "128", "256", "512", "full"]

    st_s10 = compute_group_stats(extract_c2_diffs(s10_raw, "train_only", "f1", "seed"), models, q_order)
    st_s20 = compute_group_stats(extract_c2_diffs(s20_raw, "train_only", "f1", "seed"), models, q_order)
    st_g18 = compute_group_stats(extract_c2_diffs(g18_raw, "train_only", "f1", g18_seed), models, q_order, do_sf=True, do_boot=True)

    prim33 = pd.read_csv(os.path.join(here, "scale_all_33_side_by_side.csv"))
    inconc11 = pd.read_csv(os.path.join(here, "scale_inconclusive_11_side_by_side.csv"))
    dec = json.load(open(os.path.join(here, "decision.json"), encoding="utf-8"))

    assert len(prim33) == 33 and len(inconc11) == 11
    max_diff = 0.0
    mismatches = 0
    for row in prim33.itertuples():
        key = (row.model, str(row.q_label))
        for col, ref in [
            ("mean_diff_s10", st_s10[key]["mean_diff"]),
            ("ci90_lo_s10", st_s10[key]["ci90_lo"]),
            ("ci90_hi_s10", st_s10[key]["ci90_hi"]),
            ("mean_diff_s20", st_s20[key]["mean_diff"]),
            ("ci90_lo_s20", st_s20[key]["ci90_lo"]),
            ("ci90_hi_s20", st_s20[key]["ci90_hi"]),
            ("p_tost_holm_s20", st_s20[key]["p_tost_holm"]),
            ("p_ttest_holm_s20", st_s20[key]["p_ttest_holm"]),
            ("mean_diff_g18", st_g18[key]["mean_diff"]),
            ("ci90_lo_g18", st_g18[key]["ci90_lo"]),
            ("ci90_hi_g18", st_g18[key]["ci90_hi"]),
            ("boot_ci90_lo_g18", st_g18[key]["boot_ci90_lo"]),
            ("boot_ci90_hi_g18", st_g18[key]["boot_ci90_hi"]),
            ("p_tost_holm_g18", st_g18[key]["p_tost_holm"]),
            ("p_ttest_holm_g18", st_g18[key]["p_ttest_holm"]),
            ("p_tost_signflip_holm_g18", st_g18[key]["p_tost_signflip_holm"]),
            ("p_signflip_holm_g18", st_g18[key]["p_signflip_holm"]),
        ]:
            diff = abs(float(getattr(row, col)) - float(ref))
            max_diff = max(max_diff, diff)
            if diff > 1e-12:
                mismatches += 1
        if row.verdict_s10 != st_s10[key]["verdict"]:
            mismatches += 1
        if row.verdict_s20 != st_s20[key]["verdict"]:
            mismatches += 1
        if row.verdict_g18 != st_g18[key]["verdict"]:
            mismatches += 1
        if row.verdict_signflip_g18 != st_g18[key]["verdict_signflip"]:
            mismatches += 1

    # Verify inconc11 subset & decision.json counts
    inc_keys = {(r.model, str(r.q_label)) for r in inconc11.itertuples()}
    exp_inc_keys = {k for k, v in st_s20.items() if v["verdict"] == "NOT SHOWN"}
    assert inc_keys == exp_inc_keys, f"Inconclusive key mismatch: {inc_keys ^ exp_inc_keys}"

    n_res_par = sum(1 for k in exp_inc_keys if base_v(st_g18[k]["verdict"]) == "PARITY")
    n_res_low = sum(1 for k in exp_inc_keys if base_v(st_g18[k]["verdict"]) == "QUANTUM LOWER")
    n_res_hi = sum(1 for k in exp_inc_keys if base_v(st_g18[k]["verdict"]) == "QUANTUM HIGHER")
    n_still = sum(1 for k in exp_inc_keys if base_v(st_g18[k]["verdict"]) == "NOT SHOWN")

    s = dec["inconclusive_11_summary"]
    assert s["total_s20_inconclusive"] == 11
    assert s["resolved_parity"] == n_res_par == 6
    assert s["resolved_quantum_lower"] == n_res_low == 2
    assert s["resolved_quantum_higher"] == n_res_hi == 0
    assert s["still_inconclusive"] == n_still == 3
    assert s["resolved_total"] == n_res_par + n_res_low + n_res_hi == 8
    assert mismatches == 0 and max_diff <= 1e-12

    print(
        f"INDEPENDENT_RECOMPUTE imports={imports} rows_prim33=33 rows_inconc11=11 "
        f"max_diff={max_diff:.3e} mismatches={mismatches} "
        f"resolved=8/11 (parity=6, lower=2, higher=0, still=3)"
    )


if __name__ == "__main__":
    main()
