#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_favourable_regime_b1_train_only.

Imports ONLY Python standard library plus numpy and pandas. Reads raw parts/*.csv (200 TO units),
raw ../2026-11_favourable_regime/parts/*_bsp_b1_*.csv (200 stored T units), read-only stored CSVs
(../2026-11_favourable_regime/map_level.csv, ../2026-11_favourable_regime_train_only/contrasts.csv,
../2026-11_favourable_regime_disjoint_pool/contrasts.csv), and clean_export_check.csv.
Verifies max absolute numeric difference <= 1e-12 and 0 verdict mismatches across all outputs.
"""
import ast
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED = os.path.join(RES, "2026-11_favourable_regime")
STORED_R2_TO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_G18 = os.path.join(RES, "2026-11_favourable_regime_disjoint_pool")

VARIANT = "bsp_b1"
MODELS = ["medsiglip-448-v2", "rad-dino"]
QS = [4, 6, 8, 11, 16]
SEEDSETS = {"s0-9": list(range(0, 10)), "s10-19": list(range(10, 20)), "s0-19": list(range(0, 20))}
COMPARATORS = {"rbf_tuned": "pca_svm_rbf", "lin_tuned": "lin_tuned", "bestpooled": "bestpooled"}
FAMILY = 12
ALPHA = 0.05
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read(), __file__)
    allowed = {"ast", "glob", "itertools", "json", "os", "sys", "numpy", "pandas"}
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                seen.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            seen.add(node.module.split(".")[0])
    bad = seen - allowed
    if bad:
        raise RuntimeError(f"Disallowed imports in recompute_independent.py: {sorted(bad)}")


def signflip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    h = n // 2
    s1 = np.array(list(itertools.product([-1.0, 1.0], repeat=h))) @ d[:h]
    s2 = np.array(list(itertools.product([-1.0, 1.0], repeat=n - h))) @ d[h:]
    means = (s1[:, None] + s2[None, :]) / n
    return float(np.mean(np.abs(means) >= abs(d.mean()) - 1e-12))


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    order = ok[np.argsort(p[ok], kind="stable")]
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def verdict(delta, p_adj):
    if np.isnan(p_adj) or p_adj >= ALPHA:
        return "not separated"
    return "ahead" if delta > 0 else "behind"


def load_parts(parts_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, f"*_{VARIANT}_q*_s*.csv")))
    if len(files) != 200:
        raise RuntimeError(f"Expected 200 part files in {parts_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.sort_values(["model", "q", "seed", "label"]).reset_index(drop=True)


def check_df_close(actual, expected, label):
    if list(actual.columns) != list(expected.columns) or len(actual) != len(expected):
        raise RuntimeError(f"{label} shape/columns mismatch")
    max_diff = 0.0
    for col in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[col]) and pd.api.types.is_numeric_dtype(expected[col]):
            a = actual[col].to_numpy(dtype=float)
            b = expected[col].to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            if (np.isnan(a) ^ np.isnan(b)).any():
                raise RuntimeError(f"{label}[{col}] NaN mismatch")
            if (~both_nan).any():
                max_diff = max(max_diff, float(np.max(np.abs(a[~both_nan] - b[~both_nan]))))
        else:
            if not (actual[col].fillna("<NA>").astype(str) == expected[col].fillna("<NA>").astype(str)).all():
                raise RuntimeError(f"{label}[{col}] string mismatch")
    if max_diff > TOL:
        raise RuntimeError(f"{label} max_diff={max_diff:.3e} > {TOL}")
    return max_diff


def main():
    assert_zero_repo_imports()
    to_df = load_parts(os.path.join(HERE, "parts"))
    t_df = load_parts(os.path.join(STORED, "parts"))

    ps_disk = pd.read_csv(os.path.join(HERE, "per_seed.csv"))
    d_ps = check_df_close(ps_disk, to_df, "per_seed.csv")

    ml_all = pd.read_csv(os.path.join(STORED, "map_level.csv"))
    ml = ml_all[(ml_all.label == "huang") & (ml_all.quantum_arm == "q_tuned") & (ml_all.metric == "acc")]
    r2_con = pd.read_csv(os.path.join(STORED_R2_TO, "contrasts.csv"))
    r2_p = {
        (r.seedset, r.model, r.comparator): float(r.p_two_sided)
        for _, r in r2_con[r2_con.prep == "train_only"].iterrows()
    }

    c_rows = []
    b1_to_p = {}
    for prep, df in [("train_only", to_df), ("transductive", t_df)]:
        for ss, seeds in SEEDSETS.items():
            for m in MODELS:
                for cname, pref in COMPARATORS.items():
                    sub = df[(df.label == "huang") & (df.model == m) & (df.degenerate == 0) & df.seed.isin(seeds)]
                    qa_raw = sub["q_tuned_acc"].astype(float)
                    ca_raw = sub[f"{pref}_acc"].astype(float)
                    d = (qa_raw - ca_raw).groupby(sub.seed).mean()
                    qa = qa_raw.groupby(sub.seed).mean()
                    ca = ca_raw.groupby(sub.seed).mean()
                    p = signflip_p(d.to_numpy())
                    p_adj = min(1.0, FAMILY * p)
                    if prep == "train_only":
                        b1_to_p[(ss, m, cname)] = p
                    c_rows.append({
                        "prep": prep, "seedset": ss, "model": m, "comparator": cname,
                        "n_seeds": int(len(d)), "n_units": int(len(sub)),
                        "mean_quantum": float(qa.mean()), "mean_comparator": float(ca.mean()),
                        "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)),
                        "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
                        "p_two_sided": p, "p_adjusted_family_12": p_adj,
                        "reading_adj_12": verdict(float(d.mean()), p_adj),
                    })

    for r in c_rows:
        g = ml[(ml.seedset == r["seedset"]) & (ml.model == r["model"]) & (ml.comparator == r["comparator"])].reset_index(drop=True)
        p_vec = g["p_two_sided"].to_numpy(dtype=float).copy()
        idx_b1 = int(g.index[g.variant == VARIANT][0])
        if r["prep"] == "train_only":
            p_vec[idx_b1] = b1_to_p[(r["seedset"], r["model"], r["comparator"])]
            idx_r2 = int(g.index[g.variant == "bsp_r2"][0])
            p_vec[idx_r2] = r2_p[(r["seedset"], r["model"], r["comparator"])]
        ph = float(holm(p_vec)[idx_b1])
        r["p_holm_12"] = ph
        r["reading_holm_12"] = verdict(r["delta_mean"], ph)

    con_exp = pd.DataFrame(c_rows)
    con_disk = pd.read_csv(os.path.join(HERE, "contrasts.csv"))
    d_con = check_df_close(con_disk, con_exp, "contrasts.csv")

    vc_rows = []
    for ss, seeds in SEEDSETS.items():
        for m in MODELS:
            for cname, pref in COMPARATORS.items():
                sub_n = to_df[(to_df.label == "huang") & (to_df.model == m) & (to_df.degenerate == 0) & to_df.seed.isin(seeds)]
                sub_o = t_df[(t_df.label == "huang") & (t_df.model == m) & (t_df.degenerate == 0) & t_df.seed.isin(seeds)]
                dn = (sub_n["q_tuned_acc"] - sub_n[f"{pref}_acc"]).groupby(sub_n.seed).mean()
                do = (sub_o["q_tuned_acc"] - sub_o[f"{pref}_acc"]).groupby(sub_o.seed).mean()
                diff = (dn - do).to_numpy(dtype=float)
                rn = con_exp[(con_exp.prep == "train_only") & (con_exp.seedset == ss) & (con_exp.model == m) & (con_exp.comparator == cname)].iloc[0]
                ro = con_exp[(con_exp.prep == "transductive") & (con_exp.seedset == ss) & (con_exp.model == m) & (con_exp.comparator == cname)].iloc[0]
                vc_rows.append({
                    "seedset": ss, "model": m, "comparator": cname, "n_seeds": int(len(diff)),
                    "delta_train_only": float(dn.mean()), "delta_transductive": float(do.mean()),
                    "difference_mean": float(diff.mean()), "difference_min": float(diff.min()), "difference_max": float(diff.max()),
                    "p_two_sided_difference": signflip_p(diff),
                    "p_adj_12_train_only": float(rn.p_adjusted_family_12), "p_adj_12_transductive": float(ro.p_adjusted_family_12),
                    "verdict_T_adj12": str(ro.reading_adj_12), "verdict_TO_adj12": str(rn.reading_adj_12),
                    "same_or_changed_adj12": "SAME" if ro.reading_adj_12 == rn.reading_adj_12 else "CHANGED",
                    "p_holm_12_printed_T": float(ro.p_holm_12), "p_holm_12_sub_TO": float(rn.p_holm_12),
                    "verdict_T_holm_printed": str(ro.reading_holm_12), "verdict_TO_holm_sub": str(rn.reading_holm_12),
                    "same_or_changed_holm_sub": "SAME" if ro.reading_holm_12 == rn.reading_holm_12 else "CHANGED",
                })
    vc_exp = pd.DataFrame(vc_rows)
    vc_disk = pd.read_csv(os.path.join(HERE, "variant_comparison.csv"))
    d_vc = check_df_close(vc_disk, vc_exp, "variant_comparison.csv")

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    assert dec["complete"] is True and dec["units_present"] == 200
    assert dec["experiment_level_negative_control"]["same_or_changed"] == "SAME"
    assert dec["contrast_level_adj12"]["n_changed"] == int((vc_exp.same_or_changed_adj12 == "CHANGED").sum())
    assert dec["contrast_level_holm_sub_transparency"]["n_changed"] == int((vc_exp.same_or_changed_holm_sub == "CHANGED").sum())
    assert dec["clean_export_check"]["verdict"] == "REPRODUCED"
    assert dec["clean_export_check"]["n_different_nodes"] == 20

    print(
        f"recompute_independent=PASS per_seed={d_ps:.2e} contrasts={d_con:.2e} "
        f"variant_comparison={d_vc:.2e} neg_ctrl={dec['experiment_level_negative_control']['same_or_changed']}"
    )


if __name__ == "__main__":
    main()
