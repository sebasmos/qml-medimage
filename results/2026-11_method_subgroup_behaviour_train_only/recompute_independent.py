#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_method_subgroup_behaviour_train_only.
Imports ONLY Python standard library plus numpy and pandas.
Verifies all_results.csv, subgroup_comparison.csv, variant_comparison.csv,
decision.json, and stored T subgroup_comparison.csv directly from raw parts/ within 1e-12.
"""
import ast
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), "2026-11_method_subgroup_behaviour")
ENCODERS = ["medsiglip-v2", "rad-dino"]
QS = [4, 8, 16]
VAR_LIST = ["sex", "age", "race", "view"]
METRICS = ["auc", "f1", "tpr", "fpr", "ece"]
COMPS = [
    ("qsvm_b1", "rbf"), ("qsvm_b1", "linear"),
    ("qsvm_b0.25", "rbf"), ("qsvm_b0.25", "linear"),
    ("qsvm_b1", "rbf_cv"), ("rbf_x4", "rbf"),
]
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read(), __file__)
    allowed = {"ast", "glob", "itertools", "json", "os", "numpy", "pandas"}
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                seen.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            seen.add(node.module.split(".")[0])
    bad = seen - allowed
    if bad:
        raise RuntimeError(f"Disallowed imports: {sorted(bad)}")


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        out[i] = min(1.0, run)
    return out


def signflip_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    return float(np.mean(null >= obs - 1e-12)), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def per_seed_stats(df):
    d = df[(df["var"] != "all") & (df.survives == 1)]
    recs = []
    for (enc, q, seed, mod), g in d.groupby(["encoder", "q", "seed", "model"]):
        for v in VAR_LIST + ["pooled"]:
            gg = g if v == "pooled" else g[g["var"] == v]
            if len(gg) < 2:
                continue
            r = {"encoder": enc, "q": int(q), "seed": int(seed), "model": mod, "var": v, "n_cells": len(gg)}
            for m in METRICS:
                r[f"{m}_macro"] = float(gg[m].mean())
                r[f"{m}_gap"] = float(gg[m].max() - gg[m].min())
            recs.append(r)
    return pd.DataFrame(recs)


def compare(ps):
    recs = []
    for (enc, q), g in ps.groupby(["encoder", "q"]):
        for a, b in COMPS:
            for v in VAR_LIST + ["pooled"]:
                A = g[(g.model == a) & (g["var"] == v)].set_index("seed")
                B = g[(g.model == b) & (g["var"] == v)].set_index("seed")
                seeds = sorted(set(A.index) & set(B.index))
                if len(seeds) < 3:
                    continue
                for m in [f"{k}_{t}" for k in METRICS for t in ("macro", "gap")]:
                    xa, xb = A.loc[seeds, m].to_numpy(float), B.loc[seeds, m].to_numpy(float)
                    p_gt, p2 = signflip_p(xa, xb)
                    p_lt, _ = signflip_p(xb, xa)
                    recs.append({
                        "encoder": enc, "q": int(q), "a": a, "b": b, "var": v, "metric": m,
                        "n_seeds": len(seeds), "a_mean": float(xa.mean()), "b_mean": float(xb.mean()),
                        "delta_mean": float((xa - xb).mean()), "p_two_sided": p2,
                        "p_a_less": p_lt, "p_a_greater": p_gt,
                    })
    c = pd.DataFrame(recs)
    for col in ["p_two_sided", "p_a_less", "p_a_greater"]:
        c[f"{col}_holm"] = np.nan
    for _, idx in c[c["var"].isin(VAR_LIST)].groupby(["encoder", "q", "a", "b", "metric"]).groups.items():
        for col in ["p_two_sided", "p_a_less", "p_a_greater"]:
            c.loc[idx, f"{col}_holm"] = holm(c.loc[idx, col].to_numpy(float))
    return c


def classify(a, b, metric, var, delta, p_less_h, p_two_h, p_two):
    if a == "qsvm_b1" and b in ("rbf", "linear") and metric == "auc_gap" and var != "pooled":
        return "smaller_gap" if (p_less_h < 0.05 and delta < 0) else "not separated"
    p_use = p_two_h if var != "pooled" else p_two
    if pd.notna(p_use) and p_use < 0.05:
        return "higher" if delta > 0 else "lower"
    return "not separated"


def check_df(actual, expected, label):
    if list(actual.columns) != list(expected.columns) or len(actual) != len(expected):
        raise RuntimeError(f"{label} shape/columns mismatch")
    max_d = 0.0
    for col in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[col]) and pd.api.types.is_numeric_dtype(expected[col]):
            a, b = actual[col].to_numpy(float), expected[col].to_numpy(float)
            if (np.isnan(a) ^ np.isnan(b)).any():
                raise RuntimeError(f"{label}[{col}] NaN mismatch")
            ok = ~np.isnan(a)
            if ok.any():
                max_d = max(max_d, float(np.max(np.abs(a[ok] - b[ok]))))
        else:
            if not (actual[col].fillna("").astype(str) == expected[col].fillna("").astype(str)).all():
                raise RuntimeError(f"{label}[{col}] string mismatch")
    if max_d > TOL:
        raise RuntimeError(f"{label} max_diff={max_d:.3e} > {TOL}")
    return max_d


def main():
    assert_zero_repo_imports()
    to_df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "parts", "*_q*.csv")))], ignore_index=True)
    t_df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(STORED, "parts", "*_q*.csv")))], ignore_index=True)

    d_all = check_df(pd.read_csv(os.path.join(HERE, "all_results.csv")), to_df, "all_results.csv")
    ps_to, ps_t = per_seed_stats(to_df), per_seed_stats(t_df)
    comp_to, comp_t = compare(ps_to), compare(ps_t)
    d_comp = check_df(pd.read_csv(os.path.join(HERE, "subgroup_comparison.csv")), comp_to, "subgroup_comparison.csv")

    key = ["encoder", "q", "a", "b", "var", "metric"]
    t_disk = pd.read_csv(os.path.join(STORED, "subgroup_comparison.csv")).sort_values(key).reset_index(drop=True)
    d_stored = check_df(t_disk, comp_t.sort_values(key).reset_index(drop=True), "stored_T_subgroup_comparison.csv")

    t_idx = comp_t.set_index(key)
    vc_rows = []
    for r in comp_to.itertuples(index=False):
        rt = t_idx.loc[(r.encoder, r.q, r.a, r.b, r.var, r.metric)]
        g_to = ps_to[(ps_to.encoder == r.encoder) & (ps_to.q == r.q) & (ps_to["var"] == r.var)]
        g_t = ps_t[(ps_t.encoder == r.encoder) & (ps_t.q == r.q) & (ps_t["var"] == r.var)]
        A_to, B_to = g_to[g_to.model == r.a].set_index("seed")[r.metric], g_to[g_to.model == r.b].set_index("seed")[r.metric]
        A_t, B_t = g_t[g_t.model == r.a].set_index("seed")[r.metric], g_t[g_t.model == r.b].set_index("seed")[r.metric]
        seeds = sorted(set(A_to.index) & set(B_to.index) & set(A_t.index) & set(B_t.index))
        d_to_s = (A_to.loc[seeds] - B_to.loc[seeds]).to_numpy(float)
        d_t_s = (A_t.loc[seeds] - B_t.loc[seeds]).to_numpy(float)
        v_to = classify(r.a, r.b, r.metric, r.var, r.delta_mean, r.p_a_less_holm, r.p_two_sided_holm, r.p_two_sided)
        v_t = classify(r.a, r.b, r.metric, r.var, float(rt["delta_mean"]), float(rt["p_a_less_holm"]) if pd.notna(rt["p_a_less_holm"]) else np.nan, float(rt["p_two_sided_holm"]) if pd.notna(rt["p_two_sided_holm"]) else np.nan, float(rt["p_two_sided"]))
        vc_rows.append({
            "encoder": r.encoder, "q": int(r.q), "a": r.a, "b": r.b, "var": r.var, "metric": r.metric,
            "is_primary_auc_gap": int(r.a == "qsvm_b1" and r.b in ("rbf", "linear") and r.metric == "auc_gap" and r.var != "pooled"),
            "n_seeds": int(r.n_seeds), "to_a_mean": float(r.a_mean), "t_a_mean": float(rt["a_mean"]),
            "to_b_mean": float(r.b_mean), "t_b_mean": float(rt["b_mean"]),
            "to_delta": float(r.delta_mean), "t_delta": float(rt["delta_mean"]),
            "diff_delta_to_minus_t": float(r.delta_mean - float(rt["delta_mean"])),
            "to_seed_delta_min": float(d_to_s.min()), "to_seed_delta_max": float(d_to_s.max()),
            "seed_diff_delta_min": float((d_to_s - d_t_s).min()), "seed_diff_delta_max": float((d_to_s - d_t_s).max()),
            "to_p_a_less": float(r.p_a_less), "t_p_a_less": float(rt["p_a_less"]),
            "to_p_a_less_holm": float(r.p_a_less_holm) if pd.notna(r.p_a_less_holm) else np.nan,
            "t_p_a_less_holm": float(rt["p_a_less_holm"]) if pd.notna(rt["p_a_less_holm"]) else np.nan,
            "to_p_two_sided_holm": float(r.p_two_sided_holm) if pd.notna(r.p_two_sided_holm) else np.nan,
            "t_p_two_sided_holm": float(rt["p_two_sided_holm"]) if pd.notna(rt["p_two_sided_holm"]) else np.nan,
            "to_verdict": v_to, "t_verdict": v_t, "status": "SAME" if v_to == v_t else "CHANGED",
        })
    d_vc = check_df(pd.read_csv(os.path.join(HERE, "variant_comparison.csv")), pd.DataFrame(vc_rows), "variant_comparison.csv")

    n_met = 0
    for q in QS:
        for v in VAR_LIST:
            ok = True
            for enc in ENCODERS:
                for b in ["rbf", "linear"]:
                    r = comp_to[(comp_to.encoder == enc) & (comp_to.q == q) & (comp_to.a == "qsvm_b1") & (comp_to.b == b) & (comp_to["var"] == v) & (comp_to.metric == "auc_gap")]
                    ok &= (not r.empty) and bool(r.iloc[0].p_a_less_holm < 0.05 and r.iloc[0].delta_mean < 0)
            n_met += int(ok)
    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    exp_v = "SAME" if n_met == 0 else "CHANGED"
    if dec["n_criterion_met_to"] != n_met or dec["experiment_verdict"] != exp_v:
        raise RuntimeError("decision.json verdict mismatch")

    print(
        f"recompute_independent=PASS all_results={d_all:.3e} subgroup_comparison={d_comp:.3e} "
        f"variant_comparison={d_vc:.3e} stored_T={d_stored:.3e} verdict={exp_v} met={n_met}/12"
    )


if __name__ == "__main__":
    main()
