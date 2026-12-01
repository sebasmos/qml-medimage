#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_method_data_matched_entanglement_train_only.
Imports ONLY Python standard library plus numpy and pandas.
Verifies all_results.csv, comparison.csv, variant_comparison.csv, decision.json, and stored T
comparison.csv directly from raw parts/ within 1e-12.
"""
import ast
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), "2026-11_method_data_matched_entanglement")
MODEL_LIST = ["medsiglip-448-v2", "rad-dino"]
Q_LIST = [6, 8, 11]
BETAS = [1.0, 0.5]
FAMILIES = ["G0", "G1", "G2", "G3", "G4", "G5"]
REFS = ["G0", "G3", "rbf_bal", "lin_bal"]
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
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def signflip_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    return float(np.mean(null >= obs - 1e-12)), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def classify(delta, p_holm):
    if p_holm < 0.05:
        return "ahead" if delta > 0 else "behind"
    return "not separated"


def per_seed_f1(df):
    out = {}
    for m in MODEL_LIST:
        for q in Q_LIST:
            for beta in BETAS:
                d = df[(df.model == m) & (df.q == q)]
                t = {f: d[(d.graph == f) & (d.beta == beta)].groupby("seed").f1.mean() for f in FAMILIES}
                for c in ["lin_bal", "rbf_bal"]:
                    t[c] = d[d.graph == c].groupby("seed").f1.mean()
                out[(m, q, beta)] = pd.DataFrame(t).sort_index()
    return out


def build_comp(tabs):
    rows = []
    for (m, q, beta), T in tabs.items():
        T = T.dropna()
        for ref in REFS:
            fams = [f for f in FAMILIES if f not in ("G0", ref)] if ref == "G3" else [f for f in FAMILIES if f != "G0"]
            res = []
            for f in fams:
                p1, p2 = signflip_p(T[f], T[ref])
                a_v, b_v = T[f].to_numpy(float), T[ref].to_numpy(float)
                res.append({
                    "model": m, "q": q, "beta": beta, "family": f, "reference": ref, "n_seeds": len(T),
                    "mean_f1_family": float(a_v.mean()), "mean_f1_ref": float(b_v.mean()),
                    "delta": float(a_v.mean() - b_v.mean()),
                    "wins": int((a_v > b_v).sum()), "ties": int((a_v == b_v).sum()), "losses": int((a_v < b_v).sum()),
                    "p_one_sided": p1, "p_two_sided": p2,
                })
            for r, a_p in zip(res, holm([x["p_two_sided"] for x in res])):
                r["p_holm_two_sided"] = float(a_p)
            rows += res
    return pd.DataFrame(rows)


def check_df(actual, expected, label):
    if list(actual.columns) != list(expected.columns) or len(actual) != len(expected):
        raise RuntimeError(f"{label} shape/columns mismatch")
    max_d = 0.0
    for col in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[col]) and pd.api.types.is_numeric_dtype(expected[col]):
            a = actual[col].to_numpy(float)
            b = expected[col].to_numpy(float)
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
    to_files = sorted(glob.glob(os.path.join(HERE, "parts", "*.csv")))
    t_files = sorted(glob.glob(os.path.join(STORED, "parts", "*.csv")))
    if len(to_files) != 60 or len(t_files) != 60:
        raise RuntimeError(f"Expected 60 TO and 60 T part files, got {len(to_files)} and {len(t_files)}")
    to_df = pd.concat([pd.read_csv(f) for f in to_files], ignore_index=True)
    t_df = pd.concat([pd.read_csv(f) for f in t_files], ignore_index=True)

    d_all = check_df(pd.read_csv(os.path.join(HERE, "all_results.csv")), to_df, "all_results.csv")
    tabs_to = per_seed_f1(to_df)
    tabs_t = per_seed_f1(t_df)
    comp_to = build_comp(tabs_to)
    comp_t = build_comp(tabs_t)
    d_comp = check_df(pd.read_csv(os.path.join(HERE, "comparison.csv")), comp_to, "comparison.csv")

    key = ["model", "q", "beta", "family", "reference"]
    t_disk = pd.read_csv(os.path.join(STORED, "comparison.csv")).sort_values(key).reset_index(drop=True)
    d_stored = check_df(t_disk, comp_t.sort_values(key).reset_index(drop=True), "stored_T_comparison.csv")

    t_idx = comp_t.set_index(key)
    vc_rows = []
    for r in comp_to.itertuples(index=False):
        rt = t_idx.loc[(r.model, r.q, r.beta, r.family, r.reference)]
        T_to, T_t = tabs_to[(r.model, r.q, r.beta)], tabs_t[(r.model, r.q, r.beta)]
        seeds = sorted(set(T_to.index) & set(T_t.index))
        d_to_s = (T_to.loc[seeds, r.family] - T_to.loc[seeds, r.reference]).to_numpy(float)
        d_t_s = (T_t.loc[seeds, r.family] - T_t.loc[seeds, r.reference]).to_numpy(float)
        f_to_s = T_to.loc[seeds, r.family].to_numpy(float)
        f_t_s = T_t.loc[seeds, r.family].to_numpy(float)
        v_to = classify(r.delta, r.p_holm_two_sided)
        v_t = classify(float(rt["delta"]), float(rt["p_holm_two_sided"]))
        vc_rows.append({
            "model": r.model, "q": int(r.q), "beta": float(r.beta), "family": r.family, "reference": r.reference,
            "n_seeds": int(r.n_seeds), "to_mean_f1_family": float(r.mean_f1_family),
            "t_mean_f1_family": float(rt["mean_f1_family"]),
            "diff_mean_f1_family": float(r.mean_f1_family - float(rt["mean_f1_family"])),
            "seed_diff_f1_min": float((f_to_s - f_t_s).min()), "seed_diff_f1_max": float((f_to_s - f_t_s).max()),
            "to_mean_f1_ref": float(r.mean_f1_ref), "t_mean_f1_ref": float(rt["mean_f1_ref"]),
            "to_delta": float(r.delta), "t_delta": float(rt["delta"]),
            "diff_delta_to_minus_t": float(r.delta - float(rt["delta"])),
            "to_seed_delta_min": float(d_to_s.min()), "to_seed_delta_max": float(d_to_s.max()),
            "seed_diff_delta_min": float((d_to_s - d_t_s).min()), "seed_diff_delta_max": float((d_to_s - d_t_s).max()),
            "to_p_one_sided": float(r.p_one_sided), "t_p_one_sided": float(rt["p_one_sided"]),
            "to_p_two_sided": float(r.p_two_sided), "t_p_two_sided": float(rt["p_two_sided"]),
            "to_p_holm_two_sided": float(r.p_holm_two_sided), "t_p_holm_two_sided": float(rt["p_holm_two_sided"]),
            "to_verdict": v_to, "t_verdict": v_t, "status": "SAME" if v_to == v_t else "CHANGED",
        })
    vc_re = pd.DataFrame(vc_rows)
    d_vc = check_df(pd.read_csv(os.path.join(HERE, "variant_comparison.csv")), vc_re, "variant_comparison.csv")

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    n_met = 0
    for q in Q_LIST:
        for beta in BETAS:
            for fam in ["G1", "G2"]:
                ok = all(
                    len(c := comp_to[(comp_to.model == m) & (comp_to.q == q) & (comp_to.beta == beta) & (comp_to.family == fam)]) == 4
                    and bool(((c.delta > 0) & (c.p_holm_two_sided < 0.05)).all())
                    for m in MODEL_LIST
                )
                n_met += int(ok)
    exp_v = "SAME" if n_met == 0 else "CHANGED"
    if dec["n_criterion_met_to"] != n_met or dec["experiment_verdict"] != exp_v:
        raise RuntimeError("decision.json verdict mismatch")

    print(
        f"recompute_independent=PASS all_results={d_all:.3e} comparison={d_comp:.3e} "
        f"variant_comparison={d_vc:.3e} stored_T={d_stored:.3e} verdict={exp_v} met={n_met}/12"
    )


if __name__ == "__main__":
    main()
