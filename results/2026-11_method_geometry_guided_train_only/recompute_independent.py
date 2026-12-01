#!/usr/bin/env python
"""
recompute_independent.py -- Standalone zero-repo-import recomputation from raw parts/ for GAP-10h
(results/2026-11_method_geometry_guided_train_only).
Uses ONLY Python stdlib + numpy + pandas. Verifies AST imports and <= 1e-12 numerical agreement.
"""
import ast
import glob
import itertools
import json
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ALLOWED_IMPORTS = {"ast", "glob", "itertools", "json", "os", "sys", "numpy", "pandas"}


def verify_ast_zero_repo_imports():
    tree = ast.parse(open(os.path.abspath(__file__), encoding="utf-8").read())
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                used.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            used.add(node.module.split(".")[0])
    bad = used - ALLOWED_IMPORTS
    if bad:
        raise RuntimeError(f"Forbidden imports in recompute_independent.py: {sorted(bad)}")
    return sorted(used)


def paired_summary_indep(a, b, n_iters=10000, seed=42):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    d = a - b
    wins, ties, losses = int((a > b).sum()), int((a == b).sum()), int((a < b).sum())
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_iters, n))
    boot = (a[idx] - b[idx]).mean(axis=1)
    obs = float(np.mean(d))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p_one = float(np.mean(null >= obs - 1e-12))
    p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "delta_mean": obs,
        "delta_std": float(np.std(d, ddof=1)),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": p_one,
        "p_signflip_two_sided": p_two,
    }


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (n - rank) * p[idx]))
        adj[idx] = run
    return adj


def max_table_diff(df_a, df_b, keys):
    a = df_a.sort_values(keys).reset_index(drop=True)
    b = df_b.sort_values(keys).reset_index(drop=True)
    assert len(a) == len(b) and list(a.columns) == list(b.columns), "Schema/row mismatch"
    mx = 0.0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
            va = a[c].to_numpy(dtype=float)
            vb = b[c].to_numpy(dtype=float)
            assert np.array_equal(np.isnan(va), np.isnan(vb)), f"NaN mismatch on {c}"
            mask = ~np.isnan(va)
            if mask.any():
                mx = max(mx, float(np.abs(va[mask] - vb[mask]).max()))
        else:
            sa = a[c].fillna("<NA>").astype(str).tolist()
            sb = b[c].fillna("<NA>").astype(str).tolist()
            assert sa == sb, f"String mismatch on {c}"
    return mx


def main():
    used = verify_ast_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    parts = os.path.join(here, "parts")

    ks = pd.concat([pd.read_csv(os.path.join(parts, f)) for f in sorted(os.listdir(parts)) if f.endswith("_kernels.csv")], ignore_index=True)
    sl = pd.concat([pd.read_csv(os.path.join(parts, f)) for f in sorted(os.listdir(parts)) if f.endswith("_selected.csv")], ignore_index=True)

    rows = []
    for (m, q, s), g in sl.groupby(["model", "q", "seed"]):
        for _, r in g[g.kind.isin(["real", "bound"])].iterrows():
            rows.append({
                "model": m, "q": q, "seed": s,
                "method": f"rule_{r['rule']}" if r["rule"] in "ABC" else "oracle",
                "test_f1": r["test_f1"], "test_accuracy": r["test_accuracy"], "test_auc": r["test_auc"],
                "collapse": r["collapse"], "train_f1": r["train_f1"], "kernel": r["kernel"],
                "g_rbf_to_q": r["g_rbf_to_q"], "ratio": r["ratio"], "eff_rank": r["eff_rank"],
            })
        kk = ks[(ks.model == m) & (ks.q == q) & (ks.seed == s)]
        rows.append({
            "model": m, "q": q, "seed": s, "method": "random_pick",
            "test_f1": kk["test_f1"].mean(), "test_accuracy": kk["test_accuracy"].mean(),
            "test_auc": kk["test_auc"].mean(), "collapse": kk["collapse"].mean(), "train_f1": kk["train_f1"].mean(),
        })
        for rule in "BC":
            nn = g[g.kind.str.startswith("null") & (g.rule == rule)]
            rows.append({
                "model": m, "q": q, "seed": s, "method": f"null_{rule}",
                "test_f1": nn["test_f1"].mean(), "test_accuracy": nn["test_accuracy"].mean(),
                "test_auc": nn["test_auc"].mean(), "collapse": nn["collapse"].mean(), "train_f1": nn["train_f1"].mean(),
            })
    res = pd.DataFrame(rows)
    b = pd.read_csv(os.path.join(here, "baselines_to.csv"))
    inv = {"medsiglip-v2": "medsiglip-448-v2", "rad-dino": "rad-dino"}
    b = b[b.classifier.isin(["qsvm_bal", "svm_linear_bal", "svm_rbf_cv", "svm_rbf_bal"]) & b.q.isin([4, 6, 8, 11, 16]) & b.model.isin(inv)]
    b = b.assign(
        model=b.model.map(inv),
        method=b.classifier.map({"qsvm_bal": "qsvm_bal_beta1", "svm_linear_bal": "linear_bal", "svm_rbf_cv": "rbf_cv_bal", "svm_rbf_bal": "rbf_bal"}),
    )[["model", "q", "seed", "method", "test_f1", "test_accuracy", "test_auc", "collapse", "train_f1"]]
    cells = set(zip(sl.model, sl.q, sl.seed))
    b = b[[c in cells for c in zip(b.model, b.q, b.seed)]]
    res = pd.concat([res, b], ignore_index=True)

    methods = ["rule_A", "rule_B", "rule_C", "null_B", "null_C", "random_pick", "oracle", "qsvm_bal_beta1", "linear_bal", "rbf_cv_bal", "rbf_bal"]
    crow, prow = [], []
    for (m, q), g in res.groupby(["model", "q"]):
        piv = g.pivot_table(index="seed", columns="method", values="test_f1")
        crow.append({"model": m, "q": q, "n_seeds": len(piv), **{k: piv[k].mean() for k in methods if k in piv}})
        for meth in ["rule_A", "rule_B", "rule_C"]:
            for base in ["qsvm_bal_beta1", "linear_bal", "rbf_cv_bal", "random_pick", "null_B", "null_C"]:
                d = piv[[meth, base]].dropna()
                ps = paired_summary_indep(d[meth].values, d[base].values)
                prow.append({"model": m, "q": q, "method": meth, "baseline": base, "n": len(d), "mean_method": d[meth].mean(), "mean_baseline": d[base].mean(), **ps})
    comp = pd.DataFrame(crow)
    pst = pd.DataFrame(prow)

    d_all = max_table_diff(res, pd.read_csv(os.path.join(here, "all_results.csv")), ["model", "q", "seed", "method"])
    d_comp = max_table_diff(comp, pd.read_csv(os.path.join(here, "comparison.csv")), ["model", "q"])
    d_pst = max_table_diff(pst, pd.read_csv(os.path.join(here, "paired_stats.csv")), ["model", "q", "method", "baseline"])

    # Also check variant_comparison.csv against stored T
    pst_t = pd.read_csv(os.path.join(repo, "results", "2026-11_method_geometry_guided", "paired_stats.csv"))
    for df in (pst, pst_t):
        df.sort_values(["method", "baseline", "model", "q"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        df["p_holm_10"] = np.nan
        for _, idx in df.groupby(["method", "baseline"]).groups.items():
            df.loc[idx, "p_holm_10"] = holm(df.loc[idx, "p_signflip_two_sided"].values)
    vc_disk = pd.read_csv(os.path.join(here, "variant_comparison.csv")).sort_values(["method", "baseline", "model", "q"]).reset_index(drop=True)
    d_vc = float(np.max(np.abs(vc_disk["to_value"].to_numpy() - pst["delta_mean"].to_numpy())))
    max_diff = max(d_all, d_comp, d_pst, d_vc)
    assert max_diff <= 1e-12, f"Tolerance exceeded: {max_diff}"
    print(f"PASS recompute_independent.py (GAP-10h): imports={used} max_diff={max_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
