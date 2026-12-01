#!/usr/bin/env python
"""
recompute_independent.py -- Standalone zero-repo-import recomputation from raw parts/ for GAP-10f
(results/2026-11_method_hybrid_mkl_ard_train_only).
Uses ONLY Python stdlib + numpy + pandas + scipy. Verifies AST imports and <= 1e-12 agreement.
"""
import ast
import glob
import json
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats as sst

ALLOWED_IMPORTS = {"ast", "glob", "json", "os", "sys", "numpy", "pandas", "scipy"}
ENC = ["medsiglip-448-v2", "rad-dino"]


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


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m, dtype=float), 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def load_parts_indep(d, prefix=""):
    fs = sorted(glob.glob(os.path.join(d, "res_*.csv")))
    cols = {"model", "q", "seed", "label", "planted", "ntrain", "method", "auc", "cv_auc"}
    r = pd.concat([pd.read_csv(f, usecols=lambda c: c in cols) for f in fs], ignore_index=True)
    r["planted"] = r.planted.astype(str)
    r = r[(r.planted == "none") & (r.label == "insurance") & (r.ntrain > 1000)]
    if prefix:
        r = r.copy()
        r["method"] = prefix + r["method"]
    return r


def wide(*dfs):
    W = None
    for d in dfs:
        P = d.drop_duplicates(["model", "q", "seed", "method"]).pivot(index=["model", "q", "seed"], columns="method", values="auc")
        W = P if W is None else W.join(P, how="inner", rsuffix="_dup")
    return W


def cell_series(S, model, qs):
    s = S.xs(model, level="model")
    s = s[s.index.get_level_values("q").isin(qs)].dropna()
    g = s.groupby(level="seed")
    ok = g.size() == len(qs)
    return g.mean()[ok]


def contrast_tab(W, contrasts, cells):
    out = []
    for cn, (a, b) in contrasts.items():
        S = W[a] - W[b]
        rows = []
        for m in ENC:
            for cl, qs in cells.items():
                d = cell_series(S, m, qs).to_numpy(dtype=float)
                n = len(d)
                mean = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(n))
                t = float(sst.t.ppf(0.975, n - 1))
                p = float(2 * sst.t.sf(abs(mean) / se, n - 1)) if se > 0 else 1.0
                rows.append({"contrast": cn, "model": m, "cell": cl, "n": n, "mean": mean, "lo": mean - t * se, "hi": mean + t * se, "p": p})
        tab = pd.DataFrame(rows)
        tab["p_holm"] = holm(tab["p"].values)
        cls = []
        for r in tab.itertuples():
            if r.mean >= 0.002 and r.lo > 0 and r.p_holm < 0.05:
                cls.append("ahead")
            elif r.mean <= -0.002 and r.hi < 0 and r.p_holm < 0.05:
                cls.append("behind")
            else:
                cls.append("tied")
        tab["cls"] = cls
        out.append(tab)
    return pd.concat(out, ignore_index=True)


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
    hk_dir = os.path.join(repo, "results", "2026-11_method_hybrid_kernels_pqk")

    B = load_parts_indep(os.path.join(hk_dir, "parts_m22b"), "")
    N55 = load_parts_indep(os.path.join(here, "parts_l55"), "N:")
    N57 = load_parts_indep(os.path.join(here, "parts_l57"), "A:")
    N57b = load_parts_indep(os.path.join(here, "parts_l57b"), "F:")

    t55 = contrast_tab(
        wide(B, N55),
        {
            "HB_mkl minus C7t_mkl": ("N:HB_alignf", "N:C7t_alignf"),
            "HB_mkl minus rbf_cv": ("N:HB_alignf", "rbf_cv"),
            "H7_mkl minus C7_mkl": ("N:H7_alignf", "N:C7_alignf"),
            "C7t_mkl minus rbf_cv": ("N:C7t_alignf", "rbf_cv"),
            "HB_mkl minus HB_alignf(NNLS, parts_b)": ("N:HB_alignf", "HB_alignf"),
        },
        {"small(4,8,12)": [4, 8, 12], "q64": [64]},
    )
    t57 = contrast_tab(
        wide(B, N57),
        {
            "fid_ard minus fid_cv": ("A:fid_ard", "fid_cv"),
            "pqk_ard minus pqk_cv": ("A:pqk_ard", "pqk_cv"),
            "rbf_ard minus rbf_cv": ("A:rbf_ard", "rbf_cv"),
            "fid_ard minus rbf_ard": ("A:fid_ard", "A:rbf_ard"),
            "pqk_ard minus rbf_ard": ("A:pqk_ard", "A:rbf_ard"),
        },
        {"q4": [4], "q8": [8], "q12": [12]},
    )
    t57b = contrast_tab(
        wide(B, N57b, N57),
        {
            "fid_ard(F1) minus rbf_ard(F1)": ("F:fid_ard", "F:rbf_ard"),
            "pqk_ard(F1) minus rbf_ard(F1)": ("F:pqk_ard", "F:rbf_ard"),
            "fid_ard(F1) minus fid_cv": ("F:fid_ard", "fid_cv"),
            "pqk_ard(F1) minus pqk_cv": ("F:pqk_ard", "pqk_cv"),
            "rbf_ard(F1) minus rbf_cv": ("F:rbf_ard", "rbf_cv"),
            "fid_ard(KTA) minus rbf_ard(KTA)": ("A:fid_ard", "A:rbf_ard"),
            "pqk_ard(KTA) minus rbf_ard(KTA)": ("A:pqk_ard", "A:rbf_ard"),
        },
        {"q4": [4], "q8": [8], "q12": [12]},
    )

    d55 = max_table_diff(t55, pd.read_csv(os.path.join(here, "l55_cells.csv")), ["contrast", "model", "cell"])
    d57 = max_table_diff(t57, pd.read_csv(os.path.join(here, "l57_cells.csv")), ["contrast", "model", "cell"])
    d57b = max_table_diff(t57b, pd.read_csv(os.path.join(here, "l57b_cells.csv")), ["contrast", "model", "cell"])
    max_diff = max(d55, d57, d57b)
    assert max_diff <= 1e-12, f"Tolerance exceeded: {max_diff}"
    print(f"PASS recompute_independent.py (GAP-10f): imports={used} max_diff={max_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
