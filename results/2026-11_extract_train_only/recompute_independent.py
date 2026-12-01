#!/usr/bin/env python
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_extract_train_only directly from raw parts/*.csv.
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
ORDER = [
    "medsiglip-v2", "rad-dino", "vit32-timm-cls", "vit32-in21k-cls", "vit32-in21k-mean",
    "dinov2-base-cls", "dinov2-base-mean", "biomedclip", "xraysiglip",
]
VIT_SETS = ["vit32-in21k-cls", "vit32-in21k-mean", "vit16-in21k-cls", "vit16-in21k-mean"]
VIT_QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    allowed = {"ast", "glob", "itertools", "json", "os", "sys", "numpy", "pandas"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, f"Disallowed from-import: {node.module}"


def signflip_p(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    n = len(d)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    obs = float(d.mean())
    p1 = float(np.mean(null >= obs - 1e-12))
    p2 = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return p1, p2


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * ps[k])
        adj[k] = min(1.0, run)
    return adj


def boot_ci_vit(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(10000, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    assert_zero_repo_imports()
    files = sorted(glob.glob(os.path.join(HERE, "parts", "*.csv")))
    assert len(files) == 710, f"Expected 710 part CSVs, got {len(files)}"
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert len(D) == 710, f"Expected 710 rows, got {len(D)}"

    S = pd.read_csv(os.path.join(HERE, "summary.csv")).set_index(["set", "q"])
    assert len(S) == 71
    max_diff = 0.0
    for (s, q), g in D.groupby(["set", "q"]):
        g = g.sort_values("seed")
        r = S.loc[(s, int(q))]
        for col in ["g_rbf_to_q", "g_lin_to_q", "s_q", "s_rbf", "conc_eff_rank", "f1_qsvm", "f1_lin", "f1_rbf", "auc_qsvm", "auc_rbf"]:
            max_diff = max(max_diff, abs(float(g[col].mean()) - float(r[f"{col}_mean"])))
            max_diff = max(max_diff, abs(float(g[col].std(ddof=1)) - float(r[f"{col}_sd"])))
        for comp, bcol in [("qsvm_vs_lin", "f1_lin"), ("qsvm_vs_rbf", "f1_rbf")]:
            d = g["f1_qsvm"].values - g[bcol].values
            _, p2 = signflip_p(g["f1_qsvm"].values, g[bcol].values)
            max_diff = max(max_diff, abs(float(d.mean()) - float(r[f"{comp}_delta_mean"])))
            max_diff = max(max_diff, abs(p2 - float(r[f"{comp}_p_signflip_two_sided"])))

    C = pd.read_csv(os.path.join(HERE, "vit16_cells.csv")).set_index(["set", "q"])
    assert len(C) == 44
    pb_list, pw_list, keys = [], [], []
    for s in VIT_SETS:
        for q in VIT_QS:
            g = D[(D["set"] == s) & (D["q"] == q)].sort_values("seed")
            pb, _ = signflip_p(g["f1_qsvm"].values, g["f1_rbf"].values)
            pw, _ = signflip_p(g["f1_rbf"].values, g["f1_qsvm"].values)
            pb_list.append(pb)
            pw_list.append(pw)
            keys.append((s, q))
            max_diff = max(max_diff, abs(float((g["f1_qsvm"] - g["f1_rbf"]).mean()) - float(C.loc[(s, q), "delta_rbf"])))
            max_diff = max(max_diff, abs(pb - float(C.loc[(s, q), "p_better"])))
            max_diff = max(max_diff, abs(pw - float(C.loc[(s, q), "p_worse"])))
    hb, hw = holm(pb_list), holm(pw_list)
    for k, b_v, w_v in zip(keys, hb, hw):
        max_diff = max(max_diff, abs(float(b_v) - float(C.loc[k, "holm_better"])))
        max_diff = max(max_diff, abs(float(w_v) - float(C.loc[k, "holm_worse"])))

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    sub = D[D["set"].isin(VIT_SETS) & D["q"].isin(VIT_QS)]
    contrast = sub.assign(c=sub["f1_qsvm"] - sub["f1_rbf"]).groupby(["set", "seed"]).c.mean().unstack("set")
    for name, num, den in [
        ("r2_vit32", "vit32-in21k-cls", "vit32-in21k-mean"),
        ("r2_vit16", "vit16-in21k-cls", "vit16-in21k-mean"),
        ("r3_cls", "vit16-in21k-cls", "vit32-in21k-cls"),
        ("r3_mean", "vit16-in21k-mean", "vit32-in21k-mean"),
    ]:
        d = (contrast[num] - contrast[den]).values
        lo, hi = boot_ci_vit(d)
        rv = dec["vit16_readings_to"][name]
        max_diff = max(max_diff, abs(float(d.mean()) - float(rv["mean"])), abs(lo - float(rv["lo95"])), abs(hi - float(rv["hi95"])))
        assert (lo >= -0.02 and hi <= 0.02) == (rv["verdict"] == "does not matter")

    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent PASS: n_parts=710 summary=71 vit16=44 max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
