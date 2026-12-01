#!/usr/bin/env python
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_noise_v3_train_only directly from raw parts/M_*.csv and parts/K_*.csv.
"""
import ast
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 0.02
ALPHA = 0.05
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    allowed = {"ast", "glob", "itertools", "json", "os", "numpy", "pandas", "scipy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, f"Disallowed from-import: {node.module}"


def signflip_two(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    null = (signs * d[None, :]).mean(axis=1)
    obs = float(d.mean())
    return float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    assert_zero_repo_imports()
    m_fs = sorted(glob.glob(os.path.join(HERE, "parts", "M_*.csv")))
    k_fs = sorted(glob.glob(os.path.join(HERE, "parts", "K_*.csv")))
    assert len(m_fs) == 60 and len(k_fs) == 60, (len(m_fs), len(k_fs))

    M = pd.concat([pd.read_csv(f) for f in m_fs], ignore_index=True)
    K = pd.concat([pd.read_csv(f) for f in k_fs], ignore_index=True)
    rep = M[M["level"] != "gate"].copy()
    rep["key"] = rep["arm"] + "|" + rep["level"] + "|" + rep["mode"] + "|" + rep["proj"]
    ps = rep.groupby(["model", "q", "seed", "arm", "level", "mode", "proj", "key"], as_index=False).agg(
        test_f1=("test_f1", "mean"), test_auc=("test_auc", "mean"),
    )

    con = pd.read_csv(os.path.join(HERE, "contrasts.csv"))
    max_diff = 0.0
    for (contrast, metric, lv, md, pj), g in con.groupby(["contrast", "metric", "level", "mode", "proj"]):
        g = g.reset_index(drop=True)
        ps_list = []
        for _, r in g.iterrows():
            a = ps[(ps["model"] == r["model"]) & (ps["q"] == r["q"]) & (ps["key"] == r["arm_key"])].set_index("seed")[metric].sort_index()
            b = ps[(ps["model"] == r["model"]) & (ps["q"] == r["q"]) & (ps["key"] == r["ref_key"])].set_index("seed")[metric].sort_index()
            d = (a - b).values
            mean = float(d.mean())
            sd = float(d.std(ddof=1))
            half = float(sps.t.ppf(0.95, len(d) - 1) * sd / np.sqrt(len(d)))
            p2 = signflip_two(a.values, b.values)
            ps_list.append(p2)
            max_diff = max(
                max_diff,
                abs(mean - float(r["delta_mean"])),
                abs((mean - half) - float(r["t90_low"])),
                abs((mean + half) - float(r["t90_high"])),
                abs(p2 - float(r["p_signflip"])),
            )
        ph = holm(ps_list)
        for p_v, (_, r) in zip(ph, g.iterrows()):
            max_diff = max(max_diff, abs(float(p_v) - float(r["p_holm"])))

    n3 = pd.read_csv(os.path.join(HERE, "reading_N3_kernel_change.csv"))
    for _, r in n3[n3["model"] != "both"].iterrows():
        sub = K[(K["model"] == r["model"]) & (K["q"] == r["q"]) & (K["level"] == r["level"])]
        max_diff = max(max_diff, abs(float(sub["train_offdiag_mean"].mean()) - float(r["train_offdiag_mean"])))
        if pd.notna(r["affine_slope"]):
            max_diff = max(max_diff, abs(float(sub["affine_slope"].mean()) - float(r["affine_slope"])))

    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent PASS: tasks=60 contrasts={len(con)} max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
