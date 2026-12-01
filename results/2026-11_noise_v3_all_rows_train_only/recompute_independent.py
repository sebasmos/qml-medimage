#!/usr/bin/env python
"""
recompute_independent.py -- standalone AST-verified zero-repo-import recomputation of
results/2026-11_noise_v3_all_rows_train_only directly from raw parts/M_*.csv and parts/K_*.csv.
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
    return sorted(allowed)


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


def n1_label(mu, lo, hi, p_holm):
    if p_holm < ALPHA and mu <= -MARGIN:
        return "degraded"
    if p_holm < ALPHA and mu >= MARGIN:
        return "improved"
    if lo >= -MARGIN and hi <= MARGIN:
        return "unchanged within 0.02"
    return "not resolved"


def n2_label(mu, p_holm):
    if p_holm < ALPHA and mu > 0:
        return "ahead"
    if p_holm < ALPHA and mu < 0:
        return "behind"
    return "no detectable difference"


def main():
    imps = assert_zero_repo_imports()
    m_fs = sorted(glob.glob(os.path.join(HERE, "parts", "M_*.csv")))
    k_fs = sorted(glob.glob(os.path.join(HERE, "parts", "K_*.csv")))
    assert len(m_fs) == 20 and len(k_fs) == 20, (len(m_fs), len(k_fs))

    M = pd.concat([pd.read_csv(f) for f in m_fs], ignore_index=True)
    K = pd.concat([pd.read_csv(f) for f in k_fs], ignore_index=True)
    rep = M[M["level"] != "gate"].copy()
    rep["key"] = rep["arm"] + "|" + rep["level"] + "|" + rep["mode"] + "|" + rep["proj"]
    ps = rep.groupby(["model", "q", "seed", "arm", "level", "mode", "proj", "key"], as_index=False).agg(
        test_f1=("test_f1", "mean"), test_auc=("test_auc", "mean"),
    )

    con = pd.read_csv(os.path.join(HERE, "contrasts.csv"))
    assert len(con) == 52, len(con)
    max_diff = 0.0
    for _fam, g in con.groupby("family", sort=False):
        g = g.reset_index(drop=True)
        ps_list, stats_list = [], []
        for _, r in g.iterrows():
            a = ps[(ps["model"] == r["model"]) & (ps["q"] == r["q"]) & (ps["key"] == r["arm_key"])].set_index("seed")[r["metric"]].sort_index()
            b = ps[(ps["model"] == r["model"]) & (ps["q"] == r["q"]) & (ps["key"] == r["ref_key"])].set_index("seed")[r["metric"]].sort_index()
            assert len(a) == 10 and len(b) == 10
            d = (a - b).values
            mean = float(d.mean())
            sd = float(d.std(ddof=1))
            half = float(sps.t.ppf(0.95, len(d) - 1) * sd / np.sqrt(len(d)))
            p2 = signflip_two(a.values, b.values)
            ps_list.append(p2)
            stats_list.append((mean, mean - half, mean + half, p2))
        ph = holm(ps_list)
        for (mean, lo, hi, p2), padj, (_, r) in zip(stats_list, ph, g.iterrows()):
            lbl = n1_label(mean, lo, hi, float(padj)) if r["contrast"] == "q_minus_noiseless" else n2_label(mean, float(padj))
            assert lbl == str(r["reading"]), (r["family"], r["model"], lbl, r["reading"])
            max_diff = max(
                max_diff,
                abs(mean - float(r["delta_mean"])),
                abs(lo - float(r["t90_low"])),
                abs(hi - float(r["t90_high"])),
                abs(p2 - float(r["p_signflip"])),
                abs(float(padj) - float(r["p_holm"])),
            )

    n3 = pd.read_csv(os.path.join(HERE, "reading_N3_kernel_change.csv"))
    for _, r in n3[n3["model"] != "both"].iterrows():
        sub = K[(K["model"] == r["model"]) & (K["q"] == r["q"]) & (K["level"] == r["level"])]
        max_diff = max(max_diff, abs(float(sub["train_offdiag_mean"].mean()) - float(r["train_offdiag_mean"])))
        if pd.notna(r["affine_slope"]):
            max_diff = max(max_diff, abs(float(sub["affine_slope"].mean()) - float(r["affine_slope"])))

    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent=PASS imports={imps} units=20 contrasts={len(con)} max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
