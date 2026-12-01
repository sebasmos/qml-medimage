#!/usr/bin/env python
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_method_equivalence_x4_train_only directly from raw parts/*_contrasts.csv.
"""
import ast
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
MARGINS = [0.01, 0.02, 0.03, 0.05]
ALPHA = 0.05
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    allowed = {"ast", "glob", "json", "os", "numpy", "pandas", "scipy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, f"Disallowed from-import: {node.module}"


def tost_t(d, dl):
    d = np.asarray(d, float)
    n, m, sd = len(d), float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(m) < dl else 1.0
    return float(max(stats.t.sf((m + dl) / se, n - 1), stats.t.cdf((m - dl) / se, n - 1)))


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    assert_zero_repo_imports()
    fs = sorted(glob.glob(os.path.join(HERE, "parts", "*_contrasts.csv")))
    assert len(fs) == 6, f"Expected 6 set contrast files in parts/, got {len(fs)}"
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)

    P = pd.read_csv(os.path.join(HERE, "paper_rows_x4.csv"))
    assert len(P) == 11
    max_diff = 0.0
    p_tost_by_m = {dl: [] for dl in MARGINS}

    for _, r in P.iterrows():
        sub = raw[(raw["set"] == r["set"]) & (raw["comparison"] == r["comparison"])].copy()
        sub = sub[sub["subsets"].str.split(";").apply(lambda xs: r["subset"] in xs)]
        piv = sub.pivot(index="cell", columns="seed", values="diff")
        ds = piv.mean(axis=0).values
        assert len(piv) == int(r["n_cells"]) and len(ds) == int(r["n_seeds"])
        max_diff = max(max_diff, abs(float(ds.mean()) - float(r["mean_diff"])), abs(float(ds.std(ddof=1)) - float(r["sd_seed"])))
        for dl in MARGINS:
            pt = tost_t(ds, dl)
            p_tost_by_m[dl].append(pt)
            max_diff = max(max_diff, abs(pt - float(r[f"p_set_tost_{dl}"])))

    for dl in MARGINS:
        ph = holm(p_tost_by_m[dl])
        for i, v in enumerate(ph):
            max_diff = max(max_diff, abs(float(v) - float(P.loc[i, f"p_set_holm_{dl}"])))
            ci_ok = bool(float(P.loc[i, "ci90_lo"]) > -dl and float(P.loc[i, "ci90_hi"]) < dl)
            tie = bool(ci_ok and v < ALPHA)
            assert tie == bool(P.loc[i, f"tie_rule4_{dl}"]), (i, dl, tie)

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    for dl in MARGINS:
        assert int(P[f"tie_rule4_{dl}"].sum()) == int(dec["tie_counts_s20_to"][str(dl)])

    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent PASS: sets=6 paper_rows=11 max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
