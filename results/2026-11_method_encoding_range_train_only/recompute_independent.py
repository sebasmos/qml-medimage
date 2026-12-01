#!/usr/bin/env python
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_method_encoding_range_train_only directly from raw parts/*.csv.
"""
import ast
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7"]
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    allowed = {"ast", "glob", "itertools", "json", "os", "numpy", "pandas"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, f"Disallowed from-import: {node.module}"


def signflip(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    null = signs @ d / len(d)
    obs = float(d.mean())
    return float(np.mean(null >= obs - 1e-12)), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.where(~np.isnan(ps))[0]
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j])
        out[j] = min(1.0, run)
    return out


def main():
    assert_zero_repo_imports()
    files = sorted(glob.glob(os.path.join(HERE, "parts", "*.csv")))
    assert len(files) == 120, f"Expected 120 part CSVs, got {len(files)}"
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    Q = df[df["kind"] == "qsvm"].copy()
    B = df[df["kind"] != "qsvm"]
    lin = B[B["kind"] == "svm_linear_bal"][["dataset", "model", "q", "seed", "cl_key", "test_f1"]].rename(columns={"test_f1": "lin_own"})
    rbf = B[B["kind"] == "svm_rbf_bal"][["dataset", "model", "q", "seed", "cl_key", "test_f1"]].rename(columns={"test_f1": "rbf_own"})
    Q = Q.merge(lin, on=["dataset", "model", "q", "seed", "cl_key"]).merge(rbf, on=["dataset", "model", "q", "seed", "cl_key"])
    e0_lin = B[(B["kind"] == "svm_linear_bal") & (B["cl_key"] == "E0")][["dataset", "model", "q", "seed", "test_f1"]].rename(columns={"test_f1": "lin_e0"})
    e0_rbf = B[(B["kind"] == "svm_rbf_bal") & (B["cl_key"] == "E0")][["dataset", "model", "q", "seed", "test_f1"]].rename(columns={"test_f1": "rbf_e0"})
    Q = Q.merge(e0_lin, on=["dataset", "model", "q", "seed"]).merge(e0_rbf, on=["dataset", "model", "q", "seed"])

    num = ["test_f1", "test_auc", "lin_own", "rbf_own", "lin_e0", "rbf_e0"]
    fam = Q.groupby(["dataset", "model", "q", "seed", "family"])[num].mean().reset_index()
    pooled = fam.groupby(["dataset", "model", "seed", "family"])[num].mean().reset_index()
    pooled["q"] = "pooled"
    fam["q"] = fam["q"].astype(str)
    fam = pd.concat([fam, pooled], ignore_index=True)

    C = pd.read_csv(os.path.join(HERE, "comparison.csv"))
    CF = C[(C["level"] == "family") & (C["family"].isin(FAMS))].copy()
    CF["q"] = CF["q"].astype(str)
    CF = CF.set_index(["dataset", "model", "q", "family"])
    assert len(CF) == 128

    max_diff = 0.0
    n_edge_own = 0
    n_edge_best = 0
    for (ds, md, q), g in fam.groupby(["dataset", "model", "q"]):
        piv = lambda col, f: g[g["family"] == f].sort_values("seed")[col].values
        base = piv("test_f1", "E0")
        p2_map, p1_lin, p1_rbf, p1_best = {}, {}, {}, {}
        d_e0, d_lin, d_rbf, d_best = {}, {}, {}, {}
        for f in FAMS:
            a = piv("test_f1", f)
            lo_own, rb_own, lo_e0, rb_e0 = piv("lin_own", f), piv("rbf_own", f), piv("lin_e0", f), piv("rbf_e0", f)
            best = np.max(np.vstack([lo_own, rb_own, lo_e0, rb_e0]), axis=0)
            d_e0[f] = float((a - base).mean())
            p2_map[f] = signflip(a - base)[1] if f != "E0" else np.nan
            d_lin[f], p1_lin[f] = float((a - lo_own).mean()), signflip(a - lo_own)[0]
            d_rbf[f], p1_rbf[f] = float((a - rb_own).mean()), signflip(a - rb_own)[0]
            d_best[f], p1_best[f] = float((a - best).mean()), signflip(a - best)[0]
            r = CF.loc[(ds, md, str(q), f)]
            max_diff = max(max_diff, abs(float(a.mean()) - float(r["f1_mean"])), abs(d_e0[f] - float(r["d_vs_E0"])),
                           abs(d_lin[f] - float(r["d_lin_own"])), abs(d_rbf[f] - float(r["d_rbf_own"])))
        nr = [f for f in FAMS if f != "E0"]
        h_e0 = dict(zip(nr, holm([p2_map[f] for f in nr])))
        h_lin = dict(zip(FAMS, holm([p1_lin[f] for f in FAMS])))
        h_rbf = dict(zip(FAMS, holm([p1_rbf[f] for f in FAMS])))
        h_best = dict(zip(FAMS, holm([p1_best[f] for f in FAMS])))
        for f in FAMS:
            r = CF.loc[(ds, md, str(q), f)]
            if f != "E0":
                max_diff = max(max_diff, abs(h_e0[f] - float(r["holm_vs_E0"])))
            max_diff = max(max_diff, abs(h_lin[f] - float(r["holm_lin_own"])), abs(h_rbf[f] - float(r["holm_rbf_own"])), abs(h_best[f] - float(r["holm_best"])))
            eo = bool(max(h_lin[f], h_rbf[f]) < 0.05 and d_lin[f] > 0 and d_rbf[f] > 0)
            eb = bool(h_best[f] < 0.05 and d_best[f] > 0)
            assert eo == bool(r["edge_own_both"]) and eb == bool(r["edge_best"])
            n_edge_own += int(eo)
            n_edge_best += int(eb)

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    assert dec["edge_own_both_to"] == n_edge_own and dec["edge_best_to"] == n_edge_best
    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent PASS: n_parts=120 family_cells=128 edge_own={n_edge_own} max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
