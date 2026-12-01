#!/usr/bin/env python
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_public_b01_train_only directly from raw parts_b01/, parts_b01b_c12/, parts_b01b_c7m/.
"""
import ast
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
AHEAD_MARGIN = 0.002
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


def boot(d, seed=0):
    d = np.asarray(d, float)
    m = np.random.default_rng(seed).choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def signflip_mc(d, n_mc=200000, seed=0):
    d = np.asarray(d, float)
    n, obs = len(d), float(np.mean(d))
    if n == 0 or np.allclose(d, 0):
        return 1.0, 1.0
    rng = np.random.default_rng(seed)
    ge = le = tot = 0
    for _ in range(n_mc // 20000):
        null = (rng.choice([-1.0, 1.0], size=(20000, n)) * d[None, :]).mean(axis=1)
        ge += int((null >= obs - 1e-12).sum())
        le += int((null <= obs + 1e-12).sum())
        tot += 20000
    return (1 + ge) / (1 + tot), (1 + le) / (1 + tot)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def main():
    assert_zero_repo_imports()
    res_fs = sorted(glob.glob(os.path.join(HERE, "parts_b01", "res_*.csv")))
    geo_fs = sorted(glob.glob(os.path.join(HERE, "parts_b01", "geo_*.csv")))
    c12_fs = sorted(glob.glob(os.path.join(HERE, "parts_b01b_c12", "res_*.csv")))
    c7m_fs = sorted(glob.glob(os.path.join(HERE, "parts_b01b_c7m", "res_*.csv")))
    assert len(res_fs) == 1200 and len(geo_fs) == 1200, (len(res_fs), len(geo_fs))
    assert len(c12_fs) == 100 and len(c7m_fs) == 100, (len(c12_fs), len(c7m_fs))

    res = pd.concat([pd.read_csv(f) for f in res_fs], ignore_index=True)
    res["planted"] = res["planted"].astype(str)
    C = pd.read_csv(os.path.join(HERE, "b01_cells.csv"))
    C["planted"] = C["planted"].astype(str)

    max_diff = 0.0
    fam_idx = []
    pb_list, pw_list = [], []
    for idx, r in C.iterrows():
        g = res[(res["model"] == r["model"]) & (res["q"] == r["q"]) & (res["planted"] == r["planted"])]
        P = g.pivot_table(index="seed", columns="method", values="auc")
        d = (P[r["a"]] - P[r["b"]]).dropna().values
        assert len(d) == int(r["n_seeds"])
        lo, hi = boot(d)
        pb, pw = signflip_mc(d)
        ratio = float((g["n_test"] / g["ntrain"]).iloc[0])
        se = float(d.std(ddof=1) * np.sqrt(1 / len(d) + ratio))
        tcrit = float(stats.t.ppf(0.95, len(d) - 1))
        max_diff = max(
            max_diff,
            abs(float(d.mean()) - float(r["mean"])),
            abs(lo - float(r["lo90"])),
            abs(hi - float(r["hi90"])),
            abs(pb - float(r["p_better"])),
            abs(pw - float(r["p_worse"])),
            abs((float(d.mean()) - tcrit * se) - float(r["lo90_nb"])),
        )
        if r["planted"] == "none" and r["family"] == "classical":
            fam_idx.append(idx)
            pb_list.append(pb)
            pw_list.append(pw)

    hb, hw = holm(pb_list), holm(pw_list)
    n_ahead = 0
    for idx, b_v, w_v in zip(fam_idx, hb, hw):
        r = C.loc[idx]
        max_diff = max(max_diff, abs(float(b_v) - float(r["holm_better"])), abs(float(w_v) - float(r["holm_worse"])))
        if float(r["mean"]) > AHEAD_MARGIN and b_v < 0.05:
            n_ahead += 1

    # B01b check
    st = res[(res["model"] == "fmnist_coat_pullover") & (res["q"] == 64) & (res["planted"] == "none")].pivot_table(index="seed", columns="method", values="auc")
    P12 = pd.concat([pd.read_csv(f) for f in c12_fs], ignore_index=True).pivot_table(index="seed", columns="method", values="auc")
    P7m = pd.concat([pd.read_csv(f) for f in c7m_fs], ignore_index=True).pivot_table(index="seed", columns="method", values="auc")
    Cb = pd.read_csv(os.path.join(HERE, "b01b_cells.csv"))
    for _, r in Cb.iterrows():
        src = P12 if ("C12" in r["a"] or "C12" in r["b"]) else P7m
        s = src.index.intersection(st.index)
        va = st.loc[s, r["a"]] if r["a"].startswith("HB_") else src.loc[s, r["a"]]
        vb = src.loc[s, r["b"]]
        d = (va - vb).values
        max_diff = max(max_diff, abs(float(d.mean()) - float(r["mean"])))

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    assert dec["r1_n_ahead_to"] == n_ahead
    assert max_diff < TOL, f"max_diff={max_diff} >= {TOL}"
    print(f"recompute_independent PASS: b01=1200 b01b=200 ahead={n_ahead} max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
