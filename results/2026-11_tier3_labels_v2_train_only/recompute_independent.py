#!/usr/bin/env python
"""
Standalone AST-verified zero-repo-import recomputation from raw parts/ for
results/2026-11_tier3_labels_v2_train_only (GAP-2a, Rule 10).
"""
import ast
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

FORBIDDEN = {"qml_exact", "qve", "results", "scripts"}


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read(), filename=__file__)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    bad = mods & FORBIDDEN
    if bad:
        raise RuntimeError(f"Forbidden repo imports found: {bad}")
    return sorted(mods)


def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    run = 0.0
    for r, idx in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[idx]))
        adj[idx] = run
    return adj


def signflip_two(d):
    n = len(d)
    obs = float(d.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    return float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def verdict(p_adj, delta):
    if p_adj < 0.05 and delta > 0:
        return "ahead"
    if p_adj < 0.05 and delta < 0:
        return "behind"
    return "no difference detected"


def main():
    imports_used = assert_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    t_dir = os.path.join(repo, "results", "2026-11_tier3_labels_v2")

    files = sorted(glob.glob(os.path.join(here, "parts", "*_q*_*.csv")))
    res_f = [p for p in files if not p.endswith("_complexity.csv")]
    cpx_f = [p for p in files if p.endswith("_complexity.csv")]
    assert len(res_f) == 30 and len(cpx_f) == 30

    raw = pd.concat([pd.read_csv(p) for p in res_f], ignore_index=True)
    all_s = pd.read_csv(os.path.join(here, "labels_all.csv"))
    assert len(raw) == 900 and len(all_s) == 900
    m_all = raw.merge(all_s, on=["model", "q", "label", "seed", "method"], suffixes=("_p", "_s"))
    max_all = max(
        float((m_all[f"{c}_p"] - m_all[f"{c}_s"]).abs().max())
        for c in ["test_f1", "test_accuracy", "test_auc_decision"]
    )
    assert max_all < 1e-12, max_all

    # Level 1 (60 rows)
    comp_s = pd.read_csv(os.path.join(here, "labels_comparison.csv"))
    w = raw.pivot_table(index=["model", "q", "label", "seed"], columns="method", values="test_f1")
    l1_rows = []
    for (m, q, lbl), g in w.groupby(["model", "q", "label"]):
        for b in ["linear_bal", "rbf_bal"]:
            d = (g["qsvm_bal"] - g[b]).sort_index().to_numpy(float)
            l1_rows.append({"model": m, "q": q, "label": lbl, "baseline": b, "delta": float(d.mean()), "p2": signflip_two(d)})
    l1 = pd.DataFrame(l1_rows)
    l1["p_holm30"] = np.nan
    for b in ["linear_bal", "rbf_bal"]:
        mask = l1.baseline == b
        l1.loc[mask, "p_holm30"] = holm(l1.loc[mask, "p2"].to_numpy())
    l1["verdict"] = [verdict(p, d) for p, d in zip(l1.p_holm30, l1.delta)]
    ml1 = l1.merge(comp_s, on=["model", "q", "label", "baseline"])
    max_l1 = max(
        float((ml1["delta"] - ml1["delta_f1_mean"]).abs().max()),
        float((ml1["p2"] - ml1["p_signflip_two_sided"]).abs().max()),
        float((ml1["p_holm30"] - ml1["p_holm_cells30"]).abs().max()),
    )
    assert max_l1 < 1e-12 and (ml1["verdict"] == ml1["verdict_cell_holm30"]).all()

    # Level 2 (20 rows)
    pool_s = pd.read_csv(os.path.join(here, "labels_pooled_over_q.csv"))
    w2 = raw.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_f1")
    l2_rows = []
    for (m, lbl), g in w2.groupby(["model", "label"]):
        for b in ["linear_bal", "rbf_bal"]:
            d = (g["qsvm_bal"] - g[b]).groupby("seed").mean().sort_index().to_numpy(float)
            l2_rows.append({"model": m, "label": lbl, "baseline": b, "delta": float(d.mean()), "p2": signflip_two(d)})
    l2 = pd.DataFrame(l2_rows)
    l2["p_holm20"] = holm(l2["p2"].to_numpy())
    l2["verdict"] = [verdict(p, d) for p, d in zip(l2.p_holm20, l2.delta)]
    ml2 = l2.merge(pool_s, on=["model", "label", "baseline"])
    max_l2 = max(
        float((ml2["delta"] - ml2["delta_f1_mean"]).abs().max()),
        float((ml2["p2"] - ml2["p_signflip_two_sided"]).abs().max()),
        float((ml2["p_holm20"] - ml2["p_holm_20"]).abs().max()),
    )
    assert max_l2 < 1e-12 and (ml2["verdict"] == ml2["verdict_holm20"]).all()

    # Variant comparison vs T
    t_all = pd.read_csv(os.path.join(t_dir, "labels_all.csv"))
    wt = t_all.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_f1")
    vc_s = pd.read_csv(os.path.join(here, "variant_comparison.csv"))
    max_vc = 0.0
    for r in vc_s.itertuples():
        dto = (w2.loc[(r.model, r.label), "qsvm_bal"] - w2.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        dt = (wt.loc[(r.model, r.label), "qsvm_bal"] - wt.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        dd = (dto - dt).to_numpy(float)
        max_vc = max(
            max_vc,
            abs(float(dto.mean()) - r.delta_f1_to),
            abs(float(dt.mean()) - r.delta_f1_t),
            abs(float(dd.mean()) - r.diff_mean),
            abs(float(dd.min()) - r.diff_seed_min),
            abs(float(dd.max()) - r.diff_seed_max),
        )
    assert max_vc < 1e-12, max_vc
    print(f"recompute_independent=PASS imports={imports_used} max_all={max_all:.2e} max_l1={max_l1:.2e} max_l2={max_l2:.2e} max_vc={max_vc:.2e}")


if __name__ == "__main__":
    main()
