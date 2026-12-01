#!/usr/bin/env python
"""
Standalone AST-verified zero-repo-import recomputation from raw parts/ for
results/2026-11_method_chexpert_insurance_train_only (GAP-3, Rule 10).
"""
import ast
import glob
import itertools
import json
import os
import sys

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


def signflip(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = float(d.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p1 = float(np.mean(null >= obs - 1e-12))
    p2 = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return obs, float(d.std(ddof=1)), p1, p2


def main():
    imports_used = assert_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    t_dir = os.path.join(repo, "results", "2026-11_method_chexpert_insurance")

    res_files = sorted(f for f in glob.glob(os.path.join(here, "parts", "*_q*.csv"))
                       if not os.path.basename(f).startswith("geom_"))
    geo_files = sorted(glob.glob(os.path.join(here, "parts", "geom_*.csv")))
    assert len(res_files) == 16 and len(geo_files) == 16

    raw = pd.concat([pd.read_csv(f) for f in res_files], ignore_index=True)
    all_s = pd.read_csv(os.path.join(here, "all_results.csv"))
    assert len(raw) == 1440 and len(all_s) == 1440
    m_all = raw.merge(all_s, on=["model", "q", "seed", "classifier"], suffixes=("_p", "_s"))
    assert len(m_all) == 1440
    max_all_diff = max(
        float((m_all[f"{c}_p"] - m_all[f"{c}_s"]).abs().max())
        for c in ["test_f1", "test_f1_neg", "test_precision", "test_recall", "test_accuracy", "test_auc", "train_f1"]
    )
    assert max_all_diff < 1e-12, max_all_diff

    cell_s = pd.read_csv(os.path.join(here, "cell_means.csv"))
    cell_p = raw.groupby(["model", "q", "classifier"]).agg(
        f1=("test_f1", "mean"),
        f1_sd=("test_f1", lambda s: s.std(ddof=1)),
        auc=("test_auc", "mean"),
        acc=("test_accuracy", "mean"),
    ).reset_index()
    mc = cell_p.merge(cell_s, on=["model", "q", "classifier"], suffixes=("_p", "_s"))
    max_cell_diff = max(float((mc[f"{c}_p"] - mc[f"{c}_s"]).abs().max()) for c in ["f1", "f1_sd", "auc", "acc"])
    assert max_cell_diff < 1e-12, max_cell_diff

    geo_raw = pd.concat([pd.read_csv(f) for f in geo_files], ignore_index=True).drop(
        columns=["prep", "prod_node"], errors="ignore"
    )
    gm_p = geo_raw.drop(columns=["seed"]).groupby(["model", "q"]).agg(["mean", "std"])
    gm_p.columns = ["_".join(c) for c in gm_p.columns]
    gm_p = gm_p.reset_index()
    gm_s = pd.read_csv(os.path.join(here, "geometry.csv"))
    mg = gm_p.merge(gm_s, on=["model", "q"], suffixes=("_p", "_s"))
    max_geo_diff = max(
        float((mg[f"{c}_p"] - mg[f"{c}_s"]).abs().max())
        for c in [col for col in gm_s.columns if col not in ("model", "q")]
    )
    assert max_geo_diff < 1e-12, max_geo_diff

    comp_s = pd.read_csv(os.path.join(here, "comparison.csv"))
    max_comp_diff = 0.0
    for r in comp_s.itertuples():
        if r.model == "ALL":
            pv = raw.pivot_table(index=["model", "q", "seed"], columns="classifier", values=r.metric).groupby("seed").mean()
        else:
            pv = raw[(raw.model == r.model) & (raw.q == r.q)].pivot(index="seed", columns="classifier", values=r.metric)
        obs, sd, p1, p2 = signflip(pv[r.qsvm].to_numpy(), pv[r.baseline].to_numpy())
        max_comp_diff = max(
            max_comp_diff,
            abs(obs - r.delta_mean),
            abs(sd - r.delta_std),
            abs(p1 - r.p_signflip_one_sided),
            abs(p2 - r.p_signflip_two_sided),
        )
    assert max_comp_diff < 1e-12, max_comp_diff

    t_all = pd.read_csv(os.path.join(t_dir, "all_results.csv"))
    vc_s = pd.read_csv(os.path.join(here, "variant_comparison.csv"))
    max_vc_diff = 0.0
    for r in vc_s.itertuples():
        p_to = raw.pivot_table(index=["model", "q", "seed"], columns="classifier", values=r.metric)
        p_t = t_all.pivot_table(index=["model", "q", "seed"], columns="classifier", values=r.metric)
        if r.model == "ALL":
            dto = (p_to[r.qsvm] - p_to[r.baseline]).groupby("seed").mean()
            dt = (p_t[r.qsvm] - p_t[r.baseline]).groupby("seed").mean()
        else:
            dto = p_to.loc[(r.model, r.q), r.qsvm] - p_to.loc[(r.model, r.q), r.baseline]
            dt = p_t.loc[(r.model, r.q), r.qsvm] - p_t.loc[(r.model, r.q), r.baseline]
        dd = (dto - dt).to_numpy(float)
        max_vc_diff = max(
            max_vc_diff,
            abs(float(dto.mean()) - r.delta_to),
            abs(float(dt.mean()) - r.delta_t),
            abs(float(dd.mean()) - r.diff_mean),
            abs(float(dd.min()) - r.diff_seed_min),
            abs(float(dd.max()) - r.diff_seed_max),
        )
    assert max_vc_diff < 1e-12, max_vc_diff

    dec = json.load(open(os.path.join(here, "decision.json"), encoding="utf-8"))
    assert dec["folder_verdict"] == "SAME"
    print(
        f"recompute_independent=PASS imports={imports_used} "
        f"max_all={max_all_diff:.2e} max_cell={max_cell_diff:.2e} "
        f"max_geo={max_geo_diff:.2e} max_comp={max_comp_diff:.2e} max_vc={max_vc_diff:.2e}"
    )


if __name__ == "__main__":
    main()
