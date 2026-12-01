#!/usr/bin/env python
"""
Standalone AST-verified zero-repo-import recomputation from raw parts/ for
results/2026-11_method_chexpert_labels_train_only (GAP-2b, Rule 10).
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
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        adj[idx] = run
    return adj


def paired_one_and_boot(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    obs = float(d.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p_one = float(np.mean(null >= obs - 1e-12))
    p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    rng = np.random.RandomState(42)
    boot = np.array([np.mean(a[idx] - b[idx]) for idx in (rng.randint(0, n, size=n) for _ in range(10000))])
    p_boot = float(np.mean(boot <= 0))
    return obs, p_one, p_two, p_boot


def main():
    imports_used = assert_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    labels = json.load(open(os.path.join(here, "testable.json"), encoding="utf-8"))["testable"]

    res_f = sorted(f for f in glob.glob(os.path.join(here, "parts", "*_q*.csv"))
                   if not os.path.basename(f).startswith(("geo_", "null_")))
    null_f = sorted(glob.glob(os.path.join(here, "parts_null", "null_*_q*.csv")))
    s1_f = sorted(glob.glob(os.path.join(here, "parts_s1", "*", "main_*_q8_s*.csv")))
    assert len(res_f) == 54 and len(null_f) == 54 and len(s1_f) >= 45

    raw = pd.concat([pd.read_csv(f) for f in res_f], ignore_index=True)
    all_s = pd.read_csv(os.path.join(here, "all_results.csv"))
    assert len(raw) == 2700 and len(all_s) == 2700
    m_all = raw.merge(all_s, on=["model", "q", "label", "seed", "classifier"], suffixes=("_p", "_s"))
    max_all = max(
        float((m_all[f"{c}_p"] - m_all[f"{c}_s"]).abs().max())
        for c in ["test_f1", "test_auc", "test_accuracy"]
    )
    assert max_all < 1e-12, max_all

    # Recompute comparison.csv (324 rows)
    comp_s = pd.read_csv(os.path.join(here, "comparison.csv"))
    recs = []
    for (model, q), g in raw.groupby(["model", "q"]):
        piv = g.pivot_table(index=["label", "seed"], columns="classifier", values="test_f1")
        for qa in ["qsvm_bal", "qsvm_bal_b0.25"]:
            for ba in ["svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"]:
                sub = []
                for lbl in labels:
                    pa, pb = piv.loc[lbl][qa].to_numpy(), piv.loc[lbl][ba].to_numpy()
                    obs, p1, p2, pb_val = paired_one_and_boot(pa, pb)
                    sub.append({"model": model, "q": q, "label": lbl, "qsvm": qa, "baseline": ba,
                                "delta": obs, "p1": p1, "p2": p2, "p_boot": pb_val})
                df_sub = pd.DataFrame(sub)
                df_sub["p_sf_holm_p"] = holm(df_sub["p1"])
                df_sub["p_boot_holm_p"] = holm(df_sub["p_boot"])
                df_sub["sig_p"] = ((df_sub["p_sf_holm_p"] < 0.05) & (df_sub["p_boot_holm_p"] < 0.05) & (df_sub["delta"] > 0)).astype(int)
                recs += df_sub.to_dict("records")
    comp_p = pd.DataFrame(recs)
    mc = comp_p.merge(comp_s, on=["model", "q", "label", "qsvm", "baseline"])
    max_comp = max(
        float((mc["delta"] - mc["delta_mean"]).abs().max()),
        float((mc["p_sf_holm_p"] - mc["p_sf_holm"]).abs().max()),
        float((mc["p_boot_holm_p"] - mc["p_boot_holm"]).abs().max()),
    )
    assert max_comp < 1e-12 and (mc["sig_p"] == mc["sig"]).all()

    # Main table (6 finding labels)
    mt_s = pd.read_csv(os.path.join(here, "variant_comparison_main_table.csv"))
    pf1 = raw.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_f1")
    pauc = raw.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_auc")
    max_mt = 0.0
    for r in mt_s.itertuples():
        f = pf1.loc[r.label]
        a = pauc.loc[r.label]
        max_mt = max(
            max_mt,
            abs(float(f["svm_rbf_cv"].mean()) - r.rbf_cv_f1_to),
            abs(float(f["qsvm_bal"].mean()) - r.qsvm_bal_f1_to),
            abs(float((f["qsvm_bal"] - f["svm_rbf_cv"]).mean()) - r.delta_f1_to),
            abs(float((a["qsvm_bal"] - a["svm_rbf_cv"]).mean()) - r.delta_auc_to),
        )
    assert max_mt < 1e-12, max_mt
    print(f"recompute_independent=PASS imports={imports_used} max_all={max_all:.2e} max_comp={max_comp:.2e} max_mt={max_mt:.2e}")


if __name__ == "__main__":
    main()
