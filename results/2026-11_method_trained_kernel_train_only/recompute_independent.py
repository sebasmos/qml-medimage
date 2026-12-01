#!/usr/bin/env python
"""
recompute_independent.py -- Standalone zero-repo-import recomputation from raw parts/ for GAP-10g
(results/2026-11_method_trained_kernel_train_only).
Uses ONLY Python stdlib + numpy + pandas. Verifies AST imports and <= 1e-12 numerical agreement.
"""
import ast
import glob
import itertools
import json
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ALLOWED_IMPORTS = {"ast", "glob", "itertools", "json", "os", "sys", "numpy", "pandas"}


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


def paired_summary_indep(a, b, n_iters=10000, seed=42):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    d = a - b
    wins, ties, losses = int((a > b).sum()), int((a == b).sum()), int((a < b).sum())
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_iters, n))
    boot = (a[idx] - b[idx]).mean(axis=1)
    obs = float(np.mean(d))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p_one = float(np.mean(null >= obs - 1e-12))
    p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "delta_mean": obs,
        "delta_std": float(np.std(d, ddof=1)),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": p_one,
        "p_signflip_two_sided": p_two,
    }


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


def load_parts_indep(pdir, variant):
    fs = sorted(glob.glob(os.path.join(pdir, f"{variant}_*_q*_s*.csv")))
    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs], ignore_index=True)
    df = df[df.variant == variant].reset_index(drop=True)
    for c in df.columns:
        if c not in ("variant", "model", "positive_class", "source_file", "prep", "slurm_node"):
            df[c] = pd.to_numeric(df[c])
    return df


def main():
    used = verify_ast_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    parts = os.path.join(here, "parts")

    main_df = load_parts_indep(parts, "main")
    null_df = load_parts_indep(parts, "null")
    l2_df = load_parts_indep(parts, "main_l2")
    assert len(main_df) == 80 and len(null_df) == 60 and len(l2_df) == 40

    rows = []
    for r in main_df.itertuples():
        for nm, pre in [("qsvm_trained", "trained"), ("qsvm_untrained_b1_mine", "untrained")]:
            rows.append({
                "model": r.model, "q": r.q, "seed": r.seed, "classifier": nm,
                "test_f1": getattr(r, f"{pre}_test_f1"), "test_accuracy": getattr(r, f"{pre}_test_accuracy"),
                "test_auc": getattr(r, f"{pre}_auc_decision"), "collapse": getattr(r, f"{pre}_collapse"),
                "train_f1": getattr(r, f"{pre}_train_f1"), "n_sv": getattr(r, f"{pre}_n_sv"),
            })
    allr = pd.DataFrame(rows)
    base = pd.read_csv(os.path.join(here, "baselines_to.csv"))
    base = base[base.model.isin(["medsiglip-v2", "rad-dino"]) & base.q.isin([4, 8, 11, 16]) & base.classifier.isin(["qsvm_bal", "qsvm_bal_b0.25", "svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"])]
    b = base[["model", "q", "seed", "classifier", "test_f1", "test_accuracy", "test_auc", "collapse", "train_f1", "n_sv"]].merge(main_df[["model", "q", "seed"]], on=["model", "q", "seed"])
    allr = pd.concat([allr, b], ignore_index=True).sort_values(["model", "q", "seed", "classifier"])

    refs = ["qsvm_untrained_b1_mine", "qsvm_bal_b0.25", "svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"]
    comp = []
    for (m, q), g in allr.groupby(["model", "q"]):
        piv = g.pivot(index="seed", columns="classifier", values="test_f1")
        pivauc = g.pivot(index="seed", columns="classifier", values="test_auc")
        pivacc = g.pivot(index="seed", columns="classifier", values="test_accuracy")
        for rf in refs:
            a_, b_ = piv["qsvm_trained"].to_numpy(), piv[rf].to_numpy()
            s = paired_summary_indep(a_, b_)
            comp.append({
                "model": m, "q": q, "reference": rf, "n_seeds": len(a_),
                "trained_f1": a_.mean(), "trained_sd": a_.std(ddof=1),
                "ref_f1": b_.mean(), "ref_sd": b_.std(ddof=1),
                "delta_auc": float((pivauc["qsvm_trained"] - pivauc[rf]).mean()),
                "delta_acc": float((pivacc["qsvm_trained"] - pivacc[rf]).mean()),
                **s,
            })
    comp = pd.DataFrame(comp)

    d_all = max_table_diff(allr, pd.read_csv(os.path.join(here, "all_results.csv")), ["model", "q", "seed", "classifier"])
    d_comp = max_table_diff(comp, pd.read_csv(os.path.join(here, "comparison.csv")), ["model", "q", "reference"])
    d_null = max_table_diff(null_df, pd.read_csv(os.path.join(here, "null_shuffled_labels.csv"), keep_default_na=False), ["model", "q", "seed"])
    d_l2 = max_table_diff(l2_df, pd.read_csv(os.path.join(here, "ablation_layer2.csv"), keep_default_na=False), ["model", "q", "seed"])
    max_diff = max(d_all, d_comp, d_null, d_l2)
    assert max_diff <= 1e-12, f"Tolerance exceeded: {max_diff}"
    print(f"PASS recompute_independent.py (GAP-10g): imports={used} max_diff={max_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
