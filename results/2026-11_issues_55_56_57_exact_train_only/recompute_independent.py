#!/usr/bin/env python
"""
recompute_independent.py -- Standalone zero-repo-import recomputation from raw parts/ for GAP-10e
(results/2026-11_issues_55_56_57_exact_train_only).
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
MODELS = ["medsiglip-448-v2", "rad-dino"]
QS = [4, 8, 11, 16]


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


def holm(p):
    p = np.asarray(p, dtype=float)
    adj = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def summarize(a, b, n_iters=10000, seed=42):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    d = a - b
    wins, ties, losses = int((a > b).sum()), int((a == b).sum()), int((a < b).sum())
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_iters, n))
    boot = (a[idx] - b[idx]).mean(axis=1)
    obs = float(np.mean(d))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    return {
        "n": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "delta_mean": obs,
        "delta_std": float(np.std(d, ddof=1)),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": float(np.mean(null >= obs - 1e-12)),
        "p_signflip_two_sided": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
    }


def classify(mean, p_holm, lo, hi):
    if p_holm < 0.05:
        return "ahead" if mean > 0 else "behind"
    if lo >= -0.02 and hi <= 0.02:
        return "tie"
    return "not separated"


def contrast_rows(W, contrasts, issue, variant, metric):
    out = []
    for name, fa, fb in contrasts:
        cells = []
        for model in MODELS:
            Wm = W.xs(model, level="model")
            d = pd.DataFrame({"a": fa(Wm), "b": fb(Wm)}).dropna()
            for q in QS:
                dq = d.xs(q, level="q")
                cells.append({"issue": issue, "variant": variant, "metric": metric, "contrast": name, "model": model, "cell": f"q{q}", **summarize(dq["a"].values, dq["b"].values)})
            cnt = d.groupby(level="seed").size()
            full = cnt[cnt == cnt.max()].index
            dm = d[d.index.get_level_values("seed").isin(full)].groupby(level="seed").mean()
            cells.append({"issue": issue, "variant": variant, "metric": metric, "contrast": name, "model": model, "cell": "all q", **summarize(dm["a"].values, dm["b"].values)})
        df = pd.DataFrame(cells)
        df["p_holm"] = np.nan
        for mask in (df.cell != "all q", df.cell == "all q"):
            df.loc[mask, "p_holm"] = holm(df.loc[mask, "p_signflip_two_sided"].values)
        df["verdict"] = [classify(r.delta_mean, r.p_holm, r.ci_low_95, r.ci_high_95) for r in df.itertuples()]
        out.append(df)
    return pd.concat(out, ignore_index=True)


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


def main():
    used = verify_ast_zero_repo_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    parts = os.path.join(here, "parts")
    col = lambda name: (lambda w: w[name])

    # Issue 55
    p55 = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(parts, "i55", "*.json")))]
    r55 = pd.DataFrame([r for p in p55 for r in p["rows"]])
    cs55 = [
        ("mkl3 minus mkl2 (classical only)", col("mkl3"), col("mkl2")),
        ("mkl3 minus rbf", col("mkl3"), col("rbf")),
        ("mkl3 minus q", col("mkl3"), col("q")),
        ("mkl3 minus lin", col("mkl3"), col("lin")),
        ("mkl3 minus svm_rbf_cv (bar)", col("mkl3"), col("svm_rbf_cv")),
        ("mkl3 minus svm_linear_bal (bar)", col("mkl3"), col("svm_linear_bal")),
        ("q minus rbf", col("q"), col("rbf")),
        ("mkl2 minus rbf", col("mkl2"), col("rbf")),
        ("q minus svm_rbf_cv (bar) (post hoc)", col("q"), col("svm_rbf_cv")),
        ("q minus svm_linear_bal (bar) (post hoc)", col("q"), col("svm_linear_bal")),
        ("mkl2 minus svm_rbf_cv (bar) (post hoc)", col("mkl2"), col("svm_rbf_cv")),
        ("mkl2 minus lin (post hoc)", col("mkl2"), col("lin")),
    ]
    c55 = pd.concat([contrast_rows(r55[r55.beta == beta].pivot(index=["model", "q", "seed"], columns="method", values=m), cs55, 55, f"beta {beta:g}", m) for beta in (1.0, 0.25) for m in ("f1", "auc", "acc")], ignore_index=True)

    # Issue 56
    p56 = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(parts, "i56", "*.json")))]
    r56 = pd.DataFrame([r for p in p56 for r in p["rows"]])
    r56["label"] = r56.method + "@" + r56.projection
    c56_list = []
    for m in ("f1", "auc", "acc"):
        W = r56.pivot(index=["model", "q", "seed"], columns="label", values=m)
        for p in ("pca", "pls", "lda", "pls_perm"):
            cs = [
                ("q minus rbf, same features", col("q@" + p), col("rbf@" + p)),
                ("q minus lin, same features", col("q@" + p), col("lin@" + p)),
                ("q minus nested CV-tuned rbf, same features", col("q@" + p), col("rbf_cvn@" + p)),
                ("q minus svm_rbf_cv on PCA (bar)", col("q@" + p), col("svm_rbf_cv@pca")),
                ("q minus svm_linear_bal on PCA (bar)", col("q@" + p), col("svm_linear_bal@pca")),
                ("nested CV-tuned rbf minus svm_rbf_cv on PCA (bar)", col("rbf_cvn@" + p), col("svm_rbf_cv@pca")),
            ]
            if p != "pca":
                cs += [
                    ("q: projection minus PCA", col("q@" + p), col("q@pca")),
                    ("rbf: projection minus PCA", col("rbf@" + p), col("rbf@pca")),
                    ("lin: projection minus PCA", col("lin@" + p), col("lin@pca")),
                    ("change of q minus change of rbf", lambda w, p=p: w["q@" + p] - w["q@pca"], lambda w, p=p: w["rbf@" + p] - w["rbf@pca"]),
                    ("change of q minus change of lin", lambda w, p=p: w["q@" + p] - w["q@pca"], lambda w, p=p: w["lin@" + p] - w["lin@pca"]),
                ]
            c56_list.append(contrast_rows(W, cs, 56, p, m))
    c56 = pd.concat(c56_list, ignore_index=True)

    # Issue 57
    p57 = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(parts, "i57", "*.json")))]
    r57 = pd.DataFrame([r for p in p57 for r in p["rows"]])
    c57_list = []
    for m in ("f1", "auc", "acc"):
        W = r57.pivot(index=["model", "q", "seed"], columns="method", values=m)
        for rule in ("cv", "kta"):
            a = "q_ard_" + rule
            cs = [
                ("q per-feature minus balanced rbf", col(a), col("rbf")),
                ("q per-feature minus q global, same rule", col(a), col("q_g_" + rule)),
                ("q per-feature minus q beta 1", col(a), col("q_b1")),
                ("q per-feature minus rbf per-feature, same rule", col(a), col("rbf_ard_" + rule)),
                ("rbf per-feature minus balanced rbf", col("rbf_ard_" + rule), col("rbf")),
                ("q per-feature minus svm_rbf_cv (bar)", col(a), col("svm_rbf_cv")),
                ("q per-feature minus svm_linear_bal (bar)", col(a), col("svm_linear_bal")),
                ("q global minus balanced rbf", col("q_g_" + rule), col("rbf")),
                ("q per-feature minus rbf global, same rule (post hoc)", col(a), col("rbf_g_" + rule)),
                ("q global minus rbf global, same rule (post hoc)", col("q_g_" + rule), col("rbf_g_" + rule)),
                ("q global minus svm_rbf_cv (bar) (post hoc)", col("q_g_" + rule), col("svm_rbf_cv")),
            ]
            c57_list.append(contrast_rows(W, cs, 57, "rule " + rule, m))
        c57_list.append(contrast_rows(W, [("q beta 1 minus balanced rbf", col("q_b1"), col("rbf"))], 57, "no rule", m))
    c57 = pd.concat(c57_list, ignore_index=True)

    keys = ["issue", "variant", "metric", "contrast", "model", "cell"]
    d55 = max_table_diff(c55, pd.read_csv(os.path.join(here, "i55_contrasts.csv")), keys)
    d56 = max_table_diff(c56, pd.read_csv(os.path.join(here, "i56_contrasts.csv")), keys)
    d57 = max_table_diff(c57, pd.read_csv(os.path.join(here, "i57_contrasts.csv")), keys)
    max_diff = max(d55, d56, d57)
    assert max_diff <= 1e-12, f"Tolerance exceeded: {max_diff}"
    print(f"PASS recompute_independent.py (GAP-10e): imports={used} max_diff={max_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
