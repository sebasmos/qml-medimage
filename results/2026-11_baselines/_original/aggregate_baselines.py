#!/usr/bin/env python3
"""
aggregate_baselines.py -- Join the new classical baselines with the 10-seed QSVM
results (tests/analysis/multiseed_aggregate/master_long.csv) and compare.

Inputs
    results/2026-11_baselines/parts/<model>_seed<k>.csv   (one per SLURM array task)
    tests/analysis/multiseed_aggregate/master_long.csv    (method in qsvm/svm_linear/svm_rbf)

Outputs (results/2026-11_baselines/)
    all_baselines.csv   long table: model, seed, n_params, method, test_* , hyperparams
    comparison.csv      per (model, q, baseline): mean/SD F1 for qsvm and the baseline,
                        wins/ties/losses of QSVM over paired seeds, paired-bootstrap
                        delta/CI/p (same method as scripts/aggregate_multiseed.py:
                        p = fraction of bootstrap means with delta <= 0, 10k iters, seed 42),
                        collapse fraction (F1 == 0) per method.
    comparison_summary.md   human-readable pivot (mean F1 per method) + verdicts

The full-embedding ceiling (svm_linear_full) is q-independent; it is compared
against QSVM at every q so every row of comparison.csv has a ceiling column.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

BASELINES = ["svm_linear_bal", "logreg_bal", "svm_rbf_cv", "hgb_bal", "svm_linear_full",
             "svm_linear", "svm_rbf"]  # last two: existing C=1 unbalanced runs from master_long


def paired_bootstrap(a, b, n_iters, rng):
    """Copied from scripts/aggregate_multiseed.py::_paired_bootstrap (a = qsvm, b = baseline)."""
    n = len(a)
    deltas = a - b
    boot = np.array([np.mean(a[idx] - b[idx]) for idx in (rng.randint(0, n, size=n) for _ in range(n_iters))])
    return {
        "delta_mean": float(np.mean(deltas)),
        "delta_std": float(np.std(deltas, ddof=1)) if n > 1 else float("nan"),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_dir", default="results/2026-11_baselines/parts")
    ap.add_argument("--master_long", default="tests/analysis/multiseed_aggregate/master_long.csv")
    ap.add_argument("--output_dir", default="results/2026-11_baselines")
    ap.add_argument("--bootstrap-iters", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    args = ap.parse_args()

    parts = sorted(glob.glob(os.path.join(args.parts_dir, "*_seed*.csv")))
    if not parts:
        raise SystemExit(f"no part CSVs in {args.parts_dir}")
    base = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    base.to_csv(os.path.join(args.output_dir, "all_baselines.csv"), index=False)
    print(f"all_baselines.csv: {len(base)} rows from {len(parts)} parts; "
          f"models={sorted(base.model.unique())}; seeds/model="
          f"{base.groupby('model').seed.nunique().to_dict()}")

    ml = pd.read_csv(args.master_long)
    models = sorted(set(base.model) & set(ml.model))
    qsvm = ml[ml.method == "qsvm"]
    rng = np.random.RandomState(args.bootstrap_seed)

    keep = ["model", "seed", "n_params", "method", "test_accuracy", "test_precision",
            "test_recall", "test_f1", "test_auc"]
    pool = pd.concat([base[keep], ml[ml.method.isin(["svm_linear", "svm_rbf"])][keep]], ignore_index=True)

    rows = []
    for model in models:
        qs = sorted(qsvm[qsvm.model == model].n_params.unique())
        for q in qs:
            qv = qsvm[(qsvm.model == model) & (qsvm.n_params == q)].set_index("seed")
            for b in BASELINES:
                if b == "svm_linear_full":
                    bv = pool[(pool.model == model) & (pool.method == b)].set_index("seed")
                else:
                    bv = pool[(pool.model == model) & (pool.method == b) & (pool.n_params == q)].set_index("seed")
                seeds = sorted(set(qv.index) & set(bv.index))
                if not seeds:
                    continue
                a = qv.loc[seeds, "test_f1"].to_numpy(float)
                c = bv.loc[seeds, "test_f1"].to_numpy(float)
                bs = paired_bootstrap(a, c, args.bootstrap_iters, rng)
                rows.append({
                    "model": model, "q": int(q), "baseline": b, "n_seeds": len(seeds),
                    "qsvm_f1_mean": a.mean(), "qsvm_f1_sd": a.std(ddof=1),
                    "base_f1_mean": c.mean(), "base_f1_sd": c.std(ddof=1),
                    "qsvm_acc_mean": qv.loc[seeds, "test_accuracy"].mean(),
                    "base_acc_mean": bv.loc[seeds, "test_accuracy"].mean(),
                    "qsvm_auc_mean": qv.loc[seeds, "test_auc"].mean(),
                    "base_auc_mean": bv.loc[seeds, "test_auc"].mean(),
                    "qsvm_wins": int((a > c).sum()), "ties": int((a == c).sum()), "qsvm_losses": int((a < c).sum()),
                    "delta_f1_mean": bs["delta_mean"], "delta_f1_sd": bs["delta_std"],
                    "ci_low_f1": bs["ci_low_95"], "ci_high_f1": bs["ci_high_95"], "p_paired_f1": bs["p_value"],
                    "qsvm_collapse_frac": float((a == 0).mean()), "base_collapse_frac": float((c == 0).mean()),
                })
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(args.output_dir, "comparison.csv"), index=False)

    # Human-readable summary
    lines = ["# Baseline comparison (test F1, mean over 10 seeds; positive = Private)", ""]
    for model in models:
        sub = comp[comp.model == model]
        piv = sub.pivot(index="q", columns="baseline", values="base_f1_mean")
        piv.insert(0, "qsvm", sub.groupby("q").qsvm_f1_mean.first())
        piv = piv[["qsvm"] + [b for b in BASELINES if b in piv.columns]]
        wins = sub.pivot(index="q", columns="baseline", values="qsvm_wins")
        pv = sub.pivot(index="q", columns="baseline", values="p_paired_f1")
        lines += [f"## {model}", "", "Mean F1:", "", piv.round(3).to_markdown(), "",
                  "QSVM wins / 10 seeds:", "", wins.to_markdown(), "",
                  "Paired bootstrap p (QSVM > baseline):", "", pv.round(3).to_markdown(), ""]
        col = sub.groupby("baseline").base_collapse_frac.mean().round(3)
        qcol = sub.groupby("q").qsvm_collapse_frac.first().round(2)
        lines += ["Collapse fraction (F1 == 0), averaged over q: " +
                  ", ".join(f"{k}={v}" for k, v in col.items()), "",
                  "QSVM collapse fraction per q: " + ", ".join(f"q{k}={v}" for k, v in qcol.items()), ""]
    with open(os.path.join(args.output_dir, "comparison_summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
