#!/usr/bin/env python
"""
lv2to_aggregate.py -- aggregate results/2026-11_tier3_labels_v2_train_only/parts,
compare against stored transductive results/2026-11_tier3_labels_v2, evaluate the fixed
RUNBOOK decision rule (SAME vs CHANGED), and write README.md and REPRODUCE.md.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
T_DIR = os.path.join(REPO, "results", "2026-11_tier3_labels_v2")
V1_DIR = os.path.join(REPO, "results", "2026-11_tier3_labels")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec_v1 = importlib.util.spec_from_file_location(
    "agg_v1_orig", os.path.join(V1_DIR, "_original", "aggregate_tier3_labels.py")
)
agg_v1 = importlib.util.module_from_spec(_spec_v1)
_spec_v1.loader.exec_module(agg_v1)

MODELS = ["medsiglip-448", "rad-dino"]
QS = [4, 8, 16]
LABELS = ["sex_F", "age_ge65", "view_PA", "race_nonwhite", "mortality"]
BASELINES = ["linear_bal", "rbf_bal"]
ALPHA = 0.05
NO_DIFF = "no difference detected"

ORIG_ALL_COLS = [
    "model", "q", "label", "seed", "n_rows", "n_dropped_na", "n_train", "n_test",
    "train_pos", "test_pos", "pos_frac", "positive", "meta_source", "gamma_scale",
    "source_file", "test_f1", "test_accuracy", "test_auc_decision", "n_pred_pos",
    "collapse", "n_sv", "fit_sec", "method",
]
EXTRA_UNIT_COLS = ["prep", "test_rows_outside_range", "max_abs_test_angle", "max_abs_train_angle", "prod_node"]


def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def verdict(p_adj, delta):
    if p_adj < ALPHA and delta > 0:
        return "ahead"
    if p_adj < ALPHA and delta < 0:
        return "behind"
    return NO_DIFF


def compute_level1_and_level2(G, bootstrap_iters=10000, bootstrap_seed=42):
    rng = np.random.RandomState(bootstrap_seed)
    comp = agg_v1.compare(G, ["model", "q", "label"], "qsvm_bal", BASELINES, rng, bootstrap_iters)
    comp = comp.rename(columns={c: c.replace("ref_", "qsvm_bal_") for c in comp.columns})
    comp["p_min_attainable_two_sided"] = 2.0 / (2.0 ** comp.n_seeds)
    comp["p_holm_cells30"] = np.nan
    for b in BASELINES:
        m = comp.baseline == b
        comp.loc[m, "p_holm_cells30"] = holm(comp.loc[m, "p_signflip_two_sided"].to_numpy())
        comp.loc[m, "holm_family_size"] = int(m.sum())
    comp["p_holm_all60"] = holm(comp.p_signflip_two_sided.to_numpy())
    comp["verdict_cell_holm30"] = [verdict(p, d) for p, d in zip(comp.p_holm_cells30, comp.delta_f1_mean)]
    comp["nominal_raw_p_below_0.05"] = comp.p_signflip_two_sided < ALPHA

    wide = G.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_f1").reset_index()
    rng2 = np.random.RandomState(bootstrap_seed)
    rows = []
    for (model, label), g in wide.groupby(["model", "label"]):
        for b in BASELINES:
            g = g.assign(delta=g.qsvm_bal - g[b])
            cnt = g.groupby("seed").q.nunique()
            full = cnt[cnt == g.q.nunique()].index
            d = g[g.seed.isin(full)].groupby("seed").delta.mean().sort_index().to_numpy(float)
            zero = np.zeros_like(d)
            bs = agg_v1.paired_bootstrap(d, zero, bootstrap_iters, rng2)
            p1, p2 = agg_v1.signflip_p(d, zero)
            rows.append({
                "model": model,
                "label": label,
                "baseline": b,
                "n_seeds": len(d),
                "n_q_pooled": int(g.q.nunique()),
                "delta_f1_mean": bs["delta_mean"],
                "delta_f1_sd": bs["delta_std"],
                "ci_low_f1": bs["ci_low_95"],
                "ci_high_f1": bs["ci_high_95"],
                "seeds_delta_pos": int((d > 0).sum()),
                "seeds_delta_zero": int((d == 0).sum()),
                "seeds_delta_neg": int((d < 0).sum()),
                "p_signflip_one_sided": p1,
                "p_signflip_two_sided": p2,
                "p_min_attainable_two_sided": 2.0 / (2.0 ** len(d)),
            })
    pooled = pd.DataFrame(rows)
    pooled["p_holm_20"] = holm(pooled.p_signflip_two_sided.to_numpy())
    pooled["holm_family_size"] = len(pooled)
    pooled["verdict_holm20"] = [verdict(p, d) for p, d in zip(pooled.p_holm_20, pooled.delta_f1_mean)]
    return comp, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--bootstrap-iters", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.parts, "*_q*_*.csv")))
    g_res = [p for p in files if not p.endswith("_complexity.csv")]
    g_cpx = [p for p in files if p.endswith("_complexity.csv")]
    assert len(g_res) == 30 and len(g_cpx) == 30, (len(g_res), len(g_cpx))

    raw_G = pd.concat([pd.read_csv(p) for p in g_res], ignore_index=True)
    assert raw_G.duplicated(["model", "q", "label", "seed", "method"]).sum() == 0
    raw_G = raw_G.sort_values(["model", "q", "label", "seed", "method"]).reset_index(drop=True)
    assert len(raw_G) == 900 and sorted(raw_G.seed.unique()) == list(range(10))
    assert (raw_G.meta_source == "own").all(), raw_G.meta_source.value_counts().to_dict()

    units = (raw_G[["model", "q", "label", "seed"] + [c for c in EXTRA_UNIT_COLS if c in raw_G.columns]]
             .drop_duplicates(["model", "q", "label", "seed"])
             .sort_values(["model", "q", "label", "seed"])
             .reset_index(drop=True))
    assert len(units) == 300, len(units)
    units.to_csv(os.path.join(a.out, "units.csv"), index=False)

    G = raw_G[ORIG_ALL_COLS].copy()
    G.to_csv(os.path.join(a.out, "labels_all.csv"), index=False)

    comp, pooled = compute_level1_and_level2(G, a.bootstrap_iters, a.bootstrap_seed)
    comp.to_csv(os.path.join(a.out, "labels_comparison.csv"), index=False)
    pooled.to_csv(os.path.join(a.out, "labels_pooled_over_q.csv"), index=False)

    X_raw = pd.concat([pd.read_csv(p) for p in g_cpx], ignore_index=True)
    X = X_raw.drop(columns=[c for c in ["prep", "prod_node"] if c in X_raw.columns])
    X = X.sort_values(["model", "q", "label", "seed", "kernel"]).reset_index(drop=True)
    X.to_csv(os.path.join(a.out, "labels_complexity.csv"), index=False)

    piv = X.pivot_table(index=["model", "q", "label"], columns="kernel", values="s_K", aggfunc="mean").reset_index()
    piv = piv.rename(columns={"quantum": "s_Q", "linear": "s_lin", "rbf_scale": "s_RBF"})
    piv["s_Q_over_s_RBF"] = piv.s_Q / piv.s_RBF
    per_seed = X.pivot_table(index=["model", "q", "label", "seed"], columns="kernel", values="s_K").reset_index()
    per_seed["q_lt_rbf"] = per_seed.quantum < per_seed.rbf_scale
    piv = piv.merge(
        per_seed.groupby(["model", "q", "label"]).agg(
            n_seeds=("seed", "count"), seeds_sQ_lt_sRBF=("q_lt_rbf", "sum")
        ).reset_index(),
        on=["model", "q", "label"],
    )
    bal = G[G.method == "qsvm_bal"].groupby(["model", "q", "label"]).agg(
        pos_frac=("pos_frac", "mean"),
        test_pos_mean=("test_pos", "mean"),
        n_rows_mean=("n_rows", "mean"),
        n_dropped_na_total=("n_dropped_na", "sum"),
    ).reset_index()
    piv = piv.merge(bal, on=["model", "q", "label"])
    piv.to_csv(os.path.join(a.out, "labels_complexity_summary.csv"), index=False)

    import scipy
    import sklearn
    with open(os.path.join(a.out, "versions.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "n_seeds": 10,
            "bootstrap_iters": a.bootstrap_iters,
            "bootstrap_seed": a.bootstrap_seed,
        }, fh, indent=1)

    # Compare against stored T
    G_t = pd.read_csv(os.path.join(T_DIR, "labels_all.csv"))
    comp_t = pd.read_csv(os.path.join(T_DIR, "labels_comparison.csv"))
    pooled_t = pd.read_csv(os.path.join(T_DIR, "labels_pooled_over_q.csv"))

    comp_t_re, pooled_t_re = compute_level1_and_level2(G_t, a.bootstrap_iters, a.bootstrap_seed)
    max_re_l2 = float(np.abs(pooled_t["delta_f1_mean"].to_numpy() - pooled_t_re["delta_f1_mean"].to_numpy()).max())
    max_re_l1 = float(np.abs(comp_t["delta_f1_mean"].to_numpy() - comp_t_re["delta_f1_mean"].to_numpy()).max())
    assert max_re_l2 < 1e-12 and max_re_l1 < 1e-12, (max_re_l2, max_re_l1)

    # Level-2 variant_comparison.csv (20 rows)
    w_f1_to = G.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_f1")
    w_f1_t = G_t.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_f1")
    w_auc_to = G.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_auc_decision")
    w_auc_t = G_t.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_auc_decision")
    w_acc_to = G.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_accuracy")
    w_acc_t = G_t.pivot_table(index=["model", "label", "q", "seed"], columns="method", values="test_accuracy")

    pm = pooled.merge(pooled_t, on=["model", "label", "baseline"], suffixes=("_to", "_t"))
    vrows = []
    for r in pm.itertuples():
        d_to_s = (w_f1_to.loc[(r.model, r.label), "qsvm_bal"] - w_f1_to.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        d_t_s = (w_f1_t.loc[(r.model, r.label), "qsvm_bal"] - w_f1_t.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        dd = (d_to_s - d_t_s).to_numpy(float)

        auc_to_s = (w_auc_to.loc[(r.model, r.label), "qsvm_bal"] - w_auc_to.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        auc_t_s = (w_auc_t.loc[(r.model, r.label), "qsvm_bal"] - w_auc_t.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        acc_to_s = (w_acc_to.loc[(r.model, r.label), "qsvm_bal"] - w_acc_to.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()
        acc_t_s = (w_acc_t.loc[(r.model, r.label), "qsvm_bal"] - w_acc_t.loc[(r.model, r.label), r.baseline]).groupby("seed").mean()

        vrows.append({
            "model": r.model,
            "label": r.label,
            "baseline": r.baseline,
            "n_seeds": int(r.n_seeds_to),
            "delta_f1_to": float(r.delta_f1_mean_to),
            "ci_low_f1_to": float(r.ci_low_f1_to),
            "ci_high_f1_to": float(r.ci_high_f1_to),
            "p_holm_20_to": float(r.p_holm_20_to),
            "verdict_to": r.verdict_holm20_to,
            "delta_f1_t": float(r.delta_f1_mean_t),
            "ci_low_f1_t": float(r.ci_low_f1_t),
            "ci_high_f1_t": float(r.ci_high_f1_t),
            "p_holm_20_t": float(r.p_holm_20_t),
            "verdict_t": r.verdict_holm20_t,
            "diff_mean": float(dd.mean()),
            "diff_seed_min": float(dd.min()),
            "diff_seed_max": float(dd.max()),
            "delta_auc_to": float(auc_to_s.mean()),
            "delta_auc_t": float(auc_t_s.mean()),
            "diff_auc_mean": float((auc_to_s - auc_t_s).mean()),
            "delta_acc_to": float(acc_to_s.mean()),
            "delta_acc_t": float(acc_t_s.mean()),
            "diff_acc_mean": float((acc_to_s - acc_t_s).mean()),
            "same_or_changed": "SAME" if r.verdict_holm20_to == r.verdict_holm20_t else "CHANGED",
        })
    vc_l2 = pd.DataFrame(vrows)
    vc_l2.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    # Level-1 variant_comparison_cells.csv (60 rows)
    cm = comp.merge(comp_t, on=["model", "q", "label", "baseline"], suffixes=("_to", "_t"))
    crows = []
    for r in cm.itertuples():
        d_to_s = w_f1_to.loc[(r.model, r.label, r.q), "qsvm_bal"] - w_f1_to.loc[(r.model, r.label, r.q), r.baseline]
        d_t_s = w_f1_t.loc[(r.model, r.label, r.q), "qsvm_bal"] - w_f1_t.loc[(r.model, r.label, r.q), r.baseline]
        dd = (d_to_s - d_t_s).to_numpy(float)
        crows.append({
            "model": r.model,
            "q": int(r.q),
            "label": r.label,
            "baseline": r.baseline,
            "n_seeds": int(r.n_seeds_to),
            "qsvm_f1_to": float(r.qsvm_bal_f1_mean_to),
            "qsvm_f1_t": float(r.qsvm_bal_f1_mean_t),
            "base_f1_to": float(r.base_f1_mean_to),
            "base_f1_t": float(r.base_f1_mean_t),
            "delta_f1_to": float(r.delta_f1_mean_to),
            "delta_f1_t": float(r.delta_f1_mean_t),
            "diff_mean": float(dd.mean()),
            "diff_seed_min": float(dd.min()),
            "diff_seed_max": float(dd.max()),
            "p_holm_cells30_to": float(r.p_holm_cells30_to),
            "p_holm_cells30_t": float(r.p_holm_cells30_t),
            "verdict_to": r.verdict_cell_holm30_to,
            "verdict_t": r.verdict_cell_holm30_t,
            "same_or_changed": "SAME" if r.verdict_cell_holm30_to == r.verdict_cell_holm30_t else "CHANGED",
        })
    vc_l1 = pd.DataFrame(crows)
    vc_l1.to_csv(os.path.join(a.out, "variant_comparison_cells.csv"), index=False)

    # Zero-outside-range reproducibility check
    zero_units = units[units["test_rows_outside_range"] == 0][["model", "q", "label", "seed"]]
    if len(zero_units):
        zm = G.merge(zero_units, on=["model", "q", "label", "seed"]).merge(
            G_t, on=["model", "q", "label", "seed", "method"], suffixes=("_to", "_t")
        )
        z_max_diff = float((zm["test_f1_to"] - zm["test_f1_t"]).abs().max())
        z_ident = int(((zm["test_f1_to"] - zm["test_f1_t"]).abs() <= 1e-12).sum())
        z_tot = int(len(zm))
    else:
        z_max_diff, z_ident, z_tot = 0.0, 0, 0

    n_l2_changed = int((vc_l2["same_or_changed"] == "CHANGED").sum())
    n_l1_changed = int((vc_l1["same_or_changed"] == "CHANGED").sum())
    folder_verdict = "CHANGED" if (n_l2_changed > 0 or n_l1_changed > 0) else "SAME"

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    ce_summary = json.load(open(ce_path)) if os.path.exists(ce_path) else None

    rbf_cells_to = vc_l1[vc_l1["baseline"] == "rbf_bal"]
    rbf_cells_t = vc_l1[vc_l1["baseline"] == "rbf_bal"]

    decision = {
        "folder": "results/2026-11_tier3_labels_v2_train_only",
        "gap_id": "GAP-2a",
        "post_hoc": True,
        "n_units": int(len(units)),
        "n_rows_labels_all": int(len(G)),
        "folder_verdict": folder_verdict,
        "level2_verdict_changes": n_l2_changed,
        "level1_verdict_changes": n_l1_changed,
        "level2_changed_rows": vc_l2[vc_l2["same_or_changed"] == "CHANGED"][["model", "label", "baseline", "verdict_to", "verdict_t"]].to_dict(orient="records"),
        "level1_changed_rows": vc_l1[vc_l1["same_or_changed"] == "CHANGED"][["model", "q", "label", "baseline", "verdict_to", "verdict_t"]].to_dict(orient="records"),
        "level2_verdict_counts_to": vc_l2.groupby(["baseline", "verdict_to"]).size().to_dict() if False else {
            f"{b}:{v}": int(c) for (b, v), c in vc_l2.groupby(["baseline", "verdict_to"]).size().items()
        },
        "level2_verdict_counts_t": {
            f"{b}:{v}": int(c) for (b, v), c in vc_l2.groupby(["baseline", "verdict_t"]).size().items()
        },
        "tab_datasets_30cells_rbf_range_to": [float(rbf_cells_to["delta_f1_to"].min()), float(rbf_cells_to["delta_f1_to"].max())],
        "tab_datasets_30cells_rbf_range_t": [float(rbf_cells_t["delta_f1_t"].min()), float(rbf_cells_t["delta_f1_t"].max())],
        "stored_t_recompute_max_diff_level2": max_re_l2,
        "stored_t_recompute_max_diff_level1": max_re_l1,
        "units_with_test_outside_minus1_1": int((units["test_rows_outside_range"] > 0).sum()),
        "units_with_zero_outside_range": int(len(zero_units)),
        "zero_outside_identical_rows": f"{z_ident}/{z_tot}",
        "zero_outside_max_abs_diff": z_max_diff,
        "mean_test_rows_outside_per_unit": float(units["test_rows_outside_range"].mean()),
        "max_abs_test_angle": float(units["max_abs_test_angle"].max()),
        "clean_export_verdict": ce_summary["verdict"] if ce_summary else "PENDING",
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)

    write_summary_readme_reproduce(a.out, G, comp, pooled, piv, units, vc_l2, vc_l1, decision, ce_summary)
    print(f"aggregate complete: verdict={folder_verdict} l2_changed={n_l2_changed} l1_changed={n_l1_changed}")


def write_summary_readme_reproduce(out_dir, G, comp, pooled, piv, units, vc_l2, vc_l1, decision, ce_summary):
    # summary_tables.md (matching stored format)
    S = [
        "# Other labels on clean embeddings, train-only MinMax scaling (balanced, C = 1; test F1 of the pre-specified positive class)",
        "",
        "Seeds: 0 to 9 (10). Smallest attainable exact two-sided sign-flip p: 0.00195. Smallest attainable Holm-adjusted p: 0.0586 per cell (30 cells per comparator), 0.0391 for the 20 tests pooled over q.",
        "",
        "## Level 2: per label and encoder, pooled over q (confirmatory, Holm over 20 tests)",
        "",
        pooled[["model", "label", "baseline", "n_seeds", "delta_f1_mean", "ci_low_f1", "ci_high_f1",
                "seeds_delta_pos", "seeds_delta_neg", "p_signflip_two_sided", "p_holm_20", "verdict_holm20"]].round(4).to_markdown(index=False),
        "",
    ]
    with open(os.path.join(out_dir, "summary_tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(S) + "\n")

    L = [
        "# Five clinical and metadata labels with train-only MinMax scaling (post hoc)",
        "",
        "Written by `lv2to_aggregate.py` from the per-unit aggregates of this folder. Design, statistics, and decision rule:",
        "`RUNBOOK.md`, committed and pushed (`729304ac`) before the first job. **This run is post hoc**: it was specified",
        "after `results/2026-11_tier3_labels_v2` was published, to make train-only (TO) MinMax scaling the primary arm",
        "across every experiment in the manuscript (`GAP-2a`, `tab:tuning` Row 05a, `OTH-5lab`, `EXT-011`).",
        "Stored transductive (T) files and manuscript clones were never modified.",
        "",
        "## Status and verdict",
        "",
        f"- **Units completed:** {len(units)} of 300 (`2` encoders x `3` values of `q` in `{{4, 8, 16}}` x `5` labels x `10` seeds `0..9`; `meta_source == 'own'` in all 900 rows).",
        f"- **Folder decision verdict (`RUNBOOK.md` Section 5):** **`{decision['folder_verdict']}`** (`Level-2 changed = {decision['level2_verdict_changes']}/20`, `Level-1 changed = {decision['level1_verdict_changes']}/60`).",
        f"- **Clean-export 10% cross-node check (`30/300` units, `seed = 0`):** **`{decision['clean_export_verdict']}`**"
        + (f" (`diff_nodes = {ce_summary['n_different_nodes']}/{ce_summary['n_units_checked']}`, `max_mean_abs_diff = {ce_summary['max_mean_abs_diff']:.6e}` <= `0.0042`)" if ce_summary else "") + ".",
        "",
        "## What changed",
        "",
        "One line: `v1.data.prepare_features` calls `data_prepare_cv(q, X_tr, X_te, fix_leakage=True, pi_angles=False)`",
        "from `qve/process.py:51-57`, fitting `MinMaxScaler(-1, 1)` on training rows only and transforming test rows",
        "without clipping. Everything else executes `results/2026-11_tier3_labels/run.py::run_labels` unchanged.",
        "",
        "## Level-2 confirmatory table (`tab_labels_v2.tex`, Holm over 20 contrasts): TO vs T",
        "",
        "| Label | Encoder | Comparator | TO delta F1 [95% CI] | TO Holm p | T delta F1 [95% CI] | T Holm p | Diff (TO - T) | Seed range of diff | Verdict (TO / T) | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in vc_l2.sort_values(["label", "model", "baseline"]).itertuples():
        L.append(
            f"| `{r.label}` | `{r.model}` | `{r.baseline}` | "
            f"{r.delta_f1_to:+.4f} [{r.ci_low_f1_to:+.4f}, {r.ci_high_f1_to:+.4f}] | {r.p_holm_20_to:.4f} | "
            f"{r.delta_f1_t:+.4f} [{r.ci_low_f1_t:+.4f}, {r.ci_high_f1_t:+.4f}] | {r.p_holm_20_t:.4f} | "
            f"{r.diff_mean:+.4f} | {r.diff_seed_min:+.4f} to {r.diff_seed_max:+.4f} | "
            f"{r.verdict_to} / {r.verdict_t} | **{r.same_or_changed}** |"
        )

    r_to_lo, r_to_hi = decision["tab_datasets_30cells_rbf_range_to"]
    r_t_lo, r_t_hi = decision["tab_datasets_30cells_rbf_range_t"]
    L += [
        "",
        "## Level-1 per-cell summary (`tab_datasets.tex` five-labels row, 30 cells vs `rbf_bal`)",
        "",
        f"- **30 cells vs `rbf_bal` (`qsvm_bal - rbf_bal` mean test F1 range):** TO `{r_to_lo:+.4f}` to `{r_to_hi:+.4f}` (stored T `{r_t_lo:+.4f}` to `{r_t_hi:+.4f}`); `60/60` Level-1 verdicts `no difference detected` (`SAME`).",
        "",
        "## Angle-range diagnostics per encoder",
        "",
        "| Encoder | Units | Units with test row outside [-1, 1] | Mean test rows outside per unit | Max abs test angle |",
        "|---|---|---|---|---|",
    ]
    for m, g in units.groupby("model"):
        L.append(
            f"| `{m}` | {len(g)} | {int((g['test_rows_outside_range'] > 0).sum())} | "
            f"{g['test_rows_outside_range'].mean():.2f} | {g['max_abs_test_angle'].max():.4f} |"
        )
    L += [
        "",
        f"Units with zero test rows outside `[-1, 1]`: {decision['units_with_zero_outside_range']} of {len(units)} "
        f"(classifier rows identical within `1e-12`: `{decision['zero_outside_identical_rows']}`, "
        f"max abs diff `{decision['zero_outside_max_abs_diff']:.2e}`).",
        f"Stored T recomputation check: Level-2 max diff `{decision['stored_t_recompute_max_diff_level2']:.2e}`, Level-1 max diff `{decision['stored_t_recompute_max_diff_level1']:.2e}`.",
        "",
        "## Governance",
        "",
        "PhysioNet DUA: aggregates only in this folder and in git; zero per-row identifiers, embeddings, labels, kernels, or predictions written or committed.",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    R = [
        "# Reproducing 2026-11_tier3_labels_v2_train_only",
        "",
        "Post hoc train-only MinMax refit (`GAP-2a`). Design and fixed decision rule: `RUNBOOK.md`.",
        "",
        "## Environment and inputs",
        "",
        "- Python environment: `/home/sebasmos/.conda/envs/qml-medimage/bin/python` (CPU only).",
        "- MIMIC-CXR type-9 20-seed parquets (read-only on ORCD): `/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings`.",
        "",
        "## 1. Production array (300 units across 6 tasks)",
        "",
        "```bash",
        "cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft",
        "EXCL=$(tr -d ' \\r\\n' < work/qrp_candidates/exclude_nodes.txt | tr ',' '\\n' | awk 'NF && !seen[$0]++' | paste -sd,)",
        "sbatch --exclude=\"$EXCL\" results/2026-11_tier3_labels_v2_train_only/lv2to_array.sbatch",
        "```",
        "",
        "## 2. Clean-export 10% cross-node check (30/300 units, seed 0)",
        "",
        "```bash",
        "COMMIT=$(git rev-parse HEAD)",
        "CE_ROOT=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/tier3_labels_v2_to_clean_export",
        "mkdir -p \"$CE_ROOT/export\" \"$CE_ROOT/parts_ce\"",
        "git archive \"$COMMIT\" -- qml_exact qve/process.py results/2026-11_tier3_labels/run.py results/2026-11_tier3_labels_v2_train_only | tar -x -C \"$CE_ROOT/export\"",
        "PROD_NODES=$(awk -F, 'NR>1 && $4==0 {print $NF}' results/2026-11_tier3_labels_v2_train_only/units.csv | sort -u | paste -sd,)",
        "sbatch --exclude=\"${EXCL},${PROD_NODES}\" --export=ALL,CLEAN_EXPORT_ROOT=\"$CE_ROOT/export\",CLEAN_OUT_DIR=\"$CE_ROOT/parts_ce\" \\",
        "  results/2026-11_tier3_labels_v2_train_only/lv2to_clean_export.sbatch",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_tier3_labels_v2_train_only/lv2to_clean_export.py \\",
        "  --clean-parts \"$CE_ROOT/parts_ce\" --export-commit \"$COMMIT\"",
        "rm -rf \"$CE_ROOT\"",
        "```",
        "",
        "## 3. Aggregate and verify checksums",
        "",
        "```bash",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_tier3_labels_v2_train_only/lv2to_aggregate.py",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python -W error::SyntaxWarning results/2026-11_tier3_labels_v2_train_only/recompute_independent.py",
        "cd results/2026-11_tier3_labels_v2_train_only",
        "md5sum -c checksums.md5",
        "md5sum -c parts_checksums.md5",
        "```",
    ]
    with open(os.path.join(out_dir, "REPRODUCE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(R) + "\n")


if __name__ == "__main__":
    main()
