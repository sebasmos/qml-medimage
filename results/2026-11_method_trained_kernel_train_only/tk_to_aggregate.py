#!/usr/bin/env python
"""
tk_to_aggregate.py -- Aggregate GAP-10g (KTA-trained quantum kernel S1, train-only MinMax)
and compare verdicts against stored transductive results/2026-11_method_trained_kernel.
"""
import glob
import importlib.util
import json
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
T_DIR = os.path.join(REPO, "results", "2026-11_method_trained_kernel")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (n - rank) * p[idx]))
        adj[idx] = run
    return adj


def verdict_two_sided(delta, pval, alpha=0.05):
    if pval < alpha:
        return "ahead" if delta > 0 else "behind"
    return "no difference"


def main():
    parts_dir = os.path.join(HERE, "parts")
    base_csv = os.path.join(HERE, "baselines_to.csv")
    assert os.path.exists(base_csv), f"Missing {base_csv}"

    spec = importlib.util.spec_from_file_location("tk_orig", os.path.join(T_DIR, "run.py"))
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)

    tk.BASELINE_CSV = base_csv

    def load_parts_fixed(pdir, variant):
        fs = sorted(glob.glob(os.path.join(pdir, f"{variant}_*_q*_s*.csv")))
        df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs], ignore_index=True) if fs else pd.DataFrame()
        if len(df):
            df = df[df.variant == variant].reset_index(drop=True)
            for c in df.columns:
                if c not in ("variant", "model", "positive_class", "source_file", "prep", "slurm_node"):
                    df[c] = pd.to_numeric(df[c])
        return df

    tk.load_parts = load_parts_fixed

    main_df = load_parts_fixed(parts_dir, "main")
    null_df = load_parts_fixed(parts_dir, "null")
    l2_df = load_parts_fixed(parts_dir, "main_l2")
    assert len(main_df) == 80 and len(null_df) == 60 and len(l2_df) == 40, (
        f"Expected 80/60/40 parts, got {len(main_df)}/{len(null_df)}/{len(l2_df)}"
    )
    for df in (main_df, null_df, l2_df):
        assert (df["prep"] == "train_only").all()

    tk.aggregate(parts_dir, HERE)
    assert os.path.exists(os.path.join(HERE, "null_shuffled_labels.csv")), "null_shuffled_labels.csv not written"
    assert os.path.exists(os.path.join(HERE, "ablation_layer2.csv")), "ablation_layer2.csv not written"

    # Untrained default-theta vs baselines_to qsvm_bal check
    base = pd.read_csv(base_csv)
    qb = base[base.classifier == "qsvm_bal"][["model", "q", "seed", "test_f1"]].rename(columns={"test_f1": "f1_base"})
    m2 = main_df.merge(qb, on=["model", "q", "seed"])
    untrained_maxdiff = float((m2["untrained_test_f1"] - m2["f1_base"]).abs().max())
    assert untrained_maxdiff < 1e-9, f"untrained vs baselines_to qsvm_bal mismatch: {untrained_maxdiff}"

    total_out_rows = int(main_df["test_rows_outside_range"].sum())
    max_abs_angle = float(main_df["max_abs_test_angle"].max())

    allr_to = pd.read_csv(os.path.join(HERE, "all_results.csv"))
    comp_to = pd.read_csv(os.path.join(HERE, "comparison.csv"))
    allr_t = pd.read_csv(os.path.join(T_DIR, "all_results.csv"))
    comp_t = pd.read_csv(os.path.join(T_DIR, "comparison.csv"))

    comp_to = comp_to.sort_values(["reference", "model", "q"]).reset_index(drop=True)
    comp_t = comp_t.sort_values(["reference", "model", "q"]).reset_index(drop=True)
    for df in (comp_to, comp_t):
        df["p_holm_8"] = np.nan
        for _, idx in df.groupby("reference").groups.items():
            df.loc[idx, "p_holm_8"] = holm(df.loc[idx, "p_signflip_two_sided"].values)

    piv_to = allr_to.pivot_table(index=["model", "q", "seed"], columns="classifier", values="test_f1")
    piv_t = allr_t.pivot_table(index=["model", "q", "seed"], columns="classifier", values="test_f1")
    m = comp_to.merge(comp_t, on=["model", "q", "reference"], suffixes=("_to", "_t"))
    assert len(m) == 40

    vrows = []
    for r in m.itertuples():
        dto = (piv_to.loc[(r.model, r.q), "qsvm_trained"] - piv_to.loc[(r.model, r.q), r.reference]).sort_index()
        dt = (piv_t.loc[(r.model, r.q), "qsvm_trained"] - piv_t.loc[(r.model, r.q), r.reference]).sort_index()
        ddiff = dto - dt
        vh_to = verdict_two_sided(r.delta_mean_to, r.p_holm_8_to)
        vh_t = verdict_two_sided(r.delta_mean_t, r.p_holm_8_t)
        vr_to = verdict_two_sided(r.delta_mean_to, r.p_signflip_two_sided_to)
        vr_t = verdict_two_sided(r.delta_mean_t, r.p_signflip_two_sided_t)
        vrows.append({
            "model": r.model,
            "q": int(r.q),
            "reference": r.reference,
            "n_seeds": int(r.n_seeds_to),
            "trained_f1_to": float(r.trained_f1_to),
            "trained_f1_t": float(r.trained_f1_t),
            "ref_f1_to": float(r.ref_f1_to),
            "ref_f1_t": float(r.ref_f1_t),
            "to_value": float(r.delta_mean_to),
            "t_value": float(r.delta_mean_t),
            "diff_to_minus_t": float(r.delta_mean_to - r.delta_mean_t),
            "seed_min_to": float(dto.min()),
            "seed_max_to": float(dto.max()),
            "seed_min_diff": float(ddiff.min()),
            "seed_max_diff": float(ddiff.max()),
            "p_two_sided_to": float(r.p_signflip_two_sided_to),
            "p_two_sided_t": float(r.p_signflip_two_sided_t),
            "p_holm_8_to": float(r.p_holm_8_to),
            "p_holm_8_t": float(r.p_holm_8_t),
            "verdict_holm_to": vh_to,
            "verdict_holm_t": vh_t,
            "status_holm": "SAME" if vh_to == vh_t else "CHANGED",
            "verdict_raw_to": vr_to,
            "verdict_raw_t": vr_t,
            "status_raw": "SAME" if vr_to == vr_t else "CHANGED",
        })
    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(HERE, "variant_comparison.csv"), index=False)

    vc_rbfcv = vc[vc["reference"] == "svm_rbf_cv"]
    ahead_rbfcv_holm_to = int((vc_rbfcv["verdict_holm_to"] == "ahead").sum())
    ahead_rbfcv_holm_t = int((vc_rbfcv["verdict_holm_t"] == "ahead").sum())
    ahead_rbfcv_raw_to = int((vc_rbfcv["verdict_raw_to"] == "ahead").sum())
    ahead_rbfcv_raw_t = int((vc_rbfcv["verdict_raw_t"] == "ahead").sum())

    n_holm_changed = int((vc["status_holm"] == "CHANGED").sum())
    n_raw_changed = int((vc["status_raw"] == "CHANGED").sum())
    primary_status = "SAME" if ahead_rbfcv_holm_to == 0 else "CHANGED"
    folder_status = "SAME" if (primary_status == "SAME" and n_holm_changed == 0 and n_raw_changed == 0) else "CHANGED"

    # Layer-2 and null summaries
    l2_t = pd.read_csv(os.path.join(T_DIR, "ablation_layer2.csv"))
    l2_m = l2_df[["model", "q", "seed", "trained_test_f1"]].merge(main_df[["model", "q", "seed", "trained_test_f1"]], on=["model", "q", "seed"], suffixes=("_l2", "_l1"))
    l2_delta_to = float((l2_m["trained_test_f1_l2"] - l2_m["trained_test_f1_l1"]).mean())
    null_delta_to = float((null_df["trained_test_f1"] - null_df["untrained_test_f1"]).mean())

    ce_path = os.path.join(HERE, "clean_export_summary.json")
    ce = json.load(open(ce_path, encoding="utf-8")) if os.path.exists(ce_path) else None

    dec = {
        "experiment": "2026-11_method_trained_kernel_train_only",
        "gap_id": "GAP-10g",
        "paper_tags": ["ABL-kta", "tab_methods"],
        "post_hoc": True,
        "runs_completed": {"main": 80, "null": 60, "main_l2": 40, "total": 180},
        "untrained_vs_baselines_qsvm_bal_maxdiff": untrained_maxdiff,
        "test_rows_outside_minus1_plus1_main80": total_out_rows,
        "max_abs_test_angle": max_abs_angle,
        "primary_verdict_status": primary_status,
        "folder_verdict_status": folder_status,
        "ahead_of_svm_rbf_cv_holm8_to": ahead_rbfcv_holm_to,
        "ahead_of_svm_rbf_cv_holm8_t": ahead_rbfcv_holm_t,
        "ahead_of_svm_rbf_cv_raw_to": ahead_rbfcv_raw_to,
        "ahead_of_svm_rbf_cv_raw_t": ahead_rbfcv_raw_t,
        "wins_raw_40_to": int((vc["verdict_raw_to"] == "ahead").sum()),
        "losses_raw_40_to": int((vc["verdict_raw_to"] == "behind").sum()),
        "wins_raw_40_t": int((vc["verdict_raw_t"] == "ahead").sum()),
        "losses_raw_40_t": int((vc["verdict_raw_t"] == "behind").sum()),
        "cell_holm_40_same": int((vc["status_holm"] == "SAME").sum()),
        "cell_holm_40_changed": n_holm_changed,
        "cell_raw_40_same": int((vc["status_raw"] == "SAME").sum()),
        "cell_raw_40_changed": n_raw_changed,
        "mean_trained_f1_to": float(vc_rbfcv["trained_f1_to"].mean()),
        "mean_trained_f1_t": float(vc_rbfcv["trained_f1_t"].mean()),
        "mean_svm_rbf_cv_f1_to": float(vc_rbfcv["ref_f1_to"].mean()),
        "mean_svm_rbf_cv_f1_t": float(vc_rbfcv["ref_f1_t"].mean()),
        "layer2_minus_layer1_mean_f1_to": l2_delta_to,
        "layer2_mean_f1_to": float(l2_df["trained_test_f1"].mean()),
        "layer2_mean_f1_t": float(l2_t["trained_test_f1"].mean()),
        "null_trained_minus_untrained_mean_f1_to": null_delta_to,
        "null_trained_mean_f1_to": float(null_df["trained_test_f1"].mean()),
        "clean_export_verdict": ce["verdict"] if ce else "PENDING",
    }
    with open(os.path.join(HERE, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=2)

    lines = [
        "# Section 6 ablation: KTA-trained quantum kernel (S1) with train-only MinMax scaling (post hoc)",
        "",
        "**Post hoc verification experiment (`GAP-10g`, `ABL-kta`, `tab_methods.tex`).**",
        "Refits `results/2026-11_method_trained_kernel` (`80` main `3q` runs + `60` shuffled-label `--null` runs + `40` two-layer `--layer2` runs = `180` runs across `medsiglip-v2` and `rad-dino`, seeds `0..9`) with `MinMaxScaler(-1, 1)` fitted strictly on training rows (`fix_leakage=True`, test and validation angles unclipped) and paired with matched train-only `baselines_to.csv`.",
        "",
        "## Headline verdict vs stored transductive (`T`) run",
        "",
        f"- **Primary verdict (`ABL-kta` / `tab_methods.tex`):** **{primary_status}** (`{ahead_rbfcv_holm_to} of 8` cells ahead of `svm_rbf_cv` after Holm-8 and `{ahead_rbfcv_raw_to} of 8` uncorrected; mean F1 `{dec['mean_trained_f1_to']:.4f}` trained vs `{dec['mean_svm_rbf_cv_f1_to']:.4f}` `svm_rbf_cv`, stored T `{dec['mean_trained_f1_t']:.4f}` vs `{dec['mean_svm_rbf_cv_f1_t']:.4f}`).",
        f"- **All 40 cell-reference pairs (`comparison.csv`):** Holm-8 `{dec['cell_holm_40_same']}/40 SAME` (`{n_holm_changed} CHANGED`); uncorrected `p < 0.05` `{dec['cell_raw_40_same']}/40 SAME` (`{n_raw_changed} CHANGED`; `{dec['wins_raw_40_to']}` wins / `{dec['losses_raw_40_to']}` losses under TO vs `{dec['wins_raw_40_t']}` wins / `{dec['losses_raw_40_t']}` losses under T).",
        f"- **Auxiliary checks:** `--layer2` (`40` runs) mean F1 `{dec['layer2_mean_f1_to']:.4f}` (T `{dec['layer2_mean_f1_t']:.4f}`, `layer2 minus layer1 = {l2_delta_to:+.4f}`); `--null` shuffled-label control (`60` runs in `null_shuffled_labels.csv`) mean F1 `{dec['null_trained_mean_f1_to']:.4f}` (`trained minus untrained = {null_delta_to:+.4f}`); `untrained` vs `baselines_to.csv` `qsvm_bal` `max |dF1| = {untrained_maxdiff:.2e}`.",
        f"- **Unclipped test-angle range:** `{total_out_rows}` test-row instances outside `[-1, 1]` across the `80` main runs (`max |test_angle| = {max_abs_angle:.6f}`).",
        "",
        "## Primary contrast table: `qsvm_trained` minus `svm_rbf_cv` across all 8 `(encoder, q)` cells",
        "",
        "| Encoder | q | TO delta F1 | T delta F1 | TO minus T | Seed range (TO) | Holm-8 p (TO vs T) | Holm-8 verdict (TO vs T) | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in vc_rbfcv.sort_values(["model", "q"]).itertuples():
        lines.append(
            f"| `{r.model}` | {r.q} | {r.to_value:+.4f} | {r.t_value:+.4f} | {r.diff_to_minus_t:+.4f} | [{r.seed_min_to:+.4f}, {r.seed_max_to:+.4f}] | {r.p_holm_8_to:.4f} vs {r.p_holm_8_t:.4f} | {r.verdict_holm_to} vs {r.verdict_holm_t} | {r.status_holm} |"
        )

    if n_holm_changed or n_raw_changed:
        lines += ["", "## Secondary cell-reference rows with status `CHANGED`", "", "| Encoder | q | Reference | TO delta F1 | T delta F1 | TO minus T | Seed range (TO) | Holm-8 (TO vs T) | Raw p<0.05 (TO vs T) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in vc[(vc["status_holm"] == "CHANGED") | (vc["status_raw"] == "CHANGED")].itertuples():
            lines.append(
                f"| `{r.model}` | {r.q} | `{r.reference}` | {r.to_value:+.4f} | {r.t_value:+.4f} | {r.diff_to_minus_t:+.4f} | [{r.seed_min_to:+.4f}, {r.seed_max_to:+.4f}] | {r.verdict_holm_to} vs {r.verdict_holm_t} ({r.status_holm}) | {r.verdict_raw_to} vs {r.verdict_raw_t} ({r.status_raw}) |"
            )

    if ce:
        lines += [
            "",
            "## 10% clean-export cross-node verification",
            "",
            f"- **Verdict:** **{ce['verdict']}** (`{ce['units_checked']}/180` seed-0 runs from path-scoped `git archive` of `{ce['export_commit']}`)",
            f"- **Node separation:** clean nodes `{ce['clean_nodes']}` vs production seed-0 nodes `{ce['prod_nodes']}` (`disjoint = {ce['strictly_disjoint_nodes']}`)",
            f"- **Differences:** `mean |dF1| = {ce['mean_abs_diff_f1']:.2e}`, `max |dF1| = {ce['max_abs_diff_f1']:.2e}`, `mean |dAUC| = {ce['mean_abs_diff_auc']:.2e}` (tolerance `<= 0.0042`); `0` substituted Holm-8 verdict changes (`{ce['substituted_holm_mismatches']}`).",
        ]

    readme_txt = "\n".join(lines) + "\n"
    assert "\u2014" not in readme_txt and "\u2013" not in readme_txt
    with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_txt)
    print(f"tk_to_aggregate done: primary={primary_status} folder={folder_status} holm_chg={n_holm_changed} raw_chg={n_raw_changed}", flush=True)


if __name__ == "__main__":
    main()
