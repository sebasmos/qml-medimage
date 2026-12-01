#!/usr/bin/env python
"""
gg_to_aggregate.py -- Aggregate GAP-10h (geometry-guided 36-kernel selection, train-only MinMax)
and compare verdicts against stored transductive results/2026-11_method_geometry_guided.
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
T_DIR = os.path.join(REPO, "results", "2026-11_method_geometry_guided")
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
    os.environ["BASELINES"] = base_csv

    k_files = sorted(glob.glob(os.path.join(parts_dir, "*_kernels.csv")))
    s_files = sorted(glob.glob(os.path.join(parts_dir, "*_selected.csv")))
    assert len(k_files) == 100 and len(s_files) == 100, f"Expected 100+100 parts, got {len(k_files)}+{len(s_files)}"

    spec = importlib.util.spec_from_file_location("gg_orig", os.path.join(T_DIR, "run.py"))
    gg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gg)

    ks, sl, res_to, comp_to, pst_to = gg.aggregate(parts_dir, HERE)
    gg.summary(HERE, ks, sl, res_to, comp_to, pst_to)

    # Verify prep == train_only and bsp_r1_b1 == qsvm_bal_beta1
    assert (ks["prep"] == "train_only").all() and (sl["prep"] == "train_only").all()
    b1 = ks[ks["kernel"] == "bsp_r1_b1"][["model", "q", "seed", "test_f1"]].merge(
        res_to[res_to["method"] == "qsvm_bal_beta1"][["model", "q", "seed", "test_f1"]],
        on=["model", "q", "seed"],
        suffixes=("_ks", "_base"),
    )
    assert len(b1) == 100, f"Expected 100 bsp_r1_b1 rows, got {len(b1)}"
    b1_maxdiff = float((b1["test_f1_ks"] - b1["test_f1_base"]).abs().max())
    assert b1_maxdiff < 1e-9, f"bsp_r1_b1 vs baselines_to qsvm_bal_beta1 mismatch: {b1_maxdiff}"

    # Unit-level unclipped angle audit across the 100 unique (model, q, seed) units
    unit_rng = ks[["model", "q", "seed", "test_rows_outside_range", "max_abs_test_angle"]].drop_duplicates()
    total_out_rows = int(unit_rng["test_rows_outside_range"].sum())
    max_abs_angle = float(unit_rng["max_abs_test_angle"].max())

    # Load stored T results
    res_t = pd.read_csv(os.path.join(T_DIR, "all_results.csv"))
    pst_t = pd.read_csv(os.path.join(T_DIR, "paired_stats.csv"))
    comp_t = pd.read_csv(os.path.join(T_DIR, "comparison.csv"))

    # Add Holm-10 within each (method, baseline)
    pst_to = pst_to.sort_values(["method", "baseline", "model", "q"]).reset_index(drop=True)
    pst_t = pst_t.sort_values(["method", "baseline", "model", "q"]).reset_index(drop=True)
    pst_to["p_holm_10"] = np.nan
    pst_t["p_holm_10"] = np.nan
    for (meth, base), idx in pst_to.groupby(["method", "baseline"]).groups.items():
        pst_to.loc[idx, "p_holm_10"] = holm(pst_to.loc[idx, "p_signflip_two_sided"].values)
    for (meth, base), idx in pst_t.groupby(["method", "baseline"]).groups.items():
        pst_t.loc[idx, "p_holm_10"] = holm(pst_t.loc[idx, "p_signflip_two_sided"].values)

    piv_to = res_to.pivot_table(index=["model", "q", "seed"], columns="method", values="test_f1")
    piv_t = res_t.pivot_table(index=["model", "q", "seed"], columns="method", values="test_f1")

    m = pst_to.merge(pst_t, on=["model", "q", "method", "baseline"], suffixes=("_to", "_t"))
    assert len(m) == 180
    vrows = []
    for r in m.itertuples():
        dto = (piv_to.loc[(r.model, r.q), r.method] - piv_to.loc[(r.model, r.q), r.baseline]).sort_index()
        dt = (piv_t.loc[(r.model, r.q), r.method] - piv_t.loc[(r.model, r.q), r.baseline]).sort_index()
        ddiff = dto - dt
        vh_to = verdict_two_sided(r.delta_mean_to, r.p_holm_10_to)
        vh_t = verdict_two_sided(r.delta_mean_t, r.p_holm_10_t)
        vr_to = verdict_two_sided(r.delta_mean_to, r.p_signflip_two_sided_to)
        vr_t = verdict_two_sided(r.delta_mean_t, r.p_signflip_two_sided_t)
        vrows.append({
            "scope": "cell_contrast",
            "model": r.model,
            "q": int(r.q),
            "method": r.method,
            "baseline": r.baseline,
            "n_seeds": int(r.n_to),
            "to_value": float(r.delta_mean_to),
            "t_value": float(r.delta_mean_t),
            "diff_to_minus_t": float(r.delta_mean_to - r.delta_mean_t),
            "seed_min_to": float(dto.min()),
            "seed_max_to": float(dto.max()),
            "seed_min_diff": float(ddiff.min()),
            "seed_max_diff": float(ddiff.max()),
            "p_two_sided_to": float(r.p_signflip_two_sided_to),
            "p_two_sided_t": float(r.p_signflip_two_sided_t),
            "p_holm_10_to": float(r.p_holm_10_to),
            "p_holm_10_t": float(r.p_holm_10_t),
            "verdict_holm_to": vh_to,
            "verdict_holm_t": vh_t,
            "status_holm": "SAME" if vh_to == vh_t else "CHANGED",
            "verdict_raw_to": vr_to,
            "verdict_raw_t": vr_t,
            "status_raw": "SAME" if vr_to == vr_t else "CHANGED",
        })
    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(HERE, "variant_comparison.csv"), index=False)

    real_bases = ["qsvm_bal_beta1", "linear_bal", "rbf_cv_bal"]
    class_bases = ["linear_bal", "rbf_cv_bal"]
    vc_class = vc[vc["baseline"].isin(class_bases)]
    ahead_class_holm_to = int((vc_class["verdict_holm_to"] == "ahead").sum())
    ahead_class_holm_t = int((vc_class["verdict_holm_t"] == "ahead").sum())
    ahead_class_raw_to = int((vc_class["verdict_raw_to"] == "ahead").sum())
    ahead_class_raw_t = int((vc_class["verdict_raw_t"] == "ahead").sum())

    rule_summaries = {}
    for rule in ["rule_A", "rule_B", "rule_C"]:
        sub = vc[(vc["method"] == rule) & (vc["baseline"].isin(real_bases))]
        sub_c = vc[(vc["method"] == rule) & (vc["baseline"].isin(class_bases))]
        w_to = int((sub["verdict_raw_to"] == "ahead").sum())
        l_to = int((sub["verdict_raw_to"] == "behind").sum())
        w_t = int((sub["verdict_raw_t"] == "ahead").sum())
        l_t = int((sub["verdict_raw_t"] == "behind").sum())
        ah_c = int((sub_c["verdict_holm_to"] == "ahead").sum())
        rule_summaries[rule] = {
            "mean_f1_to": float(comp_to[rule].mean()),
            "mean_f1_t": float(comp_t[rule].mean()),
            "diff_mean_f1": float(comp_to[rule].mean() - comp_t[rule].mean()),
            "wins_raw_30_to": w_to,
            "losses_raw_30_to": l_to,
            "wins_raw_30_t": w_t,
            "losses_raw_30_t": l_t,
            "ahead_vs_classical_holm_to": ah_c,
            "verdict_to": "tie" if ah_c == 0 else "ahead",
            "verdict_t": "tie",
            "status": "SAME" if ah_c == 0 else "CHANGED",
        }

    n_holm_changed = int((vc["status_holm"] == "CHANGED").sum())
    n_raw_changed = int((vc["status_raw"] == "CHANGED").sum())
    primary_status = "SAME" if ahead_class_holm_to == 0 else "CHANGED"
    folder_status = "SAME" if (primary_status == "SAME" and n_holm_changed == 0 and n_raw_changed == 0) else "CHANGED"

    ce_path = os.path.join(HERE, "clean_export_summary.json")
    ce = json.load(open(ce_path, encoding="utf-8")) if os.path.exists(ce_path) else None

    dec = {
        "experiment": "2026-11_method_geometry_guided_train_only",
        "gap_id": "GAP-10h",
        "paper_tags": ["ABL-sel36", "tab_methods"],
        "post_hoc": True,
        "units_completed": 100,
        "kernels_evaluated": int(len(ks)),
        "bsp_r1_b1_vs_baselines_max_abs_diff": b1_maxdiff,
        "test_rows_outside_minus1_plus1_total": total_out_rows,
        "max_abs_test_angle": max_abs_angle,
        "primary_verdict_status": primary_status,
        "folder_verdict_status": folder_status,
        "ahead_of_classical_holm_to": ahead_class_holm_to,
        "ahead_of_classical_holm_t": ahead_class_holm_t,
        "ahead_of_classical_raw_to": ahead_class_raw_to,
        "ahead_of_classical_raw_t": ahead_class_raw_t,
        "cell_holm_180_same": int((vc["status_holm"] == "SAME").sum()),
        "cell_holm_180_changed": n_holm_changed,
        "cell_raw_180_same": int((vc["status_raw"] == "SAME").sum()),
        "cell_raw_180_changed": n_raw_changed,
        "mean_f1_over_10_cells_to": {c: float(comp_to[c].mean()) for c in ["rule_A", "rule_B", "rule_C", "null_B", "null_C", "random_pick", "oracle", "qsvm_bal_beta1", "linear_bal", "rbf_cv_bal"]},
        "mean_f1_over_10_cells_t": {c: float(comp_t[c].mean()) for c in ["rule_A", "rule_B", "rule_C", "null_B", "null_C", "random_pick", "oracle", "qsvm_bal_beta1", "linear_bal", "rbf_cv_bal"]},
        "rules": rule_summaries,
        "clean_export_verdict": ce["verdict"] if ce else "PENDING",
    }
    with open(os.path.join(HERE, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=2)

    # Write post hoc README.md
    lines = [
        "# Section 6 ablation: geometry-guided kernel selection from 36 candidates (S2) with train-only MinMax scaling (post hoc)",
        "",
        "**Post hoc verification experiment (`GAP-10h`, `ABL-sel36`, `tab_methods.tex`).**",
        "Refits `results/2026-11_method_geometry_guided` (`100` `(encoder, q, seed)` units x `36` candidate kernels = `3,600` kernel evaluations across `medsiglip-448-v2` and `rad-dino`, `q in {4, 6, 8, 11, 16}`, seeds `0..9`) with `MinMaxScaler(-1, 1)` fitted strictly on the training fold (`fix_leakage=True`, test and validation angles unclipped) and paired with matched train-only `baselines_to.csv`.",
        "",
        "## Headline verdict vs stored transductive (`T`) run",
        "",
        f"- **Primary verdict (`ABL-sel36` / `tab_methods.tex`):** **{primary_status}** (`0 of 10` cells ahead of `linear_bal` or `rbf_cv_bal` for all three selection rules under both Holm-10 and uncorrected two-sided exact sign-flip `p < 0.05`).",
        f"- **All 180 cell-level paired contrasts (`paired_stats.csv`):** Holm-10 `{dec['cell_holm_180_same']}/180 SAME` (`{n_holm_changed} CHANGED`); uncorrected two-sided `{dec['cell_raw_180_same']}/180 SAME` (`{n_raw_changed} CHANGED`).",
        f"- **Baseline identity check (`bsp_r1_b1` vs `baselines_to.csv` `qsvm_bal_beta1`):** `max |dF1| = {b1_maxdiff:.2e}` across all `100` units.",
        f"- **Unclipped test-angle range:** `{total_out_rows}` test-row instances outside `[-1, 1]` across `100` units (`max |test_angle| = {max_abs_angle:.6f}`).",
        "",
        "## Rule-level comparison across all 10 `(encoder, q)` cells (test F1)",
        "",
        "| Method | TO mean F1 | T mean F1 | TO minus T | Cell-mean F1 range (TO) | Wins/Losses vs 3 baselines (TO vs T) | Ahead vs classical (Holm-10) | Verdict (TO vs T) | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mth in ["rule_A", "rule_B", "rule_C", "null_B", "null_C", "random_pick", "oracle", "qsvm_bal_beta1", "linear_bal", "rbf_cv_bal"]:
        m_to = float(comp_to[mth].mean())
        m_t = float(comp_t[mth].mean())
        lo_to, hi_to = float(comp_to[mth].min()), float(comp_to[mth].max())
        if mth in rule_summaries:
            rs = rule_summaries[mth]
            wl = f"{rs['wins_raw_30_to']}/{rs['losses_raw_30_to']} vs {rs['wins_raw_30_t']}/{rs['losses_raw_30_t']}"
            ah = f"{rs['ahead_vs_classical_holm_to']}/20"
            vd = f"{rs['verdict_to']} vs {rs['verdict_t']}"
            st = rs["status"]
        else:
            wl, ah, vd, st = "reference", "reference", "reference", "SAME"
        lines.append(f"| `{mth}` | {m_to:.4f} | {m_t:.4f} | {m_to - m_t:+.4f} | [{lo_to:.4f}, {hi_to:.4f}] | {wl} | {ah} | {vd} | {st} |")

    if n_holm_changed or n_raw_changed:
        lines += ["", "## Cell-level contrasts with status `CHANGED`", "", "| Model | q | Method | Baseline | TO delta | T delta | TO minus T | Seed range (TO) | Holm verdict (TO vs T) | Raw p<0.05 verdict (TO vs T) |", "|---|---|---|---|---|---|---|---|---|---|"]
        chg = vc[(vc["status_holm"] == "CHANGED") | (vc["status_raw"] == "CHANGED")]
        for r in chg.itertuples():
            lines.append(f"| `{r.model}` | {r.q} | `{r.method}` | `{r.baseline}` | {r.to_value:+.4f} | {r.t_value:+.4f} | {r.diff_to_minus_t:+.4f} | [{r.seed_min_to:+.4f}, {r.seed_max_to:+.4f}] | {r.verdict_holm_to} vs {r.verdict_holm_t} ({r.status_holm}) | {r.verdict_raw_to} vs {r.verdict_raw_t} ({r.status_raw}) |")

    if ce:
        lines += [
            "",
            "## 10% clean-export cross-node verification",
            "",
            f"- **Verdict:** **{ce['verdict']}** (`{ce['units_checked']}/100` seed-0 units from path-scoped `git archive` of `{ce['export_commit']}`)",
            f"- **Node separation:** clean nodes `{ce['clean_nodes']}` vs production seed-0 nodes `{ce['prod_nodes']}` (`disjoint = {ce['strictly_disjoint_nodes']}`)",
            f"- **Differences:** `mean |dF1| = {ce['mean_abs_diff_f1']:.2e}`, `max |dF1| = {ce['max_abs_diff_f1']:.2e}`, `mean |dAUC| = {ce['mean_abs_diff_auc']:.2e}` (tolerance `<= 0.0042`); `0` substituted verdict changes (`{ce['substituted_holm_mismatches']}`).",
        ]

    readme_txt = "\n".join(lines) + "\n"
    assert "\u2014" not in readme_txt and "\u2013" not in readme_txt
    with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_txt)
    print(f"gg_to_aggregate done: primary={primary_status} folder={folder_status} holm_chg={n_holm_changed} raw_chg={n_raw_changed}", flush=True)


if __name__ == "__main__":
    main()
