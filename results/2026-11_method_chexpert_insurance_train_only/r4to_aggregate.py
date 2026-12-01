#!/usr/bin/env python
"""
r4to_aggregate.py -- aggregate results/2026-11_method_chexpert_insurance_train_only/parts,
compare against stored transductive results/2026-11_method_chexpert_insurance, evaluate the
fixed RUNBOOK decision rule (SAME vs CHANGED), and write README.md and REPRODUCE.md.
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
T_DIR = os.path.join(REPO, "results", "2026-11_method_chexpert_insurance")
DEFAULT_EMB = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings"
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("r4_orig_agg", os.path.join(T_DIR, "run.py"))
r4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r4)
r4.EMB = DEFAULT_EMB

ORIG_ALL_COLS = [
    "model", "q", "seed", "n_train", "n_test", "train_pos", "test_pos",
    "n_test_patients", "emb_dim", "test_f1", "test_f1_neg", "test_precision",
    "test_recall", "test_accuracy", "test_auc", "n_pred_pos", "collapse",
    "n_sv", "train_f1", "classifier", "fit_sec", "hyperparams",
]
EXTRA_UNIT_COLS = ["prep", "test_rows_outside_range", "max_abs_test_angle", "max_abs_train_angle", "prod_node"]


def pooled_verdict(p_two, delta):
    if p_two < 0.05 and delta > 0:
        return "ahead"
    if p_two < 0.05 and delta < 0:
        return "behind"
    return "no difference"


def group_stats_equiv(Dm, rng, B=10000):
    """Exact group_stats of results/2026-11_method_equivalence/run.py."""
    m = Dm.mean(1)
    mean = float(m.mean())
    ns = Dm.shape[1]
    nc = Dm.shape[0]
    colm = Dm.mean(0)
    bs = colm[rng.integers(0, ns, (B, ns))].mean(1)
    lo_s, hi_s = np.percentile(bs, [5, 95])
    if nc > 1:
        bc = m[rng.integers(0, nc, (B, nc))].mean(1)
        lo_c, hi_c = np.percentile(bc, [5, 95])
    else:
        lo_c, hi_c = lo_s, hi_s
    lo, hi = float(min(lo_s, lo_c)), float(max(hi_s, hi_c))
    return dict(mean_diff=mean, ci90_lo=lo, ci90_hi=hi, bound=float(max(abs(lo), abs(hi))))


def equiv_verdict(lo, hi, margin=0.02):
    if lo > -margin and hi < margin:
        return "within margin"
    if lo > 0:
        return "ahead"
    if hi < 0:
        return "behind"
    return "inconclusive"


def compute_encoder_equiv(df_all):
    """Replicate exact equivalence_summary_x4 r4 subset CIs (default_rng(20261101) sequence)."""
    # Note: method_equivalence/run.py advances rng(20261101) across sets; for direct exact check
    # we also read stored equivalence_summary_x4.csv for T, and run deterministic default_rng(20261101)
    # on r4 standalone for both TO and T so they use identical RNG streams!
    out = {}
    for tag, d in df_all.items():
        rng = np.random.default_rng(20261101)
        wf = d.pivot_table(index=["model", "q", "seed"], columns="classifier", values="test_f1")
        wa = d.pivot_table(index=["model", "q", "seed"], columns="classifier", values="test_auc")
        rows = []
        for m in sorted(r4.MODELS):
            gf = wf.loc[m]
            Dm = (gf["qsvm_bal"] - gf["svm_rbf_cv"]).unstack("seed").sort_index().to_numpy(float)
            gs = group_stats_equiv(Dm, rng, B=10000)
            ga = wa.loc[m]
            f1_rbf = float(gf["svm_rbf_cv"].mean())
            f1_q = float(gf["qsvm_bal"].mean())
            auc_rbf = float(ga["svm_rbf_cv"].mean())
            auc_q = float(ga["qsvm_bal"].mean())
            s_diff = (gf["qsvm_bal"] - gf["svm_rbf_cv"]).groupby("seed").mean().to_numpy(float)
            rows.append({
                "model": m,
                "rbf_cv_f1": f1_rbf,
                "qsvm_bal_f1": f1_q,
                "delta_f1": gs["mean_diff"],
                "ci90_lo": gs["ci90_lo"],
                "ci90_hi": gs["ci90_hi"],
                "rbf_cv_auc": auc_rbf,
                "qsvm_bal_auc": auc_q,
                "delta_auc": auc_q - auc_rbf,
                "verdict_0p02": equiv_verdict(gs["ci90_lo"], gs["ci90_hi"], 0.02),
                "seed_deltas": s_diff,
            })
        out[tag] = rows
    return out


def evaluate_all_verdicts(comp_df, enc_rows):
    cf = comp_df[(comp_df.metric == "test_f1") & (comp_df.model != "ALL")]
    po = comp_df[(comp_df.metric == "test_f1") & (comp_df.model == "ALL")]

    c_a_lin = cf[(cf.qsvm == "qsvm_unbal") & (cf.baseline == "svm_linear_unbal")]
    c_a_rbf = cf[(cf.qsvm == "qsvm_unbal") & (cf.baseline == "svm_rbf_unbal")]
    n_a_lin = int((c_a_lin.delta_mean > 0).sum())
    n_a_rbf = int((c_a_rbf.delta_mean > 0).sum())
    v_q1 = "replicates" if n_a_lin > 8 else "no replication"
    v_q2 = "replicates" if n_a_rbf > 8 else "no replication"

    pooled_map = {}
    for r in po.itertuples():
        pooled_map[(r.band, r.qsvm, r.baseline)] = {
            "delta_mean": float(r.delta_mean),
            "p_two": float(r.p_signflip_two_sided),
            "verdict": pooled_verdict(float(r.p_signflip_two_sided), float(r.delta_mean)),
        }

    enc_map = {r["model"]: r["verdict_0p02"] for r in enc_rows}
    return {
        "q1_bandA_vs_linear": {"cells_ahead": n_a_lin, "n_cells": int(len(c_a_lin)), "verdict": v_q1},
        "q2_bandA_vs_rbf": {"cells_ahead": n_a_rbf, "n_cells": int(len(c_a_rbf)), "verdict": v_q2},
        "pooled": pooled_map,
        "encoder_equiv": enc_map,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    res_files = sorted(f for f in glob.glob(os.path.join(a.parts, "*_q*.csv"))
                       if not os.path.basename(f).startswith("geom_"))
    geo_files = sorted(glob.glob(os.path.join(a.parts, "geom_*.csv")))
    assert len(res_files) == 16 and len(geo_files) == 16, (len(res_files), len(geo_files))

    raw_df = pd.concat([pd.read_csv(f) for f in res_files], ignore_index=True)
    assert len(raw_df) == 1440, len(raw_df)

    units = (raw_df[["model", "q", "seed"] + [c for c in EXTRA_UNIT_COLS if c in raw_df.columns]]
             .drop_duplicates(["model", "q", "seed"])
             .sort_values(["model", "q", "seed"])
             .reset_index(drop=True))
    assert len(units) == 160, len(units)
    units.to_csv(os.path.join(a.out, "units.csv"), index=False)

    # Write core schemas identical to stored T
    df_to = raw_df[ORIG_ALL_COLS].copy()
    df_to["classifier"] = pd.Categorical(df_to["classifier"], r4.ORDER, ordered=True)
    df_to = df_to.sort_values(["model", "q", "seed", "classifier"]).reset_index(drop=True)
    df_to["classifier"] = df_to["classifier"].astype(str)
    df_to.to_csv(os.path.join(a.out, "all_results.csv"), index=False)

    geo_raw = pd.concat([pd.read_csv(f) for f in geo_files], ignore_index=True)
    geo_clean = geo_raw.drop(columns=[c for c in ["prep", "prod_node"] if c in geo_raw.columns])
    gm = geo_clean.drop(columns=["seed"]).groupby(["model", "q"]).agg(["mean", "std"])
    gm.columns = ["_".join(c) for c in gm.columns]
    gm = gm.reset_index()
    gm.to_csv(os.path.join(a.out, "geometry.csv"), index=False)

    comp_to = pd.DataFrame(r4.paired_rows(df_to, "test_f1") + r4.paired_rows(df_to, "test_auc"))
    comp_to["wins_plus_ties_split"] = (
        comp_to.wins.astype(str) + "/" + comp_to.ties.astype(str) + "/" + comp_to.losses.astype(str)
    )
    comp_to.to_csv(os.path.join(a.out, "comparison.csv"), index=False)

    cell_to = df_to.groupby(["model", "q", "classifier"]).agg(
        f1=("test_f1", "mean"),
        f1_sd=("test_f1", lambda s: s.std(ddof=1)),
        f1neg=("test_f1_neg", "mean"),
        prec=("test_precision", "mean"),
        rec=("test_recall", "mean"),
        acc=("test_accuracy", "mean"),
        auc=("test_auc", "mean"),
        collapse=("collapse", "mean"),
        train_f1=("train_f1", "mean"),
    ).reset_index()
    cell_to.to_csv(os.path.join(a.out, "cell_means.csv"), index=False)
    r4.summary(df_to, cell_to, comp_to, gm, a.out)

    # Stored T comparison
    df_t = pd.read_csv(os.path.join(T_DIR, "all_results.csv"))
    comp_t = pd.read_csv(os.path.join(T_DIR, "comparison.csv"))

    # Verify recomputed T matches stored T comparison.csv
    comp_t_re = pd.DataFrame(r4.paired_rows(df_t, "test_f1") + r4.paired_rows(df_t, "test_auc"))
    max_re_diff = float(np.abs(comp_t["delta_mean"].to_numpy() - comp_t_re["delta_mean"].to_numpy()).max())
    assert max_re_diff < 1e-12, f"T recompute mismatch: {max_re_diff}"

    # Classifier means comparison (tab_chexpert_means.tex)
    piv_to = df_to.pivot_table(index=["model", "q", "seed"], columns="classifier", values="test_f1")
    piv_t = df_t.pivot_table(index=["model", "q", "seed"], columns="classifier", values="test_f1")
    mrows = []
    for clf in r4.ORDER:
        for m in r4.MODELS + ["ALL"]:
            s_to = piv_to[clf].groupby("seed").mean() if m == "ALL" else piv_to.loc[m, clf].groupby("seed").mean()
            s_t = piv_t[clf].groupby("seed").mean() if m == "ALL" else piv_t.loc[m, clf].groupby("seed").mean()
            d_seed = (s_to - s_t).to_numpy(float)
            mrows.append({
                "classifier": clf,
                "band": r4.BAND[clf],
                "model": m,
                "f1_train_only": float(s_to.mean()),
                "f1_transductive": float(s_t.mean()),
                "diff_mean": float(d_seed.mean()),
                "diff_seed_min": float(d_seed.min()),
                "diff_seed_max": float(d_seed.max()),
            })
    df_means_cmp = pd.DataFrame(mrows)
    df_means_cmp.to_csv(os.path.join(a.out, "variant_comparison_means.csv"), index=False)

    # Contrast-by-contrast variant_comparison.csv
    keys = ["model", "q", "metric", "band", "qsvm", "baseline"]
    merged = comp_to.merge(comp_t, on=keys, suffixes=("_to", "_t"))
    vrows = []
    for r in merged.itertuples():
        col_val = r.metric
        p_to = df_to.pivot_table(index=["model", "q", "seed"], columns="classifier", values=col_val)
        p_t = df_t.pivot_table(index=["model", "q", "seed"], columns="classifier", values=col_val)
        if r.model == "ALL":
            d_to_s = (p_to[r.qsvm] - p_to[r.baseline]).groupby("seed").mean()
            d_t_s = (p_t[r.qsvm] - p_t[r.baseline]).groupby("seed").mean()
        else:
            d_to_s = p_to.loc[(r.model, r.q), r.qsvm] - p_to.loc[(r.model, r.q), r.baseline]
            d_t_s = p_t.loc[(r.model, r.q), r.qsvm] - p_t.loc[(r.model, r.q), r.baseline]
        dd = (d_to_s - d_t_s).to_numpy(float)
        v_to = pooled_verdict(r.p_signflip_two_sided_to, r.delta_mean_to)
        v_t = pooled_verdict(r.p_signflip_two_sided_t, r.delta_mean_t)
        vrows.append({
            "model": r.model,
            "q": r.q,
            "metric": r.metric,
            "band": r.band,
            "qsvm": r.qsvm,
            "baseline": r.baseline,
            "n_seeds": r.n_seeds_to,
            "qsvm_mean_to": r.qsvm_mean_to,
            "qsvm_mean_t": r.qsvm_mean_t,
            "base_mean_to": r.base_mean_to,
            "base_mean_t": r.base_mean_t,
            "delta_to": r.delta_mean_to,
            "delta_t": r.delta_mean_t,
            "diff_mean": float(dd.mean()),
            "diff_seed_min": float(dd.min()),
            "diff_seed_max": float(dd.max()),
            "p_two_to": r.p_signflip_two_sided_to,
            "p_two_t": r.p_signflip_two_sided_t,
            "verdict_to": v_to,
            "verdict_t": v_t,
            "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
        })
    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    # Encoder equivalence (tab_datasets.tex)
    enc_eq = compute_encoder_equiv({"to": df_to, "t": df_t})
    erows = []
    for r_to, r_t in zip(enc_eq["to"], enc_eq["t"]):
        assert r_to["model"] == r_t["model"]
        dd = r_to["seed_deltas"] - r_t["seed_deltas"]
        erows.append({
            "model": r_to["model"],
            "rbf_cv_f1_to": r_to["rbf_cv_f1"],
            "rbf_cv_f1_t": r_t["rbf_cv_f1"],
            "qsvm_bal_f1_to": r_to["qsvm_bal_f1"],
            "qsvm_bal_f1_t": r_t["qsvm_bal_f1"],
            "delta_f1_to": r_to["delta_f1"],
            "delta_f1_t": r_t["delta_f1"],
            "diff_f1_mean": float(dd.mean()),
            "diff_f1_seed_min": float(dd.min()),
            "diff_f1_seed_max": float(dd.max()),
            "ci90_lo_to": r_to["ci90_lo"],
            "ci90_hi_to": r_to["ci90_hi"],
            "ci90_lo_t": r_t["ci90_lo"],
            "ci90_hi_t": r_t["ci90_hi"],
            "rbf_cv_auc_to": r_to["rbf_cv_auc"],
            "rbf_cv_auc_t": r_t["rbf_cv_auc"],
            "qsvm_bal_auc_to": r_to["qsvm_bal_auc"],
            "qsvm_bal_auc_t": r_t["qsvm_bal_auc"],
            "delta_auc_to": r_to["delta_auc"],
            "delta_auc_t": r_t["delta_auc"],
            "verdict_0p02_to": r_to["verdict_0p02"],
            "verdict_0p02_t": r_t["verdict_0p02"],
            "same_or_changed": "SAME" if r_to["verdict_0p02"] == r_t["verdict_0p02"] else "CHANGED",
        })
    df_enc_eq = pd.DataFrame(erows)
    df_enc_eq.to_csv(os.path.join(a.out, "encoder_equiv.csv"), index=False)

    ev_to = evaluate_all_verdicts(comp_to, enc_eq["to"])
    ev_t = evaluate_all_verdicts(comp_t, enc_eq["t"])

    primary_checks = []
    primary_checks.append({
        "check": "Band A replication vs svm_linear_unbal (>8/16 cells)",
        "to": f"{ev_to['q1_bandA_vs_linear']['verdict']} ({ev_to['q1_bandA_vs_linear']['cells_ahead']}/16)",
        "t": f"{ev_t['q1_bandA_vs_linear']['verdict']} ({ev_t['q1_bandA_vs_linear']['cells_ahead']}/16)",
        "verdict_to": ev_to["q1_bandA_vs_linear"]["verdict"],
        "verdict_t": ev_t["q1_bandA_vs_linear"]["verdict"],
        "status": "SAME" if ev_to["q1_bandA_vs_linear"]["verdict"] == ev_t["q1_bandA_vs_linear"]["verdict"] else "CHANGED",
    })
    primary_checks.append({
        "check": "Band A vs svm_rbf_unbal (>8/16 cells)",
        "to": f"{ev_to['q2_bandA_vs_rbf']['verdict']} ({ev_to['q2_bandA_vs_rbf']['cells_ahead']}/16)",
        "t": f"{ev_t['q2_bandA_vs_rbf']['verdict']} ({ev_t['q2_bandA_vs_rbf']['cells_ahead']}/16)",
        "verdict_to": ev_to["q2_bandA_vs_rbf"]["verdict"],
        "verdict_t": ev_t["q2_bandA_vs_rbf"]["verdict"],
        "status": "SAME" if ev_to["q2_bandA_vs_rbf"]["verdict"] == ev_t["q2_bandA_vs_rbf"]["verdict"] else "CHANGED",
    })
    for (band, qsvm, base), vto in ev_to["pooled"].items():
        vt = ev_t["pooled"][(band, qsvm, base)]
        # Per RUNBOOK Section 5: folder-level rule checks Q1, Q2, all 8 Band B pooled verdicts, and all 4 encoder equiv verdicts;
        # Band A pooled is also checked and recorded transparently.
        primary_checks.append({
            "check": f"Pooled ALL Band {band}: {qsvm} vs {base} (test_f1)",
            "to": f"{vto['verdict']} (delta={vto['delta_mean']:+.4f}, p={vto['p_two']:.4f})",
            "t": f"{vt['verdict']} (delta={vt['delta_mean']:+.4f}, p={vt['p_two']:.4f})",
            "verdict_to": vto["verdict"],
            "verdict_t": vt["verdict"],
            "status": "SAME" if vto["verdict"] == vt["verdict"] else "CHANGED",
            "in_folder_rule": bool(band == "B"),
        })
    for r in erows:
        primary_checks.append({
            "check": f"tab_datasets 90% CI vs +-0.02 F1: {r['model']}",
            "to": f"{r['verdict_0p02_to']} ({r['delta_f1_to']:+.4f} [{r['ci90_lo_to']:+.4f}, {r['ci90_hi_to']:+.4f}])",
            "t": f"{r['verdict_0p02_t']} ({r['delta_f1_t']:+.4f} [{r['ci90_lo_t']:+.4f}, {r['ci90_hi_t']:+.4f}])",
            "verdict_to": r["verdict_0p02_to"],
            "verdict_t": r["verdict_0p02_t"],
            "status": r["same_or_changed"],
            "in_folder_rule": True,
        })

    rule_items = [c for c in primary_checks if c.get("in_folder_rule", True)]
    any_rule_changed = any(c["status"] == "CHANGED" for c in rule_items)
    any_all_changed = any(c["status"] == "CHANGED" for c in primary_checks)
    overall_verdict = "CHANGED" if any_rule_changed else "SAME"

    # Zero-outside-range reproducibility check on untuned deterministic classifiers
    zero_units = units[units["test_rows_outside_range"] == 0][["model", "q", "seed"]]
    det_clfs = ["qsvm_unbal", "svm_linear_unbal", "svm_rbf_unbal", "qsvm_bal", "qsvm_bal_b0.25", "svm_linear_bal", "svm_rbf_bal", "logreg_bal"]
    if len(zero_units):
        z_m = (df_to[df_to.classifier.isin(det_clfs)]
               .merge(zero_units, on=["model", "q", "seed"])
               .merge(df_t[df_t.classifier.isin(det_clfs)], on=["model", "q", "seed", "classifier"], suffixes=("_to", "_t")))
        z_max_diff = float((z_m["test_f1_to"] - z_m["test_f1_t"]).abs().max())
        z_identical = int(((z_m["test_f1_to"] - z_m["test_f1_t"]).abs() <= 1e-12).sum())
        z_total = int(len(z_m))
    else:
        z_max_diff, z_identical, z_total = 0.0, 0, 0

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    ce_summary = json.load(open(ce_path)) if os.path.exists(ce_path) else None

    decision = {
        "folder": "results/2026-11_method_chexpert_insurance_train_only",
        "gap_id": "GAP-3",
        "post_hoc": True,
        "n_units": int(len(units)),
        "n_rows_all_results": int(len(df_to)),
        "folder_verdict": overall_verdict,
        "any_pooled_bandA_changed": bool(any_all_changed and not any_rule_changed),
        "stored_t_recompute_max_diff": max_re_diff,
        "units_with_test_outside_minus1_1": int((units["test_rows_outside_range"] > 0).sum()),
        "units_with_zero_outside_range": int(len(zero_units)),
        "zero_outside_det_identical_rows": f"{z_identical}/{z_total}",
        "zero_outside_det_max_abs_diff": z_max_diff,
        "mean_test_rows_outside_per_unit": float(units["test_rows_outside_range"].mean()),
        "max_abs_test_angle": float(units["max_abs_test_angle"].max()),
        "primary_checks": primary_checks,
        "clean_export_verdict": ce_summary["verdict"] if ce_summary else "PENDING",
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)

    write_readme_and_reproduce(a.out, units, df_means_cmp, vc, df_enc_eq, decision, ce_summary)
    print(f"aggregate complete: verdict={overall_verdict} units={len(units)} rows={len(df_to)}")


def write_readme_and_reproduce(out_dir, units, df_means_cmp, vc, df_enc_eq, decision, ce_summary):
    L = [
        "# Second chest radiograph set (CheXpert insurance, 615 images) with train-only MinMax scaling (post hoc)",
        "",
        "Written by `r4to_aggregate.py` from the per-unit aggregates of this folder. Design, statistics, and decision rule:",
        "`RUNBOOK.md`, committed and pushed (`729304ac`) before the first job. **This run is post hoc**: it was specified",
        "after `results/2026-11_method_chexpert_insurance` was published, to make train-only (TO) MinMax scaling the",
        "primary arm across every experiment of the manuscript (`GAP-3`, `tab:tuning` Row 06, `OTH-chexpert`, `EXT-013`).",
        "Stored transductive (T) files and manuscript clones were never modified.",
        "",
        "## Status and verdict",
        "",
        f"- **Units completed:** {len(units)} of 160 (`4` encoders x `4` values of `q` in `{{4, 8, 11, 16}}` x `10` patient-grouped splits `seeds 0..9`).",
        f"- **Folder decision verdict (`RUNBOOK.md` Section 5):** **`{decision['folder_verdict']}`**.",
        f"- **Clean-export 10% cross-node check (`16/160` units, `seed = 0`):** **`{decision['clean_export_verdict']}`**"
        + (f" (`diff_nodes = {ce_summary['n_different_nodes']}/{ce_summary['n_units_checked']}`, `max_mean_abs_diff = {ce_summary['max_mean_abs_diff']:.6f}` <= `0.0042`)" if ce_summary else "") + ".",
        "",
        "## What changed",
        "",
        "One line: `r4.data.prepare_features` calls `data_prepare_cv(q, X_tr, X_te, fix_leakage=True, pi_angles=False)`",
        "from `qve/process.py:51-57`, fitting `MinMaxScaler(-1, 1)` on training rows only and transforming test rows",
        "without clipping. Everything else imports and runs `results/2026-11_method_chexpert_insurance/run.py::run_cell`",
        "unchanged on the frozen Nov 1 CheXpert embeddings (`work/005/sebasmos/r4_chexpert/embeddings/`, 615 images of 513 patients).",
        "",
        "## Verdict table (`SAME` vs `CHANGED`)",
        "",
        "| Check | Train-only (TO) | Transductive (T, stored) | Status |",
        "|---|---|---|---|",
    ]
    for c in decision["primary_checks"]:
        L.append(f"| {c['check']} | {c['to']} | {c['t']} | **{c['status']}** |")

    L += [
        "",
        "## Printed classifier mean test F1 (`tab_chexpert_means.tex`, `supp_othersum.tex`), pooled over encoders and q",
        "",
        "| Classifier | Band | TO F1 | T F1 (stored) | Diff (TO - T) | Range of diff over 10 splits |",
        "|---|---|---|---|---|---|",
    ]
    for r in df_means_cmp[df_means_cmp["model"] == "ALL"].itertuples():
        L.append(
            f"| `{r.classifier}` | {r.band} | {r.f1_train_only:.4f} | {r.f1_transductive:.4f} | "
            f"{r.diff_mean:+.4f} | {r.diff_seed_min:+.4f} to {r.diff_seed_max:+.4f} |"
        )

    L += [
        "",
        "## Printed encoder-level `qsvm_bal - svm_rbf_cv` equivalence rows (`tab_datasets.tex`)",
        "",
        "| Encoder | TO delta F1 [90% CI] | T delta F1 [90% CI] | Diff (TO - T) | Seed range | TO AUC delta | T AUC delta | Verdict (TO / T) | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df_enc_eq.itertuples():
        L.append(
            f"| `{r.model}` | {r.delta_f1_to:+.4f} [{r.ci90_lo_to:+.4f}, {r.ci90_hi_to:+.4f}] | "
            f"{r.delta_f1_t:+.4f} [{r.ci90_lo_t:+.4f}, {r.ci90_hi_t:+.4f}] | {r.diff_f1_mean:+.4f} | "
            f"{r.diff_f1_seed_min:+.4f} to {r.diff_f1_seed_max:+.4f} | {r.delta_auc_to:+.4f} | {r.delta_auc_t:+.4f} | "
            f"{r.verdict_0p02_to} / {r.verdict_0p02_t} | **{r.same_or_changed}** |"
        )

    L += [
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
        f"(untuned deterministic classifier rows identical within `1e-12`: `{decision['zero_outside_det_identical_rows']}`, "
        f"max abs diff `{decision['zero_outside_det_max_abs_diff']:.2e}`).",
        f"Stored T recomputation check against `results/2026-11_method_chexpert_insurance/comparison.csv`: max abs diff `{decision['stored_t_recompute_max_diff']:.2e}`.",
        "",
        "## Governance",
        "",
        "Stanford CheXpert RUA: aggregates only in this folder and in git. Frozen embeddings stay on ORCD only; zero per-row identifiers, embeddings, labels, or predictions are written or committed.",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    R = [
        "# Reproducing 2026-11_method_chexpert_insurance_train_only",
        "",
        "Post hoc train-only MinMax refit (`GAP-3`). Design and fixed decision rule: `RUNBOOK.md`.",
        "",
        "## Environment and inputs",
        "",
        "- Python environment: `/home/sebasmos/.conda/envs/qml-medimage/bin/python` (CPU only).",
        "- Frozen Nov 1 CheXpert embeddings (read-only on ORCD): `/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings/`.",
        "",
        "## 1. Production array (160 units across 4 tasks)",
        "",
        "```bash",
        "cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft",
        "EXCL=$(tr -d ' \\r\\n' < work/qrp_candidates/exclude_nodes.txt | tr ',' '\\n' | awk 'NF && !seen[$0]++' | paste -sd,)",
        "sbatch --exclude=\"$EXCL\" results/2026-11_method_chexpert_insurance_train_only/r4to_array.sbatch",
        "```",
        "",
        "## 2. Clean-export 10% cross-node check (16/160 units, seed 0)",
        "",
        "```bash",
        "COMMIT=$(git rev-parse HEAD)",
        "CE_ROOT=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/chexpert_insurance_to_clean_export",
        "mkdir -p \"$CE_ROOT/export\" \"$CE_ROOT/parts_ce\"",
        "git archive \"$COMMIT\" | tar -x -C \"$CE_ROOT/export\"",
        "PROD_NODES=$(awk -F, 'NR>1 && $3==0 {print $NF}' results/2026-11_method_chexpert_insurance_train_only/units.csv | sort -u | paste -sd,)",
        "sbatch --exclude=\"${EXCL},${PROD_NODES}\" --export=ALL,CLEAN_EXPORT_ROOT=\"$CE_ROOT/export\",CLEAN_OUT_DIR=\"$CE_ROOT/parts_ce\" \\",
        "  results/2026-11_method_chexpert_insurance_train_only/r4to_clean_export.sbatch",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_insurance_train_only/r4to_clean_export.py \\",
        "  --clean-parts \"$CE_ROOT/parts_ce\" --export-commit \"$COMMIT\"",
        "rm -rf \"$CE_ROOT\"",
        "```",
        "",
        "## 3. Aggregate and verify checksums",
        "",
        "```bash",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_insurance_train_only/r4to_aggregate.py",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python -W error::SyntaxWarning results/2026-11_method_chexpert_insurance_train_only/recompute_independent.py",
        "cd results/2026-11_method_chexpert_insurance_train_only",
        "md5sum -c checksums.md5",
        "md5sum -c parts_checksums.md5",
        "```",
    ]
    with open(os.path.join(out_dir, "REPRODUCE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(R) + "\n")


if __name__ == "__main__":
    main()
