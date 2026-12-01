#!/usr/bin/env python
"""
g2to_aggregate.py -- aggregate results/2026-11_method_chexpert_labels_train_only,
compare against stored transductive results/2026-11_method_chexpert_labels, evaluate the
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
T_DIR = os.path.join(REPO, "results", "2026-11_method_chexpert_labels")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("g2_orig_agg", os.path.join(T_DIR, "run.py"))
g2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g2)

ORIG_ALL_COLS = [
    "model", "q", "label", "seed", "null", "n_train", "n_test", "train_pos", "test_pos",
    "n_parquet", "n_nomatch", "n_uncertain", "n_rows", "n_pos", "pos_frac",
    "test_f1", "test_precision", "test_recall", "test_accuracy", "test_auc",
    "n_pred_pos", "collapse", "n_sv", "train_f1", "classifier", "fit_sec",
    "hyperparams", "kernel_sec",
]
ORIG_NULL_COLS = [c for c in ORIG_ALL_COLS if c != "kernel_sec"] + ["kernel_sec"]
S1_KEEP = [
    "label", "model", "q", "seed", "test_pos", "trained_test_f1", "untrained_test_f1",
    "trained_train_f1", "kta_train_before", "kta_train_after", "kta_val_before",
    "kta_val_after", "kta_test_before", "kta_test_after", "g_rbf_to_q_before",
    "g_rbf_to_q_after", "lr_selected", "best_step",
]
EXTRA_UNIT_COLS = ["prep", "test_rows_outside_range", "max_abs_test_angle", "max_abs_train_angle", "prod_node"]


def compute_s1_comparison(s1_df, main_df):
    main_q8 = main_df[main_df.q == 8].pivot_table(index=["label", "model", "seed"], columns="classifier", values="test_f1")
    srows = []
    for (label, model), grp in s1_df.groupby(["label", "model"]):
        grp = grp.sort_values("seed")
        seeds = grp.seed.to_numpy()
        tr, un = grp.trained_test_f1.to_numpy(), grp.untrained_test_f1.to_numpy()
        for bname, base in [
            ("svm_linear_bal", main_q8.loc[(label, model)].loc[seeds, "svm_linear_bal"].to_numpy()),
            ("svm_rbf_bal", main_q8.loc[(label, model)].loc[seeds, "svm_rbf_bal"].to_numpy()),
            ("qsvm_untrained_s1", un),
        ]:
            sm = g2.stats.paired_summary(tr, base)
            srows.append({
                "label": label,
                "model": model,
                "baseline": bname,
                "n_seeds": len(seeds),
                "trained_mean": float(tr.mean()),
                "base_mean": float(base.mean()),
                "kta_val_before": float(grp.kta_val_before.mean()),
                "kta_val_after": float(grp.kta_val_after.mean()),
                "kta_test_before": float(grp.kta_test_before.mean()),
                "kta_test_after": float(grp.kta_test_after.mean()),
                "g_before": float(grp.g_rbf_to_q_before.mean()),
                "g_after": float(grp.g_rbf_to_q_after.mean()),
                **sm,
            })
    return pd.DataFrame(srows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--parts-null", default=os.path.join(HERE, "parts_null"))
    ap.add_argument("--parts-s1", default=os.path.join(HERE, "parts_s1"))
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--write-s1-labels-only", action="store_true",
                    help="compute top3.json and s1_labels.txt from q=8 geometry parts once q=8 core finishes")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.out, "testable.json")))
    labels = meta["testable"]

    if a.write_s1_labels_only:
        geo_q8_files = sorted(glob.glob(os.path.join(a.parts, "geo_*_q8_*.csv")))
        assert len(geo_q8_files) == 18, f"expected 18 q=8 geo files, got {len(geo_q8_files)}"
        geo8 = pd.concat([pd.read_csv(f) for f in geo_q8_files], ignore_index=True)
        r8 = geo8[geo8.q == 8].groupby("label").r_ratio.mean().sort_values(ascending=False)
        top3_to = list(r8.index[:3])
        top3_t = json.load(open(os.path.join(T_DIR, "top3.json")))["top3"]
        union_labels = list(dict.fromkeys(top3_t + top3_to))
        with open(os.path.join(a.out, "s1_labels.txt"), "w", encoding="utf-8") as fh:
            for lbl in union_labels:
                fh.write(lbl + "\n")
        print(f"top3_to={top3_to} top3_t={top3_t} union={union_labels}")
        return

    res_files = sorted(f for f in glob.glob(os.path.join(a.parts, "*_q*.csv"))
                       if not os.path.basename(f).startswith(("geo_", "null_")))
    geo_files = sorted(glob.glob(os.path.join(a.parts, "geo_*.csv")))
    null_files = sorted(glob.glob(os.path.join(a.parts_null, "null_*_q*.csv")))
    assert len(res_files) == 54 and len(geo_files) == 54 and len(null_files) == 54, (
        len(res_files), len(geo_files), len(null_files)
    )

    raw_df = pd.concat([pd.read_csv(f) for f in res_files], ignore_index=True)
    assert len(raw_df) == 2700, len(raw_df)
    units_core = (raw_df[["model", "q", "label", "seed"] + [c for c in EXTRA_UNIT_COLS if c in raw_df.columns]]
                  .drop_duplicates(["model", "q", "label", "seed"])
                  .sort_values(["model", "q", "label", "seed"])
                  .reset_index(drop=True))
    assert len(units_core) == 540, len(units_core)
    units_core.to_csv(os.path.join(a.out, "units_core.csv"), index=False)

    df_to = raw_df[[c for c in ORIG_ALL_COLS if c in raw_df.columns]].copy()
    df_to.to_csv(os.path.join(a.out, "all_results.csv"), index=False)

    geo_raw = pd.concat([pd.read_csv(f) for f in geo_files], ignore_index=True)
    geo = geo_raw.drop(columns=[c for c in ["prep", "prod_node"] if c in geo_raw.columns])
    lg = geo.groupby(["label", "model", "q"]).agg(
        pos_frac=("pos_frac", "mean"),
        test_pos=("test_pos", "mean"),
        g_rbf_to_q=("g_rbf_to_q", "mean"),
        g_q_to_rbf=("g_q_to_rbf", "mean"),
        s_Q=("s_Q", "mean"),
        s_RBF=("s_RBF", "mean"),
        kta_Q=("kta_Q", "mean"),
        kta_RBF=("kta_RBF", "mean"),
        r_ratio=("r_ratio", "mean"),
        n_seeds=("seed", "count"),
    ).reset_index()
    lg["sQ_over_sRBF"] = lg.s_Q / lg.s_RBF
    lg.to_csv(os.path.join(a.out, "label_geometry.csv"), index=False)

    r8 = geo[geo.q == 8].groupby("label").r_ratio.mean().sort_values(ascending=False)
    top3_to = list(r8.index[:3])
    json.dump({"r_mean_q8": r8.to_dict(), "top3": top3_to}, open(os.path.join(a.out, "top3.json"), "w"), indent=1)

    comp_to = g2.compare(df_to, g2.QSVMS, g2.BASELINES + ["svm_rbf_cv"], labels)
    comp_to.to_csv(os.path.join(a.out, "comparison.csv"), index=False)
    cell_to = df_to.groupby(["model", "q", "label", "classifier"]).test_f1.mean().unstack("classifier")
    cell_to.reset_index().to_csv(os.path.join(a.out, "cell_means.csv"), index=False)

    # Null
    raw_nd = pd.concat([pd.read_csv(f) for f in null_files], ignore_index=True)
    assert len(raw_nd) == 1620, len(raw_nd)
    units_null = (raw_nd[["model", "q", "label", "seed"] + [c for c in EXTRA_UNIT_COLS if c in raw_nd.columns]]
                  .drop_duplicates(["model", "q", "label", "seed"])
                  .sort_values(["model", "q", "label", "seed"])
                  .reset_index(drop=True))
    assert len(units_null) == 540, len(units_null)
    units_null.to_csv(os.path.join(a.out, "units_null.csv"), index=False)

    nd_to = raw_nd[[c for c in ORIG_NULL_COLS if c in raw_nd.columns]].copy()
    nd_to.to_csv(os.path.join(a.out, "null_results.csv"), index=False)
    nc_to = g2.compare(nd_to, ["qsvm_bal"], g2.BASELINES, labels)
    nc_to.to_csv(os.path.join(a.out, "null_comparison.csv"), index=False)

    # S1
    sfiles = sorted(glob.glob(os.path.join(a.parts_s1, "*", "main_*_q8_s*.csv")))
    assert len(sfiles) >= 45, f"expected >=45 s1 files, got {len(sfiles)}"
    s_rows = []
    for f in sfiles:
        s = pd.read_csv(f)
        s["label"] = next(l for l in g2.FINDINGS if g2.slug(l) == os.path.basename(os.path.dirname(f)))
        s_rows.append(s)
    s1_raw = pd.concat(s_rows, ignore_index=True).sort_values(["label", "model", "q", "seed"]).reset_index(drop=True)
    units_s1 = s1_raw[["label", "model", "q", "seed"] + [c for c in [
        "prep", "test_rows_outside_range", "val_rows_outside_range", "max_abs_test_angle", "max_abs_val_angle", "max_abs_train_angle", "prod_node"
    ] if c in s1_raw.columns]].copy()
    units_s1.to_csv(os.path.join(a.out, "units_s1.csv"), index=False)

    s1_to = s1_raw[[c for c in S1_KEEP if c in s1_raw.columns]].copy()
    s1_to.to_csv(os.path.join(a.out, "s1_trained_results.csv"), index=False)
    sc_to = compute_s1_comparison(s1_to, df_to)
    sc_to.to_csv(os.path.join(a.out, "s1_comparison.csv"), index=False)

    # Stored T comparison
    df_t = pd.read_csv(os.path.join(T_DIR, "all_results.csv"))
    comp_t = pd.read_csv(os.path.join(T_DIR, "comparison.csv"))
    nc_t = pd.read_csv(os.path.join(T_DIR, "null_comparison.csv"))
    sc_t = pd.read_csv(os.path.join(T_DIR, "s1_comparison.csv"))
    s1_t = pd.read_csv(os.path.join(T_DIR, "s1_trained_results.csv"))

    comp_t_re = g2.compare(df_t, g2.QSVMS, g2.BASELINES + ["svm_rbf_cv"], labels)
    max_re_diff = float(np.abs(comp_t["delta_mean"].to_numpy() - comp_t_re["delta_mean"].to_numpy()).max())
    assert max_re_diff < 1e-12, max_re_diff

    # Favourable combinations (primary rule)
    fav_b1_to = g2.favourable(comp_to, "qsvm_bal")
    fav_b1_t = g2.favourable(comp_t, "qsvm_bal")
    fav_b025_to = g2.favourable(comp_to, "qsvm_bal_b0.25")
    fav_b025_t = g2.favourable(comp_t, "qsvm_bal_b0.25")
    fav_null_to = g2.favourable(nc_to, "qsvm_bal")
    fav_null_t = g2.favourable(nc_t, "qsvm_bal")

    # tab_findings_main.tex (6 finding labels: svm_rbf_cv vs qsvm_bal, test_f1 & test_auc)
    piv_f1_to = df_to.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_f1")
    piv_f1_t = df_t.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_f1")
    piv_auc_to = df_to.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_auc")
    piv_auc_t = df_t.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_auc")

    mrows = []
    for lbl in labels:
        f_to = piv_f1_to.loc[lbl]
        f_t = piv_f1_t.loc[lbl]
        a_to = piv_auc_to.loc[lbl]
        a_t = piv_auc_t.loc[lbl]

        d_f1_to_s = (f_to["qsvm_bal"] - f_to["svm_rbf_cv"]).groupby("seed").mean()
        d_f1_t_s = (f_t["qsvm_bal"] - f_t["svm_rbf_cv"]).groupby("seed").mean()
        dd_f1 = (d_f1_to_s - d_f1_t_s).to_numpy(float)

        d_auc_to_s = (a_to["qsvm_bal"] - a_to["svm_rbf_cv"]).groupby("seed").mean()
        d_auc_t_s = (a_t["qsvm_bal"] - a_t["svm_rbf_cv"]).groupby("seed").mean()
        dd_auc = (d_auc_to_s - d_auc_t_s).to_numpy(float)

        is_fav_to = int(fav_b1_to[fav_b1_to.label == lbl]["favourable"].max()) > 0
        is_fav_t = int(fav_b1_t[fav_b1_t.label == lbl]["favourable"].max()) > 0
        v_to = "ahead" if is_fav_to else "inconclusive"
        v_t = "ahead" if is_fav_t else "inconclusive"

        mrows.append({
            "label": lbl,
            "rbf_cv_f1_to": float(f_to["svm_rbf_cv"].mean()),
            "qsvm_bal_f1_to": float(f_to["qsvm_bal"].mean()),
            "delta_f1_to": float(d_f1_to_s.mean()),
            "rbf_cv_f1_t": float(f_t["svm_rbf_cv"].mean()),
            "qsvm_bal_f1_t": float(f_t["qsvm_bal"].mean()),
            "delta_f1_t": float(d_f1_t_s.mean()),
            "diff_f1_mean": float(dd_f1.mean()),
            "diff_f1_seed_min": float(dd_f1.min()),
            "diff_f1_seed_max": float(dd_f1.max()),
            "rbf_cv_auc_to": float(a_to["svm_rbf_cv"].mean()),
            "qsvm_bal_auc_to": float(a_to["qsvm_bal"].mean()),
            "delta_auc_to": float(d_auc_to_s.mean()),
            "rbf_cv_auc_t": float(a_t["svm_rbf_cv"].mean()),
            "qsvm_bal_auc_t": float(a_t["qsvm_bal"].mean()),
            "delta_auc_t": float(d_auc_t_s.mean()),
            "diff_auc_mean": float(dd_auc.mean()),
            "diff_auc_seed_min": float(dd_auc.min()),
            "diff_auc_seed_max": float(dd_auc.max()),
            "verdict_to": v_to,
            "verdict_t": v_t,
            "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
        })
    df_main_tbl = pd.DataFrame(mrows)
    df_main_tbl.to_csv(os.path.join(a.out, "variant_comparison_main_table.csv"), index=False)

    # Cell-by-cell 324 core contrasts
    cm = comp_to.merge(comp_t, on=["model", "q", "label", "qsvm", "baseline"], suffixes=("_to", "_t"))
    vrows = []
    for r in cm.itertuples():
        d_to_s = piv_f1_to.loc[(r.label, r.model, r.q), r.qsvm] - piv_f1_to.loc[(r.label, r.model, r.q), r.baseline]
        d_t_s = piv_f1_t.loc[(r.label, r.model, r.q), r.qsvm] - piv_f1_t.loc[(r.label, r.model, r.q), r.baseline]
        dd = (d_to_s - d_t_s).to_numpy(float)
        v_to = "ahead" if int(r.sig_to) == 1 else "not ahead"
        v_t = "ahead" if int(r.sig_t) == 1 else "not ahead"
        vrows.append({
            "model": r.model,
            "q": int(r.q),
            "label": r.label,
            "qsvm": r.qsvm,
            "baseline": r.baseline,
            "n_seeds": int(r.n_seeds_to),
            "qsvm_mean_to": float(r.qsvm_mean_to),
            "qsvm_mean_t": float(r.qsvm_mean_t),
            "base_mean_to": float(r.base_mean_to),
            "base_mean_t": float(r.base_mean_t),
            "delta_to": float(r.delta_mean_to),
            "delta_t": float(r.delta_mean_t),
            "diff_mean": float(dd.mean()),
            "diff_seed_min": float(dd.min()),
            "diff_seed_max": float(dd.max()),
            "p_sf_holm_to": float(r.p_sf_holm_to),
            "p_sf_holm_t": float(r.p_sf_holm_t),
            "p_boot_holm_to": float(r.p_boot_holm_to),
            "p_boot_holm_t": float(r.p_boot_holm_t),
            "sig_to": int(r.sig_to),
            "sig_t": int(r.sig_t),
            "verdict_to": v_to,
            "verdict_t": v_t,
            "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
        })
    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    # S1 comparison TO vs T (on the 3 stored T labels)
    sc_m = sc_to.merge(sc_t, on=["label", "model", "baseline"], suffixes=("_to", "_t"))
    sc_m["diff_delta_mean"] = sc_m["delta_mean_to"] - sc_m["delta_mean_t"]
    sc_m.to_csv(os.path.join(a.out, "variant_comparison_s1.csv"), index=False)

    # Zero-outside-range deterministic check on core untuned classifiers
    zero_units = units_core[units_core["test_rows_outside_range"] == 0][["model", "q", "label", "seed"]]
    det_clfs = ["qsvm_bal", "qsvm_bal_b0.25", "svm_linear_bal", "svm_rbf_bal"]
    if len(zero_units):
        zm = (df_to[df_to.classifier.isin(det_clfs)]
              .merge(zero_units, on=["model", "q", "label", "seed"])
              .merge(df_t[df_t.classifier.isin(det_clfs)], on=["model", "q", "label", "seed", "classifier"], suffixes=("_to", "_t")))
        z_max_diff = float((zm["test_f1_to"] - zm["test_f1_t"]).abs().max())
        z_ident = int(((zm["test_f1_to"] - zm["test_f1_t"]).abs() <= 1e-12).sum())
        z_tot = int(len(zm))
    else:
        z_max_diff, z_ident, z_tot = 0.0, 0, 0

    n_main_changed = int((df_main_tbl["same_or_changed"] == "CHANGED").sum())
    vc_b1 = vc[vc["qsvm"] == "qsvm_bal"]
    n_b1_cell_changed = int((vc_b1["same_or_changed"] == "CHANGED").sum())
    n_all_cell_changed = int((vc["same_or_changed"] == "CHANGED").sum())
    fav_b025_changed = int(fav_b025_to["favourable"].sum()) != int(fav_b025_t["favourable"].sum())

    folder_verdict = "CHANGED" if (n_main_changed > 0 or n_b1_cell_changed > 0 or fav_b025_changed) else "SAME"

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    ce_summary = json.load(open(ce_path)) if os.path.exists(ce_path) else None

    sig_summary_to = {
        f"{q}_{b}": int(g["sig_to"].sum()) for (q, b), g in vc.groupby(["qsvm", "baseline"])
    }
    sig_summary_t = {
        f"{q}_{b}": int(g["sig_t"].sum()) for (q, b), g in vc.groupby(["qsvm", "baseline"])
    }

    decision = {
        "folder": "results/2026-11_method_chexpert_labels_train_only",
        "gap_id": "GAP-2b",
        "post_hoc": True,
        "n_units_core": int(len(units_core)),
        "n_units_null": int(len(units_null)),
        "n_units_s1": int(len(units_s1)),
        "folder_verdict": folder_verdict,
        "favourable_b1_to": int(fav_b1_to["favourable"].sum()),
        "favourable_b1_t": int(fav_b1_t["favourable"].sum()),
        "favourable_b025_to": int(fav_b025_to["favourable"].sum()),
        "favourable_b025_t": int(fav_b025_t["favourable"].sum()),
        "favourable_null_to": int(fav_null_to["favourable"].sum()),
        "favourable_null_t": int(fav_null_t["favourable"].sum()),
        "null_holm_sig_to": int(nc_to["sig"].sum()),
        "null_holm_sig_t": int(nc_t["sig"].sum()),
        "top3_q8_to": top3_to,
        "top3_q8_t": json.load(open(os.path.join(T_DIR, "top3.json")))["top3"],
        "main_table_verdict_changes": n_main_changed,
        "qsvm_bal_cell_verdict_changes_162": n_b1_cell_changed,
        "all_core_cell_verdict_changes_324": n_all_cell_changed,
        "changed_cell_rows": vc[vc["same_or_changed"] == "CHANGED"][
            ["model", "q", "label", "qsvm", "baseline", "delta_to", "delta_t", "p_sf_holm_to", "p_sf_holm_t", "p_boot_holm_to", "p_boot_holm_t", "verdict_to", "verdict_t"]
        ].to_dict(orient="records"),
        "holm_sig_counts_to": sig_summary_to,
        "holm_sig_counts_t": sig_summary_t,
        "stored_t_recompute_max_diff": max_re_diff,
        "units_with_test_outside_minus1_1": int((units_core["test_rows_outside_range"] > 0).sum()),
        "units_with_zero_outside_range": int(len(zero_units)),
        "zero_outside_det_identical_rows": f"{z_ident}/{z_tot}",
        "zero_outside_det_max_abs_diff": z_max_diff,
        "mean_test_rows_outside_per_unit": float(units_core["test_rows_outside_range"].mean()),
        "max_abs_test_angle": float(units_core["max_abs_test_angle"].max()),
        "clean_export_verdict": ce_summary["verdict"] if ce_summary else "PENDING",
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)

    write_summary_readme_reproduce(a.out, df_main_tbl, vc, sc_m, units_core, units_s1, decision, ce_summary)
    print(f"aggregate complete: verdict={folder_verdict} b1_cell_changes={n_b1_cell_changed} all_cell_changes={n_all_cell_changed}")


def write_summary_readme_reproduce(out_dir, df_main_tbl, vc, sc_m, units_core, units_s1, decision, ce_summary):
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# G2 train-only summary: six CheXpert finding labels\n\n"
            + df_main_tbl.round(4).to_markdown(index=False)
            + "\n"
        )

    L = [
        "# Six CheXpert chest finding labels (1-rep QSVM, null, and S1) with train-only MinMax scaling (post hoc)",
        "",
        "Written by `g2to_aggregate.py` from the per-unit aggregates of this folder. Design, statistics, and decision rule:",
        "`RUNBOOK.md`, committed and pushed (`729304ac`) before the first job. **This run is post hoc**: it was specified",
        "after `results/2026-11_method_chexpert_labels` was published, to make train-only (TO) MinMax scaling the primary",
        "arm across every experiment in the manuscript (`GAP-2b`, `tab:tuning` Row 05b, `T3-findings-1r`, `EXT-010`).",
        "Stored transductive (T) files and manuscript clones were never modified.",
        "",
        "## Status and verdict",
        "",
        f"- **Units completed:** `{decision['n_units_core']}/540` core + `{decision['n_units_null']}/540` permuted-label null + `{decision['n_units_s1']}` S1 trained-kernel runs.",
        f"- **Folder decision verdict (`RUNBOOK.md` Section 5):** **`{decision['folder_verdict']}`**.",
        f"- **Primary quantum-favourable `(label, q)` combinations:** `qsvm_bal` TO `{decision['favourable_b1_to']}/18` vs T `{decision['favourable_b1_t']}/18` (`0/6` labels ahead); `qsvm_bal_b0.25` TO `{decision['favourable_b025_to']}/18` vs T `{decision['favourable_b025_t']}/18`.",
        f"- **Cell-level Holm verdicts (`54` cells per baseline):** `qsvm_bal` changes `{decision['qsvm_bal_cell_verdict_changes_162']}/162` (`all core 324`: `{decision['all_core_cell_verdict_changes_324']}/324`).",
        f"- **Clean-export 10% cross-node check:** **`{decision['clean_export_verdict']}`**"
        + (f" (`diff_nodes = {ce_summary['n_different_nodes']}/{ce_summary['n_units_checked']}`, `max_mean_abs_diff = {ce_summary['max_mean_abs_diff']:.6f}` <= `0.0042`)" if ce_summary else "") + ".",
        "",
        "## What changed",
        "",
        "One line in each stage: `data_prepare_cv(q, X_tr, X_te, fix_leakage=True, pi_angles=False)` (`qve/process.py:51-57`)",
        "for core and null, and `MinMaxScaler(-1, 1).fit(A)` on training PCA features `A` only in S1 `prep3`, with test",
        "and validation angles never clipped. All classifiers, grids, splits, and seeds are imported unchanged.",
        "",
        "## Main-text finding-labels table (`tab_findings_main.tex`, `svm_rbf_cv` vs `qsvm_bal`): TO vs T",
        "",
        "| Finding label | TO Tuned RBF F1 | TO QSVM F1 | TO delta F1 | T delta F1 | Diff F1 (TO - T) | Seed range (F1 diff) | TO delta AUC | T delta AUC | Verdict (TO / T) | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df_main_tbl.itertuples():
        L.append(
            f"| {r.label} | {r.rbf_cv_f1_to:.4f} | {r.qsvm_bal_f1_to:.4f} | {r.delta_f1_to:+.4f} | "
            f"{r.delta_f1_t:+.4f} | {r.diff_f1_mean:+.4f} | {r.diff_f1_seed_min:+.4f} to {r.diff_f1_seed_max:+.4f} | "
            f"{r.delta_auc_to:+.4f} | {r.delta_auc_t:+.4f} | {r.verdict_to} / {r.verdict_t} | **{r.same_or_changed}** |"
        )

    L += [
        "",
        "## Cell-level Holm-significant counts (`54` cells per pair)",
        "",
        "| QSVM arm | Baseline | TO Holm-sig cells | T Holm-sig cells | TO mean delta F1 | T mean delta F1 | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for (qarm, base), grp in vc.groupby(["qsvm", "baseline"], sort=False):
        s_to = int(grp["sig_to"].sum())
        s_t = int(grp["sig_t"].sum())
        n_chg = int((grp["same_or_changed"] == "CHANGED").sum())
        L.append(
            f"| `{qarm}` | `{base}` | {s_to}/54 | {s_t}/54 | {grp['delta_to'].mean():+.4f} | "
            f"{grp['delta_t'].mean():+.4f} | **{'SAME' if n_chg == 0 else f'CHANGED ({n_chg} cells)'}** |"
        )

    if decision["changed_cell_rows"]:
        L += ["", "### Individual cell verdict changes", ""]
        for cr in decision["changed_cell_rows"]:
            L.append(
                f"- `{cr['model']}` `q={cr['q']}` `{cr['label']}` (`{cr['qsvm']}` vs `{cr['baseline']}`): "
                f"T `{cr['verdict_t']}` (`delta={cr['delta_t']:+.4f}`, `p_sf_holm={cr['p_sf_holm_t']:.4f}`, `p_boot_holm={cr['p_boot_holm_t']:.4f}`) -> "
                f"TO `{cr['verdict_to']}` (`delta={cr['delta_to']:+.4f}`, `p_sf_holm={cr['p_sf_holm_to']:.4f}`, `p_boot_holm={cr['p_boot_holm_to']:.4f}`)"
            )

    L += [
        "",
        "## Permuted-label null and S1 trained kernel",
        "",
        f"- **Permuted-label null (`540` units):** quantum-favourable `(label, q)` combinations TO `{decision['favourable_null_to']}/18` vs T `{decision['favourable_null_t']}/18`; single-baseline Holm-significant cells TO `{decision['null_holm_sig_to']}/108` vs T `{decision['null_holm_sig_t']}/108`.",
        f"- **Top-3 labels by mean `r` at `q = 8`:** TO `{decision['top3_q8_to']}` vs stored T `{decision['top3_q8_t']}`.",
        f"- **S1 trained kernel (`q = 8`, seeds `0..4`):** mean `trained - svm_rbf_bal` delta F1 across 9 `(label, encoder)` cells: TO `{sc_m[sc_m.baseline == 'svm_rbf_bal']['delta_mean_to'].mean():+.4f}` vs T `{sc_m[sc_m.baseline == 'svm_rbf_bal']['delta_mean_t'].mean():+.4f}`; vs `svm_linear_bal`: TO `{sc_m[sc_m.baseline == 'svm_linear_bal']['delta_mean_to'].mean():+.4f}` vs T `{sc_m[sc_m.baseline == 'svm_linear_bal']['delta_mean_t'].mean():+.4f}`.",
        "",
        "## Angle-range diagnostics per encoder (core 540 units)",
        "",
        "| Encoder | Units | Units with test row outside [-1, 1] | Mean test rows outside per unit | Max abs test angle |",
        "|---|---|---|---|---|",
    ]
    for m, g in units_core.groupby("model"):
        L.append(
            f"| `{m}` | {len(g)} | {int((g['test_rows_outside_range'] > 0).sum())} | "
            f"{g['test_rows_outside_range'].mean():.2f} | {g['max_abs_test_angle'].max():.4f} |"
        )
    L += [
        "",
        f"Units with zero test rows outside `[-1, 1]`: {decision['units_with_zero_outside_range']} of {len(units_core)} "
        f"(untuned deterministic rows identical within `1e-12`: `{decision['zero_outside_det_identical_rows']}`, "
        f"max abs diff `{decision['zero_outside_det_max_abs_diff']:.2e}`).",
        f"Stored T recomputation check: max abs diff `{decision['stored_t_recompute_max_diff']:.2e}`.",
        "",
        "## Governance",
        "",
        "PhysioNet DUA: aggregates only in this folder and in git; `study_id` and `subject_id` are used in memory for the join only and never written or committed.",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    R = [
        "# Reproducing 2026-11_method_chexpert_labels_train_only",
        "",
        "Post hoc train-only MinMax refit (`GAP-2b`). Design and fixed decision rule: `RUNBOOK.md`.",
        "",
        "## Environment and inputs",
        "",
        "- Python environment: `/home/sebasmos/.conda/envs/qml-medimage/bin/python` (CPU only).",
        "- MIMIC-CXR type-9 20-seed parquets and CheXpert 14-finding table (read-only on ORCD).",
        "",
        "## 1. Counts, core, null, and S1 production jobs",
        "",
        "```bash",
        "cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft",
        "EXCL=$(tr -d ' \\r\\n' < work/qrp_candidates/exclude_nodes.txt | tr ',' '\\n' | awk 'NF && !seen[$0]++' | paste -sd,)",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_labels_train_only/g2to_run.py counts --seeds 0-4",
        "sbatch --exclude=\"$EXCL\" results/2026-11_method_chexpert_labels_train_only/g2to_core_array.sbatch",
        "sbatch --exclude=\"$EXCL\" results/2026-11_method_chexpert_labels_train_only/g2to_null_array.sbatch",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_labels_train_only/g2to_aggregate.py --write-s1-labels-only",
        "sbatch --exclude=\"$EXCL\" results/2026-11_method_chexpert_labels_train_only/g2to_s1_array.sbatch",
        "```",
        "",
        "## 2. Clean-export 10% cross-node check (54 core + 54 null + 9 S1 = 117 units, seed 0)",
        "",
        "```bash",
        "COMMIT=$(git rev-parse HEAD)",
        "CE_ROOT=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/chexpert_labels_to_clean_export",
        "mkdir -p \"$CE_ROOT/export\" \"$CE_ROOT/parts_ce\" \"$CE_ROOT/parts_null_ce\" \"$CE_ROOT/parts_s1_ce\"",
        "git archive \"$COMMIT\" -- qml_exact qve/process.py results/2026-11_method_chexpert_labels/run.py results/2026-11_method_trained_kernel/run.py results/2026-11_method_chexpert_labels_train_only | tar -x -C \"$CE_ROOT/export\"",
        "PROD_NODES=$(awk -F, 'NR>1 && $4==0 {print $NF}' results/2026-11_method_chexpert_labels_train_only/units_core.csv results/2026-11_method_chexpert_labels_train_only/units_null.csv results/2026-11_method_chexpert_labels_train_only/units_s1.csv | sort -u | paste -sd,)",
        "sbatch --exclude=\"${EXCL},${PROD_NODES}\" --export=ALL,CLEAN_EXPORT_ROOT=\"$CE_ROOT/export\",CLEAN_OUT_CORE=\"$CE_ROOT/parts_ce\",CLEAN_OUT_NULL=\"$CE_ROOT/parts_null_ce\",CLEAN_OUT_S1=\"$CE_ROOT/parts_s1_ce\" \\",
        "  results/2026-11_method_chexpert_labels_train_only/g2to_clean_export.sbatch",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_labels_train_only/g2to_clean_export.py \\",
        "  --clean-core \"$CE_ROOT/parts_ce\" --clean-null \"$CE_ROOT/parts_null_ce\" --clean-s1 \"$CE_ROOT/parts_s1_ce\" --export-commit \"$COMMIT\"",
        "rm -rf \"$CE_ROOT\"",
        "```",
        "",
        "## 3. Aggregate and verify checksums",
        "",
        "```bash",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_labels_train_only/g2to_aggregate.py",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python -W error::SyntaxWarning results/2026-11_method_chexpert_labels_train_only/recompute_independent.py",
        "cd results/2026-11_method_chexpert_labels_train_only",
        "md5sum -c checksums.md5",
        "md5sum -c parts_checksums.md5",
        "```",
    ]
    with open(os.path.join(out_dir, "REPRODUCE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(R) + "\n")


if __name__ == "__main__":
    main()
