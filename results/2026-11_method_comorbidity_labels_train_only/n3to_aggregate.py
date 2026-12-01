#!/usr/bin/env python
"""
n3to_aggregate.py -- aggregate results/2026-11_method_comorbidity_labels_train_only,
compare against stored transductive results/2026-11_method_comorbidity_labels, evaluate the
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
T_DIR = os.path.join(REPO, "results", "2026-11_method_comorbidity_labels")
G2_TO_DIR = os.path.join(REPO, "results", "2026-11_method_chexpert_labels_train_only")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("n3_orig_agg", os.path.join(T_DIR, "run.py"))
n3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n3)

ORIG_ALL_COLS = [
    "model", "q", "label", "seed", "null", "n_train", "n_test", "train_pos", "test_pos",
    "n_parquet", "n_nomatch", "n_uncertain", "n_rows", "n_pos", "pos_frac",
    "test_f1", "test_precision", "test_recall", "test_accuracy", "test_auc",
    "n_pred_pos", "collapse", "n_sv", "train_f1", "classifier", "fit_sec",
    "hyperparams", "kernel_sec",
]
EXTRA_UNIT_COLS = ["prep", "test_rows_outside_range", "max_abs_test_angle", "max_abs_train_angle", "prod_node"]


def holm_stable(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        adj[idx] = run
    return adj


def census_counts(comp_df):
    """Exact lead_census.py two-sided Holm rule per (qsvm, baseline) family of 27 rows."""
    d = comp_df.copy()
    d["p_holm_two_27"] = d.groupby(["qsvm", "baseline"])["p_signflip_two_sided"].transform(
        lambda s: holm_stable(s.to_numpy())
    )
    untuned = d[d["baseline"].isin(["svm_linear_bal", "svm_rbf_bal"])]
    tuned = d[d["baseline"] == "svm_rbf_cv"]
    return {
        "untuned_108_ahead": int(((untuned["delta_mean"] > 0) & (untuned["p_holm_two_27"] < 0.05)).sum()),
        "untuned_108_behind": int(((untuned["delta_mean"] < 0) & (untuned["p_holm_two_27"] < 0.05)).sum()),
        "tuned_54_ahead": int(((tuned["delta_mean"] > 0) & (tuned["p_holm_two_27"] < 0.05)).sum()),
        "tuned_54_behind": int(((tuned["delta_mean"] < 0) & (tuned["p_holm_two_27"] < 0.05)).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--parts-null", default=os.path.join(HERE, "parts_null"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.out, "testable.json")))
    labels = meta["testable"]

    res_files = sorted(f for f in glob.glob(os.path.join(a.parts, "*_q*.csv"))
                       if not os.path.basename(f).startswith(("geo_", "null_")))
    geo_files = sorted(glob.glob(os.path.join(a.parts, "geo_*.csv")))
    null_files = sorted(glob.glob(os.path.join(a.parts_null, "null_*_q*.csv")))
    assert len(res_files) == 27 and len(geo_files) == 27 and len(null_files) == 27, (
        len(res_files), len(geo_files), len(null_files)
    )

    raw_df = pd.concat([pd.read_csv(f) for f in res_files], ignore_index=True)
    assert len(raw_df) == 1350, len(raw_df)
    units_core = (raw_df[["model", "q", "label", "seed"] + [c for c in EXTRA_UNIT_COLS if c in raw_df.columns]]
                  .drop_duplicates(["model", "q", "label", "seed"])
                  .sort_values(["model", "q", "label", "seed"])
                  .reset_index(drop=True))
    assert len(units_core) == 270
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

    comp_to = n3.compare(df_to, n3.QSVMS, n3.BASELINES + ["svm_rbf_cv"], labels)
    comp_to.to_csv(os.path.join(a.out, "comparison.csv"), index=False)
    cell_to = df_to.groupby(["model", "q", "label", "classifier"]).test_f1.mean().unstack("classifier")
    cell_to.reset_index().to_csv(os.path.join(a.out, "cell_means.csv"), index=False)

    # Interaction order vs G2 TO single-finding components
    g2_to_all = os.path.join(G2_TO_DIR, "all_results.csv")
    if os.path.exists(g2_to_all):
        g2_df = pd.read_csv(g2_to_all)[["model", "q", "label", "seed", "classifier", "test_f1"]]
        g2_df = g2_df[g2_df["classifier"].isin(["qsvm_bal", "svm_rbf_bal", "svm_linear_bal"])].copy()
        g2_df.to_csv(os.path.join(a.out, "g2_component_f1.csv"), index=False)
        gp = g2_df.pivot_table(index=["model", "q", "label", "seed"], columns="classifier", values="test_f1")
        gap2 = (gp["qsvm_bal"] - gp["svm_rbf_bal"]).groupby(["model", "q", "label"]).mean()
        gap2l = (gp["qsvm_bal"] - gp["svm_linear_bal"]).groupby(["model", "q", "label"]).mean()
        cp = df_to.pivot_table(index=["model", "q", "label", "seed"], columns="classifier", values="test_f1")
        gapc = (cp["qsvm_bal"] - cp["svm_rbf_bal"]).groupby(["model", "q", "label"]).mean()
        gapcl = (cp["qsvm_bal"] - cp["svm_linear_bal"]).groupby(["model", "q", "label"]).mean()
        irows = []
        for l in labels:
            comps = n3.COMPOSITES[l][0]
            have = [c for c in comps if c in set(g2_df.label)]
            for m in n3.ENCODERS:
                for q in n3.QS:
                    if (m, q, l) not in gapc.index or not have:
                        continue
                    ga = float(np.mean([gap2.loc[(m, q, c)] for c in have if (m, q, c) in gap2.index]))
                    gb = float(np.mean([gap2l.loc[(m, q, c)] for c in have if (m, q, c) in gap2l.index]))
                    irows.append({
                        "label": l,
                        "order": len(comps),
                        "n_components_used": len(have),
                        "model": m,
                        "q": q,
                        "gap_rbf_composite": float(gapc.loc[(m, q, l)]),
                        "gap_rbf_components": ga,
                        "diff_rbf": float(gapc.loc[(m, q, l)] - ga),
                        "gap_lin_composite": float(gapcl.loc[(m, q, l)]),
                        "gap_lin_components": gb,
                        "diff_lin": float(gapcl.loc[(m, q, l)] - gb),
                    })
        pd.DataFrame(irows).to_csv(os.path.join(a.out, "interaction_order.csv"), index=False)

    # Null
    raw_nd = pd.concat([pd.read_csv(f) for f in null_files], ignore_index=True)
    assert len(raw_nd) == 810, len(raw_nd)
    units_null = (raw_nd[["model", "q", "label", "seed"] + [c for c in EXTRA_UNIT_COLS if c in raw_nd.columns]]
                  .drop_duplicates(["model", "q", "label", "seed"])
                  .sort_values(["model", "q", "label", "seed"])
                  .reset_index(drop=True))
    assert len(units_null) == 270
    units_null.to_csv(os.path.join(a.out, "units_null.csv"), index=False)

    nd_to = raw_nd[[c for c in ORIG_ALL_COLS if c in raw_nd.columns]].copy()
    nd_to.to_csv(os.path.join(a.out, "null_results.csv"), index=False)
    nc_to = n3.compare(nd_to, ["qsvm_bal"], n3.BASELINES, labels)
    nc_to.to_csv(os.path.join(a.out, "null_comparison.csv"), index=False)

    # Stored T comparison
    df_t = pd.read_csv(os.path.join(T_DIR, "all_results.csv"))
    comp_t = pd.read_csv(os.path.join(T_DIR, "comparison.csv"))
    nc_t = pd.read_csv(os.path.join(T_DIR, "null_comparison.csv"))

    comp_t_re = n3.compare(df_t, n3.QSVMS, n3.BASELINES + ["svm_rbf_cv"], labels)
    max_re_diff = float(np.abs(comp_t["delta_mean"].to_numpy() - comp_t_re["delta_mean"].to_numpy()).max())
    assert max_re_diff < 1e-12, max_re_diff

    fav_b1_to = n3.favourable(comp_to, "qsvm_bal")
    fav_b1_t = n3.favourable(comp_t, "qsvm_bal")
    fav_b025_to = n3.favourable(comp_to, "qsvm_bal_b0.25")
    fav_b025_t = n3.favourable(comp_t, "qsvm_bal_b0.25")
    fav_null_to = n3.favourable(nc_to, "qsvm_bal")
    fav_null_t = n3.favourable(nc_t, "qsvm_bal")

    cen_to = census_counts(comp_to)
    cen_t = census_counts(comp_t)

    piv_f1_to = df_to.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_f1")
    piv_f1_t = df_t.pivot_table(index=["label", "model", "q", "seed"], columns="classifier", values="test_f1")

    cm = comp_to.merge(comp_t, on=["model", "q", "label", "qsvm", "baseline"], suffixes=("_to", "_t"))
    vrows = []
    for r in cm.itertuples():
        d_to_s = piv_f1_to.loc[(r.label, r.model, r.q), r.qsvm] - piv_f1_to.loc[(r.label, r.model, r.q), r.baseline]
        d_t_s = piv_f1_t.loc[(r.label, r.model, r.q), r.qsvm] - piv_f1_t.loc[(r.label, r.model, r.q), r.baseline]
        dd = (d_to_s - d_t_s).to_numpy(float)
        v_to = "ahead" if int(r.sig_to) == 1 else "not ahead"
        v_t = "ahead" if int(r.sig_t) == 1 else "not ahead"
        sf_only_to = int((r.p_sf_holm_to < 0.05) and (r.delta_mean_to > 0))
        sf_only_t = int((r.p_sf_holm_t < 0.05) and (r.delta_mean_t > 0))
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
            "sf_only_sig_to": sf_only_to,
            "sf_only_sig_t": sf_only_t,
            "verdict_to": v_to,
            "verdict_t": v_t,
            "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
        })
    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    nm = nc_to.merge(nc_t, on=["model", "q", "label", "qsvm", "baseline"], suffixes=("_to", "_t"))
    null_cell_changes = int((nm["sig_to"] != nm["sig_t"]).sum())
    core_cell_changes = int((vc["same_or_changed"] == "CHANGED").sum())
    census_changed = cen_to != cen_t
    fav_changed = (
        int(fav_b1_to["favourable"].sum()) != int(fav_b1_t["favourable"].sum())
        or int(fav_b025_to["favourable"].sum()) != int(fav_b025_t["favourable"].sum())
    )
    folder_verdict = "CHANGED" if (fav_changed or census_changed or core_cell_changes > 0 or null_cell_changes > 0) else "SAME"

    # Zero-outside-range deterministic check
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

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    ce_summary = json.load(open(ce_path)) if os.path.exists(ce_path) else None

    decision = {
        "folder": "results/2026-11_method_comorbidity_labels_train_only",
        "gap_id": "GAP-2c",
        "post_hoc": True,
        "n_units_core": int(len(units_core)),
        "n_units_null": int(len(units_null)),
        "folder_verdict": folder_verdict,
        "favourable_b1_to": int(fav_b1_to["favourable"].sum()),
        "favourable_b1_t": int(fav_b1_t["favourable"].sum()),
        "favourable_b025_to": int(fav_b025_to["favourable"].sum()),
        "favourable_b025_t": int(fav_b025_t["favourable"].sum()),
        "favourable_null_to": int(fav_null_to["favourable"].sum()),
        "favourable_null_t": int(fav_null_t["favourable"].sum()),
        "census_ext012_to": cen_to,
        "census_ext012_t": cen_t,
        "census_ext012_status": "CHANGED" if census_changed else "SAME",
        "core_cell_verdict_changes_162": core_cell_changes,
        "null_cell_verdict_changes_54": null_cell_changes,
        "changed_core_cell_rows": vc[vc["same_or_changed"] == "CHANGED"][
            ["model", "q", "label", "qsvm", "baseline", "delta_to", "delta_t", "p_sf_holm_to", "p_sf_holm_t", "p_boot_holm_to", "p_boot_holm_t", "verdict_to", "verdict_t"]
        ].to_dict(orient="records"),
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

    write_summary_readme_reproduce(a.out, vc, units_core, decision, ce_summary)
    print(f"aggregate complete: verdict={folder_verdict} core_changes={core_cell_changes} null_changes={null_cell_changes}")


def write_summary_readme_reproduce(out_dir, vc, units_core, decision, ce_summary):
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# N3 train-only summary: three composite CheXpert comorbidity labels\n\n"
            + vc.groupby(["qsvm", "baseline"]).agg(
                cells=("sig_to", "count"),
                sig_to=("sig_to", "sum"),
                sig_t=("sig_t", "sum"),
                delta_to=("delta_to", "mean"),
                delta_t=("delta_t", "mean"),
            ).reset_index().round(4).to_markdown(index=False)
            + "\n"
        )

    L = [
        "# Three composite comorbidity CheXpert labels with train-only MinMax scaling (post hoc)",
        "",
        "Written by `n3to_aggregate.py` from the per-unit aggregates of this folder. Design, statistics, and decision rule:",
        "`RUNBOOK.md`, committed and pushed (`729304ac`) before the first job. **This run is post hoc**: it was specified",
        "after `results/2026-11_method_comorbidity_labels` was completed, to close `GAP-2c` (`tab:tuning` Row 05c, `EXT-012`)",
        "under train-only (TO) MinMax scaling. Stored transductive (T) files and manuscript clones were never modified.",
        "",
        "## Status and verdict",
        "",
        f"- **Units completed:** `{decision['n_units_core']}/270` core + `{decision['n_units_null']}/270` permuted-label null (`540/540` total).",
        f"- **Folder decision verdict (`RUNBOOK.md` Section 5):** **`{decision['folder_verdict']}`**.",
        f"- **Primary quantum-favourable composites:** `qsvm_bal` TO `{decision['favourable_b1_to']}/9` vs T `{decision['favourable_b1_t']}/9` (`0/3` composites favourable); `qsvm_bal_b0.25` TO `{decision['favourable_b025_to']}/9` vs T `{decision['favourable_b025_t']}/9`.",
        f"- **Census two-sided Holm (`EXT-012`):** untuned `108` contrasts TO `{decision['census_ext012_to']['untuned_108_ahead']}` ahead / `{decision['census_ext012_to']['untuned_108_behind']}` behind vs T `{decision['census_ext012_t']['untuned_108_ahead']}` / `{decision['census_ext012_t']['untuned_108_behind']}`; tuned `54` contrasts TO `{decision['census_ext012_to']['tuned_54_ahead']}` / `{decision['census_ext012_to']['tuned_54_behind']}` vs T `{decision['census_ext012_t']['tuned_54_ahead']}` / `{decision['census_ext012_t']['tuned_54_behind']}` (**`{decision['census_ext012_status']}`**).",
        f"- **Clean-export 10% cross-node check (`54/540` units, `seed = 0`):** **`{decision['clean_export_verdict']}`**"
        + (f" (`diff_nodes = {ce_summary['n_different_nodes']}/{ce_summary['n_units_checked']}`, `max_mean_abs_diff = {ce_summary['max_mean_abs_diff']:.6f}` <= `0.0042`)" if ce_summary else "") + ".",
        "",
        "## What changed",
        "",
        "One line: `n3.data.prepare_features` calls `data_prepare_cv(q, X_tr, X_te, fix_leakage=True, pi_angles=False)`",
        "from `qve/process.py:51-57`, fitting `MinMaxScaler(-1, 1)` on training rows only without clipping test angles.",
        "",
        "## Summary by QSVM arm and baseline (`27` cells per pair): TO vs T",
        "",
        "| QSVM arm | Baseline | TO Holm-sig cells | T Holm-sig cells | TO mean delta F1 | T mean delta F1 | Diff (TO - T) | Seed range of diff | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (qarm, base), grp in vc.groupby(["qsvm", "baseline"], sort=False):
        s_to = int(grp["sig_to"].sum())
        s_t = int(grp["sig_t"].sum())
        n_chg = int((grp["same_or_changed"] == "CHANGED").sum())
        L.append(
            f"| `{qarm}` | `{base}` | {s_to}/27 | {s_t}/27 | {grp['delta_to'].mean():+.4f} | "
            f"{grp['delta_t'].mean():+.4f} | {grp['diff_mean'].mean():+.4f} | "
            f"{grp['diff_seed_min'].min():+.4f} to {grp['diff_seed_max'].max():+.4f} | "
            f"**{'SAME' if n_chg == 0 else f'CHANGED ({n_chg} cells)'}** |"
        )

    if decision["changed_core_cell_rows"]:
        L += ["", "### Individual cell verdict changes", ""]
        for cr in decision["changed_core_cell_rows"]:
            L.append(
                f"- `{cr['model']}` `q={cr['q']}` `{cr['label']}` (`{cr['qsvm']}` vs `{cr['baseline']}`): "
                f"T `{cr['verdict_t']}` (`delta={cr['delta_t']:+.4f}`, `p_sf_holm={cr['p_sf_holm_t']:.4f}`, `p_boot_holm={cr['p_boot_holm_t']:.4f}`) -> "
                f"TO `{cr['verdict_to']}` (`delta={cr['delta_to']:+.4f}`, `p_sf_holm={cr['p_sf_holm_to']:.4f}`, `p_boot_holm={cr['p_boot_holm_to']:.4f}`)"
            )

    L += [
        "",
        "## Angle-range diagnostics per encoder (core 270 units)",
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
        "# Reproducing 2026-11_method_comorbidity_labels_train_only",
        "",
        "Post hoc train-only MinMax refit (`GAP-2c`). Design and fixed decision rule: `RUNBOOK.md`.",
        "",
        "## Environment and inputs",
        "",
        "- Python environment: `/home/sebasmos/.conda/envs/qml-medimage/bin/python` (CPU only).",
        "- MIMIC-CXR type-9 20-seed parquets and CheXpert 14-finding table (read-only on ORCD).",
        "",
        "## 1. Counts and production array (270 core + 270 null = 540 units across 18 tasks)",
        "",
        "```bash",
        "cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft",
        "EXCL=$(tr -d ' \\r\\n' < work/qrp_candidates/exclude_nodes.txt | tr ',' '\\n' | awk 'NF && !seen[$0]++' | paste -sd,)",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_comorbidity_labels_train_only/n3to_run.py counts --seeds 0-9",
        "sbatch --exclude=\"$EXCL\" results/2026-11_method_comorbidity_labels_train_only/n3to_array.sbatch",
        "```",
        "",
        "## 2. Clean-export 10% cross-node check (27 core + 27 null = 54 units, seed 0)",
        "",
        "```bash",
        "COMMIT=$(git rev-parse HEAD)",
        "CE_ROOT=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/comorbidity_labels_to_clean_export",
        "mkdir -p \"$CE_ROOT/export\" \"$CE_ROOT/parts_ce\" \"$CE_ROOT/parts_null_ce\"",
        "git archive \"$COMMIT\" -- qml_exact qve/process.py results/2026-11_method_comorbidity_labels/run.py results/2026-11_method_comorbidity_labels_train_only | tar -x -C \"$CE_ROOT/export\"",
        "PROD_NODES=$(awk -F, 'NR>1 && $4==0 {print $NF}' results/2026-11_method_comorbidity_labels_train_only/units_core.csv results/2026-11_method_comorbidity_labels_train_only/units_null.csv | sort -u | paste -sd,)",
        "sbatch --exclude=\"${EXCL},${PROD_NODES}\" --export=ALL,CLEAN_EXPORT_ROOT=\"$CE_ROOT/export\",CLEAN_OUT_CORE=\"$CE_ROOT/parts_ce\",CLEAN_OUT_NULL=\"$CE_ROOT/parts_null_ce\" \\",
        "  results/2026-11_method_comorbidity_labels_train_only/n3to_clean_export.sbatch",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_comorbidity_labels_train_only/n3to_clean_export.py \\",
        "  --clean-core \"$CE_ROOT/parts_ce\" --clean-null \"$CE_ROOT/parts_null_ce\" --export-commit \"$COMMIT\"",
        "rm -rf \"$CE_ROOT\"",
        "```",
        "",
        "## 3. Aggregate and verify checksums",
        "",
        "```bash",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_comorbidity_labels_train_only/n3to_aggregate.py",
        "/home/sebasmos/.conda/envs/qml-medimage/bin/python -W error::SyntaxWarning results/2026-11_method_comorbidity_labels_train_only/recompute_independent.py",
        "cd results/2026-11_method_comorbidity_labels_train_only",
        "md5sum -c checksums.md5",
        "md5sum -c parts_checksums.md5",
        "```",
    ]
    with open(os.path.join(out_dir, "REPRODUCE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(R) + "\n")


if __name__ == "__main__":
    main()
