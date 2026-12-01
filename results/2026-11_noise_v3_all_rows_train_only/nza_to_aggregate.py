#!/usr/bin/env python
"""
nza_to_aggregate.py -- results/2026-11_noise_v3_all_rows_train_only:
Aggregate raw parts/M_*.csv and parts/K_*.csv, run exact nza_aggregate + nz_aggregate statistics,
compute single-replicate follow-up tables, compare every contrast against stored T
results/2026-11_noise_v3_all_rows/contrasts.csv, and emit decision.json, summary.md,
paper_sentence.md, README.md, and REPRODUCE.md.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED_ALL_DIR = os.path.join(RES, "2026-11_noise_v3_all_rows")
STORED_NZ_DIR = os.path.join(RES, "2026-11_noise_v3")

_spec = importlib.util.spec_from_file_location("nz_aggregate_stored", os.path.join(STORED_NZ_DIR, "nz_aggregate.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

ENCODERS = ["rad-dino", "medsiglip-448"]
ENC_NAME = {"rad-dino": "RAD-DINO", "medsiglip-448": "MedSigLIP"}
Q = 8
LEVELS = ["base"]
METRICS = ["test_f1", "test_auc"]
MNAME = {"test_f1": "F1", "test_auc": "AUC"}
REF = "q|noiseless|exp|raw"
N_REP = 20


def cell_name(model):
    return f"{ENC_NAME[model]} q {Q}"


def load_parts(parts_dir):
    m_files = sorted(glob.glob(os.path.join(parts_dir, "M_*.csv")))
    k_files = sorted(glob.glob(os.path.join(parts_dir, "K_*.csv")))
    if not m_files or not k_files:
        raise FileNotFoundError(f"Missing part files in {parts_dir}: M={len(m_files)} K={len(k_files)}")
    M = pd.concat([pd.read_csv(f) for f in m_files], ignore_index=True)
    K = pd.concat([pd.read_csv(f) for f in k_files], ignore_index=True)
    return M, K


def compute_all_tables(M, K):
    rep = M[M["level"] != "gate"].copy()
    rep["key"] = rep["arm"] + "|" + rep["level"] + "|" + rep["mode"] + "|" + rep["proj"]

    num_cols = [c for c in ["test_f1", "test_auc", "n_pred_pos", "collapse", "n_sv", "train_f1", "min_eig", "n_neg_eig", "conv_warn"] if c in rep.columns]
    ps = rep.groupby(["model", "q", "seed", "arm", "level", "mode", "proj", "key"], as_index=False).agg(
        **{c: (c, "mean") for c in num_cols},
        n_rep=("test_f1", "count"),
        n_train=("n_train", "first"),
        n_test=("n_test", "first"),
        mc_sd_f1=("test_f1", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        mc_sd_auc=("test_auc", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        hyperparams=("hyperparams", "first"),
    )

    cs = ps.groupby(["model", "q", "arm", "level", "mode", "proj", "key"], as_index=False).agg(
        n_seeds=("seed", "count"),
        n_train_min=("n_train", "min"),
        n_train_max=("n_train", "max"),
        f1_mean=("test_f1", "mean"),
        f1_sd_seeds=("test_f1", lambda s: float(s.std(ddof=1))),
        auc_mean=("test_auc", "mean"),
        auc_sd_seeds=("test_auc", lambda s: float(s.std(ddof=1))),
        mc_sd_f1_mean=("mc_sd_f1", "mean"),
        mc_sd_auc_mean=("mc_sd_auc", "mean"),
        collapse_frac=("collapse", "mean"),
        n_sv_mean=("n_sv", "mean"),
        train_f1_mean=("train_f1", "mean"),
        min_eig_mean=("min_eig", "mean"),
        n_neg_eig_mean=("n_neg_eig", "mean"),
        conv_warn_frac=("conv_warn", "mean"),
        n_rep_min=("n_rep", "min"),
    )

    def seeds_of(model, key, metric):
        d = ps[(ps["model"] == model) & (ps["key"] == key)]
        return d.set_index("seed")[metric].sort_index()

    qkeys = [("noiseless", "shots", "psd"), ("noiseless", "shots", "raw")]
    qkeys += [(lv, mode, proj) for lv in LEVELS for mode in ["exp", "shots"] for proj in ["psd", "raw"]]

    con_rows = []
    for metric in METRICS:
        for m in ENCODERS:
            ref = seeds_of(m, REF, metric)
            rbf = seeds_of(m, "rbf_cv|classical|features|none", metric)
            idx = ref.index.intersection(rbf.index)
            d_ex = (ref.loc[idx] - rbf.loc[idx]).values
            con_rows.append({
                "metric": metric, "model": m, "q": Q, "contrast": "q_minus_rbfcv",
                "level": "noiseless", "mode": "exp", "proj": "raw",
                "arm_key": REF, "ref_key": "rbf_cv|classical|features|none",
                "delta_min": float(d_ex.min()), "delta_max": float(d_ex.max()),
                **A.paired_row(ref.loc[idx], rbf.loc[idx]),
            })
            for (lv, mode, proj) in qkeys:
                arm_k = f"q|{lv}|{mode}|{proj}"
                a = seeds_of(m, arm_k, metric)
                if len(a) == 0:
                    continue
                i1 = a.index.intersection(ref.index)
                d1 = (a.loc[i1] - ref.loc[i1]).values
                con_rows.append({
                    "metric": metric, "model": m, "q": Q, "contrast": "q_minus_noiseless",
                    "level": lv, "mode": mode, "proj": proj,
                    "arm_key": arm_k, "ref_key": REF,
                    "delta_min": float(d1.min()), "delta_max": float(d1.max()),
                    **A.paired_row(a.loc[i1], ref.loc[i1]),
                })
                i2 = a.index.intersection(rbf.index)
                d2 = (a.loc[i2] - rbf.loc[i2]).values
                con_rows.append({
                    "metric": metric, "model": m, "q": Q, "contrast": "q_minus_rbfcv",
                    "level": lv, "mode": mode, "proj": proj,
                    "arm_key": arm_k, "ref_key": "rbf_cv|classical|features|none",
                    "delta_min": float(d2.min()), "delta_max": float(d2.max()),
                    **A.paired_row(a.loc[i2], rbf.loc[i2]),
                })

    con = pd.DataFrame(con_rows)
    con["family"] = con["contrast"] + "|" + con["metric"] + "|" + con["level"] + "|" + con["mode"] + "|" + con["proj"]
    con["p_holm"] = np.nan
    con["family_size"] = 0
    for _fam, ix in con.groupby("family").groups.items():
        con.loc[ix, "p_holm"] = A.holm(con.loc[ix, "p_signflip"].to_numpy())
        con.loc[ix, "family_size"] = len(ix)
    con["reading"] = [A.n1_label(r) if r["contrast"] == "q_minus_noiseless" else A.n2_label(r) for _, r in con.iterrows()]

    def counts_tbl(contrast, labels):
        rows = []
        d = con[con["contrast"] == contrast]
        for (metric, lv, mode, proj), gg in d.groupby(["metric", "level", "mode", "proj"], sort=False):
            r = {
                "metric": metric, "level": lv, "mode": mode, "proj": proj, "n_cells": len(gg),
                "delta_mean_over_cells": float(gg["delta_mean"].mean()),
                "delta_min_cell": float(gg["delta_mean"].min()),
                "delta_max_cell": float(gg["delta_mean"].max()),
                "p_holm_min": float(gg["p_holm"].min()),
            }
            for lab in labels:
                kcol = lab.replace(" ", "_").replace(".", "")
                r["n_" + kcol] = int((gg["reading"] == lab).sum())
                r["cells_" + kcol] = "; ".join(cell_name(m_) for m_ in gg[gg["reading"] == lab]["model"])
            rows.append(r)
        return pd.DataFrame(rows)

    rN1 = counts_tbl("q_minus_noiseless", ["degraded", "improved", "unchanged within 0.02", "not resolved"])
    rN2 = counts_tbl("q_minus_rbfcv", ["behind", "ahead", "no detectable difference"])

    kcols = [
        "n_train", "train_offdiag_mean", "train_diag_mean", "train_offdiag_mean_abs_diff",
        "train_offdiag_max_abs_diff", "train_offdiag_mean_signed_diff", "test_mean_abs_diff",
        "gate_only_train_offdiag_mean_abs_diff", "gate_only_train_diag_mean",
        "affine_slope", "affine_intercept", "affine_r2",
        "shots_mean_abs_err_offdiag", "min_eig_exp", "eff_rank_exp",
    ]
    kcols = [c for c in kcols if c in K.columns]
    n3a = K.groupby(["model", "q", "level"], sort=False)[kcols].mean().reset_index()
    n3a.insert(3, "n_seeds", K.groupby(["model", "q", "level"], sort=False).size().to_numpy())
    n3b = K.groupby(["q", "level"], sort=False)[kcols].mean().reset_index()
    n3b.insert(0, "model", "both")
    n3b.insert(3, "n_seeds", K.groupby(["q", "level"], sort=False).size().to_numpy())
    rN3 = pd.concat([n3a, n3b], ignore_index=True)

    N1L = ["degraded", "improved", "unchanged within 0.02", "not resolved"]
    N2L = ["behind", "ahead", "no detectable difference"]

    def labelled(rows, fn):
        adj = A.holm(np.asarray([r["p_signflip"] for r in rows], float))
        out = []
        for r, a_p in zip(rows, adj):
            rr = dict(r)
            rr["p_holm"] = float(a_p)
            rr["reading"] = fn(rr)
            out.append(rr)
        return out

    seeds = sorted(rep["seed"].unique())
    fu_cells, fu_counts = [], []
    for metric in METRICS:
        ref_d = {m: rep[(rep["model"] == m) & (rep["key"] == REF)].set_index("seed")[metric].reindex(seeds).to_numpy() for m in ENCODERS}
        rbf_d = {m: rep[(rep["model"] == m) & (rep["arm"] == "rbf_cv")].set_index("seed")[metric].reindex(seeds).to_numpy() for m in ENCODERS}
        ex = labelled([A.paired_row(ref_d[m], rbf_d[m]) for m in ENCODERS], A.n2_label)
        for lv in ["noiseless", "base"]:
            samp = {}
            for m in ENCODERS:
                d = rep[(rep["model"] == m) & (rep["arm"] == "q") & (rep["level"] == lv) & (rep["mode"] == "shots") & (rep["proj"] == "psd")]
                d = d.pivot(index="seed", columns="rep", values=metric).reindex(seeds)
                samp[m] = d.to_numpy()
            for contrast, base_d, fn, labs in [("q_minus_rbfcv", rbf_d, A.n2_label, N2L), ("q_minus_noiseless", ref_d, A.n1_label, N1L)]:
                m20 = labelled([A.paired_row(samp[m].mean(axis=1), base_d[m]) for m in ENCODERS], fn)
                single = [labelled([A.paired_row(samp[m][:, r], base_d[m]) for m in ENCODERS], fn) for r in range(N_REP)]
                first = labs[0]
                per_rep_first = [sum(s[i]["reading"] == first for i in range(len(ENCODERS))) for s in single]
                fu_counts.append({
                    "metric": metric, "contrast": contrast, "level": lv, "n_cells": len(ENCODERS),
                    "label_counted": first, "cells_with_label_mean_of_20": sum(x["reading"] == first for x in m20),
                    "cells_with_label_single_replicate_min": min(per_rep_first),
                    "cells_with_label_single_replicate_median": float(np.median(per_rep_first)),
                    "cells_with_label_single_replicate_max": max(per_rep_first),
                    "cells_with_label_single_replicate_counts": " ".join(str(x) for x in per_rep_first),
                    "cells_behind_exact_kernel_vs_rbf": (sum(x["reading"] == "behind" for x in ex) if contrast == "q_minus_rbfcv" else 0),
                })
                for i, m in enumerate(ENCODERS):
                    row = {
                        "metric": metric, "contrast": contrast, "level": lv, "model": m,
                        "mean_of_20_delta": m20[i]["delta_mean"],
                        "mean_of_20_t90_low": m20[i]["t90_low"],
                        "mean_of_20_t90_high": m20[i]["t90_high"],
                        "mean_of_20_sd_diff": m20[i]["delta_sd"],
                        "mean_of_20_p_holm": m20[i]["p_holm"],
                        "mean_of_20_reading": m20[i]["reading"],
                        "single_replicate_delta_min": min(s[i]["delta_mean"] for s in single),
                        "single_replicate_delta_max": max(s[i]["delta_mean"] for s in single),
                        "single_replicate_sd_diff_mean": float(np.mean([s[i]["delta_sd"] for s in single])),
                        "single_replicate_p_holm_min": min(s[i]["p_holm"] for s in single),
                        "single_replicate_p_holm_median": float(np.median([s[i]["p_holm"] for s in single])),
                    }
                    for lab in labs:
                        row["single_replicate_runs_" + lab.replace(" ", "_").replace(".", "")] = sum(s[i]["reading"] == lab for s in single)
                    if contrast == "q_minus_rbfcv":
                        row["exact_kernel_delta"] = ex[i]["delta_mean"]
                        row["exact_kernel_sd_diff"] = ex[i]["delta_sd"]
                        row["exact_kernel_p_holm"] = ex[i]["p_holm"]
                        row["exact_kernel_reading"] = ex[i]["reading"]
                    fu_cells.append(row)

    return rep, ps, cs, con, rN1, rN2, rN3, pd.DataFrame(fu_cells), pd.DataFrame(fu_counts)


def evaluate(M, K, out_dir=HERE):
    rep, ps, cs, con, rN1, rN2, rN3, fu_cells, fu_counts = compute_all_tables(M, K)

    st_con = pd.read_csv(os.path.join(STORED_ALL_DIR, "contrasts.csv"))
    st_con = st_con.rename(columns={
        "a_mean": "a_mean_t", "b_mean": "b_mean_t",
        "delta_mean": "delta_mean_t", "t90_low": "t90_low_t", "t90_high": "t90_high_t",
        "p_signflip": "p_signflip_t", "p_holm": "p_holm_t", "reading": "reading_t",
    })
    key_cols = ["metric", "model", "q", "contrast", "level", "mode", "proj"]
    VC = con.merge(
        st_con[key_cols + ["a_mean_t", "b_mean_t", "delta_mean_t", "t90_low_t", "t90_high_t", "p_signflip_t", "p_holm_t", "reading_t"]],
        on=key_cols, how="left",
    )
    assert len(VC) == 52 and VC["reading_t"].notna().all(), f"Unexpected VC merge len={len(VC)}"
    VC["diff_delta_to_minus_t"] = VC["delta_mean"] - VC["delta_mean_t"]
    VC["same_or_changed"] = np.where(VC["reading"].astype(str) == VC["reading_t"].astype(str), "SAME", "CHANGED")

    changed_df = VC[VC["same_or_changed"] == "CHANGED"]
    k0 = K[K["level"] == "noiseless"]
    n1_base_f1 = rN1[(rN1["metric"] == "test_f1") & (rN1["level"] == "base") & (rN1["mode"] == "shots") & (rN1["proj"] == "psd")].iloc[0]
    n1_base_auc = rN1[(rN1["metric"] == "test_auc") & (rN1["level"] == "base") & (rN1["mode"] == "shots") & (rN1["proj"] == "psd")].iloc[0]
    n2_nl_f1 = rN2[(rN2["metric"] == "test_f1") & (rN2["level"] == "noiseless") & (rN2["mode"] == "exp")].iloc[0]
    n2_base_f1 = rN2[(rN2["metric"] == "test_f1") & (rN2["level"] == "base") & (rN2["mode"] == "shots") & (rN2["proj"] == "psd")].iloc[0]

    decision = {
        "folder": "results/2026-11_noise_v3_all_rows_train_only",
        "gap_id": "GAP-6b",
        "post_hoc": True,
        "n_units": int(K.groupby(["model", "q", "seed"]).ngroups),
        "n_train_min": int(ps[ps["key"] == REF]["n_train"].min()),
        "n_train_max": int(ps[ps["key"] == REF]["n_train"].max()),
        "n_test_min": int(rep["n_test"].min()),
        "n_test_max": int(rep["n_test"].max()),
        "n_contrasts_compared": int(len(VC)),
        "n_changed": int(len(changed_df)),
        "folder_verdict": "SAME" if len(changed_df) == 0 else "CHANGED",
        "n1_base_f1_unchanged_within_002": int(n1_base_f1["n_unchanged_within_002"]),
        "n1_base_auc_unchanged_within_002": int(n1_base_auc["n_unchanged_within_002"]),
        "n2_noiseless_f1_behind": int(n2_nl_f1["n_behind"]),
        "n2_base_f1_behind": int(n2_base_f1["n_behind"]),
        "n3_base_min_affine_r2": float(rN3[rN3["level"] == "base"]["affine_r2"].min()),
        "total_test_rows_outside_range": int(k0["test_rows_outside_range"].sum()),
        "units_with_test_outside_minus1_1": int((k0["test_rows_outside_range"] > 0).sum()),
        "max_abs_test_angle": float(k0["max_abs_test_angle"].max()),
        "max_abs_train_angle": float(k0["max_abs_train_angle"].max()),
        "changed_items": changed_df[["metric", "model", "contrast", "level", "mode", "proj", "reading_t", "reading", "delta_mean_t", "delta_mean"]].to_dict("records"),
    }

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        rep.to_csv(os.path.join(out_dir, "all_replicates.csv"), index=False)
        ps.to_csv(os.path.join(out_dir, "per_seed.csv"), index=False)
        cs.to_csv(os.path.join(out_dir, "cell_summary.csv"), index=False)
        con.to_csv(os.path.join(out_dir, "contrasts.csv"), index=False)
        K.to_csv(os.path.join(out_dir, "kernel_per_seed.csv"), index=False)
        rN1.to_csv(os.path.join(out_dir, "reading_N1_noise_effect.csv"), index=False)
        rN2.to_csv(os.path.join(out_dir, "reading_N2_parity.csv"), index=False)
        rN3.to_csv(os.path.join(out_dir, "reading_N3_kernel_change.csv"), index=False)
        fu_cells.to_csv(os.path.join(out_dir, "followup_single_replicate_cells.csv"), index=False)
        fu_counts.to_csv(os.path.join(out_dir, "followup_single_replicate_counts.csv"), index=False)
        VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
        with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2)

        def pick_vc(metric, contrast, lv, mode, proj, model):
            return VC[(VC["metric"] == metric) & (VC["contrast"] == contrast) & (VC["level"] == lv) & (VC["mode"] == mode) & (VC["proj"] == proj) & (VC["model"] == model)].iloc[0]

        n1_rows = []
        for metric in METRICS:
            for m in ENCODERS:
                r = pick_vc(metric, "q_minus_noiseless", "base", "shots", "psd", m)
                n1_rows.append([
                    MNAME[metric], cell_name(m), "base",
                    f"{r['delta_mean']:+.4f} [{r['t90_low']:+.4f}, {r['t90_high']:+.4f}]",
                    f"{r['delta_mean_t']:+.4f} [{r['t90_low_t']:+.4f}, {r['t90_high_t']:+.4f}]",
                    f"{r['diff_delta_to_minus_t']:+.4f}",
                    f"{r['delta_min']:+.4f} to {r['delta_max']:+.4f}",
                    A.fp(r["p_holm"]), A.fp(r["p_holm_t"]),
                    f"{r['reading']} / {r['reading_t']}", r["same_or_changed"],
                ])

        n2_rows = []
        for (lv, mode, proj) in [("noiseless", "exp", "raw"), ("base", "shots", "psd")]:
            for m in ENCODERS:
                r = pick_vc("test_f1", "q_minus_rbfcv", lv, mode, proj, m)
                n2_rows.append([
                    cell_name(m), "noiseless (exact)" if lv == "noiseless" else "base (4,096 shots, psd)",
                    f"{r['a_mean']:.4f}", f"{r['b_mean']:.4f}",
                    f"{r['delta_mean']:+.4f} [{r['t90_low']:+.4f}, {r['t90_high']:+.4f}]",
                    f"{r['delta_mean_t']:+.4f} [{r['t90_low_t']:+.4f}, {r['t90_high_t']:+.4f}]",
                    f"{r['diff_delta_to_minus_t']:+.4f}",
                    f"{r['delta_min']:+.4f} to {r['delta_max']:+.4f}",
                    A.fp(r["p_holm"]),
                    f"{r['reading']} / {r['reading_t']}", r["same_or_changed"],
                ])

        n3_rows = []
        for _, r in rN3[rN3["level"] != "noiseless"].iterrows():
            n3_rows.append([
                "both" if r["model"] == "both" else ENC_NAME[r["model"]], r["level"],
                f"{r['train_offdiag_mean_abs_diff']:.4f}", f"{r['train_diag_mean']:.4f}",
                f"{r['affine_slope']:.3f}", f"{r['affine_r2']:.4f}",
                f"{r['shots_mean_abs_err_offdiag']:.4f}", f"{r['eff_rank_exp']:.1f}",
            ])

        ce_path = os.path.join(out_dir, "clean_export_summary.json")
        ce_line = "pending"
        if os.path.exists(ce_path):
            ce = json.load(open(ce_path, encoding="utf-8"))
            ce_line = f"**`{ce['verdict']}`** (`diff_nodes = {ce['n_different_nodes']}/{ce['n_tasks_checked']}`, `max_mean_abs_diff_f1 = {ce['mean_abs_diff_f1']:.6f}` <= `0.0042`, `max_kern = {max(ce['max_abs_diff_kernel_offdiag'], ce['max_abs_diff_kernel_slope'], ce['max_abs_diff_kernel_r2']):.3e}`)"

        md_sum = [
            "# Noise model at 8 qubits on every training row with train-only MinMax scaling (summary, post hoc)",
            "",
            f"- **Units:** `{decision['n_units']}/20` (`n_train = {decision['n_train_min']}..{decision['n_train_max']}`, `n_test = {decision['n_test_min']}..{decision['n_test_max']}`).",
            f"- **Folder verdict vs stored T (`results/2026-11_noise_v3_all_rows`):** **`{decision['folder_verdict']}`** (`changed = {decision['n_changed']}/{decision['n_contrasts_compared']}`).",
            f"- **Angle range (`q = 8`):** `{decision['units_with_test_outside_minus1_1']}/20` units have test rows outside `[-1, 1]` (`{decision['total_test_rows_outside_range']}` test rows total, `max_abs_test_angle = {decision['max_abs_test_angle']:.4f}`, unclipped).",
            f"- **Clean-export 10% check:** {ce_line}",
            "",
            "## N1: device arm (`4,096` shots, `psd`) vs noiseless exact kernel (`base` level)",
            "",
            A.md_table(["metric", "cell", "level", "TO delta [t 90% CI]", "T delta [t 90% CI]", "TO - T", "TO seed range", "TO Holm p", "T Holm p", "reading (TO / T)", "status"], n1_rows),
            "",
            "## N2: quantum minus tuned RBF (`test_f1`)",
            "",
            A.md_table(["cell", "level", "TO q F1", "TO RBF F1", "TO delta [t 90% CI]", "T delta [t 90% CI]", "TO - T", "TO seed range", "TO Holm p", "reading (TO / T)", "status"], n2_rows),
            "",
        ]
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(md_sum) + "\n")

        r_f1_rad = pick_vc("test_f1", "q_minus_noiseless", "base", "shots", "psd", "rad-dino")
        r_f1_med = pick_vc("test_f1", "q_minus_noiseless", "base", "shots", "psd", "medsiglip-448")
        r_auc_rad = pick_vc("test_auc", "q_minus_noiseless", "base", "shots", "psd", "rad-dino")
        r_auc_med = pick_vc("test_auc", "q_minus_noiseless", "base", "shots", "psd", "medsiglip-448")
        ps_lines = [
            "# Numbers for the paper (aggregates only; train-only MinMax post hoc GAP-6b)",
            "",
            f"- Units: 2 encoders x 10 seeds, q = 8, {decision['n_train_min']} to {decision['n_train_max']} training rows, {decision['n_test_min']} to {decision['n_test_max']} test rows; level: base.",
            f"- N1 F1 RAD-DINO q 8 (base, 4,096 shots, psd): TO {r_f1_rad['delta_mean']:+.4f} [{r_f1_rad['t90_low']:+.4f}, {r_f1_rad['t90_high']:+.4f}] Holm p {A.fp(r_f1_rad['p_holm'])} ({r_f1_rad['reading']}) vs T {r_f1_rad['delta_mean_t']:+.4f} ({r_f1_rad['reading_t']}).",
            f"- N1 F1 MedSigLIP q 8 (base, 4,096 shots, psd): TO {r_f1_med['delta_mean']:+.4f} [{r_f1_med['t90_low']:+.4f}, {r_f1_med['t90_high']:+.4f}] Holm p {A.fp(r_f1_med['p_holm'])} ({r_f1_med['reading']}) vs T {r_f1_med['delta_mean_t']:+.4f} ({r_f1_med['reading_t']}).",
            f"- N1 AUC RAD-DINO q 8 (base, 4,096 shots, psd): TO {r_auc_rad['delta_mean']:+.4f} [{r_auc_rad['t90_low']:+.4f}, {r_auc_rad['t90_high']:+.4f}] Holm p {A.fp(r_auc_rad['p_holm'])} ({r_auc_rad['reading']}) vs T {r_auc_rad['delta_mean_t']:+.4f} ({r_auc_rad['reading_t']}).",
            f"- N1 AUC MedSigLIP q 8 (base, 4,096 shots, psd): TO {r_auc_med['delta_mean']:+.4f} [{r_auc_med['t90_low']:+.4f}, {r_auc_med['t90_high']:+.4f}] Holm p {A.fp(r_auc_med['p_holm'])} ({r_auc_med['reading']}) vs T {r_auc_med['delta_mean_t']:+.4f} ({r_auc_med['reading_t']}).",
            f"- Folder verdict vs stored T: {decision['folder_verdict']} ({decision['n_changed']}/{decision['n_contrasts_compared']} contrast changes).",
        ]
        with open(os.path.join(out_dir, "paper_sentence.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(ps_lines) + "\n")

        md_readme = [
            "# Noise model at 8 qubits on every training row with train-only MinMax scaling (post hoc)",
            "",
            "Written by `nza_to_aggregate.py` from the per-unit `parts/` of this folder. Design, statistics, and decision",
            "rule: `RUNBOOK.md`, committed and pushed (`ee919f0a`) before the first job. **This run is post hoc**: it was",
            "specified after `results/2026-11_noise_v3_all_rows` (`5acfda15`) and `results/2026-11_minmax_audit` (`63e270b3`)",
            "to close `GAP-6b` (`EXT-027`, `app_noise.tex` text-only follow-up, `check_numbers #201`). Stored transductive (T)",
            "files and manuscript clones (`4f1f921`) were never modified.",
            "",
            "## Status and verdict",
            "",
            f"- **Units completed:** `{decision['n_units']}/20` (`n_train = {decision['n_train_min']}..{decision['n_train_max']}`, `n_test = {decision['n_test_min']}..{decision['n_test_max']}`, `base` level + `noiseless`, `20` MC replicates at `4,096` shots).",
            f"- **Folder decision verdict (`RUNBOOK.md` Section 4):** **`{decision['folder_verdict']}`** (`{decision['n_changed']}/{decision['n_contrasts_compared']}` contrast reading changes against stored `results/2026-11_noise_v3_all_rows/contrasts.csv`).",
            f"- **N1 (base, 4,096 shots, `psd`) unchanged within `0.02`:** F1 `{decision['n1_base_f1_unchanged_within_002']}/2` cells; AUC `{decision['n1_base_auc_unchanged_within_002']}/2` cells.",
            f"- **N2 (`q_minus_rbfcv`, F1) behind:** noiseless exact `{decision['n2_noiseless_f1_behind']}/2` cells; base 4,096 shots `psd` `{decision['n2_base_f1_behind']}/2` cells.",
            f"- **Clean-export 10% cross-node check:** {ce_line}",
            "",
            "## What changed",
            "",
            "One line in `nza_to_run.py`: replaces `data.prepare_features` inside `results/2026-11_noise_v3_all_rows/nza_run.py`",
            "with `data_prepare_cv(int(q), X_train, X_test, fix_leakage=True, pi_angles=False)` (`qve/process.py`), fitting",
            "StandardScaler, seeded PCA, and `MinMaxScaler(-1, 1)` on all training rows only with test angles strictly unclipped",
            f"(`{decision['units_with_test_outside_minus1_1']}/20` units have test angles outside `[-1, 1]`, `{decision['total_test_rows_outside_range']}` test rows total, max `|angle| = {decision['max_abs_test_angle']:.4f}`).",
            "",
            "## N1: change against noiseless exact kernel (`base`, `4,096` shots, `psd`), TO vs stored T",
            "",
            A.md_table(["metric", "cell", "level", "TO delta [t 90% CI]", "T delta [t 90% CI]", "TO - T", "TO seed range", "TO Holm p", "T Holm p", "reading (TO / T)", "status"], n1_rows),
            "",
            "## N2: quantum minus tuned RBF (`test_f1`), TO vs stored T",
            "",
            A.md_table(["cell", "level", "TO q F1", "TO RBF F1", "TO delta [t 90% CI]", "T delta [t 90% CI]", "TO - T", "TO seed range", "TO Holm p", "reading (TO / T)", "status"], n2_rows),
            "",
            "## N3: kernel contraction (`base`, exact expectation, means over 10 seeds)",
            "",
            A.md_table(["model", "level", "train offdiag |diff|", "train diag", "affine slope", "affine R2", "shots offdiag MAE", "eff rank"], n3_rows),
            "",
            "## Governance",
            "",
            "PhysioNet DUA: aggregates only in this folder and in git; temporary per-pair chunk `.npy` files stayed in gitignored",
            "`work/` during execution and are deleted after clean-export verification; zero per-row IDs, embeddings, or predictions committed.",
        ]
        txt_readme = "\n".join(md_readme) + "\n"
        assert "\u2014" not in txt_readme and "\u2013" not in txt_readme
        with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(txt_readme)

        md_rep = [
            "# Reproducing 2026-11_noise_v3_all_rows_train_only",
            "",
            "Post hoc train-only MinMax refit (`GAP-6b`). Design and fixed decision rule: `RUNBOOK.md`.",
            "",
            "## Environment and inputs",
            "",
            "- Aer simulation environment: `/orcd/pool/005/sebasmos/envs/qml-medimage-aer/bin/python` (Qiskit 1.2.4, Aer 0.15.1).",
            "- Aggregation and independent recomputation: `/home/sebasmos/.conda/envs/qml-medimage/bin/python`.",
            "- MIMIC-CXR embeddings read in place from `qml_exact/data.py` (`BASE`).",
            "",
            "## 1. Smoke and production jobs (20 units, q = 8, base level + noiseless)",
            "",
            "```bash",
            "cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft",
            "sbatch results/2026-11_noise_v3_all_rows_train_only/nza_to_smoke.sbatch",
            "sbatch results/2026-11_noise_v3_all_rows_train_only/nza_to_prod.sbatch",
            "```",
            "",
            "## 2. Clean-export 10% cross-node check (2 of 20 units: seed 0, tasks 20 and 50)",
            "",
            "```bash",
            "COMMIT=$(git rev-parse HEAD)",
            "CE_ROOT=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/noise_v3_all_rows_to_clean_export",
            'mkdir -p "$CE_ROOT/export" "$CE_ROOT/parts_ce" "$CE_ROOT/work_ce"',
            'git archive "$COMMIT" -- qml_exact qve/process.py results/2026-11_noise/run.py results/2026-11_noise_v3/nz_run.py results/2026-11_noise_v3_all_rows/nza_run.py results/2026-11_noise_v3_all_rows_train_only | tar -x -C "$CE_ROOT/export"',
            "EXCL=$(tr -d ' \\r\\n' < work/qrp_candidates/exclude_nodes.txt | tr ',' '\\n' | awk 'NF && !seen[$0]++' | paste -sd,)",
            "PROD_NODES=$(awk -F, 'NR>1 {print $NF}' results/2026-11_noise_v3_all_rows_train_only/parts/K_*_q8_s0.csv | sort -u | paste -sd,)",
            'sbatch --exclude="${EXCL},${PROD_NODES}" --export=ALL,CLEAN_EXPORT_ROOT="$CE_ROOT/export",CLEAN_OUT="$CE_ROOT/parts_ce",CLEAN_WORK="$CE_ROOT/work_ce" results/2026-11_noise_v3_all_rows_train_only/nza_to_clean_export.sbatch',
            '/home/sebasmos/.conda/envs/qml-medimage/bin/python -B results/2026-11_noise_v3_all_rows_train_only/nza_to_clean_export.py --clean-parts "$CE_ROOT/parts_ce" --export-commit "$COMMIT"',
            'rm -rf "$CE_ROOT/export" "$CE_ROOT/work_ce"',
            "```",
            "",
            "## 3. Aggregate and verify checksums",
            "",
            "```bash",
            "/home/sebasmos/.conda/envs/qml-medimage/bin/python -B results/2026-11_noise_v3_all_rows_train_only/nza_to_aggregate.py",
            "/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -W error::SyntaxWarning results/2026-11_noise_v3_all_rows_train_only/recompute_independent.py",
            "cd results/2026-11_noise_v3_all_rows_train_only",
            "md5sum -c checksums.md5",
            "md5sum -c parts_checksums.md5",
            "```",
        ]
        with open(os.path.join(out_dir, "REPRODUCE.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(md_rep) + "\n")

    return con, VC, decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    M, K = load_parts(a.parts)
    n_u = int(K.groupby(["model", "q", "seed"]).ngroups)
    if n_u != 20:
        raise SystemExit(f"Expected 20 units, got {n_u}")
    _con, _vc, dec = evaluate(M, K, a.out)
    print(f"aggregated n_units={dec['n_units']} verdict={dec['folder_verdict']} n_changed={dec['n_changed']}/{dec['n_contrasts_compared']}", flush=True)
    if dec["changed_items"]:
        print("CHANGED ITEMS:", json.dumps(dec["changed_items"], indent=2), flush=True)


if __name__ == "__main__":
    main()
