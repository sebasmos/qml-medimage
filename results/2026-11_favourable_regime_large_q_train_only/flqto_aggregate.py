#!/usr/bin/env python
"""
flqto_aggregate.py -- results/2026-11_favourable_regime_large_q_train_only (GAP-5d).

Aggregates the 160 train-only large-q production unit CSVs under parts/, the 200-unit
q <= 16 TO concentration CSV (parts/conc_q4_16.csv), and the 8-unit exact statevector
spot-check CSV (parts/sv_spot_check.csv). Compares against stored transductive results
in results/2026-11_favourable_regime_large_q/ and evaluates both the primary matched
TO M3_pca_mlp_s3_nocap q = 4..16 baseline and the secondary stored T q = 16 baseline.
"""
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import glob  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED_FLQ = os.path.join(RES, "2026-11_favourable_regime_large_q")
STORED_SVC = os.path.join(RES, "2026-11_favourable_regime_svm_converged")
STORED_FDP = os.path.join(RES, "2026-11_favourable_regime_disjoint_pool")
STORED_FTO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_EXT = os.path.join(RES, "2026-11_favourable_regime_controls_ext")
STORED_FV = os.path.join(RES, "2026-11_favourable_regime")

MODELS = ["medsiglip-448-v2", "rad-dino"]
Q_STORED = [4, 6, 8, 11, 16]
Q_NEW = [20, 24, 28, 32]
Q_HEAD = [20, 24]
SEEDSETS = {"s0-9": list(range(0, 10)), "s10-19": list(range(10, 20)), "s0-19": list(range(0, 20))}
FAMILY = 12
ALPHA = 0.05
RATIO_MIN = 0.5
TIE_TOL = 1e-12
EDGE_MAX = 0.10
EXT_STAGES = 3
CONC_MEAN = 0.01
CONC_FRAC = 0.5  # strictly applied to offdiag_frac_lt_1e-3 per RUNBOOK:62 and flq_aggregate.py:442

ARMS = ["svm", "qx", "wg2x", "orig", "cmp_pca", "cmp_full", "mlp_full", "mlp_pca"]
POOL = [
    ("pca:logreg", "wg2x", "k4_pca_logreg"),
    ("pca:svm_rbf", "svm", "rbf_cap"),
    ("pca:rf", "orig", "pca_rf"),
    ("pca:hgb", "orig", "pca_hgb"),
    ("pca:mlp", "orig", "pca_mlp"),
    ("full:logreg", "wg2x", "k4_full_logreg"),
    ("full:svm_rbf", "wg2x", "k4_full_rbf"),
    ("full:rf", "orig", "full_rf"),
    ("full:hgb", "orig", "full_hgb"),
    ("full:mlp", "orig", "full_mlp"),
    ("pca:krr_rbf", "cmp_pca", "krr_rbf"),
    ("pca:mlp_retuned", "cmp_pca", "pca_mlp_rt"),
    ("pca:hgb_retuned", "cmp_pca", "pca_hgb_rt"),
    ("full:mlp_retuned", "cmp_full", "full_mlp_rt"),
    ("full:hgb_retuned", "cmp_full", "full_hgb_rt"),
    ("pca:mlp_widest_stage", "mlp_pca", "mlp_pca"),
    ("full:mlp_widest_stage", "mlp_full", "mlp_full"),
    ("pca:svm_rbf_no_cap", "svm", "rbf_A"),
    ("pca:svm_linear_no_cap", "svm", "lin_A"),
]
ORDER = ["GROWS", "PERSISTS", "SHRINKS", "NO LEAD", "REVERSED"]
WORDS = {
    "GROWS": "the lead keeps growing beyond 16 qubits",
    "PERSISTS": "the lead persists without growing",
    "SHRINKS": "the lead shrinks but stays above zero",
    "NO LEAD": "no lead",
    "REVERSED": "the lead is reversed",
}


def slug(name):
    return "c_" + name.replace(":", "_")


def signflip_two_sided(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    h = n // 2
    s1 = np.array(list(itertools.product([-1.0, 1.0], repeat=h))) @ d[:h]
    s2 = np.array(list(itertools.product([-1.0, 1.0], repeat=n - h))) @ d[h:]
    means = (s1[:, None] + s2[None, :]) / n
    return float(np.mean(np.abs(means) >= abs(d.mean()) - TIE_TOL))


def paired(q_vec, c_vec):
    q_vec, c_vec = np.asarray(q_vec, float), np.asarray(c_vec, float)
    d = q_vec - c_vec
    p = signflip_two_sided(d)
    p_adj = float(min(1.0, FAMILY * p))
    rd = "ahead" if (d.mean() > 0 and p_adj < ALPHA) else ("behind" if (d.mean() < 0 and p_adj < ALPHA) else "tie")
    return {
        "n_seeds": int(len(d)),
        "mean_quantum": float(q_vec.mean()),
        "mean_comparator": float(c_vec.mean()),
        "lead": float(d.mean()),
        "lead_sd": float(d.std(ddof=1)),
        "seeds_ahead": int((d > TIE_TOL).sum()),
        "seeds_tied": int((np.abs(d) <= TIE_TOL).sum()),
        "seeds_behind": int((d < -TIE_TOL).sum()),
        "p_two_sided": p,
        "p_adjusted": p_adj,
        "reading": rd,
    }


def category(c0, c1, call, ref0, ref1, refall):
    ahead = c0["reading"] == "ahead" and c1["reading"] == "ahead"
    if ahead and c0["lead"] > ref0 and c1["lead"] > ref1:
        return "GROWS"
    if ahead and call["lead"] >= RATIO_MIN * refall:
        return "PERSISTS"
    if c0["lead"] > 0 and c1["lead"] > 0:
        return "SHRINKS"
    if c0["reading"] == "behind" and c1["lead"] < 0:
        return "REVERSED"
    return "NO LEAD"


def stage_pick(Cs, cv, lo, hi):
    idx = [i for i, C in enumerate(Cs) if 10.0 ** lo * (1 - 1e-9) <= C <= 10.0 ** hi * (1 + 1e-9)]
    return idx[int(np.argmax([cv[i] for i in idx]))]


def load_parts(parts_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, "*_bsp_r2_q*_s*.csv")))
    if len(files) != 160:
        raise RuntimeError(f"Expected 160 production part files in {parts_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
    df["q"] = df["q"].astype(int)
    df["seed"] = df["seed"].astype(int)
    return df.sort_values(["model", "q", "seed"]).reset_index(drop=True)


def load_to_m3_stored():
    """Exact TO M3_pca_mlp_s3_nocap 200-unit baseline across q in {4, 6, 8, 11, 16}."""
    s20 = pd.read_csv(os.path.join(STORED_FDP, "s20_ctrl_per_seed.csv"), float_precision="round_trip")
    fto = pd.read_csv(os.path.join(STORED_FTO, "per_seed.csv"), float_precision="round_trip")
    fto = fto[fto.label == "huang"].copy()
    keep_fto = [
        "model", "q", "seed",
        "offdiag_mean", "offdiag_frac_lt_1e-3", "eff_rank",
        "pca_rf_cv_acc", "pca_rf_acc", "pca_hgb_cv_acc", "pca_hgb_acc", "pca_mlp_cv_acc", "pca_mlp_acc",
        "full_rf_cv_acc", "full_rf_acc", "full_hgb_cv_acc", "full_hgb_acc", "full_mlp_cv_acc", "full_mlp_acc",
    ]
    mg = s20.merge(fto[keep_fto], on=["model", "q", "seed"])
    for st in ["full_hgb_rt", "full_mlp_s1", "pca_mlp_s2", "pca_mlp_s3"]:
        u = pd.read_csv(os.path.join(STORED_EXT, f"stage_{st}_units.csv"), float_precision="round_trip")
        u = u[u.design == "s20"].rename(columns={"unit_index": "seed"})
        mg = mg.merge(u[["model", "q", "seed", f"{st}_cv_acc", f"{st}_acc"]], on=["model", "q", "seed"])
    m3_cands = [
        ("k4_pca_logreg_cv_acc", "k4_pca_logreg_acc"),
        ("k5_rbf_nocap_cv_acc", "k5_rbf_nocap_acc"),
        ("pca_rf_cv_acc", "pca_rf_acc"),
        ("pca_hgb_cv_acc", "pca_hgb_acc"),
        ("pca_mlp_cv_acc", "pca_mlp_acc"),
        ("k4_full_logreg_cv_acc", "k4_full_logreg_acc"),
        ("k4_full_rbf_cv_acc", "k4_full_rbf_acc"),
        ("full_rf_cv_acc", "full_rf_acc"),
        ("full_hgb_cv_acc", "full_hgb_acc"),
        ("full_mlp_cv_acc", "full_mlp_acc"),
        ("krr_rbf_cv_acc", "krr_rbf_acc"),
        ("pca_mlp_s0_cv_acc", "pca_mlp_s0_acc"),
        ("pca_hgb_rt_cv_acc", "pca_hgb_rt_acc"),
        ("full_mlp_s0_cv_acc", "full_mlp_s0_acc"),
        ("full_hgb_rt_cv_acc", "full_hgb_rt_acc"),
        ("pca_mlp_s1_cv_acc", "pca_mlp_s1_acc"),
        ("full_mlp_s1_cv_acc", "full_mlp_s1_acc"),
        ("pca_mlp_s2_cv_acc", "pca_mlp_s2_acc"),
        ("pca_mlp_s3_cv_acc", "pca_mlp_s3_acc"),
    ]
    cv_mat = np.column_stack([mg[c[0]].to_numpy(float) for c in m3_cands])
    acc_mat = np.column_stack([mg[c[1]].to_numpy(float) for c in m3_cands])
    mg["best_all_acc"] = acc_mat[np.arange(len(mg)), np.argmax(cv_mat, axis=1)]
    mg["q_A_acc"] = mg["k5_q_nocap_acc"].to_numpy(float)
    mg["rbf_A_acc"] = mg["k5_rbf_nocap_acc"].to_numpy(float)
    mg["lead_best"] = mg["q_A_acc"] - mg["best_all_acc"]
    mg["lead_rbf"] = mg["q_A_acc"] - mg["rbf_A_acc"]
    return mg.sort_values(["model", "q", "seed"]).reset_index(drop=True)


def compute_all(df_in, conc_q4_16, svspot_df):
    df = df_in.copy()
    assert len(df) == 160
    assert (df["prep"] == "train_only").all()
    n_deg = int(df["degenerate"].sum())
    assert n_deg == 0

    # Quantum C-grid extension ladder per q (exact rule of flq_aggregate.py)
    ext_rows = []
    qext_cols = {k: [] for k in ["qext_stage", "qext_C", "qext_cv_acc", "qext_acc", "qext_stage0_same_pick", "lead_best_qext"]}
    stage_chosen = {}
    for q in Q_NEW:
        g = df[df.q == q]
        chosen = None
        for stg in range(EXT_STAGES + 1):
            lo_e, hi_e = -6 - 2 * stg, 8 + 2 * stg
            picks_C = []
            for _, r in g.iterrows():
                Cs = [float(x) for x in str(r["qx_C"]).split(";")]
                cvs = [float(x) for x in str(r["qx_cv_acc"]).split(";")]
                ji = stage_pick(Cs, cvs, lo_e, hi_e)
                picks_C.append(Cs[ji])
            picks_C = np.array(picks_C)
            sh_lo = float(np.isclose(picks_C, 10.0 ** lo_e).mean())
            sh_hi = float(np.isclose(picks_C, 10.0 ** hi_e).mean())
            is_read = 0
            if chosen is None and ((sh_lo <= EDGE_MAX and sh_hi <= EDGE_MAX) or stg == EXT_STAGES):
                chosen = stg
                is_read = 1
            ext_rows.append(
                {
                    "q": int(q),
                    "stage": int(stg),
                    "C_low": 10.0 ** lo_e,
                    "C_high": 10.0 ** hi_e,
                    "n_units": int(len(g)),
                    "share_at_lower_end": sh_lo,
                    "share_at_upper_end": sh_hi,
                    "stage_read": is_read,
                }
            )
        stage_chosen[q] = chosen

    for _, r in df.iterrows():
        q = int(r["q"])
        stg = stage_chosen[q]
        Cs = [float(x) for x in str(r["qx_C"]).split(";")]
        cvs = [float(x) for x in str(r["qx_cv_acc"]).split(";")]
        accs = [float(x) for x in str(r["qx_acc"]).split(";")]
        j0 = stage_pick(Cs, cvs, -6, 8)
        js = stage_pick(Cs, cvs, -6 - 2 * stg, 8 + 2 * stg)
        qext_cols["qext_stage"].append(int(stg))
        qext_cols["qext_C"].append(float(Cs[js]))
        qext_cols["qext_cv_acc"].append(float(cvs[js]))
        qext_cols["qext_acc"].append(float(accs[js]))
        qext_cols["qext_stage0_same_pick"].append(int(np.isclose(Cs[j0], float(r["q_A_C"]))))
        qext_cols["lead_best_qext"].append(float(accs[js]) - float(r["best_all_acc"]))
    for k, v in qext_cols.items():
        df[k] = v
    ext_df = pd.DataFrame(ext_rows)

    st_to = load_to_m3_stored()
    cps_t = pd.read_csv(os.path.join(STORED_SVC, "combined_per_seed.csv"), float_precision="round_trip")
    t_flq_ps = pd.read_csv(os.path.join(STORED_FLQ, "per_seed.csv"), float_precision="round_trip")
    t_flq_ser = pd.read_csv(os.path.join(STORED_FLQ, "series.csv"), float_precision="round_trip")
    t_flq_dec = json.load(open(os.path.join(STORED_FLQ, "decision.json"), encoding="utf-8"))

    # series.csv (stored TO q=4..16 + this run TO q=20..32)
    BEST = "best classical model (19 candidates)"
    RBF_NC = "tuned RBF SVM, no cap"
    BEXT = "best classical model (19 candidates), quantum C grid after the widening rule"
    ser_rows = []
    for m in MODELS:
        for q in Q_STORED:
            g0 = st_to[(st_to.model == m) & (st_to.q == q)]
            for ss, seeds in SEEDSETS.items():
                g = g0[g0.seed.isin(seeds)].sort_values("seed")
                for comp, qc, cc in [(BEST, "q_A_acc", "best_all_acc"), (RBF_NC, "q_A_acc", "rbf_A_acc")]:
                    r = paired(g[qc], g[cc])
                    ser_rows.append({"model": m, "q": int(q), "seedset": ss, "comparator": comp, "source": "stored_train_only", **r})
        for q in Q_NEW:
            g0 = df[(df.model == m) & (df.q == q)]
            for ss, seeds in SEEDSETS.items():
                g = g0[g0.seed.isin(seeds)].sort_values("seed")
                for comp, qc, cc in [
                    (BEST, "q_A_acc", "best_all_acc"),
                    (RBF_NC, "q_A_acc", "rbf_A_acc"),
                    (BEXT, "qext_acc", "best_all_acc"),
                ]:
                    r = paired(g[qc], g[cc])
                    ser_rows.append({"model": m, "q": int(q), "seedset": ss, "comparator": comp, "source": "this run", **r})
    ser_df = pd.DataFrame(ser_rows)

    # concentration.csv (200 q<=16 units from conc_q4_16 + 160 q>=20 units from df)
    conc_rows = []
    for m in MODELS:
        for q in Q_STORED + Q_NEW:
            if q in Q_STORED:
                g = conc_q4_16[(conc_q4_16.model == m) & (conc_q4_16.q == q)]
                st_g = st_to[(st_to.model == m) & (st_to.q == q)]
                st_om = float(st_g["offdiag_mean"].mean())
                st_f1e3 = float(st_g["offdiag_frac_lt_1e-3"].mean())
                st_er = float(st_g["eff_rank"].mean())
                g_rq = np.nan
                pf_tr = np.nan
            else:
                g = df[(df.model == m) & (df.q == q)]
                st_om = st_f1e3 = st_er = np.nan
                g_rq = float(g["g_rbf_to_q"].mean())
                pf_tr = float(g["pos_frac_train"].mean())
            om = float(g["offdiag_mean"].mean())
            f1e3 = float(g["offdiag_frac_lt_1e-3"].mean())
            er = float(g["eff_rank"].mean())
            ntr = float(g["n_train"].mean())
            is_conc = int((om < CONC_MEAN) or (f1e3 > CONC_FRAC))
            conc_rows.append(
                {
                    "model": m,
                    "q": int(q),
                    "n_train": ntr,
                    "offdiag_mean": om,
                    "offdiag_sd": float(g["offdiag_sd"].mean()),
                    "offdiag_frac_lt_1e-3": f1e3,
                    "offdiag_frac_lt_1e-2": float(g["offdiag_frac_lt_1e-2"].mean()),
                    "offdiag_frac_rounded_to_zero": float(g["offdiag_frac_rounded_to_zero"].mean()),
                    "offdiag_unrounded_median": float(g["offdiag_unrounded_median"].mean()),
                    "eff_rank": er,
                    "g_rbf_to_q": g_rq,
                    "pos_frac_train": pf_tr,
                    "eff_rank_over_n": float(er / ntr),
                    "n_units": int(len(g)),
                    "offdiag_mean_sd_over_seeds": float(g["offdiag_mean"].std(ddof=1)),
                    "stored_to_offdiag_mean": st_om,
                    "stored_to_offdiag_frac_lt_1e-3": st_f1e3,
                    "stored_to_eff_rank": st_er,
                    "max_abs_test_angle_max": float(g["max_abs_test_angle"].max()),
                    "units_with_test_outside_range": int((g["test_rows_outside_range"] > 0).sum()),
                    "concentrated": is_conc,
                }
            )
    conc_df = pd.DataFrame(conc_rows)

    # edge_shares.csv
    erows = []
    for q in Q_NEW:
        g = df[df.q == q]
        erows.append(
            {
                "q": int(q),
                "n_units": int(len(g)),
                "q_A_C_lo_share": float(g["q_A_C_lo"].mean()),
                "q_A_C_hi_share": float(g["q_A_C_hi"].mean()),
                "rbf_A_C_lo_share": float(g["rbf_A_C_lo"].mean()),
                "rbf_A_C_hi_share": float(g["rbf_A_C_hi"].mean()),
                "rbf_A_gamma_lo_share": float(g["rbf_A_gamma_lo"].mean()),
                "rbf_A_gamma_hi_share": float(g["rbf_A_gamma_hi"].mean()),
                "lin_A_C_lo_share": float(g["lin_A_C_lo"].mean()),
                "lin_A_C_hi_share": float(g["lin_A_C_hi"].mean()),
                "quantum_grid_stage_read_after_the_widening_rule": int(g["qext_stage"].max()),
                "quantum_pick_changed_by_the_widening_rule": int((~np.isclose(g["qext_C"].astype(float), g["q_A_C"].astype(float), rtol=1e-9)).sum()),
                "ladder_stage_0_pick_equals_stored_grid_pick": int(g["qext_stage0_same_pick"].sum()),
            }
        )
    edge_df = pd.DataFrame(erows)

    # picks.csv
    prows = []
    for scope, g0 in [("both encoders", df)] + [(m, df[df.model == m]) for m in MODELS]:
        for q in Q_NEW:
            g = g0[g0.q == q]
            for cname, _, _ in POOL:
                prows.append(
                    {
                        "scope": scope,
                        "q": int(q),
                        "candidate": cname,
                        "n_units": int(len(g)),
                        "picked": int((g["best_all_pick"] == cname).sum()),
                        "mean_cv_acc": float(g[slug(cname) + "_cv_acc"].mean()),
                        "mean_test_acc": float(g[slug(cname) + "_acc"].mean()),
                    }
                )
    picks_df = pd.DataFrame(prows)

    # kernel_checks.csv
    krows = []
    for m in MODELS:
        for q in Q_NEW:
            g = df[(df.model == m) & (df.q == q)]
            def mx(c):
                return float(g[c].astype(float).max()) if c in g.columns and g[c].notna().any() else np.nan
            krows.append(
                {
                    "model": m,
                    "q": int(q),
                    "n_units": int(len(g)),
                    "kernel_by": "; ".join(sorted(set(g["kernel_method"].astype(str)))),
                    "state_vectors_on": "; ".join(sorted(set(g["sv_device"].dropna().astype(str)))) if "sv_device" in g.columns else "",
                    "units_within_tolerance": int(g["kernel_checks_within_tolerance"].sum()),
                    "largest_difference_between_routines": mx("kernel_checks_largest"),
                    "largest_state_vector_vs_mps": mx("check_max_abs_state_vector_vs_mps"),
                    "largest_mps_vs_circuit_tensor_network": mx("check_max_abs_mps_vs_circuit_tensor_network"),
                    "largest_discarded_weight": mx("mps_discarded_weight_max"),
                    "units_with_state_vectors_on_a_sample_of_pairs": int(g["sv_sample_pairs"].notna().sum()) if "sv_sample_pairs" in g.columns else 0,
                    "pairs_in_the_sample_per_unit": mx("sv_sample_pairs"),
                    "largest_state_vector_sample_vs_mps": mx("check_max_abs_state_vector_sample_vs_mps"),
                    "rounded_entries_that_differ_state_vector_vs_mps": float(g["check_n_rounded_entries_differ_state_vector_vs_mps"].sum()) if "check_n_rounded_entries_differ_state_vector_vs_mps" in g.columns and g["check_n_rounded_entries_differ_state_vector_vs_mps"].notna().any() else np.nan,
                    "rounded_entries_that_differ_mps_vs_circuit_tensor_network": float(g["check_n_rounded_entries_differ_mps_vs_circuit_tensor_network"].sum()),
                    "degenerate_units": int(g["degenerate"].sum()),
                    "max_abs_test_angle_max": float(g["max_abs_test_angle"].max()),
                    "units_with_test_outside_range": int((g["test_rows_outside_range"] > 0).sum()),
                    "cpu_models_build": "; ".join(sorted(set(g["cpu_model_build"].astype(str)))),
                    "n_build_hosts": int(g["host_build"].nunique()),
                }
            )
    kchk_df = pd.DataFrame(krows)

    # cap_counts.csv and cost.csv
    caprows = []
    for q in Q_NEW:
        g = df[df.q == q]
        for arm, nm in [("q", "quantum SVM"), ("rbf", "RBF SVM"), ("lin", "linear SVM")]:
            caprows.append(
                {
                    "q": int(q),
                    "arm": nm,
                    "n_units": int(len(g)),
                    "cv_fits": int(g[f"{arm}_n_cv_fits"].sum()),
                    "cv_fits_at_the_stored_cap": int(g[f"{arm}_cap_n_cv_hit"].sum()),
                    "cv_fits_not_ended_without_cap": int(g[f"{arm}_nocap_n_cv_not_ended"].sum()),
                    "scored_fits_ended_without_cap": int(g[f"{arm}_A_refit_ended_without_cap"].sum()),
                    "pick_changed_by_removing_the_cap": int((g[f"{arm}_A_same_pick_as_cap"] == 0).sum()),
                    "selection_B_differs_from_A": int((g[f"{arm}_B_same_pick_as_A"] == 0).sum()),
                    "fits_below_the_cap_whose_iterations_differ_between_the_passes": int(g[f"{arm}_nohit_n_iterations_differ"].sum()),
                    "longest_fit_without_cap_sec": float(g[f"{arm}_nocap_max_sec_ended"].max()),
                    "most_iterations_without_cap": float(g[f"{arm}_nocap_max_iter_ended"].max()),
                }
            )
    cap_df = pd.DataFrame(caprows)

    costrows = []
    for q in Q_NEW:
        g = df[df.q == q]
        for arm in ARMS:
            costrows.append(
                {
                    "q": int(q),
                    "arm": arm,
                    "n_units": int(len(g)),
                    "cpu_hours": float((g[f"{arm}_sec"] * g[f"{arm}_n_cpus"]).sum() / 3600.0),
                    "median_minutes_per_unit": float(g[f"{arm}_sec"].median() / 60.0),
                    "n_hosts": int(g[f"{arm}_host"].nunique()),
                    "cpu_models": "; ".join(sorted(set(g[f"{arm}_cpu_model"].astype(str)))),
                }
            )
    cost_df = pd.DataFrame(costrows)

    # growth_paired.csv (paired against matched TO q=16 baseline)
    lead_u = pd.concat(
        [
            st_to[["model", "q", "seed", "lead_best"]].rename(columns={"lead_best": "lead"}),
            df[["model", "q", "seed", "lead_best"]].rename(columns={"lead_best": "lead"}),
        ],
        ignore_index=True,
    )
    grows = []
    for m in MODELS:
        for qa, qb in [(16, q) for q in Q_NEW] + list(zip(Q_NEW[:-1], Q_NEW[1:])):
            for ss, seeds in SEEDSETS.items():
                A = lead_u[(lead_u.model == m) & (lead_u.q == qa) & lead_u.seed.isin(seeds)].sort_values("seed")
                B = lead_u[(lead_u.model == m) & (lead_u.q == qb) & lead_u.seed.isin(seeds)].sort_values("seed")
                r = paired(B["lead"].to_numpy(float), A["lead"].to_numpy(float))
                grows.append(
                    {
                        "model": m,
                        "q_earlier": int(qa),
                        "q_later": int(qb),
                        "seedset": ss,
                        "n_seeds": r["n_seeds"],
                        "lead_at_the_earlier_q": r["mean_comparator"],
                        "lead_at_the_later_q": r["mean_quantum"],
                        "difference": r["delta_mean"] if "delta_mean" in r else r["lead"],
                        "difference_sd": r["lead_sd"],
                        "seeds_up": r["seeds_ahead"],
                        "seeds_equal": r["seeds_tied"],
                        "seeds_down": r["seeds_behind"],
                        "p_two_sided_unadjusted": r["p_two_sided"],
                    }
                )
    grow_df = pd.DataFrame(grows)

    # perceptron_ladder.csv (using mlp_pca_s0..s3_cv_acc stored directly in df)
    lrows = []
    for scope, ms in [("both encoders", MODELS)] + [(m, [m]) for m in MODELS]:
        for q in Q_NEW:
            g = df[df.model.isin(ms) & (df.q == q)]
            s0 = g["mlp_pca_s0_cv_acc"].to_numpy(float)
            s1 = g["mlp_pca_s1_cv_acc"].to_numpy(float)
            s2 = g["mlp_pca_s2_cv_acc"].to_numpy(float)
            s3 = g["mlp_pca_s3_cv_acc"].to_numpy(float)
            pat = g["mlp_pca_pat"].astype(float)
            lr = g["mlp_pca_lr"].astype(float)
            al = g["mlp_pca_alpha"].astype(float)
            net = g["mlp_pca_net"].astype(str)
            lrows.append(
                {
                    "source": "this run",
                    "scope": scope,
                    "qubits": str(int(q)),
                    "n_units": int(len(g)),
                    "units_where_it_is_the_best_classical_model": int((g["best_all_pick"] == "pca:mlp_widest_stage").sum()),
                    "share_pick_at_the_longest_patience": float(np.isclose(pat, 400.0).mean()),
                    "share_pick_in_the_largest_networks": float(net.isin(["1024-512", "512-256-128"]).mean()),
                    "share_pick_at_the_highest_learning_rate": float(np.isclose(lr, 0.1).mean()),
                    "share_pick_at_the_lowest_learning_rate": float(np.isclose(lr, 1e-4).mean()),
                    "share_pick_at_the_highest_alpha": float(np.isclose(al, 10.0).mean()),
                    "share_pick_at_alpha_zero": float((al == 0).mean()),
                    "best_cv_acc_stage_0": float(s0.mean()),
                    "best_cv_acc_up_to_stage_1": float(s1.mean()),
                    "best_cv_acc_up_to_stage_2": float(s2.mean()),
                    "best_cv_acc_up_to_stage_3": float(s3.mean()),
                    "cv_gain_stage_2_to_3": float((s3 - s2).mean()),
                    "units_where_stage_3_raises_the_best_cv": int((s3 > s2 + 1e-12).sum()),
                }
            )
    lad_df = pd.DataFrame(lrows)

    # Outcomes and decision.json
    def cell(comp, m, q, ss):
        r = ser_df[(ser_df.comparator == comp) & (ser_df.model == m) & (ser_df.q == q) & (ser_df.seedset == ss)]
        return r.iloc[0].to_dict() if len(r) else None

    ref_to_q16 = {m: {ss: cell(BEST, m, 16, ss)["lead"] for ss in SEEDSETS} for m in MODELS}
    ref_t_q16 = {}
    for m in MODELS:
        sub_t16 = cps_t[(cps_t.model == m) & (cps_t.q == 16)].copy()
        sub_t16["lead"] = sub_t16["q_A_acc"].to_numpy(float) - sub_t16["best_all_acc"].to_numpy(float)
        ref_t_q16[m] = {ss: float(sub_t16[sub_t16.seed.isin(seeds)]["lead"].mean()) for ss, seeds in SEEDSETS.items()}

    dec = {
        "post_hoc": True,
        "prep": "train_only",
        "complete_qubit_counts": Q_NEW,
        "units_complete": int(len(df)),
        "units_degenerate": n_deg,
        "unclipped_angle_audit": {
            "max_abs_train_angle": float(df["max_abs_train_angle"].max()),
            "max_abs_test_angle": float(df["max_abs_test_angle"].max()),
            "units_with_test_outside_range": int((df["test_rows_outside_range"] > 0).sum()),
            "total_test_rows_outside_range": int(df["test_rows_outside_range"].sum()),
        },
        "stored_to_lead_at_16_m3": ref_to_q16,
        "stored_t_lead_at_16_svc": ref_t_q16,
        "per_qubit_count": {},
        "per_qubit_count_after_the_widening_rule": {},
        "per_qubit_count_vs_stored_t_ref": {},
        "headline": {},
        "headline_after_the_widening_rule": {},
        "headline_vs_stored_t_ref": {},
        "concentrated": {},
    }

    for comp, tag, ref_dict in [
        (BEST, "per_qubit_count", ref_to_q16),
        (BEXT, "per_qubit_count_after_the_widening_rule", ref_to_q16),
        (BEST, "per_qubit_count_vs_stored_t_ref", ref_t_q16),
    ]:
        for m in MODELS:
            dec[tag][m] = {}
            ref = ref_dict[m]
            for q in Q_NEW:
                c0, c1, ca = cell(comp, m, q, "s0-9"), cell(comp, m, q, "s10-19"), cell(comp, m, q, "s0-19")
                cat = category(c0, c1, ca, ref["s0-9"], ref["s10-19"], ref["s0-19"])
                dec[tag][m][str(q)] = {
                    "outcome": cat,
                    "words": WORDS[cat],
                    "lead": {"s0-9": c0["lead"], "s10-19": c1["lead"], "s0-19": ca["lead"]},
                    "reading": {"s0-9": c0["reading"], "s10-19": c1["reading"], "s0-19": ca["reading"]},
                    "p_adjusted": {"s0-9": c0["p_adjusted"], "s10-19": c1["p_adjusted"], "s0-19": ca["p_adjusted"]},
                    "seeds_ahead": {"s0-9": c0["seeds_ahead"], "s10-19": c1["seeds_ahead"], "s0-19": ca["seeds_ahead"]},
                    "ratio_to_the_stored_lead_at_16": ca["lead"] / ref["s0-19"],
                    "above_the_stored_lead_at_16": {"s0-9": bool(c0["lead"] > ref["s0-9"]), "s10-19": bool(c1["lead"] > ref["s10-19"])},
                    "replicated_on_the_second_seed_set": bool(c0["reading"] == c1["reading"]),
                }

    for tag_h, tag in [
        ("headline", "per_qubit_count"),
        ("headline_after_the_widening_rule", "per_qubit_count_after_the_widening_rule"),
        ("headline_vs_stored_t_ref", "per_qubit_count_vs_stored_t_ref"),
    ]:
        for m in MODELS:
            cats = [dec[tag][m][str(q)]["outcome"] for q in Q_HEAD]
            dec[tag_h][m] = max(cats, key=ORDER.index)
        hs = [dec[tag_h][m] for m in MODELS]
        dec[tag_h]["both encoders"] = hs[0] if hs[0] == hs[1] else ("MIXED: " + "; ".join(f"{m}: {h}" for m, h in zip(MODELS, hs)))

    for _, r in conc_df.iterrows():
        dec["concentrated"].setdefault(r["model"], {})[str(int(r["q"]))] = int(r["concentrated"])
    dec["quantum_grid"] = {
        str(int(r["q"])): {
            "stage_read": int(r["stage"]),
            "share_at_lower_end": float(r["share_at_lower_end"]),
            "share_at_upper_end": float(r["share_at_upper_end"]),
        }
        for _, r in ext_df[ext_df.stage_read == 1].iterrows()
    }
    dec["quantum_grid_stage0"] = {
        str(int(r["q"])): {
            "share_at_lower_end": float(r["share_at_lower_end"]),
            "share_at_upper_end": float(r["share_at_upper_end"]),
        }
        for _, r in ext_df[ext_df.stage == 0].iterrows()
    }

    # variant_comparison.csv (24 rows: 2 enc x 4 q x 3 seedsets)
    vc_rows = []
    n_cat_changed = 0
    for m in MODELS:
        for q in Q_NEW:
            cat_to = dec["per_qubit_count"][m][str(q)]["outcome"]
            cat_t = t_flq_dec["per_qubit_count"][m][str(q)]["outcome"]
            cat_sc = "SAME" if cat_to == cat_t else "CHANGED"
            if cat_sc == "CHANGED":
                n_cat_changed += 1
            for ss, seeds in SEEDSETS.items():
                g_to = df[(df.model == m) & (df.q == q) & df.seed.isin(seeds)].sort_values("seed")
                g_t = t_flq_ps[(t_flq_ps.model == m) & (t_flq_ps.q == q) & t_flq_ps.seed.isin(seeds)].sort_values("seed")
                d_to = g_to["lead_best"].to_numpy(float)
                d_t = g_t["lead_best"].to_numpy(float)
                diff = d_to - d_t
                s_to = cell(BEST, m, q, ss)
                s_t = t_flq_ser[(t_flq_ser.comparator == BEST) & (t_flq_ser.model == m) & (t_flq_ser.q == q) & (t_flq_ser.seedset == ss)].iloc[0]
                vc_rows.append(
                    {
                        "model": m,
                        "q": int(q),
                        "seedset": ss,
                        "n_seeds": int(len(diff)),
                        "lead_train_only": float(d_to.mean()),
                        "lead_transductive": float(d_t.mean()),
                        "difference_mean": float(diff.mean()),
                        "difference_sd": float(diff.std(ddof=1)),
                        "difference_min": float(diff.min()),
                        "difference_max": float(diff.max()),
                        "to_seed_min": float(d_to.min()),
                        "to_seed_max": float(d_to.max()),
                        "t_seed_min": float(d_t.min()),
                        "t_seed_max": float(d_t.max()),
                        "p_two_sided_difference": signflip_two_sided(diff),
                        "p_adj_12_train_only": float(s_to["p_adjusted"]),
                        "p_adj_12_transductive": float(s_t["p_adjusted"]),
                        "reading_T": str(s_t["reading"]),
                        "reading_TO": str(s_to["reading"]),
                        "reading_same_or_changed": "SAME" if str(s_t["reading"]) == str(s_to["reading"]) else "CHANGED",
                        "cell_category_T": str(cat_t),
                        "cell_category_TO": str(cat_to),
                        "cell_category_same_or_changed": cat_sc,
                    }
                )
    vc_df = pd.DataFrame(vc_rows)

    hl_same = (
        dec["headline"]["both encoders"] == t_flq_dec["headline"]["both encoders"]
        and dec["headline_after_the_widening_rule"]["both encoders"] == t_flq_dec["headline_after_the_widening_rule"]["both encoders"]
    )
    dec["headline_stored_transductive"] = t_flq_dec["headline"]["both encoders"]
    dec["headline_same_or_changed"] = "SAME" if hl_same else "CHANGED"
    dec["cell_categories_changed_of_8"] = int(n_cat_changed)
    dec["seedset_readings_changed_of_24"] = int((vc_df["reading_same_or_changed"] == "CHANGED").sum())

    return df, ser_df, conc_df, edge_df, ext_df, picks_df, kchk_df, cap_df, cost_df, grow_df, lad_df, vc_df, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    df = load_parts(a.parts)
    conc_q4_16 = pd.read_csv(os.path.join(a.parts, "conc_q4_16.csv"), float_precision="round_trip")
    svspot_df = pd.read_csv(os.path.join(a.parts, "sv_spot_check.csv"), float_precision="round_trip")

    df, ser_df, conc_df, edge_df, ext_df, picks_df, kchk_df, cap_df, cost_df, grow_df, lad_df, vc_df, dec = compute_all(df, conc_q4_16, svspot_df)

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    if os.path.exists(ce_path):
        dec["clean_export_check"] = json.load(open(ce_path, encoding="utf-8"))

    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)
    ser_df.to_csv(os.path.join(a.out, "series.csv"), index=False)
    conc_df.to_csv(os.path.join(a.out, "concentration.csv"), index=False)
    edge_df.to_csv(os.path.join(a.out, "edge_shares.csv"), index=False)
    ext_df.to_csv(os.path.join(a.out, "extension.csv"), index=False)
    picks_df.to_csv(os.path.join(a.out, "picks.csv"), index=False)
    kchk_df.to_csv(os.path.join(a.out, "kernel_checks.csv"), index=False)
    cap_df.to_csv(os.path.join(a.out, "cap_counts.csv"), index=False)
    cost_df.to_csv(os.path.join(a.out, "cost.csv"), index=False)
    grow_df.to_csv(os.path.join(a.out, "growth_paired.csv"), index=False)
    lad_df.to_csv(os.path.join(a.out, "perceptron_ladder.csv"), index=False)
    svspot_df.to_csv(os.path.join(a.out, "sv_spot_check.csv"), index=False)
    vc_df.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(dec, fh, indent=2)
    print(
        f"flqto_aggregate=DONE units={len(df)} headline={dec['headline']['both encoders']} "
        f"verdict={dec['headline_same_or_changed']}"
    )


if __name__ == "__main__":
    main()
