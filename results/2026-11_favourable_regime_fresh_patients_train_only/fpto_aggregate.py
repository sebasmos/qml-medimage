#!/usr/bin/env python
"""
fpto_aggregate.py -- results/2026-11_favourable_regime_fresh_patients_train_only (GAP-5c).

Aggregates the 70 train-only fresh-patient unit CSVs under parts/, compares against
results/2026-11_favourable_regime_fresh_patients/ (stored T), and evaluates both the
primary matched TO 20-seed M3_pca_mlp_s3_nocap reference range and the secondary stored
T 20-seed reference range. Writes per_unit.csv, per_draw.csv, contrasts.csv, by_q.csv,
reference_range.csv, picks.csv, fits.csv, variant_comparison.csv, and decision.json.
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
STORED_FP = os.path.join(RES, "2026-11_favourable_regime_fresh_patients")
STORED_SVC = os.path.join(RES, "2026-11_favourable_regime_svm_converged")
STORED_FDP = os.path.join(RES, "2026-11_favourable_regime_disjoint_pool")
STORED_FTO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_EXT = os.path.join(RES, "2026-11_favourable_regime_controls_ext")

MODELS = ["medsiglip-448-v2", "rad-dino"]
QS = [4, 6, 8, 11, 16]
N_DRAWS = 7
ALPHA = 0.05
N_ENC = 2
FAMILY_STORED = 12
TOL = 1e-12

CAND = [
    ("pca:logreg", "k4_pca_logreg"),
    ("pca:svm_rbf", "rbf_cap"),
    ("pca:rf", "pca_rf"),
    ("pca:hgb", "pca_hgb"),
    ("pca:mlp", "pca_mlp"),
    ("full:logreg", "k4_full_logreg"),
    ("full:svm_rbf", "k4_full_rbf"),
    ("full:rf", "full_rf"),
    ("full:hgb", "full_hgb"),
    ("full:mlp", "full_mlp"),
    ("pca:krr_rbf", "krr_rbf"),
    ("pca:mlp_stage_grids", "pca_mlpw"),
    ("pca:hgb_retuned", "pca_hgb_rt"),
    ("full:mlp_stage_grids", "full_mlpw"),
    ("full:hgb_retuned", "full_hgb_rt"),
    ("pca:svm_rbf_no_cap", "rbf_A"),
    ("pca:svm_linear_no_cap", "lin_A"),
]


def signflip_two_sided(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    h = n // 2
    s1 = np.array(list(itertools.product([-1.0, 1.0], repeat=h))) @ d[:h]
    s2 = np.array(list(itertools.product([-1.0, 1.0], repeat=n - h))) @ d[h:]
    means = (s1[:, None] + s2[None, :]) / n
    return float(np.mean(np.abs(means) >= abs(d.mean()) - TOL))


def test_draws(d):
    d = np.asarray(d, dtype=float)
    p = signflip_two_sided(d)
    return {
        "n_draws": int(len(d)),
        "lead_mean": float(d.mean()),
        "lead_sd_over_draws": float(d.std(ddof=1)),
        "lead_min": float(d.min()),
        "lead_max": float(d.max()),
        "draws_ahead": int((d > TOL).sum()),
        "draws_tied": int((np.abs(d) <= TOL).sum()),
        "draws_behind": int((d < -TOL).sum()),
        "p_two_sided": p,
        "smallest_attainable_p": 2.0 / (2 ** len(d)),
    }


def load_parts(parts_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, "*_bsp_r2_q*_d*.csv")))
    if len(files) != 70:
        raise RuntimeError(f"Expected 70 part files in {parts_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
    df["draw"] = df["draw_or_seed"].astype(int)
    df["q"] = df["q"].astype(int)
    return df.sort_values(["model", "q", "draw"]).reset_index(drop=True)


def load_to_m3_reference():
    """Exact 20-seed TO M3_pca_mlp_s3_nocap per-seed and per-q leads on s20."""
    s20 = pd.read_csv(os.path.join(STORED_FDP, "s20_ctrl_per_seed.csv"), float_precision="round_trip")
    fto = pd.read_csv(os.path.join(STORED_FTO, "per_seed.csv"), float_precision="round_trip")
    fto = fto[fto.label == "huang"].copy()
    keep_fto = [
        "model", "q", "seed",
        "pca_rf_cv_acc", "pca_rf_acc", "pca_hgb_cv_acc", "pca_hgb_acc", "pca_mlp_cv_acc", "pca_mlp_acc",
        "full_rf_cv_acc", "full_rf_acc", "full_hgb_cv_acc", "full_hgb_acc", "full_mlp_cv_acc", "full_mlp_acc",
    ]
    mg = s20.merge(fto[keep_fto], on=["model", "q", "seed"])
    for st in ["full_hgb_rt", "full_mlp_s1", "pca_mlp_s2", "pca_mlp_s3"]:
        u = pd.read_csv(os.path.join(STORED_EXT, f"stage_{st}_units.csv"), float_precision="round_trip")
        u = u[u.design == "s20"].rename(columns={"unit_index": "seed"})
        mg = mg.merge(u[["model", "q", "seed", f"{st}_cv_acc", f"{st}_acc"]], on=["model", "q", "seed"])
    cands = [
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
    cv_mat = np.column_stack([mg[c[0]].to_numpy(float) for c in cands])
    acc_mat = np.column_stack([mg[c[1]].to_numpy(float) for c in cands])
    best_j = np.argmax(cv_mat, axis=1)
    mg["best_acc"] = acc_mat[np.arange(len(mg)), best_j]
    mg["lead"] = mg["k5_q_nocap_acc"].to_numpy(float) - mg["best_acc"]
    seed_map, q_map = {}, {}
    for m in MODELS:
        sub = mg[mg.model == m]
        seed_map[m] = sub.groupby("seed")["lead"].mean().sort_index().to_numpy(float)
        q_map[m] = {int(q): float(sub[sub.q == q]["lead"].mean()) for q in QS}
    return seed_map, q_map


def load_t_svc_reference():
    """Exact stored T 20-seed reference from 2026-11_favourable_regime_svm_converged."""
    cps = pd.read_csv(os.path.join(STORED_SVC, "combined_per_seed.csv"), float_precision="round_trip")
    seed_map, q_map = {}, {}
    for m in MODELS:
        sub = cps[cps.model == m].copy()
        sub["lead"] = sub["q_A_acc"].to_numpy(float) - sub["best_all_acc"].to_numpy(float)
        seed_map[m] = sub.groupby("seed")["lead"].mean().sort_index().to_numpy(float)
        q_map[m] = {int(q): float(sub[sub.q == q]["lead"].mean()) for q in QS}
    return seed_map, q_map


def eval_outcome(readings, positions):
    if any(readings[m] == "behind" for m in MODELS):
        return "LEAD REVERSED ON FRESH PATIENTS"
    if not all(readings[m] == "ahead" for m in MODELS):
        return "LEAD NOT SHOWN ON FRESH PATIENTS"
    if any(positions[m] == "below" for m in MODELS):
        return "LEAD PRESENT ON FRESH PATIENTS BUT SMALLER"
    return "LEAD PRESENT ON FRESH PATIENTS AT A SIZE INSIDE THE STORED RANGE"


def compute_all(df):
    assert len(df) == 70, f"Expected 70 rows, got {len(df)}"
    assert (df["prep"] == "train_only").all()
    n_deg = int(df["degenerate"].sum())
    assert n_deg == 0, f"Found {n_deg} degenerate units"

    to_seed_ref, to_q_ref = load_to_m3_reference()
    t_seed_ref, t_q_ref = load_t_svc_reference()

    t_fp_unit = pd.read_csv(os.path.join(STORED_FP, "per_unit.csv"), float_precision="round_trip")
    t_fp_draw = pd.read_csv(os.path.join(STORED_FP, "per_draw.csv"), float_precision="round_trip")
    t_fp_con = pd.read_csv(os.path.join(STORED_FP, "contrasts.csv"), float_precision="round_trip")
    t_fp_dec = json.load(open(os.path.join(STORED_FP, "decision.json"), encoding="utf-8"))
    counts = json.load(open(os.path.join(STORED_FP, "fresh_pool_counts.json"), encoding="utf-8"))

    # per_draw.csv
    pdr_rows = []
    for m in MODELS:
        for d in range(N_DRAWS):
            g = df[(df.model == m) & (df.draw == d)].sort_values("q")
            assert len(g) == len(QS)
            pdr_rows.append(
                {
                    "model": m,
                    "draw": int(d),
                    "seed_used": int(g["seed_used"].iloc[0]),
                    "n_q": int(len(g)),
                    "q_nc_acc": float(g["q_nc_acc"].mean()),
                    "best_acc": float(g["best_acc"].mean()),
                    "lead": float(g["lead"].mean()),
                    "max_abs_test_angle_max": float(g["max_abs_test_angle"].max()),
                    "test_rows_outside_range_sum": int(g["test_rows_outside_range"].sum()),
                }
            )
    pdr = pd.DataFrame(pdr_rows)

    # reference_range.csv (both primary matched_TO_M3 and secondary stored_T_svc)
    ref_rows = []
    con_rows = []
    readings_to = {}
    pos_to_primary = {}
    pos_to_stored_t = {}

    for m in MODELS:
        d_vec = pdr[pdr.model == m].sort_values("draw")["lead"].to_numpy(float)
        r = test_draws(d_vec)
        nd = len(d_vec)
        p_adj = float(min(1.0, N_ENC * r["p_two_sided"]))
        reading = "ahead" if (r["lead_mean"] > 0 and p_adj < ALPHA) else ("behind" if (r["lead_mean"] < 0 and p_adj < ALPHA) else "tie")
        readings_to[m] = reading

        means_to = np.array([to_seed_ref[m][list(c)].mean() for c in itertools.combinations(range(20), nd)])
        lo_to, hi_to = float(np.quantile(means_to, 0.025)), float(np.quantile(means_to, 0.975))
        pos_to = "below" if r["lead_mean"] < lo_to else ("above" if r["lead_mean"] > hi_to else "inside")
        pos_to_primary[m] = pos_to

        means_t = np.array([t_seed_ref[m][list(c)].mean() for c in itertools.combinations(range(20), nd)])
        lo_t, hi_t = float(np.quantile(means_t, 0.025)), float(np.quantile(means_t, 0.975))
        pos_t = "below" if r["lead_mean"] < lo_t else ("above" if r["lead_mean"] > hi_t else "inside")
        pos_to_stored_t[m] = pos_t

        for tag, s_vec, means_arr, lo, hi, pos in [
            ("matched_TO_M3", to_seed_ref[m], means_to, lo_to, hi_to, pos_to),
            ("stored_T_svc", t_seed_ref[m], means_t, lo_t, hi_t, pos_t),
        ]:
            ref_rows.append(
                {
                    "reference_source": tag,
                    "model": m,
                    "draws": nd,
                    "subsets_of_the_20_stored_seeds": int(len(means_arr)),
                    "stored_lead_20_seeds": float(s_vec.mean()),
                    "stored_seed_lead_min": float(s_vec.min()),
                    "stored_seed_lead_max": float(s_vec.max()),
                    "mean_of_n_stored_seeds_2.5_percent": lo,
                    "mean_of_n_stored_seeds_97.5_percent": hi,
                    "fresh_lead_mean": r["lead_mean"],
                    "position": pos,
                }
            )

        con_rows.append(
            {
                "prep": "train_only",
                "model": m,
                "quantum_arm": "quantum SVM, no cap",
                "comparator": f"best classical model of {len(CAND)} candidates",
                **r,
                "p_adjusted_two_encoders": p_adj,
                "smallest_attainable_adjusted_p": float(N_ENC * r["smallest_attainable_p"]),
                "reading": reading,
                "p_times_12_as_in_the_stored_tables": float(min(1.0, FAMILY_STORED * r["p_two_sided"])),
                "smallest_attainable_p_times_12": float(min(1.0, FAMILY_STORED * r["smallest_attainable_p"])),
                "quantum_svm_test_acc_mean": float(pdr[pdr.model == m]["q_nc_acc"].mean()),
                "best_classical_test_acc_mean": float(pdr[pdr.model == m]["best_acc"].mean()),
                "stored_to_lead_20_seeds_m3": float(to_seed_ref[m].mean()),
                "ratio_to_stored_to_lead_m3": float(r["lead_mean"] / to_seed_ref[m].mean()),
                "stored_to_range_low": lo_to,
                "stored_to_range_high": hi_to,
                "position_in_stored_to_range": pos_to,
                "stored_t_lead_20_seeds_svc": float(t_seed_ref[m].mean()),
                "ratio_to_stored_t_lead_svc": float(r["lead_mean"] / t_seed_ref[m].mean()),
                "stored_t_range_low": lo_t,
                "stored_t_range_high": hi_t,
                "position_in_stored_t_range": pos_t,
            }
        )

    con = pd.DataFrame(con_rows)
    ref = pd.DataFrame(ref_rows)

    # by_q.csv
    bq_rows = []
    for m in MODELS:
        for q in QS:
            g = df[(df.model == m) & (df.q == q)].sort_values("draw")
            gt = t_fp_unit[(t_fp_unit.model == m) & (t_fp_unit.q == q)].sort_values("draw")
            r = test_draws(g["lead"].to_numpy(float))
            bq_rows.append(
                {
                    "model": m,
                    "q": int(q),
                    "quantum_svm_test_acc": float(g["q_nc_acc"].mean()),
                    "best_classical_test_acc": float(g["best_acc"].mean()),
                    **r,
                    "fresh_transductive_lead_mean": float(gt["lead"].mean()),
                    "stored_to_lead_20_seeds_m3": float(to_q_ref[m][q]),
                    "stored_t_lead_20_seeds_svc": float(t_q_ref[m][q]),
                }
            )
    bq = pd.DataFrame(bq_rows)

    # picks.csv and fits.csv
    pk_rows = []
    for scope, g in [("both encoders", df)] + [(m, df[df.model == m]) for m in MODELS]:
        for name, _ in CAND:
            pk_rows.append({"scope": scope, "candidate": name, "n_units": int(len(g)), "picked": int((g["best_pick"] == name).sum())})
    pk = pd.DataFrame(pk_rows)

    ft_rows = []
    for scope, g in [("both encoders", df)] + [(m, df[df.model == m]) for m in MODELS]:
        ft_rows.append(
            {
                "scope": scope,
                "n_units": int(len(g)),
                **{f"{arm}_cv_fits": int(g[f"{arm}_n_cv_fits"].sum()) for arm in ["q", "rbf", "lin"]},
                **{f"{arm}_cv_fits_at_the_stored_cap": int(g[f"{arm}_cap_n_cv_hit"].sum()) for arm in ["q", "rbf", "lin"]},
                **{f"{arm}_cv_fits_with_no_cap_not_ended": int(g[f"{arm}_nocap_n_cv_not_ended"].sum()) for arm in ["q", "rbf", "lin"]},
                **{f"{arm}_scored_fits_ended_with_no_cap": int(g[f"{arm}_A_refit_ended_without_cap"].sum()) for arm in ["q", "rbf", "lin"]},
                "longest_fit_with_no_cap_seconds": float(g["rbf_nocap_max_sec"].max()),
                "largest_iteration_count_with_no_cap": int(g["rbf_nocap_max_iter"].max()),
                "svm_fits_failed": int(g["n_fits_failed"].sum()),
                "perceptron_reduced_points_in_the_selection": int(g["pca_mlpw_n_pool"].max()),
                "perceptron_full_points_in_the_selection": int(g["full_mlpw_n_pool"].max()),
                "perceptron_cv_fits_at_the_epoch_limit": int(g["pca_mlpw_cv_fits_at_limit"].sum() + g["full_mlpw_cv_fits_at_limit"].sum()),
                "perceptron_cv_fits_failed": int(g["pca_mlpw_n_cv_fits_failed"].sum() + g["full_mlpw_n_cv_fits_failed"].sum()),
                "perceptron_reduced_pick_at_the_largest_networks": int(g["pca_mlpw_net"].isin(["1024-512", "512-256-128"]).sum()),
                "perceptron_reduced_pick_at_patience_400": int((g["pca_mlpw_pat"] == 400).sum()),
                "class_share_training_min": float(g["pos_frac_train"].min()),
                "class_share_training_max": float(g["pos_frac_train"].max()),
                "max_abs_train_angle_max": float(g["max_abs_train_angle"].max()),
                "max_abs_test_angle_max": float(g["max_abs_test_angle"].max()),
                "units_with_test_outside_range": int((g["test_rows_outside_range"] > 0).sum()),
                "total_test_rows_outside_range": int(g["test_rows_outside_range"].sum()),
            }
        )
    ft = pd.DataFrame(ft_rows)

    # variant_comparison.csv (2 encoder-level primary contrasts + 10 by-q rows)
    vc_rows = []
    for m in MODELS:
        d_to = pdr[pdr.model == m].sort_values("draw")["lead"].to_numpy(float)
        d_t = t_fp_draw[t_fp_draw.model == m].sort_values("draw")["lead"].to_numpy(float)
        diff = d_to - d_t
        c_to = con[con.model == m].iloc[0]
        c_t = t_fp_con[t_fp_con.model == m].iloc[0]
        vc_rows.append(
            {
                "level": "encoder_mean_5q",
                "model": m,
                "q": "all_5q",
                "n_draws": int(len(diff)),
                "lead_train_only": float(d_to.mean()),
                "lead_transductive": float(d_t.mean()),
                "difference_mean": float(diff.mean()),
                "difference_sd": float(diff.std(ddof=1)),
                "difference_min": float(diff.min()),
                "difference_max": float(diff.max()),
                "to_draw_min": float(d_to.min()),
                "to_draw_max": float(d_to.max()),
                "t_draw_min": float(d_t.min()),
                "t_draw_max": float(d_t.max()),
                "p_two_sided_difference": signflip_two_sided(diff),
                "p_adj_2enc_train_only": float(c_to["p_adjusted_two_encoders"]),
                "p_adj_2enc_transductive": float(c_t["p_adjusted_two_encoders"]),
                "verdict_T": str(c_t["reading"]),
                "verdict_TO": str(c_to["reading"]),
                "same_or_changed": "SAME" if str(c_t["reading"]) == str(c_to["reading"]) else "CHANGED",
            }
        )
    for m in MODELS:
        for q in QS:
            d_to = df[(df.model == m) & (df.q == q)].sort_values("draw")["lead"].to_numpy(float)
            d_t = t_fp_unit[(t_fp_unit.model == m) & (t_fp_unit.q == q)].sort_values("draw")["lead"].to_numpy(float)
            diff = d_to - d_t
            p_to = signflip_two_sided(d_to)
            p_t = signflip_two_sided(d_t)
            v_to = "ahead" if (d_to.mean() > 0 and p_to < ALPHA) else ("behind" if (d_to.mean() < 0 and p_to < ALPHA) else "tie")
            v_t = "ahead" if (d_t.mean() > 0 and p_t < ALPHA) else ("behind" if (d_t.mean() < 0 and p_t < ALPHA) else "tie")
            vc_rows.append(
                {
                    "level": "by_q_descriptive",
                    "model": m,
                    "q": str(q),
                    "n_draws": int(len(diff)),
                    "lead_train_only": float(d_to.mean()),
                    "lead_transductive": float(d_t.mean()),
                    "difference_mean": float(diff.mean()),
                    "difference_sd": float(diff.std(ddof=1)),
                    "difference_min": float(diff.min()),
                    "difference_max": float(diff.max()),
                    "to_draw_min": float(d_to.min()),
                    "to_draw_max": float(d_to.max()),
                    "t_draw_min": float(d_t.min()),
                    "t_draw_max": float(d_t.max()),
                    "p_two_sided_difference": signflip_two_sided(diff),
                    "p_adj_2enc_train_only": float(p_to),
                    "p_adj_2enc_transductive": float(p_t),
                    "verdict_T": v_t,
                    "verdict_TO": v_to,
                    "same_or_changed": "SAME" if v_t == v_to else "CHANGED",
                }
            )
    vc = pd.DataFrame(vc_rows)

    outcome_to_primary = eval_outcome(readings_to, pos_to_primary)
    outcome_to_stored_t_ref = eval_outcome(readings_to, pos_to_stored_t)
    outcome_t = str(t_fp_dec["outcome"])
    headline_same = (
        outcome_to_primary == outcome_t
        and all(readings_to[m] == "ahead" for m in MODELS)
    )
    decision = {
        "post_hoc": True,
        "prep": "train_only",
        "complete": True,
        "units": int(len(df)),
        "units_expected": 70,
        "draws": N_DRAWS,
        "degenerate_units": n_deg,
        "unclipped_angle_audit": {
            "max_abs_train_angle": float(df["max_abs_train_angle"].max()),
            "max_abs_test_angle": float(df["max_abs_test_angle"].max()),
            "units_with_test_outside_range": int((df["test_rows_outside_range"] > 0).sum()),
            "total_test_rows_outside_range": int(df["test_rows_outside_range"].sum()),
        },
        "outcome_train_only_primary_matched_to_ref": outcome_to_primary,
        "outcome_train_only_vs_stored_t_ref": outcome_to_stored_t_ref,
        "outcome_stored_transductive": outcome_t,
        "headline_same_or_changed": "SAME" if headline_same else "CHANGED",
        "encoder_contrasts_changed": int((vc[vc.level == "encoder_mean_5q"]["same_or_changed"] == "CHANGED").sum()),
        "per_encoder": {
            m: {
                k: (v.item() if hasattr(v, "item") else v)
                for k, v in con[con.model == m].iloc[0].items()
                if k not in ("prep", "model", "quantum_arm", "comparator")
            }
            for m in MODELS
        },
        "lead_by_qubit_count": {
            m: {int(r.q): float(r.lead_mean) for _, r in bq[bq.model == m].iterrows()}
            for m in MODELS
        },
        "best_classical_pick_counts": df["best_pick"].value_counts().to_dict(),
        "pool_counts": {
            k: counts[k]
            for k in [
                "training_pool_rows_outside_all_stored_subsets",
                "test_rows_outside_all_stored_subsets",
                "disjoint_training_draws_that_fit",
                "disjoint_test_draws_that_fit",
                "draws_used",
            ]
        },
        "code_versions": int(df["code_md5"].nunique()),
    }
    return df, pdr, con, bq, ref, pk, ft, vc, decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    df = load_parts(a.parts)
    df, pdr, con, bq, ref, pk, ft, vc, decision = compute_all(df)

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    if os.path.exists(ce_path):
        decision["clean_export_check"] = json.load(open(ce_path, encoding="utf-8"))

    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "per_unit.csv"), index=False)
    pdr.to_csv(os.path.join(a.out, "per_draw.csv"), index=False)
    con.to_csv(os.path.join(a.out, "contrasts.csv"), index=False)
    bq.to_csv(os.path.join(a.out, "by_q.csv"), index=False)
    ref.to_csv(os.path.join(a.out, "reference_range.csv"), index=False)
    pk.to_csv(os.path.join(a.out, "picks.csv"), index=False)
    ft.to_csv(os.path.join(a.out, "fits.csv"), index=False)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    print(
        f"fpto_aggregate=DONE units={len(df)} outcome={decision['outcome_train_only_primary_matched_to_ref']} "
        f"verdict={decision['headline_same_or_changed']}"
    )


if __name__ == "__main__":
    main()
