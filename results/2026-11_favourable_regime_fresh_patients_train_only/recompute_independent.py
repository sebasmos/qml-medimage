#!/usr/bin/env python
"""
Standalone AST-clean zero-repo-import recomputation of
results/2026-11_favourable_regime_fresh_patients_train_only (GAP-5c).

Imports ONLY Python standard library plus numpy and pandas. Recomputes every
aggregate CSV and decision.json field from raw parts/*.csv and read-only stored
reference CSVs, verifying max_abs_diff <= 1e-12 and 0 string/verdict mismatches.
"""
import ast
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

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


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read(), __file__)
    allowed = {"ast", "glob", "itertools", "json", "os", "sys", "numpy", "pandas"}
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                seen.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            seen.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("__import__", "exec", "eval"):
            raise RuntimeError(f"Dynamic import/exec forbidden: {node.func.id}")
    bad = seen - allowed
    if bad:
        raise RuntimeError(f"Disallowed imports in recompute_independent.py: {sorted(bad)}")
    return sorted(seen)


def signflip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    s = np.array(list(itertools.product([-1.0, 1.0], repeat=n))) @ d / n
    return float(np.mean(np.abs(s) >= abs(d.mean()) - TOL))


def check_df_close(actual, expected, label):
    if list(actual.columns) != list(expected.columns) or len(actual) != len(expected):
        raise RuntimeError(f"{label} shape/columns mismatch: actual={actual.shape} expected={expected.shape}")
    max_diff = 0.0
    for col in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[col]) and pd.api.types.is_numeric_dtype(expected[col]):
            a = actual[col].to_numpy(dtype=float)
            b = expected[col].to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            if (np.isnan(a) ^ np.isnan(b)).any():
                raise RuntimeError(f"{label}[{col}] NaN mismatch")
            if (~both_nan).any():
                max_diff = max(max_diff, float(np.max(np.abs(a[~both_nan] - b[~both_nan]))))
        else:
            if not (actual[col].fillna("<NA>").astype(str) == expected[col].fillna("<NA>").astype(str)).all():
                raise RuntimeError(f"{label}[{col}] string mismatch")
    if max_diff > TOL:
        raise RuntimeError(f"{label} max_diff={max_diff:.3e} > {TOL}")
    return max_diff


def main():
    imports = assert_zero_repo_imports()
    files = sorted(glob.glob(os.path.join(HERE, "parts", "*_bsp_r2_q*_d*.csv")))
    if len(files) != 70:
        raise RuntimeError(f"Expected 70 raw part files, found {len(files)}")
    raw = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
    raw["draw"] = raw["draw_or_seed"].astype(int)
    raw["q"] = raw["q"].astype(int)
    raw = raw.sort_values(["model", "q", "draw"]).reset_index(drop=True)

    # Re-verify best_pick and lead from the 17 candidate columns directly on every unit
    for _, r in raw.iterrows():
        assert r["prep"] == "train_only"
        assert float(r["max_abs_train_angle"]) <= 1.0 + 1e-5
        cv = np.array([float(r[p + "_cv_acc"]) for _, p in CAND], dtype=float)
        j = int(np.argmax(cv))
        assert r["best_pick"] == CAND[j][0], f"best_pick mismatch on {r['model']} q={r['q']} d={r['draw']}"
        assert abs(float(r["best_acc"]) - float(r[CAND[j][1] + "_acc"])) <= TOL
        assert abs(float(r["q_nc_acc"]) - float(r["q_A_acc"])) <= TOL
        assert abs(float(r["lead"]) - (float(r["q_nc_acc"]) - float(r["best_acc"]))) <= TOL

    assert float(raw["max_abs_test_angle"].max()) > 1.0, "Expected unclipped max |test_angle| > 1.0"
    assert int((raw["test_rows_outside_range"] > 0).sum()) > 0

    pu_disk = pd.read_csv(os.path.join(HERE, "per_unit.csv"), float_precision="round_trip")
    d_pu = check_df_close(pu_disk, raw, "per_unit.csv")

    # Recompute TO M3 20-seed reference
    s20 = pd.read_csv(os.path.join(STORED_FDP, "s20_ctrl_per_seed.csv"), float_precision="round_trip")
    fto = pd.read_csv(os.path.join(STORED_FTO, "per_seed.csv"), float_precision="round_trip")
    fto = fto[fto.label == "huang"]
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
    cv_m = np.column_stack([mg[c[0]].to_numpy(float) for c in m3_cands])
    ac_m = np.column_stack([mg[c[1]].to_numpy(float) for c in m3_cands])
    mg["lead"] = mg["k5_q_nocap_acc"].to_numpy(float) - ac_m[np.arange(len(mg)), np.argmax(cv_m, axis=1)]

    cps = pd.read_csv(os.path.join(STORED_SVC, "combined_per_seed.csv"), float_precision="round_trip")
    cps["lead"] = cps["q_A_acc"].to_numpy(float) - cps["best_all_acc"].to_numpy(float)

    t_fp_unit = pd.read_csv(os.path.join(STORED_FP, "per_unit.csv"), float_precision="round_trip")
    t_fp_draw = pd.read_csv(os.path.join(STORED_FP, "per_draw.csv"), float_precision="round_trip")
    t_fp_con = pd.read_csv(os.path.join(STORED_FP, "contrasts.csv"), float_precision="round_trip")
    t_fp_dec = json.load(open(os.path.join(STORED_FP, "decision.json"), encoding="utf-8"))

    # Recompute per_draw
    pdr_rows = []
    for m in MODELS:
        for d in range(N_DRAWS):
            g = raw[(raw.model == m) & (raw.draw == d)].sort_values("q")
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
    pdr_exp = pd.DataFrame(pdr_rows)
    d_pdr = check_df_close(pd.read_csv(os.path.join(HERE, "per_draw.csv"), float_precision="round_trip"), pdr_exp, "per_draw.csv")

    # Recompute contrasts and reference_range
    con_rows, ref_rows = [], []
    readings_to, pos_primary = {}, {}
    for m in MODELS:
        d_vec = pdr_exp[pdr_exp.model == m].sort_values("draw")["lead"].to_numpy(float)
        p = signflip_p(d_vec)
        p_adj = float(min(1.0, N_ENC * p))
        rd = "ahead" if (d_vec.mean() > 0 and p_adj < ALPHA) else ("behind" if (d_vec.mean() < 0 and p_adj < ALPHA) else "tie")
        readings_to[m] = rd

        to_s = mg[mg.model == m].groupby("seed")["lead"].mean().sort_index().to_numpy(float)
        t_s = cps[cps.model == m].groupby("seed")["lead"].mean().sort_index().to_numpy(float)
        means_to = np.array([to_s[list(c)].mean() for c in itertools.combinations(range(20), N_DRAWS)])
        means_t = np.array([t_s[list(c)].mean() for c in itertools.combinations(range(20), N_DRAWS)])
        lo_to, hi_to = float(np.quantile(means_to, 0.025)), float(np.quantile(means_to, 0.975))
        lo_t, hi_t = float(np.quantile(means_t, 0.025)), float(np.quantile(means_t, 0.975))
        pos_to = "below" if d_vec.mean() < lo_to else ("above" if d_vec.mean() > hi_to else "inside")
        pos_t = "below" if d_vec.mean() < lo_t else ("above" if d_vec.mean() > hi_t else "inside")
        pos_primary[m] = pos_to

        for tag, s_v, m_arr, lo, hi, pos in [
            ("matched_TO_M3", to_s, means_to, lo_to, hi_to, pos_to),
            ("stored_T_svc", t_s, means_t, lo_t, hi_t, pos_t),
        ]:
            ref_rows.append(
                {
                    "reference_source": tag,
                    "model": m,
                    "draws": N_DRAWS,
                    "subsets_of_the_20_stored_seeds": int(len(m_arr)),
                    "stored_lead_20_seeds": float(s_v.mean()),
                    "stored_seed_lead_min": float(s_v.min()),
                    "stored_seed_lead_max": float(s_v.max()),
                    "mean_of_n_stored_seeds_2.5_percent": lo,
                    "mean_of_n_stored_seeds_97.5_percent": hi,
                    "fresh_lead_mean": float(d_vec.mean()),
                    "position": pos,
                }
            )
        con_rows.append(
            {
                "prep": "train_only",
                "model": m,
                "quantum_arm": "quantum SVM, no cap",
                "comparator": f"best classical model of {len(CAND)} candidates",
                "n_draws": N_DRAWS,
                "lead_mean": float(d_vec.mean()),
                "lead_sd_over_draws": float(d_vec.std(ddof=1)),
                "lead_min": float(d_vec.min()),
                "lead_max": float(d_vec.max()),
                "draws_ahead": int((d_vec > TOL).sum()),
                "draws_tied": int((np.abs(d_vec) <= TOL).sum()),
                "draws_behind": int((d_vec < -TOL).sum()),
                "p_two_sided": p,
                "smallest_attainable_p": 2.0 / (2 ** N_DRAWS),
                "p_adjusted_two_encoders": p_adj,
                "smallest_attainable_adjusted_p": float(N_ENC * 2.0 / (2 ** N_DRAWS)),
                "reading": rd,
                "p_times_12_as_in_the_stored_tables": float(min(1.0, FAMILY_STORED * p)),
                "smallest_attainable_p_times_12": float(min(1.0, FAMILY_STORED * 2.0 / (2 ** N_DRAWS))),
                "quantum_svm_test_acc_mean": float(pdr_exp[pdr_exp.model == m]["q_nc_acc"].mean()),
                "best_classical_test_acc_mean": float(pdr_exp[pdr_exp.model == m]["best_acc"].mean()),
                "stored_to_lead_20_seeds_m3": float(to_s.mean()),
                "ratio_to_stored_to_lead_m3": float(d_vec.mean() / to_s.mean()),
                "stored_to_range_low": lo_to,
                "stored_to_range_high": hi_to,
                "position_in_stored_to_range": pos_to,
                "stored_t_lead_20_seeds_svc": float(t_s.mean()),
                "ratio_to_stored_t_lead_svc": float(d_vec.mean() / t_s.mean()),
                "stored_t_range_low": lo_t,
                "stored_t_range_high": hi_t,
                "position_in_stored_t_range": pos_t,
            }
        )

    con_exp = pd.DataFrame(con_rows)
    ref_exp = pd.DataFrame(ref_rows)
    d_con = check_df_close(pd.read_csv(os.path.join(HERE, "contrasts.csv"), float_precision="round_trip"), con_exp, "contrasts.csv")
    d_ref = check_df_close(pd.read_csv(os.path.join(HERE, "reference_range.csv"), float_precision="round_trip"), ref_exp, "reference_range.csv")

    # Recompute variant_comparison
    vc_rows = []
    for m in MODELS:
        d_to = pdr_exp[pdr_exp.model == m].sort_values("draw")["lead"].to_numpy(float)
        d_t = t_fp_draw[t_fp_draw.model == m].sort_values("draw")["lead"].to_numpy(float)
        diff = d_to - d_t
        c_to = con_exp[con_exp.model == m].iloc[0]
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
                "p_two_sided_difference": signflip_p(diff),
                "p_adj_2enc_train_only": float(c_to["p_adjusted_two_encoders"]),
                "p_adj_2enc_transductive": float(c_t["p_adjusted_two_encoders"]),
                "verdict_T": str(c_t["reading"]),
                "verdict_TO": str(c_to["reading"]),
                "same_or_changed": "SAME" if str(c_t["reading"]) == str(c_to["reading"]) else "CHANGED",
            }
        )
    for m in MODELS:
        for q in QS:
            d_to = raw[(raw.model == m) & (raw.q == q)].sort_values("draw")["lead"].to_numpy(float)
            d_t = t_fp_unit[(t_fp_unit.model == m) & (t_fp_unit.q == q)].sort_values("draw")["lead"].to_numpy(float)
            diff = d_to - d_t
            p_to, p_t = signflip_p(d_to), signflip_p(d_t)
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
                    "p_two_sided_difference": signflip_p(diff),
                    "p_adj_2enc_train_only": float(p_to),
                    "p_adj_2enc_transductive": float(p_t),
                    "verdict_T": v_t,
                    "verdict_TO": v_to,
                    "same_or_changed": "SAME" if v_t == v_to else "CHANGED",
                }
            )
    vc_exp = pd.DataFrame(vc_rows)
    d_vc = check_df_close(pd.read_csv(os.path.join(HERE, "variant_comparison.csv"), float_precision="round_trip"), vc_exp, "variant_comparison.csv")

    if any(readings_to[m] == "behind" for m in MODELS):
        out_exp = "LEAD REVERSED ON FRESH PATIENTS"
    elif not all(readings_to[m] == "ahead" for m in MODELS):
        out_exp = "LEAD NOT SHOWN ON FRESH PATIENTS"
    elif any(pos_primary[m] == "below" for m in MODELS):
        out_exp = "LEAD PRESENT ON FRESH PATIENTS BUT SMALLER"
    else:
        out_exp = "LEAD PRESENT ON FRESH PATIENTS AT A SIZE INSIDE THE STORED RANGE"

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    assert dec["complete"] is True and dec["units"] == 70
    assert dec["outcome_train_only_primary_matched_to_ref"] == out_exp
    exp_sc = "SAME" if (out_exp == str(t_fp_dec["outcome"]) and all(readings_to[m] == "ahead" for m in MODELS)) else "CHANGED"
    assert dec["headline_same_or_changed"] == exp_sc
    if "clean_export_check" in dec:
        ce = dec["clean_export_check"]
        assert ce["verdict"] in ("REPRODUCED", "VERDICTS REPRODUCED, TOLERANCE EXCEEDED")
        assert ce["substituted_verdict_changes"] == 0
        assert ce["n_different_nodes"] == 10
        assert ce["mean_abs_diffs"]["abs_diff_q_nc_acc"] == 0.0
        ce_csv = pd.read_csv(os.path.join(HERE, "clean_export_check.csv"), float_precision="round_trip")
        assert len(ce_csv) == 10 and int(ce_csv["different_node"].sum()) == 10
        assert abs(float(ce_csv["abs_diff_lead"].mean()) - float(ce["mean_abs_diffs"]["abs_diff_lead"])) <= 1e-12

    max_d = max(d_pu, d_pdr, d_con, d_ref, d_vc)
    print(f"recompute_independent=PASS imports={imports} max_diff={max_d:.2e} headline={dec['headline_same_or_changed']}")


if __name__ == "__main__":
    main()
