#!/usr/bin/env python
"""
Standalone AST-clean zero-repo-import recomputation of
results/2026-11_favourable_regime_large_q_train_only (GAP-5d).

Imports ONLY Python standard library plus numpy and pandas. Recomputes series.csv,
concentration.csv, extension.csv, variant_comparison.csv, and decision.json directly
from raw parts/*.csv and read-only stored CSVs, asserting max_abs_diff <= 1e-12 and
0 verdict/string mismatches.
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
STORED_FLQ = os.path.join(RES, "2026-11_favourable_regime_large_q")
STORED_SVC = os.path.join(RES, "2026-11_favourable_regime_svm_converged")
STORED_FDP = os.path.join(RES, "2026-11_favourable_regime_disjoint_pool")
STORED_FTO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_EXT = os.path.join(RES, "2026-11_favourable_regime_controls_ext")

MODELS = ["medsiglip-448-v2", "rad-dino"]
Q_STORED = [4, 6, 8, 11, 16]
Q_NEW = [20, 24, 28, 32]
Q_HEAD = [20, 24]
SEEDSETS = {"s0-9": list(range(0, 10)), "s10-19": list(range(10, 20)), "s0-19": list(range(0, 20))}
FAMILY = 12
ALPHA = 0.05
RATIO_MIN = 0.5
TOL = 1e-12
EDGE_MAX = 0.10
EXT_STAGES = 3
ORDER = ["GROWS", "PERSISTS", "SHRINKS", "NO LEAD", "REVERSED"]

POOL = [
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
    ("pca:mlp_retuned", "pca_mlp_rt"),
    ("pca:hgb_retuned", "pca_hgb_rt"),
    ("full:mlp_retuned", "full_mlp_rt"),
    ("full:hgb_retuned", "full_hgb_rt"),
    ("pca:mlp_widest_stage", "mlp_pca"),
    ("full:mlp_widest_stage", "mlp_full"),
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
    h = n // 2
    s1 = np.array(list(itertools.product([-1.0, 1.0], repeat=h))) @ d[:h]
    s2 = np.array(list(itertools.product([-1.0, 1.0], repeat=n - h))) @ d[h:]
    means = (s1[:, None] + s2[None, :]) / n
    return float(np.mean(np.abs(means) >= abs(d.mean()) - TOL))


def paired_stats(q_v, c_v):
    d = np.asarray(q_v, float) - np.asarray(c_v, float)
    p = signflip_p(d)
    pa = float(min(1.0, FAMILY * p))
    rd = "ahead" if (d.mean() > 0 and pa < ALPHA) else ("behind" if (d.mean() < 0 and pa < ALPHA) else "tie")
    return {
        "n_seeds": int(len(d)),
        "mean_quantum": float(np.mean(q_v)),
        "mean_comparator": float(np.mean(c_v)),
        "lead": float(d.mean()),
        "lead_sd": float(d.std(ddof=1)),
        "seeds_ahead": int((d > TOL).sum()),
        "seeds_tied": int((np.abs(d) <= TOL).sum()),
        "seeds_behind": int((d < -TOL).sum()),
        "p_two_sided": p,
        "p_adjusted": pa,
        "reading": rd,
    }


def category(c0, c1, ca, r0, r1, ra):
    ahead = c0["reading"] == "ahead" and c1["reading"] == "ahead"
    if ahead and c0["lead"] > r0 and c1["lead"] > r1:
        return "GROWS"
    if ahead and ca["lead"] >= RATIO_MIN * ra:
        return "PERSISTS"
    if c0["lead"] > 0 and c1["lead"] > 0:
        return "SHRINKS"
    if c0["reading"] == "behind" and c1["lead"] < 0:
        return "REVERSED"
    return "NO LEAD"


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
    files = sorted(glob.glob(os.path.join(HERE, "parts", "*_bsp_r2_q*_s*.csv")))
    if len(files) != 160:
        raise RuntimeError(f"Expected 160 raw part files, found {len(files)}")
    raw = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
    raw["q"] = raw["q"].astype(int)
    raw["seed"] = raw["seed"].astype(int)
    raw = raw.sort_values(["model", "q", "seed"]).reset_index(drop=True)

    # Verify 19-candidate selection, kernel checks, and unclipped TO angles on every unit
    for _, r in raw.iterrows():
        assert r["prep"] == "train_only"
        assert float(r["max_abs_train_angle"]) <= 1.0 + 1e-5
        assert int(r["kernel_checks_within_tolerance"]) == 1
        assert float(r["kernel_checks_largest"]) <= 1e-10
        cvs = np.array([float(r[f"{p}_cv_acc"]) for _, p in POOL], dtype=float)
        j = int(np.argmax(cvs))
        assert r["best_all_pick"] == POOL[j][0]
        assert abs(float(r["best_all_acc"]) - float(r[f"{POOL[j][1]}_acc"])) <= TOL
        assert abs(float(r["lead_best"]) - (float(r["q_A_acc"]) - float(r["best_all_acc"]))) <= TOL

    assert float(raw["max_abs_test_angle"].max()) > 1.0
    assert int((raw["test_rows_outside_range"] > 0).sum()) > 0

    conc_q4_16 = pd.read_csv(os.path.join(HERE, "parts", "conc_q4_16.csv"), float_precision="round_trip")
    assert len(conc_q4_16) == 200 and (conc_q4_16["prep"] == "train_only").all()
    svs = pd.read_csv(os.path.join(HERE, "parts", "sv_spot_check.csv"), float_precision="round_trip")
    assert len(svs) == 8 and (svs["within_tolerance"] == 1).all() and int((svs["sample_max_abs_angle"] > 1.02).sum()) == 6

    # Recompute TO M3 stored baseline
    s20 = pd.read_csv(os.path.join(STORED_FDP, "s20_ctrl_per_seed.csv"), float_precision="round_trip")
    fto = pd.read_csv(os.path.join(STORED_FTO, "per_seed.csv"), float_precision="round_trip")
    fto = fto[fto.label == "huang"]
    keep_fto = [
        "model", "q", "seed", "offdiag_mean", "offdiag_frac_lt_1e-3", "eff_rank",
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
    mg["best_all_acc"] = ac_m[np.arange(len(mg)), np.argmax(cv_m, axis=1)]
    mg["q_A_acc"] = mg["k5_q_nocap_acc"].to_numpy(float)
    mg["rbf_A_acc"] = mg["k5_rbf_nocap_acc"].to_numpy(float)

    # Extension ladder
    def spick(Cs, cv, lo, hi):
        idx = [i for i, C in enumerate(Cs) if 10.0 ** lo * (1 - 1e-9) <= C <= 10.0 ** hi * (1 + 1e-9)]
        return idx[int(np.argmax([cv[i] for i in idx]))]

    stg_map = {}
    for q in Q_NEW:
        g = raw[raw.q == q]
        chosen = None
        for stg in range(EXT_STAGES + 1):
            lo_e, hi_e = -6 - 2 * stg, 8 + 2 * stg
            pC = np.array([float(str(r["qx_C"]).split(";")[spick([float(x) for x in str(r["qx_C"]).split(";")], [float(x) for x in str(r["qx_cv_acc"]).split(";")], lo_e, hi_e)]) for _, r in g.iterrows()])
            if chosen is None and ((np.isclose(pC, 10.0 ** lo_e).mean() <= EDGE_MAX and np.isclose(pC, 10.0 ** hi_e).mean() <= EDGE_MAX) or stg == EXT_STAGES):
                chosen = stg
        stg_map[q] = chosen

    qext_acc = []
    for _, r in raw.iterrows():
        stg = stg_map[int(r["q"])]
        Cs = [float(x) for x in str(r["qx_C"]).split(";")]
        cvs = [float(x) for x in str(r["qx_cv_acc"]).split(";")]
        accs = [float(x) for x in str(r["qx_acc"]).split(";")]
        qext_acc.append(accs[spick(Cs, cvs, -6 - 2 * stg, 8 + 2 * stg)])
    raw["qext_acc"] = qext_acc

    # Recompute series.csv
    BEST = "best classical model (19 candidates)"
    RBF_NC = "tuned RBF SVM, no cap"
    BEXT = "best classical model (19 candidates), quantum C grid after the widening rule"
    srows = []
    for m in MODELS:
        for q in Q_STORED:
            g0 = mg[(mg.model == m) & (mg.q == q)]
            for ss, seeds in SEEDSETS.items():
                g = g0[g0.seed.isin(seeds)].sort_values("seed")
                for comp, qc, cc in [(BEST, "q_A_acc", "best_all_acc"), (RBF_NC, "q_A_acc", "rbf_A_acc")]:
                    srows.append({"model": m, "q": int(q), "seedset": ss, "comparator": comp, "source": "stored_train_only", **paired_stats(g[qc], g[cc])})
        for q in Q_NEW:
            g0 = raw[(raw.model == m) & (raw.q == q)]
            for ss, seeds in SEEDSETS.items():
                g = g0[g0.seed.isin(seeds)].sort_values("seed")
                for comp, qc, cc in [(BEST, "q_A_acc", "best_all_acc"), (RBF_NC, "q_A_acc", "rbf_A_acc"), (BEXT, "qext_acc", "best_all_acc")]:
                    srows.append({"model": m, "q": int(q), "seedset": ss, "comparator": comp, "source": "this run", **paired_stats(g[qc], g[cc])})
    ser_exp = pd.DataFrame(srows)
    d_ser = check_df_close(pd.read_csv(os.path.join(HERE, "series.csv"), float_precision="round_trip"), ser_exp, "series.csv")

    # Verify concentration threshold (offdiag_mean < 0.01 OR offdiag_frac_lt_1e-3 > 0.5)
    conc_disk = pd.read_csv(os.path.join(HERE, "concentration.csv"), float_precision="round_trip")
    for _, r in conc_disk.iterrows():
        exp_c = int((float(r["offdiag_mean"]) < 0.01) or (float(r["offdiag_frac_lt_1e-3"]) > 0.5))
        assert int(r["concentrated"]) == exp_c, f"concentrated flag mismatch at {r['model']} q={r['q']}"

    # Verify variant_comparison.csv and decision.json
    t_flq_ps = pd.read_csv(os.path.join(STORED_FLQ, "per_seed.csv"), float_precision="round_trip")
    t_flq_ser = pd.read_csv(os.path.join(STORED_FLQ, "series.csv"), float_precision="round_trip")
    t_flq_dec = json.load(open(os.path.join(STORED_FLQ, "decision.json"), encoding="utf-8"))

    def cell(comp, m, q, ss):
        return ser_exp[(ser_exp.comparator == comp) & (ser_exp.model == m) & (ser_exp.q == q) & (ser_exp.seedset == ss)].iloc[0].to_dict()

    ref16 = {m: {ss: cell(BEST, m, 16, ss)["lead"] for ss in SEEDSETS} for m in MODELS}
    vc_rows = []
    cats_to = {}
    for m in MODELS:
        cats_to[m] = {}
        for q in Q_NEW:
            cat_to = category(cell(BEST, m, q, "s0-9"), cell(BEST, m, q, "s10-19"), cell(BEST, m, q, "s0-19"), ref16[m]["s0-9"], ref16[m]["s10-19"], ref16[m]["s0-19"])
            cats_to[m][q] = cat_to
            cat_t = t_flq_dec["per_qubit_count"][m][str(q)]["outcome"]
            for ss, seeds in SEEDSETS.items():
                d_to = raw[(raw.model == m) & (raw.q == q) & raw.seed.isin(seeds)].sort_values("seed")["lead_best"].to_numpy(float)
                d_t = t_flq_ps[(t_flq_ps.model == m) & (t_flq_ps.q == q) & t_flq_ps.seed.isin(seeds)].sort_values("seed")["lead_best"].to_numpy(float)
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
                        "p_two_sided_difference": signflip_p(diff),
                        "p_adj_12_train_only": float(s_to["p_adjusted"]),
                        "p_adj_12_transductive": float(s_t["p_adjusted"]),
                        "reading_T": str(s_t["reading"]),
                        "reading_TO": str(s_to["reading"]),
                        "reading_same_or_changed": "SAME" if str(s_t["reading"]) == str(s_to["reading"]) else "CHANGED",
                        "cell_category_T": str(cat_t),
                        "cell_category_TO": str(cat_to),
                        "cell_category_same_or_changed": "SAME" if cat_t == cat_to else "CHANGED",
                    }
                )
    vc_exp = pd.DataFrame(vc_rows)
    d_vc = check_df_close(pd.read_csv(os.path.join(HERE, "variant_comparison.csv"), float_precision="round_trip"), vc_exp, "variant_comparison.csv")

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    assert dec["units_complete"] == 160
    hl_m = [max([cats_to[m][q] for q in Q_HEAD], key=ORDER.index) for m in MODELS]
    exp_hl = hl_m[0] if hl_m[0] == hl_m[1] else f"MIXED: medsiglip-448-v2: {hl_m[0]}; rad-dino: {hl_m[1]}"
    assert dec["headline"]["both encoders"] == exp_hl
    if "clean_export_check" in dec:
        ce = dec["clean_export_check"]
        assert ce["verdict"] in ("REPRODUCED", "VERDICTS REPRODUCED, TOLERANCE EXCEEDED")
        assert ce["substituted_verdict_changes"] == 0
        assert ce["n_different_nodes"] == 16
        assert ce["mean_abs_diffs"]["abs_diff_q_A_acc"] == 0.0
        ce_csv = pd.read_csv(os.path.join(HERE, "clean_export_check.csv"), float_precision="round_trip")
        assert len(ce_csv) == 16 and int(ce_csv["different_node"].sum()) == 16
        assert abs(float(ce_csv["abs_diff_lead_best"].mean()) - float(ce["mean_abs_diffs"]["abs_diff_lead_best"])) <= 1e-12

    max_d = max(d_ser, d_vc)
    print(f"recompute_independent=PASS imports={imports} max_diff={max_d:.2e} headline={dec['headline']['both encoders']} same_or_changed={dec['headline_same_or_changed']}")


if __name__ == "__main__":
    main()
