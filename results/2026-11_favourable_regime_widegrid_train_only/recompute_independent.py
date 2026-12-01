#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_favourable_regime_widegrid_train_only (GAP-5b).

Imports ONLY Python standard library plus numpy and pandas (enforced via AST check).
Reads raw consolidated parts/*.csv (40 files = 800 TO units), read-only stored TO bsp_r2
(s20_ctrl_per_seed.csv, 200 units), read-only TO original-grid baselines (GAP-5a and train_only),
read-only stored T widegrid aggregates, and clean_export_check.csv.
Verifies max absolute numeric difference <= 1e-12 and 0 verdict mismatches across all tracked outputs.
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
STORED_WG_T = os.path.join(RES, "2026-11_favourable_regime_widegrid")
STORED_GAP5A_TO = os.path.join(RES, "2026-11_favourable_regime_other_maps_train_only")
STORED_R2_TO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_DP = os.path.join(RES, "2026-11_favourable_regime_disjoint_pool")

MODELS = ["medsiglip-448-v2", "rad-dino"]
MAPS_5 = ["bsp_r2", "bsp_r3", "zz_r2_b0.5", "zz_r1_b0.5", "proj_bsp"]
MAPS_4 = ["bsp_r3", "zz_r2_b0.5", "zz_r1_b0.5", "proj_bsp"]
QS = [4, 6, 8, 11, 16]
SEEDSETS = {"s0-9": list(range(0, 10)), "s10-19": list(range(10, 20)), "s0-19": list(range(0, 20))}
DECISION_COMPARATORS = ["rbf_tuned", "lin_tuned", "bestpooled"]
COMP_PREFIX = {"rbf_tuned": "rbf", "lin_tuned": "lin", "bestpooled": "bestpooled"}
METRICS = ["acc", "bacc", "f1", "auc"]
CLASSIFIERS = ["logreg", "svm_rbf", "rf", "hgb", "mlp"]
ARMS_C = ["q", "rbf", "lin", "pca_logreg", "full_rbf", "full_logreg"]
STAGES = [0, 1, 2, 3, 4]
ALPHA, EDGE_MAX, RATIO_MIN, TOL = 0.05, 0.10, 0.5, 1e-12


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
    bad = seen - allowed
    if bad:
        raise RuntimeError(f"Disallowed imports in recompute_independent.py: {sorted(bad)}")


def signflip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    s1 = np.array(list(itertools.product([-1.0, 1.0], repeat=h))) @ d[:h] if h else np.zeros(1)
    s2 = np.array(list(itertools.product([-1.0, 1.0], repeat=n - h))) @ d[h:] if (n - h) else np.zeros(1)
    means = (s1[:, None] + s2[None, :]) / n
    return float(np.mean(np.abs(means) >= abs(d.mean()) - 1e-12))


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {
        "n_seeds": int(len(d)),
        "mean_quantum": float(np.mean(a)) if len(d) else np.nan,
        "mean_comparator": float(np.mean(b)) if len(d) else np.nan,
        "delta_mean": float(d.mean()) if len(d) else np.nan,
        "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
        "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
        "p_two_sided": signflip_p(d),
    }


def verdict_3way(delta, p_holm):
    if pd.isna(p_holm) or p_holm >= ALPHA:
        return "not separated"
    return "ahead" if delta > 0 else "behind"


def check_df_close(actual, expected, label):
    if list(actual.columns) != list(expected.columns) or len(actual) != len(expected):
        raise RuntimeError(f"{label} shape/columns mismatch: {actual.shape} vs {expected.shape}")
    max_diff = 0.0
    for col in actual.columns:
        if pd.api.types.is_bool_dtype(actual[col]) or pd.api.types.is_bool_dtype(expected[col]):
            if not (actual[col].astype(bool).to_numpy() == expected[col].astype(bool).to_numpy()).all():
                raise RuntimeError(f"{label}[{col}] bool mismatch")
        elif pd.api.types.is_numeric_dtype(actual[col]) and pd.api.types.is_numeric_dtype(expected[col]):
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
    assert_zero_repo_imports()
    part_files = sorted(glob.glob(os.path.join(HERE, "parts", "*_s*.csv")))
    if len(part_files) != 40:
        raise RuntimeError(f"Expected 40 consolidated part CSVs, found {len(part_files)}")
    df4 = pd.concat([pd.read_csv(f) for f in part_files], ignore_index=True)
    df4 = df4.sort_values(["model", "variant", "q", "seed"]).reset_index(drop=True)
    if len(df4) != 800:
        raise RuntimeError(f"Expected 800 GAP-5b units, found {len(df4)}")
    if not (df4["prep"] == "train_only").all():
        raise RuntimeError("Non train_only rows detected")
    if float(df4["max_abs_test_angle"].max()) <= 1.0:
        raise RuntimeError("Unclipped TO audit failed: max_abs_test_angle <= 1.0")

    s20 = pd.read_csv(os.path.join(STORED_DP, "s20_ctrl_per_seed.csv")).copy()
    s20["k_max"] = 4
    if "slurm_node" not in s20.columns and "host" in s20.columns:
        s20["slurm_node"] = s20["host"]
    if "max_abs_train_angle" not in s20.columns:
        s20["max_abs_train_angle"] = 1.0
    for col in ("q_cv_capped_by_C", "rbf_cv_capped_by_C"):
        s20[col] = s20[col].apply(lambda s: ";".join(str(s).split(";")[:13]))
    s20["rbf_n_cv_fits_capped"] = s20["rbf_cv_capped_by_C"].apply(lambda s: sum(int(x) for x in str(s).split(";") if x))
    r2_df = s20[[c for c in df4.columns if c in s20.columns]].copy()

    keys = ["model", "variant", "q", "seed"]
    df5 = pd.concat([r2_df, df4], ignore_index=True).sort_values(keys).reset_index(drop=True)

    g5a = pd.read_csv(os.path.join(STORED_GAP5A_TO, "per_seed.csv"))
    r2_base = pd.read_csv(os.path.join(STORED_R2_TO, "per_seed.csv"))
    base = pd.concat([g5a, r2_base], ignore_index=True)
    base = base[(base.label == "huang") & base.variant.isin(MAPS_5)].copy()
    keep = keys + [
        "pos_frac_train", "pos_frac_test", "q_tuned_C", "q_tuned_cv_acc", "q_tuned_acc",
        "lin_tuned_C", "lin_tuned_cv_acc", "lin_tuned_acc", "bestpooled_pick", "bestpooled_acc",
    ]
    for fs in ["pca", "full"]:
        for c in CLASSIFIERS:
            keep += [f"{fs}_{c}_cv_acc"] + [f"{fs}_{c}_{m}" for m in METRICS] + [f"{fs}_{c}_hp"]
    base = base[keep].rename(columns={c: "base_to_" + c for c in keep if c not in keys})
    df5 = df5.merge(base, on=keys, how="left", validate="one_to_one")
    ok = df5[df5.degenerate == 0].copy()

    def cand_cols(k, fs, c):
        if c == "logreg":
            return f"k{k}_{fs}_logreg"
        if c == "svm_rbf":
            return f"k{k}_rbf" if fs == "pca" else f"k{k}_full_rbf"
        return f"base_to_{fs}_{c}"

    cands = [(fs, c) for fs in ["pca", "full"] for c in CLASSIFIERS]
    for k in STAGES:
        cv = np.column_stack([ok[cand_cols(k, fs, c) + "_cv_acc"].to_numpy() for fs, c in cands])
        pick = np.argmax(cv, axis=1)
        ok[f"k{k}_bestpooled_pick"] = [f"{cands[i][0]}:{cands[i][1]}" for i in pick]
        for m in METRICS:
            vals = np.column_stack([ok[cand_cols(k, fs, c) + "_" + m].to_numpy() for fs, c in cands])
            ok[f"k{k}_bestpooled_{m}"] = vals[np.arange(len(ok)), pick]

    d_ps = check_df_close(pd.read_csv(os.path.join(HERE, "per_seed.csv")), ok, "per_seed.csv")

    # Edge shares
    edge_rows = []
    for k in STAGES:
        for v in ["ALL"] + MAPS_5:
            g = ok if v == "ALL" else ok[ok.variant == v]
            for arm in ARMS_C:
                lo, hi = g[f"k{k}_{arm}_C_lo"], g[f"k{k}_{arm}_C_hi"]
                r = {
                    "stage": k, "variant": v, "arm": arm, "n_units": int(len(g)),
                    "share_C_lower_edge": float(lo.mean()), "share_C_upper_edge": float(hi.mean()),
                    "share_gamma_lower_edge": np.nan, "share_gamma_upper_edge": np.nan,
                }
                anyedge = (lo + hi) > 0
                if arm in ("rbf", "full_rbf"):
                    glo, ghi = g[f"k{k}_{arm}_gamma_lo"], g[f"k{k}_{arm}_gamma_hi"]
                    r["share_gamma_lower_edge"] = float(glo.mean())
                    r["share_gamma_upper_edge"] = float(ghi.mean())
                    anyedge = anyedge | ((glo + ghi) > 0)
                r["share_any_edge"] = float(anyedge.mean())
                r["share_pick_fit_capped"] = float(g[f"k{k}_{arm}_pick_capped"].mean())
                edge_rows.append(r)
    edge = pd.DataFrame(edge_rows)
    d_edge = check_df_close(pd.read_csv(os.path.join(HERE, "edge_shares.csv")), edge, "edge_shares.csv")

    worst = lambda k, arm: float(edge[(edge.stage == k) & (edge.arm == arm) & (edge.variant != "ALL")].share_any_edge.max())
    met_stages = [k for k in STAGES if worst(k, "rbf") <= EDGE_MAX]
    k_star = met_stages[0] if met_stages else 4

    om_to = pd.read_csv(os.path.join(STORED_GAP5A_TO, "map_level.csv"))
    om_to = om_to[(om_to.label == "huang") & (om_to.quantum_arm == "q_tuned")]
    oc_to = pd.read_csv(os.path.join(STORED_GAP5A_TO, "cells.csv"))
    oc_to = oc_to[(oc_to.label == "huang") & (oc_to.quantum_arm == "q_tuned")]

    map_rows, cell_rows = [], []
    for k in STAGES:
        for ss, seeds in SEEDSETS.items():
            metrics = ["acc"] if ss == "s0-19" else METRICS
            sub = ok[ok.seed.isin(seeds)]
            for (m, v), g in sub.groupby(["model", "variant"]):
                for cname in DECISION_COMPARATORS:
                    pref = COMP_PREFIX[cname]
                    for met_ in metrics:
                        ca, cb = f"k{k}_q_{met_}", f"k{k}_{pref}_{met_}"
                        ps = g.groupby("seed").agg(a=(ca, "mean"), b=(cb, "mean"))
                        per_q = g.groupby("q")[ca].mean() - g.groupby("q")[cb].mean()
                        map_rows.append({
                            "stage": k, "seedset": ss, "model": m, "variant": v,
                            "comparator": cname, "metric": met_, **paired(ps.a.to_numpy(), ps.b.to_numpy()),
                            "n_cell_seed_units": int(len(g)),
                            "delta_min_over_q": float(per_q.min()), "delta_max_over_q": float(per_q.max()),
                            "q_of_max_delta": int(per_q.idxmax()),
                        })
                        if met_ == "acc":
                            for q, gq in g.groupby("q"):
                                gq = gq.sort_values("seed")
                                cell_rows.append({
                                    "stage": k, "seedset": ss, "model": m, "variant": v,
                                    "q": int(q), "comparator": cname, "metric": "acc",
                                    **paired(gq[ca].to_numpy(), gq[cb].to_numpy()),
                                })

    def add_holm(new, old, unit_cols, fam_cols, label):
        new = new.copy()
        new["p_holm"], new["holm_family_size"], new["p_holm_rerun_only"] = np.nan, 0, np.nan
        new["orig_to_delta_mean"], new["orig_to_p_holm"], new["orig_to_favourable"] = np.nan, np.nan, np.nan
        for fk, g in new.groupby(fam_cols):
            fk = fk if isinstance(fk, tuple) else (fk,)
            sel = np.ones(len(old), bool)
            for c, val in zip(fam_cols, fk):
                if c != "stage":
                    sel &= (old[c] == val).to_numpy()
            og = old[sel]
            mine = set(map(tuple, g[unit_cols].values.tolist()))
            rest = og[[tuple(x) not in mine for x in og[unit_cols].values.tolist()]]
            allp = np.concatenate([g.p_two_sided.to_numpy(), rest.p_two_sided.to_numpy()])
            new.loc[g.index, "p_holm"] = holm(allp)[:len(g)]
            new.loc[g.index, "holm_family_size"] = int(np.sum(~np.isnan(allp)))
            new.loc[g.index, "p_holm_rerun_only"] = holm(g.p_two_sided.to_numpy())
            oi = og.set_index(unit_cols)
            for i, row in g.iterrows():
                key = tuple(row[c] for c in unit_cols)
                key = key[0] if len(key) == 1 else key
                if key in oi.index:
                    new.loc[i, "orig_to_delta_mean"] = oi.loc[key, "delta_mean"]
                    new.loc[i, "orig_to_p_holm"] = oi.loc[key, "p_holm"]
                    new.loc[i, "orig_to_favourable"] = int(oi.loc[key, label] == 1)
        return new

    maps = add_holm(pd.DataFrame(map_rows), om_to, ["variant"], ["stage", "seedset", "model", "comparator", "metric"], "favourable")
    maps["favourable"] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps["unfavourable"] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    maps["lead_ratio_to_original_to"] = maps.delta_mean / maps.orig_to_delta_mean
    d_maps = check_df_close(pd.read_csv(os.path.join(HERE, "map_level.csv")), maps, "map_level.csv")

    cells = add_holm(pd.DataFrame(cell_rows), oc_to[oc_to.metric == "acc"], ["variant", "q"], ["stage", "seedset", "model", "comparator", "metric"], "ahead_after_holm")
    cells["ahead_after_holm"] = ((cells.delta_mean > 0) & (cells.p_holm < ALPHA)).astype(int)
    cells["behind_after_holm"] = ((cells.delta_mean < 0) & (cells.p_holm < ALPHA)).astype(int)
    d_cells = check_df_close(pd.read_csv(os.path.join(HERE, "cells.csv")), cells, "cells.csv")

    wg_t_ps = pd.read_csv(os.path.join(STORED_WG_T, "per_seed.csv"))
    wg_t_maps = pd.read_csv(os.path.join(STORED_WG_T, "map_level.csv"))
    wg_t_dec = json.load(open(os.path.join(STORED_WG_T, "decision.json"), encoding="utf-8"))
    t_kstar = int(wg_t_dec["stage_used"])
    mt_idx = wg_t_maps[(wg_t_maps.stage == t_kstar) & (wg_t_maps.metric == "acc")].set_index(["seedset", "model", "variant", "comparator"])
    mto_idx = maps[(maps.stage == k_star) & (maps.metric == "acc")].set_index(["seedset", "model", "variant", "comparator"])

    vc_rows = []
    for v in MAPS_5:
        for ss, seeds in SEEDSETS.items():
            for m in MODELS:
                sub_to = ok[(ok.variant == v) & (ok.model == m) & ok.seed.isin(seeds)]
                sub_t = wg_t_ps[(wg_t_ps.variant == v) & (wg_t_ps.model == m) & (wg_t_ps.degenerate == 0) & wg_t_ps.seed.isin(seeds)]
                for cname in DECISION_COMPARATORS:
                    pref = COMP_PREFIX[cname]
                    d_to = (sub_to[f"k{k_star}_q_acc"] - sub_to[f"k{k_star}_{pref}_acc"]).groupby(sub_to.seed).mean()
                    d_t = (sub_t[f"k{t_kstar}_q_acc"] - sub_t[f"k{t_kstar}_{pref}_acc"]).groupby(sub_t.seed).mean()
                    common = sorted(set(d_to.index).intersection(d_t.index))
                    diff = (d_to.loc[common] - d_t.loc[common]).to_numpy(dtype=float)
                    r_to, r_t = mto_idx.loc[(ss, m, v, cname)], mt_idx.loc[(ss, m, v, cname)]
                    v_to = verdict_3way(float(r_to["delta_mean"]), float(r_to["p_holm"]))
                    v_t = verdict_3way(float(r_t["delta_mean"]), float(r_t["p_holm"]))
                    vc_rows.append({
                        "stage_TO": k_star, "stage_T": t_kstar, "variant": v,
                        "in_gap5b_new4": bool(v in MAPS_4), "seedset": ss, "model": m, "comparator": cname,
                        "n_seeds": int(len(common)), "mean_quantum_TO": float(r_to["mean_quantum"]),
                        "mean_comparator_TO": float(r_to["mean_comparator"]),
                        "delta_TO": float(r_to["delta_mean"]), "delta_sd_TO": float(r_to["delta_sd"]),
                        "wins_TO": int(r_to["wins"]), "ties_TO": int(r_to["ties"]), "losses_TO": int(r_to["losses"]),
                        "p_raw_TO": float(r_to["p_two_sided"]), "p_holm_TO": float(r_to["p_holm"]),
                        "verdict_TO": v_to,
                        "delta_T": float(r_t["delta_mean"]), "p_raw_T": float(r_t["p_two_sided"]),
                        "p_holm_T": float(r_t["p_holm"]), "verdict_T": v_t,
                        "diff_TO_minus_T_mean": float(diff.mean()), "diff_min": float(diff.min()),
                        "diff_max": float(diff.max()), "p_two_sided_diff": signflip_p(diff),
                        "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
                    })
    vc = pd.DataFrame(vc_rows)
    d_vc = check_df_close(pd.read_csv(os.path.join(HERE, "variant_comparison.csv")), vc, "variant_comparison.csv")

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    assert dec["complete"] is True and dec["units_present_new4"] == 800 and dec["units_present_all5"] == 1000
    assert dec["stage_used"] == k_star
    assert dec["contrast_verdicts_new4_at_kstar"]["n_changed"] == int((vc[vc.in_gap5b_new4].same_or_changed == "CHANGED").sum())
    assert dec["contrast_verdicts_all5_at_kstar"]["n_changed"] == int((vc.same_or_changed == "CHANGED").sum())

    chk = pd.read_csv(os.path.join(HERE, "clean_export_check.csv"))
    assert len(chk) == 80 and int(chk["different_node"].sum()) == 80
    assert dec["clean_export_check"]["verdict"] == "REPRODUCED"
    assert dec["clean_export_check"]["n_different_nodes"] == 80

    print(
        f"recompute_independent=PASS per_seed={d_ps:.2e} edge={d_edge:.2e} map_level={d_maps:.2e} "
        f"cells={d_cells:.2e} variant_comparison={d_vc:.2e} k*={k_star} headline={dec['headline_outcome_verdict']} "
        f"new4_same={dec['contrast_verdicts_new4_at_kstar']['n_same']}/72"
    )


if __name__ == "__main__":
    main()
