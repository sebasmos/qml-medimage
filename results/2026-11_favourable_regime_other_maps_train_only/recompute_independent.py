#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_favourable_regime_other_maps_train_only (GAP-5a).

Imports ONLY Python standard library plus numpy and pandas (enforced via AST check).
Reads raw consolidated parts/*.csv (50 files = 2,000 TO units), read-only stored TO bsp_r2 and bsp_b1
(400 units), read-only stored T aggregates, and clean_export_check.csv.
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
STORED_T = os.path.join(RES, "2026-11_favourable_regime")
STORED_R2_TO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_B1_TO = os.path.join(RES, "2026-11_favourable_regime_b1_train_only")

MODELS = ["medsiglip-448-v2", "rad-dino"]
VARIANTS = [
    "bsp_b1", "bsp_b0.5", "bsp_b0.25", "bsp_r2", "bsp_r3",
    "zz_r1_b1", "zz_r1_b0.5", "zz_r2_b1", "zz_r2_b0.5",
    "proj_bsp", "hwe_r2_b1", "hwe_r2_b0.5",
]
OTHER_10 = [v for v in VARIANTS if v not in ("bsp_r2", "bsp_b1")]
PAPER_MAPS = ["bsp_b1", "bsp_b0.5", "bsp_b0.25"]
QS = [4, 6, 8, 11, 16]
SEEDSETS = {"s0-9": list(range(0, 10)), "s10-19": list(range(10, 20)), "s0-19": list(range(0, 20))}
QARMS = ["q_tuned", "q_c1"]
COMPARATORS = {
    "rbf_tuned": "pca_svm_rbf", "lin_tuned": "lin_tuned", "bestpooled": "bestpooled",
    "bestpca": "bestpca", "rbf_c1": "rbf_c1", "lin_c1": "lin_c1",
    "bestpooled_oracle": "bestpooled_oracle",
}
TOP1_COMPARATORS = ["rbf_tuned", "lin_tuned", "rbf_c1", "lin_c1"]
DECISION_COMPARATORS = ["rbf_tuned", "lin_tuned", "bestpooled"]
METRICS = ["acc", "bacc", "f1", "auc"]
GEO = [
    "g_rbf_to_q", "g_lin_to_q", "g_q_to_rbf", "g_centred_rbf_to_q_union",
    "offdiag_mean", "offdiag_frac_lt_1e-3", "eff_rank",
]
ALPHA = 0.05
TOL = 1e-12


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
    if len(part_files) != 50:
        raise RuntimeError(f"Expected 50 consolidated part CSVs, found {len(part_files)}")
    gap5a_df = pd.concat([pd.read_csv(f) for f in part_files], ignore_index=True)
    gap5a_df = gap5a_df.sort_values(["model", "variant", "q", "seed", "label"]).reset_index(drop=True)
    if len(gap5a_df) != 4000 or gap5a_df[gap5a_df.label == "huang"].groupby(["model", "variant", "q", "seed"]).ngroups != 2000:
        raise RuntimeError(f"Unexpected GAP-5a row/unit count: {len(gap5a_df)}")
    if not (gap5a_df["prep"] == "train_only").all():
        raise RuntimeError("Non train_only rows detected")
    if float(gap5a_df["max_abs_test_angle"].max()) <= 1.0:
        raise RuntimeError("Unclipped TO audit failed: max_abs_test_angle <= 1.0")

    d_ps = check_df_close(pd.read_csv(os.path.join(HERE, "per_seed.csv")), gap5a_df, "per_seed.csv")

    r2 = pd.read_csv(os.path.join(STORED_R2_TO, "per_seed.csv"))
    b1 = pd.read_csv(os.path.join(STORED_B1_TO, "per_seed.csv"))
    df12 = pd.concat([gap5a_df, r2, b1], ignore_index=True)
    df12 = df12.sort_values(["model", "variant", "q", "seed", "label"]).reset_index(drop=True)

    # Recompute cells and maps
    cell_rows, map_rows = [], []
    for ss, seeds in SEEDSETS.items():
        for lab in ["huang", "top1"]:
            comps = COMPARATORS if lab == "huang" else {c: COMPARATORS[c] for c in TOP1_COMPARATORS}
            metrics = ["acc"] if ss == "s0-19" else METRICS
            sub = df12[(df12.label == lab) & df12.seed.isin(seeds) & (df12.degenerate == 0)]
            for (m, v, q), g in sub.groupby(["model", "variant", "q"]):
                geo_m = {f"{k}_mean": float(g[k].mean()) for k in GEO}
                for qa in QARMS:
                    for cname, cpre in comps.items():
                        for met in metrics:
                            ca, cb = f"{qa}_{met}", f"{cpre}_{met}"
                            if ca not in g or cb not in g:
                                continue
                            gg = g[[ca, cb]].dropna()
                            cell_rows.append({
                                "seedset": ss, "label": lab, "model": m, "variant": v, "q": int(q),
                                "quantum_arm": qa, "comparator": cname, "metric": met,
                                **paired(gg[ca].to_numpy(), gg[cb].to_numpy()), **geo_m,
                            })
            for (m, v), g in sub.groupby(["model", "variant"]):
                for qa in QARMS:
                    for cname, cpre in comps.items():
                        for met in metrics:
                            ca, cb = f"{qa}_{met}", f"{cpre}_{met}"
                            if ca not in g or cb not in g:
                                continue
                            gg = g[["seed", "q", ca, cb]].dropna()
                            ps = gg.groupby("seed").agg(a=(ca, "mean"), b=(cb, "mean"))
                            per_q = gg.groupby("q")[ca].mean() - gg.groupby("q")[cb].mean()
                            map_rows.append({
                                "seedset": ss, "label": lab, "model": m, "variant": v,
                                "quantum_arm": qa, "comparator": cname, "metric": met,
                                **paired(ps.a.to_numpy(), ps.b.to_numpy()),
                                "n_cell_seed_units": int(len(gg)),
                                "delta_min_over_q": float(per_q.min()),
                                "delta_max_over_q": float(per_q.max()),
                                "q_of_max_delta": int(per_q.idxmax()),
                                "g_rbf_to_q_min_over_q": float(g.groupby("q").g_rbf_to_q.mean().min()),
                                "g_rbf_to_q_max_over_q": float(g.groupby("q").g_rbf_to_q.mean().max()),
                            })
    fam = ["seedset", "label", "model", "quantum_arm", "comparator", "metric"]
    cells = pd.DataFrame(cell_rows)
    cells["holm_family_size"] = cells.groupby(fam)["p_two_sided"].transform(lambda s: int(s.notna().sum()))
    cells["p_holm"] = cells.groupby(fam)["p_two_sided"].transform(lambda s: holm(s.to_numpy()))
    cells["ahead_after_holm"] = ((cells.delta_mean > 0) & (cells.p_holm < ALPHA)).astype(int)
    cells["behind_after_holm"] = ((cells.delta_mean < 0) & (cells.p_holm < ALPHA)).astype(int)
    d_cells = check_df_close(pd.read_csv(os.path.join(HERE, "cells.csv")), cells, "cells.csv")

    maps = pd.DataFrame(map_rows)
    maps["holm_family_size"] = maps.groupby(fam)["p_two_sided"].transform(lambda s: int(s.notna().sum()))
    maps["p_holm"] = maps.groupby(fam)["p_two_sided"].transform(lambda s: holm(s.to_numpy()))
    maps["favourable"] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps["unfavourable"] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    d_maps = check_df_close(pd.read_csv(os.path.join(HERE, "map_level.csv")), maps, "map_level.csv")

    df_t = pd.read_csv(os.path.join(STORED_T, "per_seed.csv"))
    maps_t = pd.read_csv(os.path.join(STORED_T, "map_level.csv"))
    mt_idx = maps_t[(maps_t.label == "huang") & (maps_t.quantum_arm == "q_tuned") & (maps_t.metric == "acc")].set_index(["seedset", "model", "variant", "comparator"])
    mto_idx = maps[(maps.label == "huang") & (maps.quantum_arm == "q_tuned") & (maps.metric == "acc")].set_index(["seedset", "model", "variant", "comparator"])

    vc_rows = []
    for v in VARIANTS:
        for ss, seeds in SEEDSETS.items():
            for m in MODELS:
                sub_to = df12[(df12.label == "huang") & (df12.variant == v) & (df12.model == m) & (df12.degenerate == 0) & df12.seed.isin(seeds)]
                sub_t = df_t[(df_t.label == "huang") & (df_t.variant == v) & (df_t.model == m) & (df_t.degenerate == 0) & df_t.seed.isin(seeds)]
                for cname in DECISION_COMPARATORS:
                    pref = COMPARATORS[cname]
                    d_to = (sub_to["q_tuned_acc"] - sub_to[f"{pref}_acc"]).groupby(sub_to.seed).mean()
                    d_t = (sub_t["q_tuned_acc"] - sub_t[f"{pref}_acc"]).groupby(sub_t.seed).mean()
                    common = sorted(set(d_to.index).intersection(d_t.index))
                    diff = (d_to.loc[common] - d_t.loc[common]).to_numpy(dtype=float)
                    r_to = mto_idx.loc[(ss, m, v, cname)]
                    r_t = mt_idx.loc[(ss, m, v, cname)]
                    v_to = verdict_3way(float(r_to["delta_mean"]), float(r_to["p_holm"]))
                    v_t = verdict_3way(float(r_t["delta_mean"]), float(r_t["p_holm"]))
                    vc_rows.append({
                        "variant": v, "in_gap5a": bool(v in OTHER_10), "seedset": ss, "model": m,
                        "comparator": cname, "n_seeds": int(len(common)),
                        "mean_quantum_TO": float(r_to["mean_quantum"]),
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
    assert dec["complete"] is True and dec["units_present"] == 2000 and dec["all12_units_present"] == 2400
    for ss, key in [("s0-9", "primary_s0-9"), ("s10-19", "replication_s10-19")]:
        f_r = {
            m: {
                c: sorted(
                    maps[(maps.seedset == ss) & (maps.label == "huang") & (maps.model == m)
                         & (maps.quantum_arm == "q_tuned") & (maps.comparator == c)
                         & (maps.metric == "acc") & (maps.favourable == 1)].variant.tolist(),
                    key=VARIANTS.index,
                )
                for c in DECISION_COMPARATORS
            }
            for m in MODELS
        }
        r1 = sorted(set(f_r[MODELS[0]]["rbf_tuned"]) & set(f_r[MODELS[1]]["rbf_tuned"]), key=VARIANTS.index)
        r2 = sorted(set.intersection(*[set(f_r[m][c]) for m in MODELS for c in DECISION_COMPARATORS]), key=VARIANTS.index)
        assert dec[key]["R1_maps"] == r1 and dec[key]["R2_maps"] == r2
        assert dec[key]["P_R1_maps"] == [v for v in r1 if v in PAPER_MAPS]
        assert dec[key]["P_R2_maps"] == [v for v in r2 if v in PAPER_MAPS]

    assert dec["contrast_verdicts_gap5a_10maps"]["n_changed"] == int((vc[vc.in_gap5a].same_or_changed == "CHANGED").sum())
    assert dec["contrast_verdicts_all12"]["n_changed"] == int((vc.same_or_changed == "CHANGED").sum())

    chk = pd.read_csv(os.path.join(HERE, "clean_export_check.csv"))
    assert len(chk) == 200 and int(chk["different_node"].sum()) == 200
    assert dec["clean_export_check"]["verdict"] == "REPRODUCED"
    assert dec["clean_export_check"]["n_different_nodes"] == 200

    print(
        f"recompute_independent=PASS per_seed={d_ps:.2e} cells={d_cells:.2e} map_level={d_maps:.2e} "
        f"variant_comparison={d_vc:.2e} headline={dec['headline_outcome_verdict']} "
        f"gap5a_same={dec['contrast_verdicts_gap5a_10maps']['n_same']}/180"
    )


if __name__ == "__main__":
    main()
