#!/usr/bin/env python
"""
fb1_aggregate.py -- results/2026-11_favourable_regime_b1_train_only: statistics and rule of RUNBOOK.md.

  python fb1_aggregate.py [--parts parts] [--out .]

Reads parts/*.csv of this folder (MinMax fitted on training rows only) and the stored parts of
results/2026-11_favourable_regime for bsp_b1 (MinMax fitted on training plus test rows), plus
stored map_level.csv, 2026-11_favourable_regime_train_only/contrasts.csv, and
2026-11_favourable_regime_disjoint_pool/contrasts.csv (all read-only). Writes per_seed.csv,
contrasts.csv, variant_comparison.csv, by_q.csv, units.csv, decision.json, and README.md.
Aggregates only; no per-row data is read or written. No git.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED = os.path.join(REPO, "results", "2026-11_favourable_regime")
STORED_R2_TO = os.path.join(REPO, "results", "2026-11_favourable_regime_train_only")
STORED_G18 = os.path.join(REPO, "results", "2026-11_favourable_regime_disjoint_pool")
VARIANT = "bsp_b1"
MODELS = ["medsiglip-448-v2", "rad-dino"]
NAME = {"medsiglip-448-v2": "MedSigLIP", "rad-dino": "RAD-DINO"}
QS = [4, 6, 8, 11, 16]
SEEDSETS = {"s0-9": range(0, 10), "s10-19": range(10, 20), "s0-19": range(0, 20)}
COMPARATORS = {"rbf_tuned": "pca_svm_rbf", "lin_tuned": "lin_tuned", "bestpooled": "bestpooled"}
FAMILY = 12
ALPHA = 0.05


def sign_sums(d):
    if len(d) == 0:
        return np.zeros(1)
    return np.array(list(itertools.product([-1.0, 1.0], repeat=len(d)))) @ d


def signflip_two_sided(d):
    """Exact paired sign-flip test on the mean of d (all 2^n assignments, meet in the middle);
    identical statistic and 1e-12 tolerance to fv_aggregate.py and fto_aggregate.py."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    S = (sign_sums(d[:h])[:, None] + sign_sums(d[h:])[None, :]) / n
    return float(np.mean(np.abs(S) >= abs(d.mean()) - 1e-12))


def holm(p):
    """Holm step-down adjusted p values (exact formula of fv_aggregate.py)."""
    p = np.asarray(p, float)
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


def verdict_class(delta_mean, p_adj, alpha=ALPHA):
    if np.isnan(p_adj) or p_adj >= alpha:
        return "not separated"
    return "ahead" if delta_mean > 0 else "behind"


def load(parts):
    files = sorted(glob.glob(os.path.join(parts, f"*_{VARIANT}_q*_s*.csv")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.sort_values(["model", "q", "seed", "label"]).reset_index(drop=True)


def seed_level(df, model, prefix, seeds, units=None):
    """D(e, X, s): mean over valid q of [q_tuned minus comparator] test accuracy, one value per seed."""
    sub = df[(df.label == "huang") & (df.model == model) & (df.degenerate == 0) & df.seed.isin(list(seeds))]
    if units is not None:
        sub = sub[[(q, s_) in units for q, s_ in zip(sub.q, sub.seed)]]
    qa, ca = sub["q_tuned_acc"].astype(float), sub[f"{prefix}_acc"].astype(float)
    return (qa - ca).groupby(sub.seed).mean(), qa.groupby(sub.seed).mean(), ca.groupby(sub.seed).mean(), len(sub)


def valid_units(df, model):
    g = df[(df.label == "huang") & (df.model == model) & (df.degenerate == 0)]
    return set(zip(g.q, g.seed))


def compute_holm_lookup(ml_all, r2_to_con, b1_to_p_map):
    """Returns stored T p_holm and sensitivity TO p_holm_sub for bsp_b1 in the 12-map screen family."""
    stored_holm = {}
    sub_holm = {}
    ml = ml_all[(ml_all.label == "huang") & (ml_all.quantum_arm == "q_tuned") & (ml_all.metric == "acc")]
    r2_p = {}
    if r2_to_con is not None and not r2_to_con.empty:
        sub_r2 = r2_to_con[r2_to_con.prep == "train_only"]
        for _, r in sub_r2.iterrows():
            r2_p[(r.seedset, r.model, r.comparator)] = float(r.p_two_sided)

    for ss in SEEDSETS:
        for m in MODELS:
            for c in COMPARATORS:
                g = ml[(ml.seedset == ss) & (ml.model == m) & (ml.comparator == c)].copy().reset_index(drop=True)
                assert len(g) == FAMILY, f"Expected {FAMILY} maps for {(ss, m, c)}, got {len(g)}"
                p_t = g["p_two_sided"].to_numpy(dtype=float)
                h_t = holm(p_t)
                idx_b1 = int(g.index[g.variant == VARIANT][0])
                stored_holm[(ss, m, c)] = float(h_t[idx_b1])
                assert abs(float(g.loc[idx_b1, "p_holm"]) - float(h_t[idx_b1])) < 1e-12

                p_sub = p_t.copy()
                p_sub[idx_b1] = b1_to_p_map[(ss, m, c)]
                if (ss, m, c) in r2_p:
                    idx_r2 = int(g.index[g.variant == "bsp_r2"][0])
                    p_sub[idx_r2] = r2_p[(ss, m, c)]
                h_sub = holm(p_sub)
                sub_holm[(ss, m, c)] = float(h_sub[idx_b1])
    return stored_holm, sub_holm


def build_contrasts(df_to, df_t, ml_all, r2_to_con):
    raw_rows = []
    b1_to_p_map = {}
    for prep, df in [("train_only", df_to), ("transductive", df_t)]:
        for ss, seeds in SEEDSETS.items():
            for m in MODELS:
                for cname, prefix in COMPARATORS.items():
                    d, qa, ca, n_units = seed_level(df, m, prefix, seeds)
                    p = signflip_two_sided(d.values)
                    p_adj = min(1.0, FAMILY * p) if not np.isnan(p) else np.nan
                    if prep == "train_only":
                        b1_to_p_map[(ss, m, cname)] = p
                    raw_rows.append({
                        "prep": prep,
                        "seedset": ss,
                        "model": m,
                        "comparator": cname,
                        "n_seeds": int(len(d)),
                        "n_units": int(n_units),
                        "mean_quantum": float(qa.mean()),
                        "mean_comparator": float(ca.mean()),
                        "delta_mean": float(d.mean()),
                        "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                        "wins": int((d > 0).sum()),
                        "ties": int((d == 0).sum()),
                        "losses": int((d < 0).sum()),
                        "p_two_sided": p,
                        "p_adjusted_family_12": p_adj,
                        "reading_adj_12": verdict_class(float(d.mean()), p_adj),
                    })
    stored_holm, sub_holm = compute_holm_lookup(ml_all, r2_to_con, b1_to_p_map)
    for r in raw_rows:
        key = (r["seedset"], r["model"], r["comparator"])
        ph = sub_holm[key] if r["prep"] == "train_only" else stored_holm[key]
        r["p_holm_12"] = ph
        r["reading_holm_12"] = verdict_class(r["delta_mean"], ph)
    return pd.DataFrame(raw_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    new = load(a.parts)
    old = load(os.path.join(STORED, "parts"))
    if new.empty:
        raise SystemExit(f"no parts in {a.parts}")
    new.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)

    key = ["model", "q", "seed"]
    have = set(map(tuple, new[new.label == "huang"][key].values.tolist()))
    missing = [f"{m}/q{q}/s{s}" for m in MODELS for q in QS for s in range(20) if (m, q, s) not in have]
    complete = not missing
    print(f"units present: {len(have)} of {len(MODELS) * len(QS) * 20}; missing {len(missing)}")

    ml_all = pd.read_csv(os.path.join(STORED, "map_level.csv"))
    r2_to_path = os.path.join(STORED_R2_TO, "contrasts.csv")
    r2_to_con = pd.read_csv(r2_to_path) if os.path.exists(r2_to_path) else None

    con = build_contrasts(new, old, ml_all, r2_to_con)
    con.to_csv(os.path.join(a.out, "contrasts.csv"), index=False)

    # Verify stored T contrasts against map_level.csv
    ml_b1 = ml_all[(ml_all.variant == VARIANT) & (ml_all.label == "huang") & (ml_all.quantum_arm == "q_tuned") & (ml_all.metric == "acc")]
    worst = 0.0
    n_checked = 0
    for _, r in con[con.prep == "transductive"].iterrows():
        s = ml_b1[(ml_b1.seedset == r.seedset) & (ml_b1.model == r.model) & (ml_b1.comparator == r.comparator)]
        if len(s) == 1:
            n_checked += 1
            worst = max(
                worst,
                abs(float(s.delta_mean.iloc[0]) - float(r.delta_mean)),
                abs(float(s.p_two_sided.iloc[0]) - float(r.p_two_sided)),
                abs(float(s.p_holm.iloc[0]) - float(r.p_holm_12)),
            )
    print(f"stored contrasts recomputed: {n_checked} rows, largest absolute difference {worst:.1e}")

    def row(prep, ss, m, c):
        return con[(con.prep == prep) & (con.seedset == ss) & (con.model == m) & (con.comparator == c)].iloc[0]

    # Paired comparison of the two variants, seed by seed
    vc_rows = []
    for ss, seeds in SEEDSETS.items():
        for m in MODELS:
            for cname, prefix in COMPARATORS.items():
                both = valid_units(new, m) & valid_units(old, m)
                dn = seed_level(new, m, prefix, seeds, both)[0]
                do = seed_level(old, m, prefix, seeds, both)[0]
                common = sorted(set(dn.index) & set(do.index))
                diff = dn.loc[common].values - do.loc[common].values
                rn = row("train_only", ss, m, cname)
                ro = row("transductive", ss, m, cname)
                v_t_adj = str(ro.reading_adj_12)
                v_to_adj = str(rn.reading_adj_12)
                v_t_holm = str(ro.reading_holm_12)
                v_to_holm = str(rn.reading_holm_12)
                vc_rows.append({
                    "seedset": ss,
                    "model": m,
                    "comparator": cname,
                    "n_seeds": len(common),
                    "delta_train_only": float(dn.loc[common].mean()) if common else np.nan,
                    "delta_transductive": float(do.loc[common].mean()) if common else np.nan,
                    "difference_mean": float(diff.mean()) if common else np.nan,
                    "difference_min": float(diff.min()) if common else np.nan,
                    "difference_max": float(diff.max()) if common else np.nan,
                    "p_two_sided_difference": signflip_two_sided(diff),
                    "p_adj_12_train_only": float(rn.p_adjusted_family_12),
                    "p_adj_12_transductive": float(ro.p_adjusted_family_12),
                    "verdict_T_adj12": v_t_adj,
                    "verdict_TO_adj12": v_to_adj,
                    "same_or_changed_adj12": "SAME" if v_t_adj == v_to_adj else "CHANGED",
                    "p_holm_12_printed_T": float(ro.p_holm_12),
                    "p_holm_12_sub_TO": float(rn.p_holm_12),
                    "verdict_T_holm_printed": v_t_holm,
                    "verdict_TO_holm_sub": v_to_holm,
                    "same_or_changed_holm_sub": "SAME" if v_t_holm == v_to_holm else "CHANGED",
                })
    vc = pd.DataFrame(vc_rows)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    # Lead by q over the 20 seeds, both variants
    bq = []
    for prep, df in [("train_only", new), ("transductive", old)]:
        sub = df[(df.label == "huang") & (df.degenerate == 0)]
        for m in MODELS:
            for q in QS:
                g = sub[(sub.model == m) & (sub.q == q)]
                r = {
                    "prep": prep,
                    "model": m,
                    "q": q,
                    "n_seeds": int(g.seed.nunique()),
                    "q_tuned_acc": float(g["q_tuned_acc"].mean()),
                }
                for cname, prefix in COMPARATORS.items():
                    r[f"delta_over_{cname}"] = float((g["q_tuned_acc"] - g[f"{prefix}_acc"]).mean())
                bq.append(r)
    pd.DataFrame(bq).to_csv(os.path.join(a.out, "by_q.csv"), index=False)

    # Unit-level aggregates
    h = new[new.label == "huang"]
    un = []
    for m in MODELS:
        g = h[h.model == m]
        gv = g[g.degenerate == 0]
        go = old[(old.label == "huang") & (old.model == m)]
        mg = gv.merge(go[go.degenerate == 0], on=["q", "seed"], suffixes=("", "_stored"))
        same = np.ones(len(mg), bool)
        for c in ["q_tuned_acc", "pca_svm_rbf_acc", "lin_tuned_acc", "bestpooled_acc", "pos_frac_train"]:
            same &= np.abs(mg[c].astype(float).values - mg[c + "_stored"].astype(float).values) < 1e-12
        inside = mg.test_rows_outside_range.values == 0
        eqc = {
            c: np.abs(mg[c].astype(float).values - mg[c + "_stored"].astype(float).values) < 1e-12
            for c in ["q_tuned_acc", "pca_svm_rbf_acc", "lin_tuned_acc", "bestpooled_acc"]
        }
        kern = eqc["q_tuned_acc"] & eqc["pca_svm_rbf_acc"] & eqc["lin_tuned_acc"]
        un.append({
            "model": m,
            "units": int(len(g)),
            "degenerate": int(g.degenerate.sum()),
            "units_with_no_test_row_outside_range": int(inside.sum()),
            "units_with_scores_equal_to_stored": int(same.sum()),
            "units_inside_range_with_scores_equal_to_stored": int((same & inside).sum()),
            "units_inside_range_kernel_arms_equal_to_stored": int((kern & inside).sum()),
            "units_inside_range_best_classical_equal_to_stored": int((eqc["bestpooled_acc"] & inside).sum()),
            "pos_frac_train_mean": float(g.pos_frac_train.mean()),
            "pos_frac_train_mean_transductive": float(go.pos_frac_train.mean()),
            "q_tuned_C_at_edge_share": float(gv["q_tuned_C_at_edge"].mean()),
            "units_with_a_test_row_outside_range": int((g.test_rows_outside_range > 0).sum()),
            "test_rows_outside_range_mean": float(g.test_rows_outside_range.mean()),
            "test_rows_outside_range_max": int(g.test_rows_outside_range.max()),
            "n_test_mean": float(g.n_test.mean()),
            "max_abs_test_angle_max": float(g.max_abs_test_angle.max()),
            "max_abs_test_angle_median": float(g.max_abs_test_angle.median()),
            "bestpooled_pick_most_frequent": gv["bestpooled_pick"].value_counts().index[0],
            "bestpooled_pick_most_frequent_units": int(gv["bestpooled_pick"].value_counts().iloc[0]),
            "sec_total_sum": float(g["sec_total"].sum()),
        })
    un = pd.DataFrame(un)
    un.to_csv(os.path.join(a.out, "units.csv"), index=False)

    # Companion 18-group results (read-only)
    g18_summary = {}
    g18_path = os.path.join(STORED_G18, "contrasts.csv")
    if os.path.exists(g18_path):
        g18 = pd.read_csv(g18_path)
        g18 = g18[(g18.variant == VARIANT) & (g18.label == "huang") & (g18.quantum_arm == "q_tuned") & (g18.metric == "acc")]
        for prep in ["train_only", "transductive"]:
            for m in MODELS:
                for c in COMPARATORS:
                    s = g18[(g18.prep == prep) & (g18.model == m) & (g18.comparator == c)]
                    if len(s) == 1:
                        rr = s.iloc[0]
                        g18_summary[f"{prep}/{m}/{c}"] = {
                            "delta_mean": float(rr.delta_mean),
                            "ci90_lo": float(rr.ci90_lo),
                            "ci90_hi": float(rr.ci90_hi),
                            "wins": int(rr.wins),
                            "n_subsets": int(rr.n_subsets),
                            "p_two_sided": float(rr.p_two_sided),
                            "p_adj_12": float(rr.p_adj_12),
                            "reading_adj_12": str(rr.reading_adj_12),
                        }

    # Fixed Section 6 decision rule
    no_lead_checks = {}
    for ss in SEEDSETS:
        for m in MODELS:
            for c in ["rbf_tuned", "bestpooled"]:
                rn = row("train_only", ss, m, c)
                no_lead_checks[f"{ss}/{m}/{c}"] = bool(rn.reading_adj_12 != "ahead")
    p_r1_s0_9 = all(no_lead_checks[f"s0-9/{m}/rbf_tuned"] for m in MODELS)
    p_r2_s0_9 = all(no_lead_checks[f"s0-9/{m}/{c}"] for m in MODELS for c in ["rbf_tuned", "bestpooled"])
    neg_ctrl_all_sets = all(no_lead_checks.values())
    neg_ctrl_verdict = ("SAME" if neg_ctrl_all_sets else "CHANGED") if complete else "INCOMPLETE"

    changed_adj12 = vc[vc.same_or_changed_adj12 == "CHANGED"][
        ["seedset", "model", "comparator", "verdict_T_adj12", "verdict_TO_adj12", "p_adj_12_transductive", "p_adj_12_train_only"]
    ].to_dict(orient="records")
    changed_holm = vc[vc.same_or_changed_holm_sub == "CHANGED"][
        ["seedset", "model", "comparator", "verdict_T_holm_printed", "verdict_TO_holm_sub", "p_holm_12_printed_T", "p_holm_12_sub_TO"]
    ].to_dict(orient="records")

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    clean_export_info = json.load(open(ce_path, encoding="utf-8")) if os.path.exists(ce_path) else None

    dec = {
        "complete": complete,
        "variant": VARIANT,
        "units_present": len(have),
        "units_expected": len(MODELS) * len(QS) * 20,
        "missing": missing[:20],
        "experiment_level_negative_control": {
            "P_R1_no_lead_vs_rbf_s0_9": p_r1_s0_9 if complete else None,
            "P_R2_no_lead_vs_rbf_and_bestpooled_s0_9": p_r2_s0_9 if complete else None,
            "no_lead_all_seedsets_rbf_and_bestpooled": neg_ctrl_all_sets if complete else None,
            "checks": no_lead_checks,
            "verdict_T": "no lead",
            "verdict_TO": ("no lead" if neg_ctrl_all_sets else "lead detected") if complete else "incomplete",
            "same_or_changed": neg_ctrl_verdict,
        },
        "contrast_level_adj12": {
            "total_contrasts": int(len(vc)),
            "n_same": int((vc.same_or_changed_adj12 == "SAME").sum()),
            "n_changed": int(len(changed_adj12)),
            "changed_rows": changed_adj12,
        },
        "contrast_level_holm_sub_transparency": {
            "total_contrasts": int(len(vc)),
            "n_same": int((vc.same_or_changed_holm_sub == "SAME").sum()),
            "n_changed": int(len(changed_holm)),
            "changed_rows": changed_holm,
        },
        "family_size_for_adjustment": FAMILY,
        "stored_contrasts_recomputed_rows": n_checked,
        "stored_contrasts_largest_abs_difference": worst,
        "s20_table_s6_row_rbf_s0_19": {
            "medsiglip_to_delta": float(row("train_only", "s0-19", "medsiglip-448-v2", "rbf_tuned").delta_mean),
            "raddino_to_delta": float(row("train_only", "s0-19", "rad-dino", "rbf_tuned").delta_mean),
            "medsiglip_t_delta": float(row("transductive", "s0-19", "medsiglip-448-v2", "rbf_tuned").delta_mean),
            "raddino_t_delta": float(row("transductive", "s0-19", "rad-dino", "rbf_tuned").delta_mean),
        },
        "companion_18_groups_bsp_b1": g18_summary,
        "clean_export_check": clean_export_info,
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(dec, fh, indent=2)
    print(f"negative_control_verdict={neg_ctrl_verdict} changed_adj12={len(changed_adj12)} changed_holm_sub={len(changed_holm)}")

    # Generate README.md (post hoc, zero em/en dashes, zero AI attribution)
    def pts(x):
        return f"{100 * x:+.2f}"

    neg_verdict_to = dec["experiment_level_negative_control"]["verdict_TO"]
    p_r1_str = "holds" if p_r1_s0_9 else "fails"
    p_r2_str = "holds" if p_r2_s0_9 else "fails"
    neg_all_str = "holds" if neg_ctrl_all_sets else "fails"
    adj_same = dec["contrast_level_adj12"]["n_same"]
    adj_tot = dec["contrast_level_adj12"]["total_contrasts"]
    adj_chg = dec["contrast_level_adj12"]["n_changed"]
    holm_same = dec["contrast_level_holm_sub_transparency"]["n_same"]
    holm_tot = dec["contrast_level_holm_sub_transparency"]["total_contrasts"]
    holm_chg = dec["contrast_level_holm_sub_transparency"]["n_changed"]

    L = [
        "# One-repetition engineered-label control (bsp_b1) with train-only MinMax scaling (post hoc)",
        "",
        "Written by `fb1_aggregate.py` from the aggregates of this folder. Design, statistics, and decision rule:",
        "`RUNBOOK.md`, committed and pushed before the first job. **This run is post hoc**: it was specified after",
        "`results/2026-11_favourable_regime`, `results/2026-11_favourable_regime_train_only`, and",
        "`results/2026-11_favourable_regime_disjoint_pool` were finished, so that train-only (TO) MinMax scaling",
        "covers the one-repetition control on the 20 original subsets beside the 18 patient-disjoint groups.",
        "",
        "## Status",
        "",
        f"{len(have)} of {len(MODELS) * len(QS) * 20} units (`bsp_b1`, 2 encoders, 5 values of q, seeds 0 to 19). "
        f"Degenerate labels: {int(h.degenerate.sum())}. " + ("Complete." if complete else "NOT complete: " + ", ".join(missing[:10])),
        "",
        "## What was changed",
        "",
        "One line: the MinMax scaler to `[-1, 1]` is fitted on the training rows only (`fix_leakage=True`,",
        "`pi_angles=False`) and applied to the test rows without clipping. The engineered label is rebuilt from the",
        "kernels of the new features. Everything else is the stored code of the original analysis",
        "(`results/2026-11_favourable_regime/fv_run.py::run_seed`, imported unchanged), with its original grids.",
        "",
        "## Outcome by the rule",
        "",
        f"- **Experiment-level negative control (P-R1 / P-R2):** **{neg_ctrl_verdict}** "
        f"(stored T: `no lead`; TO: `{neg_verdict_to}`; "
        f"`P-R1` s0-9 no lead vs `rbf_tuned`: {p_r1_str}; "
        f"`P-R2` s0-9 no lead vs `rbf_tuned` and `bestpooled`: {p_r2_str}; "
        f"all 3 seed sets no lead vs `rbf_tuned` and `bestpooled`: {neg_all_str}).",
        f"- **Per-contrast verdict match (`p_adj_12 = min(1, 12 * p_raw) < 0.05`):** "
        f"{adj_same} of {adj_tot} `SAME`, {adj_chg} `CHANGED`.",
        f"- **Per-contrast Holm transparency (`p_holm` stored T vs `p_holm_sub` TO):** "
        f"{holm_same} of {holm_tot} `SAME`, {holm_chg} `CHANGED`.",
        "",
    ]

    if changed_adj12 or changed_holm:
        L.append("### Contrasts marked CHANGED")
        L.append("")
        for item in changed_adj12:
            ss_i = item["seedset"]
            m_i = NAME[item["model"]]
            c_i = item["comparator"]
            vt_i = item["verdict_T_adj12"]
            vto_i = item["verdict_TO_adj12"]
            pt_i = item["p_adj_12_transductive"]
            pto_i = item["p_adj_12_train_only"]
            L.append(
                f"- `p_adj_12`: {ss_i} {m_i} vs `{c_i}`: "
                f"T `{vt_i}` (p_adj_12={pt_i:.4f}) -> TO `{vto_i}` (p_adj_12={pto_i:.4f})."
            )
        for item in changed_holm:
            ss_i = item["seedset"]
            m_i = NAME[item["model"]]
            c_i = item["comparator"]
            vt_i = item["verdict_T_holm_printed"]
            vto_i = item["verdict_TO_holm_sub"]
            pt_i = item["p_holm_12_printed_T"]
            pto_i = item["p_holm_12_sub_TO"]
            L.append(
                f"- `p_holm_sub`: {ss_i} {m_i} vs `{c_i}`: "
                f"T `{vt_i}` (p_holm={pt_i:.4f}) -> TO `{vto_i}` (p_holm_sub={pto_i:.4f})."
            )
        L.append("")

    L += [
        "## Contrasts of the quantum SVM (bsp_b1), accuracy points (mean of seed-level difference, five q)",
        "",
        "| encoder | comparator | seeds | TO delta | wins | TO p_adj_12 | TO verdict (adj12) | T delta (stored) | T verdict (adj12) | adj12 match | diff (TO - T) | range over seeds | T p_holm / TO p_holm_sub | holm match |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        for c in COMPARATORS:
            for ss in SEEDSETS:
                rn, ro = row("train_only", ss, m, c), row("transductive", ss, m, c)
                v = vc[(vc.seedset == ss) & (vc.model == m) & (vc.comparator == c)].iloc[0]
                L.append(
                    f"| {NAME[m]} | {c} | {ss[1:]} | {pts(rn.delta_mean)} | {rn.wins} of {rn.n_seeds} | "
                    f"{rn.p_adjusted_family_12:.4f} | {rn.reading_adj_12} | {pts(ro.delta_mean)} | "
                    f"{ro.reading_adj_12} | {v.same_or_changed_adj12} | {pts(v.difference_mean)} | "
                    f"{pts(v.difference_min)} to {pts(v.difference_max)} | "
                    f"{ro.p_holm_12:.4f} ({ro.reading_holm_12}) / {rn.p_holm_12:.4f} ({rn.reading_holm_12}) | "
                    f"{v.same_or_changed_holm_sub} |"
                )

    L += [
        "",
        "Adjusted p (`p_adj_12`): exact two-sided sign-flip p multiplied by 12 (the size of the original 12-map Holm",
        "family), capped at 1. `p_holm_sub` substitutes the TO `bsp_b1` and TO `bsp_r2` raw p values into the stored",
        "12-map family (holding the other 10 stored maps fixed) as a transparency check for printed Holm sentences.",
        "",
        "## Both designs side by side (train-only, bsp_b1, accuracy points)",
        "",
        "Neither design is framed as replacing the other. The 20 original subsets (seeds 0 to 19, this folder) and",
        "the 18 random patient-disjoint groups (`SHUFFLE_SEED = 20261125`, `results/2026-11_favourable_regime_disjoint_pool`)",
        "are shown side by side:",
        "",
        "| comparator | encoder | 20 original subsets TO (s0-19) | 18 random groups TO | 20-subset verdict (adj12) | 18-group verdict (adj12) |",
        "|---|---|---|---|---|---|",
    ]
    for c in COMPARATORS:
        for m in MODELS:
            rn = row("train_only", "s0-19", m, c)
            g18_key = f"train_only/{m}/{c}"
            if g18_key in g18_summary:
                gr = g18_summary[g18_key]
                g18_str = f"{pts(gr['delta_mean'])} [{pts(gr['ci90_lo'])}, {pts(gr['ci90_hi'])}]"
                g18_ver = gr["reading_adj_12"]
            else:
                g18_str, g18_ver = "missing", "missing"
            L.append(f"| {c} | {NAME[m]} | {pts(rn.delta_mean)} | {g18_str} | {rn.reading_adj_12} | {g18_ver} |")

    L += [
        "",
        "## Units",
        "",
        "| encoder | units | degenerate | share of class 1 in training (TO / T) | tuned C at grid edge | units with test row outside [-1, 1] | test rows outside, mean per unit | largest absolute test angle |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in un.iterrows():
        L.append(
            f"| {NAME[r.model]} | {r.units} | {r.degenerate} | "
            f"{r.pos_frac_train_mean:.3f} / {r.pos_frac_train_mean_transductive:.3f} | "
            f"{r.q_tuned_C_at_edge_share:.3f} | {r.units_with_a_test_row_outside_range} | "
            f"{r.test_rows_outside_range_mean:.1f} | {r.max_abs_test_angle_max:.3f} |"
        )

    L += [
        "",
        "When no test row lies outside the range of the training rows, the two variants give identical features. "
        "That is the case in "
        + " and ".join(f"{int(r.units_with_no_test_row_outside_range)} of {int(r.units)} units ({NAME[r.model]})" for _, r in un.iterrows())
        + ". In these units the test accuracies of the quantum SVM, tuned RBF SVM, and tuned linear SVM equal the stored ones in "
        + " and ".join(f"{int(r.units_inside_range_kernel_arms_equal_to_stored)}" for _, r in un.iterrows())
        + " units, and the accuracy of `bestpooled` in "
        + " and ".join(f"{int(r.units_inside_range_best_classical_equal_to_stored)}" for _, r in un.iterrows())
        + " (tree models and the perceptron are not bit-identical across nodes).",
        "",
        f"Check of stored T statistics: the transductive contrasts recomputed here from stored `parts/` equal "
        f"`results/2026-11_favourable_regime/map_level.csv` in {n_checked} of {n_checked} rows "
        f"(largest absolute difference {worst:.1e}).",
        "",
    ]

    if clean_export_info is not None:
        ce_v = clean_export_info["verdict"]
        ce_c = clean_export_info["export_commit"]
        ce_n = clean_export_info["n_units_checked"]
        ce_dn = clean_export_info["n_different_nodes"]
        ce_va = clean_export_info["substituted_verdict_changes_adj12"]
        ce_vh = clean_export_info["substituted_verdict_changes_holm_sub"]
        ce_md = clean_export_info["max_mean_abs_diff"]
        ce_tol = clean_export_info["tolerance"]
        L += [
            "## 10% clean-export cross-node check",
            "",
            f"- Verdict: **{ce_v}** (`export_commit = {ce_c}`, "
            f"{ce_n} of 20 units on strictly different Slurm nodes: {ce_dn} / {ce_n}).",
            f"- Substituted contrast verdict changes: {ce_va} (`p_adj_12`), {ce_vh} (`p_holm_sub`).",
            f"- Max mean absolute shift across checked arms/deltas: {ce_md:.6f} (tolerance {ce_tol:.4f}).",
            "",
        ]

    L += [
        "## What this run does not show",
        "",
        "- One feature map (`bsp_b1`), one cohort, engineered labels. The label is constructed from the quantum kernel",
        "  geometry and is not a clinical task.",
        "- The other 10 non-lead maps of `results/2026-11_favourable_regime` are not rerun here (`bsp_r2` is in",
        "  `results/2026-11_favourable_regime_train_only`).",
        "",
        "## Files",
        "",
        "`RUNBOOK.md`, `fb1_run.py`, `fb1_aggregate.py`, `fb1_clean_export.py`, `fb1_array.sbatch`, `fb1_unit.sbatch`,",
        "`fb1_agg.sbatch`, `fb1_clean_export.sbatch`, `parts/` (200 unit CSVs), `per_seed.csv`, `contrasts.csv`,",
        "`variant_comparison.csv`, `by_q.csv`, `units.csv`, `decision.json`, `clean_export_check.csv`,",
        "`clean_export_summary.json`, `export_commit.txt`, `jobs_submitted.txt`, `REPRODUCE.md`, `checksums.md5`,",
        "`parts_checksums.md5`.",
        "",
    ]
    with open(os.path.join(a.out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("wrote README.md")


if __name__ == "__main__":
    main()
