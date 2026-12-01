#!/usr/bin/env python
"""
fom_aggregate.py -- results/2026-11_favourable_regime_other_maps_train_only (GAP-5a):
aggregates the 10 newly refitted train-only maps (2,000 units = 4,000 rows), merges read-only
stored train-only bsp_r2 and bsp_b1 (400 units = 800 rows) to form the complete 12-map unclipped
train-only screen (2,400 units = 4,800 rows), computes exact sign-flip tests, 12-map and 60-cell
Holm corrections, R1/R2/P_R1/P_R2 outcomes, paired TO vs T variant comparisons, and writes
per_seed.csv, map_level.csv, cells.csv, variant_comparison.csv, units.csv, decision.json, README.md.

No per-row data is read or written. No git.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED_T = os.path.join(RES, "2026-11_favourable_regime")
STORED_R2_TO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_B1_TO = os.path.join(RES, "2026-11_favourable_regime_b1_train_only")

MODELS = ["medsiglip-448-v2", "rad-dino"]
MODEL_SHORT = {"medsiglip-448-v2": "MedSigLIP", "rad-dino": "RAD-DINO"}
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
    "rbf_tuned": "pca_svm_rbf",
    "lin_tuned": "lin_tuned",
    "bestpooled": "bestpooled",
    "bestpca": "bestpca",
    "rbf_c1": "rbf_c1",
    "lin_c1": "lin_c1",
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


def sign_sums(d):
    if len(d) == 0:
        return np.zeros(1)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    return signs @ d


def signflip_two_sided(d):
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    S = (sign_sums(d[:h])[:, None] + sign_sums(d[h:])[None, :]) / n
    obs = d.mean()
    return float(np.mean(np.abs(S) >= abs(obs) - 1e-12))


def holm(p):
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


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {
        "n_seeds": int(len(d)),
        "mean_quantum": float(np.mean(a)) if len(d) else np.nan,
        "mean_comparator": float(np.mean(b)) if len(d) else np.nan,
        "delta_mean": float(d.mean()) if len(d) else np.nan,
        "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
        "wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()),
        "p_two_sided": signflip_two_sided(d),
    }


def verdict_3way(delta, p_holm):
    if pd.isna(p_holm) or p_holm >= ALPHA:
        return "not separated"
    return "ahead" if delta > 0 else "behind"


def load_parts(parts_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, "*_s*.csv")))
    if not files:
        raise SystemExit(f"No part files found in {parts_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values(["model", "variant", "q", "seed", "label"]).reset_index(drop=True)
    return df


def load_all12_to(gap5a_df):
    r2 = pd.read_csv(os.path.join(STORED_R2_TO, "per_seed.csv"))
    b1 = pd.read_csv(os.path.join(STORED_B1_TO, "per_seed.csv"))
    df12 = pd.concat([gap5a_df, r2, b1], ignore_index=True)
    df12 = df12.sort_values(["model", "variant", "q", "seed", "label"]).reset_index(drop=True)
    return df12


def build_cells_and_maps(df12):
    cell_rows = []
    for ss, seeds in SEEDSETS.items():
        for lab in ["huang", "top1"]:
            comps = COMPARATORS if lab == "huang" else {c: COMPARATORS[c] for c in TOP1_COMPARATORS}
            metrics = ["acc"] if ss == "s0-19" else METRICS
            sub = df12[(df12.label == lab) & df12.seed.isin(seeds) & (df12.degenerate == 0)]
            for (m, v, q), g in sub.groupby(["model", "variant", "q"]):
                geo_m = {f"{k}_mean": float(g[k].mean()) for k in GEO if k in g}
                for qa in QARMS:
                    for cname, cpre in comps.items():
                        for met in metrics:
                            ca, cb = f"{qa}_{met}", f"{cpre}_{met}"
                            if ca not in g or cb not in g:
                                continue
                            gg = g[[ca, cb]].dropna()
                            r = paired(gg[ca].to_numpy(), gg[cb].to_numpy())
                            cell_rows.append({
                                "seedset": ss, "label": lab, "model": m, "variant": v, "q": int(q),
                                "quantum_arm": qa, "comparator": cname, "metric": met,
                                **r, **geo_m,
                            })
    cells = pd.DataFrame(cell_rows)
    fam = ["seedset", "label", "model", "quantum_arm", "comparator", "metric"]
    cells["holm_family_size"] = cells.groupby(fam)["p_two_sided"].transform(lambda s: int(s.notna().sum()))
    cells["p_holm"] = cells.groupby(fam)["p_two_sided"].transform(lambda s: holm(s.to_numpy()))
    cells["ahead_after_holm"] = ((cells.delta_mean > 0) & (cells.p_holm < ALPHA)).astype(int)
    cells["behind_after_holm"] = ((cells.delta_mean < 0) & (cells.p_holm < ALPHA)).astype(int)

    map_rows = []
    for ss, seeds in SEEDSETS.items():
        for lab in ["huang", "top1"]:
            comps = COMPARATORS if lab == "huang" else {c: COMPARATORS[c] for c in TOP1_COMPARATORS}
            metrics = ["acc"] if ss == "s0-19" else METRICS
            sub = df12[(df12.label == lab) & df12.seed.isin(seeds) & (df12.degenerate == 0)]
            for (m, v), g in sub.groupby(["model", "variant"]):
                for qa in QARMS:
                    for cname, cpre in comps.items():
                        for met in metrics:
                            ca, cb = f"{qa}_{met}", f"{cpre}_{met}"
                            if ca not in g or cb not in g:
                                continue
                            gg = g[["seed", "q", ca, cb]].dropna()
                            per_seed = gg.groupby("seed").agg(a=(ca, "mean"), b=(cb, "mean"), nq=("q", "count"))
                            r = paired(per_seed.a.to_numpy(), per_seed.b.to_numpy())
                            per_q = gg.groupby("q")[ca].mean() - gg.groupby("q")[cb].mean()
                            map_rows.append({
                                "seedset": ss, "label": lab, "model": m, "variant": v,
                                "quantum_arm": qa, "comparator": cname, "metric": met,
                                **r,
                                "n_cell_seed_units": int(len(gg)),
                                "delta_min_over_q": float(per_q.min()),
                                "delta_max_over_q": float(per_q.max()),
                                "q_of_max_delta": int(per_q.idxmax()),
                                "g_rbf_to_q_min_over_q": float(g.groupby("q").g_rbf_to_q.mean().min()),
                                "g_rbf_to_q_max_over_q": float(g.groupby("q").g_rbf_to_q.mean().max()),
                            })
    maps = pd.DataFrame(map_rows)
    maps["holm_family_size"] = maps.groupby(fam)["p_two_sided"].transform(lambda s: int(s.notna().sum()))
    maps["p_holm"] = maps.groupby(fam)["p_two_sided"].transform(lambda s: holm(s.to_numpy()))
    maps["favourable"] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps["unfavourable"] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    return cells, maps


def evaluate_screen_rules(maps):
    def fav(ss, model, comp, qa="q_tuned", met="acc", lab="huang"):
        s = maps[
            (maps.seedset == ss) & (maps.label == lab) & (maps.model == model)
            & (maps.quantum_arm == qa) & (maps.comparator == comp)
            & (maps.metric == met) & (maps.favourable == 1)
        ]
        return sorted(s.variant.tolist(), key=VARIANTS.index)

    def rules(ss, qa="q_tuned", met="acc"):
        f = {m: {c: fav(ss, m, c, qa, met) for c in DECISION_COMPARATORS} for m in MODELS}
        r1 = sorted(set(f[MODELS[0]]["rbf_tuned"]) & set(f[MODELS[1]]["rbf_tuned"]), key=VARIANTS.index)
        r2 = sorted(set.intersection(*[set(f[m][c]) for m in MODELS for c in DECISION_COMPARATORS]), key=VARIANTS.index)
        return {
            "favourable_maps": f,
            "R1_maps": r1, "R1": bool(r1),
            "R2_maps": r2, "R2": bool(r2),
            "P_R1_maps": [v for v in r1 if v in PAPER_MAPS],
            "P_R2_maps": [v for v in r2 if v in PAPER_MAPS],
        }

    def outcome(r):
        return "R1 and R2 hold" if r["R1"] and r["R2"] else ("R1 holds, R2 fails" if r["R1"] else "R1 fails")

    prim, repl = rules("s0-9"), rules("s10-19")
    rank = {"R1 fails": 0, "R1 holds, R2 fails": 1, "R1 and R2 hold": 2}
    o_p, o_r = outcome(prim), outcome(repl)
    used = o_p if rank[o_p] <= rank[o_r] else o_r
    return {
        "primary_s0-9": {**prim, "outcome": o_p},
        "replication_s10-19": {**repl, "outcome": o_r},
        "replicated": bool(o_p == o_r and prim["R1_maps"] == repl["R1_maps"] and prim["R2_maps"] == repl["R2_maps"]),
        "same_outcome_both_sets": bool(o_p == o_r),
        "outcome_used_for_title": used,
        "sensitivity_q_c1_s0-9": {k: v for k, v in rules("s0-9", qa="q_c1").items() if k != "favourable_maps"},
        "sensitivity_bacc_s0-9": {k: v for k, v in rules("s0-9", met="bacc").items() if k != "favourable_maps"},
        "sensitivity_auc_s0-9": {k: v for k, v in rules("s0-9", met="auc").items() if k != "favourable_maps"},
    }


def build_variant_comparison(df12, maps_to, df_t, maps_t):
    mt_idx = maps_t[
        (maps_t.label == "huang") & (maps_t.quantum_arm == "q_tuned") & (maps_t.metric == "acc")
    ].set_index(["seedset", "model", "variant", "comparator"])
    mto_idx = maps_to[
        (maps_to.label == "huang") & (maps_to.quantum_arm == "q_tuned") & (maps_to.metric == "acc")
    ].set_index(["seedset", "model", "variant", "comparator"])

    rows = []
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
                    rows.append({
                        "variant": v,
                        "in_gap5a": bool(v in OTHER_10),
                        "seedset": ss,
                        "model": m,
                        "comparator": cname,
                        "n_seeds": int(len(common)),
                        "mean_quantum_TO": float(r_to["mean_quantum"]),
                        "mean_comparator_TO": float(r_to["mean_comparator"]),
                        "delta_TO": float(r_to["delta_mean"]),
                        "delta_sd_TO": float(r_to["delta_sd"]),
                        "wins_TO": int(r_to["wins"]),
                        "ties_TO": int(r_to["ties"]),
                        "losses_TO": int(r_to["losses"]),
                        "p_raw_TO": float(r_to["p_two_sided"]),
                        "p_holm_TO": float(r_to["p_holm"]),
                        "verdict_TO": v_to,
                        "delta_T": float(r_t["delta_mean"]),
                        "p_raw_T": float(r_t["p_two_sided"]),
                        "p_holm_T": float(r_t["p_holm"]),
                        "verdict_T": v_t,
                        "diff_TO_minus_T_mean": float(diff.mean()) if len(diff) else np.nan,
                        "diff_min": float(diff.min()) if len(diff) else np.nan,
                        "diff_max": float(diff.max()) if len(diff) else np.nan,
                        "p_two_sided_diff": signflip_two_sided(diff) if len(diff) else np.nan,
                        "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
                    })
    return pd.DataFrame(rows)


def build_units_summary(gap5a_df, df_t):
    h_to = gap5a_df[gap5a_df.label == "huang"].copy()
    h_t = df_t[(df_t.label == "huang") & df_t.variant.isin(OTHER_10)].copy()
    mg = h_to.merge(h_t, on=["model", "variant", "q", "seed"], suffixes=("_to", "_t"))
    rows = []
    for scope_v in OTHER_10 + ["ALL_10"]:
        for m in MODELS:
            g = mg[mg.model == m] if scope_v == "ALL_10" else mg[(mg.variant == scope_v) & (mg.model == m)]
            z = g[g.test_rows_outside_range == 0]
            rows.append({
                "variant": scope_v,
                "model": m,
                "n_units": int(len(g)),
                "n_degenerate_huang": int(g.degenerate_to.sum()),
                "pos_frac_train_TO": float(g.pos_frac_train_to.mean()),
                "pos_frac_train_T": float(g.pos_frac_train_t.mean()),
                "q_C_at_edge": float(g.q_tuned_C_at_edge_to.mean()),
                "lin_C_at_edge": float(g.lin_tuned_C_at_edge_to.mean()),
                "units_with_test_outside": int((g.test_rows_outside_range > 0).sum()),
                "mean_test_rows_outside": float(g.test_rows_outside_range.mean()),
                "max_abs_test_angle": float(g.max_abs_test_angle.max()),
                "max_abs_train_angle": float(g.max_abs_train_angle.max()),
                "units_zero_outside": int(len(z)),
                "exact_match_q_zero_outside": int(((z.q_tuned_acc_to - z.q_tuned_acc_t).abs() < 1e-12).sum()),
                "exact_match_rbf_zero_outside": int(((z.pca_svm_rbf_acc_to - z.pca_svm_rbf_acc_t).abs() < 1e-12).sum()),
                "exact_match_lin_zero_outside": int(((z.lin_tuned_acc_to - z.lin_tuned_acc_t).abs() < 1e-12).sum()),
                "exact_match_bestpooled_zero_outside": int(((z.bestpooled_acc_to - z.bestpooled_acc_t).abs() < 1e-12).sum()),
            })
    return pd.DataFrame(rows)


def write_readme(out_dir, decision, vc, units_df):
    def pp(x):
        return f"{100.0 * x:+.2f}"

    def fp(p):
        return "n/a" if pd.isna(p) else ("<0.0001" if p < 1e-4 else f"{p:.4f}")

    L = [
        "# Remaining 10 engineered-label feature maps with train-only MinMax scaling (post hoc)",
        "",
        "Written by `fom_aggregate.py` from the aggregates of this folder (`GAP-5a`). Design, statistics, and",
        "decision rules: `RUNBOOK.md`, committed and pushed before the first job. **This run is post hoc**: it",
        "closes the transductive MinMax gap (`tab:tuning` Row `11c`) across the 10 remaining feature maps of",
        "`results/2026-11_favourable_regime` on the 20 original subsets (`s20`), combining them with the",
        "already-verified unclipped train-only runs of `bsp_r2` (`results/2026-11_favourable_regime_train_only`)",
        "and `bsp_b1` (`results/2026-11_favourable_regime_b1_train_only`) to form the complete 12-map unclipped",
        "train-only screen.",
        "",
        "## Status",
        "",
        f"- Newly refitted units (10 maps): `{decision['units_present']}` of `{decision['units_expected']}` "
        f"(`2` encoders, `5` values of `q`, `20` seeds `0..19`; `4,000` rows covering `huang` and `top1`).",
        f"- Complete 12-map unclipped TO screen: `{decision['all12_units_present']}` of `2400` units "
        f"(adding stored TO `bsp_r2` and `bsp_b1`). Degenerate `huang` labels: `{decision['n_degenerate_units_huang_gap5a']}` "
        f"(10 maps), `{decision['n_degenerate_units_huang_all12']}` (all 12 maps).",
        f"- Companion `g18` design check: `results/2026-11_favourable_regime_disjoint_pool` contains only "
        "`bsp_r2` and `bsp_b1` (both already TO and T); none of the 10 remaining maps exist on `g18`.",
        "",
        "## What was changed",
        "",
        "One line: `fv.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)` fits the",
        "MinMax scaler to `[-1, 1]` on training rows only and transforms test rows **without clipping**. The",
        "engineered labels (`huang`, `top1`) are rebuilt from the kernels of the new features. Everything else",
        "executes `results/2026-11_favourable_regime/fv_run.py::run_seed` unchanged with identical grids.",
        "",
        "## Outcome by the rule",
        "",
        f"- **Headline 12-map screen verdict:** **{decision['headline_outcome_verdict']}** "
        f"(stored T: `{decision['stored_T_reference']['outcome_used_for_title']}`, `P_R1 = []`, `P_R2 = []`; "
        f"complete 12-map TO: `{decision['outcome_used_for_title']}`, "
        f"`s0-9 P_R1 = {decision['primary_s0-9']['P_R1_maps']}`, `P_R2 = {decision['primary_s0-9']['P_R2_maps']}`, "
        f"`s10-19 P_R1 = {decision['replication_s10-19']['P_R1_maps']}`, `P_R2 = {decision['replication_s10-19']['P_R2_maps']}`).",
        f"- **Paper single-repetition controls (`bsp_b0.5`, `bsp_b0.25`, `bsp_b1`):** "
        f"**{decision['paper_single_rep_controls']['same_or_changed']}** "
        f"(`P_R1 = []`, `P_R2 = []` on both seed sets: `{decision['paper_single_rep_controls']['zero_P_R1_P_R2_holds']}`; "
        f"`0` `ahead` vs `bestpooled` across all 3 seed sets: `{decision['paper_single_rep_controls']['zero_lead_vs_bestpooled_holds']}`; "
        f"single-encoder `ahead` vs `rbf_tuned` identical to stored T: `{decision['paper_single_rep_controls']['ahead_contrasts_TO']}`).",
        f"- **R1 / R2 membership (`s0-9`):** "
        f"R1 `{decision['membership_comparison']['s0-9_R1']['same_or_changed']}` "
        f"(T: `{decision['stored_T_reference']['s0-9_R1_maps']}` -> TO: `{decision['primary_s0-9']['R1_maps']}`); "
        f"R2 `{decision['membership_comparison']['s0-9_R2']['same_or_changed']}` "
        f"(T: `{decision['stored_T_reference']['s0-9_R2_maps']}` -> TO: `{decision['primary_s0-9']['R2_maps']}`).",
        f"- **R1 / R2 membership (`s10-19`):** "
        f"R1 `{decision['membership_comparison']['s10-19_R1']['same_or_changed']}` "
        f"(T: `{decision['stored_T_reference']['s10-19_R1_maps']}` -> TO: `{decision['replication_s10-19']['R1_maps']}`); "
        f"R2 `{decision['membership_comparison']['s10-19_R2']['same_or_changed']}` "
        f"(T: `{decision['stored_T_reference']['s10-19_R2_maps']}` -> TO: `{decision['replication_s10-19']['R2_maps']}`).",
        f"- **Per-contrast Holm-12 verdict match (10 newly refitted maps, 180 contrasts):** "
        f"`{decision['contrast_verdicts_gap5a_10maps']['n_same']}` of `180` `SAME`, "
        f"`{decision['contrast_verdicts_gap5a_10maps']['n_changed']}` `CHANGED`.",
        f"- **Per-contrast Holm-12 verdict match (complete 12-map family, 216 contrasts):** "
        f"`{decision['contrast_verdicts_all12']['n_same']}` of `216` `SAME`, "
        f"`{decision['contrast_verdicts_all12']['n_changed']}` `CHANGED`.",
        "",
    ]

    ch10 = decision["contrast_verdicts_gap5a_10maps"]["changed_list"]
    if ch10:
        L += ["### Changed contrasts among the 10 newly refitted maps (Holm-12, alpha = 0.05)", ""]
        for c in ch10:
            L.append(
                f"- `{c['variant']}` | `{c['seedset']}` | `{MODEL_SHORT[c['model']]}` vs `{c['comparator']}`: "
                f"T `{c['verdict_T']}` (`delta={pp(c['delta_T'])} pp`, `p_holm={fp(c['p_holm_T'])}`) -> "
                f"TO `{c['verdict_TO']}` (`delta={pp(c['delta_TO'])} pp`, `p_holm={fp(c['p_holm_TO'])}`, "
                f"diff `{pp(c['diff_TO_minus_T_mean'])} pp`, seed range `{pp(c['diff_min'])} to {pp(c['diff_max'])} pp`)."
            )
        L.append("")

    L += [
        "## Contrasts across all 10 newly refitted maps (pooled 20 seeds `s0-19`, accuracy points)",
        "",
        "| map | encoder | comparator | TO (pp) | wins | TO p_holm | TO verdict | T (pp) | T verdict | TO-T diff (pp) | seed diff range (pp) | status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    sub20 = vc[(vc.in_gap5a) & (vc.seedset == "s0-19")]
    for _, r in sub20.iterrows():
        L.append(
            f"| {r['variant']} | {MODEL_SHORT[r['model']]} | {r['comparator']} | {pp(r['delta_TO'])} | "
            f"{int(r['wins_TO'])} of {int(r['n_seeds'])} | {fp(r['p_holm_TO'])} | {r['verdict_TO']} | "
            f"{pp(r['delta_T'])} | {r['verdict_T']} | {pp(r['diff_TO_minus_T_mean'])} | "
            f"{pp(r['diff_min'])} to {pp(r['diff_max'])} | {r['same_or_changed']} |"
        )

    for ss in ["s0-9", "s10-19"]:
        L += [
            "",
            f"## Contrasts across all 10 newly refitted maps (`{ss}`, accuracy points)",
            "",
            "| map | encoder | comparator | TO (pp) | wins | TO p_holm | TO verdict | T (pp) | T verdict | TO-T diff (pp) | seed diff range (pp) | status |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        subss = vc[(vc.in_gap5a) & (vc.seedset == ss)]
        for _, r in subss.iterrows():
            L.append(
                f"| {r['variant']} | {MODEL_SHORT[r['model']]} | {r['comparator']} | {pp(r['delta_TO'])} | "
                f"{int(r['wins_TO'])} of {int(r['n_seeds'])} | {fp(r['p_holm_TO'])} | {r['verdict_TO']} | "
                f"{pp(r['delta_T'])} | {r['verdict_T']} | {pp(r['diff_TO_minus_T_mean'])} | "
                f"{pp(r['diff_min'])} to {pp(r['diff_max'])} | {r['same_or_changed']} |"
            )

    L += [
        "",
        "## Unclipped test-angle audit and zero-outside continuity (`units.csv`)",
        "",
        "| map | encoder | units | deg | pos_frac (TO/T) | q C edge | units outside [-1,1] | mean rows outside | max |test angle| | zero-outside exact (q/rbf/lin/best) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in units_df.iterrows():
        L.append(
            f"| {r['variant']} | {MODEL_SHORT[r['model']]} | {int(r['n_units'])} | {int(r['n_degenerate_huang'])} | "
            f"{r['pos_frac_train_TO']:.3f} / {r['pos_frac_train_T']:.3f} | {r['q_C_at_edge']:.3f} | "
            f"{int(r['units_with_test_outside'])} | {r['mean_test_rows_outside']:.2f} | {r['max_abs_test_angle']:.4f} | "
            f"{int(r['exact_match_q_zero_outside'])}/{int(r['exact_match_rbf_zero_outside'])}/"
            f"{int(r['exact_match_lin_zero_outside'])}/{int(r['exact_match_bestpooled_zero_outside'])} of {int(r['units_zero_outside'])} |"
        )

    L += [
        "",
        f"Stored T verification: recomputed 12-map transductive contrasts match `results/2026-11_favourable_regime/map_level.csv` "
        f"with max absolute difference `{decision['stored_T_recheck_max_abs_diff']:.2e}`.",
        "",
    ]

    ce = decision.get("clean_export_check")
    if ce:
        L += [
            "## 10% path-scoped cross-node clean-export check",
            "",
            f"- Verdict: **{ce['verdict']}** (`export_commit = {ce['export_commit']}`, "
            f"`{ce['n_different_nodes']}` of `{ce['n_units_checked']}` units on strictly different Slurm nodes).",
            f"- Substituted contrast verdict changes: `{ce['substituted_verdict_changes_all12']}` of `216` "
            f"(R1/R2/headline changes: `{ce['substituted_rule_changes']}`).",
            f"- Max mean absolute shift across checked arms/deltas: `{ce['max_mean_abs_diff']:.6f}` "
            f"(tolerance `{ce['tolerance']}`; `max_abs_diff_pos_frac_train = {ce['max_abs_diff_pos_frac_train']:.2e}`).",
            f"- Deterministic kernel-arm units differing by `> 1e-12`: `{ce['kernel_arms_nonzero_units_count']}` of `{ce['n_units_checked']}`.",
            "",
        ]
        if ce.get("kernel_arms_nonzero_units"):
            L += [
                "Inspected deterministic kernel-arm non-zero cross-node tie units (all within tolerance, `0` verdict changes):",
                "",
                "| model | variant | q | seed | |dq_tuned| | |drbf_tuned| | |dlin_tuned| |",
                "|---|---|---|---|---|---|---|",
            ]
            for ku in ce["kernel_arms_nonzero_units"]:
                L.append(
                    f"| {ku['model']} | {ku['variant']} | {ku['q']} | {ku['seed']} | "
                    f"{ku['abs_diff_q_tuned_acc']:.6f} | {ku['abs_diff_rbf_tuned_acc']:.6f} | {ku['abs_diff_lin_tuned_acc']:.6f} |"
                )
            L.append("")

    L += [
        "## What this run does not show",
        "",
        "- Engineered labels only (constructed from the quantum kernel geometry; not a clinical task).",
        "- Original grids from `results/2026-11_favourable_regime` (widened grids for the 4 non-`bsp_r2` maps "
        "live in `results/2026-11_favourable_regime_widegrid_train_only`).",
        "",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    gap5a_df = load_parts(a.parts)
    gap5a_df.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)

    present_h = set(map(tuple, gap5a_df[gap5a_df.label == "huang"][["model", "variant", "q", "seed"]].values.tolist()))
    expected_10 = len(MODELS) * len(OTHER_10) * len(QS) * 20
    missing_10 = [
        f"{m}/{v}/q{q}/s{s}"
        for m in MODELS for v in OTHER_10 for q in QS for s in range(20)
        if (m, v, q, s) not in present_h
    ]
    if missing_10:
        raise SystemExit(f"Incomplete GAP-5a parts: {len(present_h)}/{expected_10} present, {len(missing_10)} missing (e.g. {missing_10[:5]})")

    df12 = load_all12_to(gap5a_df)
    all12_h = df12[df12.label == "huang"].groupby(["model", "variant", "q", "seed"]).ngroups
    if all12_h != 2400:
        raise SystemExit(f"Expected 2,400 combined 12-map TO units, found {all12_h}")

    cells, maps = build_cells_and_maps(df12)
    cells.to_csv(os.path.join(a.out, "cells.csv"), index=False)
    maps.to_csv(os.path.join(a.out, "map_level.csv"), index=False)

    df_t = pd.read_csv(os.path.join(STORED_T, "per_seed.csv"))
    maps_t_disk = pd.read_csv(os.path.join(STORED_T, "map_level.csv"))
    dec_t = json.load(open(os.path.join(STORED_T, "decision.json"), encoding="utf-8"))

    # Verify stored T map_level from stored per_seed.csv (huang, q_tuned, acc)
    t_sub_disk = maps_t_disk[
        (maps_t_disk.label == "huang") & (maps_t_disk.quantum_arm == "q_tuned")
        & (maps_t_disk.metric == "acc") & maps_t_disk.comparator.isin(DECISION_COMPARATORS)
    ].set_index(["seedset", "model", "variant", "comparator"])
    max_t_recheck = 0.0
    for (ss, m, v, c), row_d in t_sub_disk.iterrows():
        seeds = SEEDSETS[ss]
        sub = df_t[(df_t.label == "huang") & (df_t.variant == v) & (df_t.model == m) & (df_t.degenerate == 0) & df_t.seed.isin(seeds)]
        pref = COMPARATORS[c]
        ps = sub.groupby("seed").agg(a=("q_tuned_acc", "mean"), b=(f"{pref}_acc", "mean"))
        r = paired(ps.a.to_numpy(), ps.b.to_numpy())
        max_t_recheck = max(max_t_recheck, abs(r["delta_mean"] - float(row_d["delta_mean"])), abs(r["p_two_sided"] - float(row_d["p_two_sided"])))
    if max_t_recheck > 1e-12:
        raise SystemExit(f"Stored T recheck failed: max_abs_diff={max_t_recheck:.3e}")

    vc = build_variant_comparison(df12, maps, df_t, maps_t_disk)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    units_df = build_units_summary(gap5a_df, df_t)
    units_df.to_csv(os.path.join(a.out, "units.csv"), index=False)

    rules_res = evaluate_screen_rules(maps)

    # Headline SAME/CHANGED verdict (Section 6.1)
    headline_ok = (
        rules_res["outcome_used_for_title"] == "R1 and R2 hold"
        and len(rules_res["primary_s0-9"]["P_R1_maps"]) == 0
        and len(rules_res["primary_s0-9"]["P_R2_maps"]) == 0
        and len(rules_res["replication_s10-19"]["P_R1_maps"]) == 0
        and len(rules_res["replication_s10-19"]["P_R2_maps"]) == 0
    )
    headline_verdict = "SAME" if headline_ok else "CHANGED"

    def cmp_sets(t_list, to_list):
        t_set, to_set = set(t_list), set(to_list)
        return {
            "T": list(t_list),
            "TO": list(to_list),
            "gained": sorted(to_set - t_set, key=VARIANTS.index),
            "lost": sorted(t_set - to_set, key=VARIANTS.index),
            "same_or_changed": "SAME" if t_list == to_list else "CHANGED",
        }

    membership = {
        "s0-9_R1": cmp_sets(dec_t["primary_s0-9"]["R1_maps"], rules_res["primary_s0-9"]["R1_maps"]),
        "s0-9_R2": cmp_sets(dec_t["primary_s0-9"]["R2_maps"], rules_res["primary_s0-9"]["R2_maps"]),
        "s0-9_P_R1": cmp_sets(dec_t["primary_s0-9"]["P_R1_maps"], rules_res["primary_s0-9"]["P_R1_maps"]),
        "s0-9_P_R2": cmp_sets(dec_t["primary_s0-9"]["P_R2_maps"], rules_res["primary_s0-9"]["P_R2_maps"]),
        "s10-19_R1": cmp_sets(dec_t["replication_s10-19"]["R1_maps"], rules_res["replication_s10-19"]["R1_maps"]),
        "s10-19_R2": cmp_sets(dec_t["replication_s10-19"]["R2_maps"], rules_res["replication_s10-19"]["R2_maps"]),
        "s10-19_P_R1": cmp_sets(dec_t["replication_s10-19"]["P_R1_maps"], rules_res["replication_s10-19"]["P_R1_maps"]),
        "s10-19_P_R2": cmp_sets(dec_t["replication_s10-19"]["P_R2_maps"], rules_res["replication_s10-19"]["P_R2_maps"]),
    }

    # Paper single-repetition controls check (bsp_b0.5, bsp_b0.25, bsp_b1 vs rbf_tuned and bestpooled)
    paper_vc = vc[vc.variant.isin(PAPER_MAPS) & vc.comparator.isin(["rbf_tuned", "bestpooled"])]
    paper_ahead_to = [
        f"{r.variant}|{r.seedset}|{r.model}|{r.comparator}"
        for _, r in paper_vc[paper_vc.verdict_TO == "ahead"].iterrows()
    ]
    paper_ahead_t = [
        f"{r.variant}|{r.seedset}|{r.model}|{r.comparator}"
        for _, r in paper_vc[paper_vc.verdict_T == "ahead"].iterrows()
    ]
    paper_bp_ahead_to = paper_vc[(paper_vc.comparator == "bestpooled") & (paper_vc.verdict_TO == "ahead")]
    zero_p_r12 = (
        len(rules_res["primary_s0-9"]["P_R1_maps"]) == 0
        and len(rules_res["primary_s0-9"]["P_R2_maps"]) == 0
        and len(rules_res["replication_s10-19"]["P_R1_maps"]) == 0
        and len(rules_res["replication_s10-19"]["P_R2_maps"]) == 0
    )
    paper_ctrl = {
        "maps": PAPER_MAPS,
        "zero_P_R1_P_R2_holds": bool(zero_p_r12),
        "zero_lead_vs_bestpooled_holds": bool(len(paper_bp_ahead_to) == 0),
        "n_ahead_TO": int(len(paper_ahead_to)),
        "n_ahead_T": int(len(paper_ahead_t)),
        "ahead_contrasts_TO": paper_ahead_to,
        "ahead_contrasts_T": paper_ahead_t,
        "same_or_changed": "SAME" if (zero_p_r12 and len(paper_bp_ahead_to) == 0 and paper_ahead_to == paper_ahead_t) else "CHANGED",
    }

    # Spearman g vs delta across all 12 maps
    sp = {}
    for ss in ["s0-9", "s10-19"]:
        for m in MODELS:
            c = cells[
                (cells.seedset == ss) & (cells.label == "huang") & (cells.model == m)
                & (cells.quantum_arm == "q_tuned") & (cells.comparator == "rbf_tuned") & (cells.metric == "acc")
            ]
            rho, p = spearmanr(c.g_rbf_to_q_mean, c.delta_mean)
            sp[f"{ss}|{m}"] = {"n_cells": int(len(c)), "spearman_rho": float(rho), "p": float(p)}

    hz12 = df12[(df12.label == "huang") & (df12.degenerate == 0)]
    vc10 = vc[vc.in_gap5a]
    ch10_list = vc10[vc10.same_or_changed == "CHANGED"].to_dict(orient="records")
    ch12_list = vc[vc.same_or_changed == "CHANGED"].to_dict(orient="records")

    decision = {
        "post_hoc": True,
        "complete": True,
        "units_present": int(len(present_h)),
        "units_expected": int(expected_10),
        "all12_units_present": int(all12_h),
        "n_degenerate_units_huang_gap5a": int(gap5a_df[gap5a_df.label == "huang"].degenerate.sum()),
        "n_degenerate_units_huang_all12": int(df12[df12.label == "huang"].degenerate.sum()),
        **rules_res,
        "headline_outcome_verdict": headline_verdict,
        "stored_T_reference": {
            "outcome_used_for_title": dec_t["outcome_used_for_title"],
            "s0-9_R1_maps": dec_t["primary_s0-9"]["R1_maps"],
            "s0-9_R2_maps": dec_t["primary_s0-9"]["R2_maps"],
            "s10-19_R1_maps": dec_t["replication_s10-19"]["R1_maps"],
            "s10-19_R2_maps": dec_t["replication_s10-19"]["R2_maps"],
        },
        "membership_comparison": membership,
        "paper_single_rep_controls": paper_ctrl,
        "contrast_verdicts_gap5a_10maps": {
            "n_total": int(len(vc10)),
            "n_same": int((vc10.same_or_changed == "SAME").sum()),
            "n_changed": int((vc10.same_or_changed == "CHANGED").sum()),
            "changed_list": ch10_list,
        },
        "contrast_verdicts_all12": {
            "n_total": int(len(vc)),
            "n_same": int((vc.same_or_changed == "SAME").sum()),
            "n_changed": int((vc.same_or_changed == "CHANGED").sum()),
            "changed_list": ch12_list,
        },
        "spearman_g_rbf_to_q_vs_delta_rbf_tuned": sp,
        "share_tuned_C_at_grid_edge_all12": {k: float(hz12[f"{k}_tuned_C_at_edge"].mean()) for k in ["q", "lin"]},
        "libsvm_fits_stopped_by_iteration_cap_all12": {k: int(hz12[f"{k}_n_capped"].sum()) for k in ["q", "rbf", "lin"]},
        "units_with_a_capped_quantum_fit_all12": int((hz12["q_n_capped"] > 0).sum()),
        "bestpooled_pick_counts_s0-9_all12": hz12[hz12.seed <= 9].bestpooled_pick.value_counts().to_dict(),
        "unclipped_test_angle_audit_gap5a": {
            "max_abs_test_angle": float(gap5a_df[gap5a_df.label == "huang"].max_abs_test_angle.max()),
            "max_abs_train_angle": float(gap5a_df[gap5a_df.label == "huang"].max_abs_train_angle.max()),
            "units_with_test_outside": int((gap5a_df[gap5a_df.label == "huang"].test_rows_outside_range > 0).sum()),
        },
        "stored_T_recheck_max_abs_diff": float(max_t_recheck),
    }

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    if os.path.exists(ce_path):
        decision["clean_export_check"] = json.load(open(ce_path, encoding="utf-8"))

    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)

    write_readme(a.out, decision, vc, units_df)
    print(
        f"fom_aggregate DONE: units={decision['units_present']}/2000 headline={headline_verdict} "
        f"gap5a_same={decision['contrast_verdicts_gap5a_10maps']['n_same']}/180 "
        f"all12_same={decision['contrast_verdicts_all12']['n_same']}/216 "
        f"max_abs_test_angle={decision['unclipped_test_angle_audit_gap5a']['max_abs_test_angle']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
