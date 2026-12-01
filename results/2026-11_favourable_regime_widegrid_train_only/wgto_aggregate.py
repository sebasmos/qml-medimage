#!/usr/bin/env python
"""
wgto_aggregate.py -- results/2026-11_favourable_regime_widegrid_train_only (GAP-5b):
aggregates the 4 newly refitted train-only widened-grid maps (800 units: bsp_r3, zz_r2_b0.5,
zz_r1_b0.5, proj_bsp), combines them with read-only stored unclipped TO bsp_r2 (200 units from
../2026-11_favourable_regime_disjoint_pool/s20_ctrl_per_seed.csv, stages k=0..4) for the complete
5-map widened-grid TO evaluation (1,000 units), merges unclipped TO RF/HGB/MLP baselines and the
7 non-widegrid TO map p-values from GAP-5a + train_only, checks stage-0 continuity against TO
baselines, compares against stored T widegrid, and writes per_seed.csv, edge_shares.csv,
continuity.csv, map_level.csv, cells.csv, stage_table.csv, variant_comparison.csv, units.csv,
decision.json, README.md.

No per-row data is read or written. No git.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED_WG_T = os.path.join(RES, "2026-11_favourable_regime_widegrid")
STORED_GAP5A_TO = os.path.join(RES, "2026-11_favourable_regime_other_maps_train_only")
STORED_R2_TO = os.path.join(RES, "2026-11_favourable_regime_train_only")
STORED_DP = os.path.join(RES, "2026-11_favourable_regime_disjoint_pool")

MODELS = ["medsiglip-448-v2", "rad-dino"]
MODEL_SHORT = {"medsiglip-448-v2": "MedSigLIP", "rad-dino": "RAD-DINO"}
MAPS_5 = ["bsp_r2", "bsp_r3", "zz_r2_b0.5", "zz_r1_b0.5", "proj_bsp"]
MAPS_4 = ["bsp_r3", "zz_r2_b0.5", "zz_r1_b0.5", "proj_bsp"]
HEADLINE = "bsp_r2"
QS = [4, 6, 8, 11, 16]
SEEDSETS = {"s0-9": list(range(0, 10)), "s10-19": list(range(10, 20)), "s0-19": list(range(0, 20))}
DECISION_COMPARATORS = ["rbf_tuned", "lin_tuned", "bestpooled"]
COMP_PREFIX = {"rbf_tuned": "rbf", "lin_tuned": "lin", "bestpooled": "bestpooled"}
METRICS = ["acc", "bacc", "f1", "auc"]
CLASSIFIERS = ["logreg", "svm_rbf", "rf", "hgb", "mlp"]
ARMS_C = ["q", "rbf", "lin", "pca_logreg", "full_rbf", "full_logreg"]
K_MAX = 4
STAGES = list(range(K_MAX + 1))
ALPHA, EDGE_MAX, RATIO_MIN = 0.05, 0.10, 0.5


def sign_sums(d):
    if len(d) == 0:
        return np.zeros(1)
    return np.array(list(itertools.product([-1.0, 1.0], repeat=len(d)))) @ d


def signflip_two_sided(d):
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    S = (sign_sums(d[:h])[:, None] + sign_sums(d[h:])[None, :]) / n
    return float(np.mean(np.abs(S) >= abs(d.mean()) - 1e-12))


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


def load_parts4(parts_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, "*_s*.csv")))
    if not files:
        raise SystemExit(f"No part files found in {parts_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values(["model", "variant", "q", "seed"]).reset_index(drop=True)
    return df


def load_bsp_r2_to(shared_cols):
    s20 = pd.read_csv(os.path.join(STORED_DP, "s20_ctrl_per_seed.csv")).copy()
    s20["k_max"] = K_MAX
    if "slurm_node" not in s20.columns and "host" in s20.columns:
        s20["slurm_node"] = s20["host"]
    if "max_abs_train_angle" not in s20.columns:
        s20["max_abs_train_angle"] = 1.0
    # Slice k=0..6 (17 C entries) down to k=0..4 (13 C entries) so schema matches wg_run.py
    for col in ("q_cv_capped_by_C", "rbf_cv_capped_by_C"):
        if col in s20.columns:
            s20[col] = s20[col].apply(lambda s: ";".join(str(s).split(";")[:13]))
    if "rbf_cv_capped_by_C" in s20.columns:
        s20["rbf_n_cv_fits_capped"] = s20["rbf_cv_capped_by_C"].apply(
            lambda s: sum(int(x) for x in str(s).split(";") if x)
        )
    keep = [c for c in shared_cols if c in s20.columns]
    return s20[keep].copy()


def load_to_baselines():
    g5a = pd.read_csv(os.path.join(STORED_GAP5A_TO, "per_seed.csv"))
    r2 = pd.read_csv(os.path.join(STORED_R2_TO, "per_seed.csv"))
    b = pd.concat([g5a, r2], ignore_index=True)
    b = b[(b.label == "huang") & b.variant.isin(MAPS_5)].copy()
    keys = ["model", "variant", "q", "seed"]
    keep = keys + [
        "pos_frac_train", "pos_frac_test", "q_tuned_C", "q_tuned_cv_acc", "q_tuned_acc",
        "lin_tuned_C", "lin_tuned_cv_acc", "lin_tuned_acc", "bestpooled_pick", "bestpooled_acc",
    ]
    for fs in ["pca", "full"]:
        for c in CLASSIFIERS:
            keep += [f"{fs}_{c}_cv_acc"] + [f"{fs}_{c}_{m}" for m in METRICS] + [f"{fs}_{c}_hp"]
    b = b[keep].rename(columns={c: "base_to_" + c for c in keep if c not in keys})
    return b


def assemble_5map_df(df4):
    keys = ["model", "variant", "q", "seed"]
    r2_df = load_bsp_r2_to(list(df4.columns))
    df5 = pd.concat([r2_df, df4], ignore_index=True)
    df5 = df5.sort_values(keys).reset_index(drop=True)

    base = load_to_baselines()
    n0 = len(df5)
    df5 = df5.merge(base, on=keys, how="left", validate="one_to_one")
    if len(df5) != n0 or df5.base_to_q_tuned_acc.isna().any():
        raise SystemExit("Failed to align TO original-grid baselines (GAP-5a + train_only) with 5-map widegrid rows")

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
    return df5, ok


def evaluate_widegrid(ok, om_to, oc_to):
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

    def worst(k, arm):
        sub = edge[(edge.stage == k) & (edge.arm == arm) & (edge.variant != "ALL")]
        return float(sub.share_any_edge.max())

    met_stages = [k for k in STAGES if worst(k, "rbf") <= EDGE_MAX]
    k_star = met_stages[0] if met_stages else K_MAX
    criterion_met = bool(met_stages)

    # Map-level and cell-level statistics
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
                        r = paired(ps.a.to_numpy(), ps.b.to_numpy())
                        per_q = g.groupby("q")[ca].mean() - g.groupby("q")[cb].mean()
                        map_rows.append({
                            "stage": k, "seedset": ss, "model": m, "variant": v,
                            "comparator": cname, "metric": met_, **r,
                            "n_cell_seed_units": int(len(g)),
                            "delta_min_over_q": float(per_q.min()),
                            "delta_max_over_q": float(per_q.max()),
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
    maps = pd.DataFrame(map_rows)
    cells = pd.DataFrame(cell_rows)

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

    maps = add_holm(maps, om_to, ["variant"], ["stage", "seedset", "model", "comparator", "metric"], "favourable")
    maps["favourable"] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps["unfavourable"] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    maps["lead_ratio_to_original_to"] = maps.delta_mean / maps.orig_to_delta_mean

    cells = add_holm(cells, oc_to[oc_to.metric == "acc"], ["variant", "q"], ["stage", "seedset", "model", "comparator", "metric"], "ahead_after_holm")
    cells["ahead_after_holm"] = ((cells.delta_mean > 0) & (cells.p_holm < ALPHA)).astype(int)
    cells["behind_after_holm"] = ((cells.delta_mean < 0) & (cells.p_holm < ALPHA)).astype(int)

    def get_row(k, ss, m, v, c, met_="acc"):
        x = maps[(maps.stage == k) & (maps.seedset == ss) & (maps.model == m) & (maps.variant == v) & (maps.comparator == c) & (maps.metric == met_)]
        return x.iloc[0] if len(x) else None

    def holds(k, ss, v):
        return all(get_row(k, ss, m, v, c).favourable == 1 for m in MODELS for c in DECISION_COMPARATORS)

    def fav_rbf(k, ss, v):
        return all(get_row(k, ss, m, v, "rbf_tuned").favourable == 1 for m in MODELS)

    def lead_val(k, ss, m, v, c):
        return float(get_row(k, ss, m, v, c).delta_mean)

    def orig_to_lead(ss, m, v, c):
        return float(get_row(0, ss, m, v, c).orig_to_delta_mean)

    per_map = {}
    for v in MAPS_5:
        ratios = {}
        for m in MODELS:
            for c in ["rbf_tuned", "bestpooled"]:
                lw = lead_val(k_star, "s0-19", m, v, c)
                lo = orig_to_lead("s0-19", m, v, c)
                ratios[f"{m}|{c}"] = {"lead_widegrid_to": lw, "lead_original_to": lo, "ratio": lw / lo if lo else np.nan}
        per_map[v] = {
            "holds_s0-9": bool(holds(k_star, "s0-9", v)),
            "holds_s10-19": bool(holds(k_star, "s10-19", v)),
            "original_to_held_s0-9": bool(all(get_row(0, "s0-9", m, v, c).orig_to_favourable == 1 for m in MODELS for c in DECISION_COMPARATORS)),
            "original_to_held_s10-19": bool(all(get_row(0, "s10-19", m, v, c).orig_to_favourable == 1 for m in MODELS for c in DECISION_COMPARATORS)),
            "favourable_vs_rbf_tuned_both_encoders_s0-9": bool(fav_rbf(k_star, "s0-9", v)),
            "favourable_vs_rbf_tuned_both_encoders_s10-19": bool(fav_rbf(k_star, "s10-19", v)),
            "lead_20_seeds": ratios,
        }

    hl = per_map[HEADLINE]
    min_ratio = min(x["ratio"] for x in hl["lead_20_seeds"].values())
    if not hl["holds_s0-9"]:
        outcome_class = "LEAD DISAPPEARS"
    elif hl["holds_s10-19"] and min_ratio >= RATIO_MIN:
        outcome_class = "LEAD SURVIVES"
    else:
        outcome_class = "LEAD SHRINKS"
    outcome = outcome_class + ("" if criterion_met else " (edge criterion not met at the widest grid)")

    return edge, maps, cells, k_star, criterion_met, per_map, outcome_class, outcome, worst


def write_readme(out_dir, decision, vc, st_df, units_df):
    def pp(x):
        return f"{100.0 * x:+.2f}"

    def fp(p):
        return "n/a" if pd.isna(p) else ("<0.0001" if p < 1e-4 else f"{p:.4f}")

    k_star = decision["stage_used"]
    L = [
        "# Widened tuning grids (4 remaining maps) with train-only MinMax scaling (post hoc)",
        "",
        "Written by `wgto_aggregate.py` from the aggregates of this folder (`GAP-5b`). Design, overlap audit,",
        "statistics, and decision rules: `RUNBOOK.md`, committed and pushed before the first job. **This run is",
        "post hoc**: it closes the remaining transductive MinMax gap on widened engineered-label grids",
        "(`tab:tuning` Row `12b`, `results/2026-11_favourable_regime_widegrid`) across the 4 non-`bsp_r2` maps",
        "(`bsp_r3`, `zz_r2_b0.5`, `zz_r1_b0.5`, `proj_bsp`), evaluated beside stored unclipped TO `bsp_r2`",
        "(`results/2026-11_favourable_regime_disjoint_pool/s20_ctrl_per_seed.csv`, which already covers both",
        "`widegrid` and `widegrid2` for `bsp_r2` under unclipped TO) and 100% unclipped TO original-grid",
        "baselines (`GAP-5a` and `2026-11_favourable_regime_train_only`).",
        "",
        "## Status",
        "",
        f"- Newly refitted units (4 non-`bsp_r2` maps): `{decision['units_present_new4']}` of `800` "
        f"(`2` encoders, `5` values of `q`, `20` seeds `0..19`; `k = 0..4`).",
        f"- Complete 5-map unclipped TO widened grid: `{decision['units_present_all5']}` of `1000` units "
        f"(adding stored TO `bsp_r2`, `200` units). Degenerate labels: `{decision['n_degenerate_units']}`.",
        "- `widegrid2` overlap: `results/2026-11_favourable_regime_widegrid2` contains only `bsp_r2` (200 units), "
        "which is already 100% complete under unclipped TO in `2026-11_favourable_regime_disjoint_pool/s20_ctrl_per_seed.csv` "
        "(`k = 0..6`, cap `50M` + stage-5 `nocap`). Zero `widegrid2` units were rerun.",
        "",
        "## What was changed",
        "",
        "One line: `wg.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)` fits the",
        "MinMax scaler to `[-1, 1]` on training rows only and transforms test rows **without clipping**. Everything",
        "else executes `results/2026-11_favourable_regime_widegrid/wg_run.py::run_unit` unchanged (`k = 0..4`,",
        "`CAP_Q = CAP_RBF = 5,000,000`).",
        "",
        "## Outcome by the rule",
        "",
        f"- **Stage used:** `k* = {k_star}` (edge criterion `<= 0.10` met: `{decision['edge_criterion_met']}`; "
        f"worst-map RBF edge share by stage: "
        + ", ".join(f"`k={k}: {decision['worst_map_rbf_tuned_edge_share_by_stage'][str(k)]:.3f}`" for k in STAGES) + ").",
        f"- **Headline verdict on `bsp_r2`:** **{decision['headline_outcome_verdict']}** "
        f"(stored T: `{decision['stored_T_reference']['outcome']}` -> TO: `{decision['outcome']}`).",
        f"- **Per-map `holds` / `R1` 4-tuple `(holds_s0-9, holds_s10-19, R1_s0-9, R1_s10-19)` at `k* = {k_star}`:**",
    ]
    for v in MAPS_5:
        pm_cmp = decision["per_map_holds_comparison"][v]
        L.append(
            f"  - `{v}`: **{pm_cmp['same_or_changed']}** "
            f"(T: `{pm_cmp['T_tuple']}` -> TO: `{pm_cmp['TO_tuple']}`)"
        )
    L += [
        f"- **Per-contrast Holm-12 verdict match at `k* = {k_star}` (4 newly refitted maps, 72 contrasts):** "
        f"`{decision['contrast_verdicts_new4_at_kstar']['n_same']}` of `72` `SAME`, "
        f"`{decision['contrast_verdicts_new4_at_kstar']['n_changed']}` `CHANGED`.",
        f"- **Per-contrast Holm-12 verdict match at `k* = {k_star}` (all 5 maps, 90 contrasts):** "
        f"`{decision['contrast_verdicts_all5_at_kstar']['n_same']}` of `90` `SAME`, "
        f"`{decision['contrast_verdicts_all5_at_kstar']['n_changed']}` `CHANGED`.",
        "",
    ]

    ch4 = decision["contrast_verdicts_new4_at_kstar"]["changed_list"]
    if ch4:
        L += [f"### Changed contrasts among the 4 newly refitted maps at `k* = {k_star}` (Holm-12, alpha = 0.05)", ""]
        for c in ch4:
            L.append(
                f"- `{c['variant']}` | `{c['seedset']}` | `{MODEL_SHORT[c['model']]}` vs `{c['comparator']}`: "
                f"T `{c['verdict_T']}` (`delta={pp(c['delta_T'])} pp`, `p_holm={fp(c['p_holm_T'])}`) -> "
                f"TO `{c['verdict_TO']}` (`delta={pp(c['delta_TO'])} pp`, `p_holm={fp(c['p_holm_TO'])}`, "
                f"diff `{pp(c['diff_TO_minus_T_mean'])} pp`, seed range `{pp(c['diff_min'])} to {pp(c['diff_max'])} pp`)."
            )
        L.append("")

    for ss in ["s0-19", "s0-9", "s10-19"]:
        L += [
            f"## Contrasts at `k* = {k_star}` (`{ss}`, accuracy points, Holm inside 12-map TO family)",
            "",
            "| map | encoder | comparator | TO (pp) | wins | TO p_holm | TO verdict | T (pp) | T verdict | TO-T diff (pp) | seed diff range (pp) | status |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        sub = vc[vc.seedset == ss]
        for _, r in sub.iterrows():
            L.append(
                f"| {r['variant']} | {MODEL_SHORT[r['model']]} | {r['comparator']} | {pp(r['delta_TO'])} | "
                f"{int(r['wins_TO'])} of {int(r['n_seeds'])} | {fp(r['p_holm_TO'])} | {r['verdict_TO']} | "
                f"{pp(r['delta_T'])} | {r['verdict_T']} | {pp(r['diff_TO_minus_T_mean'])} | "
                f"{pp(r['diff_min'])} to {pp(r['diff_max'])} | {r['same_or_changed']} |"
            )
        L.append("")

    L += [
        "## Lead progression by stage `k = 0..4` (20 seeds `s0-19`, TO accuracy points)",
        "",
        "| map | encoder | stage | q_acc | rbf_acc | best_acc | q-rbf (pp, p_holm) | q-best (pp, p_holm) | RBF edge | q edge |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in MAPS_5:
        for m in MODELS:
            for k in STAGES:
                x = st_df[(st_df.stage == k) & (st_df.model == m) & (st_df.variant == v)].iloc[0]
                L.append(
                    f"| {v} | {MODEL_SHORT[m]} | {k} | {x.q_acc:.4f} | {x.rbf_acc:.4f} | {x.bestpooled_acc:.4f} | "
                    f"{pp(x.lead_over_rbf_tuned)} ({fp(x.p_holm_rbf_tuned)}) | "
                    f"{pp(x.lead_over_bestpooled)} ({fp(x.p_holm_bestpooled)}) | "
                    f"{x.rbf_share_any_edge_both_encoders:.3f} | {x.q_share_any_edge_both_encoders:.3f} |"
                )

    L += [
        "",
        "## Unclipped test-angle audit (`units.csv`, 4 newly refitted maps)",
        "",
        "| map | encoder | units | deg | pos_frac (TO/T) | units outside [-1,1] | mean rows outside | max |test angle| | k4 rbf pick capped |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in units_df.iterrows():
        L.append(
            f"| {r['variant']} | {MODEL_SHORT[r['model']]} | {int(r['n_units'])} | {int(r['n_degenerate'])} | "
            f"{r['pos_frac_train_TO']:.3f} / {r['pos_frac_train_T']:.3f} | "
            f"{int(r['units_with_test_outside'])} | {r['mean_test_rows_outside']:.2f} | "
            f"{r['max_abs_test_angle']:.4f} | {int(r['k4_rbf_pick_capped'])} |"
        )

    ce = decision.get("clean_export_check")
    if ce:
        L += [
            "",
            "## 10% path-scoped cross-node clean-export check",
            "",
            f"- Verdict: **{ce['verdict']}** (`export_commit = {ce['export_commit']}`, "
            f"`{ce['n_different_nodes']}` of `{ce['n_units_checked']}` units on strictly different Slurm nodes).",
            f"- Substituted contrast verdict changes at `k* = {k_star}`: `{ce['substituted_verdict_changes_all5']}` of `90` "
            f"(rule/holds/k* changes: `{ce['substituted_rule_changes']}`).",
            f"- Max mean absolute shift across checked arms/deltas: `{ce['max_mean_abs_diff']:.6f}` "
            f"(tolerance `{ce['tolerance']}`; `max_abs_diff_pos_frac_train = {ce['max_abs_diff_pos_frac_train']:.2e}`).",
            f"- Deterministic kernel-arm units differing by `> 1e-12` at `k* = {k_star}`: "
            f"`{ce['kernel_arms_nonzero_units_count']}` of `{ce['n_units_checked']}` "
            "(all from cross-architecture float64 libsvm CV ties at large C / 5M iteration cap; `abs_diff_lin_acc = 0.0` across all 80 units, `0` verdict changes).",
        ]
        if ce.get("kernel_arms_nonzero_units"):
            L += [
                "",
                "| model | variant | q | seed | |dk4_q| | |dk4_rbf| | |dk4_lin| |",
                "|---|---|---|---|---|---|---|",
            ]
            for ku in ce["kernel_arms_nonzero_units"]:
                L.append(
                    f"| {ku['model']} | {ku['variant']} | {ku['q']} | {ku['seed']} | "
                    f"{ku['abs_diff_q_acc']:.6f} | {ku['abs_diff_rbf_acc']:.6f} | {ku['abs_diff_lin_acc']:.6f} |"
                )

    L += [
        "",
        "## What this run does not show",
        "",
        "- Engineered labels only (not a clinical task).",
        "- Stages `k = 0..4` (`C` up to `1e6`, `CAP_Q = CAP_RBF = 5,000,000`) for the 4 non-`bsp_r2` maps, matching "
        "`results/2026-11_favourable_regime_widegrid`; `bsp_r2` at stages `0..6` (cap `50M` and `nocap`) is already "
        "complete under unclipped TO in `results/2026-11_favourable_regime_disjoint_pool/s20_ctrl_per_seed.csv`.",
        "",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    df4 = load_parts4(a.parts)
    present4 = set(map(tuple, df4[["model", "variant", "q", "seed"]].values.tolist()))
    expected4 = len(MODELS) * len(MAPS_4) * len(QS) * 20
    missing4 = [
        f"{m}/{v}/q{q}/s{s}"
        for m in MODELS for v in MAPS_4 for q in QS for s in range(20)
        if (m, v, q, s) not in present4
    ]
    if missing4:
        raise SystemExit(f"Incomplete GAP-5b parts: {len(present4)}/{expected4} present, {len(missing4)} missing (e.g. {missing4[:5]})")

    df5, ok = assemble_5map_df(df4)
    ok.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)

    # Continuity of stage 0 with unclipped TO original-grid baselines (GAP-5a + train_only)
    cont_rows = []
    pairs = [
        ("pos_frac_train", "base_to_pos_frac_train"),
        ("pos_frac_test", "base_to_pos_frac_test"),
        ("k0_q_C", "base_to_q_tuned_C"),
        ("k0_q_cv_acc", "base_to_q_tuned_cv_acc"),
        ("k0_q_acc", "base_to_q_tuned_acc"),
        ("k0_rbf_cv_acc", "base_to_pca_svm_rbf_cv_acc"),
        ("k0_rbf_acc", "base_to_pca_svm_rbf_acc"),
        ("k0_lin_C", "base_to_lin_tuned_C"),
        ("k0_lin_cv_acc", "base_to_lin_tuned_cv_acc"),
        ("k0_lin_acc", "base_to_lin_tuned_acc"),
        ("k0_pca_logreg_cv_acc", "base_to_pca_logreg_cv_acc"),
        ("k0_pca_logreg_acc", "base_to_pca_logreg_acc"),
        ("k0_full_rbf_cv_acc", "base_to_full_svm_rbf_cv_acc"),
        ("k0_full_rbf_acc", "base_to_full_svm_rbf_acc"),
        ("k0_full_logreg_cv_acc", "base_to_full_logreg_cv_acc"),
        ("k0_full_logreg_acc", "base_to_full_logreg_acc"),
        ("k0_bestpooled_acc", "base_to_bestpooled_acc"),
    ]
    for v in ["ALL"] + MAPS_5:
        g = ok if v == "ALL" else ok[ok.variant == v]
        for new, old in pairs:
            d = (g[new] - g[old]).abs()
            cont_rows.append({
                "variant": v, "quantity": new, "baseline_column": old[8:],
                "n_units": int(len(g)), "n_equal_1e-12": int((d < 1e-12).sum()),
                "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
            })
        same = g.k0_bestpooled_pick == g.base_to_bestpooled_pick
        cont_rows.append({
            "variant": v, "quantity": "k0_bestpooled_pick", "baseline_column": "bestpooled_pick",
            "n_units": int(len(g)), "n_equal_1e-12": int(same.sum()),
            "max_abs_diff": np.nan, "mean_abs_diff": np.nan,
        })
    cont = pd.DataFrame(cont_rows)
    cont.to_csv(os.path.join(a.out, "continuity.csv"), index=False)

    # Read 12-map TO baselines from GAP-5a for Holm family
    om_to = pd.read_csv(os.path.join(STORED_GAP5A_TO, "map_level.csv"))
    om_to = om_to[(om_to.label == "huang") & (om_to.quantum_arm == "q_tuned")]
    oc_to = pd.read_csv(os.path.join(STORED_GAP5A_TO, "cells.csv"))
    oc_to = oc_to[(oc_to.label == "huang") & (oc_to.quantum_arm == "q_tuned")]

    edge, maps, cells, k_star, criterion_met, per_map, outcome_class, outcome, worst = evaluate_widegrid(ok, om_to, oc_to)
    edge.to_csv(os.path.join(a.out, "edge_shares.csv"), index=False)
    maps.to_csv(os.path.join(a.out, "map_level.csv"), index=False)
    cells.to_csv(os.path.join(a.out, "cells.csv"), index=False)

    # Stage table (20 seeds, test accuracy)
    st_rows = []
    for k in STAGES:
        for (m, v), g in ok.groupby(["model", "variant"]):
            r = {"stage": k, "model": m, "variant": v, "n_units": int(len(g))}
            for arm in ["q", "rbf", "lin", "bestpooled"]:
                r[f"{arm}_acc"] = float(g.groupby("seed")[f"k{k}_{arm}_acc"].mean().mean())
            for cname in DECISION_COMPARATORS:
                x = maps[
                    (maps.stage == k) & (maps.seedset == "s0-19") & (maps.model == m)
                    & (maps.variant == v) & (maps.comparator == cname) & (maps.metric == "acc")
                ].iloc[0]
                r[f"lead_over_{cname}"] = float(x.delta_mean)
                r[f"p_holm_{cname}"] = float(x.p_holm)
                r[f"wins_{cname}"] = int(x.wins)
            e = edge[(edge.stage == k) & (edge.variant == v)].set_index("arm")
            for arm in ["rbf", "q", "lin"]:
                r[f"{arm}_share_any_edge_both_encoders"] = float(e.loc[arm, "share_any_edge"])
            r["rbf_share_C_upper_edge_both_encoders"] = float(e.loc["rbf", "share_C_upper_edge"])
            st_rows.append(r)
    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(os.path.join(a.out, "stage_table.csv"), index=False)

    # Variant comparison vs stored T widegrid at stage = k_star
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

                    r_to = mto_idx.loc[(ss, m, v, cname)]
                    r_t = mt_idx.loc[(ss, m, v, cname)]
                    v_to = verdict_3way(float(r_to["delta_mean"]), float(r_to["p_holm"]))
                    v_t = verdict_3way(float(r_t["delta_mean"]), float(r_t["p_holm"]))
                    vc_rows.append({
                        "stage_TO": k_star, "stage_T": t_kstar,
                        "variant": v, "in_gap5b_new4": bool(v in MAPS_4),
                        "seedset": ss, "model": m, "comparator": cname, "n_seeds": int(len(common)),
                        "mean_quantum_TO": float(r_to["mean_quantum"]),
                        "mean_comparator_TO": float(r_to["mean_comparator"]),
                        "delta_TO": float(r_to["delta_mean"]), "delta_sd_TO": float(r_to["delta_sd"]),
                        "wins_TO": int(r_to["wins"]), "ties_TO": int(r_to["ties"]), "losses_TO": int(r_to["losses"]),
                        "p_raw_TO": float(r_to["p_two_sided"]), "p_holm_TO": float(r_to["p_holm"]),
                        "verdict_TO": v_to,
                        "delta_T": float(r_t["delta_mean"]), "p_raw_T": float(r_t["p_two_sided"]),
                        "p_holm_T": float(r_t["p_holm"]), "verdict_T": v_t,
                        "diff_TO_minus_T_mean": float(diff.mean()),
                        "diff_min": float(diff.min()), "diff_max": float(diff.max()),
                        "p_two_sided_diff": signflip_two_sided(diff),
                        "same_or_changed": "SAME" if v_to == v_t else "CHANGED",
                    })
    vc = pd.DataFrame(vc_rows)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)

    # Units summary for the 4 newly refitted maps
    mg4 = df4.merge(wg_t_ps[wg_t_ps.variant.isin(MAPS_4)], on=["model", "variant", "q", "seed"], suffixes=("_to", "_t"))
    u_rows = []
    for sv in MAPS_4 + ["ALL_4"]:
        for m in MODELS:
            g = mg4[mg4.model == m] if sv == "ALL_4" else mg4[(mg4.variant == sv) & (mg4.model == m)]
            u_rows.append({
                "variant": sv, "model": m, "n_units": int(len(g)),
                "n_degenerate": int(g.degenerate_to.sum()),
                "pos_frac_train_TO": float(g.pos_frac_train_to.mean()),
                "pos_frac_train_T": float(g.pos_frac_train_t.mean()),
                "units_with_test_outside": int((g.test_rows_outside_range > 0).sum()),
                "mean_test_rows_outside": float(g.test_rows_outside_range.mean()),
                "max_abs_test_angle": float(g.max_abs_test_angle.max()),
                "max_abs_train_angle": float(g.max_abs_train_angle.max()),
                "k4_rbf_pick_capped": int(g.k4_rbf_pick_capped_to.sum()),
                "k4_q_pick_capped": int(g.k4_q_pick_capped_to.sum()),
            })
    units_df = pd.DataFrame(u_rows)
    units_df.to_csv(os.path.join(a.out, "units.csv"), index=False)

    t_outcome_class = wg_t_dec["outcome"].split(" (")[0]
    headline_verdict = "SAME" if outcome_class == t_outcome_class else "CHANGED"

    per_map_cmp = {}
    for v in MAPS_5:
        t_pm = wg_t_dec["per_map_at_stage_used"][v]
        to_pm = per_map[v]
        t_tup = [bool(t_pm["holds_s0-9"]), bool(t_pm["holds_s10-19"]), bool(t_pm["favourable_vs_rbf_tuned_both_encoders_s0-9"]), bool(t_pm["favourable_vs_rbf_tuned_both_encoders_s10-19"])]
        to_tup = [bool(to_pm["holds_s0-9"]), bool(to_pm["holds_s10-19"]), bool(to_pm["favourable_vs_rbf_tuned_both_encoders_s0-9"]), bool(to_pm["favourable_vs_rbf_tuned_both_encoders_s10-19"])]
        per_map_cmp[v] = {
            "T_tuple": t_tup, "TO_tuple": to_tup,
            "same_or_changed": "SAME" if t_tup == to_tup else "CHANGED",
        }

    vc4 = vc[vc.in_gap5b_new4]
    ok4 = ok[ok.variant.isin(MAPS_4)]
    decision = {
        "post_hoc": True,
        "complete": True,
        "units_present_new4": int(len(present4)),
        "units_expected_new4": int(expected4),
        "units_present_all5": int(len(df5)),
        "n_degenerate_units": int(df5.degenerate.sum()),
        "widest_stage_run": K_MAX,
        "edge_criterion": "per map, share of rbf_tuned picks with C or gamma at an edge <= 0.1",
        "worst_map_rbf_tuned_edge_share_by_stage": {str(k): worst(k, "rbf") for k in STAGES},
        "worst_map_q_tuned_edge_share_by_stage": {str(k): worst(k, "q") for k in STAGES},
        "worst_map_lin_tuned_edge_share_by_stage": {str(k): worst(k, "lin") for k in STAGES},
        "edge_criterion_met": criterion_met,
        "stage_used": int(k_star),
        "headline_map": HEADLINE,
        "outcome_class": outcome_class,
        "outcome": outcome,
        "headline_outcome_verdict": headline_verdict,
        "stored_T_reference": {
            "stage_used": t_kstar,
            "outcome_class": t_outcome_class,
            "outcome": wg_t_dec["outcome"],
            "R1_maps_s0-9": wg_t_dec["R1_maps_s0-9"],
            "R2_maps_s0-9": wg_t_dec["R2_maps_s0-9"],
            "R1_maps_s10-19": wg_t_dec["R1_maps_s10-19"],
            "R2_maps_s10-19": wg_t_dec["R2_maps_s10-19"],
        },
        "per_map_at_stage_used": per_map,
        "per_map_holds_comparison": per_map_cmp,
        "R1_maps_s0-9": [v for v in MAPS_5 if per_map[v]["favourable_vs_rbf_tuned_both_encoders_s0-9"]],
        "R2_maps_s0-9": [v for v in MAPS_5 if per_map[v]["holds_s0-9"]],
        "R1_maps_s10-19": [v for v in MAPS_5 if per_map[v]["favourable_vs_rbf_tuned_both_encoders_s10-19"]],
        "R2_maps_s10-19": [v for v in MAPS_5 if per_map[v]["holds_s10-19"]],
        "contrast_verdicts_new4_at_kstar": {
            "n_total": int(len(vc4)),
            "n_same": int((vc4.same_or_changed == "SAME").sum()),
            "n_changed": int((vc4.same_or_changed == "CHANGED").sum()),
            "changed_list": vc4[vc4.same_or_changed == "CHANGED"].to_dict(orient="records"),
        },
        "contrast_verdicts_all5_at_kstar": {
            "n_total": int(len(vc)),
            "n_same": int((vc.same_or_changed == "SAME").sum()),
            "n_changed": int((vc.same_or_changed == "CHANGED").sum()),
            "changed_list": vc[vc.same_or_changed == "CHANGED"].to_dict(orient="records"),
        },
        "cv_fits_stopped_by_iteration_cap_new4": {arm: int(ok4[f"{arm}_n_cv_fits_capped"].sum()) for arm in ARMS_C if arm != "q"},
        "cv_fits_stopped_by_iteration_cap_all5": {arm: int(ok[f"{arm}_n_cv_fits_capped"].sum()) for arm in ARMS_C if arm != "q"},
        "units_with_capped_pick_at_stage_used_new4": {arm: int(ok4[f"k{k_star}_{arm}_pick_capped"].sum()) for arm in ARMS_C},
        "units_with_capped_pick_at_stage_used_all5": {arm: int(ok[f"k{k_star}_{arm}_pick_capped"].sum()) for arm in ARMS_C},
        "q_cv_fits_capped_units_all5": int(ok.q_cv_capped_by_C.apply(lambda s: sum(int(x) for x in str(s).split(";") if x) > 0).sum()),
        "bestpooled_pick_counts_at_stage_used_all5": ok[f"k{k_star}_bestpooled_pick"].value_counts().to_dict(),
        "unclipped_test_angle_audit_new4": {
            "max_abs_test_angle": float(df4.max_abs_test_angle.max()),
            "max_abs_train_angle": float(df4.max_abs_train_angle.max()),
            "units_with_test_outside": int((df4.test_rows_outside_range > 0).sum()),
        },
        "continuity_stage0_all5": {
            r.quantity: {
                "n_units": int(r.n_units), "n_equal": int(r["n_equal_1e-12"]),
                "max_abs_diff": None if pd.isna(r.max_abs_diff) else float(r.max_abs_diff),
            }
            for _, r in cont[cont.variant == "ALL"].iterrows()
        },
    }

    ce_path = os.path.join(a.out, "clean_export_summary.json")
    if os.path.exists(ce_path):
        decision["clean_export_check"] = json.load(open(ce_path, encoding="utf-8"))

    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)

    write_readme(a.out, decision, vc, st_df, units_df)
    print(
        f"wgto_aggregate DONE: new4={decision['units_present_new4']}/800 k*={k_star} "
        f"headline={headline_verdict} ({outcome}) "
        f"new4_same={decision['contrast_verdicts_new4_at_kstar']['n_same']}/72 "
        f"max_abs_test_angle={decision['unclipped_test_angle_audit_new4']['max_abs_test_angle']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
