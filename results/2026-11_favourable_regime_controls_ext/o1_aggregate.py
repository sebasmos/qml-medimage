#!/usr/bin/env python3
"""o1_aggregate.py: Part 5 O1 aggregator for results/2026-11_favourable_regime_controls_ext/.

Reads raw O1 JSONL outputs from o1_parts/ and combines them read-only with Phase 1 and Phase 2
tracked CSVs without modifying any Phase 2 file.
Computes:
  - Per-stage unit CSVs (stage_full_mlp_s2_units.csv, stage_pca_mlp_s5_units.csv, and conditional s3/s6)
  - Ladder edge shares (both against stage lists and cumulative stage 0..k bounds)
  - Stopping rule evaluation (<= 10% non-bound edge share on both s20 and g18, or 2 added stages)
  - Mechanical qcp_grid.next_lists hull for conditional next stage
  - Cumulative bestpooled contrasts, exact paired sign-flip p-values (m=12), 90% bootstrap CIs,
    lead ratios vs stored train_only s0-19 bestpooled lead (0.50 floor), and LEAD HOLDS verdicts.
Zero per-row data, zero em dashes, no git commands.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ext_aggregate as EA  # noqa: E402
import o1_common as O1  # noqa: E402

G = O1.G
MODELS = EA.MODELS
QS = EA.QS
ALPHA = EA.ALPHA
FLOOR = EA.FLOOR
FAMILY_SCREEN = EA.FAMILY_SCREEN
SPLIT_HALF_SEED = EA.SPLIT_HALF_SEED
DECISION_COMPARATORS = EA.DECISION_COMPARATORS
O1_STAGES = O1.O1_STAGES
PHASE2_STAGES = EA.STAGES


def load_o1_stage_df(parts_dir, stage):
    """Load unique unit records for an O1 stage from consolidated JSONL or shard JSONLs."""
    done = {}
    cons = os.path.join(parts_dir, f"{stage}_units.jsonl")
    files = []
    if os.path.exists(cons):
        files.append(cons)
    files.extend(sorted(glob.glob(os.path.join(parts_dir, stage, "*.jsonl"))))
    for fp in files:
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("stage") != stage:
                    continue
                done[d["unit_id"]] = d
    if not done:
        return pd.DataFrame()
    rows = []
    for uid in sorted(done.keys()):
        d = done[uid]
        hp = d.get("hyperparams", {})
        sc = d.get("scores", {})
        dg = d.get("diagnostics", {})
        ef = dg.get("edge_flags", {})
        row = {
            "stage": stage,
            "design": d["design"],
            "model": d["model"],
            "q": int(d["q"]),
            "unit_index": int(d["unit_index"]),
            "unit_id": d["unit_id"],
            "n_train": int(d["n_train"]),
            "n_test": int(d["n_test"]),
            "pos_frac_train": float(d["pos_frac_train"]),
            "pos_frac_test": float(d["pos_frac_test"]),
            "test_rows_outside_range": int(d.get("test_rows_outside_range", 0)),
            "max_abs_test_angle": float(d.get("max_abs_test_angle", float("nan"))),
            "degenerate": int(d["degenerate"]),
            "host": str(d["host"]),
            "machine": str(d["machine"]),
            "backend": str(d["backend"]),
            "gpu_used": int(d["gpu_used"]),
            "gpu_name": str(d.get("gpu_name", "")),
            "gpu_workers": int(d.get("gpu_workers", 1)),
            "triton_fused": int(d.get("triton_fused", 0)),
            "cpu_threads": int(d["cpu_threads"]),
            "elapsed_s": float(d["elapsed_s"]),
            "sec_prep": float(d.get("sec_prep", 0.0)),
            "sec_cv": float(d.get("sec_cv", 0.0)),
            "sec_refit": float(d.get("sec_refit", 0.0)),
            f"{stage}_cv_acc": float(sc["cv_acc"]),
            f"{stage}_acc": float(sc["acc"]),
            f"{stage}_bacc": float(sc["bacc"]),
            f"{stage}_f1": float(sc["f1"]),
            f"{stage}_auc": float(sc["auc"]),
            f"{stage}_hp": json.dumps(hp, sort_keys=True),
            f"{stage}_alpha": float(hp["alpha"]),
            f"{stage}_net": str(hp["net"]),
            f"{stage}_lr": float(hp["lr"]),
            f"{stage}_pat": int(hp["pat"]),
            f"{stage}_cap": int(hp["cap"]),
            f"{stage}_pick_stage": int(dg.get("pick_stage", -1)),
            f"{stage}_n_pool": int(dg.get("n_pool_points", 0)),
            f"{stage}_refit_epochs": int(dg.get("refit_epochs", 0)),
            f"{stage}_refit_at_limit": int(dg.get("refit_at_limit", 0)),
            f"{stage}_cv_fits_at_limit": int(dg.get("cv_fits_at_limit", 0)),
            f"{stage}_max_cv_epochs": int(dg.get("max_cv_epochs", 0)),
            f"{stage}_n_cv_fits_failed": int(dg.get("n_cv_fits_failed", 0)),
        }
        for k, v in ef.items():
            row[f"{stage}_{k}"] = int(v)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["design", "model", "q", "unit_index"]).reset_index(drop=True)


def load_phase2_tracked_tables(base_dir):
    out = {}
    for st in PHASE2_STAGES:
        fp = os.path.join(base_dir, f"stage_{st}_units.csv")
        out[st] = pd.read_csv(fp)
    return out


def cumulative_bounds(grids, fs, max_stage):
    out = {}
    for ax in G.AXES:
        los = [grids[str(k)][fs][ax][0] for k in range(max_stage + 1) if grids.get(str(k), {}).get(fs) is not None]
        his = [grids[str(k)][fs][ax][1] for k in range(max_stage + 1) if grids.get(str(k), {}).get(fs) is not None]
        out[ax] = [min(los), max(his)]
    return out


def build_o1_stage_defs(avail_o1):
    """Build cumulative candidate pools extending Phase 2 M4_pca_mlp_s4."""
    defs = []
    # Reference M4_pca_mlp_s4 (exact 20-candidate Phase 2 frontier)
    for suf, nc, qpre, rpre in [("", False, "k5_q", "k5_rbf"), ("_nocap", True, "k5_q_nocap", "k5_rbf_nocap")]:
        c_m4 = EA.base_m1_cands(nocap=nc) + [
            ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
            ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
            ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
            ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"),
            ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"),
            ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4"),
        ]
        defs.append((f"M4_pca_mlp_s4_ref{suf}", qpre, rpre, "k4_lin", c_m4, []))

    if "full_mlp_s2" in avail_o1:
        for suf, nc, qpre, rpre in [("", False, "k5_q", "k5_rbf"), ("_nocap", True, "k5_q_nocap", "k5_rbf_nocap")]:
            c_m1s2 = EA.base_m1_cands(nocap=nc) + [
                ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
                ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
                ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
                ("full:mlp_s2", "full_mlp_s2_cv_acc", "full_mlp_s2"),
            ]
            defs.append((f"M1_full_s2{suf}", qpre, rpre, "k4_lin", c_m1s2, ["full_mlp_s2"]))
            c_m4f2 = EA.base_m1_cands(nocap=nc) + [
                ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
                ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
                ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
                ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"),
                ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"),
                ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4"),
                ("full:mlp_s2", "full_mlp_s2_cv_acc", "full_mlp_s2"),
            ]
            defs.append((f"M4_plus_full_s2{suf}", qpre, rpre, "k4_lin", c_m4f2, ["full_mlp_s2"]))

    if "pca_mlp_s5" in avail_o1:
        for suf, nc, qpre, rpre in [("", False, "k5_q", "k5_rbf"), ("_nocap", True, "k5_q_nocap", "k5_rbf_nocap")]:
            c_s5 = EA.base_m1_cands(nocap=nc) + [
                ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
                ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
                ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
                ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"),
                ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"),
                ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4"),
                ("pca:mlp_s5", "pca_mlp_s5_cv_acc", "pca_mlp_s5"),
            ]
            defs.append((f"M5_pca_mlp_s5{suf}", qpre, rpre, "k4_lin", c_s5, ["pca_mlp_s5"]))

    if "full_mlp_s2" in avail_o1 and "pca_mlp_s5" in avail_o1:
        for suf, nc, qpre, rpre in [("", False, "k5_q", "k5_rbf"), ("_nocap", True, "k5_q_nocap", "k5_rbf_nocap")]:
            c_comb = EA.base_m1_cands(nocap=nc) + [
                ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
                ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
                ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
                ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"),
                ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"),
                ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4"),
                ("full:mlp_s2", "full_mlp_s2_cv_acc", "full_mlp_s2"),
                ("pca:mlp_s5", "pca_mlp_s5_cv_acc", "pca_mlp_s5"),
            ]
            defs.append((f"M5_o1_step1_combined{suf}", qpre, rpre, "k4_lin", c_comb, ["full_mlp_s2", "pca_mlp_s5"]))

    if "full_mlp_s3" in avail_o1 or "pca_mlp_s6" in avail_o1:
        for suf, nc, qpre, rpre in [("", False, "k5_q", "k5_rbf"), ("_nocap", True, "k5_q_nocap", "k5_rbf_nocap")]:
            c_fin = EA.base_m1_cands(nocap=nc) + [
                ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
                ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
                ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
                ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"),
                ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"),
                ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4"),
            ]
            extras = []
            for st_key, cname in [
                ("full_mlp_s2", "full:mlp_s2"),
                ("pca_mlp_s5", "pca:mlp_s5"),
                ("full_mlp_s3", "full:mlp_s3"),
                ("pca_mlp_s6", "pca:mlp_s6"),
            ]:
                if st_key in avail_o1:
                    c_fin.append((cname, f"{st_key}_cv_acc", st_key))
                    extras.append(st_key)
            defs.append((f"M6_o1_final{suf}", qpre, rpre, "k4_lin", c_fin, extras))
    return defs


def evaluate_o1_design(design, base_df, p2_dfs, o1_dfs, fto_s019, grids):
    expected_n = 200 if design == "s20" else 180
    mg = base_df.copy()

    # Merge Phase 2 tracked columns read-only
    for st in PHASE2_STAGES:
        sub = p2_dfs[st][p2_dfs[st].design == design].copy()
        assert len(sub) == expected_n, f"Phase 2 {st} {design} expected {expected_n}, got {len(sub)}"
        keep_cols = ["model", "q", "unit_index"] + [c for c in sub.columns if c.startswith(st + "_")]
        mg = mg.merge(sub[keep_cols], on=["model", "q", "unit_index"], validate="one_to_one")

    avail_o1 = []
    stage_status = {}
    edge_rows = []
    cost_rows = []
    stopping_details = {}

    for st in O1_STAGES:
        sdf = o1_dfs[st]
        sub = sdf[sdf.design == design].copy() if not sdf.empty else pd.DataFrame()
        n_have = len(sub)
        complete = (n_have == expected_n)
        if complete:
            assert not sub.duplicated(["model", "q", "unit_index"]).any(), f"duplicates in {design}/{st}"
            chk = mg[["model", "q", "unit_index", "n_train", "n_test", "pos_frac_train", "pos_frac_test"]].merge(
                sub[["model", "q", "unit_index", "n_train", "n_test", "pos_frac_train", "pos_frac_test"]],
                on=["model", "q", "unit_index"], suffixes=("_p1", "_o1"), validate="one_to_one",
            )
            assert (chk.n_train_p1 == chk.n_train_o1).all() and (chk.n_test_p1 == chk.n_test_o1).all()
            max_pf = float(max(
                np.max(np.abs(chk.pos_frac_train_p1 - chk.pos_frac_train_o1)),
                np.max(np.abs(chk.pos_frac_test_p1 - chk.pos_frac_test_o1)),
            ))
            assert max_pf <= (1.0 / 238.0 + 1e-6), f"label mismatch in {design}/{st}: {max_pf}"

            keep_cols = ["model", "q", "unit_index"] + [c for c in sub.columns if c.startswith(st + "_")]
            mg = mg.merge(sub[keep_cols], on=["model", "q", "unit_index"], validate="one_to_one")
            avail_o1.append(st)

            meta = O1.O1_STAGE_META[st]
            fs, sk = meta["fs"], meta["max_stage"]
            st_lists = grids[str(sk)][fs]
            cum_lists = cumulative_bounds(grids, fs, sk)

            for edge_scope, bound_lists in [("stage_lists", st_lists), ("cumulative_bounds", cum_lists)]:
                for scope_name, ss in [
                    ("both encoders", sub),
                    ("medsiglip-448-v2", sub[sub.model == "medsiglip-448-v2"]),
                    ("rad-dino", sub[sub.model == "rad-dino"]),
                ]:
                    n_u = len(ss)
                    picks = [{ax: row[f"{st}_{ax}"] for ax in G.AXES} for _, row in ss.iterrows()]
                    sh = G.shares_of(picks)
                    ed = G.edges(bound_lists, sh)
                    by_ax = {}
                    for e in ed:
                        by_ax.setdefault(e["axis"], {})[e["side"]] = e
                    for ax in G.AXES:
                        lo_e, hi_e = by_ax[ax]["lower"], by_ax[ax]["upper"]
                        edge_rows.append({
                            "design": design,
                            "scope": scope_name,
                            "stage": st,
                            "edge_scope": edge_scope,
                            "axis": ax,
                            "n_units": n_u,
                            "lo_share": float(lo_e["share"]),
                            "hi_share": float(hi_e["share"]),
                            "any_edge_share": float(lo_e["share"] + hi_e["share"]),
                            "lo_hit": int(lo_e["hit"]),
                            "hi_hit": int(hi_e["hit"]),
                            "any_nonbound_hit": int(lo_e["hit"] or hi_e["hit"]),
                            "pick_capped_share": float(ss[f"{st}_refit_at_limit"].mean()),
                            "lo_value": str(lo_e["value"]),
                            "hi_value": str(hi_e["value"]),
                        })

            # Stopping diagnostics on both encoders for this design
            picks_all = [{ax: row[f"{st}_{ax}"] for ax in G.AXES} for _, row in sub.iterrows()]
            sh_all = G.shares_of(picks_all)
            ed_stage = G.edges(st_lists, sh_all)
            ed_cum = G.edges(cum_lists, sh_all)
            stopping_details[st] = {
                "next_lists": G.next_lists(sh_all),
                "stage_lists_hits": [e for e in ed_stage if e["hit"]],
                "cumulative_hits": [e for e in ed_cum if e["hit"]],
                "net_hi_share": float(next(e["share"] for e in ed_stage if e["axis"] == "net" and e["side"] == "upper")),
                "pat_hi_share": float(next(e["share"] for e in ed_stage if e["axis"] == "pat" and e["side"] == "upper")),
                "pick_capped_share": float(sub[f"{st}_refit_at_limit"].mean()),
            }

        if n_have > 0:
            for (mach, back, gname), grp in sub.groupby(["machine", "backend", "gpu_name"]):
                wall_h = float(grp["elapsed_s"].sum()) / 3600.0
                cpu_h = float((grp["elapsed_s"] * grp["cpu_threads"]).sum()) / 3600.0
                # Note: gpu_hours_unit_sum sums per-unit wall time; actual wall GPU-h divided by gpu_workers
                gpu_h_unit_sum = float((grp["elapsed_s"] * grp["gpu_used"]).sum()) / 3600.0
                gpu_h_eff = float((grp["elapsed_s"] * grp["gpu_used"] / grp["gpu_workers"].clip(lower=1)).sum()) / 3600.0
                cost_rows.append({
                    "design": design, "stage": st, "machine": mach, "backend": back, "gpu_name": gname,
                    "n_units": int(len(grp)), "n_hosts": int(grp["host"].nunique()),
                    "wall_hours_unit_sum": round(wall_h, 3),
                    "cpu_hours_unit_sum": round(cpu_h, 3),
                    "gpu_hours_unit_sum": round(gpu_h_unit_sum, 3),
                    "gpu_hours_effective_est": round(gpu_h_eff, 3),
                })

        stage_status[st] = {"present": int(n_have), "expected": int(expected_n), "complete": bool(complete)}

    rng_sh = np.random.RandomState(SPLIT_HALF_SEED)
    perm_sh = rng_sh.permutation(18)
    half_A = sorted(int(x) for x in perm_sh[:9])
    half_B = sorted(int(x) for x in perm_sh[9:])

    stage_defs = build_o1_stage_defs(avail_o1)
    contrast_rows, byq_rows, pick_rows, split_rows = [], [], [], []
    outcomes = {}

    for st_name, q_pre, rbf_pre, lin_pre, cands, extra_arms in stage_defs:
        picks, best_acc = [], []
        for _, row in mg.iterrows():
            bn, _, bp = EA.select_best_candidate(row, cands)
            picks.append(bn)
            best_acc.append(float(row[f"{bp}_acc"]))
        mg[f"best_{st_name}_pick"] = picks
        mg[f"best_{st_name}_acc"] = best_acc

        for scope_name, sub_s in [
            ("both encoders", mg),
            ("medsiglip-448-v2", mg[mg.model == "medsiglip-448-v2"]),
            ("rad-dino", mg[mg.model == "rad-dino"]),
        ]:
            vc = sub_s[f"best_{st_name}_pick"].value_counts()
            for cname, _, _ in cands:
                cnt = int(vc.get(cname, 0))
                if cnt > 0:
                    pick_rows.append({
                        "design": design, "stage": st_name, "scope": scope_name,
                        "candidate": cname, "n_picked": cnt, "n_units": int(len(sub_s)),
                        "share": cnt / max(1, len(sub_s)),
                    })

        comp_map = {"rbf_tuned": rbf_pre, "lin_tuned": lin_pre, "bestpooled": f"best_{st_name}"}
        for ea in extra_arms:
            comp_map[ea] = ea

        if design == "s20":
            seedsets = [("s0-9", list(range(0, 10))), ("s10-19", list(range(10, 20))), ("s0-19", list(range(0, 20)))]
        else:
            seedsets = [("full_18", list(range(18)))]

        t1_cells, ratios, leads = {}, {}, {}
        for ss_name, ss_idx in seedsets:
            gm_ss = mg[mg.unit_index.isin(ss_idx)]
            for m in MODELS:
                gm = gm_ss[gm_ss.model == m]
                for cname, cpre in comp_map.items():
                    ps = gm.groupby("unit_index").agg(a=(f"{q_pre}_acc", "mean"), b=(f"{cpre}_acc", "mean"))
                    st_res = EA.paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                    r_fto = float(st_res["delta_mean"] / fto_s019[m]) if cname == "bestpooled" else np.nan
                    contrast_rows.append({
                        "design": design, "seedset": ss_name, "stage": st_name,
                        "quantum_arm": "q_svm", "model": m, "comparator": cname,
                        "n_candidates": len(cands) if cname == "bestpooled" else 1,
                        **st_res, "ratio_vs_stored_fto_s0_19": r_fto,
                    })
                    is_t1_ss = (ss_name == "s0-9") if design == "s20" else (ss_name == "full_18")
                    is_t2_ss = (ss_name == "s0-19") if design == "s20" else (ss_name == "full_18")
                    if is_t1_ss and cname in DECISION_COMPARATORS:
                        t1_cells[f"{m}/{cname}"] = bool(st_res["delta_mean"] > 0 and st_res["p_adj_12"] < ALPHA)
                    if is_t2_ss and cname == "bestpooled":
                        ratios[m] = r_fto
                        leads[m] = float(st_res["delta_mean"])
                    if design == "g18" and cname == "bestpooled":
                        for hname, hset in [("full_18", list(range(18))), ("half_A_9", half_A), ("half_B_9", half_B)]:
                            sh_sub = gm[gm.unit_index.isin(hset)]
                            psh = sh_sub.groupby("unit_index").agg(a=(f"{q_pre}_acc", "mean"), b=(f"{cpre}_acc", "mean"))
                            split_rows.append({
                                "design": design, "stage": st_name, "model": m, "comparator": "bestpooled",
                                "split": hname, **EA.paired_stats(psh.a.to_numpy(), psh.b.to_numpy()),
                            })

        for m in MODELS:
            gm = mg[mg.model == m]
            for q in QS:
                gmq = gm[gm.q == q].sort_values("unit_index")
                stq = EA.paired_stats(gmq[f"{q_pre}_acc"].to_numpy(), gmq[f"best_{st_name}_acc"].to_numpy())
                byq_rows.append({
                    "design": design, "stage": st_name, "quantum_arm": "q_svm",
                    "model": m, "q": int(q), "comparator": "bestpooled", **stq,
                })

        outcomes[st_name] = {
            "outcome": EA.classify_outcome(t1_cells, ratios),
            "n_candidates": len(cands),
            "T1_holds": all(t1_cells.values()),
            "T2_holds": all(v >= FLOOR for v in ratios.values()),
            "T1_cells": t1_cells,
            "lead_bestpooled": leads,
            "ratio_vs_stored_fto_s0_19": ratios,
        }

    return {
        "stage_status": stage_status,
        "avail_o1": avail_o1,
        "contrasts": contrast_rows,
        "by_q": byq_rows,
        "picks": pick_rows,
        "edges": edge_rows,
        "splits": split_rows,
        "costs": cost_rows,
        "outcomes": outcomes,
        "stopping": stopping_details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "o1_parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    mg20, mg18, fto_s019 = EA.load_phase1_tables()
    p2_dfs = load_phase2_tracked_tables(HERE)
    grids = O1.load_o1_stage_grids()
    o1_dfs = {st: load_o1_stage_df(a.parts, st) for st in O1_STAGES}

    for st, df in o1_dfs.items():
        if not df.empty:
            df.to_csv(os.path.join(a.out, f"stage_{st}_units.csv"), index=False)

    res20 = evaluate_o1_design("s20", mg20, p2_dfs, o1_dfs, fto_s019, grids)
    res18 = evaluate_o1_design("g18", mg18, p2_dfs, o1_dfs, fto_s019, grids)

    pd.DataFrame(res20["contrasts"] + res18["contrasts"]).to_csv(os.path.join(a.out, "o1_stage_contrasts.csv"), index=False)
    pd.DataFrame(res20["by_q"] + res18["by_q"]).to_csv(os.path.join(a.out, "o1_stage_by_q.csv"), index=False)
    pd.DataFrame(res20["picks"] + res18["picks"]).to_csv(os.path.join(a.out, "o1_best_classical_picks.csv"), index=False)
    pd.DataFrame(res20["edges"] + res18["edges"]).to_csv(os.path.join(a.out, "o1_edge_shares.csv"), index=False)
    pd.DataFrame(res18["splits"]).to_csv(os.path.join(a.out, "o1_split_half_g18.csv"), index=False)
    pd.DataFrame(res20["costs"] + res18["costs"]).to_csv(os.path.join(a.out, "o1_compute_costs.csv"), index=False)

    cmp_rows = []
    common_stages = [k for k in res20["outcomes"] if k in res18["outcomes"]]
    for st_name in common_stages:
        o20, o18 = res20["outcomes"][st_name], res18["outcomes"][st_name]
        for m in MODELS:
            v20, v18 = o20["lead_bestpooled"][m], o18["lead_bestpooled"][m]
            cmp_rows.append({
                "stage": st_name, "quantum_arm": "q_svm", "model": m, "comparator": "bestpooled",
                "value_20_original_train_only": v20,
                "value_18_random_groups_train_only": v18,
                "difference_18_minus_20": v18 - v20,
                "ratio_20_vs_stored_fto": o20["ratio_vs_stored_fto_s0_19"][m],
                "ratio_18_vs_stored_fto": o18["ratio_vs_stored_fto_s0_19"][m],
                "outcome_20": o20["outcome"],
                "outcome_18": o18["outcome"],
            })
    pd.DataFrame(cmp_rows).to_csv(os.path.join(a.out, "o1_design_comparison.csv"), index=False)

    # Stopping evaluation across both designs for step-1 stages
    stopping_verdict = {}
    for st, nxt_st in [("full_mlp_s2", "full_mlp_s3"), ("pca_mlp_s5", "pca_mlp_s6")]:
        if st in res20["stopping"] and st in res18["stopping"]:
            d20, d18 = res20["stopping"][st], res18["stopping"][st]
            any_stage_hit = bool(d20["stage_lists_hits"] or d18["stage_lists_hits"])
            any_cum_hit = bool(d20["cumulative_hits"] or d18["cumulative_hits"])
            hull = {
                ax: [min(d20["next_lists"][ax][0], d18["next_lists"][ax][0]),
                     max(d20["next_lists"][ax][1], d18["next_lists"][ax][1])]
                for ax in G.AXES
            }
            stopping_verdict[st] = {
                "next_stage": nxt_st,
                "triggered_by_stage_lists": any_stage_hit,
                "triggered_by_cumulative_bounds": any_cum_hit,
                "s20_net_hi": d20["net_hi_share"],
                "g18_net_hi": d18["net_hi_share"],
                "s20_pat_hi": d20["pat_hi_share"],
                "g18_pat_hi": d18["pat_hi_share"],
                "s20_stage_hits": d20["stage_lists_hits"],
                "g18_stage_hits": d18["stage_lists_hits"],
                "s20_cum_hits": d20["cumulative_hits"],
                "g18_cum_hits": d18["cumulative_hits"],
                "next_stage_hull_lists": hull,
            }

    dec = {
        "stored_train_only_s0_19_lead": fto_s019,
        "floor": FLOOR,
        "family_size_primary": FAMILY_SCREEN,
        "s20_stage_status": res20["stage_status"],
        "g18_stage_status": res18["stage_status"],
        "s20_complete_o1_stages": res20["avail_o1"],
        "g18_complete_o1_stages": res18["avail_o1"],
        "stopping_verdict": stopping_verdict,
        "s20_outcomes": res20["outcomes"],
        "g18_outcomes": res18["outcomes"],
        "compute_costs": res20["costs"] + res18["costs"],
    }
    with open(os.path.join(a.out, "o1_decision.json"), "w", encoding="utf-8") as fh:
        json.dump(dec, fh, indent=2)

    def pts(x):
        return f"{100.0 * x:+.2f}"

    lines = [
        "# Part 5 O1 Summary: Extended Perceptron Widening Stages (Post Hoc)",
        "",
        f"- `s20` completed O1 stages: `{res20[avail_o1]}`",
        f"- `g18` completed O1 stages: `{res18[avail_o1]}`",
        "",
        "## Unit Completion by O1 Stage",
        "",
        "| stage | s20 (of 200) | g18 (of 180) |",
        "|---|---:|---:|",
    ]
    for st in O1_STAGES:
        lines.append(f"| `{st}` | {res20[stage_status][st][present]}/200 | {res18[stage_status][st][present]}/180 |")

    if res20["outcomes"]:
        lines += [
            "",
            "## 20 Original Subsets (`s20`, `train_only`, `bsp_r2`, seeds 0 to 19)",
            "",
            "| frontier | n_cands | outcome | MedSigLIP lead [ratio] | RAD-DINO lead [ratio] | T1 (s0-9, m=12) | T2 (>=0.5) |",
            "|---|---:|---|---|---|---|---|",
        ]
        for st_name, o in res20["outcomes"].items():
            lm, lr = o["lead_bestpooled"]["medsiglip-448-v2"], o["lead_bestpooled"]["rad-dino"]
            rm, rr = o["ratio_vs_stored_fto_s0_19"]["medsiglip-448-v2"], o["ratio_vs_stored_fto_s0_19"]["rad-dino"]
            lines.append(f"| `{st_name}` | {o[n_candidates]} | **{o[outcome]}** | {pts(lm)} [{rm:.2f}] | {pts(lr)} [{rr:.2f}] | {sum(o[T1_cells].values())}/6 | {holds if o[T2_holds] else fails} |")

    if res18["outcomes"]:
        lines += [
            "",
            "## 18 Random Patient-Disjoint Groups (`g18`, `train_only`, `bsp_r2`)",
            "",
            "| frontier | n_cands | outcome | MedSigLIP lead [ratio] | RAD-DINO lead [ratio] | T1 (18 grp, m=12) | T2 (>=0.5) |",
            "|---|---:|---|---|---|---|---|",
        ]
        for st_name, o in res18["outcomes"].items():
            lm, lr = o["lead_bestpooled"]["medsiglip-448-v2"], o["lead_bestpooled"]["rad-dino"]
            rm, rr = o["ratio_vs_stored_fto_s0_19"]["medsiglip-448-v2"], o["ratio_vs_stored_fto_s0_19"]["rad-dino"]
            lines.append(f"| `{st_name}` | {o[n_candidates]} | **{o[outcome]}** | {pts(lm)} [{rm:.2f}] | {pts(lr)} [{rr:.2f}] | {sum(o[T1_cells].values())}/6 | {holds if o[T2_holds] else fails} |")

    text = "\n".join(lines) + "\n"
    assert "\u2014" not in text, "em dash found in o1_summary.md"
    with open(os.path.join(a.out, "o1_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"o1_aggregate finished | s20={res20[avail_o1]} g18={res18[avail_o1]}", flush=True)


if __name__ == "__main__":
    main()
