#!/usr/bin/env python3
"""
o4_aggregate.py -- results/2026-11_proposition_check_o4

Aggregates all 23 shard outputs in parts/ into the final CSV/JSON deliverables:
  - exact_verify.csv
  - random_by_q.csv
  - adversarial_by_q.csv
  - corollary_by_q_c.csv
  - above_threshold_by_q.csv
  - top_candidates_mp50.json
  - o4_summary.json
  - counterexample.json (written ONLY if any verified in-domain counterexample exists)
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

Q_GRID = [1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1152]
MAIN_BOUND = 5.0
REL_BOUND = 20.0 / 3.0


def aggregate(parts_dir, out_dir, proof_symbolic_path=None):
    os.makedirs(out_dir, exist_ok=True)
    shard_jsons = []
    exact_frames, rand_frames, adv_frames, cor_frames = [], [], [], []

    for q in Q_GRID:
        jp = os.path.join(parts_dir, f"shard_q{q}.json")
        if not os.path.exists(jp):
            raise FileNotFoundError(f"Missing shard JSON: {jp}")
        with open(jp, "r", encoding="utf-8") as fh:
            shard_jsons.append(json.load(fh))
        exact_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_exact.csv")))
        rand_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_random.csv")))
        adv_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_adversarial.csv")))
        cor_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_corollary.csv")))

    df_exact = pd.concat(exact_frames, ignore_index=True)
    df_rand = pd.concat(rand_frames, ignore_index=True)
    df_adv = pd.concat(adv_frames, ignore_index=True)
    df_cor = pd.concat(cor_frames, ignore_index=True)

    # 1. exact_verify.csv
    df_exact.to_csv(os.path.join(out_dir, "exact_verify.csv"), index=False)

    # 2. random_by_q.csv (per q, eta_cap summary across all 6 ensembles)
    rand_by_q = (
        df_rand.groupby(["q", "eta_cap", "in_domain"], as_index=False)
        .agg(
            n_ensembles=("ensemble", "count"),
            total_pairs=("n_pairs", "sum"),
            max_main_ratio=("max_main_ratio", "max"),
            mean_main_ratio=("mean_main_ratio", "mean"),
            max_rel_ratio=("max_rel_ratio", "max"),
            mean_rel_ratio=("mean_rel_ratio", "mean"),
            max_cubic_ratio=("max_cubic_ratio", "max"),
            min_abs_f=("min_abs_f", "min"),
            max_abs_r=("max_abs_r", "max"),
            min_K_Q=("min_K_Q", "min"),
            n_violations_main=("n_violations_main", "sum"),
            n_violations_rel=("n_violations_rel", "sum"),
        )
        .sort_values(["q", "eta_cap"])
        .reset_index(drop=True)
    )
    rand_by_q.to_csv(os.path.join(out_dir, "random_by_q.csv"), index=False)

    # 3. adversarial_by_q.csv (per q, eta_cap, objective)
    df_adv_sorted = df_adv.sort_values(["q", "eta_cap", "objective"]).reset_index(drop=True)
    df_adv_sorted.to_csv(os.path.join(out_dir, "adversarial_by_q.csv"), index=False)

    # 4. corollary_by_q_c.csv
    df_cor_sorted = df_cor.sort_values(["c", "q"]).reset_index(drop=True)
    df_cor_sorted.to_csv(os.path.join(out_dir, "corollary_by_q_c.csv"), index=False)

    # 5. above_threshold_by_q.csv (eta > 0.25 breakdown summary per q)
    out_rows = []
    for q in Q_GRID:
        sub_m = df_adv[(df_adv["q"] == q) & (~df_adv["in_domain"]) & (df_adv["objective"] == "main_ratio")].sort_values(
            "eta_cap"
        )
        sub_r = df_adv[(df_adv["q"] == q) & (~df_adv["in_domain"]) & (df_adv["objective"] == "rel_ratio")].sort_values(
            "eta_cap"
        )
        gt5 = sub_m[sub_m["best_mp50"] > MAIN_BOUND]
        first_eta_gt5 = float(gt5["eta_cap"].iloc[0]) if len(gt5) else float("nan")
        gt_rel = sub_r[sub_r["best_mp50"] > REL_BOUND]
        first_eta_gt_rel = float(gt_rel["eta_cap"].iloc[0]) if len(gt_rel) else float("nan")

        def val_at(df_s, eta_val):
            m = df_s[np.isclose(df_s["eta_cap"], eta_val)]
            return float(m["best_mp50"].iloc[0]) if len(m) else float("nan")

        out_rows.append(
            dict(
                q=q,
                first_eta_main_gt5=first_eta_gt5,
                first_eta_rel_gt_20_3=first_eta_gt_rel,
                main_at_0p26=val_at(sub_m, 0.26),
                main_at_0p30=val_at(sub_m, 0.30),
                main_at_0p35=val_at(sub_m, 0.35),
                main_at_0p40=val_at(sub_m, 0.40),
                main_at_0p45=val_at(sub_m, 0.45),
                main_at_0p50=val_at(sub_m, 0.50),
                main_at_0p75=val_at(sub_m, 0.75),
                main_at_1p00=val_at(sub_m, 1.00),
                max_main_out_mp50=float(sub_m["best_mp50"].max()),
                min_abs_f_out=float(sub_m["min_abs_f_mp50"].min()),
                max_abs_r_out=float(sub_m["max_abs_r_mp50"].max()),
                min_K_out=float(sub_m["K_mp50"].min()),
            )
        )
    df_above = pd.DataFrame(out_rows)
    df_above.to_csv(os.path.join(out_dir, "above_threshold_by_q.csv"), index=False)

    # 6. Collect verified top candidates & check for any counterexample
    all_cands = []
    for sj in shard_jsons:
        all_cands.extend(sj.get("verified_candidates", []))

    in_domain_cands = [c for c in all_cands if c.get("in_domain", False)]
    counterexamples = [c for c in in_domain_cands if c.get("violated", False)]

    # Top compact candidates for top_candidates_mp50.json (global peaks + per-track highlights)
    in_main_cands = [c for c in in_domain_cands if c["track"] == "track2_adversarial" and c["objective"] == "main_ratio"]
    in_rel_cands = [c for c in in_domain_cands if c["track"] == "track2_adversarial" and c["objective"] == "rel_ratio"]
    in_cor_cands = [c for c in in_domain_cands if c["track"] == "track3_corollary"]
    out_main_cands = [c for c in all_cands if (not c.get("in_domain", False)) and c["track"] == "track2_adversarial" and c["objective"] == "main_ratio"]

    top_main_in = max(in_main_cands, key=lambda c: c["best_mp50"]) if in_main_cands else None
    top_rel_in = max(in_rel_cands, key=lambda c: c["best_mp50"]) if in_rel_cands else None
    top_cor_in = max(in_cor_cands, key=lambda c: c["best_mp50"] / c["corollary_bound"]) if in_cor_cands else None
    top_out_50 = [c for c in out_main_cands if abs(c.get("eta_cap", 0.0) - 0.50) < 1e-12]
    top_main_out50 = max(top_out_50, key=lambda c: c["best_mp50"]) if top_out_50 else None

    top_payload = {
        "n_total_stored_candidates": len(all_cands),
        "n_in_domain_counterexamples": len(counterexamples),
        "top_in_domain_main_ratio": top_main_in,
        "top_in_domain_rel_ratio": top_rel_in,
        "top_in_domain_corollary": top_cor_in,
        "top_eta0p50_breakdown": top_main_out50,
    }
    with open(os.path.join(out_dir, "top_candidates_mp50.json"), "w", encoding="utf-8") as fh:
        json.dump(top_payload, fh, indent=2)
        fh.write("\n")

    if counterexamples:
        with open(os.path.join(out_dir, "counterexample.json"), "w", encoding="utf-8") as fh:
            json.dump({"n_counterexamples": len(counterexamples), "counterexamples": counterexamples}, fh, indent=2)
            fh.write("\n")

    # 7. Primary q in [2, 1152] vs q=1 edge-case metrics + Fixed Decision Rule
    t0_all_pass = bool(df_exact["passed"].all())
    df_adv_in_all = df_adv[df_adv["in_domain"]]
    df_adv_in_2_1152 = df_adv_in_all[df_adv_in_all["q"] >= 2]
    df_adv_in_q1 = df_adv_in_all[df_adv_in_all["q"] == 1]

    df_rand_in_all = df_rand[df_rand["in_domain"]]
    df_rand_in_2_1152 = df_rand_in_all[df_rand_in_all["q"] >= 2]

    df_cor_in_all = df_cor[df_cor["in_corollary_domain"]]
    df_cor_in_2_1152 = df_cor_in_all[df_cor_in_all["q"] >= 2]
    df_cor_bnd = df_cor_in_all[df_cor_in_all["is_exact_boundary"]]

    adv_in_main_2 = df_adv_in_2_1152[df_adv_in_2_1152["objective"] == "main_ratio"]
    adv_in_rel_2 = df_adv_in_2_1152[df_adv_in_2_1152["objective"] == "rel_ratio"]
    adv_in_main_all = df_adv_in_all[df_adv_in_all["objective"] == "main_ratio"]
    adv_in_rel_all = df_adv_in_all[df_adv_in_all["objective"] == "rel_ratio"]

    n_viol_rand_main = int(df_rand_in_all["n_violations_main"].sum())
    n_viol_rand_rel = int(df_rand_in_all["n_violations_rel"].sum())
    n_viol_adv_main = int(adv_in_main_all["violated"].sum())
    n_viol_adv_rel = int(adv_in_rel_all["violated"].sum())
    n_viol_cor = int(df_cor_in_all["violated"].sum())
    total_in_domain_violations = n_viol_rand_main + n_viol_rand_rel + n_viol_adv_main + n_viol_adv_rel + n_viol_cor

    max_fp64_mp50_diff_in = float(
        max(
            df_adv_in_all["fp64_mp50_abs_diff"].max(),
            df_cor_in_all["fp64_mp50_abs_diff"].max(),
        )
    )

    proof_sym_ok = True
    if proof_symbolic_path and os.path.exists(proof_symbolic_path):
        with open(proof_symbolic_path, "r", encoding="utf-8") as fh:
            ps = json.load(fh)
            proof_sym_ok = ps.get("status") == "PASS"

    # Fixed decision rule from RUNBOOK.md Section 4
    if proof_sym_ok and t0_all_pass and total_in_domain_violations == 0 and max_fp64_mp50_diff_in <= 1e-8:
        verdict = "holds as stated"
    elif total_in_domain_violations > 0:
        verdict = "fails, with the counterexample"
    else:
        verdict = "holds with a corrected constant"

    # Per-q compact peak row (q = 2..1152)
    idx_peak_main = adv_in_main_2["best_mp50"].idxmax()
    peak_main_row = adv_in_main_2.loc[idx_peak_main]
    idx_peak_rel = adv_in_rel_2["best_mp50"].idxmax()
    peak_rel_row = adv_in_rel_2.loc[idx_peak_rel]
    idx_peak_cor = df_cor_in_2_1152["corollary_ratio_mp50"].idxmax()
    peak_cor_row = df_cor_in_2_1152.loc[idx_peak_cor]

    summary = {
        "audit": "O4_proposition_1_post_hoc",
        "verdict": verdict,
        "proof_symbolic_pass": proof_sym_ok,
        "n_shards": len(shard_jsons),
        "q_grid_all": Q_GRID,
        "q_grid_primary": [q for q in Q_GRID if q >= 2],
        "track0_exact_verify": {
            "all_pass": t0_all_pass,
            "n_checks": int(len(df_exact)),
            "max_abs_dlnK_sv": float(df_exact[df_exact["reference"] == "direct_statevector"]["max_abs_dlnK"].max()),
            "max_abs_dlnK_mps": float(df_exact[df_exact["reference"] == "qml_exact_mps"]["max_abs_dlnK"].max()),
            "max_abs_dlnK_mp50": float(df_exact[df_exact["reference"] == "mpmath_50dps"]["max_abs_dlnK"].max()),
            "max_ratio_diff_mp50": float(df_exact[df_exact["reference"] == "mpmath_50dps"]["max_abs_dK"].max()),
            "max_adjoint_grad_fd_err": float(df_exact[df_exact["reference"] == "adjoint_grad_fd"]["max_abs_dK"].max()),
            "max_degenerate_Q0_err": float(df_exact[df_exact["reference"] == "degenerate_Q0"]["max_abs_dlnK"].max()),
        },
        "track1_random_stress_q2_1152": {
            "total_pairs_all_eta": int(df_rand[df_rand["q"] >= 2]["n_pairs"].sum()),
            "total_pairs_in_domain": int(df_rand_in_2_1152["n_pairs"].sum()),
            "max_main_ratio_in_domain": float(df_rand_in_2_1152["max_main_ratio"].max()),
            "max_rel_ratio_in_domain": float(df_rand_in_2_1152["max_rel_ratio"].max()),
            "max_cubic_ratio_in_domain": float(df_rand_in_2_1152["max_cubic_ratio"].max()),
            "min_abs_f_in_domain": float(df_rand_in_2_1152["min_abs_f"].min()),
            "max_abs_r_in_domain": float(df_rand_in_2_1152["max_abs_r"].max()),
            "n_violations_main": n_viol_rand_main,
            "n_violations_rel": n_viol_rand_rel,
        },
        "track2_adversarial_q2_1152_in_domain": {
            "bound_main": MAIN_BOUND,
            "bound_rel": REL_BOUND,
            "max_main_ratio_mp50": float(peak_main_row["best_mp50"]),
            "max_main_ratio_over_5": float(peak_main_row["best_mp50"] / MAIN_BOUND),
            "peak_main_q": int(peak_main_row["q"]),
            "peak_main_eta_cap": float(peak_main_row["eta_cap"]),
            "peak_main_eta_pair": float(peak_main_row["eta_pair_mp50"]),
            "peak_main_family": str(peak_main_row["winning_family"]),
            "max_rel_ratio_mp50": float(peak_rel_row["best_mp50"]),
            "max_rel_ratio_over_20_3": float(peak_rel_row["best_mp50"] / REL_BOUND),
            "peak_rel_q": int(peak_rel_row["q"]),
            "peak_rel_eta_cap": float(peak_rel_row["eta_cap"]),
            "peak_rel_family": str(peak_rel_row["winning_family"]),
            "min_abs_f_mp50": float(df_adv_in_2_1152["min_abs_f_mp50"].min()),
            "max_abs_r_mp50": float(df_adv_in_2_1152["max_abs_r_mp50"].max()),
            "max_fp64_mp50_diff": max_fp64_mp50_diff_in,
            "n_violations_main": n_viol_adv_main,
            "n_violations_rel": n_viol_adv_rel,
        },
        "q1_edge_case_in_domain": {
            "max_main_ratio_mp50": float(df_adv_in_q1[df_adv_in_q1["objective"] == "main_ratio"]["best_mp50"].max()),
            "max_rel_ratio_mp50": float(df_adv_in_q1[df_adv_in_q1["objective"] == "rel_ratio"]["best_mp50"].max()),
            "min_abs_f_mp50": float(df_adv_in_q1["min_abs_f_mp50"].min()),
            "max_abs_r_mp50": float(df_adv_in_q1["max_abs_r_mp50"].max()),
            "n_violations": int(df_adv_in_q1["violated"].sum()),
        },
        "track3_corollary_in_domain": {
            "n_in_domain_cells_all": int(len(df_cor_in_all)),
            "n_in_domain_cells_q2_1152": int(len(df_cor_in_2_1152)),
            "n_exact_boundary_cells": int(len(df_cor_bnd)),
            "total_rand_pairs_in_domain": int(df_cor_in_all["n_rand_pairs"].sum()),
            "max_corollary_ratio_mp50": float(peak_cor_row["corollary_ratio_mp50"]),
            "peak_cor_q": int(peak_cor_row["q"]),
            "peak_cor_c": float(peak_cor_row["c"]),
            "peak_cor_eps_mp50": float(peak_cor_row["max_adv_eps_mp50"]),
            "peak_cor_bound": float(peak_cor_row["corollary_bound"]),
            "max_exact_boundary_corollary_ratio_mp50": float(df_cor_bnd["corollary_ratio_mp50"].max()),
            "n_violations": n_viol_cor,
        },
        "track4_above_threshold_q2_1152": {
            "smallest_eta_exceeding_5": float(df_above[df_above["q"] >= 2]["first_eta_main_gt5"].min()),
            "smallest_eta_exceeding_20_3_rel": float(df_above[df_above["q"] >= 2]["first_eta_rel_gt_20_3"].min()),
            "max_main_ratio_at_eta_0p26": float(df_above[df_above["q"] >= 2]["main_at_0p26"].max()),
            "max_main_ratio_at_eta_0p30": float(df_above[df_above["q"] >= 2]["main_at_0p30"].max()),
            "max_main_ratio_at_eta_0p40": float(df_above[df_above["q"] >= 2]["main_at_0p40"].max()),
            "max_main_ratio_at_eta_0p50": float(df_above[df_above["q"] >= 2]["main_at_0p50"].max()),
            "max_main_ratio_out_mp50": float(df_above[df_above["q"] >= 2]["max_main_out_mp50"].max()),
            "min_abs_f_out": float(df_above[df_above["q"] >= 2]["min_abs_f_out"].min()),
            "min_K_out": float(df_above[df_above["q"] >= 2]["min_K_out"].min()),
        },
        "total_in_domain_violations": total_in_domain_violations,
        "shard_elapsed_sec_sum": float(sum(s["elapsed_sec"] for s in shard_jsons)),
        "shard_nodes": {str(s["q"]): s["slurm_node"] for s in shard_jsons},
    }

    with open(os.path.join(out_dir, "o4_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(
        f"AGGREGATE_OK verdict='{verdict}' shards={len(shard_jsons)} "
        f"max_main_in={summary['track2_adversarial_q2_1152_in_domain']['max_main_ratio_mp50']:.6f}/5 "
        f"max_rel_in={summary['track2_adversarial_q2_1152_in_domain']['max_rel_ratio_mp50']:.6f}/6.667 "
        f"max_cor={summary['track3_corollary_in_domain']['max_corollary_ratio_mp50']:.6f}/1 "
        f"viol={total_in_domain_violations}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--proof-symbolic", default=None)
    args = ap.parse_args()
    aggregate(args.parts, args.out, args.proof_symbolic)


if __name__ == "__main__":
    main()
