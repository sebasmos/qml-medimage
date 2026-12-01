#!/usr/bin/env python3
"""
o4_clean_export.py -- results/2026-11_proposition_check_o4

Evaluates the 13.0% (3/23) path-scoped cross-node clean-export reproduction check
for shards q in {4, 64, 512} per RUNBOOK.md Section 6 and Amendment 1:
  - Deterministic Tracks 0 (exact) and 1 (random): strict max_abs_diff <= 1e-12.
  - In-domain iterative optimization Track 2 (eta <= 1/4, best_mp50) and
    Track 3 (q >= 16 c^2, corollary_ratio_mp50): cross-CPU tolerance <= 1e-5.
  - Strictly disjoint Slurm nodes and zero verdict / violation changes.
  - Out-of-domain pole search (eta > 1/4) reported descriptively.
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

CE_QS = [4, 64, 512]
DET_TOL = 1e-12
OPT_IN_TOL = 1e-5


def compare_deterministic_csv(prod_path, clean_path):
    dp = pd.read_csv(prod_path)
    dc = pd.read_csv(clean_path)
    if dp.shape != dc.shape or list(dp.columns) != list(dc.columns):
        return False, float("inf"), f"shape/col mismatch {dp.shape} vs {dc.shape}"
    max_diff = 0.0
    for col in dp.columns:
        if pd.api.types.is_numeric_dtype(dp[col]):
            a = dp[col].to_numpy(dtype=np.float64)
            b = dc[col].to_numpy(dtype=np.float64)
            both_nan = np.isnan(a) & np.isnan(b)
            both_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
            mask = ~(both_nan | both_inf)
            if np.any(mask):
                diff = float(np.max(np.abs(a[mask] - b[mask])))
                if not math.isfinite(diff):
                    return False, float("inf"), f"non-finite diff in {col}"
                max_diff = max(max_diff, diff)
        else:
            if not (dp[col].astype(str) == dc[col].astype(str)).all():
                return False, float("inf"), f"string mismatch in {col}"
    return bool(max_diff <= DET_TOL), max_diff, "OK"


def compare_in_domain_opt(prod_path, clean_path, flag_col, val_col):
    dp = pd.read_csv(prod_path)
    dc = pd.read_csv(clean_path)
    sp = dp[dp[flag_col]].reset_index(drop=True)
    sc = dc[dc[flag_col]].reset_index(drop=True)
    if len(sp) != len(sc):
        return False, float("inf"), f"row count mismatch {len(sp)} vs {len(sc)}"
    if len(sp) == 0:
        return True, 0.0, "OK"
    a = sp[val_col].to_numpy(dtype=np.float64)
    b = sc[val_col].to_numpy(dtype=np.float64)
    diff = float(np.max(np.abs(a - b)))
    viol_same = bool((sp["violated"].astype(bool) == sc["violated"].astype(bool)).all())
    ok = math.isfinite(diff) and (diff <= OPT_IN_TOL) and viol_same
    return ok, diff, "OK" if ok else f"diff={diff:.3e} viol_same={viol_same}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-parts", required=True)
    ap.add_argument("--clean-parts", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    all_ok = True
    all_disjoint = True
    max_det_diff = 0.0
    max_adv_in_diff = 0.0
    max_cor_in_diff = 0.0
    max_peak_diff = 0.0
    verdict_changes = 0
    prod_nodes = {}
    clean_nodes = {}

    for q in CE_QS:
        with open(os.path.join(args.prod_parts, f"shard_q{q}.json"), "r", encoding="utf-8") as fh:
            sp = json.load(fh)
        with open(os.path.join(args.clean_parts, f"shard_q{q}.json"), "r", encoding="utf-8") as fh:
            sc = json.load(fh)

        p_node = sp["slurm_node"]
        c_node = sc["slurm_node"]
        prod_nodes[str(q)] = p_node
        clean_nodes[str(q)] = c_node
        disjoint = p_node != c_node
        all_disjoint = all_disjoint and disjoint

        notes = []
        ok_ex, d_ex, n_ex = compare_deterministic_csv(
            os.path.join(args.prod_parts, f"shard_q{q}_exact.csv"),
            os.path.join(args.clean_parts, f"shard_q{q}_exact.csv"),
        )
        ok_rn, d_rn, n_rn = compare_deterministic_csv(
            os.path.join(args.prod_parts, f"shard_q{q}_random.csv"),
            os.path.join(args.clean_parts, f"shard_q{q}_random.csv"),
        )
        ok_ad, d_ad, n_ad = compare_in_domain_opt(
            os.path.join(args.prod_parts, f"shard_q{q}_adversarial.csv"),
            os.path.join(args.clean_parts, f"shard_q{q}_adversarial.csv"),
            "in_domain",
            "best_mp50",
        )
        ok_co, d_co, n_co = compare_in_domain_opt(
            os.path.join(args.prod_parts, f"shard_q{q}_corollary.csv"),
            os.path.join(args.clean_parts, f"shard_q{q}_corollary.csv"),
            "in_corollary_domain",
            "corollary_ratio_mp50",
        )
        if not ok_ex:
            notes.append(f"exact:{n_ex}")
        if not ok_rn:
            notes.append(f"random:{n_rn}")
        if not ok_ad:
            notes.append(f"adv_in:{n_ad}")
        if not ok_co:
            notes.append(f"cor_in:{n_co}")

        p_viol = (
            sp["track2_in_domain_violations_main"]
            + sp["track2_in_domain_violations_rel"]
            + sp["track3_in_domain_violations"]
        )
        c_viol = (
            sc["track2_in_domain_violations_main"]
            + sc["track2_in_domain_violations_rel"]
            + sc["track3_in_domain_violations"]
        )
        if (p_viol != c_viol) or (sp["track0_all_pass"] != sc["track0_all_pass"]):
            verdict_changes += 1
            notes.append("verdict_change")

        shard_ok = disjoint and ok_ex and ok_rn and ok_ad and ok_co and (p_viol == c_viol) and (
            sp["track0_all_pass"] == sc["track0_all_pass"]
        )
        det_d = max(d_ex, d_rn)
        d_peak_main = abs(sp["track2_in_domain_max_main_ratio_mp50"] - sc["track2_in_domain_max_main_ratio_mp50"])
        d_peak_rel = abs(sp["track2_in_domain_max_rel_ratio_mp50"] - sc["track2_in_domain_max_rel_ratio_mp50"])
        max_det_diff = max(max_det_diff, det_d)
        max_adv_in_diff = max(max_adv_in_diff, d_ad)
        max_cor_in_diff = max(max_cor_in_diff, d_co)
        max_peak_diff = max(max_peak_diff, d_peak_main, d_peak_rel)
        all_ok = all_ok and shard_ok

        rows.append(
            dict(
                q=q,
                prod_node=p_node,
                clean_node=c_node,
                nodes_disjoint=disjoint,
                exact_max_abs_diff=d_ex,
                random_max_abs_diff=d_rn,
                adv_in_domain_max_abs_diff=d_ad,
                cor_in_domain_max_abs_diff=d_co,
                prod_in_main_mp50=sp["track2_in_domain_max_main_ratio_mp50"],
                clean_in_main_mp50=sc["track2_in_domain_max_main_ratio_mp50"],
                abs_diff_peak_main=d_peak_main,
                prod_in_rel_mp50=sp["track2_in_domain_max_rel_ratio_mp50"],
                clean_in_rel_mp50=sc["track2_in_domain_max_rel_ratio_mp50"],
                abs_diff_peak_rel=d_peak_rel,
                prod_cor_ratio_mp50=sp["track3_in_domain_max_corollary_ratio_mp50"],
                clean_cor_ratio_mp50=sc["track3_in_domain_max_corollary_ratio_mp50"],
                prod_first_eta_above_5=sp["track4_first_eta_above_5"],
                clean_first_eta_above_5=sc["track4_first_eta_above_5"],
                prod_violations=p_viol,
                clean_violations=c_viol,
                status="REPRODUCED" if shard_ok else "MISMATCH",
                notes=";".join(notes) if notes else "OK",
            )
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "clean_export_check.csv"), index=False)

    summary = {
        "status": "REPRODUCED" if (all_ok and all_disjoint and verdict_changes == 0) else "FAILED",
        "export_commit": args.export_commit,
        "ce_shards_q": CE_QS,
        "ce_fraction": f"{len(CE_QS)}/23 ({100.0 * len(CE_QS) / 23.0:.1f}%)",
        "all_nodes_disjoint": all_disjoint,
        "prod_nodes": prod_nodes,
        "clean_nodes": clean_nodes,
        "deterministic_tolerance": DET_TOL,
        "in_domain_opt_tolerance": OPT_IN_TOL,
        "max_deterministic_abs_diff": max_det_diff,
        "max_in_domain_adv_abs_diff": max_adv_in_diff,
        "max_in_domain_cor_abs_diff": max_cor_in_diff,
        "max_shard_peak_abs_diff": max_peak_diff,
        "verdict_changes": verdict_changes,
    }
    with open(os.path.join(args.out, "clean_export_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(
        f"CLEAN_EXPORT status={summary['status']} disjoint={all_disjoint} "
        f"det_diff={max_det_diff:.3e} adv_in_diff={max_adv_in_diff:.3e} "
        f"cor_in_diff={max_cor_in_diff:.3e} peak_diff={max_peak_diff:.3e} "
        f"verdict_changes={verdict_changes}",
        flush=True,
    )
    if summary["status"] != "REPRODUCED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
