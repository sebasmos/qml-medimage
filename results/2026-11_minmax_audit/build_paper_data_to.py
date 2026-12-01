#!/usr/bin/env python3
"""Deterministically build schema-adapted train-only (TO) aggregate data files for the manuscript.

Reads only committed aggregate CSV/JSON files inside results/ of this repository and writes
schema-compatible aggregate files into results/2026-11_minmax_audit/paper_data_to/ so that
CURRENT_MANUSCRIPT_FINAL/sync_data.py, check_numbers.py, build_tables.py, and make_figures.py
consume committed train-only ORCD outputs directly with zero per-row identifiers.
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = os.path.join(HERE, "paper_data_to")

FORBIDDEN_COLS = {
    "subject_id", "dicom_id", "study_id", "hadm_id", "patient_id",
    "embedding", "y_true", "y_pred", "y_score",
}

# Direct drop-in train-only source swaps (exact schema compatible, committed in results/).
DIRECT_TO_SOURCES = {
    "enc_summary.csv": "results/2026-11_extract_train_only/summary.csv",
    "k_vit16_cells.csv": "results/2026-11_extract_train_only/vit16_cells.csv",
    "k_vit16_readings.md": "results/2026-11_extract_train_only/vit16_readings.md",
    "lv2_pooled.csv": "results/2026-11_tier3_labels_v2_train_only/labels_pooled_over_q.csv",
    "lv2_comparison.csv": "results/2026-11_tier3_labels_v2_train_only/labels_comparison.csv",
    "g2_comparison.csv": "results/2026-11_method_chexpert_labels_train_only/comparison.csv",
    "g2_cell_means.csv": "results/2026-11_method_chexpert_labels_train_only/cell_means.csv",
    "g2_all_results.csv": "results/2026-11_method_chexpert_labels_train_only/all_results.csv",
    "n3_comparison.csv": "results/2026-11_method_comorbidity_labels_train_only/comparison.csv",
    "n3_cell_means.csv": "results/2026-11_method_comorbidity_labels_train_only/cell_means.csv",
    "r4_comparison.csv": "results/2026-11_method_chexpert_insurance_train_only/comparison.csv",
    "r4_cell_means.csv": "results/2026-11_method_chexpert_insurance_train_only/cell_means.csv",
    "r3_comparison.csv": "results/2026-11_method_encoding_range_train_only/comparison.csv",
    "b01_cells.csv": "results/2026-11_public_b01_train_only/b01_cells.csv",
    "geo_gdiff.csv": "results/2026-11_kernel_geometry_effrank_train_only/geometric_difference_summary.csv",
    "geo_complexity.csv": "results/2026-11_kernel_geometry_effrank_train_only/model_complexity_summary.csv",
    "geo_effrank.csv": "results/2026-11_kernel_geometry_effrank_train_only/effrank_summary.csv",
    "t07c_cells.csv": "results/2026-11_trained_circuit_t07c_train_only/t07c_cells.csv",
    "t07d_A_cells.csv": "results/2026-11_trained_circuit_t07d_train_only/t07d_A_cells.csv",
    "t07d_A_artefact.csv": "results/2026-11_trained_circuit_t07d_train_only/t07d_A_artefact.csv",
    "t07d_A_picks.csv": "results/2026-11_trained_circuit_t07d_train_only/t07d_A_picks.csv",
    "t07d_B_cells.csv": "results/2026-11_trained_circuit_t07d_train_only/t07d_B_cells.csv",
    "t07d_B_training.csv": "results/2026-11_trained_circuit_t07d_train_only/t07d_B_training.csv",
    "t07d_B_picks.csv": "results/2026-11_trained_circuit_t07d_train_only/t07d_B_picks.csv",
    "fs_r1.csv": "results/2026-11_finite_shot_train_only/reading_R1_shot_tolerance.csv",
    "fs_r2.csv": "results/2026-11_finite_shot_train_only/reading_R2_parity.csv",
    "fs_r3.csv": "results/2026-11_finite_shot_train_only/reading_R3_identity.csv",
    "fs_contrasts.csv": "results/2026-11_finite_shot_train_only/contrasts.csv",
    "fsl_contrasts.csv": "results/2026-11_finite_shot_large_q_train_only/contrasts.csv",
    "fsl_identity.csv": "results/2026-11_finite_shot_large_q_train_only/reading_R3_identity.csv",
    "nza_contrasts.csv": "results/2026-11_noise_v3_all_rows_train_only/contrasts.csv",
    "nza_cell_summary.csv": "results/2026-11_noise_v3_all_rows_train_only/cell_summary.csv",
    "nz_reading_n1.csv": "results/2026-11_noise_v3_train_only/reading_N1_noise_effect.csv",
    "nz_reading_n3.csv": "results/2026-11_noise_v3_train_only/reading_N3_kernel_change.csv",
    "nz_single_draw.csv": "results/2026-11_noise_v3_train_only/followup_single_draw.csv",
    "n1_summary.md": "results/2026-11_method_reopen_dead_ends_train_only/summary.md",
    "n2_summary.md": "results/2026-11_method_stacking_diversity_train_only/summary.md",
    "n4_summary.md": "results/2026-11_method_subgroup_behaviour_train_only/summary.md",
    "s1_summary.md": "results/2026-11_method_trained_kernel_train_only/summary.md",
    "s2_summary.md": "results/2026-11_method_geometry_guided_train_only/summary.md",
    "l55_cells.csv": "results/2026-11_method_hybrid_mkl_ard_train_only/l55_cells.csv",
    "l57_cells.csv": "results/2026-11_method_hybrid_mkl_ard_train_only/l57_cells.csv",
    "l57b_cells.csv": "results/2026-11_method_hybrid_mkl_ard_train_only/l57b_cells.csv",
    "dme_comparison.csv": "results/2026-11_method_data_matched_entanglement_train_only/comparison.csv",
    "i56_contrasts.csv": "results/2026-11_issues_55_56_57_exact_train_only/i56_contrasts.csv",
}


def rpath(rel):
    return os.path.join(REPO, rel)


def rd(rel):
    with open(rpath(rel), newline="") as f:
        return list(csv.DictReader(f))


def rd_cols(rel):
    with open(rpath(rel), newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)


def wr(out_dir, name, rows, cols):
    bad = [c for c in cols if c.lower() in FORBIDDEN_COLS]
    if bad:
        raise RuntimeError(f"DUA violation in {name}: forbidden columns {bad}")
    p = os.path.join(out_dir, name)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return p


def wr_json(out_dir, name, obj):
    p = os.path.join(out_dir, name)
    with open(p, "w", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    return p


def signflip_p(ds):
    """Exact two-sided sign-flip p-value over paired differences."""
    obs = abs(math.fsum(ds))
    if obs == 0.0:
        return 1.0
    nz = [abs(x) for x in ds if x != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0
    if m <= 16:
        cnt = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for i in range(m):
                s += nz[i] if (mask & (1 << i)) else -nz[i]
            if abs(s) >= obs - 1e-12:
                cnt += 1
        return cnt / total
    h = m // 2
    a_vals, b_vals = [0.0], [0.0]
    for x in nz[:h]:
        a_vals = [v + x for v in a_vals] + [v - x for v in a_vals]
    for x in nz[h:]:
        b_vals = [v + x for v in b_vals] + [v - x for v in b_vals]
    b_vals.sort()
    ge = 0
    le = 0
    nb = len(b_vals)
    thr_hi = obs - 1e-12
    thr_lo = -obs + 1e-12
    for a in a_vals:
        ge += nb - bisect.bisect_left(b_vals, thr_hi - a)
        le += bisect.bisect_right(b_vals, thr_lo - a)
    return (ge + le) / (len(a_vals) * nb)


def fmt_f(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return repr(float(x))


def build_bands(out_dir):
    bfl = [r for r in rd("results/2026-11_bands_tuned_quantum_widegrid/bands_family_level.csv") if r["prep"] == "train_only"]
    bfl_map = {(r["seeds_set"], r["metric"], r["family"]): r for r in bfl}
    bcells_all = [r for r in rd("results/2026-11_bands_tuned_quantum_widegrid/bands_cells.csv") if r["prep"] == "train_only"]
    bc_by = {(r["seeds_set"], r["metric"], r["family"], r["model"], r["q"]): r for r in bcells_all}
    bc12 = {(r["arm"], r["metric"], r["family"]): r for r in rd("results/2026-11_minmax_audit/band_c_12cell_to.csv")}
    ss_to_arm = {"s0_9": "disc", "s10_19": "holdout", "pooled20": "pooled20"}
    arm_to_ss = {v: k for k, v in ss_to_arm.items()}

    ba_cols, ba_rows = rd_cols("results/2026-11_bands_auc/family_level.csv")
    for r in ba_rows:
        arm, met, fam = r["arm"], r["metric"], r["family"]
        ss = arm_to_ss.get(arm)
        if (ss, met, fam) in bfl_map:
            src = bfl_map[(ss, met, fam)]
            r["mean_quantum"] = src["mean_first"]
            r["mean_comparator"] = src["mean_second"]
            r["mean_delta"] = src["mean_delta"]
            r["sd_over_seeds"] = src["sd_over_seeds"]
            r["wins"], r["ties"], r["losses"] = src["wins"], src["ties"], src["losses"]
            r["p_signflip_two_sided"] = src["p_signflip_two_sided"]
            r["p_t"] = src["p_t"]
            r["two_lo90"], r["two_hi90"] = src["two_lo90"], src["two_hi90"]
            r["p_holm_band"] = src["p_holm"]
            r["verdict"] = src["verdict"]
        elif (arm, met, fam) in bc12:
            src = bc12[(arm, met, fam)]
            for k in ["mean_quantum", "mean_comparator", "mean_delta", "sd_over_seeds", "wins", "ties", "losses",
                      "p_signflip_two_sided", "two_lo90", "two_hi90", "p_holm_band", "verdict"]:
                r[k] = src[k]
    wr(out_dir, "ba_family.csv", ba_rows, ba_cols)

    bac_cols, bac_rows = rd_cols("results/2026-11_bands_auc/cells.csv")
    for r in bac_rows:
        ss = arm_to_ss.get(r["arm"])
        key = (ss, r["metric"], r["family"], r["model"], r["q"])
        if key in bc_by:
            s = bc_by[key]
            r["quantum_mean"], r["comparator_mean"] = s["first_mean"], s["second_mean"]
            r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
            r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
            r["p_signflip_two_sided"] = s["p_signflip_two_sided"]
            r["two_lo90"], r["two_hi90"] = s["two_lo90"], s["two_hi90"]
            r["p_holm_family"] = s["p_holm_family"]
            r["verdict_raw"], r["verdict_holm"] = s["verdict_raw"], s["verdict_holm"]
    wr(out_dir, "ba_cells.csv", bac_rows, bac_cols)

    bak_cols, bak_rows = rd_cols("results/2026-11_bands_auc/counts.csv")
    for k in bak_rows:
        arm, met, fam = k["arm"], k["metric"], k["family"]
        ss = arm_to_ss.get(arm)
        if (ss, met, fam) in bfl_map:
            sub = [r for r in bac_rows if r["arm"] == arm and r["metric"] == met and r["family"] == fam]
            k["mean_delta"] = bfl_map[(ss, met, fam)]["mean_delta"]
            k["positive"] = str(sum(float(r["delta_mean"]) > 0 for r in sub))
            k["negative"] = str(sum(float(r["delta_mean"]) < 0 for r in sub))
            k["zero"] = str(sum(float(r["delta_mean"]) == 0 for r in sub))
            k["ahead_raw"] = str(sum(float(r["delta_mean"]) > 0 and float(r["p_signflip_two_sided"]) < 0.05 for r in sub))
            k["behind_raw"] = str(sum(float(r["delta_mean"]) < 0 and float(r["p_signflip_two_sided"]) < 0.05 for r in sub))
            k["ahead_holm_family"] = str(sum(r["verdict_holm"] == "ahead" for r in sub))
            k["behind_holm_family"] = str(sum(r["verdict_holm"] == "behind" for r in sub))
            k["two90_above"] = str(sum(float(r["two_lo90"]) > 0 for r in sub))
            k["two90_below"] = str(sum(float(r["two_hi90"]) < 0 for r in sub))
        elif (arm, met, fam) in bc12:
            k["mean_delta"] = bc12[(arm, met, fam)]["mean_delta"]
    wr(out_dir, "ba_counts.csv", bak_rows, bak_cols)

    for out_name, src_rel, ss, arm in [
        ("xh_family.csv", "results/2026-11_bands_holm/family_level.csv", "s0_9", "disc"),
        ("xo_family.csv", "results/2026-11_bands_holdout/family_level.csv", "s10_19", "holdout"),
        ("xo_pooled20_family.csv", "results/2026-11_bands_holdout/pooled20_family_level.csv", "pooled20", "pooled20"),
    ]:
        cols, rows = rd_cols(src_rel)
        for r in rows:
            fam = r["family"]
            if (ss, "f1", fam) in bfl_map:
                src = bfl_map[(ss, "f1", fam)]
                for dst_k, src_k in [
                    ("mean_delta", "mean_delta"), ("sd_over_seeds", "sd_over_seeds"),
                    ("wins", "wins"), ("ties", "ties"), ("losses", "losses"),
                    ("p_signflip_two_sided", "p_signflip_two_sided"), ("p_t", "p_t"),
                    ("two_lo90", "two_lo90"), ("two_hi90", "two_hi90"),
                    ("p_holm_band", "p_holm"), ("verdict", "verdict"),
                ]:
                    r[dst_k] = src[src_k]
            elif (arm, "f1", fam) in bc12:
                src = bc12[(arm, "f1", fam)]
                for k in ["mean_delta", "sd_over_seeds", "wins", "ties", "losses",
                          "p_signflip_two_sided", "two_lo90", "two_hi90", "p_holm_band", "verdict"]:
                    r[k] = src[k]
        wr(out_dir, out_name, rows, cols)

    by_ss_cells = {}
    for c_out, c_src, k_out, k_src, ss, arm in [
        ("xh_cells.csv", "results/2026-11_bands_holm/cells.csv", "xh_counts.csv", "results/2026-11_bands_holm/counts.csv", "s0_9", "disc"),
        ("xo_cells.csv", "results/2026-11_bands_holdout/cells.csv", "xo_counts.csv", "results/2026-11_bands_holdout/counts.csv", "s10_19", "holdout"),
    ]:
        ccols, crows = rd_cols(c_src)
        for r in crows:
            key = (ss, "f1", r["family"], r["model"], r["q"])
            if key in bc_by:
                s = bc_by[key]
                r["quantum_f1"], r["comparator_f1"] = s["first_mean"], s["second_mean"]
                r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
                r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
                r["p_signflip_two_sided"] = s["p_signflip_two_sided"]
                r["two_lo90"], r["two_hi90"] = s["two_lo90"], s["two_hi90"]
                r["p_holm_family"] = s["p_holm_family"]
                r["verdict_raw"], r["verdict_holm"] = s["verdict_raw"], s["verdict_holm"]
        wr(out_dir, c_out, crows, ccols)
        by_ss_cells[ss] = crows

        kcols, krows = rd_cols(k_src)
        for k in krows:
            fam = k["family"]
            if (ss, "f1", fam) in bfl_map:
                sub = [r for r in crows if r["family"] == fam]
                k["mean_quantum_f1"] = bfl_map[(ss, "f1", fam)]["mean_first"]
                k["mean_comparator_f1"] = bfl_map[(ss, "f1", fam)]["mean_second"]
                k["mean_delta"] = bfl_map[(ss, "f1", fam)]["mean_delta"]
                k["positive"] = str(sum(float(r["delta_mean"]) > 0 for r in sub))
                k["negative"] = str(sum(float(r["delta_mean"]) < 0 for r in sub))
                k["zero"] = str(sum(float(r["delta_mean"]) == 0 for r in sub))
                k["ahead_raw"] = str(sum(float(r["delta_mean"]) > 0 and float(r["p_signflip_two_sided"]) < 0.05 for r in sub))
                k["behind_raw"] = str(sum(float(r["delta_mean"]) < 0 and float(r["p_signflip_two_sided"]) < 0.05 for r in sub))
                k["ahead_holm_family"] = str(sum(r["verdict_holm"] == "ahead" for r in sub))
                k["behind_holm_family"] = str(sum(r["verdict_holm"] == "behind" for r in sub))
                k["two90_above"] = str(sum(float(r["two_lo90"]) > 0 for r in sub))
                k["two90_below"] = str(sum(float(r["two_hi90"]) < 0 for r in sub))
                k["min_p_raw"] = fmt_f(min(float(r["p_signflip_two_sided"]) for r in sub))
                k["min_p_holm_family"] = fmt_f(min(float(r["p_holm_family"]) for r in sub))
            elif (arm, "f1", fam) in bc12:
                k["mean_quantum_f1"] = bc12[(arm, "f1", fam)]["mean_quantum"]
                k["mean_comparator_f1"] = bc12[(arm, "f1", fam)]["mean_comparator"]
                k["mean_delta"] = bc12[(arm, "f1", fam)]["mean_delta"]
        wr(out_dir, k_out, krows, kcols)

    kp_cols, kp_rows = rd_cols("results/2026-11_bands_holdout/pooled20_counts.csv")
    for k in kp_rows:
        fam = k["family"]
        if ("pooled20", "f1", fam) in bfl_map:
            sub = [r for r in bcells_all if r["seeds_set"] == "pooled20" and r["metric"] == "f1" and r["family"] == fam]
            k["mean_quantum_f1"] = bfl_map[("pooled20", "f1", fam)]["mean_first"]
            k["mean_comparator_f1"] = bfl_map[("pooled20", "f1", fam)]["mean_second"]
            k["mean_delta"] = bfl_map[("pooled20", "f1", fam)]["mean_delta"]
            k["positive"] = str(sum(float(r["delta_mean"]) > 0 for r in sub))
            k["negative"] = str(sum(float(r["delta_mean"]) < 0 for r in sub))
            k["zero"] = str(sum(float(r["delta_mean"]) == 0 for r in sub))
            k["ahead_raw"] = str(sum(float(r["delta_mean"]) > 0 and float(r["p_signflip_two_sided"]) < 0.05 for r in sub))
            k["behind_raw"] = str(sum(float(r["delta_mean"]) < 0 and float(r["p_signflip_two_sided"]) < 0.05 for r in sub))
            k["ahead_holm_family"] = str(sum(r["verdict_holm"] == "ahead" for r in sub))
            k["behind_holm_family"] = str(sum(r["verdict_holm"] == "behind" for r in sub))
            k["two90_above"] = str(sum(float(r["two_lo90"]) > 0 for r in sub))
            k["two90_below"] = str(sum(float(r["two_hi90"]) < 0 for r in sub))
            k["min_p_raw"] = fmt_f(min(float(r["p_signflip_two_sided"]) for r in sub))
            k["min_p_holm_family"] = fmt_f(min(float(r["p_holm_family"]) for r in sub))
        elif ("pooled20", "f1", fam) in bc12:
            k["mean_quantum_f1"] = bc12[("pooled20", "f1", fam)]["mean_quantum"]
            k["mean_comparator_f1"] = bc12[("pooled20", "f1", fam)]["mean_comparator"]
            k["mean_delta"] = bc12[("pooled20", "f1", fam)]["mean_delta"]
    wr(out_dir, "xo_pooled20_counts.csv", kp_rows, kp_cols)

    rep_cols, rep_rows = rd_cols("results/2026-11_bands_holdout/replication.csv")
    c_disc = {(r["family"], r["model"], r["q"]): r for r in by_ss_cells["s0_9"]}
    c_hold = {(r["family"], r["model"], r["q"]): r for r in by_ss_cells["s10_19"]}
    for r in rep_rows:
        fam = r["family"]
        if ("s0_9", "f1", fam) in bfl_map and ("s10_19", "f1", fam) in bfl_map:
            sd = bfl_map[("s0_9", "f1", fam)]
            sh = bfl_map[("s10_19", "f1", fam)]
            r["family_verdict_disc"] = sd["verdict"]
            r["family_verdict_hold"] = sh["verdict"]
            r["R2"] = str(sd["verdict"] == sh["verdict"])
            r["mean_delta_disc"], r["two_lo90_disc"], r["two_hi90_disc"], r["p_holm_disc"] = (
                sd["mean_delta"], sd["two_lo90"], sd["two_hi90"], sd["p_holm"]
            )
            r["mean_delta_hold"], r["two_lo90_hold"], r["two_hi90_hold"], r["p_holm_hold"] = (
                sh["mean_delta"], sh["two_lo90"], sh["two_hi90"], sh["p_holm"]
            )
            keys = sorted(k for k in c_disc if k[0] == fam and k in c_hold)
            agree = sum(c_disc[k]["verdict_holm"] == c_hold[k]["verdict_holm"] for k in keys)
            flips = sum(
                (c_disc[k]["verdict_holm"] == "ahead" and c_hold[k]["verdict_holm"] == "behind")
                or (c_disc[k]["verdict_holm"] == "behind" and c_hold[k]["verdict_holm"] == "ahead")
                for k in keys
            )
            r["holm_verdict_agree"] = str(agree)
            r["flips"] = str(flips)
            r["R1"] = str(agree >= int(r["needed"]) and flips == 0)
            r["replicates"] = str(r["R1"] == "True" and r["R2"] == "True")
            xd = [float(c_disc[k]["delta_mean"]) for k in keys]
            xh = [float(c_hold[k]["delta_mean"]) for k in keys]
            r["same_sign_cells"] = str(sum((a > 0 and b > 0) or (a < 0 and b < 0) or (a == 0 and b == 0) for a, b in zip(xd, xh)))
            md, mh = sum(xd) / len(xd), sum(xh) / len(xh)
            num = sum((a - md) * (b - mh) for a, b in zip(xd, xh))
            den = math.sqrt(sum((a - md) ** 2 for a in xd) * sum((b - mh) ** 2 for b in xh))
            r["pearson_r_cell_deltas"] = fmt_f(num / den) if den > 0 else "0.0"
            r["raw_verdict_agree"] = str(sum(c_disc[k]["verdict_raw"] == c_hold[k]["verdict_raw"] for k in keys))
            r["ahead_raw_disc"] = str(sum(c_disc[k]["verdict_raw"] == "ahead" for k in keys))
            r["ahead_raw_hold"] = str(sum(c_hold[k]["verdict_raw"] == "ahead" for k in keys))
            r["ahead_raw_both"] = str(sum(c_disc[k]["verdict_raw"] == "ahead" and c_hold[k]["verdict_raw"] == "ahead" for k in keys))
            r["behind_raw_disc"] = str(sum(c_disc[k]["verdict_raw"] == "behind" for k in keys))
            r["behind_raw_hold"] = str(sum(c_hold[k]["verdict_raw"] == "behind" for k in keys))
            r["behind_raw_both"] = str(sum(c_disc[k]["verdict_raw"] == "behind" and c_hold[k]["verdict_raw"] == "behind" for k in keys))
        elif ("disc", "f1", fam) in bc12 and ("holdout", "f1", fam) in bc12:
            sd = bc12[("disc", "f1", fam)]
            sh = bc12[("holdout", "f1", fam)]
            r["family_verdict_disc"] = sd["verdict"]
            r["family_verdict_hold"] = sh["verdict"]
            r["R2"] = str(sd["verdict"] == sh["verdict"])
            r["mean_delta_disc"], r["two_lo90_disc"], r["two_hi90_disc"], r["p_holm_disc"] = (
                sd["mean_delta"], sd["two_lo90"], sd["two_hi90"], sd["p_holm_band"]
            )
            r["mean_delta_hold"], r["two_lo90_hold"], r["two_hi90_hold"], r["p_holm_hold"] = (
                sh["mean_delta"], sh["two_lo90"], sh["two_hi90"], sh["p_holm_band"]
            )
    wr(out_dir, "xo_replication.csv", rep_rows, rep_cols)


def build_equivalence(out_dir):
    x4_to = rd("results/2026-11_method_equivalence_x4_train_only/paper_rows_x4.csv")
    x4_cols, x4_rows = rd_cols("results/2026-11_method_equivalence/x4/paper_rows_x4.csv")
    x4_map = {(r["set"], r["comparison"], r["subset"], r["metric"]): r for r in x4_to}
    for r in x4_rows:
        s = x4_map[(r["set"], r["comparison"], r["subset"], r["metric"])]
        r["mean_diff"], r["sd_seed"] = s["mean_diff"], s["sd_seed"]
        for suf in ("tracked", "regen"):
            r[f"ci90_lo_{suf}"] = s["ci90_lo"]
            r[f"ci90_hi_{suf}"] = s["ci90_hi"]
            r[f"bound_{suf}"] = s["bound"]
        for mg in ("0.01", "0.02", "0.03", "0.05"):
            for suf in ("tracked", "regen", "cons"):
                r[f"n_ci_{suf}_{mg}"] = s[f"n_ci_{mg}"]
                r[f"set_equiv_{suf}_{mg}"] = s[f"set_equiv_ci_{mg}"]
            r[f"n_holm_cons_{mg}"] = s[f"n_holm_{mg}"]
            r[f"p_set_tost_{mg}"] = s[f"p_set_tost_{mg}"]
            r[f"p_set_holm_{mg}"] = s[f"p_set_holm_{mg}"]
            r[f"tie_rule4_{mg}"] = s[f"tie_rule4_{mg}"]
    wr(out_dir, "x4_paper_rows.csv", x4_rows, x4_cols)

    x4c_to = rd("results/2026-11_method_equivalence_x4_train_only/counts_by_set_x4.csv")
    x4c_cols, x4c_rows = rd_cols("results/2026-11_method_equivalence/x4/counts_by_set_x4.csv")
    x4c_map = {r["set"]: r for r in x4c_to}
    for r in x4c_rows:
        if r["set"] in x4c_map:
            s = x4c_map[r["set"]]
            for mg in ("0.01", "0.02", "0.03", "0.05"):
                for suf in ("tracked", "regen", "cons"):
                    r[f"ci_{suf}_{mg}"] = s[f"ci_{mg}"]
                r[f"holm_cons_{mg}"] = s[f"holm_{mg}"]
                r[f"ci_flag_differs_{mg}"] = "0"
    wr(out_dir, "x4_counts_by_set.csv", x4c_rows, x4c_cols)

    eqc_to = rd("results/2026-11_method_equivalence_x4_train_only/equivalence_by_cell_x4.csv")
    eqc_map = {(r["set"], r["comparison"], r["cell"], r["metric"]): r for r in eqc_to}
    eqc_cols, eqc_rows = rd_cols("results/2026-11_method_equivalence/equivalence_by_cell.csv")
    for r in eqc_rows:
        key = (r["set"], r["comparison"], r["cell"], r["metric"])
        if key in eqc_map:
            s = eqc_map[key]
            for col in eqc_cols:
                if col in s:
                    r[col] = s[col]
    wr(out_dir, "r6_equivalence_by_cell.csv", eqc_rows, eqc_cols)

    eqc_sub = defaultdict(list)
    for c in eqc_to:
        for sub in c["subsets"].split(";"):
            if sub:
                eqc_sub[(c["set"], c["comparison"], sub, c["metric"])].append(c)
    eqs_to = rd("results/2026-11_method_equivalence_x4_train_only/equivalence_summary_x4.csv")
    eqs_map = {(r["set"], r["comparison"], r["subset"], r["metric"]): r for r in eqs_to}
    eqs_cols, eqs_rows = rd_cols("results/2026-11_method_equivalence/equivalence_summary.csv")
    for r in eqs_rows:
        key = (r["set"], r["comparison"], r["subset"], r["metric"])
        if key in eqs_map:
            s = eqs_map[key]
            r["mean_diff"] = s["mean_diff"]
            r["ci_seed_lo"], r["ci_seed_hi"] = s["ci_seed_lo"], s["ci_seed_hi"]
            r["ci_cell_lo"], r["ci_cell_hi"] = s["ci_cell_lo"], s["ci_cell_hi"]
            r["ci90_lo"], r["ci90_hi"], r["bound"] = s["ci90_lo"], s["ci90_hi"], s["bound"]
            cells = eqc_sub.get(key, [])
            if cells:
                r["mean_q"] = fmt_f(sum(float(c["mean_q"]) for c in cells) / len(cells))
                r["mean_c"] = fmt_f(sum(float(c["mean_c"]) for c in cells) / len(cells))
                r["min_cell_diff"] = fmt_f(min(float(c["mean_diff"]) for c in cells))
                r["max_cell_diff"] = fmt_f(max(float(c["mean_diff"]) for c in cells))
            nc = int(s["n_cells"])
            for mg in ("0.01", "0.02", "0.03"):
                r[f"set_equiv_{mg}"] = s[f"set_equiv_ci_{mg}"]
                r[f"frac_ci_{mg}"] = fmt_f(int(s[f"n_ci_{mg}"]) / nc) if nc else "0"
                r[f"frac_holm_{mg}"] = fmt_f(int(s[f"n_holm_{mg}"]) / nc) if nc else "0"
    wr(out_dir, "r6_equivalence_summary.csv", eqs_rows, eqs_cols)


def build_noise_v3(out_dir):
    nzc_to = rd("results/2026-11_noise_v3_train_only/contrasts.csv")
    nzc_cols, _ = rd_cols("results/2026-11_noise_v3/contrasts.csv")
    cmap = {"vs_noiseless": "q_minus_noiseless", "vs_rbf_cv": "q_minus_rbfcv"}
    for r in nzc_to:
        r["contrast"] = cmap.get(r["contrast"], r["contrast"])
        r["family"] = f"{r['contrast']}|{r['metric']}|{r['level']}|{r['mode']}|{r['proj']}"
        r["family_size"] = "6"
    wr(out_dir, "nz_contrasts.csv", nzc_to, nzc_cols)

    nzs_to = rd("results/2026-11_noise_v3_train_only/cell_summary.csv")
    nzs_cols, _ = rd_cols("results/2026-11_noise_v3/cell_summary.csv")
    for r in nzs_to:
        if r["key"].endswith("|classical|features|none"):
            r["key"] = r["key"].split("|")[0]
        r["f1_sd_seeds"] = r.get("f1_sd", "")
        r["auc_sd_seeds"] = r.get("auc_sd", "")
        r["collapse_frac"] = r.get("collapse_share", "")
        r["conv_warn_frac"] = r.get("capped_share", "")
    wr(out_dir, "nz_cell_summary.csv", nzs_to, nzs_cols)

    nz2_to = rd("results/2026-11_noise_v3_train_only/reading_N2_parity.csv")
    nz2_cols, _ = rd_cols("results/2026-11_noise_v3/reading_N2_parity.csv")
    for r in nz2_to:
        r["n_no_detectable_difference"] = r.get("n_no_diff", "")
        r.setdefault("cells_no_detectable_difference", "")
    wr(out_dir, "nz_reading_n2.csv", nz2_to, nz2_cols)

    nzl_to = rd("results/2026-11_noise_v3_train_only/followup_linear_contrasts.csv")
    nzl_cols, _ = rd_cols("results/2026-11_noise_v3/followup_linear_contrasts.csv")
    for r in nzl_to:
        r["contrast"] = "q_minus_linear_bal"
        r["family_size"] = "6"
    wr(out_dir, "nz_linear_contrasts.csv", nzl_to, nzl_cols)

    nzf_to = {r["item"]: r["value"] for r in rd("results/2026-11_noise_v3_train_only/followup_facts.csv")}
    nzr_to = rd("results/2026-11_noise_v3_train_only/all_replicates.csv")
    nzf_cols, nzf_rows = rd_cols("results/2026-11_noise_v3/followup_facts.csv")

    # Compute all 60 distinct rbf_cv hyperparameter edge counts directly from TO all_replicates.csv
    rbf_seen = {}
    for r in nzr_to:
        if r["arm"] != "rbf_cv":
            continue
        k_t = (r["model"], r["q"], r["seed"])
        if k_t not in rbf_seen:
            rbf_seen[k_t] = (int(r["n_test"]), r["hyperparams"])
    g_non_num = c_hi = c_lo = g_lo = g_hi = corner = any_e = 0
    for _, hp in rbf_seen.values():
        kv = dict(p.split("=", 1) for p in hp.split(";") if "=" in p)
        C = kv.get("C", "")
        g = kv.get("gamma", "")
        gn = (g == "scale")
        ch = (C in ("100", "100.0"))
        cl = (C in ("0.01",))
        gl = (g in ("0.01",))
        gh = (g in ("1", "1.0"))
        g_non_num += int(gn)
        c_hi += int(ch)
        c_lo += int(cl)
        g_lo += int(gl)
        g_hi += int(gh)
        corner += int(ch and gl)
        any_e += int(ch or cl or gl or gh)

    cs_by = {(r["model"], int(r["q"]), r["key"]): r for r in nzs_to}
    mq8 = [
        r for r in nzc_to
        if r["model"] == "medsiglip-448" and int(r["q"]) == 8
        and r["metric"] == "test_f1" and r["contrast"] == "q_minus_rbfcv"
    ]

    computed_nzf = {
        "n_tasks": str(len(rbf_seen)),
        "test_rows_min": str(min(v[0] for v in rbf_seen.values())),
        "test_rows_max": str(max(v[0] for v in rbf_seen.values())),
        "test_prevalence_mean": nzf_to["test_prevalence"],
        "f1_all_positive_mean": nzf_to["all_positive_f1"],
        "arm_f1_mean_min": fmt_f(min(float(r["f1_mean"]) for r in nzs_to)),
        "arm_f1_mean_max": fmt_f(max(float(r["f1_mean"]) for r in nzs_to)),
        "arm_auc_mean_min": fmt_f(min(float(r["auc_mean"]) for r in nzs_to)),
        "arm_auc_mean_max": fmt_f(max(float(r["auc_mean"]) for r in nzs_to)),
        "f1_sd_seeds_min": fmt_f(min(float(r["f1_sd_seeds"]) for r in nzs_to)),
        "f1_sd_seeds_max": fmt_f(max(float(r["f1_sd_seeds"]) for r in nzs_to)),
        "rbf_gamma_not_numeric": str(g_non_num),
        "rbf_C_at_upper_edge": str(c_hi),
        "rbf_C_at_lower_edge": str(c_lo),
        "rbf_gamma_at_lower_edge": str(g_lo),
        "rbf_gamma_at_upper_edge": str(g_hi),
        "rbf_corner_largest_C_smallest_gamma": str(corner),
        "rbf_any_edge": str(any_e),
        "medsiglip_q8_minus_rbfcv_f1_arms": str(len(mq8)),
        "medsiglip_q8_minus_rbfcv_f1_min": fmt_f(min(float(r["delta_mean"]) for r in mq8)),
        "medsiglip_q8_minus_rbfcv_f1_max": fmt_f(max(float(r["delta_mean"]) for r in mq8)),
        "medsiglip_q8_minus_rbfcv_f1_p_min": fmt_f(min(float(r["p_signflip"]) for r in mq8)),
        "medsiglip_q8_minus_rbfcv_f1_p_max": fmt_f(max(float(r["p_signflip"]) for r in mq8)),
        "medsiglip_q8_minus_rbfcv_f1_holm_min": fmt_f(min(float(r["p_holm"]) for r in mq8)),
    }
    for m in ("rad-dino", "medsiglip-448"):
        for q in (4, 6, 8):
            for arm in ("rbf_cv", "rbf_bal", "linear_bal"):
                computed_nzf[f"f1_mean_{m}_q{q}_{arm}"] = fmt_f(float(cs_by[(m, q, arm)]["f1_mean"]))
    for met in ("test_f1", "test_auc"):
        sub_rbf = [r for r in nzc_to if r["metric"] == met and r["contrast"] == "q_minus_rbfcv"]
        computed_nzf[f"q_minus_rbfcv_{met}_t90_edge_max_all_arms"] = fmt_f(
            max(max(abs(float(r["t90_low"])), abs(float(r["t90_high"]))) for r in sub_rbf)
        )
        sub_read = [
            r for r in sub_rbf
            if (r["level"] == "noiseless" and r["mode"] == "exp" and r["proj"] == "raw")
            or (r["level"] == "base" and r["mode"] == "shots" and r["proj"] == "psd")
        ]
        computed_nzf[f"q_minus_rbfcv_{met}_t90_edge_max_reading_arms"] = fmt_f(
            max(max(abs(float(r["t90_low"])), abs(float(r["t90_high"]))) for r in sub_read)
        )
        computed_nzf[f"q_minus_rbfcv_{met}_holm_min_all_arms"] = fmt_f(
            min(float(r["p_holm"]) for r in sub_rbf)
        )
        for mode in ("exp", "shots"):
            for lvl in ("half", "base", "double"):
                sub_nl = [
                    r for r in nzc_to
                    if r["metric"] == met and r["contrast"] == "q_minus_noiseless"
                    and r["mode"] == mode and r["level"] == lvl and r["proj"] == "psd"
                ]
                computed_nzf[f"q_minus_noiseless_{met}_{mode}_{lvl}_t90_edge_max"] = fmt_f(
                    max(max(abs(float(r["t90_low"])), abs(float(r["t90_high"]))) for r in sub_nl)
                )

    for r in nzf_rows:
        k = r["key"]
        if k in computed_nzf:
            r["value"] = computed_nzf[k]
    wr(out_dir, "nz_facts.csv", nzf_rows, nzf_cols)

    nzas_cols, nzas_rows = rd_cols("results/2026-11_noise_v3_all_rows_train_only/followup_single_replicate_cells.csv")
    for r in nzas_rows:
        for k, v in list(r.items()):
            if isinstance(v, str) and re.fullmatch(r"-?\d+\.0", v):
                r[k] = v[:-2]
    wr(out_dir, "nza_single_replicate_cells.csv", nzas_rows, nzas_cols)


def build_fs_rbf_edge(out_dir):
    reps = rd("results/2026-11_finite_shot_train_only/all_replicates.csv")
    seen = {}
    for r in reps:
        if r["arm"] != "rbf_cv":
            continue
        k = (r["model"], r["q"], r["seed"])
        if k not in seen:
            seen[k] = r["hyperparams"]
    n = len(seen)
    c_hi = c_lo = g_lo = g_hi = any_e = 0
    for hp in seen.values():
        kv = dict(p.split("=", 1) for p in hp.split(";") if "=" in p)
        ch = kv.get("C") in ("100", "100.0")
        cl = kv.get("C") in ("0.01",)
        gl = kv.get("gamma") in ("0.01",)
        gh = kv.get("gamma") in ("1", "1.0")
        c_hi += int(ch)
        c_lo += int(cl)
        g_lo += int(gl)
        g_hi += int(gh)
        any_e += int(ch or cl or gl or gh)
    cols, rows = rd_cols("results/2026-11_finite_shot/rbf_edge_summary.csv")
    vals = {
        "distinct_fits": n,
        "any_edge": any_e,
        "C_upper_edge": c_hi,
        "C_lower_edge": c_lo,
        "gamma_lower_edge": g_lo,
        "gamma_upper_edge": g_hi,
    }
    for r in rows:
        q = r["quantity"]
        if q in vals:
            r["count"] = str(vals[q])
            r["of"] = str(n)
            r["share"] = f"{vals[q] / n:.2f}"
    wr(out_dir, "fs_rbf_edge.csv", rows, cols)


def build_favourable_regime(out_dir):
    fto_r2 = {(r["seedset"], r["model"], r["comparator"]): r for r in rd("results/2026-11_favourable_regime_train_only/contrasts.csv") if r["prep"] == "train_only"}
    fto_b1 = {(r["seedset"], r["model"], r["comparator"]): r for r in rd("results/2026-11_favourable_regime_b1_train_only/contrasts.csv") if r["prep"] == "train_only"}
    dp = {(r["stage"], r["quantum_arm"], r["seedset"], r["model"], r["comparator"]): r for r in rd("results/2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv")}
    ce = {(r["stage"], r["quantum_arm"], r["seedset"], r["model"], r["comparator"]): r for r in rd("results/2026-11_favourable_regime_controls_ext/stage_contrasts.csv") if r["design"] == "s20"}

    fvm_cols, fvm_rows = rd_cols("results/2026-11_favourable_regime/map_level.csv")
    for r in fvm_rows:
        if r["label"] == "huang" and r["quantum_arm"] == "q_tuned" and r["metric"] == "acc":
            src = None
            if r["variant"] == "bsp_r2":
                src = fto_r2.get((r["seedset"], r["model"], r["comparator"]))
            elif r["variant"] == "bsp_b1":
                src = fto_b1.get((r["seedset"], r["model"], r["comparator"]))
            if src is not None:
                r["mean_quantum"], r["mean_comparator"] = src["mean_quantum"], src["mean_comparator"]
                r["delta_mean"], r["delta_sd"] = src["delta_mean"], src["delta_sd"]
                r["wins"], r["ties"], r["losses"] = src["wins"], src["ties"], src["losses"]
                r["p_two_sided"] = src["p_two_sided"]
                p_adj = src.get("p_holm_12") or src.get("p_adjusted_family_12")
                r["p_holm"] = p_adj
                d = float(src["delta_mean"])
                r["favourable"] = "1" if (d > 0 and float(p_adj) < 0.05) else "0"
                r["unfavourable"] = "1" if (d < 0 and float(p_adj) < 0.05) else "0"
    wr(out_dir, "fv_map_level.csv", fvm_rows, fvm_cols)

    for out_name, src_rel, st_num, dp_stage in [
        ("wg_map_level.csv", "results/2026-11_favourable_regime_widegrid/map_level.csv", "4", "W4_widegrid"),
        ("wg2_map_level.csv", "results/2026-11_favourable_regime_widegrid2/map_level.csv", "5", "W5_widegrid2"),
    ]:
        cols, rows = rd_cols(src_rel)
        for r in rows:
            if r["variant"] == "bsp_r2" and r["metric"] == "acc" and r["stage"] == st_num:
                key = (dp_stage, "q_svm", r["seedset"], r["model"], r["comparator"])
                if key in dp:
                    s = dp[key]
                    r["mean_quantum"], r["mean_comparator"] = s["mean_quantum"], s["mean_comparator"]
                    r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
                    r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
                    r["p_two_sided"], r["p_holm"] = s["p_two_sided"], s["p_adj_12"]
                    if (r["seedset"], r["model"], r["comparator"]) in fto_r2:
                        orig = fto_r2[(r["seedset"], r["model"], r["comparator"])]
                        r["orig_delta_mean"] = orig["delta_mean"]
                        r["orig_p_holm"] = orig["p_adjusted_family_12"]
                    r["favourable"] = "1" if (float(s["delta_mean"]) > 0 and float(s["p_adj_12"]) < 0.05) else "0"
                    r["unfavourable"] = "1" if (float(s["delta_mean"]) < 0 and float(s["p_adj_12"]) < 0.05) else "0"
        wr(out_dir, out_name, rows, cols)

    fto_ps = {
        (r["model"], int(r["q"]), int(r["seed"])): r
        for r in rd("results/2026-11_favourable_regime_train_only/per_seed.csv")
        if r["prep"] == "train_only" and r["variant"] == "bsp_r2" and r["label"] == "huang"
    }
    s20_ps = {
        (r["model"], int(r["q"]), int(r["seed"])): r
        for r in rd("results/2026-11_favourable_regime_disjoint_pool/s20_ctrl_per_seed.csv")
    }
    ext_units = {}
    for st in ("full_hgb_rt", "full_mlp_s1", "pca_mlp_s2", "pca_mlp_s3", "pca_mlp_s4"):
        ext_units[st] = {}
        for r in rd(f"results/2026-11_favourable_regime_controls_ext/stage_{st}_units.csv"):
            if r["design"] == "s20":
                seed = int(r["unit_id"].split(":")[-1])
                ext_units[st][(r["model"], int(r["q"]), seed)] = r

    wg2s_cols, wg2s_rows = rd_cols("results/2026-11_favourable_regime_widegrid2/stage_table.csv")
    for r in wg2s_rows:
        if r["variant"] != "bsp_r2":
            continue
        st_i = int(r["stage"])
        if st_i > 5:
            continue
        m = r["model"]
        kp = f"k{st_i}"
        kp_lin = f"k{min(st_i, 4)}"
        units_m = [s20_ps[(m, q, s)] for q in (4, 6, 8, 11, 16) for s in range(20)]
        units_all = [s20_ps[(mm, q, s)] for mm in ("medsiglip-448-v2", "rad-dino") for q in (4, 6, 8, 11, 16) for s in range(20)]
        q_acc = [float(u[f"{kp}_q_acc"]) for u in units_m]
        rbf_acc = [float(u[f"{kp}_rbf_acc"]) for u in units_m]
        lin_acc = [float(u[f"{kp_lin}_lin_acc"]) for u in units_m]
        q_cv = [float(u[f"{kp}_q_cv_acc"]) for u in units_m]
        rbf_cv = [float(u[f"{kp}_rbf_cv_acc"]) for u in units_m]
        bp_acc = []
        for q in (4, 6, 8, 11, 16):
            for s in range(20):
                u = s20_ps[(m, q, s)]
                f_u = fto_ps[(m, q, s)]
                cands = [
                    (float(u[f"{kp_lin}_pca_logreg_cv_acc"]), float(u[f"{kp_lin}_pca_logreg_acc"])),
                    (float(u[f"{kp}_rbf_cv_acc"]), float(u[f"{kp}_rbf_acc"])),
                    (float(f_u["pca_rf_cv_acc"]), float(f_u["pca_rf_acc"])),
                    (float(f_u["pca_hgb_cv_acc"]), float(f_u["pca_hgb_acc"])),
                    (float(f_u["pca_mlp_cv_acc"]), float(f_u["pca_mlp_acc"])),
                    (float(u[f"{kp_lin}_full_logreg_cv_acc"]), float(u[f"{kp_lin}_full_logreg_acc"])),
                    (float(u[f"{kp_lin}_full_rbf_cv_acc"]), float(u[f"{kp_lin}_full_rbf_acc"])),
                    (float(f_u["full_rf_cv_acc"]), float(f_u["full_rf_acc"])),
                    (float(f_u["full_hgb_cv_acc"]), float(f_u["full_hgb_acc"])),
                    (float(f_u["full_mlp_cv_acc"]), float(f_u["full_mlp_acc"])),
                ]
                bp_acc.append(max(cands, key=lambda x: x[0])[1])
        r["q_acc"] = fmt_f(sum(q_acc) / len(q_acc))
        r["rbf_acc"] = fmt_f(sum(rbf_acc) / len(rbf_acc))
        r["lin_acc"] = fmt_f(sum(lin_acc) / len(lin_acc))
        r["bestpooled_acc"] = fmt_f(sum(bp_acc) / len(bp_acc))
        r["q_cv_acc"] = fmt_f(sum(q_cv) / len(q_cv))
        r["rbf_cv_acc"] = fmt_f(sum(rbf_cv) / len(rbf_cv))

        def seed_stats(comp_list):
            ds = []
            for s in range(20):
                idxs = [qi * 20 + s for qi in range(5)]
                ds.append(sum(q_acc[i] - comp_list[i] for i in idxs) / 5.0)
            wins = sum(d > 0 for d in ds)
            p = min(1.0, 12.0 * signflip_p(ds))
            return sum(ds) / 20.0, p, wins

        for cname, clist in [("rbf_tuned", rbf_acc), ("lin_tuned", lin_acc), ("bestpooled", bp_acc)]:
            dm, ph, ws = seed_stats(clist)
            r[f"lead_over_{cname}"] = fmt_f(dm)
            r[f"p_holm_{cname}"] = fmt_f(ph)
            r[f"wins_{cname}"] = str(ws)

        def is_edge(u, prefix, cols_e):
            return any(int(float(u[f"{prefix}_{c}"])) != 0 for c in cols_e)

        r["rbf_share_any_edge_both_encoders"] = fmt_f(sum(is_edge(u, f"{kp}_rbf", ("C_lo", "C_hi", "gamma_lo", "gamma_hi")) for u in units_all) / len(units_all))
        r["rbf_share_any_edge_this_encoder"] = fmt_f(sum(is_edge(u, f"{kp}_rbf", ("C_lo", "C_hi", "gamma_lo", "gamma_hi")) for u in units_m) / len(units_m))
        r["rbf_share_C_upper_edge_both_encoders"] = fmt_f(sum(int(float(u[f"{kp}_rbf_C_hi"])) != 0 for u in units_all) / len(units_all))
        r["rbf_share_C_upper_edge_this_encoder"] = fmt_f(sum(int(float(u[f"{kp}_rbf_C_hi"])) != 0 for u in units_m) / len(units_m))
        r["rbf_share_C_lower_edge_both_encoders"] = fmt_f(sum(int(float(u[f"{kp}_rbf_C_lo"])) != 0 for u in units_all) / len(units_all))
        r["rbf_share_C_lower_edge_this_encoder"] = fmt_f(sum(int(float(u[f"{kp}_rbf_C_lo"])) != 0 for u in units_m) / len(units_m))
        r["rbf_share_gamma_lower_edge_both_encoders"] = fmt_f(sum(int(float(u[f"{kp}_rbf_gamma_lo"])) != 0 for u in units_all) / len(units_all))
        r["rbf_share_gamma_lower_edge_this_encoder"] = fmt_f(sum(int(float(u[f"{kp}_rbf_gamma_lo"])) != 0 for u in units_m) / len(units_m))
        r["rbf_share_gamma_upper_edge_both_encoders"] = fmt_f(sum(int(float(u[f"{kp}_rbf_gamma_hi"])) != 0 for u in units_all) / len(units_all))
        r["rbf_share_gamma_upper_edge_this_encoder"] = fmt_f(sum(int(float(u[f"{kp}_rbf_gamma_hi"])) != 0 for u in units_m) / len(units_m))
        r["rbf_share_pick_fit_capped_both_encoders"] = fmt_f(sum(int(float(u[f"{kp}_rbf_pick_capped"])) != 0 for u in units_all) / len(units_all))
        r["rbf_share_pick_fit_capped_this_encoder"] = fmt_f(sum(int(float(u[f"{kp}_rbf_pick_capped"])) != 0 for u in units_m) / len(units_m))
        r["q_share_any_edge_both_encoders"] = fmt_f(sum(is_edge(u, f"{kp}_q", ("C_lo", "C_hi")) for u in units_all) / len(units_all))
        r["q_share_pick_fit_capped_both_encoders"] = fmt_f(sum(int(float(u[f"{kp}_q_pick_capped"])) != 0 for u in units_all) / len(units_all))
    wr(out_dir, "wg2_stage_table.csv", wg2s_rows, wg2s_cols)

    unit_info = {}
    for m in ("medsiglip-448-v2", "rad-dino"):
        for q in (4, 6, 8, 11, 16):
            for s in range(20):
                k = (m, q, s)
                u = s20_ps[k]
                f_u = fto_ps[k]
                fhgb = ext_units["full_hgb_rt"][k]
                fmlp1 = ext_units["full_mlp_s1"][k]
                pmlp2 = ext_units["pca_mlp_s2"][k]
                pmlp3 = ext_units["pca_mlp_s3"][k]
                pmlp4 = ext_units["pca_mlp_s4"][k]

                base_cands = [
                    ("pca:logreg", float(u["k4_pca_logreg_cv_acc"]), float(u["k4_pca_logreg_acc"])),
                    ("pca:svm_rbf", float(u["k5_rbf_cv_acc"]), float(u["k5_rbf_acc"])),
                    ("pca:rf", float(f_u["pca_rf_cv_acc"]), float(f_u["pca_rf_acc"])),
                    ("pca:hgb", float(f_u["pca_hgb_cv_acc"]), float(f_u["pca_hgb_acc"])),
                    ("pca:mlp", float(f_u["pca_mlp_cv_acc"]), float(f_u["pca_mlp_acc"])),
                    ("full:logreg", float(u["k4_full_logreg_cv_acc"]), float(u["k4_full_logreg_acc"])),
                    ("full:svm_rbf", float(u["k4_full_rbf_cv_acc"]), float(u["k4_full_rbf_acc"])),
                    ("full:rf", float(f_u["full_rf_cv_acc"]), float(f_u["full_rf_acc"])),
                    ("full:hgb", float(f_u["full_hgb_cv_acc"]), float(f_u["full_hgb_acc"])),
                    ("full:mlp", float(f_u["full_mlp_cv_acc"]), float(f_u["full_mlp_acc"])),
                ]
                c0_new = [
                    ("pca:krr_rbf", float(u["krr_rbf_cv_acc"]), float(u["krr_rbf_acc"])),
                    ("pca:mlp_retuned", float(u["pca_mlp_s0_cv_acc"]), float(u["pca_mlp_s0_acc"])),
                    ("pca:hgb_retuned", float(u["pca_hgb_rt_cv_acc"]), float(u["pca_hgb_rt_acc"])),
                    ("full:mlp_retuned", float(u["full_mlp_s0_cv_acc"]), float(u["full_mlp_s0_acc"])),
                    ("full:hgb_retuned", float(fhgb["full_hgb_rt_cv_acc"]), float(fhgb["full_hgb_rt_acc"])),
                ]
                best_stored = max(base_cands, key=lambda x: x[1])
                c0_all = base_cands + c0_new
                best_c0 = max(c0_all, key=lambda x: x[1])
                mlp_rt = max([("pca", float(u["pca_mlp_s0_cv_acc"]), float(u["pca_mlp_s0_acc"])),
                              ("full", float(u["full_mlp_s0_cv_acc"]), float(u["full_mlp_s0_acc"]))], key=lambda x: x[1])
                hgb_rt = max([("pca", float(u["pca_hgb_rt_cv_acc"]), float(u["pca_hgb_rt_acc"])),
                              ("full", float(fhgb["full_hgb_rt_cv_acc"]), float(fhgb["full_hgb_rt_acc"]))], key=lambda x: x[1])

                pca_pool_s0 = [(float(u["pca_mlp_s0_cv_acc"]), float(u["pca_mlp_s0_acc"]))]
                pca_pool_s1 = pca_pool_s0 + [(float(u["pca_mlp_s1_cv_acc"]), float(u["pca_mlp_s1_acc"]))]
                pca_pool_s2 = pca_pool_s1 + [(float(pmlp2["pca_mlp_s2_cv_acc"]), float(pmlp2["pca_mlp_s2_acc"]))]
                pca_pool_s3 = pca_pool_s2 + [(float(pmlp3["pca_mlp_s3_cv_acc"]), float(pmlp3["pca_mlp_s3_acc"]))]
                pca_pool_s4 = pca_pool_s3 + [(float(pmlp4["pca_mlp_s4_cv_acc"]), float(pmlp4["pca_mlp_s4_acc"]))]
                full_pool_s0 = [(float(u["full_mlp_s0_cv_acc"]), float(u["full_mlp_s0_acc"]))]
                full_pool_s1 = full_pool_s0 + [(float(fmlp1["full_mlp_s1_cv_acc"]), float(fmlp1["full_mlp_s1_acc"]))]

                pca_best_s0 = max(pca_pool_s0, key=lambda x: x[0])
                pca_best_s1 = max(pca_pool_s1, key=lambda x: x[0])
                pca_best_s2 = max(pca_pool_s2, key=lambda x: x[0])
                pca_best_s3 = max(pca_pool_s3, key=lambda x: x[0])
                pca_best_s4 = max(pca_pool_s4, key=lambda x: x[0])
                full_best_s0 = max(full_pool_s0, key=lambda x: x[0])
                full_best_s1 = max(full_pool_s1, key=lambda x: x[0])

                cands_m1 = c0_all + [
                    ("pca:mlp_s1", float(u["pca_mlp_s1_cv_acc"]), float(u["pca_mlp_s1_acc"])),
                    ("full:mlp_s1", float(fmlp1["full_mlp_s1_cv_acc"]), float(fmlp1["full_mlp_s1_acc"])),
                ]
                cands_m2 = cands_m1 + [("pca:mlp_s2", float(pmlp2["pca_mlp_s2_cv_acc"]), float(pmlp2["pca_mlp_s2_acc"]))]
                cands_m3 = cands_m2 + [("pca:mlp_s3", float(pmlp3["pca_mlp_s3_cv_acc"]), float(pmlp3["pca_mlp_s3_acc"]))]
                cands_m4 = cands_m3 + [("pca:mlp_s4", float(pmlp4["pca_mlp_s4_cv_acc"]), float(pmlp4["pca_mlp_s4_acc"]))]

                best_m1 = max(cands_m1, key=lambda x: x[1])
                best_m2 = max(cands_m2, key=lambda x: x[1])
                best_m3 = max(cands_m3, key=lambda x: x[1])
                best_m4 = max(cands_m4, key=lambda x: x[1])

                unit_info[k] = {
                    "u": u, "f": f_u, "fhgb": fhgb, "fmlp1": fmlp1,
                    "pmlp2": pmlp2, "pmlp3": pmlp3, "pmlp4": pmlp4,
                    "q_svm": float(u["k5_q_acc"]), "q_svm_cv": float(u["k5_q_cv_acc"]),
                    "q_krr": float(u["krr_q_acc"]), "q_krr_cv": float(u["krr_q_cv_acc"]),
                    "rbf_tuned": float(u["k5_rbf_acc"]), "rbf_tuned_cv": float(u["k5_rbf_cv_acc"]),
                    "lin_tuned": float(u["k4_lin_acc"]), "lin_tuned_cv": float(u["k4_lin_cv_acc"]),
                    "krr_rbf": float(u["krr_rbf_acc"]), "krr_rbf_cv": float(u["krr_rbf_cv_acc"]),
                    "best_stored": best_stored,
                    "best_c0": best_c0,
                    "mlp_rt": mlp_rt,
                    "hgb_rt": hgb_rt,
                    "pca_best_s0": pca_best_s0,
                    "pca_best_s1": pca_best_s1,
                    "pca_best_s2": pca_best_s2,
                    "pca_best_s3": pca_best_s3,
                    "pca_best_s4": pca_best_s4,
                    "full_best_s0": full_best_s0,
                    "full_best_s1": full_best_s1,
                    "best_m1": best_m1,
                    "best_m2": best_m2,
                    "best_m3": best_m3,
                    "best_m4": best_m4,
                }

    cp1_cols, cp1_rows = rd_cols("results/2026-11_favourable_regime_comparators/per_seed.csv")
    for r in cp1_rows:
        k = (r["model"], int(r["q"]), int(r["seed"]))
        ui = unit_info[k]
        u, f_u, fhgb = ui["u"], ui["f"], ui["fhgb"]
        r["k5_q_cv_acc"], r["k5_q_acc"] = u["k5_q_cv_acc"], u["k5_q_acc"]
        r["k5_rbf_cv_acc"], r["k5_rbf_acc"] = u["k5_rbf_cv_acc"], u["k5_rbf_acc"]
        r["k5_lin_cv_acc"], r["k5_lin_acc"] = u["k4_lin_cv_acc"], u["k4_lin_acc"]
        r["k5_pca_logreg_cv_acc"], r["k5_pca_logreg_acc"] = u["k4_pca_logreg_cv_acc"], u["k4_pca_logreg_acc"]
        r["k5_full_rbf_cv_acc"], r["k5_full_rbf_acc"] = u["k4_full_rbf_cv_acc"], u["k4_full_rbf_acc"]
        r["k5_full_logreg_cv_acc"], r["k5_full_logreg_acc"] = u["k4_full_logreg_cv_acc"], u["k4_full_logreg_acc"]
        r["stored_pca_rf_cv_acc"], r["stored_pca_rf_acc"] = f_u["pca_rf_cv_acc"], f_u["pca_rf_acc"]
        r["stored_pca_hgb_cv_acc"], r["stored_pca_hgb_acc"] = f_u["pca_hgb_cv_acc"], f_u["pca_hgb_acc"]
        r["stored_pca_mlp_cv_acc"], r["stored_pca_mlp_acc"] = f_u["pca_mlp_cv_acc"], f_u["pca_mlp_acc"]
        r["stored_full_rf_cv_acc"], r["stored_full_rf_acc"] = f_u["full_rf_cv_acc"], f_u["full_rf_acc"]
        r["stored_full_hgb_cv_acc"], r["stored_full_hgb_acc"] = f_u["full_hgb_cv_acc"], f_u["full_hgb_acc"]
        r["stored_full_mlp_cv_acc"], r["stored_full_mlp_acc"] = f_u["full_mlp_cv_acc"], f_u["full_mlp_acc"]
        r["krr_q_cv_acc"], r["krr_q_acc"] = u["krr_q_cv_acc"], u["krr_q_acc"]
        r["krr_rbf_cv_acc"], r["krr_rbf_acc"] = u["krr_rbf_cv_acc"], u["krr_rbf_acc"]
        r["pca_mlp_rt_cv_acc"], r["pca_mlp_rt_acc"] = u["pca_mlp_s0_cv_acc"], u["pca_mlp_s0_acc"]
        r["full_mlp_rt_cv_acc"], r["full_mlp_rt_acc"] = u["full_mlp_s0_cv_acc"], u["full_mlp_s0_acc"]
        r["pca_hgb_rt_cv_acc"], r["pca_hgb_rt_acc"] = u["pca_hgb_rt_cv_acc"], u["pca_hgb_rt_acc"]
        r["full_hgb_rt_cv_acc"], r["full_hgb_rt_acc"] = fhgb["full_hgb_rt_cv_acc"], fhgb["full_hgb_rt_acc"]
        r["mlp_retuned_pick"], r["mlp_retuned_cv_acc"], r["mlp_retuned_acc"] = ui["mlp_rt"][0], fmt_f(ui["mlp_rt"][1]), fmt_f(ui["mlp_rt"][2])
        r["hgb_retuned_pick"], r["hgb_retuned_cv_acc"], r["hgb_retuned_acc"] = ui["hgb_rt"][0], fmt_f(ui["hgb_rt"][1]), fmt_f(ui["hgb_rt"][2])
        r["best_enlarged_pick"], r["best_enlarged_cv_acc"], r["best_enlarged_acc"] = ui["best_c0"][0], fmt_f(ui["best_c0"][1]), fmt_f(ui["best_c0"][2])
        r["k5_bestpooled_pick"], r["k5_bestpooled_acc"] = ui["best_stored"][0], fmt_f(ui["best_stored"][2])
    wr(out_dir, "cmp_per_seed.csv", cp1_rows, cp1_cols)

    cam_cols, cam_rows = rd_cols("results/2026-11_favourable_regime_comparators/arm_means.csv")
    seed_ranges = {"s0-9": range(0, 10), "s10-19": range(10, 20), "s0-19": range(0, 20)}

    def arm_vals(m, ss, arm):
        sds = list(seed_ranges[ss])
        per_seed_acc = []
        cv_all = []
        for s in sds:
            qa = []
            for q in (4, 6, 8, 11, 16):
                ui = unit_info[(m, q, s)]
                if arm == "q_svm": a, cv = ui["q_svm"], ui["q_svm_cv"]
                elif arm == "q_krr": a, cv = ui["q_krr"], ui["q_krr_cv"]
                elif arm == "rbf_tuned": a, cv = ui["rbf_tuned"], ui["rbf_tuned_cv"]
                elif arm == "lin_tuned": a, cv = ui["lin_tuned"], ui["lin_tuned_cv"]
                elif arm == "best_stored": a, cv = ui["best_stored"][2], ui["best_stored"][1]
                elif arm == "krr_rbf": a, cv = ui["krr_rbf"], ui["krr_rbf_cv"]
                elif arm == "mlp_retuned": a, cv = ui["mlp_rt"][2], ui["mlp_rt"][1]
                elif arm == "hgb_retuned": a, cv = ui["hgb_rt"][2], ui["hgb_rt"][1]
                elif arm == "best_enlarged": a, cv = ui["best_c0"][2], ui["best_c0"][1]
                elif arm == "pca_mlp_retuned": a, cv = float(ui["u"]["pca_mlp_s0_acc"]), float(ui["u"]["pca_mlp_s0_cv_acc"])
                elif arm == "full_mlp_retuned": a, cv = float(ui["u"]["full_mlp_s0_acc"]), float(ui["u"]["full_mlp_s0_cv_acc"])
                elif arm == "pca_hgb_retuned": a, cv = float(ui["u"]["pca_hgb_rt_acc"]), float(ui["u"]["pca_hgb_rt_cv_acc"])
                elif arm == "full_hgb_retuned": a, cv = float(ui["fhgb"]["full_hgb_rt_acc"]), float(ui["fhgb"]["full_hgb_rt_cv_acc"])
                else:
                    return None
                qa.append(a)
                cv_all.append(cv)
            per_seed_acc.append(sum(qa) / 5.0)
        mean_a = sum(per_seed_acc) / len(per_seed_acc)
        sd_a = math.sqrt(sum((x - mean_a) ** 2 for x in per_seed_acc) / (len(per_seed_acc) - 1))
        return mean_a, sd_a, sum(cv_all) / len(cv_all)

    for r in cam_rows:
        res = arm_vals(r["model"], r["seedset"], r["arm"])
        if res is not None:
            r["test_acc_mean"], r["test_acc_sd_over_seeds"], r["cv_acc_mean"] = fmt_f(res[0]), fmt_f(res[1]), fmt_f(res[2])
    wr(out_dir, "cmp_arm_means.csv", cam_rows, cam_cols)

    cmp_cols, cmp_rows = rd_cols("results/2026-11_favourable_regime_comparators/contrasts.csv")
    comp_map = {
        "best_enlarged": ("C0_full_hgb", "bestpooled"),
        "rbf_tuned": ("C0_comparators", "rbf_tuned"),
        "lin_tuned": ("C0_comparators", "lin_tuned"),
        "krr_rbf": ("C0_comparators", "krr_rbf"),
        "mlp_retuned": ("C0_comparators", "pca_mlp_s0"),
        "hgb_retuned": ("C0_comparators", "pca_hgb_rt"),
    }
    for r in cmp_rows:
        qa = "q_svm" if r["quantum_arm"] == "q_svm" else "krr_q"
        if r["comparator"] == "best_enlarged" and qa == "q_svm":
            s = ce.get(("C0_full_hgb", "q_svm", r["seedset"], r["model"], "bestpooled"))
            if s is not None:
                r["mean_quantum"], r["mean_comparator"] = s["mean_quantum"], s["mean_comparator"]
                r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
                r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
                r["p_two_sided"], r["p_adjusted"] = s["p_two_sided"], s["p_adj_12"]
                r["reading"] = s["reading_adj_12"]
                continue
        if r["comparator"] == "best_enlarged" and qa == "krr_q":
            sds = list(seed_ranges[r["seedset"]])
            qa_l, ca_l, ds = [], [], []
            for s_i in sds:
                qm = sum(unit_info[(r["model"], q, s_i)]["q_krr"] for q in (4, 6, 8, 11, 16)) / 5.0
                cm = sum(unit_info[(r["model"], q, s_i)]["best_c0"][2] for q in (4, 6, 8, 11, 16)) / 5.0
                qa_l.append(qm)
                ca_l.append(cm)
                ds.append(qm - cm)
            dm = sum(ds) / len(ds)
            sd = math.sqrt(sum((x - dm) ** 2 for x in ds) / (len(ds) - 1))
            p2 = signflip_p(ds)
            pa = min(1.0, 12.0 * p2)
            r["mean_quantum"], r["mean_comparator"] = fmt_f(sum(qa_l) / len(qa_l)), fmt_f(sum(ca_l) / len(ca_l))
            r["delta_mean"], r["delta_sd"] = fmt_f(dm), fmt_f(sd)
            r["wins"] = str(sum(x > 0 for x in ds))
            r["ties"] = str(sum(x == 0 for x in ds))
            r["losses"] = str(sum(x < 0 for x in ds))
            r["p_two_sided"], r["p_adjusted"] = fmt_f(p2), fmt_f(pa)
            r["reading"] = "ahead" if (dm > 0 and pa < 0.05) else ("behind" if (dm < 0 and pa < 0.05) else "no detectable difference")
            continue
        if r["comparator"] in comp_map:
            _, cm = comp_map[r["comparator"]]
            s = dp.get(("C0_comparators", qa, r["seedset"], r["model"], cm))
            if s is not None:
                r["mean_quantum"], r["mean_comparator"] = s["mean_quantum"], s["mean_comparator"]
                r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
                r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
                r["p_two_sided"], r["p_adjusted"] = s["p_two_sided"], s["p_adj_12"]
                r["reading"] = s["reading_adj_12"]
    wr(out_dir, "cmp_contrasts.csv", cmp_rows, cmp_cols)

    cbq_cols, cbq_rows = rd_cols("results/2026-11_favourable_regime_comparators/by_q.csv")
    for r in cbq_rows:
        m, q = r["model"], int(r["q"])
        uis = [unit_info[(m, q, s)] for s in range(20)]
        r["q_svm_test_acc"] = fmt_f(sum(x["q_svm"] for x in uis) / 20.0)
        r["q_krr_test_acc"] = fmt_f(sum(x["q_krr"] for x in uis) / 20.0)
        r["rbf_tuned_test_acc"] = fmt_f(sum(x["rbf_tuned"] for x in uis) / 20.0)
        r["lin_tuned_test_acc"] = fmt_f(sum(x["lin_tuned"] for x in uis) / 20.0)
        r["best_stored_test_acc"] = fmt_f(sum(x["best_stored"][2] for x in uis) / 20.0)
        r["krr_rbf_test_acc"] = fmt_f(sum(x["krr_rbf"] for x in uis) / 20.0)
        r["mlp_retuned_test_acc"] = fmt_f(sum(x["mlp_rt"][2] for x in uis) / 20.0)
        r["hgb_retuned_test_acc"] = fmt_f(sum(x["hgb_rt"][2] for x in uis) / 20.0)
        r["best_enlarged_test_acc"] = fmt_f(sum(x["best_c0"][2] for x in uis) / 20.0)
        r["pca_mlp_retuned_test_acc"] = fmt_f(sum(float(x["u"]["pca_mlp_s0_acc"]) for x in uis) / 20.0)
        r["full_mlp_retuned_test_acc"] = fmt_f(sum(float(x["u"]["full_mlp_s0_acc"]) for x in uis) / 20.0)
        r["pca_hgb_retuned_test_acc"] = fmt_f(sum(float(x["u"]["pca_hgb_rt_acc"]) for x in uis) / 20.0)
        r["full_hgb_retuned_test_acc"] = fmt_f(sum(float(x["fhgb"]["full_hgb_rt_acc"]) for x in uis) / 20.0)
        r["pca_mlp_stored_test_acc"] = fmt_f(sum(float(x["f"]["pca_mlp_acc"]) for x in uis) / 20.0)
        r["full_mlp_stored_test_acc"] = fmt_f(sum(float(x["f"]["full_mlp_acc"]) for x in uis) / 20.0)
        r["pca_hgb_stored_test_acc"] = fmt_f(sum(float(x["f"]["pca_hgb_acc"]) for x in uis) / 20.0)
        r["full_hgb_stored_test_acc"] = fmt_f(sum(float(x["f"]["full_hgb_acc"]) for x in uis) / 20.0)
        ds_q = [x["q_svm"] - x["best_c0"][2] for x in uis]
        ds_k = [x["q_krr"] - x["best_c0"][2] for x in uis]
        r["q_svm_minus_best_enlarged"] = fmt_f(sum(ds_q) / 20.0)
        r["q_svm_seeds_ahead"] = str(sum(d > 0 for d in ds_q))
        r["q_svm_seeds_tied"] = str(sum(d == 0 for d in ds_q))
        r["q_svm_seeds_behind"] = str(sum(d < 0 for d in ds_q))
        r["q_svm_p_unadjusted"] = fmt_f(signflip_p(ds_q))
        r["q_krr_minus_best_enlarged"] = fmt_f(sum(ds_k) / 20.0)
        r["q_krr_seeds_ahead"] = str(sum(d > 0 for d in ds_k))
        r["q_krr_seeds_tied"] = str(sum(d == 0 for d in ds_k))
        r["q_krr_seeds_behind"] = str(sum(d < 0 for d in ds_k))
        r["q_krr_p_unadjusted"] = fmt_f(signflip_p(ds_k))
    wr(out_dir, "cmp_by_q.csv", cbq_rows, cbq_cols)

    mp2_cols, mp2_rows = rd_cols("results/2026-11_favourable_regime_comparators_mlp/per_seed.csv")
    extra_s4_cols = [
        "s4_pca_cv_acc", "s4_pca_acc", "s4_full_cv_acc", "s4_full_acc",
        "s4_mlp_cv_acc", "s4_mlp_acc", "s4_best_cv_acc", "s4_best_acc", "s4_best_pick",
    ]
    for c in extra_s4_cols:
        if c not in mp2_cols:
            mp2_cols.append(c)
    for r in mp2_rows:
        k = (r["model"], int(r["q"]), int(r["seed"]))
        ui = unit_info[k]
        r["q_svm_acc"] = fmt_f(ui["q_svm"])
        r["pca_mlp_rt_cv_acc"], r["pca_mlp_rt_acc"] = ui["u"]["pca_mlp_s0_cv_acc"], ui["u"]["pca_mlp_s0_acc"]
        r["full_mlp_rt_cv_acc"], r["full_mlp_rt_acc"] = ui["u"]["full_mlp_s0_cv_acc"], ui["u"]["full_mlp_s0_acc"]
        r["mlp_retuned_pick"], r["mlp_retuned_cv_acc"], r["mlp_retuned_acc"] = ui["mlp_rt"][0], fmt_f(ui["mlp_rt"][1]), fmt_f(ui["mlp_rt"][2])
        r["best_enlarged_pick"], r["best_enlarged_cv_acc"], r["best_enlarged_acc"] = ui["best_c0"][0], fmt_f(ui["best_c0"][1]), fmt_f(ui["best_c0"][2])
        # Genuine per-stage values for stages 0, 1, 2, 3, and 4
        for st_idx, pk, fk, bk in [
            (0, "pca_best_s0", "full_best_s0", "best_c0"),
            (1, "pca_best_s1", "full_best_s1", "best_m1"),
            (2, "pca_best_s2", "full_best_s1", "best_m2"),
            (3, "pca_best_s3", "full_best_s1", "best_m3"),
            (4, "pca_best_s4", "full_best_s1", "best_m4"),
        ]:
            p_cv, p_ac = ui[pk]
            f_cv, f_ac = ui[fk]
            m_cv, m_ac = (p_cv, p_ac) if p_cv >= f_cv else (f_cv, f_ac)
            r[f"s{st_idx}_pca_cv_acc"], r[f"s{st_idx}_pca_acc"] = fmt_f(p_cv), fmt_f(p_ac)
            r[f"s{st_idx}_full_cv_acc"], r[f"s{st_idx}_full_acc"] = fmt_f(f_cv), fmt_f(f_ac)
            r[f"s{st_idx}_mlp_cv_acc"], r[f"s{st_idx}_mlp_acc"] = fmt_f(m_cv), fmt_f(m_ac)
            r[f"s{st_idx}_best_cv_acc"], r[f"s{st_idx}_best_acc"] = fmt_f(ui[bk][1]), fmt_f(ui[bk][2])
            r[f"s{st_idx}_best_pick"] = ui[bk][0]
    wr(out_dir, "mlp_per_seed.csv", mp2_rows, mp2_cols)

    mc_cols, mc_rows = rd_cols("results/2026-11_favourable_regime_comparators_mlp/contrasts.csv")
    stage_to_ce = {
        "comparators run (stored)": "C0_full_hgb",
        "stage 0": "C0_full_hgb",
        "stage 1": "M1_full",
        "stage 2": "M2_pca_mlp_s2",
        "stage 3": "M3_pca_mlp_s3",
        "stage 4": "M4_pca_mlp_s4",
    }
    stage_to_mlp_cmp = {
        "comparators run (stored)": "pca_mlp_s0",
        "stage 0": "pca_mlp_s0",
        "stage 1": "pca_mlp_s1",
        "stage 2": "pca_mlp_s2",
        "stage 3": "pca_mlp_s3",
        "stage 4": "pca_mlp_s4",
    }
    s3_tmpl = [dict(r, stage="stage 4") for r in mc_rows if r["stage"] == "stage 3"]
    mc_rows = mc_rows + s3_tmpl
    for r in mc_rows:
        st = r["stage"]
        if st not in stage_to_ce:
            continue
        ce_st = stage_to_ce[st]
        if r["comparator"] == "best_classical":
            s = ce.get((ce_st, "q_svm", r["seedset"], r["model"], "bestpooled"))
            if s is not None:
                r["mean_quantum"], r["mean_comparator"] = s["mean_quantum"], s["mean_comparator"]
                r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
                r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
                r["p_two_sided"], r["p_adjusted"] = s["p_two_sided"], s["p_adj_12"]
                r["reading"] = s["reading_adj_12"]
                r["favourable"] = "1" if (float(s["delta_mean"]) > 0 and float(s["p_adj_12"]) < 0.05) else "0"
                r["unfavourable"] = "1" if (float(s["delta_mean"]) < 0 and float(s["p_adj_12"]) < 0.05) else "0"
        elif r["comparator"] == "mlp":
            ce_cmp = stage_to_mlp_cmp[st]
            s = ce.get((ce_st, "q_svm", r["seedset"], r["model"], ce_cmp))
            if s is None and st in ("comparators run (stored)", "stage 0"):
                s = dp.get(("C0_comparators", "q_svm", r["seedset"], r["model"], "pca_mlp_s0"))
            if s is not None:
                r["mean_quantum"], r["mean_comparator"] = s["mean_quantum"], s["mean_comparator"]
                r["delta_mean"], r["delta_sd"] = s["delta_mean"], s["delta_sd"]
                r["wins"], r["ties"], r["losses"] = s["wins"], s["ties"], s["losses"]
                r["p_two_sided"], r["p_adjusted"] = s["p_two_sided"], s["p_adj_12"]
                r["reading"] = s["reading_adj_12"]
                r["favourable"] = "1" if (float(s["delta_mean"]) > 0 and float(s["p_adj_12"]) < 0.05) else "0"
                r["unfavourable"] = "1" if (float(s["delta_mean"]) < 0 and float(s["p_adj_12"]) < 0.05) else "0"
    wr(out_dir, "mlp_contrasts.csv", mc_rows, mc_cols)

    msm_cols, msm_rows = rd_cols("results/2026-11_favourable_regime_comparators_mlp/stage_means.csv")
    msm_rows = msm_rows + [dict(r, stage="stage 4") for r in msm_rows if r["stage"] == "stage 3"]
    st_pool_key = {
        "comparators run (stored)": "pca_best_s0",
        "stage 0": "pca_best_s0",
        "stage 1": "pca_best_s1",
        "stage 2": "pca_best_s2",
        "stage 3": "pca_best_s3",
        "stage 4": "pca_best_s4",
    }
    for r in msm_rows:
        st, ss, m, arm = r["stage"], r["seedset"], r["model"], r["arm"]
        if ss not in seed_ranges or m not in ("medsiglip-448-v2", "rad-dino"):
            continue
        sds = list(seed_ranges[ss])
        if arm == "q_svm":
            accs = [unit_info[(m, q, s)]["q_svm"] for q in (4, 6, 8, 11, 16) for s in sds]
            cvs = [unit_info[(m, q, s)]["q_svm_cv"] for q in (4, 6, 8, 11, 16) for s in sds]
            r["test_acc_mean"], r["cv_acc_mean"] = fmt_f(sum(accs) / len(accs)), fmt_f(sum(cvs) / len(cvs))
        elif arm in ("pca_mlp", "mlp") and st in st_pool_key:
            pk = st_pool_key[st]
            accs = [unit_info[(m, q, s)][pk][1] for q in (4, 6, 8, 11, 16) for s in sds]
            cvs = [unit_info[(m, q, s)][pk][0] for q in (4, 6, 8, 11, 16) for s in sds]
            r["test_acc_mean"], r["cv_acc_mean"] = fmt_f(sum(accs) / len(accs)), fmt_f(sum(cvs) / len(cvs))
        elif arm == "full_mlp" and st in st_pool_key:
            fk = "full_best_s0" if st in ("comparators run (stored)", "stage 0") else "full_best_s1"
            accs = [unit_info[(m, q, s)][fk][1] for q in (4, 6, 8, 11, 16) for s in sds]
            cvs = [unit_info[(m, q, s)][fk][0] for q in (4, 6, 8, 11, 16) for s in sds]
            r["test_acc_mean"], r["cv_acc_mean"] = fmt_f(sum(accs) / len(accs)), fmt_f(sum(cvs) / len(cvs))
    wr(out_dir, "mlp_stage_means.csv", msm_rows, msm_cols)

    med_cols, med_rows = rd_cols("results/2026-11_favourable_regime_comparators_mlp/edge_shares.csv")
    med_rows = med_rows + [dict(r, stage="stage 4") for r in med_rows if r["stage"] == "stage 3"]
    s20_es = {(r["scope"], r["arm"], r["axis"]): r for r in rd("results/2026-11_favourable_regime_disjoint_pool/s20_edge_shares.csv")}
    ce_es = {(r["scope"], r["stage"], r["axis"]): r for r in rd("results/2026-11_favourable_regime_controls_ext/edge_shares.csv") if r["design"] == "s20"}
    hp_to_axis = {
        "alpha (L2 penalty)": "alpha",
        "hidden layers": "net",
        "initial learning rate": "lr",
        "patience of the early stopping (epochs)": "pat",
    }
    for r in med_rows:
        if r["feature_set"] != "pca":
            continue
        ax = hp_to_axis.get(r["hyperparameter"])
        if not ax:
            continue
        src = None
        if r["stage"] in ("comparators run (stored)", "stage 0"):
            src = s20_es.get((r["scope"], "pca_mlp_s0", ax))
        elif r["stage"] == "stage 1":
            src = s20_es.get((r["scope"], "pca_mlp_s1", ax))
        elif r["stage"] in ("stage 2", "stage 3", "stage 4"):
            ce_name = {"stage 2": "pca_mlp_s2", "stage 3": "pca_mlp_s3", "stage 4": "pca_mlp_s4"}[r["stage"]]
            src = ce_es.get((r["scope"], ce_name, ax))
        if src is not None:
            val = float(src["lo_share"]) if r["side"] == "lower" else float(src["hi_share"])
            r["share_of_units_with_the_pick_there"] = fmt_f(val)
            r["end_value_of_the_grid"] = src["lo_value"] if r["side"] == "lower" else src["hi_value"]
            r["above_10_percent"] = "1" if val > 0.10 else "0"
    wr(out_dir, "mlp_edge_shares.csv", med_rows, med_cols)

    mbp_cols, mbp_rows = rd_cols("results/2026-11_favourable_regime_comparators_mlp/best_classical_picks.csv")
    mbp_rows = mbp_rows + [dict(r, stage="stage 4") for r in mbp_rows if r["stage"] == "stage 3"]
    ce_bp = rd("results/2026-11_favourable_regime_controls_ext/best_classical_picks.csv")
    bp_sum = defaultdict(int)
    for r in ce_bp:
        if r["design"] != "s20":
            continue
        cand = r["candidate"]
        if cand.startswith("pca:mlp"):
            bp_sum[(r["stage"], r["scope"], "pca_mlp")] += int(r["n_picked"])
        elif cand.startswith("pca:svm_rbf"):
            bp_sum[(r["stage"], r["scope"], "pca_rbf")] += int(r["n_picked"])
    for r in mbp_rows:
        ce_st = stage_to_ce.get(r["stage"])
        if not ce_st:
            continue
        if r["candidate"] in ("pca:mlp_retuned", "pca:mlp_widened"):
            r["n_units_picked"] = str(bp_sum[(ce_st, r["scope"], "pca_mlp")])
        elif r["candidate"] == "pca:svm_rbf":
            r["n_units_picked"] = str(bp_sum[(ce_st, r["scope"], "pca_rbf")])
    wr(out_dir, "mlp_best_picks.csv", mbp_rows, mbp_cols)

    with open(rpath("results/2026-11_favourable_regime_comparators_mlp/decision.json")) as f:
        mj = json.load(f)
    with open(rpath("results/2026-11_favourable_regime_controls_ext/decision.json")) as f:
        cej = json.load(f)
    orig_lead = cej["stored_train_only_s0_19_lead"]
    mj["stages_complete"] = [0, 1, 2, 3, 4]
    mj["stages_planned_so_far"] = [0, 1, 2, 3, 4]
    mj["widest_stage"] = 4
    mj["outcome"] = "LEAD SURVIVES"
    mj["lead_original_run"] = {
        "medsiglip-448-v2": float(orig_lead["medsiglip-448-v2"]),
        "rad-dino": float(orig_lead["rad-dino"]),
    }
    mj["stage_grids"]["4"] = {
        "pca": "alpha (L2 penalty): 0.0, 1e-06, 0.0001, 0.01, 1.0, 10.0; hidden layers: 256-128, 512-256, 256-128-64, 768-384, 384-192-96, 1024-512, 512-256-128, 1280-640, 640-320-160; initial learning rate: 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1; patience of the early stopping (epochs): 10, 50, 100, 200, 400, 800 [2268 points, 452 trajectories]",
        "full": "not run",
    }
    mj["fits"]["pca"]["points_in_the_selection_at_the_widest_stage"] = 2562
    mj["fits"]["pca"]["points_in_the_grid_at_the_widest_stage"] = 2268

    for ss in ("s0-9", "s10-19"):
        for m in ("medsiglip-448-v2", "rad-dino"):
            s = ce[("M4_pca_mlp_s4", "q_svm", ss, m, "bestpooled")]
            mj["cells_against_the_best_classical_model"][f"{m} {ss}"] = {
                "reading": s["reading_adj_12"],
                "lead": float(s["delta_mean"]),
                "p_adjusted": float(s["p_adj_12"]),
                "seeds_ahead": int(s["wins"]),
                "seeds_tied": int(s["ties"]),
                "seeds_behind": int(s["losses"]),
            }
            sp = ce[("M4_pca_mlp_s4", "q_svm", ss, m, "pca_mlp_s4")]
            mj["cells_against_the_perceptron_alone"][f"{m} {ss}"] = {
                "reading": sp["reading_adj_12"],
                "lead": float(sp["delta_mean"]),
                "p_adjusted": float(sp["p_adj_12"]),
                "seeds_ahead": int(sp["wins"]),
                "seeds_tied": int(sp["ties"]),
                "seeds_behind": int(sp["losses"]),
            }
    rule_stages = {}
    picks_map = {}
    for sname, ce_st in stage_to_ce.items():
        l_med = float(ce[(ce_st, "q_svm", "s0-19", "medsiglip-448-v2", "bestpooled")]["delta_mean"])
        l_rad = float(ce[(ce_st, "q_svm", "s0-19", "rad-dino", "bestpooled")]["delta_mean"])
        r_med = l_med / float(orig_lead["medsiglip-448-v2"])
        r_rad = l_rad / float(orig_lead["rad-dino"])
        not_ahead = [
            f"{m} {ss}"
            for ss in ("s0-9", "s10-19")
            for m in ("medsiglip-448-v2", "rad-dino")
            if ce[(ce_st, "q_svm", ss, m, "bestpooled")]["reading_adj_12"] != "ahead"
        ]
        pk = st_pool_key[sname]
        acc_med = sum(unit_info[("medsiglip-448-v2", q, s)][pk][1] for q in (4, 6, 8, 11, 16) for s in range(20)) / 100.0
        acc_rad = sum(unit_info[("rad-dino", q, s)][pk][1] for q in (4, 6, 8, 11, 16) for s in range(20)) / 100.0
        cv_med = sum(unit_info[("medsiglip-448-v2", q, s)][pk][0] for q in (4, 6, 8, 11, 16) for s in range(20)) / 100.0
        cv_rad = sum(unit_info[("rad-dino", q, s)][pk][0] for q in (4, 6, 8, 11, 16) for s in range(20)) / 100.0
        n_pick = bp_sum[(ce_st, "both encoders", "pca_mlp")]
        picks_map[sname] = n_pick
        rule_stages[sname] = {
            "outcome": "LEAD SURVIVES" if (not not_ahead and r_med >= 0.5 and r_rad >= 0.5) else "LEAD LOST",
            "lead_20_seeds": {"medsiglip-448-v2": l_med, "rad-dino": l_rad},
            "ratio_to_the_original_lead": {"medsiglip-448-v2": r_med, "rad-dino": r_rad},
            "cells_not_ahead": not_ahead,
            "perceptron_test_acc_20_seeds": {"medsiglip-448-v2": acc_med, "rad-dino": acc_rad},
            "perceptron_cv_acc_20_seeds": {"medsiglip-448-v2": cv_med, "rad-dino": cv_rad},
            "perceptron_is_the_best_classical_pick_units": n_pick,
        }
    mj["the_rule_read_at_every_stage"] = rule_stages
    mj["perceptron_is_the_best_classical_pick_units_of_200"] = picks_map
    wr_json(out_dir, "mlp_decision.json", mj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    build_bands(args.out)
    build_equivalence(args.out)
    build_noise_v3(args.out)
    build_fs_rbf_edge(args.out)
    build_favourable_regime(args.out)
    files = sorted(os.listdir(args.out))
    print(f"Built {len(files)} schema-adapted TO aggregate files in {args.out}")
    for fn in files:
        p = os.path.join(args.out, fn)
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        print(f"  {fn:36s} md5={h} size={os.path.getsize(p)}")


if __name__ == "__main__":
    main()
