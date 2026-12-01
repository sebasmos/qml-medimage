#!/usr/bin/env python3
"""o3_aggregate.py: Aggregate all 11 O3 shard CSVs and build the 62-row coverage inventory."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

EXPECTED_SHARDS = [
    (0, "t07c_to"),
    (1, "t07d_to"),
    (2, "hybrid_b_c13"),
    (3, "hybrid_l56_t07b"),
    (4, "echo_10splits"),
    (5, "pool_s5_s6"),
    (6, "p4_bottleneck"),
    (7, "bands_tunedq"),
    (8, "bands_widegrid_ab"),
    (9, "bands_2rep_ins_find"),
    (10, "bands_pool_x8"),
]


def classify_inventory_row(exp, design, folder, to_folder):
    s = f"{exp} | {design} | {folder} | {to_folder}".lower()
    if "simulator" in design.lower() or "timing" in s or "proposition 1 numerical" in s:
        return ("no", "NONE", "N/A_simulator_or_math", "N/A_DESCRIPTIVE_OR_SIMULATOR", "NONE",
                "Deterministic simulator/math check; no patient resampling applies.")
    if "kernel geometry" in s or "effective rank" in s:
        return ("no", "NONE", "N/A_descriptive", "N/A_DESCRIPTIVE_OR_SIMULATOR", "NONE",
                "Kernel geometry/effective rank metric; no per-row classifier predictions.")
    if "g18" in design.lower():
        return ("no", "NONE", "group_disjoint_18", "ALREADY_DISJOINT_GROUPS_G18", "NONE",
                "18 strictly patient-disjoint groups (0 pairwise patient overlap across all 153 pairs); group resampling is patient-disjoint.")
    if "bands a and b" in s and "s20" in design.lower():
        return ("yes", "work/data_private/bands_tunedq_wide/train_only (660 npz); work/data_private/bands_x3 (660 npz)",
                "two_level_patient_cluster", "VERIFIED_ALREADY_TWO_LEVEL", "8",
                "Already used two-level patient+seed bootstrap in paper; calibrated seed-only vs clu vs two vs nested in Shard 8.")
    if "band c" in s and "s20" in design.lower():
        return ("yes", "work/data_private/bands_tunedq/train_only (660 npz) + full (60 npz)",
                "two_level_patient_cluster", "VERIFIED_ALREADY_TWO_LEVEL", "7",
                "Already used two-level patient+seed bootstrap in TO bands_tuned_quantum; calibrated in Shard 7.")
    if "bands with a tuned quantum arm" in s and "s20" in design.lower():
        return ("yes", "work/data_private/bands_tunedq/train_only (720 npz); bands_tunedq_wide/train_only (660 npz)",
                "two_level_patient_cluster", "VERIFIED_ALREADY_TWO_LEVEL", "7,8",
                "Already used two-level patient+seed bootstrap; exact reproduction verified and calibrated vs seed-only in Shards 7-8.")
    if "bands on the pool" in s:
        return ("yes", "work/x8_bands_pool/scores (320 npz)",
                "two_level_patient_cluster", "VERIFIED_ALREADY_TWO_LEVEL", "10",
                "Already used two-level draw+test-patient bootstrap; calibrated vs draw-only and clu in Shard 10.")
    if "two-repetition map on the insurance" in s:
        return ("yes", "work/qfl_two_rep/d2/private/train_only (300 npz); e1/private/r1/train_only (300 npz)",
                "two_level_patient_cluster", "VERIFIED_ALREADY_TWO_LEVEL", "9",
                "Already used two-level patient+seed bootstrap; calibrated vs seed-only in Shard 9.")
    if "two-repetition map on six chest" in s or ("two-repetition" in s and "finding" in s):
        return ("yes", "work/qfl_two_rep/e2/private/r1/*/train_only (1,800 npz)",
                "two_level_patient_cluster", "VERIFIED_ALREADY_TWO_LEVEL", "9",
                "Already used two-level patient+seed bootstrap; calibrated vs seed-only in Shard 9.")
    if "trained_circuit_t07c" in s or "t07c" in s:
        return ("yes", "work/t07c_to_private/scores (80 npz, TO); work/qml_t07c_private/scores (80 npz, T)",
                "seed_only_paired_t (cells) + patient_cluster_fixed_seeds (clu)", "RECOMPUTED_PREVIOUSLY_SEED_ONLY", "0",
                "Recomputed two-level (two), clu, and nested_in_seed vs seed_t for all score-available pairs in Shard 0 (rbf_cv/k_cv came from scalar parts_m22b without npz).")
    if "trained_circuit_t07d" in s or "t07d" in s:
        return ("yes", "work/t07d_to_private/scores (240 npz, TO); work/qml_t07d_private/scores (240 npz, T)",
                "seed_only_paired_t (cells) + partial patient_cluster_fixed_seeds (clu)", "RECOMPUTED_PREVIOUSLY_SEED_ONLY", "1",
                "Recomputed two-level (two), clu, and nested_in_seed vs seed_t across all 64 Stage A + 32 Stage B score-available pairs (TO & T) in Shard 1.")
    if "hybrid and projected kernels on mimic" in s:
        return ("yes", "work/data_private/r4_scores (240 npz, Exp B T); l56b_scores (400 npz); l56c_scores (400 npz); r4_t07b (40 npz)",
                "seed_only_paired_t (Exp B) + patient_cluster_fixed_seeds (C13/L56b/L56c/T07b)", "RECOMPUTED_PREVIOUSLY_SEED_ONLY", "2,3",
                "Recomputed two-level (two), clu, and nested_in_seed for all 24 regime + 72 per-q Exp B/C13 contrasts (Shard 2) and 80 L56b/L56c/T07b contrasts (Shard 3). Note: m22b TO rerun did not save per-row npz.")
    if "learning curves on the pool" in s:
        return ("yes", "work/s5_scale/scores (2,133 npz); scores_s6 (270 npz); work/s7_scale/scores (310 npz); s9_scale/scores (169 npz)",
                "patient_cluster_fixed_draws (S5/S6) + two_level (S7/S9 Covertype) + single_split (N=full)", "RECOMPUTED_UPGRADED_CLU_TO_TWO", "5",
                "Upgraded all multi-draw medical S5 learning curves, low-N (50 draws), and S6 coreset-vs-random (48 cells) from draw-only/clu to two-level (two) in Shard 5. Full-pool N=36,837 has D=1 draw so patient bootstrap is already exact.")
    if "echocardiography" in s or "echo" in design.lower():
        return ("yes", "work/qsec_runs/echo_new_splits/split_2027..2036/scores (80 npz); work/f4_scale/scores (80 npz)",
                "single_split_patient_cluster (F4, per-split) + split-only summary (10 splits)", "RECOMPUTED_PREVIOUSLY_SEED_ONLY", "4",
                "Computed cross-split patient-clustered (clu) and two-level (two: splits + 4,212 Echo patients) intervals across all 10 new Echo splits in Shard 4. Single-split F4 already used patient-cluster bootstrap.")
    if "positive-regime screens" in s or "p4" in s:
        return ("yes", "work/p4_bottleneck/scores (220 npz); work/p1_reservoir..p5_density",
                "patient_cluster_fixed_draws (P4)", "RECOMPUTED_UPGRADED_CLU_TO_TWO", "6",
                "Upgraded all 44 cells x 9 contrasts of P4 bottleneck (D=5 draws) from stratified fixed-draw clu to two-level (two) in Shard 6. Other P1/P2/P3/P5 screens did not archive per-row test predictions.")
    if "interpretability" in s and "pool" in design.lower():
        return ("yes", "work/s8_interp/scores (120 npz); f2/scores (60 npz)",
                "patient_cluster_fixed_draws (S8/F2)", "SINGLE_SPLIT_PATIENT_CLUSTER_ALREADY_EXACT", "NONE",
                "S8/F2 interpretability on the 6,000-patient test set already resampled test patients (1 patient/row) via s5_lib.boot_gap; g18 CNOT-removal retune is patient-disjoint.")
    if "supervised projection" in s:
        return ("yes", "work/data_private/l56b_scores (400 npz); l56c_scores (400 npz)",
                "patient_cluster_fixed_seeds (L56b/L56c) + seed_only (issues 55-57)", "RECOMPUTED_UPGRADED_CLU_TO_TWO", "3",
                "L56b/L56c supervised projection controls upgraded from clu to two-level (two) in Shard 3; issues_55_56_57_exact did not archive per-row npz scores.")
    if "tabular" in s or "uci" in design.lower() or "mnist" in design.lower() or "chembl" in design.lower() or "external_public" in design.lower():
        return ("no", "NONE", "independent_splits_or_public_non_patient", "NO_PER_ROW_SCORES_STORED_NO_NEW_FITS", "NONE",
                "Public non-patient benchmark dataset (independent CV/splits); per-row scores not archived; zero new fits per O3 scope.")
    return ("no", "NONE", "seed_only_paired_t_or_signflip", "NO_PER_ROW_SCORES_STORED_NO_NEW_FITS", "NONE",
            "Per-row test predictions were not archived on ORCD for this folder; cannot patient-bootstrap without refitting (zero new fits per O3 scope; see g18 patient-disjoint companion where available).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--parts-dir", default="results/2026-11_patient_intervals_o3/parts")
    ap.add_argument("--out-dir", default="results/2026-11_patient_intervals_o3")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo_root)
    parts_dir = os.path.abspath(args.parts_dir)
    out_dir = os.path.abspath(args.out_dir)

    dfs = []
    shard_nodes = {}
    for sid, tag in EXPECTED_SHARDS:
        fp = os.path.join(parts_dir, f"shard_{sid:02d}_{tag}.csv")
        assert os.path.exists(fp), f"Missing shard file: {fp}"
        df = pd.read_csv(fp)
        assert len(df) > 0, f"Empty shard file: {fp}"
        dfs.append(df)
        shard_nodes[f"{sid:02d}_{tag}"] = {
            "rows": int(len(df)),
            "slurm_job_id": str(df["slurm_job_id"].iloc[0]),
            "slurm_node": str(df["slurm_node"].iloc[0]),
        }

    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df.sort_values(
        ["shard_id", "experiment", "variant", "metric", "native_level", "seeds_set", "model", "cell_or_regime", "contrast"]
    ).reset_index(drop=True)
    all_df.to_csv(os.path.join(out_dir, "all_contrasts_o3.csv"), index=False)

    # Extract all verdict changes (either seed_t -> two OR stored -> two)
    chg_mask = (all_df["same_or_changed_seed_vs_two"] == "CHANGED") | (all_df["same_or_changed_stored_vs_two"] == "CHANGED")
    chg_df = all_df[chg_mask].copy().reset_index(drop=True)
    chg_df["change_direction_seed_vs_two"] = [
        f"{a} ({va}) -> {b} ({vb})" if sc == "CHANGED" else "SAME"
        for a, va, b, vb, sc in zip(
            chg_df["class_seed_t"], chg_df["verdict_seed_t"],
            chg_df["class_two"], chg_df["verdict_two"],
            chg_df["same_or_changed_seed_vs_two"],
        )
    ]
    chg_df["change_direction_stored_vs_two"] = [
        f"{a} ({va}) -> {b} ({vb})" if sc == "CHANGED" else "SAME"
        for a, va, b, vb, sc in zip(
            chg_df["class_stored"], chg_df["verdict_stored"],
            chg_df["class_two"], chg_df["verdict_two"],
            chg_df["same_or_changed_stored_vs_two"],
        )
    ]
    chg_df.to_csv(os.path.join(out_dir, "verdict_changes_o3.csv"), index=False)

    # Summary by experiment
    sum_rows = []
    for (sid, stag, exp, grp, var, met, lvl), g in all_df.groupby(
        ["shard_id", "shard_tag", "experiment", "group", "variant", "metric", "native_level"], sort=True
    ):
        wr_st = g["width_ratio_two_over_seed_t"].dropna()
        wr_sb = g["width_ratio_two_over_seed_boot"].dropna()
        wr_clu = g["width_ratio_clu_over_seed_t"].dropna()
        wr_nes = g["width_ratio_two_over_nested"].dropna()
        md_st = g["max_abs_diff_vs_stored"].dropna()
        sum_rows.append({
            "shard_id": int(sid),
            "shard_tag": stag,
            "experiment": exp,
            "group": grp,
            "variant": var,
            "metric": met,
            "native_level": int(lvl),
            "n_contrasts": int(len(g)),
            "median_wr_two_over_seed_t": float(wr_st.median()) if len(wr_st) else np.nan,
            "min_wr_two_over_seed_t": float(wr_st.min()) if len(wr_st) else np.nan,
            "max_wr_two_over_seed_t": float(wr_st.max()) if len(wr_st) else np.nan,
            "median_wr_two_over_seed_boot": float(wr_sb.median()) if len(wr_sb) else np.nan,
            "median_wr_clu_over_seed_t": float(wr_clu.median()) if len(wr_clu) else np.nan,
            "median_wr_two_over_nested": float(wr_nes.median()) if len(wr_nes) else np.nan,
            "n_changed_seed_vs_two": int((g["same_or_changed_seed_vs_two"] == "CHANGED").sum()),
            "n_changed_stored_vs_two": int((g["same_or_changed_stored_vs_two"] == "CHANGED").sum()),
            "max_abs_diff_vs_stored": float(md_st.max()) if len(md_st) else np.nan,
            "slurm_node": str(g["slurm_node"].iloc[0]),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(os.path.join(out_dir, "summary_by_experiment.csv"), index=False)

    # Complete 62-row coverage inventory from minmax_matrix.csv
    mm = pd.read_csv(os.path.join(repo, "results/2026-11_minmax_audit/minmax_matrix.csv"))
    assert len(mm) == 62, len(mm)
    inv_rows = []
    for idx_r, r in mm.iterrows():
        has_sc, sc_path, orig_meth, o3_st, o3_sh, notes = classify_inventory_row(
            str(r["experiment"]), str(r["design"]), str(r["result_folder"]), str(r["to_folder"])
        )
        inv_rows.append({
            "matrix_row_idx": int(idx_r),
            "experiment": str(r["experiment"]),
            "design": str(r["design"]),
            "paper_sections_tables": str(r["paper_sections_tables"]),
            "result_folder": str(r["result_folder"]),
            "to_folder": str(r["to_folder"]),
            "has_stored_per_row_scores": has_sc,
            "score_archive_path": sc_path,
            "original_interval_method": orig_meth,
            "o3_status": o3_st,
            "o3_shard_id": o3_sh,
            "notes": notes,
        })
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(os.path.join(out_dir, "experiment_coverage_inventory.csv"), index=False)

    # Group I vs Group II summary stats
    g1 = all_df[all_df["group"].isin(["I_seed_only", "I_clu_only"])]
    g1_seed = all_df[all_df["group"] == "I_seed_only"]
    g1_clu = all_df[all_df["group"] == "I_clu_only"]
    g2 = all_df[all_df["group"] == "II_calibration_two"]

    decision = {
        "status": "COMPLETE",
        "post_hoc": True,
        "zero_new_model_fits": True,
        "r_boot": 2000,
        "n_shards": len(EXPECTED_SHARDS),
        "total_contrasts": int(len(all_df)),
        "group_I_total_contrasts": int(len(g1)),
        "group_I_seed_only_contrasts": int(len(g1_seed)),
        "group_I_clu_only_contrasts": int(len(g1_clu)),
        "group_II_calibration_contrasts": int(len(g2)),
        "total_changed_seed_vs_two": int((all_df["same_or_changed_seed_vs_two"] == "CHANGED").sum()),
        "total_changed_stored_vs_two": int((all_df["same_or_changed_stored_vs_two"] == "CHANGED").sum()),
        "group_I_changed_seed_vs_two": int((g1["same_or_changed_seed_vs_two"] == "CHANGED").sum()),
        "group_I_changed_stored_vs_two": int((g1["same_or_changed_stored_vs_two"] == "CHANGED").sum()),
        "group_II_changed_seed_vs_two": int((g2["same_or_changed_seed_vs_two"] == "CHANGED").sum()),
        "group_II_changed_stored_vs_two": int((g2["same_or_changed_stored_vs_two"] == "CHANGED").sum()),
        "median_width_ratio_two_over_seed_t_all": float(all_df["width_ratio_two_over_seed_t"].median()),
        "median_width_ratio_two_over_seed_t_group_I": float(g1["width_ratio_two_over_seed_t"].median()),
        "median_width_ratio_two_over_seed_t_group_II": float(g2["width_ratio_two_over_seed_t"].median()),
        "median_width_ratio_clu_over_seed_t_all": float(all_df["width_ratio_clu_over_seed_t"].median()),
        "median_width_ratio_two_over_nested_s20": float(all_df["width_ratio_two_over_nested"].dropna().median()),
        "inventory_total_rows": int(len(inv_df)),
        "inventory_counts_by_status": {k: int(v) for k, v in inv_df["o3_status"].value_counts().to_dict().items()},
        "shards": shard_nodes,
    }
    with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)
        f.write("\n")

    print(
        f"O3_AGG_OK total={decision['total_contrasts']} "
        f"g1={decision['group_I_total_contrasts']} (chg_seed={decision['group_I_changed_seed_vs_two']}, chg_stored={decision['group_I_changed_stored_vs_two']}) "
        f"g2={decision['group_II_calibration_contrasts']} (chg_seed={decision['group_II_changed_seed_vs_two']}, chg_stored={decision['group_II_changed_stored_vs_two']}) "
        f"med_wr_two_seed={decision['median_width_ratio_two_over_seed_t_all']:.3f}"
    )


if __name__ == "__main__":
    main()
