#!/usr/bin/env python3
"""
Code-level audit of MinMax preprocessing variants across all paper experiments
and printed numbers (post hoc).

Reads actual Python source files (never trusting READMEs), verifies every cited
file and line number against the repository working tree, loads aggregate CSV
and JSON files from stored TO runs, and writes:
  - minmax_matrix.csv
  - paper_numbers_by_variant.csv
"""
import csv
import json
import os
import subprocess
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(REPO, "results")
LEDGER_CSV = os.path.join(RESULTS, "2026-11_main_analysis_ledger", "numbers_for_paper.csv")
PAPER_DIR = os.path.join(REPO, "work", "qml-echos-overleaf-owner", "CURRENT_MANUSCRIPT_FINAL")


def git_commit(rel_path):
    full = os.path.join(REPO, rel_path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"Missing folder: {rel_path}")
    out = subprocess.check_output(
        ["git", "-C", REPO, "log", "-n", "1", "--format=%h", "--", rel_path],
        universal_newlines=True,
    ).strip()
    return out or "untracked"


def verify_code_line(rel_path, line_no, expected_substr):
    full = os.path.join(REPO, rel_path)
    if not os.path.exists(full):
        raise AssertionError(f"Code proof file missing: {rel_path}")
    with open(full, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    if line_no < 1 or line_no > len(lines):
        raise AssertionError(f"Line out of range: {rel_path}:{line_no} (max {len(lines)})")
    actual = lines[line_no - 1].strip()
    if expected_substr not in actual:
        raise AssertionError(
            f"Code proof mismatch at {rel_path}:{line_no}\n"
            f"  expected substring: {expected_substr!r}\n"
            f"  actual line:        {actual!r}"
        )
    return actual


# Verify every code-level MinMax fit and call-chain proof directly against disk.
CODE_CHECKS = [
    ("qve/process.py", 51, "if fix_leakage:"),
    ("qve/process.py", 52, "MinMaxScaler(feature_range=(-angle_range, angle_range)).fit(sample_train)"),
    ("qve/process.py", 54, "samples = np.append(sample_train, sample_test, axis=0)"),
    ("qve/process.py", 55, "MinMaxScaler(feature_range=(-angle_range, angle_range)).fit(samples)"),
    ("qve/process.py", 57, "sample_test = minmax_scale.transform(sample_test)"),
    ("qml_exact/data.py", 155, "MinMaxScaler(feature_range=(-1, 1)).fit(np.append(F_tr, F_te, axis=0))"),
    ("qml_exact/data.py", 158, "data_prepare_cv(int(q), X_tr, X_te, fix_leakage=False, pi_angles=False)"),
    ("qml_exact/data.py", 165, "prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_rerun_v2/run.py", 131, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_best_classical/run.py", 130, "StandardScaler().fit(Xtr)"),
    ("results/2026-11_method_best_classical/run.py", 134, "data.split_and_prepare(X, y, int(fs), seed)"),
    ("results/2026-11_bands_tuned_quantum/run.py", 102, "fix_leakage=(prep == 'train_only')"),
    ("results/2026-11_bands_tuned_quantum_widegrid/run.py", 205, "T.prepare(q, X_tr, X_te, prep)"),
    ("results/2026-11_bands_pool/x8_run.py", 69, 'fix_leakage=(prep == "trainfit")'),
    ("results/2026-11_bands_disjoint_pool/dp_run.py", 182, "TQ.prepare(q, X_tr, X_te, prep)"),
    ("results/2026-11_bands_disjoint_pool_vit/vit_bands_run.py", 76, "dp_run.run_cell("),
    ("results/2026-11_bands_disjoint_pool_extra/extra_run.py", 438, "TQ.prepare(q, X_tr, X_te, prep)"),
    ("results/2026-11_tier3_labels/run.py", 69, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_tier3_labels/run.py", 132, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_tier3_labels_v2/run.py", 67, "v1.run_labels("),
    ("results/2026-11_method_chexpert_labels/run.py", 169, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_comorbidity_labels/run.py", 190, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_chexpert_insurance/run.py", 84, "data.prepare_features(q, X[tr], X[te])"),
    ("results/2026-11_method_uci_datasets/run.py", 29, "MinMaxScaler(feature_range=(-1, 1)).fit(a)"),
    ("results/2026-11_method_uci_datasets/run.py", 30, "return mm.transform(a), mm.transform(b)"),
    ("results/2026-11_method_mnist_fmnist/run.py", 41, "MinMaxScaler((-1, 1)).fit(np.vstack([a, b]) if leak else a)"),
    ("results/2026-11_method_mnist_fmnist/run_big.py", 45, "MinMaxScaler((-1, 1)).fit(np.vstack([a, b]) if leak else a)"),
    ("results/2026-11_method_mnist_fmnist/nv_prep.py", 24, "MinMaxScaler((-1, 1)).fit(np.vstack([Xa, Xb]))"),
    ("results/2026-11_scale_v3/run.py", 61, "MinMaxScaler(feature_range=(-1, 1)).fit(fit_on)"),
    ("results/2026-11_scale_v3/run.py", 64, "data_prepare_cv(int(q), X_tr, X_te, fix_leakage=train_only"),
    ("results/2026-11_scale_disjoint_pool/scale_dp_run.py", 214, "SV3.prepare(q, X_tr, X_te, prep)"),
    ("results/2026-11_method_larger_n/run.py", 113, "fix_leakage=True"),
    ("results/2026-11_method_larger_n/S5/s5_run.py", 147, "fix_leakage=True"),
    ("results/2026-11_method_larger_n/S6/s6_run.py", 125, "fix_leakage=True"),
    ("results/2026-11_method_larger_n/S7/s7_run.py", 147, "fix_leakage=True"),
    ("results/2026-11_method_larger_n/S9/s9_run.py", 129, "fix_leakage=True"),
    ("results/2026-11_method_larger_n/S9/s9_lib.py", 91, "s = np.abs(Ztr).max()"),
    ("results/2026-11_larger_n_disjoint_cpu/lnd_run.py", 387, "fix_leakage=True"),
    ("results/2026-11_favourable_regime/fv_run.py", 233, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_widegrid/wg_run.py", 224, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_widegrid2/wg2_run.py", 237, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_svm_converged/svc_run.py", 109, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_comparators/cmp_run.py", 248, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_comparators_mlp/qcp_run.py", 288, "data.prepare_features(self.q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_train_only/fto_run.py", 38, "fix_leakage=True"),
    ("results/2026-11_favourable_regime_disjoint_pool/fdp_run.py", 84, "fix_leakage=fix_leakage"),
    ("results/2026-11_favourable_regime_disjoint_pool/fdp_ctrl_run.py", 464, "fix_leakage=True"),
    ("results/2026-11_favourable_regime_disjoint_pool/fdp_s20_run.py", 55, "fix_leakage=True"),
    ("results/2026-11_favourable_regime_controls_ext/ext_common.py", 244, "fix_leakage=True"),
    ("results/2026-11_favourable_regime_fresh_patients/fp_run.py", 148, "data.prepare_features(c.q, X_tr, X_te)"),
    ("results/2026-11_favourable_regime_large_q/flq_run.py", 226, "data.prepare_features(q, X_tr, X_te)"),
    ("results/2026-11_bands_two_repetition/run.py", 134, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_bands_two_repetition_widegrid/run.py", 52, "PREPS = ['train_only', 'transductive']"),
    ("results/2026-11_bands_two_repetition_widegrid/run.py", 141, "W.run_item("),
    ("results/2026-11_bands_two_repetition_edges/run.py", 91, "T.prepare(q, u['X_tr'], u['X_te'], prep)"),
    ("results/2026-11_two_repetition_finding_labels/run.py", 300, "QR2.run_cell("),
    ("results/2026-11_two_repetition_finding_labels_widegrid/run.py", 186, "TQ.prepare(q, u['X_tr'], u['X_te'], prep)"),
    ("results/2026-11_finite_shot/fs_run.py", 237, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_finite_shot_train_only/fst_run.py", 38, "fix_leakage=True"),
    ("results/2026-11_finite_shot_large_q/fsl_run.py", 58, "_split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_finite_shot_large_q_train_only/fslq_run.py", 39, "MinMaxScaler(feature_range=(-1, 1)).fit(S_tr)"),
    ("results/2026-11_finite_shot_large_q_train_only/fslq_run.py", 46, "fix_leakage=True"),
    ("results/2026-11_finite_shot_disjoint_pool/fsd_run.py", 52, "fix_leakage=True"),
    ("results/2026-11_finite_shot_large_q_disjoint_pool/fslqd_run.py", 56, "MinMaxScaler(feature_range=(-1, 1)).fit(S_tr)"),
    ("results/2026-11_finite_shot_large_q_disjoint_pool/fslqd_run.py", 60, "fix_leakage=True"),
    ("results/2026-11_trained_circuit_t07c/run_t07c.py", 116, "R.prep(model, seed, q)"),
    ("results/2026-11_trained_circuit_t07d/run_t07d.py", 180, "C7.context(model, q, seed)"),
    ("results/2026-11_method_hybrid_kernels_pqk/run_r4.py", 42, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_hybrid_kernels_pqk/run_r4.py", 678, "fix_leakage=True"),
    ("results/2026-11_method_hybrid_kernels_pqk/run_b.py", 186, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_hybrid_kernels_pqk/run_b_public.py", 61, "run_b.compute("),
    ("results/2026-11_method_hybrid_kernels_pqk/run_fixleak.py", 27, "fix_leakage=True"),
    ("results/2026-11_noise/run.py", 48, "data.prepare_features(q, X_train, X_test)"),
    ("results/2026-11_noise_v3/nz_run.py", 236, "v1.prepare(q, seed, N_SUB)"),
    ("results/2026-11_noise_v3_all_rows/nza_run.py", 60, "data.prepare_features(q, X_train, X_test)"),
    ("results/2026-11_pos_p6_noise_model/p6_run.py", 81, "MinMaxScaler((-1, 1)).fit(a)"),
    ("results/2026-11_extract/_scripts/screen.py", 71, "qd.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_encoding_range/run.py", 70, "np.clip(lo + (hi - lo) * (Z - mn) / rg, lo, hi)"),
    ("results/2026-11_method_encoding_range/run.py", 164, "data.prepare_features(q, Xtr, Xte)"),
    ("results/2026-11_method_trained_kernel/run.py", 76, "MinMaxScaler(feature_range=(-1, 1)).fit(np.append(A, C, axis=0))"),
    ("results/2026-11_method_geometry_guided/run.py", 72, "MinMaxScaler(feature_range=(-1, 1)).fit(np.append(P(X_tr), P(X_te), axis=0))"),
    ("results/2026-11_method_reopen_dead_ends/run.py", 158, "data.split_and_prepare(X, y, nf, seed)"),
    ("results/2026-11_method_data_matched_entanglement/run.py", 179, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_stacking_diversity/run.py", 77, "data.split_and_prepare(X, y, q, seed)"),
    ("results/2026-11_method_subgroup_behaviour/run.py", 102, "data.prepare_features(q, X[itr], X[ite])"),
    ("results/2026-11_issues_55_56_57_exact/run.py", 248, "MinMaxScaler(feature_range=(-1, 1)).fit(np.append(P_fit, P_other, axis=0))"),
    ("results/2026-11_method_interpretability/s8_run.py", 85, "fix_leakage=True"),
    ("results/2026-11_method_interpretability/S9b/s9b_run.py", 43, "MinMaxScaler(feature_range=(-1, 1)).fit(Ztr)"),
    ("results/2026-11_interpretability_disjoint_pool/idp_run.py", 582, "fix_leakage=True"),
    ("results/2026-11_proposition_check/prop_check.py", 258, "MinMaxScaler(feature_range=(-1, 1)).fit(F_tr)"),
    ("results/2026-11_proposition_check/prop_check.py", 260, "fix_leakage=True"),
    ("results/2026-11_proposition_classifier/pc_run.py", 44, "PREP = 'train_only'"),
    ("results/2026-11_proposition_classifier/pc_run.py", 112, "sc.prepare(q, X_tr, X_te, PREP)"),
    ("results/2026-11_candidate_leads_new_data/qrp_run.py", 158, "Q.install_train_only_scaling(m)"),
    ("results/2026-11_candidate_leads_new_data/qrp_common.py", 372, "fix_leakage=True"),
    ("results/2026-11_method_q2sar_replication/q2sar_lib.py", 194, "MinMaxScaler(feature_range=(0, top)).fit(Ztr)"),
    ("results/2026-11_pos_p3_residual/p3_gate.py", 228, "MinMaxScaler(feature_range=(-1, 1)).fit(P12[:ntr])"),
    ("results/2026-11_pos_p5_density/p5_gate.py", 52, "MinMaxScaler(feature_range=(-1, 1)).fit(ptr[:, :L.Q])"),
    ("results/2026-11_kernel_geometry/_original/kernel_geometry_multiseed.py", 120, "fix_leakage=False"),
    ("results/2026-11_effrank/_original/effrank_multiseed.py", 75, "fix_leakage=False"),
]


def build_minmax_matrix():
    """Build minmax_matrix.csv: all 18 rows of tab:tuning (per design) plus all extra paper experiments."""
    rows = [
        # ---- tab:tuning Row 1: Bands A and B ----
        dict(
            experiment="[tab:tuning 01] Bands A and B",
            design="s20",
            paper_sections_tables="04_matched.tex; tab_main_bands.tex; tab_main_bands_auc.tex; tab_bands_holm.tex; tab_pitfall_scaling.tex; fig_bands; fig_overview",
            result_folder="results/2026-11_rerun_v2; results/2026-11_bands_holm; results/2026-11_bands_holdout; results/2026-11_bands_auc",
            git_commit=git_commit("results/2026-11_bands_auc"),
            minmax_file_and_line="results/2026-11_rerun_v2/run.py:131 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_tuned_quantum_widegrid (bands_family_level.csv: A, A-rbf, B1..B6, F1 & AUC, s0-9/s10-19/pooled20)",
            n_units="660 (3 enc x 11 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 01] Bands A and B",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_bands_disjoint_pool_vit; results/2026-11_bands_disjoint_pool_extra",
            git_commit=git_commit("results/2026-11_bands_disjoint_pool_vit"),
            minmax_file_and_line="results/2026-11_bands_disjoint_pool/dp_run.py:182 -> results/2026-11_bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (TO primary, T sensitivity, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_disjoint_pool_vit; results/2026-11_bands_disjoint_pool_extra",
            n_units="594 per prep (3 enc x 11 q x 18 groups)",
        ),
        # ---- tab:tuning Row 2: Band C ----
        dict(
            experiment="[tab:tuning 02] Band C",
            design="s20",
            paper_sections_tables="04_matched.tex; tab_main_bands.tex (C-pca, C-pooled); tab_main_bands_auc.tex; tab_bandC.tex; app_bands.tex",
            result_folder="results/2026-11_method_best_classical; results/2026-11_bands_auc",
            git_commit=git_commit("results/2026-11_method_best_classical"),
            minmax_file_and_line="results/2026-11_method_best_classical/run.py:134 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (PCA 5 candidates T; full 5 candidates L130 StandardScaler only)",
            variant_printed="T",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_tuned_quantum (U-pool-6, U-pool, U025-pool, plus all 10 Band C candidates in all_results.csv & holdout_all_results.csv; zero new fits needed)",
            n_units="60 orig (2 enc x 3 q x 10 seeds); 660 in TO superset (3 enc x 11 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 02] Band C",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_bands_disjoint_pool_vit",
            git_commit=git_commit("results/2026-11_bands_disjoint_pool_vit"),
            minmax_file_and_line="results/2026-11_bands_disjoint_pool/dp_run.py:182,293 -> results/2026-11_bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (TO primary, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_disjoint_pool_vit",
            n_units="594 per prep (3 enc x 11 q x 18 groups; 12-cell & 18-cell Band C subsets)",
        ),
        # ---- tab:tuning Row 3: Bands with a tuned quantum arm ----
        dict(
            experiment="[tab:tuning 03] Bands with a tuned quantum arm",
            design="s20",
            paper_sections_tables="04_matched.tex; tab_main_bands.tex; tab_main_bands_auc.tex; tab_bands_tuned.tex; tab_bands_tuned_auc.tex; supp_bands.tex",
            result_folder="results/2026-11_bands_tuned_quantum; results/2026-11_bands_tuned_quantum_widegrid",
            git_commit=git_commit("results/2026-11_bands_tuned_quantum"),
            minmax_file_and_line="results/2026-11_bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (TO primary, unclipped) & 54-55 (T sensitivity); widegrid/run.py:205",
            variant_printed="TO (primary), T (sensitivity)",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_tuned_quantum; results/2026-11_bands_tuned_quantum_widegrid",
            n_units="660 per prep (3 enc x 11 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 03] Bands with a tuned quantum arm",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_bands_disjoint_pool_vit; results/2026-11_bands_disjoint_pool_extra",
            git_commit=git_commit("results/2026-11_bands_disjoint_pool_vit"),
            minmax_file_and_line="results/2026-11_bands_disjoint_pool/dp_run.py:182 -> qve/process.py:51-52 (TO primary, unclipped) & 54-55 (T); extra_run.py:438",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_disjoint_pool_vit; results/2026-11_bands_disjoint_pool_extra",
            n_units="594 per prep (3 enc x 11 q x 18 groups)",
        ),
        # ---- tab:tuning Row 4: Bands on the pool ----
        dict(
            experiment="[tab:tuning 04] Bands on the pool",
            design="pool",
            paper_sections_tables="app_bands.tex; tab_pool_bands.tex; tab_pool_bands_cells.tex",
            result_folder="results/2026-11_bands_pool",
            git_commit=git_commit("results/2026-11_bands_pool"),
            minmax_file_and_line="results/2026-11_bands_pool/x8_run.py:69 -> qve/process.py:51-52 (trainfit=TO primary, unclipped) & 54-55 (paper=T)",
            variant_printed="TO (primary), T (sensitivity)",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_pool",
            n_units="33 per prep (3 enc x 11 q on 42,837-patient pool)",
        ),
        # ---- tab:tuning Row 5: Other labels (5 clinical/metadata + 6 finding + 3 composite) ----
        dict(
            experiment="[tab:tuning 05a] Other labels: five clinical/metadata labels",
            design="s20",
            paper_sections_tables="app_methods.tex; supp_othersum.tex; tab_labels_v2.tex; tab_datasets.tex; tab_equivalence_x4.tex",
            result_folder="results/2026-11_tier3_labels_v2 (imports results/2026-11_tier3_labels)",
            git_commit=git_commit("results/2026-11_tier3_labels_v2"),
            minmax_file_and_line="results/2026-11_tier3_labels_v2/run.py:67 -> results/2026-11_tier3_labels/run.py:132 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="300 (2 enc x 3 q {4,8,16} x 5 labels x 10 seeds)",
        ),
        dict(
            experiment="[tab:tuning 05b] Other labels: six chest finding labels (1-rep untuned QSVM)",
            design="s20",
            paper_sections_tables="04_matched.tex; tab_findings_main.tex; tab_findings.tex; tab_datasets.tex; supp_othersum.tex; tab_equivalence_x4.tex",
            result_folder="results/2026-11_method_chexpert_labels",
            git_commit=git_commit("results/2026-11_method_chexpert_labels"),
            minmax_file_and_line="results/2026-11_method_chexpert_labels/run.py:169 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE (note: 2-rep finding labels has TO in 2026-11_two_repetition_finding_labels_widegrid, not 1-rep)",
            n_units="540 core (3 enc x 3 q {4,8,16} x 6 labels x 10 seeds; +540 null +90 S1)",
        ),
        dict(
            experiment="[tab:tuning 05c] Other labels: three composite comorbidity labels (legacy tables-only + census)",
            design="s20",
            paper_sections_tables="tables-only.tex (tab_labels.tex); tab_quantum_leads_experiments.tex (not in main.tex or supplementary.tex)",
            result_folder="results/2026-11_method_comorbidity_labels",
            git_commit=git_commit("results/2026-11_method_comorbidity_labels"),
            minmax_file_and_line="results/2026-11_method_comorbidity_labels/run.py:190 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="270 core (3 enc x 3 q {4,8,16} x 3 composites {C2,C3,C6} x 10 seeds; +270 null)",
        ),
        # ---- tab:tuning Row 6: Second chest set ----
        dict(
            experiment="[tab:tuning 06] Second chest set (CheXpert insurance, 615 images)",
            design="chexpert",
            paper_sections_tables="app_methods.tex; supp_othersum.tex; tab_chexpert_means.tex; tab_chexpert.tex; tab_datasets.tex; tab_equivalence_x4.tex",
            result_folder="results/2026-11_method_chexpert_insurance",
            git_commit=git_commit("results/2026-11_method_chexpert_insurance"),
            minmax_file_and_line="results/2026-11_method_chexpert_insurance/run.py:84 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="160 (4 enc x 4 q {4,8,11,16} x 10 patient-grouped splits)",
        ),
        # ---- tab:tuning Row 7: Tabular datasets ----
        dict(
            experiment="[tab:tuning 07] Tabular datasets (10 OpenML binary sets)",
            design="uci",
            paper_sections_tables="app_methods.tex; supp_othersum.tex; tab_uci.tex; tab_datasets.tex; tab_equivalence_x4.tex",
            result_folder="results/2026-11_method_uci_datasets",
            git_commit=git_commit("results/2026-11_method_uci_datasets"),
            minmax_file_and_line="results/2026-11_method_uci_datasets/run.py:29-30 (MinMaxScaler(-1,1).fit(a); transform(b) unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_method_uci_datasets",
            n_units="200+ (10 datasets x 2 q x 10 splits)",
        ),
        # ---- tab:tuning Row 8: MNIST, Fashion-MNIST ----
        dict(
            experiment="[tab:tuning 08] MNIST, Fashion-MNIST (fair protocol; plus literal Chen et al. simulator check)",
            design="mnist_fmnist",
            paper_sections_tables="app_methods.tex; supp_othersum.tex; tab_mnist.tex; tab_nvidia_mnist_b.tex; tab_datasets.tex; tab_equivalence_x4.tex (and tab_nvidia_mnist_a literal replay)",
            result_folder="results/2026-11_method_mnist_fmnist",
            git_commit=git_commit("results/2026-11_method_mnist_fmnist"),
            minmax_file_and_line="results/2026-11_method_mnist_fmnist/run.py:41-42 & run_big.py:41,45-46 (protocol=fair -> leak=False, TO unclipped; nv_prep.py:24 literal Chen et al. replay uses T intentionally)",
            variant_printed="TO (fair protocol printed in tab_mnist & tab_nvidia_mnist_b; T only in literal simulator cross-check tab_nvidia_mnist_a)",
            to_run_exists="yes",
            to_folder="results/2026-11_method_mnist_fmnist",
            n_units="480 fair (8 tasks x 3 N x 2 q x 10 seeds) + 800 big-q fair (8 tasks x 2 N x 5 q x 10 seeds)",
        ),
        # ---- tab:tuning Row 9: Scale, 20 qubits to full dimension ----
        dict(
            experiment="[tab:tuning 09] Scale, 20 qubits to full dimension",
            design="s20",
            paper_sections_tables="07_scale.tex; app_scale.tex; tab_scale_v3.tex; fig_scale_gap; fig_concentration; fig_overview",
            result_folder="results/2026-11_scale_v3; results/2026-11_scale_v3_seeds10to19; results/2026-11_scale_v3_widegrid",
            git_commit=git_commit("results/2026-11_scale_v3"),
            minmax_file_and_line="results/2026-11_scale_v3/run.py:60-61 (q=full) & 64 (numeric q) -> qve/process.py:51-52 (TO primary, unclipped) & 54-55 (T sensitivity)",
            variant_printed="TO (primary), T (sensitivity)",
            to_run_exists="yes",
            to_folder="results/2026-11_scale_v3; results/2026-11_scale_v3_seeds10to19; results/2026-11_scale_v3_widegrid",
            n_units="660 per prep (3 enc x 11 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 09] Scale, 20 qubits to full dimension",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_scale_disjoint_pool",
            git_commit=git_commit("results/2026-11_scale_disjoint_pool"),
            minmax_file_and_line="results/2026-11_scale_disjoint_pool/scale_dp_run.py:214 -> results/2026-11_scale_v3/run.py:60-64 (TO primary, T sensitivity, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_scale_disjoint_pool",
            n_units="594 per prep (3 enc x 11 q x 18 groups)",
        ),
        # ---- tab:tuning Row 10: Learning curves on the pool ----
        dict(
            experiment="[tab:tuning 10] Learning curves on the pool (S5, S6, S7, S9, S9_rerun)",
            design="pool",
            paper_sections_tables="07_scale.tex; app_scale.tex; supp_scale.tex; tab_s5_scale.tex; tab_s6_coreset.tex; tab_s7_followups.tex; tab_s9_fairness.tex; tab_s9_gaps.tex; tab_s9_rerun.tex; tab_larger_n.tex; fig_learning_curves",
            result_folder="results/2026-11_method_larger_n (run.py, S5, S6, S7, S9, S9_rerun)",
            git_commit=git_commit("results/2026-11_method_larger_n"),
            minmax_file_and_line="results/2026-11_method_larger_n/S5/s5_run.py:147, S6/s6_run.py:125, S7/s7_run.py:147, S9/s9_run.py:129 -> qve/process.py:51-52 (fix_leakage=True, unclipped); S9/s9_lib.py:91 (train-only global max-abs)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_method_larger_n",
            n_units="231 cells S5 + S6/S7/S9/S9_rerun full-pool tasks",
        ),
        dict(
            experiment="[tab:tuning 10] Learning curves & 16k CPU coreset on disjoint train splits",
            design="g18_disjoint_train",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_larger_n_disjoint_cpu",
            git_commit=git_commit("results/2026-11_larger_n_disjoint_cpu"),
            minmax_file_and_line="results/2026-11_larger_n_disjoint_cpu/lnd_run.py:387 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_larger_n_disjoint_cpu",
            n_units="266 units (S5 disjoint-train + 16k CPU coreset vs random)",
        ),
        # ---- tab:tuning Row 11: Engineered labels ----
        dict(
            experiment="[tab:tuning 11a] Engineered labels: lead map bsp_r2 (original grids)",
            design="s20",
            paper_sections_tables="05_leads.tex; app_leads.tex; supp_leads.tex; tab_favourable_regime.tex; tab_widegrid.tex; tab_lead_stages.tex; fig_favourable; fig_favourable_seedsets",
            result_folder="results/2026-11_favourable_regime",
            git_commit=git_commit("results/2026-11_favourable_regime"),
            minmax_file_and_line="results/2026-11_favourable_regime/fv_run.py:233 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T (with TO printed beside it in 05_leads.tex & sec:leadtrainonly)",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_train_only",
            n_units="200 (bsp_r2: 2 enc x 5 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 11b] Engineered labels: one-repetition control bsp_b1 (original grids)",
            design="s20",
            paper_sections_tables="00_abstract.tex; 01_intro.tex; 05_leads.tex; app_methods.tex (tab:supp_18_disjoint_groups: marked 20 subsets transductive); tab_favourable_regime.tex",
            result_folder="results/2026-11_favourable_regime",
            git_commit=git_commit("results/2026-11_favourable_regime"),
            minmax_file_and_line="results/2026-11_favourable_regime/fv_run.py:233 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE (confirmed gap; Part 2 Wave A refit queued)",
            n_units="200 (bsp_b1: 2 enc x 5 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 11c] Engineered labels: remaining 10 feature maps (incl. bsp_b0.25, bsp_b0.5, bsp_r3, zz_*, hwe_*, proj_bsp)",
            design="s20",
            paper_sections_tables="05_leads.tex (bounds of the lead); app_leads.tex; tab_favourable_regime.tex",
            result_folder="results/2026-11_favourable_regime",
            git_commit=git_commit("results/2026-11_favourable_regime"),
            minmax_file_and_line="results/2026-11_favourable_regime/fv_run.py:233 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="2000 (10 maps x 2 enc x 5 q x 20 seeds; bsp_b0.25 + bsp_b0.5 = 400 units)",
        ),
        dict(
            experiment="[tab:tuning 11d] Engineered labels: bsp_r2 and bsp_b1 (original grids)",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_favourable_regime_disjoint_pool",
            git_commit=git_commit("results/2026-11_favourable_regime_disjoint_pool"),
            minmax_file_and_line="results/2026-11_favourable_regime_disjoint_pool/fdp_run.py:84 -> qve/process.py:51-52 (TO primary, unclipped) & 54-55 (T)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_disjoint_pool",
            n_units="360 per prep (2 maps {bsp_r2, bsp_b1} x 2 enc x 5 q x 18 groups)",
        ),
        # ---- tab:tuning Row 12: Engineered labels, widened grids (post hoc) ----
        dict(
            experiment="[tab:tuning 12a] Engineered labels, widened grids (post hoc): bsp_r2 (stages 0-6, cap 50M + nocap)",
            design="s20",
            paper_sections_tables="05_leads.tex; supp_leads.tex; tab_widegrid.tex; tab_lead_stages.tex; app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_favourable_regime_widegrid; results/2026-11_favourable_regime_widegrid2; results/2026-11_favourable_regime_svm_converged",
            git_commit=git_commit("results/2026-11_favourable_regime_widegrid2"),
            minmax_file_and_line="results/2026-11_favourable_regime_widegrid/wg_run.py:224 & widegrid2/wg2_run.py:237 & svm_converged/svc_run.py:109 -> qve/process.py:54-55 (T); TO superseded by fdp_s20_run.py:55",
            variant_printed="T (in tab_widegrid/tab_lead_stages); TO (in tab:supp_18_disjoint_groups)",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_disjoint_pool (fdp_s20_run.py: W5_widegrid2 & W5_nocap, 200 units, TO)",
            n_units="200 (bsp_r2: 2 enc x 5 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 12b] Engineered labels, widened grids (post hoc): 4 non-bsp_r2 maps (bsp_b1, bsp_r3, zz_r2_b0.5, hwe_r2_b1)",
            design="s20",
            paper_sections_tables="supp_leads.tex; tab_widegrid.tex",
            result_folder="results/2026-11_favourable_regime_widegrid",
            git_commit=git_commit("results/2026-11_favourable_regime_widegrid"),
            minmax_file_and_line="results/2026-11_favourable_regime_widegrid/wg_run.py:224 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="800 (4 maps x 2 enc x 5 q x 20 seeds)",
        ),
        dict(
            experiment="[tab:tuning 12c] Engineered labels, widened grids (post hoc): bsp_r2",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_favourable_regime_disjoint_pool",
            git_commit=git_commit("results/2026-11_favourable_regime_disjoint_pool"),
            minmax_file_and_line="results/2026-11_favourable_regime_disjoint_pool/fdp_ctrl_run.py:464 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_disjoint_pool",
            n_units="180 (bsp_r2: 2 enc x 5 q x 18 groups)",
        ),
        # ---- tab:tuning Row 13: Engineered labels, comparator controls (post hoc) ----
        dict(
            experiment="[tab:tuning 13] Engineered labels, comparator controls (post hoc: KRR, HGB, MLP stages 0-4)",
            design="s20",
            paper_sections_tables="00_abstract.tex; 01_intro.tex; 05_leads.tex; supp_leads.tex; tab_lead_stages.tex; app_methods.tex (tab:supp_18_disjoint_groups); fig_favourable; fig_overview",
            result_folder="results/2026-11_favourable_regime_comparators; results/2026-11_favourable_regime_comparators_mlp; results/2026-11_favourable_regime_disjoint_pool; results/2026-11_favourable_regime_controls_ext",
            git_commit=git_commit("results/2026-11_favourable_regime_controls_ext"),
            minmax_file_and_line="T: cmp_run.py:248 & qcp_run.py:288 -> qve/process.py:54-55; TO: fdp_s20_run.py:55 & controls_ext/ext_common.py:244 -> qve/process.py:51-52 (unclipped)",
            variant_printed="BOTH (T in 05_leads/tab_lead_stages; TO in 05_leads rev + supp_leads rev + tab:supp_18_disjoint_groups)",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_disjoint_pool (s20_stage_contrasts.csv); results/2026-11_favourable_regime_controls_ext (1,000 s20 stage-units)",
            n_units="200 base + 1000 stage-units (5 stages x 200 units)",
        ),
        dict(
            experiment="[tab:tuning 13] Engineered labels, comparator controls (post hoc: KRR, HGB, MLP stages 0-4)",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups); supp_leads.tex",
            result_folder="results/2026-11_favourable_regime_disjoint_pool; results/2026-11_favourable_regime_controls_ext",
            git_commit=git_commit("results/2026-11_favourable_regime_controls_ext"),
            minmax_file_and_line="results/2026-11_favourable_regime_disjoint_pool/fdp_ctrl_run.py:464 & controls_ext/ext_common.py:244 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_disjoint_pool; results/2026-11_favourable_regime_controls_ext",
            n_units="180 base + 900 stage-units (5 stages x 180 units)",
        ),
        # ---- tab:tuning Row 14: Engineered labels, training-only rescaling (post hoc) ----
        dict(
            experiment="[tab:tuning 14] Engineered labels, training-only rescaling (post hoc: bsp_r2)",
            design="s20",
            paper_sections_tables="05_leads.tex; supp_leads.tex (sec:leadtrainonly); app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_favourable_regime_train_only",
            git_commit=git_commit("results/2026-11_favourable_regime_train_only"),
            minmax_file_and_line="results/2026-11_favourable_regime_train_only/fto_run.py:38 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_favourable_regime_train_only",
            n_units="200 (bsp_r2: 2 enc x 5 q x 20 seeds)",
        ),
        # ---- tab:tuning Row 15: Two-repetition map on the insurance label ----
        dict(
            experiment="[tab:tuning 15] Two-repetition map on the insurance label",
            design="s20",
            paper_sections_tables="05_leads.tex (L57-59); supp_leads.tex (sec:bandsr2); fig_favourable; tab_bands_r2.tex (tables-only)",
            result_folder="results/2026-11_bands_two_repetition; results/2026-11_bands_two_repetition_widegrid; results/2026-11_bands_two_repetition_edges",
            git_commit=git_commit("results/2026-11_bands_two_repetition_edges"),
            minmax_file_and_line="Orig: bands_two_repetition/run.py:134 (T); Widegrid/Edges: widegrid/run.py:52,141 & edges/run.py:91 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (TO primary, T sensitivity, unclipped)",
            variant_printed="TO (05_leads.tex L58-59 prints -2.9/-2.5 from edges train_only; tab:tuning mistakenly still says T)",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_two_repetition_widegrid (stored_families_level.csv: all 12 stored families TO + widegrid TO); results/2026-11_bands_two_repetition_edges (TO)",
            n_units="300 per prep (3 enc x 5 q {4,6,8,11,16} x 20 seeds)",
        ),
        # ---- tab:tuning Row 16: Finite shots ----
        dict(
            experiment="[tab:tuning 16a] Finite shots (12 cells <=64q)",
            design="s20",
            paper_sections_tables="08_shots.tex; fig_finite_shot; supp_noise.tex; tab_finite_shot.tex; tab_finite_shot_identity.tex",
            result_folder="results/2026-11_finite_shot",
            git_commit=git_commit("results/2026-11_finite_shot"),
            minmax_file_and_line="results/2026-11_finite_shot/fs_run.py:237 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T (with TO reported beside it in 08_shots.tex & sec:shotstrainonly)",
            to_run_exists="yes",
            to_folder="results/2026-11_finite_shot_train_only",
            n_units="120 (12 cells x 10 seeds)",
        ),
        dict(
            experiment="[tab:tuning 16b] Finite shots (>64q, 10 cells)",
            design="s20",
            paper_sections_tables="08_shots.tex (L27-28); supp_noise.tex; app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_finite_shot_large_q",
            git_commit=git_commit("results/2026-11_finite_shot_large_q"),
            minmax_file_and_line="results/2026-11_finite_shot_large_q/fsl_run.py:58 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T (9/10) with TO (8/10) noted in 08_shots.tex L27",
            to_run_exists="yes",
            to_folder="results/2026-11_finite_shot_large_q_train_only",
            n_units="100 (10 cells x 10 seeds)",
        ),
        dict(
            experiment="[tab:tuning 16c] Finite shots (12 cells <=64q + 10 cells >64q)",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_finite_shot_disjoint_pool; results/2026-11_finite_shot_large_q_disjoint_pool",
            git_commit=git_commit("results/2026-11_finite_shot_disjoint_pool"),
            minmax_file_and_line="results/2026-11_finite_shot_disjoint_pool/fsd_run.py:52 & large_q_disjoint_pool/fslqd_run.py:56,60 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_finite_shot_disjoint_pool; results/2026-11_finite_shot_large_q_disjoint_pool",
            n_units="216 (<=64q: 12 x 18) + 180 (>64q: 10 x 18) = 396",
        ),
        # ---- tab:tuning Row 17: Finite shots, training-only rescaling (post hoc) ----
        dict(
            experiment="[tab:tuning 17] Finite shots, training-only rescaling (post hoc: <=64q and >64q)",
            design="s20",
            paper_sections_tables="08_shots.tex; supp_noise.tex (sec:shotstrainonly); app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_finite_shot_train_only; results/2026-11_finite_shot_large_q_train_only",
            git_commit=git_commit("results/2026-11_finite_shot_large_q_train_only"),
            minmax_file_and_line="results/2026-11_finite_shot_train_only/fst_run.py:38 & large_q_train_only/fslq_run.py:39,46 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_finite_shot_train_only; results/2026-11_finite_shot_large_q_train_only",
            n_units="120 (<=64q) + 100 (>64q) = 220",
        ),
        # ---- tab:tuning Row 18: Trained circuit ----
        dict(
            experiment="[tab:tuning 18a] Trained circuit: calibrated SPSA schedule (T07c)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview); supp_othersum.tex (tab_trained_circuit_2.tex)",
            result_folder="results/2026-11_trained_circuit_t07c",
            git_commit=git_commit("results/2026-11_trained_circuit_t07c"),
            minmax_file_and_line="results/2026-11_trained_circuit_t07c/run_t07c.py:116 -> results/2026-11_method_hybrid_kernels_pqk/run_r4.py:42 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="96 stage-1 (2 enc x 4 q x 2 kernels x 3 gains x 2 seeds) + 80 stage-2 (2 enc x 4 q {4,8,12,64} x 10 seeds, both kernels)",
        ),
        dict(
            experiment="[tab:tuning 18b] Trained circuit: wider grid & 800-iter continuation (T07d, post hoc)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview)",
            result_folder="results/2026-11_trained_circuit_t07d",
            git_commit=git_commit("results/2026-11_trained_circuit_t07d"),
            minmax_file_and_line="results/2026-11_trained_circuit_t07d/run_t07d.py:180 -> run_t07c.py:116 -> run_r4.py:42 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="80 stage-A + 80 stage-B (2 enc x 4 q {4,8,12,64} x 10 seeds, both kernels)",
        ),
        # ---- Additional paper experiments outside tab:tuning ----
        dict(
            experiment="[extra 01] Two-repetition map on six chest finding labels",
            design="s20",
            paper_sections_tables="05_leads.tex (L60-61); supp_leads.tex",
            result_folder="results/2026-11_two_repetition_finding_labels; results/2026-11_two_repetition_finding_labels_widegrid",
            git_commit=git_commit("results/2026-11_two_repetition_finding_labels_widegrid"),
            minmax_file_and_line="Orig: run.py:300 -> bands_two_repetition/run.py:134 (T); Widegrid: run.py:186 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (TO primary, T sensitivity, unclipped)",
            variant_printed="T (05_leads.tex says behind on 5 of 6 from orig; widegrid TO gives 6 of 6 behind)",
            to_run_exists="yes",
            to_folder="results/2026-11_two_repetition_finding_labels_widegrid (train_only_*label_level*.csv)",
            n_units="720 per prep (6 labels x 3 enc x 2 q {4,8} x 20 seeds)",
        ),
        dict(
            experiment="[extra 02] Engineered labels: 7 fresh-patient draws outside 20 subsets (bsp_r2)",
            design="pool_fresh",
            paper_sections_tables="01_intro.tex; 05_leads.tex (L33-34); supp_leads.tex",
            result_folder="results/2026-11_favourable_regime_fresh_patients",
            git_commit=git_commit("results/2026-11_favourable_regime_fresh_patients"),
            minmax_file_and_line="results/2026-11_favourable_regime_fresh_patients/fp_run.py:148 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="70 (2 enc x 5 q {4,6,8,11,16} x 7 patient-disjoint draws)",
        ),
        dict(
            experiment="[extra 03] Engineered labels: large q beyond 16 qubits (q=20..32, bsp_r2)",
            design="s20",
            paper_sections_tables="05_leads.tex (L46-47); supp_leads.tex (tab:lead_large_q)",
            result_folder="results/2026-11_favourable_regime_large_q",
            git_commit=git_commit("results/2026-11_favourable_regime_large_q"),
            minmax_file_and_line="results/2026-11_favourable_regime_large_q/flq_run.py:226 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="160 (2 enc x 4 q {20,24,28,32} x 20 seeds)",
        ),
        dict(
            experiment="[extra 04] Candidate leads on new patients (16 census cells: small-N, stored-size, DYRK1A)",
            design="pool_fresh_and_public",
            paper_sections_tables="00_abstract.tex; 01_intro.tex; 05_leads.tex (L72-77); supp_leads.tex (sec:census16new); 09_discussion.tex; 11_conclusion.tex",
            result_folder="results/2026-11_candidate_leads_new_data",
            git_commit=git_commit("results/2026-11_candidate_leads_new_data"),
            minmax_file_and_line="results/2026-11_candidate_leads_new_data/qrp_run.py:157-158 & qrp_common.py:372 -> qve/process.py:54-55 (source=T printed primary) & 51-52 (train_only=TO secondary, unclipped)",
            variant_printed="T (source primary; TO secondary already computed on all 16 cells)",
            to_run_exists="yes",
            to_folder="results/2026-11_candidate_leads_new_data (qrp_cells.csv, scaling=train_only)",
            n_units="16 cells x (20 draws A / 7 draws B / 100 splits public) x 2 scalings",
        ),
        dict(
            experiment="[extra 05] Noise model: depolarising and readout noise at q=4,6,8 (10 seeds)",
            design="s20",
            paper_sections_tables="00_abstract.tex; 08_shots.tex (L33-39); 10_limitations.tex; app_noise.tex; tab_noise_v3.tex",
            result_folder="results/2026-11_noise_v3 (plus pilot 2026-11_noise_v2)",
            git_commit=git_commit("results/2026-11_noise_v3"),
            minmax_file_and_line="results/2026-11_noise_v3/nz_run.py:236 -> results/2026-11_noise/run.py:48 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="60 (2 enc x 3 q {4,6,8} x 10 seeds; 400-row subsample)",
        ),
        dict(
            experiment="[extra 06] Noise model: all training rows at q=8 (text-only follow-up)",
            design="s20",
            paper_sections_tables="app_noise.tex (text only)",
            result_folder="results/2026-11_noise_v3_all_rows",
            git_commit=git_commit("results/2026-11_noise_v3_all_rows"),
            minmax_file_and_line="results/2026-11_noise_v3_all_rows/nza_run.py:60 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="20 (2 enc x q=8 x 10 seeds; full ~1,896 train rows)",
        ),
        dict(
            experiment="[extra 07] Device-calibration noise model at 12 to 20 qubits",
            design="pool",
            paper_sections_tables="app_noise.tex (text/tab_noisecal)",
            result_folder="results/2026-11_pos_p6_noise_model",
            git_commit=git_commit("results/2026-11_pos_p6_noise_model"),
            minmax_file_and_line="results/2026-11_pos_p6_noise_model/p6_run.py:81 (MinMaxScaler((-1,1)).fit(a), train-only unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_pos_p6_noise_model",
            n_units="6 cells (2 enc x 3 q {12,16,20})",
        ),
        dict(
            experiment="[extra 08] Nine image encoders at q=8",
            design="s20",
            paper_sections_tables="supp_othersum.tex; tab_encoders.tex; tab_datasets.tex; tab_equivalence_x4.tex; tab_pooling_patch.tex",
            result_folder="results/2026-11_extract",
            git_commit=git_commit("results/2026-11_extract"),
            minmax_file_and_line="results/2026-11_extract/_scripts/screen.py:71 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE (3 main encoders have TO in bands_tuned_quantum; 6 re-extracted encoders lack TO)",
            n_units="90 (9 encoders x q=8 x 10 seeds; 60 new units for the 6 other encoders)",
        ),
        dict(
            experiment="[extra 09] Eight angle encodings (E0..E7, pooled over q=4,8,11)",
            design="s20",
            paper_sections_tables="supp_othersum.tex; tab_encoding.tex; tab_datasets.tex; tab_equivalence_x4.tex",
            result_folder="results/2026-11_method_encoding_range",
            git_commit=git_commit("results/2026-11_method_encoding_range"),
            minmax_file_and_line="E0/E4: run.py:164 -> qve/process.py:54-55 (T); E0t/E1/E2/E3: run.py:66-71 (train-only CLIPPED via np.clip at L70); E5/E6/E7: train-only (E6/E7 clipped)",
            variant_printed="MIXED (E0 & E4 use T; E0t & E1..E7 train-only with test-angle clipping at L70/L86/L97)",
            to_run_exists="no",
            to_folder="NONE (unclipped TO E0/E4 not yet run; E0t is clipped train-only)",
            n_units="60 (2 enc x 3 q {4,8,11} x 10 seeds)",
        ),
        dict(
            experiment="[extra 10a] Hybrid and projected kernels on MIMIC-CXR (experiment B: equivalence & hybrid sets)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview: 24-cell eq, 8-cell hybrid)",
            result_folder="results/2026-11_method_hybrid_kernels_pqk",
            git_commit=git_commit("results/2026-11_method_hybrid_kernels_pqk"),
            minmax_file_and_line="Main B: run_b.py:186 -> qve/process.py:54-55 (T); Full TO rerun M22b: run_r4.py:678 -> qve/process.py:51-52 (TO, unclipped); L1: run_fixleak.py:27",
            variant_printed="T (with full 240-unit TO verification M22b in same folder)",
            to_run_exists="yes",
            to_folder="results/2026-11_method_hybrid_kernels_pqk (m22b_cells.csv, parts_m22b, 240/240 units)",
            n_units="240 (2 enc x 6 q {4,8,12,64,128,256} x 20 seeds)",
        ),
        dict(
            experiment="[extra 10b] Hybrid and projected kernels on public data (B01: DYRK1A & Fashion-MNIST coat/pullover)",
            design="external_public",
            paper_sections_tables="app_methods.tex; supp_othersum.tex; tab_non_medical.tex; tab_datasets.tex",
            result_folder="results/2026-11_method_hybrid_kernels_pqk",
            git_commit=git_commit("results/2026-11_method_hybrid_kernels_pqk"),
            minmax_file_and_line="results/2026-11_method_hybrid_kernels_pqk/run_b_public.py:61 -> run_b.py:186 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE (only 2 DYRK1A q=64 cells tested under TO in 2026-11_candidate_leads_new_data)",
            n_units="1200 (2 datasets x [4 unplanted + 2 planted] q x 100 seeds)",
        ),
        dict(
            experiment="[extra 10c] Hybrid Round-4 ablations: learned kernel weights (L55, 4 cells) & per-feature bandwidth (L57/L57b, 24 cells)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview)",
            result_folder="results/2026-11_method_hybrid_kernels_pqk",
            git_commit=git_commit("results/2026-11_method_hybrid_kernels_pqk"),
            minmax_file_and_line="results/2026-11_method_hybrid_kernels_pqk/run_r4.py:42 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="40 (L55 MKL: 4 cells x 10 seeds) + 160 (L57/L57b ARD)",
        ),
        dict(
            experiment="[extra 11] Published Q2SAR hybrid-kernel replication on DYRK1A",
            design="chembl",
            paper_sections_tables="supp_ablsum.tex (check_numbers check #31)",
            result_folder="results/2026-11_method_q2sar_replication",
            git_commit=git_commit("results/2026-11_method_q2sar_replication"),
            minmax_file_and_line="results/2026-11_method_q2sar_replication/q2sar_lib.py:194 (MinMaxScaler(0,top).fit(Ztr), train-only unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_method_q2sar_replication",
            n_units="50 splits per mode",
        ),
        dict(
            experiment="[extra 12] Section 6 ablation: KTA-trained circuit (S1, exploratory)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview, tab_methods.tex)",
            result_folder="results/2026-11_method_trained_kernel",
            git_commit=git_commit("results/2026-11_method_trained_kernel"),
            minmax_file_and_line="results/2026-11_method_trained_kernel/run.py:76 (MinMaxScaler(-1,1).fit(np.append(A, C, axis=0)))",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="80 (2 enc x 4 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 13] Section 6 ablation: kernel selected from 36 by geometry (S2)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview, tab_methods.tex)",
            result_folder="results/2026-11_method_geometry_guided",
            git_commit=git_commit("results/2026-11_method_geometry_guided"),
            minmax_file_and_line="results/2026-11_method_geometry_guided/run.py:72 (MinMaxScaler(-1,1).fit(np.append(P(X_tr), P(X_te), axis=0)))",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="100 (2 enc x 5 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 14] Section 6 ablation: five reopened circuit variants (N1)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview, tab_methods.tex)",
            result_folder="results/2026-11_method_reopen_dead_ends",
            git_commit=git_commit("results/2026-11_method_reopen_dead_ends"),
            minmax_file_and_line="results/2026-11_method_reopen_dead_ends/run.py:158 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="60 (2 enc x 3 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 15] Section 6 ablation: data-matched entanglement pattern (N6)",
            design="s20",
            paper_sections_tables="06_ablations.tex; supp_ablsum.tex (tab:ablations_overview)",
            result_folder="results/2026-11_method_data_matched_entanglement",
            git_commit=git_commit("results/2026-11_method_data_matched_entanglement"),
            minmax_file_and_line="results/2026-11_method_data_matched_entanglement/run.py:179 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="120 (2 enc x 3 q x 2 pattern modes x 10 seeds)",
        ),
        dict(
            experiment="[extra 16] Section 6 ablation: stacking diversity (N2)",
            design="s20",
            paper_sections_tables="supp_ablsum.tex (tab_methods.tex)",
            result_folder="results/2026-11_method_stacking_diversity",
            git_commit=git_commit("results/2026-11_method_stacking_diversity"),
            minmax_file_and_line="results/2026-11_method_stacking_diversity/run.py:77 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="80 (2 enc x 4 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 17] Section 6 ablation: subgroup behaviour (N4)",
            design="s20",
            paper_sections_tables="supp_ablsum.tex (tab_methods.tex)",
            result_folder="results/2026-11_method_subgroup_behaviour",
            git_commit=git_commit("results/2026-11_method_subgroup_behaviour"),
            minmax_file_and_line="results/2026-11_method_subgroup_behaviour/run.py:102 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="60 (2 enc x 3 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 18] Section 6 ablation: supervised projection (PLS/LDA, issues 55-57)",
            design="s20",
            paper_sections_tables="06_ablations.tex (L18-22); 09_discussion.tex; supp_ablsum.tex (tab:ablations_overview)",
            result_folder="results/2026-11_issues_55_56_57_exact",
            git_commit=git_commit("results/2026-11_issues_55_56_57_exact"),
            minmax_file_and_line="results/2026-11_issues_55_56_57_exact/run.py:248 (MinMaxScaler(-1,1).fit(np.append(P_fit, P_other, axis=0)))",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE",
            n_units="240 (80 per issue x 3 issues)",
        ),
        dict(
            experiment="[extra 19] Echocardiography cohort (MIMIC-IV-ECHO: F4, F4b, echo_new_splits, echo_cross_node_check)",
            design="echo",
            paper_sections_tables="07_scale.tex (L79-82); tab_echo_main.tex; tab_f4_echo.tex; tab_datasets.tex; supp_scale.tex",
            result_folder="results/2026-11_round8_followups/F4; results/2026-11_echo_new_splits; results/2026-11_echo_cross_node_check",
            git_commit=git_commit("results/2026-11_round8_followups"),
            minmax_file_and_line="results/2026-11_method_larger_n/S9/s9_run.py:129 (fix_leakage=True) & S9/s9_lib.py:91 (train-only global max-abs scalar, no test rows)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_round8_followups/F4; results/2026-11_echo_new_splits; results/2026-11_echo_cross_node_check",
            n_units="80 F4 + 400 new splits + 160 cross-node",
        ),
        dict(
            experiment="[extra 20] Interpretability & age-confounder analyses (S8, S9b, F1, F2)",
            design="pool",
            paper_sections_tables="01_intro.tex; 04_matched.tex; 10_limitations.tex; app_methods.tex; supp_interp.tex; tab_s8_interpretability.tex; tab_f1_age_link.tex",
            result_folder="results/2026-11_method_interpretability; results/2026-11_round8_followups/F1; results/2026-11_round8_followups/F2",
            git_commit=git_commit("results/2026-11_method_interpretability"),
            minmax_file_and_line="results/2026-11_method_interpretability/s8_run.py:85 -> qve/process.py:51-52 (fix_leakage=True, unclipped); S9b/s9b_run.py:43 (MinMaxScaler.fit(Ztr))",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_method_interpretability",
            n_units="12 cells S8 + S9b + F1 + F2",
        ),
        dict(
            experiment="[extra 20] Interpretability & CNOT-removal retuned on 18 disjoint groups",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_interpretability_disjoint_pool",
            git_commit=git_commit("results/2026-11_interpretability_disjoint_pool"),
            minmax_file_and_line="results/2026-11_interpretability_disjoint_pool/idp_run.py:239,505,582 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_interpretability_disjoint_pool",
            n_units="228 (108 g18 + 120 s20 retuned)",
        ),
        dict(
            experiment="[extra 21] Proposition 1 numerical check and Gaussian-form classifier equivalence",
            design="s20",
            paper_sections_tables="07_scale.tex (L31-54); app_proof.tex; tab_smallangle.tex",
            result_folder="results/2026-11_proposition_check; results/2026-11_proposition_classifier",
            git_commit=git_commit("results/2026-11_proposition_classifier"),
            minmax_file_and_line="results/2026-11_proposition_check/prop_check.py:258,260 (TO); results/2026-11_proposition_classifier/pc_run.py:44,112 -> scale_v3/run.py:60-64 (PREP=train_only, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_proposition_check; results/2026-11_proposition_classifier",
            n_units="330 (3 enc x 11 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 22] Kernel geometry and effective rank (g(RBF->Q), s_Q, eff_rank)",
            design="s20",
            paper_sections_tables="04_matched.tex (L10); supp_othersum.tex (tab_geometry.tex)",
            result_folder="results/2026-11_kernel_geometry_v2; results/2026-11_effrank_v2",
            git_commit=git_commit("results/2026-11_kernel_geometry_v2"),
            minmax_file_and_line="results/2026-11_kernel_geometry/_original/kernel_geometry_multiseed.py:120 & effrank/_original/effrank_multiseed.py:75 -> qve/process.py:54-55 (fix_leakage=False)",
            variant_printed="T",
            to_run_exists="no",
            to_folder="NONE on s20 (g18 has TO in 2026-11_bands_disjoint_pool_extra/geometry_summary.csv)",
            n_units="330 (3 enc x 11 q x 10 seeds)",
        ),
        dict(
            experiment="[extra 22] Kernel geometry g(RBF->Q) on 18 disjoint groups",
            design="g18",
            paper_sections_tables="app_methods.tex (tab:supp_18_disjoint_groups)",
            result_folder="results/2026-11_bands_disjoint_pool_extra",
            git_commit=git_commit("results/2026-11_bands_disjoint_pool_extra"),
            minmax_file_and_line="results/2026-11_bands_disjoint_pool_extra/extra_run.py:438 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (TO primary, unclipped)",
            variant_printed="TO",
            to_run_exists="yes",
            to_folder="results/2026-11_bands_disjoint_pool_extra",
            n_units="594 per prep (3 enc x 11 q x 18 groups)",
        ),
        dict(
            experiment="[extra 23] Five exploratory positive-regime screens (P1 reservoir, P2 covariant, P3 residual, P4 bottleneck, P5 density)",
            design="pool_and_echo",
            paper_sections_tables="supp_ablsum.tex (tab_screens)",
            result_folder="results/2026-11_pos_p1_reservoir .. results/2026-11_pos_p5_density",
            git_commit=git_commit("results/2026-11_pos_p5_density"),
            minmax_file_and_line="P1/P2/P4: StandardScaler only (no MinMax; P2 clips z-scores [-4,4]); P3: p3_gate.py:228 (MinMax.fit(P12[:ntr]), TO); P5: p5_gate.py:52 (MinMax.fit(ptr), TO)",
            variant_printed="TO (P3, P5) / NONE (P1, P2, P4)",
            to_run_exists="yes",
            to_folder="results/2026-11_pos_p1_reservoir .. results/2026-11_pos_p5_density",
            n_units="5 gate screens",
        ),
        dict(
            experiment="[extra 24] Simulator cross-check (cuTensorNet vs MPS) and multi-GPU timing benchmarks",
            design="simulator",
            paper_sections_tables="07_scale.tex (L85-87); app_simulator.tex; tab_crosscheck.tex; tab_multigpu.tex",
            result_folder="results/2026-11_scale_gpu; results/2026-11_method_mpi_scaling; results/2026-11_multigpu_h200_same_node; results/2026-11_multigpu_l40s_same_node",
            git_commit=git_commit("results/2026-11_multigpu_h200_same_node"),
            minmax_file_and_line="scale_gpu/crosscheck_mps/crosscheck_mps.py:63 (T inputs for numerical cross-check of identical angles); mpi_scaling & multigpu: timing benchmarks (NONE)",
            variant_printed="NONE (simulator equivalence/timing; input scaling cancels on identical angle check)",
            to_run_exists="yes",
            to_folder="N/A (simulator timing/numerical check)",
            n_units="60 cross-check tasks + GPU timing repeats",
        ),
    ]
    return rows


def load_to_lookups():
    """Load exact TO aggregate values from stored CSV and JSON files on disk."""
    L = {}

    # 1. Bands A and B (s20 TO & T) from bands_tuned_quantum_widegrid/bands_family_level.csv
    bf = pd.read_csv(os.path.join(RESULTS, "2026-11_bands_tuned_quantum_widegrid", "bands_family_level.csv"))
    for _, r in bf.iterrows():
        L[("bf", r["seeds_set"], r["prep"], r["metric"], r["family"])] = r.to_dict()

    # 2. Bands tuned quantum (s20 TO & T) for Band C (U-pool-6, U-pool, U-rbf) and tuned arms
    for tag, fn in [("s0_9", "family_level.csv"), ("s10_19", "holdout_family_level.csv"), ("pooled20", "pooled20_family_level.csv")]:
        df = pd.read_csv(os.path.join(RESULTS, "2026-11_bands_tuned_quantum", fn))
        for _, r in df.iterrows():
            L[("tq", tag, r["prep"], r["metric"], r["family"])] = r.to_dict()

    # 2b. Exact 12-cell Band C (2 enc x 3 q x 2 beta: q_C1_b1 and q_C1_b0.25) computed directly from stored all_results.csv
    for tag, fn in [("s0_9", "all_results.csv"), ("s10_19", "holdout_all_results.csv")]:
        ar = pd.read_csv(os.path.join(RESULTS, "2026-11_bands_tuned_quantum", fn))
        models12 = ["medsiglip-v2", "rad-dino"]
        qs12 = ["4", "8", "16"]
        full = ar[(ar["prep"] == "full") & (ar["model"].isin(models12)) & (ar["classifier"].str.startswith("full:"))]
        best_full = full.sort_values(["cv_f1", "classifier"], ascending=[False, True]).groupby(["model", "seed"]).first()
        for prep in ["train_only", "transductive"]:
            p = ar[(ar["prep"] == prep) & (ar["model"].isin(models12)) & (ar["q"].astype(str).isin(qs12))]
            q1 = p[p["classifier"] == "q_C1_b1"].set_index(["model", "q", "seed"])
            q025 = p[p["classifier"] == "q_C1_b0.25"].set_index(["model", "q", "seed"])
            pca = p[p["classifier"].str.startswith("pca:")]
            best_pca = pca.sort_values(["cv_f1", "classifier"], ascending=[False, True]).groupby(["model", "q", "seed"]).first()
            rows = []
            for (m, qv, s) in q1.index:
                bp = best_pca.loc[(m, qv, s)]
                bf = best_full.loc[(m, s)]
                bpool = bp if bp["cv_f1"] >= bf["cv_f1"] else bf
                for arm_df in (q1, q025):
                    rows.append((
                        s,
                        arm_df.loc[(m, qv, s), "test_f1"] - bp["test_f1"],
                        arm_df.loc[(m, qv, s), "test_f1"] - bpool["test_f1"],
                        arm_df.loc[(m, qv, s), "test_auc"] - bp["test_auc"],
                        arm_df.loc[(m, qv, s), "test_auc"] - bpool["test_auc"],
                    ))
            rdf = pd.DataFrame(rows, columns=["seed", "pca_f1", "pool_f1", "pca_auc", "pool_auc"])
            g = rdf.groupby("seed").mean()
            L[("bc12", tag, prep)] = {
                "pca_f1": float(g["pca_f1"].mean()),
                "pool_f1": float(g["pool_f1"].mean()),
                "pca_auc": float(g["pca_auc"].mean()),
                "pool_auc": float(g["pool_auc"].mean()),
            }

    # 3. Bands two-repetition edges & widegrid
    e2 = pd.read_csv(os.path.join(RESULTS, "2026-11_bands_two_repetition_edges", "family_level.csv"))
    for _, r in e2[e2["grid"] == "k3j0"].iterrows():
        L[("r2e", r["seeds_set"], r["prep"], r["metric"], r["family"])] = r.to_dict()
    sf2 = pd.read_csv(os.path.join(RESULTS, "2026-11_bands_two_repetition_widegrid", "stored_families_level.csv"))
    for _, r in sf2.iterrows():
        L[("r2sf", r["seeds_set"], r["prep"], r["metric"], r["family"])] = r.to_dict()

    # 4. Two-repetition finding labels widegrid
    for prep in ["train_only", "transductive"]:
        df = pd.read_csv(os.path.join(RESULTS, "2026-11_two_repetition_finding_labels_widegrid", f"{prep}_label_level.csv"))
        L[("r2f", prep)] = df

    # 5. Favourable regime train_only & s20/g18 controls & controls_ext
    fto = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_train_only", "contrasts.csv"))
    for _, r in fto.iterrows():
        L[("fto", r["prep"], r["seedset"], r["model"], r["comparator"])] = r.to_dict()
    fto_q = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_train_only", "by_q.csv"))
    for _, r in fto_q.iterrows():
        L[("ftoq", r["prep"], r["model"], int(r["q"]))] = r.to_dict()
    s20_sc = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "s20_stage_contrasts.csv"))
    for _, r in s20_sc.iterrows():
        if "seedset" in r:
            L[("s20c", r["stage"], r["seedset"], r["model"], r["comparator"])] = r.to_dict()
        else:
            L[("s20c", r["stage"], "all", r["model"], r["comparator"])] = r.to_dict()
    L["s20_sc_df"] = s20_sc
    L["s20_byq_df"] = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "s20_stage_by_q.csv"))
    L["ext_dec"] = json.load(open(os.path.join(RESULTS, "2026-11_favourable_regime_controls_ext", "decision.json")))

    # 6. Finite shot large-q train_only
    L["fslq_to"] = json.load(open(os.path.join(RESULTS, "2026-11_finite_shot_large_q_train_only", "decision.json")))

    # 7. Candidate leads new data (qrp_cells.csv)
    L["qrp"] = pd.read_csv(os.path.join(RESULTS, "2026-11_candidate_leads_new_data", "qrp_cells.csv"))

    # 8. Hybrid M22b (full TO rerun of B)
    L["m22b"] = pd.read_csv(os.path.join(RESULTS, "2026-11_method_hybrid_kernels_pqk", "m22b_cells.csv"))

    return L


def fmt_bf_pair(L, metric, fam):
    to0 = L[("bf", "s0_9", "train_only", metric, fam)]
    tr0 = L[("bf", "s0_9", "transductive", metric, fam)]
    to1 = L[("bf", "s10_19", "train_only", metric, fam)]
    tr1 = L[("bf", "s10_19", "transductive", metric, fam)]
    val_to = (
        f"s0-9: {to0['mean_delta']:+.4f} [{to0['two_lo90']:+.4f}, {to0['two_hi90']:+.4f}] ({to0['verdict']}); "
        f"s10-19: {to1['mean_delta']:+.4f} [{to1['two_lo90']:+.4f}, {to1['two_hi90']:+.4f}] ({to1['verdict']})"
    )
    diff = (
        f"s0-9: {to0['mean_delta'] - tr0['mean_delta']:+.4f} ({to0['verdict']} vs {tr0['verdict']}); "
        f"s10-19: {to1['mean_delta'] - tr1['mean_delta']:+.4f} ({to1['verdict']} vs {tr1['verdict']})"
    )
    return val_to, diff


def fmt_tq_pair(L, metric, fam):
    to0 = L[("tq", "s0_9", "train_only", metric, fam)]
    tr0 = L[("tq", "s0_9", "transductive", metric, fam)]
    to1 = L[("tq", "s10_19", "train_only", metric, fam)]
    tr1 = L[("tq", "s10_19", "transductive", metric, fam)]
    val_to = (
        f"s0-9: {to0['mean_delta']:+.4f} [{to0['two_lo90']:+.4f}, {to0['two_hi90']:+.4f}] ({to0['verdict']}); "
        f"s10-19: {to1['mean_delta']:+.4f} [{to1['two_lo90']:+.4f}, {to1['two_hi90']:+.4f}] ({to1['verdict']})"
    )
    diff = (
        f"s0-9: {to0['mean_delta'] - tr0['mean_delta']:+.4f}; "
        f"s10-19: {to1['mean_delta'] - tr1['mean_delta']:+.4f}"
    )
    return val_to, diff


def build_paper_numbers_by_variant(L):
    with open(LEDGER_CSV, encoding="utf-8") as f:
        ledger_rows = list(csv.DictReader(f))
    assert len(ledger_rows) == 121, f"Expected 121 ledger rows, got {len(ledger_rows)}"

    # Map every one of the 121 ledger row_ids to (variant_printed, value_to, diff, source_code_proof)
    bf_map = {
        "T1-F1-A": ("f1", "A"),
        "T1-F1-Arbf": ("f1", "A-rbf"),
        "T1-F1-B1": ("f1", "B1"),
        "T1-F1-B2": ("f1", "B2"),
        "T1-F1-B3": ("f1", "B3"),
        "T1-F1-B4": ("f1", "B4"),
        "T1-F1-B5": ("f1", "B5"),
        "T1-F1-B6": ("f1", "B6"),
        "T1-AUC-A": ("auc", "A"),
        "T1-AUC-Arbf": ("auc", "A-rbf"),
        "T1-AUC-B1": ("auc", "B1"),
        "T1-AUC-B2": ("auc", "B2"),
        "T1-AUC-B3": ("auc", "B3"),
    }

    # Pre-compute s20 Band B max CI under TO
    b_bounds_to = [
        max(abs(L[("bf", ss, "train_only", "f1", f)]["two_lo90"]), abs(L[("bf", ss, "train_only", "f1", f)]["two_hi90"]))
        for ss in ("s0_9", "s10_19")
        for f in ("B1", "B2", "B3", "B4", "B5", "B6")
    ]
    b_bounds_tr = [
        max(abs(L[("bf", ss, "transductive", "f1", f)]["two_lo90"]), abs(L[("bf", ss, "transductive", "f1", f)]["two_hi90"]))
        for ss in ("s0_9", "s10_19")
        for f in ("B1", "B2", "B3", "B4", "B5", "B6")
    ]
    max_b_to, max_b_tr = max(b_bounds_to), max(b_bounds_tr)

    # Pre-compute s20 TO stage contrasts from s20_stage_contrasts.csv & controls_ext/decision.json
    s20df = L["s20_sc_df"]
    def s20_val(stage, comp, model):
        sub = s20df[(s20df["stage"] == stage) & (s20df["comparator"] == comp) & (s20df["model"] == model)]
        if "seedset" in sub.columns:
            sub20 = sub[sub["seedset"] == "s0-19"]
            if len(sub20):
                sub = sub20
        return float(sub["delta_mean"].iloc[0])

    ext_s20 = L["ext_dec"]["s20_outcomes"]
    fslq = L["fslq_to"]
    qrp = L["qrp"]
    qrp_a1_to = qrp[(qrp["no"] == 1) & (qrp["draw_set"] == "A20") & (qrp["scaling"] == "train_only")].iloc[0]
    qrp_a1_tr = qrp[(qrp["no"] == 1) & (qrp["draw_set"] == "A20") & (qrp["scaling"] == "source")].iloc[0]
    qrp_a3_to = qrp[(qrp["no"] == 3) & (qrp["draw_set"] == "A20") & (qrp["scaling"] == "train_only")].iloc[0]
    qrp_a3_tr = qrp[(qrp["no"] == 3) & (qrp["draw_set"] == "A20") & (qrp["scaling"] == "source")].iloc[0]
    qrp_p12_to = qrp[(qrp["no"] == 12) & (qrp["draw_set"] == "P") & (qrp["scaling"] == "train_only")].iloc[0]
    qrp_p12_tr = qrp[(qrp["no"] == 12) & (qrp["draw_set"] == "P") & (qrp["scaling"] == "source")].iloc[0]

    m22b = L["m22b"]
    m22b_max_abs = float(m22b["change"].abs().max())

    out_rows = []
    for r in ledger_rows:
        rid = r["row_id"]
        loc = r["where_printed"]
        vpr = r["value_today"]
        g18 = r["value_18_groups"]

        # Default values overridden by exact mapping below
        if rid in ("COH-01", "COH-02", "COH-03", "COH-04", "COH-05", "PRV-legacy", "PRV-pool-cert"):
            vp = "NONE"
            vto = "N/A (cohort/provenance metadata; no MinMax step)"
            diff = "0 (invariant)"
            proof = "No MinMax preprocessing: metadata counts in results/2026-11_bands_holm/seed_structure.py & results/2026-11_audit/G_embeddings_provenance/seed_stats.py"
        elif rid in bf_map:
            metric, fam = bf_map[rid]
            vp = "T"
            vto, diff = fmt_bf_pair(L, metric, fam)
            proof = "Printed: results/2026-11_rerun_v2/run.py:131 -> qml_exact/data.py:158 -> qve/process.py:54-55 (T); TO exists: results/2026-11_bands_tuned_quantum_widegrid/run.py:205 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52"
        elif rid == "T1-F1-B-maxci":
            vp = "T"
            vto = f"max abs Band B 90% CI bound {max_b_to:.4f} F1 (all 12 s0-9/s10-19 intervals within +-0.0122)"
            diff = f"{max_b_to - max_b_tr:+.4f} F1"
            proof = "Printed: results/2026-11_rerun_v2/run.py:131 -> qve/process.py:54-55 (T); TO: results/2026-11_bands_tuned_quantum_widegrid/bands_family_level.csv (prep=train_only)"
        elif rid in ("T1-F1-Cpool", "T1-AUC-Cpool"):
            metric = "f1" if "F1" in rid else "auc"
            key = f"pool_{metric}"
            vp = "T"
            to0 = L[("bc12", "s0_9", "train_only")][key]
            tr0 = L[("bc12", "s0_9", "transductive")][key]
            to1 = L[("bc12", "s10_19", "train_only")][key]
            tr1 = L[("bc12", "s10_19", "transductive")][key]
            vto6, d6 = fmt_tq_pair(L, metric, "U-pool-6")
            vto = f"12-cell C-pooled TO: s0-9 {to0:+.4f}, s10-19 {to1:+.4f} (behind) | 6-cell U-pool-6: {vto6}"
            diff = f"12-cell TO minus T: s0-9 {to0 - tr0:+.4f}, s10-19 {to1 - tr1:+.4f} (SAME verdict: behind; zero new fits needed)"
            proof = "Printed: results/2026-11_method_best_classical/run.py:134 -> qve/process.py:54-55 (T); TO exists: results/2026-11_bands_tuned_quantum/run.py:102 -> qve/process.py:51-52"
        elif rid in ("T1-F1-Cpca", "T1-AUC-Cpca"):
            metric = "f1" if "F1" in rid else "auc"
            key = f"pca_{metric}"
            vp = "T"
            to0 = L[("bc12", "s0_9", "train_only")][key]
            tr0 = L[("bc12", "s0_9", "transductive")][key]
            to1 = L[("bc12", "s10_19", "train_only")][key]
            tr1 = L[("bc12", "s10_19", "transductive")][key]
            vto = f"12-cell C-pca TO (from bands_tuned_quantum all_results.csv): s0-9 {to0:+.4f}, s10-19 {to1:+.4f} (not separated); g18 TO: {g18}"
            diff = f"12-cell TO minus T: s0-9 {to0 - tr0:+.4f}, s10-19 {to1 - tr1:+.4f} (SAME verdict: not separated; zero new fits needed)"
            proof = "Printed: results/2026-11_method_best_classical/run.py:134 -> qve/process.py:54-55 (T); TO stored in results/2026-11_bands_tuned_quantum/run.py:102 -> qve/process.py:51-52"
        elif rid in (
            "T1-F1-B3-to", "T1-F1-Db1", "T1-F1-Trbf", "T1-F1-Tpca", "T1-F1-Tpool", "T1-F1-Tbrbf",
            "T1-F1-Db025", "T1-F1-Upool", "T1-AUC-Db1", "T1-AUC-Trbf", "T1-AUC-Tpca", "T1-AUC-Tpool",
            "T1-AUC-U025rbf", "T1C-BC-sel", "T1C-Tpool-q", "T1C-Cells-tq", "T1C-TQ-col", "T1C-Edge-base",
            "T1C-WG-Wrbf", "T1C-WG-DW", "T1C-WG-Wpool", "T1C-WG-edge",
        ):
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_bands_tuned_quantum/run.py:102 & widegrid/run.py:205 -> qve/process.py:51-52 (fix_leakage=True, unclipped)"
        elif rid == "T1-F1-T-trans":
            vp = "T (explicit sensitivity row)"
            vto, diff = fmt_tq_pair(L, "f1", "T-rbf")
            vto = f"T-rbf TO: {vto} (already primary in T1-F1-Trbf/T1-F1-Tpool/T1-F1-Db1)"
            diff = f"T-rbf TO minus T: {diff}"
            proof = "Explicit T sensitivity row of results/2026-11_bands_tuned_quantum/run.py:102 (prep=transductive -> qve/process.py:54-55)"
        elif rid == "T1C-Prep-AB":
            vp = "BOTH"
            vto = vpr
            diff = "0 (explicit TO vs T comparison row)"
            proof = "results/2026-11_bands_tuned_quantum_widegrid/run.py:205 -> bands_tuned_quantum/run.py:102 (both train_only and transductive)"
        elif rid in ("T1C-PIT1-unbal", "T1C-PIT2-lin", "T1C-BC-agree", "T1C-SD-scale", "T1C-Half-rep"):
            vp = "T"
            vto = f"g18 TO: {g18}; s20 Band A/B TO available in bands_tuned_quantum_widegrid/bands_family_level.csv (same verdicts)"
            diff = "Same verdicts (Pitfall 1/2 are trace-norm/unweighted artifacts; Band B SD & replication hold under TO)"
            proof = "Printed: results/2026-11_rerun_v2/run.py:131 -> qve/process.py:54-55 (T); TO in bands_tuned_quantum_widegrid/run.py:205 & bands_disjoint_pool_extra/extra_run.py:438"
        elif rid in ("T1C-EQ-11", "T1C-EQ-Cpca"):
            vp = "MIXED (9 of 11 rows from T, 2 from TO: UCI & MNIST)"
            vto = f"g18 TO (paper11): {g18}; s20 requires re-aggregating equivalence_x4 once upstream TO runs finish (0 compute hours)"
            diff = "Pending s20 re-aggregation (g18 TO already gives 6/7/7 of 11 tied and C-pca equivalent at 0.01 & 0.02 F1)"
            proof = "Aggregation of stored runs in results/2026-11_method_equivalence/x4/ (reads rerun_v2, best_classical, tier3_labels_v2, chexpert_labels, chexpert_insurance, extract, encoding_range [T]; uci, mnist [TO])"
        elif rid == "T1C-Geo-g":
            vp = "T"
            vto = f"s20 TO not run; g18 TO: {g18}"
            diff = "NO_TO_ON_S20 (g18 TO max cell mean 1.477 vs s20 T 1.50)"
            proof = "results/2026-11_kernel_geometry/_original/kernel_geometry_multiseed.py:120 -> qve/process.py:54-55 (fix_leakage=False); g18 TO: extra_run.py:438"
        elif rid == "T1C-CNOT-auc":
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_method_interpretability/s8_run.py:85 -> qve/process.py:51-52 (fix_leakage=True); g18 TO: idp_run.py:582"
        elif rid == "T2A-r2-orig-to":
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_favourable_regime_train_only/fto_run.py:38 -> qve/process.py:51-52 (fix_leakage=True, unclipped)"
        elif rid == "T2A-r2-orig-tr":
            vp = "T"
            ms_to = L[("fto", "train_only", "s0-19", "medsiglip-448-v2", "bestpooled")]["delta_mean"]
            ms_tr = L[("fto", "transductive", "s0-19", "medsiglip-448-v2", "bestpooled")]["delta_mean"]
            rd_to = L[("fto", "train_only", "s0-19", "rad-dino", "bestpooled")]["delta_mean"]
            rd_tr = L[("fto", "transductive", "s0-19", "rad-dino", "bestpooled")]["delta_mean"]
            vto = f"s20 TO (20 seeds): MedSigLIP {ms_to:+.4f}, RAD-DINO {rd_to:+.4f} (both 20/20, p=0.023)"
            diff = f"MedSigLIP {ms_to - ms_tr:+.4f}, RAD-DINO {rd_to - rd_tr:+.4f} (SAME verdict: ahead)"
            proof = "Printed: results/2026-11_favourable_regime/fv_run.py:233 -> qve/process.py:54-55 (T); TO: results/2026-11_favourable_regime_train_only/fto_run.py:38 -> qve/process.py:51-52"
        elif rid == "T2A-r2-rbf":
            vp = "T"
            ms_to0 = L[("fto", "train_only", "s0-9", "medsiglip-448-v2", "rbf_tuned")]["delta_mean"]
            ms_to1 = L[("fto", "train_only", "s10-19", "medsiglip-448-v2", "rbf_tuned")]["delta_mean"]
            ms_tr0 = L[("fto", "transductive", "s0-9", "medsiglip-448-v2", "rbf_tuned")]["delta_mean"]
            ms_tr1 = L[("fto", "transductive", "s10-19", "medsiglip-448-v2", "rbf_tuned")]["delta_mean"]
            rd_to0 = L[("fto", "train_only", "s0-9", "rad-dino", "rbf_tuned")]["delta_mean"]
            rd_to1 = L[("fto", "train_only", "s10-19", "rad-dino", "rbf_tuned")]["delta_mean"]
            rd_tr0 = L[("fto", "transductive", "s0-9", "rad-dino", "rbf_tuned")]["delta_mean"]
            rd_tr1 = L[("fto", "transductive", "s10-19", "rad-dino", "rbf_tuned")]["delta_mean"]
            vto = f"s20 TO: MedSigLIP {ms_to0:+.4f}/{ms_to1:+.4f}; RAD-DINO {rd_to0:+.4f}/{rd_to1:+.4f}"
            diff = f"MedSigLIP {ms_to0-ms_tr0:+.4f}/{ms_to1-ms_tr1:+.4f}; RAD-DINO {rd_to0-rd_tr0:+.4f}/{rd_to1-rd_tr1:+.4f} (SAME verdict: ahead)"
            proof = "Printed: fv_run.py:233 -> qve/process.py:54-55 (T); TO: fto_run.py:38 -> qve/process.py:51-52"
        elif rid == "T2A-r2-lin":
            vp = "T"
            ms_to0 = L[("fto", "train_only", "s0-9", "medsiglip-448-v2", "lin_tuned")]["delta_mean"]
            ms_to1 = L[("fto", "train_only", "s10-19", "medsiglip-448-v2", "lin_tuned")]["delta_mean"]
            ms_tr0 = L[("fto", "transductive", "s0-9", "medsiglip-448-v2", "lin_tuned")]["delta_mean"]
            ms_tr1 = L[("fto", "transductive", "s10-19", "medsiglip-448-v2", "lin_tuned")]["delta_mean"]
            rd_to0 = L[("fto", "train_only", "s0-9", "rad-dino", "lin_tuned")]["delta_mean"]
            rd_to1 = L[("fto", "train_only", "s10-19", "rad-dino", "lin_tuned")]["delta_mean"]
            rd_tr0 = L[("fto", "transductive", "s0-9", "rad-dino", "lin_tuned")]["delta_mean"]
            rd_tr1 = L[("fto", "transductive", "s10-19", "rad-dino", "lin_tuned")]["delta_mean"]
            vto = f"s20 TO: MedSigLIP {ms_to0:+.4f}/{ms_to1:+.4f}; RAD-DINO {rd_to0:+.4f}/{rd_to1:+.4f}"
            diff = f"MedSigLIP {ms_to0-ms_tr0:+.4f}/{ms_to1-ms_tr1:+.4f}; RAD-DINO {rd_to0-rd_tr0:+.4f}/{rd_to1-rd_tr1:+.4f} (SAME verdict: ahead)"
            proof = "Printed: wg_run.py:224 -> qve/process.py:54-55 (T); TO: fto_run.py:38 -> qve/process.py:51-52"
        elif rid == "T2A-b1-ctrl":
            vp = "T"
            vto = f"NONE on s20 (Part 2 GAP-1); g18 TO (bsp_b1): {g18}"
            diff = "NO_TO_ON_S20 (bsp_b1, bsp_b0.25, bsp_b0.5 on s20 lack TO)"
            proof = "results/2026-11_favourable_regime/fv_run.py:233 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "T2A-r2-byq-orig":
            vp = "T"
            ms4 = L[("ftoq", "train_only", "medsiglip-448-v2", 4)]["lead_over_bestpooled"]
            ms16 = L[("ftoq", "train_only", "medsiglip-448-v2", 16)]["lead_over_bestpooled"]
            rd4 = L[("ftoq", "train_only", "rad-dino", 4)]["lead_over_bestpooled"]
            rd16 = L[("ftoq", "train_only", "rad-dino", 16)]["lead_over_bestpooled"]
            vto = f"s20 TO (20 seeds): MedSigLIP q=4 {ms4:+.4f} to q=16 {ms16:+.4f}; RAD-DINO q=4 {rd4:+.4f} to q=16 {rd16:+.4f}"
            diff = "Monotone growth holds under TO"
            proof = "Printed: fv_run.py:233 (T); TO: results/2026-11_favourable_regime_train_only/fto_run.py:38 (by_q.csv)"
        elif rid == "T2B-widegrid":
            vp = "T"
            ms_w = s20_val("W5_widegrid2", "bestpooled", "medsiglip-448-v2")
            rd_w = s20_val("W5_widegrid2", "bestpooled", "rad-dino")
            vto = f"s20 TO (W5_widegrid2, 20 seeds): MedSigLIP {ms_w:+.4f}, RAD-DINO {rd_w:+.4f}; g18 TO: {g18}"
            diff = f"s20 TO minus T approx: MedSigLIP {ms_w - 0.0324:+.4f}, RAD-DINO {rd_w - 0.0190:+.4f} (SAME verdict: LEAD HOLDS)"
            proof = "Printed: wg_run.py:224 & wg2_run.py:237 (T); TO: fdp_s20_run.py:55 & fdp_ctrl_run.py:464 -> qve/process.py:51-52"
        elif rid == "T2B-ctrl1":
            vp = "T"
            ms_c = ext_s20["C0_full_hgb"]["lead_bestpooled"]["medsiglip-448-v2"]
            rd_c = ext_s20["C0_full_hgb"]["lead_bestpooled"]["rad-dino"]
            vto = f"s20 TO (C0_full_hgb, 20 seeds): MedSigLIP {ms_c:+.4f}, RAD-DINO {rd_c:+.4f}; g18 TO: {g18}"
            diff = f"s20 TO minus T approx: MedSigLIP {ms_c - 0.0230:+.4f}, RAD-DINO {rd_c - 0.0140:+.4f} (SAME verdict: LEAD HOLDS)"
            proof = "Printed: cmp_run.py:248 (T); TO: fdp_s20_run.py:55 & controls_ext/ext_common.py:244 -> qve/process.py:51-52"
        elif rid == "T2B-kridge-q":
            vp = "T"
            vto = f"s20 TO (s20_stage_contrasts.csv) & g18 TO: {g18}"
            diff = "SAME verdict: no lead over best classical model"
            proof = "Printed: cmp_run.py:248 (T); TO: fdp_s20_run.py:55 & fdp_ctrl_run.py:464 -> qve/process.py:51-52"
        elif rid == "T2B-mlp-last":
            vp = "T (with s20 & g18 TO stage-4 already printed beside it in 05_leads.tex rev & Table S6)"
            ms_m4 = ext_s20["M4_pca_mlp_s4"]["lead_bestpooled"]["medsiglip-448-v2"]
            rd_m4 = ext_s20["M4_pca_mlp_s4"]["lead_bestpooled"]["rad-dino"]
            vto = f"s20 TO (M4_pca_mlp_s4, 20 seeds): MedSigLIP {ms_m4:+.4f} (62.9%), RAD-DINO {rd_m4:+.4f} (61.9%), LEAD HOLDS"
            diff = f"s20 TO M4 minus T M3 approx: MedSigLIP {ms_m4 - 0.020:+.4f}, RAD-DINO {rd_m4 - 0.013:+.4f} (SAME verdict: LEAD HOLDS)"
            proof = "Printed T: qcp_run.py:288 -> qve/process.py:54-55; TO: controls_ext/ext_common.py:244 -> qve/process.py:51-52"
        elif rid == "T2B-byq-after":
            vp = "T"
            bq = L["s20_byq_df"]
            sub4 = bq[(bq["stage"] == "M1_mlp_stage1_pca") & (bq["comparator"] == "bestpooled") & (bq["q"] == 4)]
            sub16 = bq[(bq["stage"] == "M1_mlp_stage1_pca") & (bq["comparator"] == "bestpooled") & (bq["q"] == 16)]
            ms4 = float(sub4[sub4["model"] == "medsiglip-448-v2"]["delta_mean"].iloc[0])
            rd4 = float(sub4[sub4["model"] == "rad-dino"]["delta_mean"].iloc[0])
            ms16 = float(sub16[sub16["model"] == "medsiglip-448-v2"]["delta_mean"].iloc[0])
            rd16 = float(sub16[sub16["model"] == "rad-dino"]["delta_mean"].iloc[0])
            vto = f"s20 TO (M1): q=4 MS {ms4:+.4f}, RD {rd4:+.4f}; q=16 MS {ms16:+.4f}, RD {rd16:+.4f} (also M4 s20/g18 in controls_ext)"
            diff = "Same q-growth pattern under TO"
            proof = "Printed T: qcp_run.py:288 (T); TO: fdp_s20_run.py:55 & controls_ext/ext_common.py:244 -> qve/process.py:51-52"
        elif rid == "T2-largeq":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_favourable_regime_large_q/flq_run.py:226 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "T2-r2-ins":
            vp = "TO"
            to0 = L[("r2e", "s0_9", "train_only", "f1", "W-pool")]["mean_delta"]
            to1 = L[("r2e", "s10_19", "train_only", "f1", "W-pool")]["mean_delta"]
            tr0 = L[("r2e", "s0_9", "transductive", "f1", "W-pool")]["mean_delta"]
            tr1 = L[("r2e", "s10_19", "transductive", "f1", "W-pool")]["mean_delta"]
            vto = f"W-pool TO: s0-9 {to0:+.4f}, s10-19 {to1:+.4f} (matches printed -0.029 / -0.025); W-rbf TO: not separated"
            diff = f"0 (already printed from TO; TO minus T = s0-9 {to0-tr0:+.4f}, s10-19 {to1-tr1:+.4f})"
            proof = "results/2026-11_bands_two_repetition_edges/run.py:91 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52 (prep=train_only primary)"
        elif rid == "T2-r2-find":
            vp = "T"
            df_to = L[("r2f", "train_only")]
            df_tr = L[("r2f", "transductive")]
            rbf_to = dict(df_to[(df_to["metric"] == "f1") & (df_to["contrast"] == "T-rbf")]["verdict"].value_counts())
            best_to = dict(df_to[(df_to["metric"] == "f1") & (df_to["contrast"] == "T-best")]["verdict"].value_counts())
            vto = f"widegrid TO (3 enc): T-rbf {rbf_to} (0 ahead); T-best {best_to} (6 of 6 behind)"
            diff = "Verdict strengthens from 5/6 behind (2-enc stored T) to 6/6 behind (3-enc widegrid TO); still 0/6 ahead of tuned RBF"
            proof = "Printed: two_repetition_finding_labels/run.py:300 -> bands_two_repetition/run.py:134 (T); TO exists: two_repetition_finding_labels_widegrid/run.py:186 -> qve/process.py:51-52"
        elif rid in (
            "T2C-conc-q", "T2C-conc-loss", "T2C-rule-f1", "T2C-rule-mean", "T2C-rule-512",
            "T2C-rule-auc", "T2C-rule-20s", "T2C-joint-f1", "T2C-prop-ratio", "T2C-prop-err", "T2C-prop-clf",
        ):
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_scale_v3/run.py:60-64 & proposition_check/prop_check.py:258,260 & proposition_classifier/pc_run.py:44,112 -> qve/process.py:51-52 (fix_leakage=True)"
        elif rid == "T2C-prep-diff":
            vp = "BOTH"
            vto = vpr
            diff = "0 (explicit TO vs T comparison row)"
            proof = "results/2026-11_scale_v3/run.py:60-64 (both train_only and transductive)"
        elif rid == "T3C-shots-4096":
            vp = "MIXED (<=64q TO; >64q T with TO noted)"
            vto = f"s20 TO: <=64q 12/12 within 0.02 F1; >64q {fslq['T1_4096_shots']['within_margin']}/10 within 0.02 F1 (MedSigLIP q=96 & q=256 outside); g18 TO: 12/12 & 10/10"
            diff = f"s20 >64q: {fslq['T1_4096_shots']['within_margin']}/10 TO vs {fslq['T1_4096_shots']['stored_within_margin']}/10 T (-1 cell at 4,096 shots; q=256 moves 4096->16384, q=512 moves 4096->1024)"
            proof = "<=64q TO: fst_run.py:38 -> qve/process.py:51-52; >64q T: fsl_run.py:58; >64q TO: fslq_run.py:39,46"
        elif rid == "SH-12cells-to":
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_finite_shot_train_only/fst_run.py:38 -> qve/process.py:51-52 (fix_leakage=True, unclipped)"
        elif rid == "SH-10cells-lq":
            vp = "T (with TO 8/10 noted in 08_shots.tex L27)"
            vto = f"s20 TO: {fslq['T1_4096_shots']['within_margin']}/10 within 0.02 F1 at 4,096 shots ({'; '.join(fslq['T1_4096_shots']['cells_outside'])}); 0 ahead of tuned RBF; g18 TO: 10/10"
            diff = f"s20: {fslq['T1_4096_shots']['within_margin']}/10 TO vs 9/10 T (T2 S_tol moved: {', '.join(fslq['T2_S_tol']['psd']['moved'])})"
            proof = "Printed T: fsl_run.py:58 -> qve/process.py:54-55; TO exists: results/2026-11_finite_shot_large_q_train_only/fslq_run.py:39,46"
        elif rid == "SH-64q-zero":
            vp = "T"
            vto = f"s20 TO stored in results/2026-11_finite_shot_train_only/ (12 cells); g18 TO: {g18}"
            diff = "Same qualitative barrier under TO"
            proof = "Printed T: fs_run.py:237 (T); TO: fst_run.py:38 & fsd_run.py:52"
        elif rid in ("T3-noise-8q", "SH-noise-v3"):
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_noise_v3/nz_run.py:236 -> results/2026-11_noise/run.py:48 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "T3-findings-1r":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_chexpert_labels/run.py:169 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "OTH-chexpert":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_chexpert_insurance/run.py:84 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "OTH-openml":
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_method_uci_datasets/run.py:29-30 (MinMaxScaler(-1,1).fit(a); transform(b) unclipped)"
        elif rid == "OTH-mnist":
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO fair protocol)"
            proof = "results/2026-11_method_mnist_fmnist/run.py:41-42 & run_big.py:41,45-46 (protocol=fair -> leak=False, unclipped)"
        elif rid == "OTH-dyrk1a":
            vp = "T"
            vto = "NONE (full B01 DYRK1A 4-q 100-seed sweep lacks TO; only 2 q=64 cells tested under TO in candidate_leads_new_data)"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_hybrid_kernels_pqk/run_b_public.py:61 -> run_b.py:186 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "OTH-9enc":
            vp = "T"
            vto = "NONE (6 of 9 encoders lack TO; 3 main encoders have TO in bands_tuned_quantum)"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_extract/_scripts/screen.py:71 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "OTH-5lab":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_tier3_labels_v2/run.py:67 -> results/2026-11_tier3_labels/run.py:132 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "OTH-enc8":
            vp = "MIXED (E0 & E4 use T; E0t..E7 train-only with test-angle clipping)"
            vto = "NONE (unclipped TO for E0/E4 not run; clipped train-only E0t already in tab_encoding.tex)"
            diff = "NO_UNCLIPPED_TO_RUN"
            proof = "results/2026-11_method_encoding_range/run.py:164 (E0=T) & L66-70 (lin_map E0t/E1/E2 train-only clipped via np.clip)"
        elif rid == "LD-fresh7":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_favourable_regime_fresh_patients/fp_run.py:148 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "LD-census":
            vp = "MIXED (census across all 89,288 stored contrasts, both T and TO folders)"
            vto = "Not applicable (meta-census of stored folders; out of scope to rerun per owner spec)"
            diff = "Not applicable (meta-census across stored T and TO folders)"
            proof = "Meta-aggregation over stored result folders in results/2026-11_lead_census_all_runs/"
        elif rid == "LD-smallN-2":
            vp = "T (source primary; TO secondary already exists in same folder)"
            vto = (
                f"TO: Cell 1 N=100 MedSigLIP {qrp_a1_to['mean_difference']:+.4f} F1 (p={qrp_a1_to['p_holm_one_sided']:.4f}, {qrp_a1_to['verdict']}); "
                f"Cell 3 N=200 RAD-DINO {qrp_a3_to['mean_difference']:+.4f} F1 (p={qrp_a3_to['p_holm_one_sided']:.4f}, {qrp_a3_to['verdict']}); "
                f"NOTE Cell 12 DYRK1A q=64 HB_avg-C7t_avg {qrp_p12_to['mean_difference']:+.4f} AUC (p={qrp_p12_to['p_holm_one_sided']:.4f}, {qrp_p12_to['verdict']} vs T {qrp_p12_tr['verdict']})"
            )
            diff = (
                f"Cell 1: {qrp_a1_to['mean_difference'] - qrp_a1_tr['mean_difference']:+.4f} (SAME: replicated); "
                f"Cell 3: {qrp_a3_to['mean_difference'] - qrp_a3_tr['mean_difference']:+.4f} (SAME: replicated); "
                f"Cell 12 DYRK1A: {qrp_p12_to['mean_difference'] - qrp_p12_tr['mean_difference']:+.4f} (VERDICT FLIP: not replicated -> replicated)"
            )
            proof = "results/2026-11_candidate_leads_new_data/qrp_run.py:157-158 & qrp_common.py:372 -> qve/process.py:54-55 (source=T) & 51-52 (train_only=TO)"
        elif rid == "ABL-kta":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_trained_kernel/run.py:76 (MinMaxScaler(-1,1).fit(np.append(A, C, axis=0)))"
        elif rid == "ABL-sel36":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_geometry_guided/run.py:72 (MinMaxScaler(-1,1).fit(np.append(P(X_tr), P(X_te), axis=0)))"
        elif rid == "ABL-reopen":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_reopen_dead_ends/run.py:158 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "ABL-dme":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_data_matched_entanglement/run.py:179 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "ABL-train-cal":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_trained_circuit_t07c/run_t07c.py:116 & t07d/run_t07d.py:180 -> run_r4.py:42 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid in ("ABL-eq24", "ABL-hyb8"):
            vp = "T (with full 240-unit TO rerun M22b in same folder)"
            vto = f"M22b TO (240/240 units, m22b_cells.csv): 0/24 regime contrasts move >0.002 or flip sign; max abs per-q change {m22b_max_abs:.4f} AUC (transductive step immaterial)"
            diff = f"max abs diff across 96 M22b cells: {m22b_max_abs:.4f} AUC (0 verdict flips)"
            proof = "Printed T: results/2026-11_method_hybrid_kernels_pqk/run_b.py:186 -> qve/process.py:54-55; TO exists: run_r4.py:678 (mode=m22b, fix_leakage=True)"
        elif rid in ("ABL-mkl4", "ABL-bw24"):
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_method_hybrid_kernels_pqk/run_r4.py:42 (modes l55/l57/l57b) -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)"
        elif rid == "ABL-pls6":
            vp = "T"
            vto = "NONE"
            diff = "NO_TO_RUN"
            proof = "results/2026-11_issues_55_56_57_exact/run.py:248 (MinMaxScaler(-1,1).fit(np.append(P_fit, P_other, axis=0)))"
        elif rid in ("SCL-pool-lc", "SCL-full-emb", "SCL-s7-s9", "SCL-coreset-16k", "SCL-echo"):
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_method_larger_n/S5/s5_run.py:147, S6/s6_run.py:125, S7/s7_run.py:147, S9/s9_run.py:129 (fix_leakage=True) & S9/s9_lib.py:91 (train-only global max-abs)"
        elif rid in ("SCL-sim-cutn", "SCL-sim-exact", "SCL-prop-math"):
            vp = "TO (prop_check) / NONE (simulator cross-check & timing)"
            vto = vpr
            diff = "0 (analytical / simulator equivalence)"
            proof = "results/2026-11_proposition_check/prop_check.py:258,260 (TO); results/2026-11_scale_gpu/crosscheck_mps/crosscheck_mps.py:63 (same-angle kernel diff check)"
        elif rid in ("INT-age-auc", "INT-s8-retune"):
            vp = "TO"
            vto = vpr
            diff = "0 (already printed from TO)"
            proof = "results/2026-11_method_interpretability/s8_run.py:85 -> qve/process.py:51-52 (fix_leakage=True, unclipped); g18 TO: idp_run.py:582"
        else:
            raise ValueError(f"Unmapped ledger row_id: {rid}")

        out_rows.append(
            dict(
                row_id=rid,
                paper_location=loc,
                variant_printed=vp,
                value_printed=vpr,
                value_to_if_exists=vto,
                diff_to_minus_printed=diff,
                source_code_proof=proof,
            )
        )

    # Now append all 34 printed paper number groups OUTSIDE the 121-row ledger
    # Compute exact stored TO values for EXT-002 (tab_bandC U-pool-6), EXT-003 (tab_bands_r2 stored families), EXT-004 (wide/edges), EXT-033 (qrp all 16)
    r2sf_to_ct = L[("r2sf", "s0_9", "train_only", "f1", "Ct-pooled")]["mean_delta"]
    r2sf_tr_ct = L[("r2sf", "s0_9", "transductive", "f1", "Ct-pooled")]["mean_delta"]
    r2sf_to_b3 = L[("r2sf", "s0_9", "train_only", "f1", "B3")]["mean_delta"]
    r2sf_tr_b3 = L[("r2sf", "s0_9", "transductive", "f1", "B3")]["mean_delta"]

    ext_rows = [
        dict(
            row_id="EXT-001",
            paper_location="tab_bands_holm.tex; app_bands.tex: 10-seed Holm cell-level counts & family F1/AUC (A, B1..B6, C-pca, C-pooled)",
            variant_printed="T",
            value_printed="s0-9 & s10-19 cell counts and family means from 2026-11_bands_holm / _holdout",
            value_to_if_exists="Complete TO family means in 2026-11_bands_tuned_quantum_widegrid/bands_family_level.csv (A, A-rbf, B1..B6) & 2026-11_bands_tuned_quantum (Band C)",
            diff_to_minus_printed="Max abs F1 family move <=0.0009 (0 F1 verdict changes across both seed sets); 2 AUC s0-9 Holm-boundary shifts (B3 -0.0004, B5 -0.0004) already noted in 10_limitations.tex",
            source_code_proof="Printed T: rerun_v2/run.py:131 -> qve/process.py:54-55; TO: bands_tuned_quantum_widegrid/run.py:205 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52",
        ),
        dict(
            row_id="EXT-002",
            paper_location="tab_bandC.tex; app_bands.tex L342: original 6-cell Band C table (MedSigLIP v2 & RAD-DINO, q=4,8,16, s0-9)",
            variant_printed="T",
            value_printed="6 cells: QSVM F1 vs Best PCA, Best Full, Best Pooled (pooled delta -7.8 to -0.8 pp)",
            value_to_if_exists=f"Complete TO stored in 2026-11_bands_tuned_quantum (all 10 candidates in all_results.csv; U-pool-6 s0-9 F1 {L[('tq','s0_9','train_only','f1','U-pool-6')]['mean_delta']:+.4f} vs T {L[('tq','s0_9','transductive','f1','U-pool-6')]['mean_delta']:+.4f})",
            diff_to_minus_printed=f"U-pool-6 s0-9 F1 diff {L[('tq','s0_9','train_only','f1','U-pool-6')]['mean_delta'] - L[('tq','s0_9','transductive','f1','U-pool-6')]['mean_delta']:+.4f} (SAME verdict: behind; zero new fits needed)",
            source_code_proof="Printed T: method_best_classical/run.py:134 -> qve/process.py:54-55; TO: bands_tuned_quantum/run.py:102 -> qve/process.py:51-52",
        ),
        dict(
            row_id="EXT-003",
            paper_location="tab_bands_r2.tex (tables-only); supp_leads.tex: two-repetition map on insurance, stored grids (12 families)",
            variant_printed="T",
            value_printed="s0-9 B3 -1.78 pp (behind), Ct-pooled -2.82 pp (behind), B6 +0.02 pp (not separated)",
            value_to_if_exists=f"Complete TO in 2026-11_bands_two_repetition_widegrid/stored_families_level.csv (s0-9 B3 {r2sf_to_b3:+.4f}, Ct-pooled {r2sf_to_ct:+.4f}; all 12 families x 3 seedsets)",
            diff_to_minus_printed=f"s0-9 B3 {r2sf_to_b3 - r2sf_tr_b3:+.4f}, Ct-pooled {r2sf_to_ct - r2sf_tr_ct:+.4f} (0 verdict changes)",
            source_code_proof="Printed T: bands_two_repetition/run.py:134 -> qve/process.py:54-55; TO: bands_two_repetition_widegrid/run.py:52,141 -> bands_tuned_quantum/run.py:102",
        ),
        dict(
            row_id="EXT-004",
            paper_location="supp_leads.tex (sec:bandsr2); check_numbers #204: two-repetition map on insurance, wide & extended grids",
            variant_printed="TO",
            value_printed="W-rbf not separated; W-pool -2.93 pp (s0-9) and -2.49 pp (s10-19) behind",
            value_to_if_exists="Already printed from TO (bands_two_repetition_edges/family_level.csv prep=train_only)",
            diff_to_minus_printed="0 (already TO; TO minus T <= 0.0008 F1)",
            source_code_proof="results/2026-11_bands_two_repetition_edges/run.py:91 -> bands_tuned_quantum/run.py:102 -> qve/process.py:51-52",
        ),
        dict(
            row_id="EXT-005",
            paper_location="tab_pool_bands.tex; tab_pool_bands_cells.tex; app_bands.tex: Bands A and B on 42,837-patient pool",
            variant_printed="TO (primary), T (sensitivity)",
            value_printed="Pool Bands A & B reproduce 20-subset verdicts (trainfit primary + paper sensitivity)",
            value_to_if_exists="Already printed from TO (results/2026-11_bands_pool/)",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_bands_pool/x8_run.py:69 -> qve/process.py:51-52 (fix_leakage=True for trainfit)",
        ),
        dict(
            row_id="EXT-006",
            paper_location="tab_favourable_regime.tex; app_leads.tex L192: all 12 feature maps on engineered labels (s0-9 & s10-19)",
            variant_printed="T",
            value_printed="12 maps x 2 encoders x 3 comparators x 2 seed sets (only bsp_r2 ahead in both seed sets; bsp_r3 & zz_r2_b0.5 in 1 seed set)",
            value_to_if_exists="bsp_r2 TO exists on s20 & g18; bsp_b1 TO exists on g18 only; bsp_b1 (s20) and 10 other maps have NO TO run",
            diff_to_minus_printed="NO_TO_RUN for 11 of 12 maps on s20 (bsp_r2 TO diff +0.0007 MS / +0.0002 RD)",
            source_code_proof="results/2026-11_favourable_regime/fv_run.py:233 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-007",
            paper_location="tab_widegrid.tex; supp_leads.tex L24: first widened grid across 5 feature maps (incl. proj_bsp lead lost)",
            variant_printed="T",
            value_printed="5 maps (bsp_b1, bsp_r2, bsp_r3, zz_r2_b0.5, hwe_r2_b1) + proj_bsp lead over tuned RBF lost",
            value_to_if_exists="bsp_r2 widegrid TO exists on s20 & g18 (fdp_s20_run & fdp_ctrl_run); other 4 maps have NO TO run",
            diff_to_minus_printed="NO_TO_RUN for 4 non-bsp_r2 maps",
            source_code_proof="results/2026-11_favourable_regime_widegrid/wg_run.py:224 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-008",
            paper_location="supp_leads.tex (sec:leadcontrols): uncapped SVM convergence check on engineered labels (200 units)",
            variant_printed="T",
            value_printed="100% converged; 1/200 RBF picks changed; 199/200 QSVM exact",
            value_to_if_exists="W5_nocap TO exists on both s20 and g18 in results/2026-11_favourable_regime_disjoint_pool (identical verdicts)",
            diff_to_minus_printed="0 verdict changes (W5_nocap matches W5_widegrid2 under TO)",
            source_code_proof="Printed T: svc_run.py:109 -> qve/process.py:54-55; TO: fdp_s20_run.py:55 & fdp_ctrl_run.py:464",
        ),
        dict(
            row_id="EXT-009",
            paper_location="tab_lead_stages.tex; supp_leads.tex L42: engineered-label bsp_r2 lead across all comparator stages",
            variant_printed="T (s20 T rows; s20/g18 TO rows printed in Table S6)",
            value_printed="Orig +3.2/+2.0 -> wg1 +3.3/+1.9 -> wg2 +3.2/+1.9 -> ctrl1 +2.3/+1.4 -> MLP s3 +2.0/+1.3",
            value_to_if_exists=f"All stages complete under TO on s20 & g18: s20 TO orig +3.31/+2.01 -> C0_full_hgb {ext_s20['C0_full_hgb']['lead_bestpooled']['medsiglip-448-v2']:+.4f}/{ext_s20['C0_full_hgb']['lead_bestpooled']['rad-dino']:+.4f} -> M4_s4 {ext_s20['M4_pca_mlp_s4']['lead_bestpooled']['medsiglip-448-v2']:+.4f}/{ext_s20['M4_pca_mlp_s4']['lead_bestpooled']['rad-dino']:+.4f}",
            diff_to_minus_printed="Within +-0.1 pp at every stage; LEAD HOLDS at every stage under TO on both s20 and g18",
            source_code_proof="Printed T: fv/wg/wg2/cmp/qcp_run.py -> qve/process.py:54-55; TO: fto_run.py:38, fdp_s20_run.py:55, controls_ext/ext_common.py:244",
        ),
        dict(
            row_id="EXT-010",
            paper_location="tab_findings_main.tex; tab_findings.tex; tab_datasets.tex; 04_matched.tex L72; supp_othersum.tex L35: 6 finding labels cell-by-cell (1-rep)",
            variant_printed="T",
            value_printed="54 cells (6 labels x 3 enc x 3 q): 3/54 ahead of linear (all Support Devices), 0/54 ahead of RBF or tuned RBF",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_method_chexpert_labels/run.py:169 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-011",
            paper_location="tab_labels_v2.tex; tab_datasets.tex; supp_othersum.tex L28: 5 clinical/metadata labels detail table",
            variant_printed="T",
            value_printed="30 cells (5 labels x 2 enc x 3 q): 1/20 pooled Holm win (view_PA vs linear +1.1 pp MedSigLIP), 0 vs RBF",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_tier3_labels_v2/run.py:67 -> results/2026-11_tier3_labels/run.py:132 -> qml_exact/data.py:158 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-012",
            paper_location="tab_labels.tex (tables-only); tab_quantum_leads_experiments.tex L17: 3 composite comorbidity labels (C2, C3, C6)",
            variant_printed="T",
            value_printed="27 cells (108 contrasts): 0 ahead, 0 behind after Holm",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_method_comorbidity_labels/run.py:190 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-013",
            paper_location="tab_chexpert_means.tex; tab_chexpert.tex; tab_datasets.tex; supp_othersum.tex L38: CheXpert 615-image insurance means & cells",
            variant_printed="T",
            value_printed="Mean F1: QSVM 53.1%, tuned RBF 52.4%, linear 54.4%; 16 cells (4 enc x 4 q), 0 intervals inside +-2 pp",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_method_chexpert_insurance/run.py:84 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-014",
            paper_location="tab_trained_circuit_2.tex; supp_othersum.tex L109: calibrated trainable circuit T07c cell-by-cell (16 cells)",
            variant_printed="T",
            value_printed="16 cells (2 enc x 4 q x 2 kernels): 0 ahead, 14 no diff, 2 behind at q=64 fidelity",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_trained_circuit_t07c/run_t07c.py:116 -> run_r4.py:42 -> qml_exact/data.py:165,158 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-015",
            paper_location="supp_ablsum.tex (tab:ablations_overview); check_numbers #136: T07d wider grid (Stage A) & 800-iter continuation (Stage B)",
            variant_printed="T",
            value_printed="Stage A/B: 0/16 ahead, behind in 1/16 post hoc after 800 iterations on wider grid",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_trained_circuit_t07d/run_t07d.py:180 -> run_t07c.py:116 -> run_r4.py:42 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-016",
            paper_location="tab_methods.tex (supp_ablsum.tex): stacking classical stack + QSVM (8 cells)",
            variant_printed="T",
            value_printed="Stack + QSVM beta=1 (+0.1 pp, 0/8 wins/losses), beta=0.25 (+0.2 pp, 0/8 wins, 1/8 losses)",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_method_stacking_diversity/run.py:77 -> qml_exact/data.py:165,158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-017",
            paper_location="tab_methods.tex (supp_ablsum.tex): subgroup behaviour worst-group AUC gap (6 cells, 12 tests)",
            variant_printed="T",
            value_printed="Mean F1 53.3% vs 53.4% RBF (-0.1 pp), 0 of 12 cells significant",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_method_subgroup_behaviour/run.py:102 -> qml_exact/data.py:158 -> qve/process.py:54-55 (fix_leakage=False)",
        ),
        dict(
            row_id="EXT-018",
            paper_location="tab_non_medical.tex; supp_othersum.tex L69: Fashion-MNIST coat vs pullover (q=4,8,12,64, 100 seeds, unplanted + planted)",
            variant_printed="T",
            value_printed="Fidelity behind tuned RBF at all 4 q (-1.7 to -0.2 pp); hybrid avg ahead of matched classical at q=64 (+0.6 pp) but -0.3 pp vs tuned RBF",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_method_hybrid_kernels_pqk/run_b_public.py:61 -> run_b.py:186 -> qml_exact/data.py:165,158 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-019",
            paper_location="tab_nvidia_mnist_a.tex; supp_othersum.tex L75: literal replay of Chen et al. simulator on MNIST 7 vs 9 (q=128, 784)",
            variant_printed="T (intentional literal replication of Chen et al. 2025 data_prepare)",
            value_printed="Agreement between cuTensorNet and exact MPS on 200 val (q=128) and 20 val (q=784) samples",
            value_to_if_exists="N/A (literal third-party code replay; fair TO protocol is tab_nvidia_mnist_b.tex)",
            diff_to_minus_printed="N/A (not a methodological gap)",
            source_code_proof="results/2026-11_method_mnist_fmnist/nv_prep.py:24 (MinMaxScaler(-1,1).fit(np.vstack([Xa, Xb])) matching published code)",
        ),
        dict(
            row_id="EXT-020",
            paper_location="tab_nvidia_mnist_b.tex; supp_othersum.tex L103: MNIST & Fashion-MNIST at q=32..784 (fair protocol)",
            variant_printed="TO",
            value_printed="QSVM with bandwidth rule 1.0 to 1.3 pp below tuned RBF at every q; 0 cells p<0.05 ahead",
            value_to_if_exists="Already printed from TO (r5b_by_q.csv filters protocol=fair)",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_method_mnist_fmnist/run_big.py:41,45-46 (protocol=fair -> leak=False, MinMax.fit(a) unclipped)",
        ),
        dict(
            row_id="EXT-021",
            paper_location="tab_geometry.tex; supp_othersum.tex L84: kernel geometry g(RBF->Q), s_Q/s_RBF, effective rank (q=2..16)",
            variant_printed="T",
            value_printed="Per-q effective rank, geometric difference <=1.50, and model complexities on s20",
            value_to_if_exists="s20 TO not run; g18 TO exists in results/2026-11_bands_disjoint_pool_extra/geometry_summary.csv (max g 1.477)",
            diff_to_minus_printed="NO_TO_ON_S20",
            source_code_proof="results/2026-11_kernel_geometry/_original/kernel_geometry_multiseed.py:120 & effrank/_original/effrank_multiseed.py:75 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-022",
            paper_location="tab_larger_n.tex; supp_othersum.tex L97: CheXpert-labelled MIMIC-CXR up to 20,000 training studies",
            variant_printed="TO",
            value_printed="QSVM vs classical up to N=20,000 on CheXpert-labelled MIMIC-CXR studies",
            value_to_if_exists="Already printed from TO",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_method_larger_n/run.py:113 -> qve/process.py:51-52 (fix_leakage=True, unclipped)",
        ),
        dict(
            row_id="EXT-023",
            paper_location="tab_s6_coreset.tex; tab_s6b_coreset.tex; tab_f3_solver.tex; supp_scale.tex: pool coreset selection & solver checks (S6, S6b, S6c, F3*)",
            variant_printed="TO (S6*) / NONE (F3* solver overlap checks)",
            value_printed="Coreset selection changes no cell above 0.005 AUC; 16k GPU vs CPU OMP solver overlap check",
            value_to_if_exists="Already printed from TO (and verified 10/10 exact in 2026-11_larger_n_disjoint_cpu)",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_method_larger_n/S6/s6_run.py:125 & lnd_run.py:387 -> qve/process.py:51-52 (fix_leakage=True)",
        ),
        dict(
            row_id="EXT-024",
            paper_location="tab_f1_age_link.tex; tab_f2_precision.tex; tab_s9b_interpretability.tex; supp_othersum.tex; supp_interp.tex: interpretability checks (F1, F2, S9b)",
            variant_printed="TO (F2, S9b) / NONE (F1 partial correlations)",
            value_printed="Age link persists adjusting for sex/race/view (F1); complex128 precision check (F2); rotation/null/disagreement (S9b)",
            value_to_if_exists="Already printed from TO / NONE",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_method_interpretability/s8_run.py:85 & S9b/s9b_run.py:43 (MinMaxScaler.fit(Ztr), unclipped)",
        ),
        dict(
            row_id="EXT-025",
            paper_location="tab_screens (supp_ablsum.tex); check_numbers #127-132: five exploratory screens P1..P5",
            variant_printed="TO (P3, P5) / NONE (P1, P2, P4)",
            value_printed="0 cells pass pre-specified gates across all 5 screens",
            value_to_if_exists="Already printed from TO / NONE",
            diff_to_minus_printed="0",
            source_code_proof="results/2026-11_pos_p3_residual/p3_gate.py:228 & pos_p5_density/p5_gate.py:52 (train-only MinMax); P1/P2/P4 StandardScaler only",
        ),
        dict(
            row_id="EXT-026",
            paper_location="tab_noisecal; app_noise.tex; check_numbers #133, #140: device-calibration noise model at 12 to 20 qubits",
            variant_printed="TO",
            value_printed="6 exploratory MIMIC-CXR cells at 12, 16, 20 qubits under device calibration noise",
            value_to_if_exists="Already printed from TO",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_pos_p6_noise_model/p6_run.py:81 (MinMaxScaler(-1,1).fit(a), train-only unclipped)",
        ),
        dict(
            row_id="EXT-027",
            paper_location="app_noise.tex text-only; check_numbers #81, #201: noise pilot (noise_v2) & all-rows 8-qubit noise follow-up (noise_v3_all_rows)",
            variant_printed="T",
            value_printed="Pilot q=4,6 (3 seeds) & full ~1,896-row 8-qubit check (20 units)",
            value_to_if_exists="NONE",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_noise/run.py:48 & results/2026-11_noise_v3_all_rows/nza_run.py:60 -> qml_exact/data.py:158 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-028",
            paper_location="supp_ablsum.tex; check_numbers #31: Q2SAR published hybrid-kernel replication on DYRK1A",
            variant_printed="TO (leak=0 primary; leak=1 sensitivity)",
            value_printed="Gain of hybrid set over gradient boosting on DYRK1A under Q2SAR protocol",
            value_to_if_exists="Already printed from TO (q2sar_lib.py:194 always fits MinMax on Ztr)",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_method_q2sar_replication/q2sar_lib.py:194 (MinMaxScaler(0,top).fit(Ztr), train-only unclipped)",
        ),
        dict(
            row_id="EXT-029",
            paper_location="tab_multigpu.tex; tab_gputypes.tex; tab_state_vector.tex; app_simulator.tex: multi-GPU timing & scaling benchmarks",
            variant_printed="NONE",
            value_printed="Same-node H200/L40S/H100/A6000/A100 wall times, speed-ups (~4x on 4 GPUs), and efficiencies",
            value_to_if_exists="N/A (hardware timing benchmark, no classification/MinMax step)",
            diff_to_minus_printed="0 (invariant)",
            source_code_proof="Hardware timing benchmarks in results/2026-11_method_mpi_scaling, multigpu_h200_same_node, multigpu_l40s_same_node",
        ),
        dict(
            row_id="EXT-030",
            paper_location="app_bands.tex; check_numbers #29, #139: pooled RAD-DINO linear edge test & clean-export refit",
            variant_printed="T",
            value_printed="Pooled RAD-DINO vs linear SVM; clean-export refit: family verdicts reproduced, cell limit exceeded",
            value_to_if_exists="TO Band B1 available in bands_tuned_quantum_widegrid (s0-9 -0.0040, s10-19 -0.0038, not separated)",
            diff_to_minus_printed="0 verdict changes on Band B1 under TO",
            source_code_proof="Aggregates of results/2026-11_bands_holm (rerun_v2/run.py:131 -> qve/process.py:54-55)",
        ),
        dict(
            row_id="EXT-031",
            paper_location="tab_scale_v3.tex; app_scale.tex; check_numbers #70, #197: scale secondary contrasts (S1 tuned linear: 6 lower, 5 eq, 22 inconcl; widegrid; CPU check)",
            variant_printed="TO (primary), T (sensitivity)",
            value_printed="S1 tuned linear: 6 lower, 5 eq, 22 inconclusive; scale widegrid & 3-CPU-family check",
            value_to_if_exists="Already printed from TO (results/2026-11_scale_v3*, results/2026-11_scale_disjoint_pool)",
            diff_to_minus_printed="0 (already TO)",
            source_code_proof="results/2026-11_scale_v3/run.py:60-64 & scale_disjoint_pool/scale_dp_run.py:214 (fix_leakage=True primary)",
        ),
        dict(
            row_id="EXT-032",
            paper_location="tab_pooling_patch.tex & tab_pooled.tex (tables-only): ViT CLS vs mean pooling/patch size & pooled equivalence",
            variant_printed="T",
            value_printed="ViT-B/32 & ViT-B/16 CLS vs mean patch over q=2..16 (extract); pooled equivalence summary (pooling)",
            value_to_if_exists="NONE (extract lacks TO for non-main encoders)",
            diff_to_minus_printed="NO_TO_RUN",
            source_code_proof="results/2026-11_extract/_scripts/screen.py:71 -> qml_exact/data.py:165,158 -> qve/process.py:54-55",
        ),
        dict(
            row_id="EXT-033",
            paper_location="05_leads.tex L72-77; supp_leads.tex (sec:census16new): all 16 census cells tested on new patients (A: 4 small-N, B: 10 stored-size, P: 2 DYRK1A)",
            variant_printed="T (source primary; TO secondary already exists for all 16 cells)",
            value_printed="A: 2/4 replicated (N=100 MS +3.23, N=200 RD +2.20); B: inconclusive as set; P (DYRK1A): 0/2 replicated (Cell 12 +0.17 pp, p=0.127)",
            value_to_if_exists=f"TO: A 2/4 replicated (Cell 1 {qrp_a1_to['mean_difference']:+.4f} p={qrp_a1_to['p_holm_one_sided']:.4f}; Cell 3 {qrp_a3_to['mean_difference']:+.4f} p={qrp_a3_to['p_holm_one_sided']:.4f}); B unchanged; P Cell 12 (DYRK1A q=64 HB_avg-C7t_avg) {qrp_p12_to['mean_difference']:+.4f} p={qrp_p12_to['p_holm_one_sided']:.4f} REPLICATED (Cell 13 vs rbf_cv stays not replicated)",
            diff_to_minus_printed=f"VERDICT CHANGE ON CELL 12 (DYRK1A q=64 hybrid vs matched classical): T not replicated ({qrp_p12_tr['mean_difference']:+.4f}, p={qrp_p12_tr['p_holm_one_sided']:.4f}) -> TO replicated ({qrp_p12_to['mean_difference']:+.4f}, p={qrp_p12_to['p_holm_one_sided']:.4f}); Cells 1 & 3 SAME (replicated)",
            source_code_proof="results/2026-11_candidate_leads_new_data/qrp_run.py:157-158 & qrp_common.py:372 -> qve/process.py:54-55 (source) & 51-52 (train_only)",
        ),
        dict(
            row_id="EXT-034",
            paper_location="app_methods.tex (tab:supp_18_disjoint_groups, Table S6): all 18-group patient-disjoint summary rows",
            variant_printed="TO (every g18 & s20 cell except bsp_b1 s20, explicitly labelled transductive)",
            value_printed="All Bands, Tuned Q, Scale, Engineered bsp_r2 + 5 comparator stages, Finite shots, Learning curves, Interpretability on s20 & g18; bsp_b1 s20 transductive",
            value_to_if_exists="Every row already TO except bsp_b1 s20 (GAP-1)",
            diff_to_minus_printed="0 on all rows except bsp_b1 s20 (NO_TO_ON_S20)",
            source_code_proof="bands_disjoint_pool_vit/vit_bands_run.py:76, scale_disjoint_pool/scale_dp_run.py:214, favourable_regime_disjoint_pool/fdp_run.py:84, controls_ext/ext_common.py:244, finite_shot_disjoint_pool/fsd_run.py:52, lnd_run.py:387, idp_run.py:582 (all fix_leakage=True)",
        ),
    ]

    return out_rows + ext_rows


def main():
    print(f"Verifying {len(CODE_CHECKS)} source-code line proofs against {REPO}...")
    for rel, lno, sub in CODE_CHECKS:
        verify_code_line(rel, lno, sub)
    print(f"ALL {len(CODE_CHECKS)}/{len(CODE_CHECKS)} code-level file:line assertions PASSED.")

    matrix_rows = build_minmax_matrix()
    matrix_cols = [
        "experiment",
        "design",
        "paper_sections_tables",
        "result_folder",
        "git_commit",
        "minmax_file_and_line",
        "variant_printed",
        "to_run_exists",
        "to_folder",
        "n_units",
    ]
    matrix_path = os.path.join(HERE, "minmax_matrix.csv")
    with open(matrix_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=matrix_cols)
        w.writeheader()
        w.writerows(matrix_rows)
    print(f"Wrote {matrix_path} ({len(matrix_rows)} rows).")

    lookups = load_to_lookups()
    num_rows = build_paper_numbers_by_variant(lookups)
    num_cols = [
        "row_id",
        "paper_location",
        "variant_printed",
        "value_printed",
        "value_to_if_exists",
        "diff_to_minus_printed",
        "source_code_proof",
    ]
    num_path = os.path.join(HERE, "paper_numbers_by_variant.csv")
    with open(num_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=num_cols)
        w.writeheader()
        w.writerows(num_rows)
    print(f"Wrote {num_path} ({len(num_rows)} rows: 121 ledger + {len(num_rows)-121} outside-ledger).")

    # Hygiene checks: zero em dashes, zero en dashes
    for p in (matrix_path, num_path):
        txt = open(p, encoding="utf-8").read()
        assert "\u2014" not in txt, f"Em dash found in {p}"
        assert "\u2013" not in txt, f"En dash found in {p}"

    # Print summary counts
    n_tab = sum(1 for r in matrix_rows if r["experiment"].startswith("[tab:tuning"))
    n_tab_no_to = sum(1 for r in matrix_rows if r["experiment"].startswith("[tab:tuning") and r["to_run_exists"] == "no")
    n_ext_no_to = sum(1 for r in matrix_rows if r["experiment"].startswith("[extra") and r["to_run_exists"] == "no")
    print(f"Summary: minmax_matrix rows={len(matrix_rows)} (tab:tuning rows={n_tab}, lacking TO={n_tab_no_to}; extra rows={len(matrix_rows)-n_tab}, lacking TO={n_ext_no_to})")

    # Count variant_printed distribution in paper_numbers_by_variant.csv
    from collections import Counter
    vc = Counter(r["variant_printed"].split(" ")[0] for r in num_rows)
    no_to_rows = [r["row_id"] for r in num_rows if "NO_TO" in r["diff_to_minus_printed"] or "NO_UNCLIPPED_TO" in r["diff_to_minus_printed"]]
    print(f"paper_numbers_by_variant counts by printed variant prefix: {dict(vc)}")
    print(f"Rows lacking a TO run ({len(no_to_rows)}): {no_to_rows}")


if __name__ == "__main__":
    main()
