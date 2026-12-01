#!/usr/bin/env python3
"""Build extended 121-row ledger (T vs TO on both s20 & g18) and 155-row post-Part-2 audit CSV.

Outputs (to --out-ledger-dir and --out-audit-dir):
  1. numbers_for_paper_extended.csv (121 rows x 39 cols: exact COLS_25 + 14 T/TO columns)
  2. NUMBERS_FOR_PAPER_extended.md  (T vs TO two-design summary table)
  3. paper_numbers_by_variant_post_part2.csv (155 rows: 121 ledger + 34 EXT-*)
"""

import argparse
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd

REPO = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
RESULTS = os.path.join(REPO, "results")
LEDGER_DIR = os.path.join(RESULTS, "2026-11_main_analysis_ledger")
AUDIT_DIR = os.path.join(RESULTS, "2026-11_minmax_audit")

_COMMIT_CACHE = None


def folder_commit(folder_or_rel):
    global _COMMIT_CACHE
    if _COMMIT_CACHE is None:
        _COMMIT_CACHE = {}
        try:
            out = subprocess.check_output(
                ["git", "log", "-n", "600", "--name-only", "--format=__COMMIT__ %h"],
                cwd=REPO,
                universal_newlines=True,
            )
            cur = "HEAD"
            for ln in out.splitlines():
                if ln.startswith("__COMMIT__ "):
                    cur = ln.split()[1]
                elif ln.strip():
                    _COMMIT_CACHE.setdefault(ln.strip(), cur)
        except Exception:
            pass
    if folder_or_rel in _COMMIT_CACHE:
        return _COMMIT_CACHE[folder_or_rel]
    pref = folder_or_rel if folder_or_rel.startswith("results/") else f"results/{folder_or_rel}/"
    for k, v in _COMMIT_CACHE.items():
        if k.startswith(pref):
            return v
    return "UNCOMMITTED"


def check_clean_text(txt, label):
    assert "\u2014" not in txt and "\u2013" not in txt, f"Em/en dash detected in {label}"
    uuid_rx = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
    assert not uuid_rx.search(txt), f"UUID detected in {label}"


def _clean_str(x):
    s = str(x) if x is not None and not (isinstance(x, float) and np.isnan(x)) else ""
    return s.replace("\u2014", "-").replace("\u2013", "-")


def load_live_to():
    """Load live Part 2 + stored TO metrics used to fill TO columns."""
    data = {}
    data["band_c"] = pd.read_csv(os.path.join(AUDIT_DIR, "band_c_12cell_to.csv"))
    data["wg_bands"] = pd.read_csv(os.path.join(RESULTS, "2026-11_bands_tuned_quantum_widegrid", "bands_family_level.csv"))
    data["fto_con"] = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_train_only", "contrasts.csv"))
    data["b1_con"] = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_b1_train_only", "contrasts.csv"))
    data["s20_sc"] = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "s20_stage_contrasts.csv"))
    data["ext_sc"] = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_controls_ext", "stage_contrasts.csv"))
    data["qrp"] = pd.read_csv(os.path.join(RESULTS, "2026-11_candidate_leads_new_data", "qrp_cells.csv"))

    part2_folders = [
        "2026-11_favourable_regime_b1_train_only",
        "2026-11_tier3_labels_v2_train_only",
        "2026-11_method_chexpert_labels_train_only",
        "2026-11_method_comorbidity_labels_train_only",
        "2026-11_method_chexpert_insurance_train_only",
        "2026-11_trained_circuit_t07c_train_only",
        "2026-11_trained_circuit_t07d_train_only",
        "2026-11_noise_v3_train_only",
        "2026-11_noise_v3_all_rows_train_only",
        "2026-11_extract_train_only",
        "2026-11_public_b01_train_only",
        "2026-11_method_encoding_range_train_only",
        "2026-11_method_data_matched_entanglement_train_only",
        "2026-11_method_reopen_dead_ends_train_only",
        "2026-11_method_stacking_diversity_train_only",
        "2026-11_method_subgroup_behaviour_train_only",
        "2026-11_issues_55_56_57_exact_train_only",
        "2026-11_method_hybrid_mkl_ard_train_only",
        "2026-11_method_trained_kernel_train_only",
        "2026-11_method_geometry_guided_train_only",
        "2026-11_kernel_geometry_effrank_train_only",
        "2026-11_method_equivalence_x4_train_only",
    ]
    data["p2_dec"] = {}
    for f in part2_folders:
        for fn in ("decision.json", "t07c_decision.json", "t07d_decision.json"):
            p = os.path.join(RESULTS, f, fn)
            if os.path.exists(p):
                data["p2_dec"][f] = json.load(open(p))
                break
    return data


def part2_overrides(live):
    """Return exact TO updates for rows that were NONE or CHANGED or updated by Part 2."""
    qrp = live["qrp"]
    p2 = live["p2_dec"]
    b1_dec = p2.get("2026-11_favourable_regime_b1_train_only", {})

    c1 = qrp[(qrp["no"] == 1) & (qrp["scaling"] == "train_only")].iloc[0]
    c3 = qrp[(qrp["no"] == 3) & (qrp["scaling"] == "train_only")].iloc[0]
    c12 = qrp[(qrp["no"] == 12) & (qrp["scaling"] == "train_only")].iloc[0]

    ov = {}

    ov["T1-AUC-B3"] = {
        "verdict_T": "s20: no difference; g18: no difference",
        "verdict_TO": "s20: behind (s0-9 p_holm=0.0117) / no diff (s10-19); g18: no difference",
        "same_or_changed_T_vs_TO": "CHANGED",
    }
    ov["T1-F1-T-trans"] = {
        "verdict_T": "s20: behind (s0-9) / no diff (s10-19); g18: no difference",
        "verdict_TO": "s20: behind (s0-9 -0.0043) / no diff (s10-19 -0.0002); g18: no difference",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["T1C-EQ-11"] = {
        "value_TO_s20": "s20 TO: 3 at 0.01, 7 at 0.02, 7 at 0.03 (11 rows, paper_rows_x4.csv)",
        "to_source_file_and_col": "results/2026-11_method_equivalence_x4_train_only/paper_rows_x4.csv (n_holm_0.01/0.02/0.03)",
        "to_commit": folder_commit("2026-11_method_equivalence_x4_train_only"),
        "verdict_T": "s20: equivalent (3/7/7 of 11); g18: equivalent",
        "verdict_TO": "s20: equivalent (3/7/7 of 11); g18: equivalent (6/7/7 of 11)",
        "same_or_changed_T_vs_TO": "SAME",
    }
    ov["T1C-EQ-Cpca"] = {
        "value_TO_s20": "s20 TO: mean -0.0035 [-0.0099, +0.0025], within 0.01/0.02/0.03 (6 cells, p_holm=0.0047 at 0.02)",
        "to_source_file_and_col": "results/2026-11_method_equivalence_x4_train_only/paper_rows_x4.csv (C-pca)",
        "to_commit": folder_commit("2026-11_method_equivalence_x4_train_only"),
        "verdict_T": "equivalent",
        "verdict_TO": "equivalent (s20 within 0.01/0.02; g18 within 0.01/0.02)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    g_d = p2.get("2026-11_kernel_geometry_effrank_train_only", {})
    ov["T1C-Geo-g"] = {
        "value_TO_s20": f"s20 TO: max cell mean g(RBF->Q) {float(g_d.get('s20_max_g_rbf_to_q_to', 1.4976)):.3f} (<=1.50 holds)",
        "to_source_file_and_col": "results/2026-11_kernel_geometry_effrank_train_only/geometric_difference_summary.csv (g_rbf_to_q)",
        "to_commit": folder_commit("2026-11_kernel_geometry_effrank_train_only"),
        "verdict_T": "descriptive",
        "verdict_TO": "descriptive (s20 max 1.498, g18 max 1.477, <=1.50 holds)",
        "same_or_changed_T_vs_TO": "SAME",
    }
    ov["EXT-021"] = {
        "value_TO": f"s20 TO max cell mean {float(g_d.get('s20_max_g_rbf_to_q_to', 1.4976)):.3f} (vs T 1.498); g18 TO {float(g_d.get('g18_max_g_rbf_to_q_to', 1.4771)):.3f}; 8/8 checks SAME",
        "verdict_T": "descriptive (<=1.50)",
        "verdict_TO": "descriptive (<=1.50)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    r_s20 = b1_dec.get("s20_table_s6_row_rbf_s0_19", {})
    ms_to = float(r_s20.get("medsiglip_to_delta", -0.003913768)) * 100.0
    rd_to = float(r_s20.get("raddino_to_delta", -0.001430522)) * 100.0
    ov["T2A-b1-ctrl"] = {
        "value_TO_s20": f"s20 TO bsp_b1 (200 units): no lead vs rbf_tuned or bestpooled in any seedset; s0-19 rbf_tuned MS {ms_to:+.2f} pp, RD {rd_to:+.2f} pp",
        "to_source_file_and_col": "results/2026-11_favourable_regime_b1_train_only/contrasts.csv (delta_mean, p_adj_12)",
        "to_commit": folder_commit("2026-11_favourable_regime_b1_train_only"),
        "verdict_T": "no difference (no lead)",
        "verdict_TO": "no lead (experiment-level negative control SAME; 1/18 adj12 contrast s0-19 MS bestpooled flips no diff -> behind -0.0030 p_adj=0.0048)",
        "same_or_changed_T_vs_TO": "SAME (negative control; 1/18 sub-contrast CHANGED)",
    }
    ov["EXT-034"] = {
        "value_TO": f"26/26 rows TO complete; bsp_b1 s20 row MS {ms_to:+.2f} / RD {rd_to:+.2f} pp (Yes, no lead); zero duplicate rows",
        "verdict_T": "25/26 TO, bsp_b1 s20 T",
        "verdict_TO": "26/26 TO; Yes (no lead)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["T2B-mlp-last"] = {
        "value_TO_s20": "s20 TO (M4_pca_mlp_s4, 20 seeds): MedSigLIP +0.0209 (62.9%, 20/20), RAD-DINO +0.0125 (61.9%, 19/20), p_adj<=4.6e-5",
        "to_source_file_and_col": "results/2026-11_favourable_regime_controls_ext/stage_contrasts.csv (M4_pca_mlp_s4, delta_mean, p_adj_12)",
        "to_commit": folder_commit("2026-11_favourable_regime_controls_ext"),
        "verdict_T": "ahead (s20 3-stage T: +2.0/+1.3 pp, 62%/66%)",
        "verdict_TO": "ahead (s20 M4 TO: +2.09/+1.25 pp, 62.9%/61.9%; g18 M4 TO: +1.68/+1.47 pp, 50.8%/73.0%)",
        "same_or_changed_T_vs_TO": "SAME",
    }
    ov["T2B-byq-after"] = {
        "value_TO_s20": "s20 TO (M4_pca_mlp_s4, 20 seeds): q=4 MS +0.0067 (ahead), RD +0.0013 (not separated); q=16 MS +0.0467, RD +0.0236 (both ahead)",
        "to_source_file_and_col": "results/2026-11_favourable_regime_controls_ext/stage_by_q.csv (M4_pca_mlp_s4, delta_mean, p_adj_12)",
        "to_commit": folder_commit("2026-11_favourable_regime_controls_ext"),
        "verdict_T": "ahead at q=16 / no diff at q=4 (RD)",
        "verdict_TO": "ahead at q=16 (+4.67/+2.36 pp) / no diff at q=4 RD (+0.13 pp), MS q=4 ahead (+0.67 pp)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["T2-r2-find"] = {
        "value_TO_s20": "3-enc widegrid TO (6 findings): 0/6 ahead of tuned RBF (6/6 level); behind best classical in 5/6 F1 and 6/6 AUC",
        "to_source_file_and_col": "results/2026-11_two_repetition_finding_labels_widegrid/answer_counts.csv (prep=train_only)",
        "to_commit": folder_commit("2026-11_two_repetition_finding_labels_widegrid"),
        "verdict_T": "no diff vs RBF; behind best classical on 5/6 F1 (6/6 AUC)",
        "verdict_TO": "no diff vs RBF (6/6 level); behind best classical on 5/6 F1 (6/6 AUC)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["T3-noise-8q"] = {
        "value_TO_s20": "s20 TO (20/20 Gate 2 PASS): N1 base 4096 shots F1 RD -0.0093, MS -0.0017 (2/2 within 0.02); N2 F1 0/2 behind; 2/52 AUC MS vs rbfcv base shots (psd/raw) flip no diff -> behind",
        "to_source_file_and_col": "results/2026-11_noise_v3_all_rows_train_only/contrasts.csv (delta_mean, p_holm, reading)",
        "to_commit": folder_commit("2026-11_noise_v3_all_rows_train_only"),
        "verdict_T": "equivalent (within 0.02 F1/AUC); N2 F1/AUC no diff",
        "verdict_TO": "N1 equivalent (within 0.02 F1/AUC); N2 F1 no diff; 2/52 test_auc MS vs rbfcv base shots (psd/raw) CHANGED to behind",
        "same_or_changed_T_vs_TO": "CHANGED (2/52 AUC contrasts; headline N1/N2 F1 SAME)",
    }
    ov["EXT-027"] = {
        "value_TO": "N1 TO 2/2 within 0.02 F1 & AUC (Gate 2 PASS); 2/52 AUC MS vs rbfcv base shots psd -0.0129 (p_holm=0.0117) / raw -0.0111 (p_holm=0.0430) flip behind",
        "verdict_T": "within 0.02; AUC no diff",
        "verdict_TO": "N1 within 0.02; 2/52 AUC behind",
        "same_or_changed_T_vs_TO": "CHANGED",
    }

    ov["SH-noise-v3"] = {
        "value_TO_s20": "s20 TO (60/60): 24/24 (6 cells x 4 levels) within 0.02 F1; N2 0/30 behind tuned RBF; 0/348 contrasts changed",
        "to_source_file_and_col": "results/2026-11_noise_v3_train_only/contrasts.csv (reading, p_holm)",
        "to_commit": folder_commit("2026-11_noise_v3_train_only"),
        "verdict_T": "equivalent (6/6)",
        "verdict_TO": "equivalent (6/6, 0/348 changed)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["T3-findings-1r"] = {
        "value_TO_s20": "s20 TO (1,125 units): 0/54 cells ahead by rule (svm_linear_bal 3, svm_rbf_bal 0, svm_rbf_cv 0); 0/324 core cell changes",
        "to_source_file_and_col": "results/2026-11_method_chexpert_labels_train_only/comparison.csv (verdict, p_holm)",
        "to_commit": folder_commit("2026-11_method_chexpert_labels_train_only"),
        "verdict_T": "no difference / inconclusive (0/54 ahead)",
        "verdict_TO": "no difference / inconclusive (0/54 ahead; 0/324 changed)",
        "same_or_changed_T_vs_TO": "SAME",
    }
    ov["EXT-010"] = {
        "value_TO": "s20 TO: 0/54 cells ahead; 0/324 core cell verdicts changed; null Holm sig 2 vs 2",
        "verdict_T": "inconclusive (0 ahead)",
        "verdict_TO": "inconclusive (0 ahead)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["OTH-chexpert"] = {
        "value_TO_s20": "CheXpert TO (160/160): QSVM not ahead of tuned RBF; Band A vs lin_unbal 6/16 (no replication); Band B 0 ahead vs lin_bal/rbf_cv",
        "to_source_file_and_col": "results/2026-11_method_chexpert_insurance_train_only/comparison.csv (delta_mean, p_holm)",
        "to_commit": folder_commit("2026-11_method_chexpert_insurance_train_only"),
        "verdict_T": "no difference",
        "verdict_TO": "no difference (0/16 Band A/B verdict changes)",
        "same_or_changed_T_vs_TO": "SAME",
    }
    ov["EXT-013"] = {
        "value_TO": "CheXpert TO: mean F1 0.531 (b=1) / 0.544 (b=0.25) vs rbf_cv 0.523; 0 pooled Band A/B verdict changes",
        "verdict_T": "no difference",
        "verdict_TO": "no difference",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["OTH-5lab"] = {
        "value_TO_s20": "s20 TO (300/300): 0/30 cells ahead of RBF (rbf_bal range -0.0197 to +0.0070 F1); level2 linear_bal 1/10 ahead, rbf_bal 0/10",
        "to_source_file_and_col": "results/2026-11_tier3_labels_v2_train_only/labels_pooled_over_q.csv (delta_mean, verdict)",
        "to_commit": folder_commit("2026-11_tier3_labels_v2_train_only"),
        "verdict_T": "no difference",
        "verdict_TO": "no difference (0 level1/level2 verdict changes)",
        "same_or_changed_T_vs_TO": "SAME",
    }
    ov["EXT-011"] = {
        "value_TO": "s20 TO (300/300): 0/30 cells ahead of RBF; 0/30 level1 and 0/10 level2 verdict changes",
        "verdict_T": "no difference",
        "verdict_TO": "no difference",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["EXT-012"] = {
        "value_TO": "s20 TO (540/540): 0 ahead/behind in EXT-012 census; 1/162 cell (MS q=4 C2 qsvm_bal vs rbf_cv) +0.0131 p=0.0410 -> +0.0120 p=0.0703 (ahead -> not ahead)",
        "verdict_T": "no advantage (1/162 cell ahead)",
        "verdict_TO": "no advantage (0/162 primary cell ahead)",
        "same_or_changed_T_vs_TO": "CHANGED (1/162 cell; census EXT-012 SAME)",
    }

    ov["OTH-9enc"] = {
        "value_TO_s20": "s20 TO (710/710): 0/70 cells ahead of balanced/tuned RBF; 1/70 cell (vit32-in21k-cls q=8 vs linear) flips no difference -> behind (-0.0247 vs -0.0226)",
        "to_source_file_and_col": "results/2026-11_extract_train_only/summary.csv (delta_mean, verdict)",
        "to_commit": folder_commit("2026-11_extract_train_only"),
        "verdict_T": "no difference (never ahead of RBF)",
        "verdict_TO": "no difference vs RBF; 1/70 vs linear (vit32-in21k-cls q=8) CHANGED to behind",
        "same_or_changed_T_vs_TO": "CHANGED (1/70 vs linear; never ahead of RBF holds)",
    }
    ov["EXT-032"] = {
        "value_TO": "s20 TO (44 vit16/vit32 cells): 0 ahead of tuned RBF; mean vit32 patch vs CLS -0.0010 (holds)",
        "verdict_T": "no advantage (patch vs CLS holds)",
        "verdict_TO": "no advantage (patch vs CLS holds)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    ov["OTH-dyrk1a"] = {
        "value_TO_s20": "B01 TO (1,200+200): DYRK1A fidelity behind tuned RBF at q=4,8,64; 80-cell Reading 1 ahead drops 2 -> 1 (only fmnist q=64 +0.0025); planted fmnist q=8 flips NOT detected -> detected (+0.0024); 9/122 changed",
        "to_source_file_and_col": "results/2026-11_public_b01_train_only/b01_cells.csv (mean_delta, verdict)",
        "to_commit": folder_commit("2026-11_public_b01_train_only"),
        "verdict_T": "no advantage vs tuned RBF; 3/4 planted signals detected (FMNIST q=8 missed)",
        "verdict_TO": "no advantage vs tuned RBF; 4/4 planted signals detected (FMNIST q=8 +0.0024 detected); Reading 1 ahead 1/80; 9/122 changed",
        "same_or_changed_T_vs_TO": "CHANGED (9/122 cells incl FMNIST q=8 planted & Reading 1 count 2->1)",
    }
    ov["EXT-018"] = {
        "value_TO": "FMNIST TO: fidelity behind tuned RBF (-1.6 to -0.2 pp); hybrid avg ahead of matched classical at q=64 (+0.3 pp) but -0.4 pp vs tuned RBF; planted q=8 detected (+0.2 pp)",
        "verdict_T": "no advantage vs tuned RBF; planted q=8 missed",
        "verdict_TO": "no advantage vs tuned RBF; planted q=8 detected",
        "same_or_changed_T_vs_TO": "CHANGED",
    }

    ov["OTH-enc8"] = {
        "value_TO_s20": "s20 unclipped TO (120/120): 0/128 ahead of own linear & own RBF; 0/128 ahead of best of four; 4/640 mimic/medsiglip q=4 vs_E0 (E2,E3,E5,E7) flip no diff -> worse",
        "to_source_file_and_col": "results/2026-11_method_encoding_range_train_only/comparison.csv (delta_mean, verdict)",
        "to_commit": folder_commit("2026-11_method_encoding_range_train_only"),
        "verdict_T": "no difference (no advantage over E0/baselines)",
        "verdict_TO": "no advantage (0 ahead); 4/640 mimic/medsiglip q=4 vs_E0 (E2,E3,E5,E7) CHANGED to worse",
        "same_or_changed_T_vs_TO": "CHANGED (4/640 cell contrasts; pooled/lead verdicts SAME)",
    }

    ov["LD-smallN-2"] = {
        "to_source_file_and_col": "results/2026-11_candidate_leads_new_data/qrp_cells.csv (scaling=train_only, mean_difference, p_holm_one_sided, verdict)",
        "to_commit": folder_commit("2026-11_candidate_leads_new_data"),
        "verdict_T": "Cells 1,3 ahead (replicated); Cell 12 (DYRK1A q=64) not replicated (+0.0017, p_h1=0.1265)",
        "verdict_TO": f"Cells 1,3 ahead (+{float(c1['mean_difference']):.4f}, +{float(c3['mean_difference']):.4f}); Cell 12 (DYRK1A q=64) CHANGED to replicated (+{float(c12['mean_difference']):.4f}, p_h1={float(c12['p_holm_one_sided']):.4f})",
        "same_or_changed_T_vs_TO": "CHANGED (Cell 12 DYRK1A q=64 not replicated -> replicated)",
    }
    ov["LD-census"] = {
        "to_source_file_and_col": "N/A (meta-census across stored T and TO folders)",
        "to_commit": folder_commit("2026-11_candidate_leads_new_data"),
        "verdict_T": "descriptive",
        "verdict_TO": "descriptive (meta-census out of scope to rerun)",
        "same_or_changed_T_vs_TO": "NOT_APPLICABLE",
    }

    ov["ABL-kta"] = {
        "value_TO_s20": "s20 TO (180/180): 0/40 Holm ahead; 0/40 raw ahead (was 1/40 under T); trained mean F1 53.93% vs 53.96% rbf_cv; 5/40 raw cell flips",
        "to_source_file_and_col": "results/2026-11_method_trained_kernel_train_only/decision.json (mean_trained_f1_to, cell_raw_40_changed)",
        "to_commit": folder_commit("2026-11_method_trained_kernel_train_only"),
        "verdict_T": "no difference (0/40 Holm, 1/40 raw ahead)",
        "verdict_TO": "no difference (0/40 Holm, 0/40 raw ahead; 5/40 raw changed)",
        "same_or_changed_T_vs_TO": "CHANGED (5/40 raw cells; 40/40 Holm SAME)",
    }
    ov["ABL-sel36"] = {
        "value_TO_s20": "s20 TO (100/100 Gate 2 PASS): 0/60 real-baseline ahead (F1 52.9-53.2% vs 53.7% rbf_cv); 14/180 Holm-10 (17/180 raw) shifts of which 12/14 Holm are n=5 vs n=10 at q=16 (90/90 seed-matched real-baseline SAME)",
        "to_source_file_and_col": "results/2026-11_method_geometry_guided_train_only/paired_stats.csv (delta, p_holm)",
        "to_commit": folder_commit("2026-11_method_geometry_guided_train_only"),
        "verdict_T": "no difference (0 ahead of classical)",
        "verdict_TO": "no difference (0 ahead of classical; 14/180 Holm changed, 90/90 seed-matched real-baseline SAME)",
        "same_or_changed_T_vs_TO": "CHANGED (14/180 Holm cells; 0 primary verdict changes)",
    }
    ov["ABL-reopen"] = {
        "value_TO_s20": "s20 TO (60/60): 0/5 group verdict changes; 0 ahead of rbf_bal Holm6; dense below baselines (-2.7 pp); 2/126 cell flips (projZ_g10)",
        "to_source_file_and_col": "results/2026-11_method_reopen_dead_ends_train_only/decision.json (groups, cell_verdicts_changed)",
        "to_commit": folder_commit("2026-11_method_reopen_dead_ends_train_only"),
        "verdict_T": "no difference (dense below baselines)",
        "verdict_TO": "no difference (dense below baselines; 0 group changes, 2/126 cell flips)",
        "same_or_changed_T_vs_TO": "CHANGED (2/126 cells; 5/5 groups SAME)",
    }
    ov["ABL-dme"] = {
        "value_TO_s20": "s20 TO (120/120): 0/12 criterion met; 0/228 comparison rows changed vs T; max |delta G1/G2-G0| 0.0072",
        "to_source_file_and_col": "results/2026-11_method_data_matched_entanglement_train_only/decision.json (n_criterion_met_to, n_cell_verdict_changed)",
        "to_commit": folder_commit("2026-11_method_data_matched_entanglement_train_only"),
        "verdict_T": "no difference",
        "verdict_TO": "no difference (0/228 changed)",
        "same_or_changed_T_vs_TO": "SAME",
    }

    t07d_dec = p2.get("2026-11_trained_circuit_t07d_train_only", {})
    ov["ABL-train-cal"] = {
        "value_TO_s20": (
            "s20 TO t07c (80+96): 0/14 ahead/behind (fid_q64 Stage 1 +0.00744 < 0.01 not_moved); PQK 0/32 changed | "
            "t07d (80+160+16 init, Gate 2 PASS): Stage A not_grid_artefact (SAME), Stage B Reading 3 (0/14/2 vs ctrl, 0/15/1 vs rbf_cv, SAME); 10/176 Holm-8 fid tied<->behind boundary shifts (32/32 pqk SAME, 0 ahead)"
        ),
        "to_source_file_and_col": "results/2026-11_trained_circuit_t07c_train_only/t07c_cells.csv & t07d_train_only/t07d_to_vs_t.csv",
        "to_commit": f"{folder_commit('2026-11_trained_circuit_t07c_train_only')}/{folder_commit('2026-11_trained_circuit_t07d_train_only')}",
        "verdict_T": "no difference (t07c 14 tied, 2 behind fid_q64; t07d Stage B Reading 3 0/14/2 vs ctrl, 0/15/1 vs rbf_cv)",
        "verdict_TO": "no difference (t07c 0/14/0; t07d Stage A not_grid_artefact & Stage B Reading 3 0/14/2 vs ctrl, 0/15/1 vs rbf_cv SAME; 10/176 fid tied<->behind shifts)",
        "same_or_changed_T_vs_TO": "CHANGED (t07c fid_q64 not_run; t07d 10/176 fid boundary shifts; headline Stage A/B Reading 3 & 0 ahead SAME)",
    }
    ov["EXT-014"] = {
        "value_TO": "t07c TO: 0/32 cells changed in tab_trained_circuit_2 (PQK); fid_q64 failed Stage 1 movement threshold (+0.00744 < 0.01, 4 primary q64 behind -> not_run)",
        "verdict_T": "0/16 ahead (2/16 fid_q64 behind)",
        "verdict_TO": "0/14 ahead (fid_q64 not_run; PQK 0/32 changed)",
        "same_or_changed_T_vs_TO": "CHANGED (t07c reading & fid_q64 not_run)",
    }
    ov["EXT-015"] = {
        "value_TO": "t07d TO (Gate 2 PASS): Stage A not_grid_artefact & Stage B Reading 3 (0/14/2 vs Uw, 0/15/1 vs rbf_cv) SAME; 10/176 Holm-8 fid tied<->behind shifts (2/64 under Holm-16); 32/32 pqk SAME",
        "to_source_file_and_col": "results/2026-11_trained_circuit_t07d_train_only/t07d_to_vs_t.csv & t07d_decision.json",
        "to_commit": folder_commit("2026-11_trained_circuit_t07d_train_only"),
        "verdict_T": "Stage A not_grid_artefact; Stage B Reading 3 (0/14/2 vs Uw, 0/15/1 vs rbf_cv)",
        "verdict_TO": "Stage A not_grid_artefact & Stage B Reading 3 SAME; 10/176 Holm-8 fid boundary shifts (0 ahead)",
        "same_or_changed_T_vs_TO": "CHANGED (10/176 Holm-8 fid boundary shifts; headline Reading 3 SAME)",
    }

    ov["ABL-mkl4"] = {
        "value_TO_s20": "s20 TO (160/160 L55): 0/4 HB_mkl vs C7t_mkl ahead; L55 no learned-weight gain; 1/12 primary contrast (HB_mkl vs rbf_cv MS small) flips tied -> behind (-0.0075, p_holm=0.0454)",
        "to_source_file_and_col": "results/2026-11_method_hybrid_mkl_ard_train_only/l55_cells.csv (mean_diff, p_holm, verdict)",
        "to_commit": folder_commit("2026-11_method_hybrid_mkl_ard_train_only"),
        "verdict_T": "no difference (no learned-weight gain)",
        "verdict_TO": "no difference (no learned-weight gain; 1 primary cell vs rbf_cv tied -> behind)",
        "same_or_changed_T_vs_TO": "CHANGED (1/12 primary cell; reading SAME)",
    }
    ov["ABL-bw24"] = {
        "value_TO_s20": "s20 TO (240/240 L57+L57b): 0/24 ahead of rbf_ard; no lift; 1/24 primary cell (rad-dino q=8 fid_ard vs rbf_ard) flips tied -> behind (-0.0060, p_holm=0.0434)",
        "to_source_file_and_col": "results/2026-11_method_hybrid_mkl_ard_train_only/l57_cells.csv (mean_diff, p_holm, verdict)",
        "to_commit": folder_commit("2026-11_method_hybrid_mkl_ard_train_only"),
        "verdict_T": "no difference (23 no diff, 1 behind)",
        "verdict_TO": "no difference (0 ahead, 1 primary cell fid_ard vs rbf_ard RD q8 tied -> behind)",
        "same_or_changed_T_vs_TO": "CHANGED (1/24 primary cell; reading SAME)",
    }
    ov["ABL-pls6"] = {
        "value_TO_s20": "s20 TO (240/240 i55/56/57 + parts_m22b L56c): 6/6 O1/O2 rule outcomes SAME; 0/6 PLS exceed best classical (T 0/6); 4/96 primary directional (10/96 4-class) cell changes",
        "to_source_file_and_col": "results/2026-11_issues_55_56_57_exact_train_only/decision.json & mkl_ard/l56c_best_classical_to.csv",
        "to_commit": folder_commit("2026-11_issues_55_56_57_exact_train_only"),
        "verdict_T": "ahead vs tuned RBF (5/6 AUC); 0/6 exceed best classical",
        "verdict_TO": "O1/O2 rule outcomes 6/6 SAME; 0/6 PLS exceed best classical; 4/96 primary directional (10/96 4-class) changed",
        "same_or_changed_T_vs_TO": "CHANGED (10/96 4-class cell flips; 6/6 rule outcomes SAME)",
    }
    ov["EXT-016"] = {
        "value_TO": "s20 TO (80/80): 0/3 stack rules ahead of classical stack (b=1 -0.0015, b=0.25 -0.0009, rbf4 -0.0005); 3/240 diversity cell flips",
        "verdict_T": "no advantage (tie vs stack)",
        "verdict_TO": "no advantage (tie vs stack; 3/240 diversity changed)",
        "same_or_changed_T_vs_TO": "CHANGED (3/240 diversity cells; stack readings SAME)",
    }
    ov["EXT-017"] = {
        "value_TO": "s20 TO (60/60): 0/12 protocol criteria met; mean F1 53.2% vs 53.5% RBF (-0.3 pp); 27/1440 all-comparison cell flips",
        "verdict_T": "no advantage (0/12)",
        "verdict_TO": "no advantage (0/12; 27/1440 all-row flips)",
        "same_or_changed_T_vs_TO": "CHANGED (27/1440 all-row cells; 0/12 criteria SAME)",
    }
    ov["SH-10cells-lq"] = {
        "value_TO_s20": "s20 TO: 8/10 within 0.02 F1 at 4,096 shots (vs 9/10 T; medsiglip-v2 q=256 moves 4096 -> 16384)",
        "to_source_file_and_col": "results/2026-11_finite_shot_large_q_train_only/decision.json (T1_4096_shots)",
        "to_commit": folder_commit("2026-11_finite_shot_large_q_train_only"),
        "verdict_T": "equivalent (9/10 at 4,096)",
        "verdict_TO": "equivalent (8/10 at 4,096)",
        "same_or_changed_T_vs_TO": "CHANGED (9/10 -> 8/10 at 4,096)",
    }
    return ov


def infer_t_vs_to_status(row_id, vp, v_today, v_to_exists, diff_str, ov):
    if row_id in ov and "same_or_changed_T_vs_TO" in ov[row_id]:
        return ov[row_id]["same_or_changed_T_vs_TO"]
    vp_s = str(vp)
    if vp_s == "NONE":
        return "NOT_APPLICABLE"
    if "Tier C" in str(diff_str) or str(v_to_exists) == "NONE" or "NO_TO_RUN" in str(diff_str):
        return "NO_TO_RUN (Tier C)"
    if "N/A" in str(diff_str) or "Not applicable" in str(v_to_exists):
        return "NOT_APPLICABLE"
    if "SAME" in str(diff_str) or "0 (already TO)" in str(diff_str) or "0 (analytical" in str(diff_str) or "0 (explicit" in str(diff_str):
        return "SAME"
    if "VERDICT CHANGE" in str(diff_str) or "CHANGED" in str(diff_str) or "strengthens from 5/6" in str(diff_str):
        return "CHANGED"
    return "SAME"


def main():
    ap = argparse.ArgumentParser(description="Build extended 121-row ledger and 155-row post-Part-2 audit CSV.")
    ap.add_argument("--out-ledger-dir", default=LEDGER_DIR)
    ap.add_argument("--out-audit-dir", default=AUDIT_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_ledger_dir, exist_ok=True)
    os.makedirs(args.out_audit_dir, exist_ok=True)

    df_l = pd.read_csv(os.path.join(LEDGER_DIR, "numbers_for_paper.csv"), dtype=str, keep_default_na=False)
    df_p = pd.read_csv(os.path.join(AUDIT_DIR, "paper_numbers_by_variant.csv"), dtype=str, keep_default_na=False)
    assert len(df_l) == 121, len(df_l)
    assert len(df_p) == 155, len(df_p)

    live = load_live_to()
    ov = part2_overrides(live)
    p_map = {r["row_id"]: r for _, r in df_p.iterrows()}

    ext_rows = []
    for _, lr in df_l.iterrows():
        row = {k: _clean_str(lr[k]) for k in df_l.columns}
        rid = row["row_id"]
        pr = p_map.get(rid, {})
        vp = _clean_str(pr.get("variant_printed", "UNKNOWN"))
        v_to_audit = _clean_str(pr.get("value_to_if_exists", ""))
        diff_audit = _clean_str(pr.get("diff_to_minus_printed", ""))

        if vp.startswith("NONE"):
            val_t_s20 = row["value_20_subsets"]
            val_t_g18 = row["value_18_groups"]
            val_t = f"s20: {val_t_s20} | g18: {val_t_g18} (cohort metadata, invariant to MinMax)"
            t_src = row["source_file"]
            t_com = row["commit"]
            val_to_s20 = val_t_s20
            val_to_g18 = val_t_g18
            val_to = val_t
            to_src = "N/A (cohort/provenance metadata, no MinMax step)"
            to_com = "NONE"
            ver_t = row["verdict_today"]
            ver_to = row["verdict_today"]
            sc_tto = "NOT_APPLICABLE"
        elif vp == "TO" or vp.startswith("TO ("):
            val_to_s20 = row["value_20_subsets"]
            val_to_g18 = row["value_18_groups"]
            val_to = f"s20: {val_to_s20} | g18: {val_to_g18}"
            to_src = row["repro20_source_file_and_col"] if "NOT" not in row["repro20_source_file_and_col"] else row["source_file"]
            to_com = row["repro20_commit"] if row["repro20_commit"] not in ("", "N/A", "NONE") else row["commit"]
            if "T" in row["value_today"] or "transductive" in v_to_audit.lower():
                val_t_s20 = "See source_code_proof (T sensitivity stored)"
            else:
                val_t_s20 = "Not primary (TO-only experiment)"
            val_t_g18 = "Not primary (TO-only g18)"
            val_t = _clean_str(pr.get("source_code_proof", "TO-primary"))[:140]
            t_src = "N/A (TO-primary experiment)"
            t_com = "NONE"
            ver_t = row["verdict_today"] if row["verdict_today"] else "N/A"
            ver_to = f"s20: {row['verdict_20_repro']} | g18: {row['verdict_18_groups']}"
            sc_tto = "SAME"
        else:
            v20 = row["value_20_subsets"]
            val_t_s20 = row["value_today"] if ("train_only" in v20 or "TO" in v20) else v20
            val_t_g18 = row["value_18_groups"] if vp == "BOTH" else row["value_today"]
            val_t = f"s20: {val_t_s20} | today: {row['value_today']}"
            t_src = row["source_file"]
            t_com = row["commit"]
            ver_t = row["verdict_today"]

            val_to_s20 = ov.get(rid, {}).get("value_TO_s20", v_to_audit if v_to_audit not in ("NONE", "") else "NO_TO_RUN (Tier C)")
            val_to_g18 = ov.get(rid, {}).get("value_TO_g18", row["value_18_groups"] if row["value_18_groups"] not in ("NOT RUN", "NOT APPLICABLE") else "N/A")
            if rid in ("T2-largeq", "LD-fresh7"):
                val_to_s20 = f"NOT_RUN (Tier C high-cost engineered-label sweep: {rid})"
            val_to = f"s20: {val_to_s20} | g18: {val_to_g18}"
            to_src = ov.get(rid, {}).get("to_source_file_and_col", row["new_source_file_and_col"] if "NOT" not in row["new_source_file_and_col"] else _clean_str(pr.get("source_code_proof", "")))
            to_com = ov.get(rid, {}).get("to_commit", row["new_commit"] if row["new_commit"] not in ("", "NOT_RUN", "N/A") else "NONE")
            ver_t = ov.get(rid, {}).get("verdict_T", ver_t)
            ver_to = ov.get(rid, {}).get("verdict_TO", f"s20/g18: {row['verdict_18_groups']}")
            sc_tto = infer_t_vs_to_status(rid, vp, row["verdict_today"], v_to_audit, diff_audit, ov)
            if rid in ("T2-largeq", "LD-fresh7"):
                ver_to = "NOT_RUN (Tier C)"
                to_src = "NOT_RUN (Tier C high-cost sweep)"
                to_com = "NONE"
                sc_tto = "NO_TO_RUN (Tier C)"

        row["variant_printed_today"] = vp
        row["value_T"] = val_t or "N/A"
        row["value_T_s20"] = val_t_s20 or "N/A"
        row["value_T_g18"] = val_t_g18 or "N/A"
        row["t_source_file_and_col"] = t_src or "NONE"
        row["t_commit"] = t_com or "NONE"
        row["value_TO"] = val_to or "N/A"
        row["value_TO_s20"] = val_to_s20 or "N/A"
        row["value_TO_g18"] = val_to_g18 or "N/A"
        row["to_source_file_and_col"] = to_src or "NONE"
        row["to_commit"] = to_com or "NONE"
        row["verdict_T"] = ver_t or "N/A"
        row["verdict_TO"] = ver_to or "N/A"
        row["same_or_changed_T_vs_TO"] = sc_tto or "SAME"
        ext_rows.append(row)

    df_ext = pd.DataFrame(ext_rows)
    assert len(df_ext) == 121
    req_cols = [
        "row_id", "tier_group", "where_printed", "value_today", "source_file", "commit",
        "variant_printed_today", "value_T", "value_T_s20", "value_T_g18", "t_source_file_and_col", "t_commit",
        "value_TO", "value_TO_s20", "value_TO_g18", "to_source_file_and_col", "to_commit",
        "verdict_T", "verdict_TO", "same_or_changed_T_vs_TO",
    ]
    for col in req_cols:
        blanks = (df_ext[col].isna() | (df_ext[col].astype(str).str.strip() == "")).sum()
        assert blanks == 0, f"Blank cells in extended ledger column {col}: {blanks}"

    out_csv = os.path.join(args.out_ledger_dir, "numbers_for_paper_extended.csv")
    df_ext.to_csv(out_csv, index=False)

    p2_rows = []
    for _, pr in df_p.iterrows():
        r = {k: _clean_str(pr[k]) for k in df_p.columns}
        rid = r["row_id"]
        vp = r["variant_printed"]
        if rid in ov:
            if "value_TO" in ov[rid]:
                r["value_to_if_exists"] = ov[rid]["value_TO"]
            elif "value_TO_s20" in ov[rid]:
                r["value_to_if_exists"] = ov[rid]["value_TO_s20"]
            r["diff_to_minus_printed"] = ov[rid].get("same_or_changed_T_vs_TO", r["diff_to_minus_printed"])
            r["to_source_file_and_col"] = ov[rid].get("to_source_file_and_col", r["source_code_proof"])
            r["to_commit"] = ov[rid].get("to_commit", "HEAD")
            r["verdict_T"] = ov[rid].get("verdict_T", "N/A")
            r["verdict_TO"] = ov[rid].get("verdict_TO", "N/A")
            r["same_or_changed"] = ov[rid].get("same_or_changed_T_vs_TO", "SAME")
        else:
            m = df_ext[df_ext["row_id"] == rid]
            if len(m) == 1:
                mr = m.iloc[0]
                if r["value_to_if_exists"] in ("NONE", ""):
                    r["value_to_if_exists"] = mr["value_TO"]
                r["to_source_file_and_col"] = mr["to_source_file_and_col"]
                r["to_commit"] = mr["to_commit"]
                r["verdict_T"] = mr["verdict_T"]
                r["verdict_TO"] = mr["verdict_TO"]
                r["same_or_changed"] = mr["same_or_changed_T_vs_TO"]
            else:
                r["to_source_file_and_col"] = r["source_code_proof"]
                r["to_commit"] = "HEAD"
                r["verdict_T"] = "see value_printed"
                r["verdict_TO"] = r["value_to_if_exists"] if r["value_to_if_exists"] != "NONE" else "NOT_RUN (Tier C)"
                r["same_or_changed"] = infer_t_vs_to_status(rid, vp, "", r["value_to_if_exists"], r["diff_to_minus_printed"], ov)
                if rid == "EXT-006":
                    r["value_to_if_exists"] = "bsp_r2 TO exists on s20 & g18; bsp_b1 TO exists on s20 (GAP-1) & g18; only 10 other maps (GAP-5a) have no TO run"
                    r["verdict_TO"] = "bsp_r2 ahead on s20 & g18; bsp_b1 no lead on s20 (GAP-1) & g18; remaining 10 maps not run (Tier C GAP-5a)"
                    r["to_source_file_and_col"] = "results/2026-11_favourable_regime_b1_train_only/contrasts.csv + favourable_regime_train_only/contrasts.csv + disjoint_pool/s20_stage_contrasts.csv"
                    r["to_commit"] = folder_commit("2026-11_favourable_regime_b1_train_only")
                    r["same_or_changed"] = "PARTIAL_TO (bsp_r2/bsp_b1 TO on s20 & g18; 10 remaining maps Tier C)"
                elif rid == "EXT-007":
                    r["same_or_changed"] = "PARTIAL_TO (bsp_r2 widegrid TO on s20 & g18; 4 other maps Tier C)"
        p2_rows.append(r)

    df_p2 = pd.DataFrame(p2_rows)
    assert len(df_p2) == 155
    p2_csv = os.path.join(args.out_audit_dir, "paper_numbers_by_variant_post_part2.csv")
    df_p2.to_csv(p2_csv, index=False)

    lines = [
        "# Extended Paper Numbers Ledger (T vs TO Side-by-Side on Both Designs)",
        "",
        f"Rows: **{len(df_ext)}** (exact 121 `row_id`s preserved) + **{len(df_p2) - len(df_ext)}** `EXT-*` rows in `paper_numbers_by_variant_post_part2.csv` (`{len(df_p2)}` total).",
        "",
        "## Summary of `same_or_changed_T_vs_TO` (121 Ledger Rows)",
        "",
    ]
    for k, cnt in df_ext["same_or_changed_T_vs_TO"].value_counts().items():
        lines.append(f"- `{k}`: **{cnt}**")
    lines.extend([
        "",
        "## Summary of `same_or_changed` (`paper_numbers_by_variant_post_part2.csv`, 155 Rows)",
        "",
    ])
    for k, cnt in df_p2["same_or_changed"].value_counts().items():
        lines.append(f"- `{k}`: **{cnt}**")
    lines.extend([
        "",
        "## Per-Row T vs TO Ledger Table (All 121 Rows)",
        "",
        "| row_id | tier_group | variant_printed_today | verdict_T | verdict_TO | same_or_changed_T_vs_TO | to_commit |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for _, r in df_ext.iterrows():
        lines.append(
            f"| `{r['row_id']}` | {r['tier_group']} | {r['variant_printed_today']} | {r['verdict_T'][:70]} | {r['verdict_TO'][:70]} | **{r['same_or_changed_T_vs_TO']}** | `{r['to_commit']}` |"
        )
    md_txt = "\n".join(lines) + "\n"
    check_clean_text(md_txt, "NUMBERS_FOR_PAPER_extended.md")
    open(os.path.join(args.out_ledger_dir, "NUMBERS_FOR_PAPER_extended.md"), "w", encoding="utf-8").write(md_txt)
    print("Wrote extended ledger:", out_csv, df_ext.shape)
    print("Wrote post-Part-2 audit:", p2_csv, df_p2.shape)


if __name__ == "__main__":
    main()
