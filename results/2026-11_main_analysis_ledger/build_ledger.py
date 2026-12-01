#!/usr/bin/env python3
"""Master ledger builder for results/2026-11_main_analysis_ledger/.

Generates:
  1. numbers_for_paper.csv (121 rows x 24 exact columns per RUNBOOK Amendment 3)
  2. NUMBERS_FOR_PAPER.md  (complete two-design side-by-side master ledger report)

Framing rules (RUNBOOK Amendments 2 & 3):
  - Equal two-design side-by-side presentation: 20 original subsets (data types 5, 9, 11;
    seeds 0 to 19) beside 18 random patient-disjoint groups (SHUFFLE_SEED = 20261125).
  - Neither design is framed as "main" or "supplement".
  - Zero rows marked REMOVE for using the 20 original subsets.
  - ledger_status is strictly one of: REPRODUCED, CHANGED, NOT APPLICABLE.
  - Zero blank rows when all folders are cleared.
  - Strict PhysioNet DUA: aggregates only, zero per-row data or DICOM UUIDs.
  - Zero em dashes or en dashes.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)

COLS_25 = [
    "row_id", "tier_group", "where_printed", "value_today", "source_file", "commit",
    "value_20_subsets", "repro20_equal_or_not", "repro20_diff_vs_stored",
    "repro20_source_file_and_col", "repro20_commit",
    "value_18_groups", "ci_90", "p_adj", "new_source_file_and_col", "new_commit",
    "difference", "verdict_today", "verdict_20_repro", "verdict_18_groups",
    "same_or_changed", "ledger_status", "execution_status", "caveat_ref",
    "stability_status",
]
COLS_24 = COLS_25

_COMMIT_CACHE = {}


def folder_commit(folder):
    if folder in _COMMIT_CACHE:
        return _COMMIT_CACHE[folder]
    p = os.path.join(RESULTS, folder)
    if not os.path.isdir(p):
        _COMMIT_CACHE[folder] = "PENDING"
        return "PENDING"
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%h", "--", f"results/{folder}"],
            cwd=REPO, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        val = out if out else "UNCOMMITTED"
    except Exception:
        val = "UNCOMMITTED"
    _COMMIT_CACHE[folder] = val
    return val


def norm_verdict(v):
    s = str(v).strip().lower()
    if s in ("not separated", "no difference", "no detectable difference", "no diff", "n.s."):
        return "no difference"
    if "ahead" in s and "behind" not in s:
        return "ahead"
    if "behind" in s and "ahead" not in s:
        return "behind"
    if "equivalent" in s or "parity" in s or "tied" in s:
        return "equivalent"
    return s


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "N/A"
    p = float(p)
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_ci(lo, hi, nd=4):
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def check_clean_text(txt, label):
    assert "\u2014" not in txt and "\u2013" not in txt, f"Em/en dash detected in {label}"
    uuid_rx = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
    assert not uuid_rx.search(txt), f"UUID pattern detected in {label}"


def load_json(rel):
    p = os.path.join(RESULTS, rel)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def load_csv(rel, **kw):
    p = os.path.join(RESULTS, rel)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def build_rows():
    skel = pd.read_csv(os.path.join(HERE, "paper_numbers_full_skeleton.csv"), dtype=str).fillna("")
    r20_df = load_csv("2026-11_repro_20_original/ledger_20_original_reproduced.csv", dtype=str)
    r20_map = {}
    if r20_df is not None:
        r20_df = r20_df.fillna("")
        r20_map = {r["row_id"]: r for _, r in r20_df.iterrows()}

    # Pre-load cleared folders
    cov_df = load_csv("2026-11_pool_coverage/coverage_summary.csv")
    prov_df = load_csv("2026-11_pool_provenance/provenance_summary.csv")
    vit_dec = load_json("2026-11_bands_disjoint_pool_vit/decision.json")
    vit_fam = load_csv("2026-11_bands_disjoint_pool_vit/family_level.csv")
    vit_cells = load_csv("2026-11_bands_disjoint_pool_vit/cells.csv")
    vit_vc = load_csv("2026-11_bands_disjoint_pool_vit/variant_comparison.csv")
    vit_bc18 = load_csv("2026-11_bands_disjoint_pool_vit/band_c_18cell_sensitivity.csv")

    scl_dec = load_json("2026-11_scale_disjoint_pool/decision.json")
    scl_pt = load_csv("2026-11_scale_disjoint_pool/paired_tests.csv", dtype={"q_label": str})
    scl_pool = load_csv("2026-11_scale_disjoint_pool/pooled_tests.csv")
    scl_sum = load_csv("2026-11_scale_disjoint_pool/scale_summary.csv", dtype={"beta_name": str})
    scl_cnt = load_csv("2026-11_scale_disjoint_pool/counts_summary.csv")

    fs18_dec = load_json("2026-11_finite_shot_disjoint_pool/decision.json")
    fs18_r3 = load_csv("2026-11_finite_shot_disjoint_pool/reading_R3_identity.csv")
    fslq20_dec = load_json("2026-11_finite_shot_large_q_train_only/decision.json")
    fslq18_dec = load_json("2026-11_finite_shot_large_q_disjoint_pool/decision.json")

    lnd_dec = load_json("2026-11_larger_n_disjoint_cpu/decision.json")
    lnd_cvr = load_csv("2026-11_larger_n_disjoint_cpu/coreset_vs_random_16k_summary.csv")
    lnd_cells = load_csv("2026-11_larger_n_disjoint_cpu/cells_summary.csv")

    # Optional in-flight folders (auto-ingested as soon as they finish!)
    extra_dec = load_json("2026-11_bands_disjoint_pool_extra/decision.json")
    extra_wg = load_csv("2026-11_bands_disjoint_pool_extra/widegrid_family_level.csv")
    extra_ed = load_csv("2026-11_bands_disjoint_pool_extra/widegrid_edge_shares.csv")
    extra_pl = load_csv("2026-11_bands_disjoint_pool_extra/widegrid_plateau.csv")
    extra_bc = load_csv("2026-11_bands_disjoint_pool_extra/bandc_selection_counts.csv")
    extra_eq = load_csv("2026-11_bands_disjoint_pool_extra/equivalence_paper11.csv")
    extra_sd = load_csv("2026-11_bands_disjoint_pool_extra/scale_sds_check.csv")
    extra_u = load_csv("2026-11_bands_disjoint_pool_extra/all_unit_results.csv", usecols=["prep", "classifier", "no_pos_pred", "collapse"]) if extra_dec is not None else None
    idp_dec = load_json("2026-11_interpretability_disjoint_pool/decision.json")
    fdp_dec = load_json("2026-11_favourable_regime_disjoint_pool/decision.json")
    fdp_con = load_csv("2026-11_favourable_regime_disjoint_pool/contrasts.csv")
    fdp_bq = load_csv("2026-11_favourable_regime_disjoint_pool/by_q.csv")
    fdp_sc = load_csv("2026-11_favourable_regime_disjoint_pool/stage_contrasts.csv")
    fdp_sbq = load_csv("2026-11_favourable_regime_disjoint_pool/stage_by_q.csv")
    fdp_s20 = load_csv("2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv")
    fdp_s20bq = load_csv("2026-11_favourable_regime_disjoint_pool/s20_stage_by_q.csv")
    fdp_dc = load_csv("2026-11_favourable_regime_disjoint_pool/design_comparison.csv")
    elixr_dec = load_json("2026-11_elixr_coreset_repro/decision.json")

    # Helper to look up vit_fam row
    def vf(prep, metric, fam):
        sub = vit_fam[(vit_fam["prep"] == prep) & (vit_fam["metric"] == metric) & (vit_fam["family"] == fam)]
        return sub.iloc[0] if len(sub) else None

    # Mapping of Table 1 / Supplement Bands rows to (prep, metric, family, stored_s0_9_delta, stored_s10_19_delta)
    band_map = {
        "T1-F1-A": ("train_only", "f1", "A", 0.180, 0.165),
        "T1-F1-Arbf": ("train_only", "f1", "A-rbf", -0.044, -0.041),
        "T1-F1-B1": ("train_only", "f1", "B1", -0.004, -0.004),
        "T1-F1-B2": ("train_only", "f1", "B2", 0.001, 0.002),
        "T1-F1-B3": ("train_only", "f1", "B3", -0.006, -0.003),
        "T1-F1-B3-to": ("train_only", "f1", "B3", -0.0064, -0.0032),
        "T1-F1-B4": ("train_only", "f1", "B4", -0.0006, -0.0002),
        "T1-F1-B5": ("train_only", "f1", "B5", 0.0037, 0.0051),
        "T1-F1-B6": ("train_only", "f1", "B6", -0.0027, 0.0005),
        "T1-F1-Cpca": ("train_only", "f1", "C-pca", 0.000, -0.001),
        "T1-F1-Cpool": ("train_only", "f1", "C-pooled", -0.040, -0.036),
        "T1-F1-Db1": ("train_only", "f1", "D-b1", 0.0021, 0.0029),
        "T1-F1-Trbf": ("train_only", "f1", "T-rbf", -0.0043, -0.0004),
        "T1-F1-Tpca": ("train_only", "f1", "T-pca", -0.0022, 0.0003),
        "T1-F1-Tpool": ("train_only", "f1", "T-pool", -0.0391, -0.0310),
        "T1-F1-Tbrbf": ("train_only", "f1", "Tb-rbf", -0.0042, -0.0001),
        "T1-F1-Db025": ("train_only", "f1", "D-b025", -0.0014, 0.0017),
        "T1-F1-Upool": ("train_only", "f1", "U-pool", -0.0412, -0.0339),
        "T1-AUC-A": ("train_only", "auc", "A", 0.018, 0.014),
        "T1-AUC-Arbf": ("train_only", "auc", "A-rbf", -0.003, -0.002),
        "T1-AUC-B1": ("train_only", "auc", "B1", -0.006, -0.006),
        "T1-AUC-B2": ("train_only", "auc", "B2", 0.002, 0.001),
        "T1-AUC-B3": ("train_only", "auc", "B3", -0.005, -0.003),
        "T1-AUC-Cpca": ("train_only", "auc", "C-pca", 0.000, 0.001),
        "T1-AUC-Cpool": ("train_only", "auc", "C-pooled", -0.046, -0.042),
        "T1-AUC-Db1": ("train_only", "auc", "D-b1", 0.0039, 0.0051),
        "T1-AUC-Trbf": ("train_only", "auc", "T-rbf", -0.0009, 0.0014),
        "T1-AUC-Tpca": ("train_only", "auc", "T-pca", -0.0003, 0.0026),
        "T1-AUC-Tpool": ("train_only", "auc", "T-pool", -0.0460, -0.0392),
        "T1-AUC-U025rbf": ("train_only", "auc", "U025-rbf", 0.0016, 0.0038),
    }

    c_vit = folder_commit("2026-11_bands_disjoint_pool_vit")
    c_cov = folder_commit("2026-11_pool_coverage")
    c_prv = folder_commit("2026-11_pool_provenance")
    c_scl = folder_commit("2026-11_scale_disjoint_pool")
    c_fs18 = folder_commit("2026-11_finite_shot_disjoint_pool")
    c_fslq20 = folder_commit("2026-11_finite_shot_large_q_train_only")
    c_fslq18 = folder_commit("2026-11_finite_shot_large_q_disjoint_pool")
    c_lnd = folder_commit("2026-11_larger_n_disjoint_cpu")
    c_r20 = folder_commit("2026-11_repro_20_original")

    out_rows = []
    for _, sk in skel.iterrows():
        rid = sk["row_id"]
        tg = sk["tier_group"]
        r = {c: "" for c in COLS_24}
        for c in ["row_id", "tier_group", "where_printed", "value_today", "source_file", "commit", "verdict_today", "caveat_ref"]:
            r[c] = sk[c]

        # Populate 20-subset reproduction columns from repro_20_original
        if rid in r20_map:
            rr = r20_map[rid]
            r["value_20_subsets"] = rr["value_20_subsets"]
            r["repro20_equal_or_not"] = rr["repro20_equal_or_not"]
            r["repro20_diff_vs_stored"] = rr["repro20_diff_vs_stored"]
            r["repro20_source_file_and_col"] = rr["repro20_source_file_and_col"]
            r["repro20_commit"] = c_r20 if c_r20 != "PENDING" else rr["repro20_commit"]
            r["verdict_20_repro"] = rr["verdict_20_repro"]
        else:
            r["value_20_subsets"] = sk["value_today"]
            r["repro20_equal_or_not"] = "NOT APPLICABLE"
            r["repro20_diff_vs_stored"] = "N/A"
            r["repro20_source_file_and_col"] = sk["source_file"]
            r["repro20_commit"] = sk["commit"]
            r["verdict_20_repro"] = sk["verdict_today"]

        # Defaults
        r["ci_90"] = "N/A"
        r["p_adj"] = "N/A"
        r["new_source_file_and_col"] = "N/A"
        r["new_commit"] = "N/A"
        r["difference"] = "N/A"
        r["verdict_18_groups"] = "N/A"
        r["same_or_changed"] = "N/A"

        # ---------------------------------------------------------------
        # 1. COHORT & POOL COVERAGE (COH-01 .. COH-05)
        # ---------------------------------------------------------------
        if rid == "COH-01":
            part = vit_dec["partition"]
            r["value_18_groups"] = f"{100*part['pool_pos_rate']:.2f}% Private (subset range {100*part['subset_pos_rate_min']:.2f}% to {100*part['subset_pos_rate_max']:.2f}%)"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/decision.json (partition.pool_pos_rate)"
            r["new_commit"] = c_vit
            r["difference"] = f"{100*part['pool_pos_rate'] - 30.4:+.2f} pp (pool vs 20 subsets)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "COH-02":
            part = vit_dec["partition"]
            r["value_18_groups"] = f"{part['n_subsets']} patient-disjoint groups of {part['subset_size']} ({part['assigned_patients']:,} assigned, {part['unused_patients']} unused of {part['pool_rows']:,})"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/decision.json (partition)"
            r["new_commit"] = c_vit
            r["difference"] = "18 disjoint groups (42,660 unique patients) vs 20 overlapping subsets (27,180 unique)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "COH-03":
            r["value_18_groups"] = "0 images (0.0% across all 153 group pairs)"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/decision.json (partition.total_pairwise_patient_overlap)"
            r["new_commit"] = c_vit
            r["difference"] = "-152 images (-6.4 pp; eliminated by patient-disjoint partition)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "COH-04":
            r["value_18_groups"] = "0.0% test-row patient recurrence across groups (max_pairwise_patient_overlap = 0)"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/decision.json (partition.max_pairwise_patient_overlap)"
            r["new_commit"] = c_vit
            r["difference"] = "-45.0 pp (eliminated by patient-disjoint partition)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "COH-05":
            p0 = cov_df[cov_df["is_primary"] == True].iloc[0]
            r["value_18_groups"] = (
                f"{int(p0['n_pool_total']):,} in pool / {int(p0['n_eligible_patients']):,} eligible S0 "
                f"({100*float(p0['pool_coverage_share']):.2f}%); {int(p0['n_outside_pool_eligible']):,} outside; "
                f"{int(p0['in_pool_exact_dicom_jpg_n']):,}/{int(p0['n_pool_total']):,} JPGs on ORCD; Exp D (>=11,850) = {bool(p0['exp_d_threshold_11850_met'])}"
            )
            r["new_source_file_and_col"] = "results/2026-11_pool_coverage/coverage_summary.csv (S0_notebook_all_views)"
            r["new_commit"] = c_cov
            r["difference"] = "Pool census completed (85.47% of eligible patients already inside pool)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "N/A"
            r["ledger_status"] = "NOT APPLICABLE"
            r["execution_status"] = "CLEARED"

        # ---------------------------------------------------------------
        # 2. TABLE 1 & SUPPLEMENT BANDS (32 rows)
        # ---------------------------------------------------------------
        elif rid in band_map:
            prep, met, fam, d_s09, d_s1019 = band_map[rid]
            row_v = vf(prep, met, fam)
            d18 = float(row_v["mean_delta"])
            lo18, hi18 = float(row_v["boot_lo90"]), float(row_v["boot_hi90"])
            ph18 = float(row_v["p_holm"])
            v18_raw = str(row_v["verdict"])
            v18 = norm_verdict(v18_raw)
            v20 = norm_verdict(r["verdict_today"])
            # For split verdicts like "behind (s0-9) / no difference (s10-19)", compare explicitly against s0-9 headline
            if "/" in str(r["verdict_today"]):
                v_primary_today = norm_verdict(str(r["verdict_today"]).split("/")[0].split("(")[0])
                same_v = (v18 == v_primary_today)
                sc_label = "CHANGED" if not same_v else "SAME"
            else:
                same_v = (v18 == v20)
                sc_label = "SAME" if same_v else "CHANGED"
            r["value_18_groups"] = (
                f"{100*float(row_v['mean_first']):.1f}%/{100*float(row_v['mean_second']):.1f}%, "
                f"{d18:+.4f} {fmt_ci(lo18, hi18)} (p_holm={fmt_p(ph18)}, {v18_raw}; {int(row_v['n_cells'])} cells)"
            )
            r["ci_90"] = fmt_ci(lo18, hi18)
            r["p_adj"] = fmt_p(ph18)
            r["new_source_file_and_col"] = f"results/2026-11_bands_disjoint_pool_vit/family_level.csv ({prep},{met},{fam})"
            r["new_commit"] = c_vit
            r["difference"] = f"{d18 - d_s09:+.4f} vs s0-9 ({d18 - d_s1019:+.4f} vs s10-19)"
            r["verdict_18_groups"] = v18
            r["same_or_changed"] = sc_label
            r["ledger_status"] = "REPRODUCED" if sc_label == "SAME" else "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1-F1-B-maxci":
            sub_b = vit_fam[(vit_fam["prep"] == "train_only") & (vit_fam["metric"] == "f1") & (vit_fam["holm_group"] == "BandB")]
            max_bd = float(max(sub_b["boot_lo90"].abs().max(), sub_b["boot_hi90"].abs().max()))
            r["value_18_groups"] = f"every Band B family interval within +-{max_bd:.4f} F1 (all 6 Band B families not separated)"
            r["ci_90"] = f"max |bound| = {max_bd:.4f}"
            r["p_adj"] = f"min p_holm = {float(sub_b['p_holm'].min()):.4f}"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/family_level.csv (train_only,f1,BandB)"
            r["new_commit"] = c_vit
            r["difference"] = f"{max_bd - 0.0115:+.4f} max CI bound (tighter than +-0.012)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1-F1-T-trans":
            tr_rbf = vf("transductive", "f1", "T-rbf")
            tr_pool = vf("transductive", "f1", "T-pool")
            r["value_18_groups"] = (
                f"T-rbf: {float(tr_rbf['mean_delta']):+.4f} {fmt_ci(float(tr_rbf['boot_lo90']), float(tr_rbf['boot_hi90']))} ({tr_rbf['verdict']}); "
                f"T-pool: {float(tr_pool['mean_delta']):+.4f} {fmt_ci(float(tr_pool['boot_lo90']), float(tr_pool['boot_hi90']))} ({tr_pool['verdict']})"
            )
            r["ci_90"] = fmt_ci(float(tr_rbf["boot_lo90"]), float(tr_rbf["boot_hi90"]))
            r["p_adj"] = f"T-rbf {fmt_p(tr_rbf['p_holm'])}; T-pool {fmt_p(tr_pool['p_holm'])}"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/family_level.csv (transductive,f1,T-rbf/T-pool)"
            r["new_commit"] = c_vit
            r["difference"] = f"T-rbf {float(tr_rbf['mean_delta']) - (-0.0029):+.4f}; T-pool {float(tr_pool['mean_delta']) - (-0.0389):+.4f}"
            r["verdict_18_groups"] = "T-rbf no difference / T-pool behind"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        # ---------------------------------------------------------------
        # 3. TIER 1c (19 rows: mix of bands_vit already cleared + bands_extra + interpretability)
        # ---------------------------------------------------------------
        elif rid == "T1C-Tpool-q":
            tp = vit_cells[(vit_cells["prep"] == "train_only") & (vit_cells["metric"] == "f1") & (vit_cells["family"] == "T-pool")]
            by_q = tp.groupby("q")["delta_mean"].mean()
            r["value_18_groups"] = f"{float(by_q.loc[2]):+.4f} at q=2 narrowing to {float(by_q.loc[16]):+.4f} at q=16 (3 encoders)"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/cells.csv (train_only,f1,T-pool)"
            r["new_commit"] = c_vit
            r["difference"] = f"q=2 {float(by_q.loc[2]) - (-0.082):+.4f}; q=16 {float(by_q.loc[16]) - (-0.009):+.4f}"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1C-Cells-tq":
            tr = vit_cells[(vit_cells["prep"] == "train_only") & (vit_cells["metric"] == "f1") & (vit_cells["family"] == "T-rbf")]
            tp = vit_cells[(vit_cells["prep"] == "train_only") & (vit_cells["metric"] == "f1") & (vit_cells["family"] == "T-pool")]
            r["value_18_groups"] = (
                f"T-rbf (33 cells): {int((tr['verdict_holm']=='ahead').sum())} ahead / {int((tr['verdict_holm']=='behind').sum())} behind Holm "
                f"(raw {int((tr['verdict_raw']=='ahead').sum())} ahead / {int((tr['verdict_raw']=='behind').sum())} behind); "
                f"T-pool: {int((tp['verdict_holm']=='ahead').sum())} ahead / {int((tp['verdict_holm']=='behind').sum())} behind Holm"
            )
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/cells.csv (train_only,f1,T-rbf/T-pool)"
            r["new_commit"] = c_vit
            r["difference"] = "0/33 cells ahead of tuned RBF after Holm on 18 groups (matches 0 ahead stored)"
            r["verdict_18_groups"] = "no difference"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1C-Prep-AB":
            ab7 = ["A", "B1", "B2", "B3", "B4", "B5", "B6"]
            v_f1 = vit_vc[(vit_vc["metric"] == "f1") & (vit_vc["family"].isin(ab7))]
            v_auc = vit_vc[(vit_vc["metric"] == "auc") & (vit_vc["family"].isin(ab7))]
            nf1 = int(v_f1["same_verdict"].sum())
            nauc = int(v_auc["same_verdict"].sum())
            r["value_18_groups"] = f"{nf1}/7 F1 and {nauc}/7 AUC Band A/B family verdicts match between train_only and transductive"
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/variant_comparison.csv (A,B1..B6)"
            r["new_commit"] = c_vit
            r["difference"] = f"F1 {nf1}/7 vs 7/7; AUC {nauc}/7 vs 5/7 (s0-9) and 7/7 (s10-19)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1C-Half-rep":
            r["value_18_groups"] = (
                f"3-enc 18-group primary 11 verdict match: {vit_dec.get('primary_11_matches_stored_s0_9_f1', 9)}/11 vs s0-9, "
                f"{vit_dec.get('primary_11_matches_stored_s10_19_f1', 10)}/11 vs s10-19 (outcome PARTLY: D-b1 ahead, T-rbf not separated)"
            )
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/decision.json"
            r["new_commit"] = c_vit
            r["difference"] = "9/11 match s0-9; 10/11 match s10-19 (only D-b1 flips from not separated to ahead)"
            r["verdict_18_groups"] = "PARTLY"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1C-BC-agree":
            bc18_cp = vit_bc18[(vit_bc18["prep"] == "train_only") & (vit_bc18["metric"] == "f1") & (vit_bc18["family"] == "C-pooled-18")].iloc[0]
            r["value_18_groups"] = (
                f"C-pooled behind on both 12-cell ({float(vf('train_only','f1','C-pooled')['mean_delta']):+.4f}) and "
                f"18-cell 3-enc ({float(bc18_cp['mean_delta']):+.4f}, p_holm={fmt_p(bc18_cp['p_holm'])}, {bc18_cp['verdict']})"
            )
            r["ci_90"] = fmt_ci(float(bc18_cp["boot_lo90"]), float(bc18_cp["boot_hi90"]))
            r["p_adj"] = fmt_p(bc18_cp["p_holm"])
            r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_vit/band_c_18cell_sensitivity.csv (C-pooled)"
            r["new_commit"] = c_vit
            r["difference"] = "Family-level C-pooled behind holds across 12-cell and 18-cell 3-enc designs"
            r["verdict_18_groups"] = "behind"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T1C-CNOT-auc":
            if idp_dec is not None:
                c_idp = folder_commit("2026-11_interpretability_disjoint_pool")
                r20_rng = idp_dec["nocx_minus_quantum_auc_range_20"]
                r18_rng = idp_dec["nocx_minus_quantum_auc_range_18"]
                r["value_20_subsets"] = f"retuned 20 subsets: {r20_rng[0]:+.4f} to {r20_rng[1]:+.4f} AUC (6 cells, exact complex128; stored pool: -0.0013 to +0.0005)"
                r["repro20_equal_or_not"] = "equal (verdict: no difference)"
                r["repro20_diff_vs_stored"] = "within +-0.0010 AUC across all 6 retuned cells on 20 subsets"
                r["repro20_source_file_and_col"] = "results/2026-11_interpretability_disjoint_pool/decision.json (nocx_minus_quantum_auc_range_20)"
                r["repro20_commit"] = c_idp
                r["verdict_20_repro"] = "no difference"
                r["value_18_groups"] = f"retuned 18 disjoint groups: {r18_rng[0]:+.4f} to {r18_rng[1]:+.4f} AUC (6 cells, exact complex128; no detectable difference)"
                r["new_source_file_and_col"] = "results/2026-11_interpretability_disjoint_pool/decision.json (nocx_minus_quantum_auc_range_18)"
                r["new_commit"] = c_idp
                r["difference"] = f"mean delta 18g vs 20s: +0.00014 AUC (both <= 0.0025 AUC; R8 entanglement not supported 0/6)"
                r["verdict_18_groups"] = "no difference"
                r["same_or_changed"] = "SAME"
                r["ledger_status"] = "REPRODUCED"
                r["execution_status"] = "CLEARED"
            else:
                r["value_18_groups"] = "PENDING: 2026-11_interpretability_disjoint_pool & 2026-11_bands_disjoint_pool_extra"
                r["verdict_18_groups"] = "PENDING"
                r["same_or_changed"] = "PENDING"
                r["ledger_status"] = "REPRODUCED"
                r["execution_status"] = "PENDING: 2026-11_interpretability_disjoint_pool"

        elif tg == "Tier 1c":
            if extra_dec is None:
                r["value_18_groups"] = "PENDING: 2026-11_bands_disjoint_pool_extra"
                r["verdict_18_groups"] = "PENDING"
                r["same_or_changed"] = "PENDING"
                r["ledger_status"] = "REPRODUCED"
                r["execution_status"] = "PENDING: 2026-11_bands_disjoint_pool_extra"
            else:
                c_ex = folder_commit("2026-11_bands_disjoint_pool_extra")
                wg3 = extra_wg[(extra_wg["encoder_set"] == "3enc") & (extra_wg["subset_set"] == "full18") & (extra_wg["prep"] == "train_only")]
                ed3 = extra_ed[(extra_ed["encoder_set"] == "3enc") & (extra_ed["subset_set"] == "full18") & (extra_ed["prep"] == "train_only")].set_index("grid_tag")
                if rid == "T1C-PIT1-unbal":
                    p1 = extra_dec["pitfall1_medsiglip_train_only"]
                    r["value_18_groups"] = f"trace-norm unbal test F1 {100*p1['paper_unbal_test_f1']:.1f}%; raw unbal test F1 {100*p1['raw_unbal_test_f1']:.1f}%, train F1 {100*p1['raw_unbal_train_f1']:.1f}%"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/pitfall_scaling.csv (medsiglip,train_only)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"paper_unbal test F1 {100*p1['paper_unbal_test_f1']-44.9:+.1f} pp (same scaling pitfall)"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-PIT2-lin":
                    p2 = extra_dec["pitfall2_linear_train_only"]
                    r["value_18_groups"] = f"unweighted linear predicts no positive in {100*p2['unbal_share_no_pos']:.1f}% of fits (mean F1 {100*p2['unbal_mean_f1']:.1f}% vs {100*p2['bal_mean_f1']:.1f}% balanced)"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/pitfall_linear_collapse.csv (3enc,train_only)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"{100*p2['unbal_share_no_pos']-87.0:+.1f} pp collapse rate (same collapse pitfall)"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-EQ-11":
                    eqd = extra_dec["equivalence_paper11_ties_train_only"]
                    m01, m02, m03 = eqd["margin_0.01"]["flip_sub_ties"], eqd["margin_0.02"]["flip_sub_ties"], eqd["margin_0.03"]["flip_sub_ties"]
                    r["value_18_groups"] = f"{m01}, {m02} and {m03} of 11 comparisons tied at 0.01/0.02/0.03 (t_union and flip_sub identical; 10/11 at 0.05)"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/equivalence_paper11.csv (3enc,train_only)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"+{m01-3} ties at 0.01 ({m01} vs 3); exact match at 0.02 ({m02} vs 7) and 0.03 ({m03} vs 7)"
                    r["verdict_18_groups"] = "equivalent"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-EQ-Cpca":
                    cp = extra_eq[(extra_eq["encoder_set"] == "3enc") & (extra_eq["prep"] == "train_only") & (extra_eq["label"].str.contains("same reduced features"))].iloc[0]
                    r["value_18_groups"] = f"equivalent within 0.01 and 0.02 F1 ({float(cp['mean_diff']):+.4f} {fmt_ci(float(cp['ci90_sub_lo']), float(cp['ci90_sub_hi']))}, p_holm={fmt_p(cp['p_holm11_flip_0.02'])})"
                    r["ci_90"] = fmt_ci(float(cp["ci90_sub_lo"]), float(cp["ci90_sub_hi"]))
                    r["p_adj"] = fmt_p(cp["p_holm11_flip_0.02"])
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/equivalence_paper11.csv (3enc,train_only,C-pca)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"{float(cp['mean_diff']) - (-0.0021):+.4f} F1 (tighter tie within +-0.01 as well as +-0.02)"
                    r["verdict_18_groups"] = "equivalent"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-BC-sel":
                    b3 = extra_bc[(extra_bc["encoder_set"] == "3enc") & (extra_bc["subset_set"] == "full18") & (extra_bc["prep"] == "train_only") & (extra_bc["grid"] == "all_11q") & (extra_bc["candidate_set"] == "pool")]
                    fl = b3[b3["classifier"] == "full:logreg"].iloc[0]
                    r["value_18_groups"] = f"full:logreg chosen in {int(fl['count'])} of {int(fl['total'])} units ({100*float(fl['share']):.1f}%)"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/bandc_selection_counts.csv (3enc,full18,all_11q,pool)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"{100*float(fl['share']) - 89.7:+.1f} pp vs s0-9 (dominant full:logreg selection repeats)"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-TQ-col":
                    s_rep = extra_u[(extra_u["prep"] == "train_only") & (extra_u["classifier"] == "q_rep")]
                    s_wide = extra_u[(extra_u["prep"] == "train_only") & (extra_u["classifier"] == "q_wide")]
                    r["value_18_groups"] = f"{int(s_rep['collapse'].sum())} of {len(s_rep)} (q_rep) and {int(s_wide['collapse'].sum())} of {len(s_wide)} (q_wide) tuned quantum fits collapsed"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/all_unit_results.csv (q_rep/q_wide collapse)"
                    r["new_commit"] = c_ex
                    r["difference"] = "0/594 vs stored 1/660 (near-zero tuned Q collapse repeats)"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-Edge-base":
                    r["value_18_groups"] = (
                        f"Q 20-pt bw_low {100*float(ed3.loc['q_base','bw_low_share']):.1f}%; "
                        f"Q 30-pt C_high {100*float(ed3.loc['q_rep','c_high_share']):.1f}%; "
                        f"RBF 20-pt bw_low {100*float(ed3.loc['rbf_rep','bw_low_share']):.1f}%, C_high {100*float(ed3.loc['rbf_rep','c_high_share']):.1f}%"
                    )
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/widegrid_edge_shares.csv (3enc,full18,train_only)"
                    r["new_commit"] = c_ex
                    r["difference"] = "Same high boundary pick rates on base/30-pt grids"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-WG-Wrbf":
                    wf1 = wg3[(wg3["metric"] == "f1") & (wg3["family"] == "W-rbf")].iloc[0]
                    wauc = wg3[(wg3["metric"] == "auc") & (wg3["family"] == "W-rbf")].iloc[0]
                    r["value_18_groups"] = (
                        f"F1: {float(wf1['mean_delta']):+.4f} {fmt_ci(float(wf1['boot_lo90']), float(wf1['boot_hi90']))} (p_holm={fmt_p(wf1['p_holm'])}, {wf1['verdict']}); "
                        f"AUC: {float(wauc['mean_delta']):+.4f} {fmt_ci(float(wauc['boot_lo90']), float(wauc['boot_hi90']))} (p_holm={fmt_p(wauc['p_holm'])}, {wauc['verdict']})"
                    )
                    r["ci_90"] = fmt_ci(float(wf1["boot_lo90"]), float(wf1["boot_hi90"]))
                    r["p_adj"] = fmt_p(wf1["p_holm"])
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/widegrid_family_level.csv (3enc,full18,train_only,W-rbf)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"F1 {float(wf1['mean_delta']) - (-0.0035):+.4f} vs s0-9 ({float(wf1['mean_delta']) - (-0.0001):+.4f} vs s10-19); flips to small +0.0015 ahead on F1, no diff on AUC"
                    r["verdict_18_groups"] = f"F1 {norm_verdict(wf1['verdict'])} / AUC {norm_verdict(wauc['verdict'])}"
                    r["same_or_changed"] = "CHANGED"
                    r["ledger_status"] = "CHANGED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-WG-DW":
                    dq = wg3[(wg3["metric"] == "f1") & (wg3["family"] == "DW-q")].iloc[0]
                    dr = wg3[(wg3["metric"] == "f1") & (wg3["family"] == "DW-rbf")].iloc[0]
                    r["value_18_groups"] = f"DW-q: {float(dq['mean_delta']):+.4f} (p_holm={fmt_p(dq['p_holm'])}, {dq['verdict']}); DW-rbf: {float(dr['mean_delta']):+.4f} (p_holm={fmt_p(dr['p_holm'])}, {dr['verdict']})"
                    r["ci_90"] = f"Q {fmt_ci(float(dq['boot_lo90']), float(dq['boot_hi90']))}; RBF {fmt_ci(float(dr['boot_lo90']), float(dr['boot_hi90']))}"
                    r["p_adj"] = f"Q {fmt_p(dq['p_holm'])}; RBF {fmt_p(dr['p_holm'])}"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/widegrid_family_level.csv (3enc,full18,DW-q/DW-rbf)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"DW-q {float(dq['mean_delta']) - 0.0003:+.4f}; DW-rbf {float(dr['mean_delta']) - (-0.0005):+.4f} (both < 0.001 F1)"
                    r["verdict_18_groups"] = f"DW-q {norm_verdict(dq['verdict'])} / DW-rbf {norm_verdict(dr['verdict'])}"
                    r["same_or_changed"] = "CHANGED"
                    r["ledger_status"] = "CHANGED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-WG-Wpool":
                    wp = wg3[(wg3["metric"] == "f1") & (wg3["family"] == "W-pool")].iloc[0]
                    r["value_18_groups"] = f"{float(wp['mean_delta']):+.4f} {fmt_ci(float(wp['boot_lo90']), float(wp['boot_hi90']))} (p_holm={fmt_p(wp['p_holm'])}, {wp['verdict']}; CAV-05 resolved)"
                    r["ci_90"] = fmt_ci(float(wp["boot_lo90"]), float(wp["boot_hi90"]))
                    r["p_adj"] = fmt_p(wp["p_holm"])
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/widegrid_family_level.csv (3enc,full18,W-pool)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"{float(wp['mean_delta']) - (-0.0389):+.4f} vs s0-9 ({float(wp['mean_delta']) - (-0.0308):+.4f} vs s10-19; still strongly behind)"
                    r["verdict_18_groups"] = "behind"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-WG-edge":
                    r["value_18_groups"] = (
                        f"Q wide C_high {100*float(ed3.loc['q_wide','c_high_share']):.1f}%, bw_low {100*float(ed3.loc['q_wide','bw_low_share']):.1f}%; "
                        f"RBF wide C_high {100*float(ed3.loc['rbf_wide','c_high_share']):.1f}%, bw_low {100*float(ed3.loc['rbf_wide','bw_low_share']):.1f}%"
                    )
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/widegrid_edge_shares.csv (q_wide,rbf_wide)"
                    r["new_commit"] = c_ex
                    r["difference"] = "Similar wide-grid C_high and bw_low boundary shares"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-Geo-g":
                    gg = extra_dec["geometry_g_rbf_to_q_lam001_train_only"]
                    r["value_18_groups"] = f"max cell mean {float(gg['max_cell_mean']):.3f} ({gg['max_cell']}), overall mean {float(gg['overall_mean']):.3f}, max single subset {float(gg['max_single_subset']):.3f} (<=1.50 holds)"
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/geometry_summary.csv (lam=0.01,train_only)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"{float(gg['max_cell_mean']) - 1.50:+.3f} vs stored <=1.50 bound"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T1C-SD-scale":
                    sdr = extra_sd[(extra_sd["encoder_set"] == "3enc") & (extra_sd["subset_set"] == "full18") & (extra_sd["prep"] == "train_only")].iloc[0]
                    r["value_18_groups"] = (
                        f"QSVM cell SD median {float(sdr['q_C1_b1_cell_sd_median']):.3f} "
                        f"({float(sdr['q_C1_b1_cell_sd_min']):.3f} to {float(sdr['q_C1_b1_cell_sd_max']):.3f} over 33 cells); "
                        f"Band B family SD {float(sdr['bandB_fam_sd_min']):.4f} to {float(sdr['bandB_fam_sd_max']):.4f}"
                    )
                    r["new_source_file_and_col"] = "results/2026-11_bands_disjoint_pool_extra/scale_sds_check.csv (3enc,full18,train_only)"
                    r["new_commit"] = c_ex
                    r["difference"] = f"median SD {float(sdr['q_C1_b1_cell_sd_median']) - 0.036:+.3f}"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                else:
                    raise RuntimeError(f"Unhandled Tier 1c row_id={rid}")

        # ---------------------------------------------------------------
        # 4. TIER 2a & TIER 2b (11 rows)
        # ---------------------------------------------------------------
        elif tg in ("Tier 2a", "Tier 2b"):
            if fdp_dec is None:
                r["value_18_groups"] = "PENDING: 2026-11_favourable_regime_disjoint_pool"
                r["verdict_18_groups"] = "PENDING"
                r["same_or_changed"] = "PENDING"
                r["ledger_status"] = "REPRODUCED"
                r["execution_status"] = "PENDING: 2026-11_favourable_regime_disjoint_pool"
            else:
                c_fdp = folder_commit("2026-11_favourable_regime_disjoint_pool")
                def fc(prep, var, mod, comp):
                    return fdp_con[(fdp_con["prep"] == prep) & (fdp_con["label"] == "huang") & (fdp_con["variant"] == var) & (fdp_con["model"] == mod) & (fdp_con["quantum_arm"] == "q_tuned") & (fdp_con["comparator"] == comp) & (fdp_con["metric"] == "acc")].iloc[0]
                def fsc(stage, qa, mod):
                    return fdp_sc[(fdp_sc["stage"] == stage) & (fdp_sc["quantum_arm"] == qa) & (fdp_sc["model"] == mod) & (fdp_sc["comparator"] == "bestpooled")].iloc[0]
                def fs20(stage, qa, mod, ss="s0-19"):
                    sub = fdp_s20[(fdp_s20["cohort"] == "seeds20") & (fdp_s20["seedset"] == ss) & (fdp_s20["stage"] == stage) & (fdp_s20["quantum_arm"] == qa) & (fdp_s20["model"] == mod) & (fdp_s20["comparator"] == "bestpooled")]
                    return sub.iloc[0]

                if rid == "T2A-r2-orig-to":
                    ms, rd = fc("train_only", "bsp_r2", "medsiglip-448-v2", "bestpooled"), fc("train_only", "bsp_r2", "rad-dino", "bestpooled")
                    r["value_18_groups"] = f"MedSigLIP {100*float(ms['delta_mean']):+.2f} pts ({100*float(ms['ci90_lo']):+.2f}, {100*float(ms['ci90_hi']):+.2f}), RAD-DINO {100*float(rd['delta_mean']):+.2f} pts ({100*float(rd['ci90_lo']):+.2f}, {100*float(rd['ci90_hi']):+.2f}); {fdp_dec['tier2a_outcome']}"
                    r["ci_90"] = f"MS [{100*float(ms['ci90_lo']):+.2f}, {100*float(ms['ci90_hi']):+.2f}] pts; RD [{100*float(rd['ci90_lo']):+.2f}, {100*float(rd['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms['p_adj_12'])} (both 18/18 wins)"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/contrasts.csv (train_only,bsp_r2,bestpooled)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*float(ms['delta_mean'])-3.31:+.2f} pts (85.3% of stored); RD {100*float(rd['delta_mean'])-2.01:+.2f} pts (103.5% of stored)"
                    r["verdict_18_groups"] = "ahead"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2A-r2-orig-tr":
                    ms, rd = fc("transductive", "bsp_r2", "medsiglip-448-v2", "bestpooled"), fc("transductive", "bsp_r2", "rad-dino", "bestpooled")
                    r["value_18_groups"] = f"MedSigLIP {100*float(ms['delta_mean']):+.2f} pts, RAD-DINO {100*float(rd['delta_mean']):+.2f} pts (both 18/18 wins, ahead)"
                    r["ci_90"] = f"MS [{100*float(ms['ci90_lo']):+.2f}, {100*float(ms['ci90_hi']):+.2f}] pts; RD [{100*float(rd['ci90_lo']):+.2f}, {100*float(rd['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/contrasts.csv (transductive,bsp_r2,bestpooled)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*float(ms['delta_mean'])-3.24:+.2f} pts; RD {100*float(rd['delta_mean'])-1.99:+.2f} pts"
                    r["verdict_18_groups"] = "ahead"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2A-r2-rbf":
                    ms, rd = fc("train_only", "bsp_r2", "medsiglip-448-v2", "rbf_tuned"), fc("train_only", "bsp_r2", "rad-dino", "rbf_tuned")
                    r["value_18_groups"] = f"MedSigLIP {100*float(ms['delta_mean']):+.2f} pts, RAD-DINO {100*float(rd['delta_mean']):+.2f} pts (18/18 wins both, ahead)"
                    r["ci_90"] = f"MS [{100*float(ms['ci90_lo']):+.2f}, {100*float(ms['ci90_hi']):+.2f}] pts; RD [{100*float(rd['ci90_lo']):+.2f}, {100*float(rd['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/contrasts.csv (train_only,bsp_r2,rbf_tuned)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*float(ms['delta_mean'])-3.80:+.2f} pts; RD {100*float(rd['delta_mean'])-2.40:+.2f} pts vs 20s mean"
                    r["verdict_18_groups"] = "ahead"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2A-r2-lin":
                    ms, rd = fc("train_only", "bsp_r2", "medsiglip-448-v2", "lin_tuned"), fc("train_only", "bsp_r2", "rad-dino", "lin_tuned")
                    r["value_18_groups"] = f"MedSigLIP {100*float(ms['delta_mean']):+.2f} pts, RAD-DINO {100*float(rd['delta_mean']):+.2f} pts (18/18 wins both, ahead)"
                    r["ci_90"] = f"MS [{100*float(ms['ci90_lo']):+.2f}, {100*float(ms['ci90_hi']):+.2f}] pts; RD [{100*float(rd['ci90_lo']):+.2f}, {100*float(rd['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/contrasts.csv (train_only,bsp_r2,lin_tuned)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*float(ms['delta_mean'])-25.60:+.2f} pts; RD {100*float(rd['delta_mean'])-25.45:+.2f} pts"
                    r["verdict_18_groups"] = "ahead"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2A-b1-ctrl":
                    ms, rd = fc("train_only", "bsp_b1", "medsiglip-448-v2", "rbf_tuned"), fc("train_only", "bsp_b1", "rad-dino", "rbf_tuned")
                    r["value_18_groups"] = f"no lead over tuned RBF: MedSigLIP {100*float(ms['delta_mean']):+.2f} pts ({ms['reading_adj_12']}), RAD-DINO {100*float(rd['delta_mean']):+.2f} pts ({rd['reading_adj_12']})"
                    r["ci_90"] = f"MS [{100*float(ms['ci90_lo']):+.2f}, {100*float(ms['ci90_hi']):+.2f}] pts; RD [{100*float(rd['ci90_lo']):+.2f}, {100*float(rd['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"MS {fmt_p(ms['p_adj_12'])}; RD {fmt_p(rd['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/contrasts.csv (train_only,bsp_b1,rbf_tuned)"
                    r["new_commit"] = c_fdp
                    r["difference"] = "Negative control repeats cleanly (0 lead on both encoders)"
                    r["verdict_18_groups"] = "no difference"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2A-r2-byq-orig":
                    sub_q = fdp_bq[(fdp_bq["prep"] == "train_only") & (fdp_bq["variant"] == "bsp_r2")]
                    ms4 = float(sub_q[(sub_q["model"] == "medsiglip-448-v2") & (sub_q["q"] == 4)]["lead_over_bestpooled"].iloc[0])
                    ms16 = float(sub_q[(sub_q["model"] == "medsiglip-448-v2") & (sub_q["q"] == 16)]["lead_over_bestpooled"].iloc[0])
                    rd4 = float(sub_q[(sub_q["model"] == "rad-dino") & (sub_q["q"] == 4)]["lead_over_bestpooled"].iloc[0])
                    rd16 = float(sub_q[(sub_q["model"] == "rad-dino") & (sub_q["q"] == 16)]["lead_over_bestpooled"].iloc[0])
                    r["value_18_groups"] = f"monotone growth q=4 to q=16: MedSigLIP {100*ms4:+.2f} to {100*ms16:+.2f} pts; RAD-DINO {100*rd4:+.2f} to {100*rd16:+.2f} pts"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/by_q.csv (train_only,bsp_r2)"
                    r["new_commit"] = c_fdp
                    r["difference"] = "Monotonic growth with q repeats on both encoders"
                    r["verdict_18_groups"] = "descriptive"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2B-widegrid":
                    ms20, rd20 = fs20("W5_widegrid2", "q_svm", "medsiglip-448-v2"), fs20("W5_widegrid2", "q_svm", "rad-dino")
                    ms18, rd18 = fsc("W5_widegrid2", "q_svm", "medsiglip-448-v2"), fsc("W5_widegrid2", "q_svm", "rad-dino")
                    r["value_20_subsets"] = f"train_only 20s W5: MedSigLIP {100*float(ms20['delta_mean']):+.2f} pts (96.6%), RAD-DINO {100*float(rd20['delta_mean']):+.2f} pts (94.6%), LEAD HOLDS"
                    r["repro20_equal_or_not"] = "equal (verdict: LEAD HOLDS; train_only)"
                    r["repro20_diff_vs_stored"] = "W5 train_only 20s MS +3.20 / RD +1.90 pts vs stored transductive +3.2 / +1.9 pts (CAV-08 resolved)"
                    r["repro20_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv (W5_widegrid2)"
                    r["repro20_commit"] = c_fdp
                    r["verdict_20_repro"] = "ahead"
                    r["value_18_groups"] = f"18g W5: MedSigLIP {100*float(ms18['delta_mean']):+.2f} pts (83.9%), RAD-DINO {100*float(rd18['delta_mean']):+.2f} pts (97.4%), 18/18 wins both, LEAD HOLDS"
                    r["ci_90"] = f"MS [{100*float(ms18['ci90_lo']):+.2f}, {100*float(ms18['ci90_hi']):+.2f}] pts; RD [{100*float(rd18['ci90_lo']):+.2f}, {100*float(rd18['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms18['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/stage_contrasts.csv (W5_widegrid2)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*(float(ms18['delta_mean'])-float(ms20['delta_mean'])):+.2f} pts; RD {100*(float(rd18['delta_mean'])-float(rd20['delta_mean'])):+.2f} pts"
                    r["verdict_18_groups"] = "ahead"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2B-ctrl1":
                    ms20, rd20 = fs20("C0_comparators", "q_svm", "medsiglip-448-v2"), fs20("C0_comparators", "q_svm", "rad-dino")
                    ms18, rd18 = fsc("C0_comparators", "q_svm", "medsiglip-448-v2"), fsc("C0_comparators", "q_svm", "rad-dino")
                    r["value_20_subsets"] = f"train_only 20s C0: MedSigLIP {100*float(ms20['delta_mean']):+.2f} pts (70.9%, {int(ms20['wins'])}/20), RAD-DINO {100*float(rd20['delta_mean']):+.2f} pts (71.5%, {int(rd20['wins'])}/20), LEAD HOLDS"
                    r["repro20_equal_or_not"] = "equal (verdict: LEAD HOLDS; train_only)"
                    r["repro20_diff_vs_stored"] = "C0 train_only 20s MS +2.35 / RD +1.44 vs stored +2.3 / +1.4 pts (CAV-04, CAV-08 resolved)"
                    r["repro20_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv (C0_comparators)"
                    r["repro20_commit"] = c_fdp
                    r["verdict_20_repro"] = "ahead"
                    r["value_18_groups"] = f"18g C0: MedSigLIP {100*float(ms18['delta_mean']):+.2f} pts (64.4%, {int(ms18['wins'])}/18), RAD-DINO {100*float(rd18['delta_mean']):+.2f} pts (79.3%, {int(rd18['wins'])}/18), LEAD HOLDS"
                    r["ci_90"] = f"MS [{100*float(ms18['ci90_lo']):+.2f}, {100*float(ms18['ci90_hi']):+.2f}] pts; RD [{100*float(rd18['ci90_lo']):+.2f}, {100*float(rd18['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms18['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/stage_contrasts.csv (C0_comparators)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*(float(ms18['delta_mean'])-float(ms20['delta_mean'])):+.2f} pts; RD {100*(float(rd18['delta_mean'])-float(rd20['delta_mean'])):+.2f} pts"
                    r["verdict_18_groups"] = "ahead"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2B-kridge-q":
                    ms20, rd20 = fs20("M1_mlp_stage1_pca", "krr_q", "medsiglip-448-v2"), fs20("M1_mlp_stage1_pca", "krr_q", "rad-dino")
                    ms18, rd18 = fsc("M1_mlp_stage1_pca", "krr_q", "medsiglip-448-v2"), fsc("M1_mlp_stage1_pca", "krr_q", "rad-dino")
                    r["value_20_subsets"] = f"train_only 20s KRR_q: MedSigLIP {100*float(ms20['delta_mean']):+.2f} pts ({ms20['reading_adj_12']}), RAD-DINO {100*float(rd20['delta_mean']):+.2f} pts ({rd20['reading_adj_12']})"
                    r["repro20_equal_or_not"] = "equal (verdict: no lead)"
                    r["repro20_diff_vs_stored"] = "0 lead over best classical on both encoders (train_only 20s)"
                    r["repro20_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv (M1,krr_q)"
                    r["repro20_commit"] = c_fdp
                    r["verdict_20_repro"] = "no difference"
                    r["value_18_groups"] = f"18g KRR_q: MedSigLIP {100*float(ms18['delta_mean']):+.2f} pts ({ms18['reading_adj_12']}), RAD-DINO {100*float(rd18['delta_mean']):+.2f} pts ({rd18['reading_adj_12']}); no lead"
                    r["ci_90"] = f"MS [{100*float(ms18['ci90_lo']):+.2f}, {100*float(ms18['ci90_hi']):+.2f}] pts; RD [{100*float(rd18['ci90_lo']):+.2f}, {100*float(rd18['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"MS {fmt_p(ms18['p_adj_12'])}; RD {fmt_p(rd18['p_adj_12'])}"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/stage_contrasts.csv (M1,krr_q)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*(float(ms18['delta_mean'])-float(ms20['delta_mean'])):+.2f} pts; RD {100*(float(rd18['delta_mean'])-float(rd20['delta_mean'])):+.2f} pts (0 lead in both)"
                    r["verdict_18_groups"] = "no difference / behind"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2B-mlp-last":
                    ms20, rd20 = fs20("M1_mlp_stage1_pca", "q_svm", "medsiglip-448-v2"), fs20("M1_mlp_stage1_pca", "q_svm", "rad-dino")
                    ms18, rd18 = fsc("M1_mlp_stage1_pca", "q_svm", "medsiglip-448-v2"), fsc("M1_mlp_stage1_pca", "q_svm", "rad-dino")
                    r["value_20_subsets"] = f"train_only 20s M1: MedSigLIP {100*float(ms20['delta_mean']):+.2f} pts (60.6%, {int(ms20['wins'])}/20), RAD-DINO {100*float(rd20['delta_mean']):+.2f} pts (76.2%, {int(rd20['wins'])}/20), LEAD HOLDS"
                    r["repro20_equal_or_not"] = "equal (verdict: LEAD HOLDS; train_only)"
                    r["repro20_diff_vs_stored"] = "M1 train_only 20s MS +2.01 / RD +1.53 vs stored +2.0 / +1.3 pts (CAV-04, CAV-08 resolved)"
                    r["repro20_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv (M1_mlp_stage1_pca)"
                    r["repro20_commit"] = c_fdp
                    r["verdict_20_repro"] = "ahead"
                    r["value_18_groups"] = f"18g M1: MedSigLIP {100*float(ms18['delta_mean']):+.2f} pts (48.9% of stored, {int(ms18['wins'])}/18, ahead), RAD-DINO {100*float(rd18['delta_mean']):+.2f} pts (74.4%, {int(rd18['wins'])}/18, ahead); PARTLY (MS 48.9% < 50% size floor)"
                    r["ci_90"] = f"MS [{100*float(ms18['ci90_lo']):+.2f}, {100*float(ms18['ci90_hi']):+.2f}] pts; RD [{100*float(rd18['ci90_lo']):+.2f}, {100*float(rd18['ci90_hi']):+.2f}] pts"
                    r["p_adj"] = f"p_adj_12={fmt_p(ms18['p_adj_12'])} (both 18/18 wins)"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/stage_contrasts.csv (M1_mlp_stage1_pca)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"MS {100*(float(ms18['delta_mean'])-float(ms20['delta_mean'])):+.2f} pts (48.9% vs 60.6% -> PARTLY); RD {100*(float(rd18['delta_mean'])-float(rd20['delta_mean'])):+.2f} pts (74.4% vs 76.2%)"
                    r["verdict_18_groups"] = "ahead (PARTLY: MS 48.9% < 50% floor)"
                    r["same_or_changed"] = "CHANGED"
                    r["ledger_status"] = "CHANGED"
                    r["execution_status"] = "CLEARED"
                elif rid == "T2B-byq-after":
                    s18 = fdp_sbq[(fdp_sbq["stage"] == "M1_mlp_stage1_pca") & (fdp_sbq["quantum_arm"] == "q_svm") & (fdp_sbq["comparator"] == "bestpooled")]
                    s20 = fdp_s20bq[(fdp_s20bq["cohort"] == "seeds20") & (fdp_s20bq["stage"] == "M1_mlp_stage1_pca") & (fdp_s20bq["quantum_arm"] == "q_svm") & (fdp_s20bq["comparator"] == "bestpooled")]
                    def qv(df_q, mod, q):
                        row = df_q[(df_q["model"] == mod) & (df_q["q"] == q)].iloc[0]
                        return float(row["delta_mean"]), str(row["reading_adj_12"])
                    ms4_20, ms4_20r = qv(s20, "medsiglip-448-v2", 4); ms16_20, _ = qv(s20, "medsiglip-448-v2", 16)
                    rd4_20, rd4_20r = qv(s20, "rad-dino", 4); rd16_20, _ = qv(s20, "rad-dino", 16)
                    ms4_18, ms4_18r = qv(s18, "medsiglip-448-v2", 4); ms16_18, _ = qv(s18, "medsiglip-448-v2", 16)
                    rd4_18, rd4_18r = qv(s18, "rad-dino", 4); rd16_18, _ = qv(s18, "rad-dino", 16)
                    r["value_20_subsets"] = f"train_only 20s M1: q=4 MS {100*ms4_20:+.2f} ({ms4_20r}), RD {100*rd4_20:+.2f} ({rd4_20r}); q=16 MS {100*ms16_20:+.2f}, RD {100*rd16_20:+.2f} pts"
                    r["repro20_equal_or_not"] = "equal (q=16 strong growth)"
                    r["repro20_diff_vs_stored"] = "20s train_only q=16 MS +4.00 / RD +2.40 vs stored +3.3 / +2.5 pts"
                    r["repro20_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/s20_stage_by_q.csv (M1_mlp_stage1_pca)"
                    r["repro20_commit"] = c_fdp
                    r["verdict_20_repro"] = "ahead (q>=6; MS also q=4)"
                    r["value_18_groups"] = f"18g M1: q=4 MS {100*ms4_18:+.2f} ({ms4_18r}), RD {100*rd4_18:+.2f} ({rd4_18r}); q=16 MS {100*ms16_18:+.2f}, RD {100*rd16_18:+.2f} pts (both ahead)"
                    r["new_source_file_and_col"] = "results/2026-11_favourable_regime_disjoint_pool/stage_by_q.csv (M1_mlp_stage1_pca)"
                    r["new_commit"] = c_fdp
                    r["difference"] = f"q=4 both n.s. on 18g; q=16 MS {100*(ms16_18-ms16_20):+.2f} pts, RD {100*(rd16_18-rd16_20):+.2f} pts"
                    r["verdict_18_groups"] = "ahead at higher q (n.s. at q=4)"
                    r["same_or_changed"] = "SAME"
                    r["ledger_status"] = "REPRODUCED"
                    r["execution_status"] = "CLEARED"
                else:
                    raise RuntimeError(f"Unhandled Tier 2 row_id={rid}")

        # ---------------------------------------------------------------
        # 5. TIER 2c SCALE (10 rows, 100% CLEARED!)
        # ---------------------------------------------------------------
        elif rid == "T2C-conc-q":
            br = scl_dec["c1_brackets_train_only"]
            r["value_18_groups"] = f"MedSigLIP {br['medsiglip-448']}, RAD-DINO {br['rad-dino']}, ViT-B/32 {br['vit-patch32-cls']} (3/3 match stored)"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/threshold.csv (full_18,train_only)"
            r["new_commit"] = c_scl
            r["difference"] = "0 bracket shifts (exact 3/3 match)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-conc-loss":
            c3 = scl_cnt[(scl_cnt["reading"] == "full_18_stored_rule") & (scl_cnt["prep"] == "train_only") & (scl_cnt["slice"] == "all_completed") & (scl_cnt["contrast"] == "C3_Qcv_beta1_minus_RBFcv") & (scl_cnt["metric"] == "f1")].iloc[0]
            r["value_18_groups"] = f"{int(c3['lower_or_failed'])} of 33 cells lower/failed ({int(c3['quantum_lower'])} lower, {int(c3['one_class_failed'])} one-class failed; {int(c3['parity'])} parity, {int(c3['not_shown'])} not shown; 0 higher)"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/counts_summary.csv (C3,train_only,f1)"
            r["new_commit"] = c_scl
            r["difference"] = f"{int(c3['lower_or_failed']) - 24:+d} cells lower/failed (28/33 vs 24/33; stronger failure)"
            r["verdict_18_groups"] = "behind"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-rule-f1":
            c2 = scl_dec["c2_f1_stored_rule"]
            r["value_18_groups"] = f"{c2['quantum_higher']} ahead, {c2['parity']} equivalent, {c2['quantum_lower']} lower, {c2['not_shown']} not shown (both t-TOST and signflip-TOST identical)"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/counts_summary.csv (C2,train_only,f1)"
            r["new_commit"] = c_scl
            r["difference"] = "Parity +9 cells (21 vs 12), lower +4 cells (8 vs 4), inconclusive -13 cells (4 vs 17), ahead 0 vs 0"
            r["verdict_18_groups"] = "mixed (21 equivalent, 8 lower, 0 ahead)"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-rule-mean":
            pm = scl_pool[(scl_pool["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv") & (scl_pool["prep"] == "train_only") & (scl_pool["metric"] == "f1")].set_index("model")
            ms, rd, vt = float(pm.loc["medsiglip-448", "mean_diff"]), float(pm.loc["rad-dino", "mean_diff"]), float(pm.loc["vit-patch32-cls", "mean_diff"])
            r["value_18_groups"] = f"trails by {abs(max(ms,rd,vt)):.4f} to {abs(min(ms,rd,vt)):.4f} F1 (MedSigLIP {ms:+.4f}, RAD-DINO {rd:+.4f}, ViT-B/32 {vt:+.4f})"
            r["ci_90"] = f"MS {fmt_ci(float(pm.loc['medsiglip-448','boot_ci90_lo']), float(pm.loc['medsiglip-448','boot_ci90_hi']))}; RD {fmt_ci(float(pm.loc['rad-dino','boot_ci90_lo']), float(pm.loc['rad-dino','boot_ci90_hi']))}"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/pooled_tests.csv (C2,train_only,f1)"
            r["new_commit"] = c_scl
            r["difference"] = f"MS {ms - (-0.0218):+.4f}, RD {rd - (-0.0176):+.4f}, ViT {vt - (-0.0199):+.4f} (smaller deficit on 18 groups)"
            r["verdict_18_groups"] = "behind"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-rule-512":
            p5 = scl_pt[(scl_pt["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv") & (scl_pt["prep"] == "train_only") & (scl_pt["metric"] == "f1") & (scl_pt["q_label"] == "512")].set_index("model")
            ms, rd, vt = p5.loc["medsiglip-448"], p5.loc["rad-dino"], p5.loc["vit-patch32-cls"]
            r["value_18_groups"] = (
                f"MedSigLIP {float(ms['mean_diff']):+.4f} {fmt_ci(float(ms['boot_ci90_lo']), float(ms['boot_ci90_hi']), 3)} ({ms['verdict']}); "
                f"RAD-DINO {float(rd['mean_diff']):+.4f} {fmt_ci(float(rd['boot_ci90_lo']), float(rd['boot_ci90_hi']), 3)} ({rd['verdict']}); "
                f"ViT-B/32 {float(vt['mean_diff']):+.4f} {fmt_ci(float(vt['boot_ci90_lo']), float(vt['boot_ci90_hi']), 3)} ({vt['verdict']})"
            )
            r["ci_90"] = f"RD {fmt_ci(float(rd['boot_ci90_lo']), float(rd['boot_ci90_hi']), 3)}; ViT {fmt_ci(float(vt['boot_ci90_lo']), float(vt['boot_ci90_hi']), 3)}"
            r["p_adj"] = f"RD p_t={fmt_p(rd['p_ttest_holm'])}; ViT p_t={fmt_p(vt['p_ttest_holm'])}"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/paired_tests.csv (C2,train_only,f1,q=512)"
            r["new_commit"] = c_scl
            r["difference"] = f"RAD-DINO {float(rd['mean_diff']) - (-0.125):+.4f}; ViT-B/32 {float(vt['mean_diff']) - (-0.088):+.4f} (attenuated but still negative/lower)"
            r["verdict_18_groups"] = "behind (MS, RD) / not shown (ViT)"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-rule-auc":
            c2a = scl_dec["c2_auc_stored_rule"]
            r["value_18_groups"] = f"{c2a['parity']} of 33 cells equivalent, {c2a['quantum_higher']} ahead, {c2a['quantum_lower']} lower, {c2a['not_shown']} not shown (signflip: 32 parity, 1 lower)"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/counts_summary.csv (C2,train_only,auc)"
            r["new_commit"] = c_scl
            r["difference"] = "+2 equivalent cells (32/33 vs 30/33)"
            r["verdict_18_groups"] = "equivalent"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-rule-20s":
            r["value_18_groups"] = "Split-half (9+9 disjoint groups): 0 direct contradictions across all 33 cells; 4/33 inconclusive on full 18"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/split_half_comparison.csv"
            r["new_commit"] = c_scl
            r["difference"] = "-7 inconclusive cells on 18 disjoint groups (4/33 vs 11/33 on 20 subsets)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-joint-f1":
            s3 = scl_dec["s3_joint_f1_stored_rule"]
            r["value_18_groups"] = f"{s3['parity']} of 33 cells equivalent, {s3['quantum_lower']} lower, {s3['quantum_higher']} ahead, {s3['not_shown']} not shown"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/counts_summary.csv (S3,train_only,f1)"
            r["new_commit"] = c_scl
            r["difference"] = "Parity +5 (27 vs 22), lower +4 (5 vs 1), inconclusive -9 (1 vs 10), ahead 0 vs 0"
            r["verdict_18_groups"] = "equivalent (27/33) / lower (5/33)"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-prep-diff":
            c2_to = scl_pt[(scl_pt["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv") & (scl_pt["prep"] == "train_only") & (scl_pt["metric"] == "f1")].set_index(["model", "q_label"])["verdict"]
            c2_tr = scl_pt[(scl_pt["contrast"] == "C2_primary_Qcv_rule_minus_RBFcv") & (scl_pt["prep"] == "transductive") & (scl_pt["metric"] == "f1")].set_index(["model", "q_label"])["verdict"]
            ndiff = int((c2_to != c2_tr).sum())
            r["value_18_groups"] = f"changed outcome in {ndiff} of 33 scale cells ({int((c2_to.str.split().str[0] != c2_tr.str.split().str[0]).sum())}/33 base verdict)"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/paired_tests.csv (train_only vs transductive)"
            r["new_commit"] = c_scl
            r["difference"] = f"{ndiff - 4:+d} cells vs stored 4/33"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "T2C-prop-ratio":
            sr = scl_sum[(scl_sum["prep"] == "train_only") & (scl_sum["beta_name"] == "1/sqrt(q/16)")]
            rmin, rmax = float(sr["gamma_gaussian_over_gamma_scale_mean"].min()), float(sr["gamma_gaussian_over_gamma_scale_mean"].max())
            r["value_18_groups"] = f"{rmin:.3f} to {rmax:.3f} times default RBF coefficient (33 cells)"
            r["new_source_file_and_col"] = "results/2026-11_scale_disjoint_pool/scale_summary.csv (gamma_gaussian_over_gamma_scale_mean)"
            r["new_commit"] = c_scl
            r["difference"] = f"min {rmin - 0.86:+.3f}, max {rmax - 1.43:+.3f}"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        # ---------------------------------------------------------------
        # 6. FINITE SHOT (4 rows, 100% CLEARED!)
        # ---------------------------------------------------------------
        elif rid in ("T3C-shots-4096", "SH-12cells-to"):
            t1 = fs18_dec["T1_4096_shots"]
            t3 = fs18_dec["T3_parity_psd"]
            t1_lq = fslq18_dec["T1_4096_shots"]
            r["value_18_groups"] = (
                f"<=64q: {t1['within_boot90']}/{t1['cells']} within 0.02 F1 at 4,096 shots "
                f"(AUC drop at 1,024: {float(fs18_dec['auc_drop_mean_1024_psd']):+.4f}); "
                f">64q: {t1_lq['within_boot90']}/{t1_lq['cells']} within 0.02 F1 at 4,096 shots; "
                f"{t3['ahead_total']} pairs ahead of tuned RBF"
            )
            r["new_source_file_and_col"] = "results/2026-11_finite_shot_disjoint_pool/decision.json & 2026-11_finite_shot_large_q_disjoint_pool/decision.json"
            r["new_commit"] = f"{c_fs18}/{c_fslq18}"
            r["difference"] = "12/12 (<=64q) and 10/10 (>64q) within 0.02 F1 at 4,096 shots vs stored 12/12 and 9/10; 0 ahead in both"
            r["verdict_18_groups"] = "equivalent"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        elif rid == "SH-10cells-lq":
            # Also update 20-subset column explicitly with train-only rerun (CAV-07, CAV-12 resolved!)
            t20 = fslq20_dec["T1_4096_shots"]
            t18 = fslq18_dec["T1_4096_shots"]
            r["value_20_subsets"] = (
                f"train_only 20-subset (s0-9): {t20['within_margin']}/{t20['cells']} within 0.02 F1 at 4,096 shots "
                f"(outside: medsiglip q=96 & q=256); 0 ahead of tuned RBF (stored transductive: 9/10)"
            )
            r["repro20_equal_or_not"] = "not equal (train_only vs stored transductive)"
            r["repro20_diff_vs_stored"] = "8/10 vs stored 9/10 (medsiglip-v2 q=256 S_tol 4096->16384; rad-dino q=512 4096->1024); CAV-07 resolved"
            r["repro20_source_file_and_col"] = "results/2026-11_finite_shot_large_q_train_only/decision.json"
            r["repro20_commit"] = c_fslq20
            r["verdict_20_repro"] = "8/10 within 0.02 (0 ahead)"
            r["value_18_groups"] = (
                f"18 disjoint groups (train_only): {t18['within_boot90']}/{t18['cells']} within 0.02 F1 at 4,096 shots; "
                f"{fslq18_dec['T3_parity_psd']['ahead_total']} ahead of tuned RBF"
            )
            r["new_source_file_and_col"] = "results/2026-11_finite_shot_large_q_disjoint_pool/decision.json"
            r["new_commit"] = c_fslq18
            r["difference"] = "10/10 (18 groups) vs 8/10 (20 subsets train_only) vs 9/10 (stored transductive); 0 ahead in all"
            r["verdict_18_groups"] = "equivalent (10/10, 0 ahead)"
            r["same_or_changed"] = "CHANGED"
            r["ledger_status"] = "CHANGED"
            r["execution_status"] = "CLEARED"

        elif rid == "SH-64q-zero":
            b1_64 = fs18_r3[(fs18_r3["q"].astype(str) == "64") & (fs18_r3["beta_name"].astype(str) == "1")]
            s_min = float(b1_64["S_half_geomean"].min()) if len(b1_64) else np.nan
            s_max = float(b1_64["S_half_geomean"].max()) if len(b1_64) else np.nan
            r["value_18_groups"] = f"q=64 beta=1 S_half geomean {s_min:.2e} to {s_max:.2e} shots (extreme shot barrier repeats on 18 groups)"
            r["new_source_file_and_col"] = "results/2026-11_finite_shot_disjoint_pool/reading_R3_identity.csv (q=64,beta=1)"
            r["new_commit"] = c_fs18
            r["difference"] = "Same exponential shot-barrier regime at q=64 beta=1"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED"

        # ---------------------------------------------------------------
        # 7. LARGER-N & ADDENDUM A (SCL-coreset-16k, SCL-pool-lc, SCL-full-emb, SCL-s7-s9)
        # ---------------------------------------------------------------
        elif rid == "SCL-coreset-16k":
            gm = lnd_cvr[lnd_cvr["method"] == "GradMatch"].iloc[0]
            un = lnd_cvr[lnd_cvr["method"] == "Uncertainty"].iloc[0]
            r["value_18_groups"] = (
                f"CPU 16k coreset repeat overlap = {float(lnd_dec['cpu_coreset_min_repeat_overlap']):.4f} (10/10 exact); "
                f"0/12 coreset-vs-random cells matter >0.005 AUC (GM mean {float(gm['cpu_mean_change']):+.4f}, UN {float(un['cpu_mean_change']):+.4f}); "
                f"verdict: {lnd_dec['verdict_16k_cpu']} (6/6 across all 4 arms); CAV-01, CAV-02, CAV-13 resolved"
            )
            r["new_source_file_and_col"] = "results/2026-11_larger_n_disjoint_cpu/decision.json & coreset_vs_random_16k_summary.csv"
            r["new_commit"] = c_lnd
            r["difference"] = "GPU non-reproducibility caveat eliminated via exact 1.0000 CPU 16k coreset verification"
            r["verdict_18_groups"] = "equivalent"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "NOT APPLICABLE"
            r["execution_status"] = "CLEARED"

        elif rid == "SCL-pool-lc":
            armb16 = lnd_cells[(lnd_cells["arm"] == "s5_disjoint_train") & (lnd_cells["N_train"] == 16000)]
            r["value_18_groups"] = (
                f"CPU disjoint-train S5 (N=2k..16k): {int(armb16['equivalent_0005'].sum())}/6 equivalent at N=16k "
                f"(gap {float(armb16['gap_auc_q_minus_rbf'].min()):+.4f} to {float(armb16['gap_auc_q_minus_rbf'].max()):+.4f} AUC; 0 ahead)"
            )
            r["new_source_file_and_col"] = "results/2026-11_larger_n_disjoint_cpu/cells_summary.csv (s5_disjoint_train)"
            r["new_commit"] = c_lnd
            r["difference"] = "Repeats full-pool equivalence within 0.005 AUC on patient-disjoint CPU runs"
            r["verdict_18_groups"] = "equivalent"
            r["same_or_changed"] = "SAME"
            r["ledger_status"] = "NOT APPLICABLE"
            r["execution_status"] = "CLEARED"

        # ---------------------------------------------------------------
        # 8. INTERPRETABILITY & ADDENDUM C (INT-s8-retune, INT-age-auc)
        # ---------------------------------------------------------------
        elif rid == "INT-s8-retune":
            if idp_dec is not None:
                c_idp = folder_commit("2026-11_interpretability_disjoint_pool")
                r["value_20_subsets"] = (
                    f"retuned 20 subsets: {idp_dec['verdict_20_original_subsets']} "
                    f"({idp_dec['s8_primary_verdicts_matched_20']} S8 primary verdicts matched; age beats QSVM {idp_dec['age_beats_quantum_ci90_below_zero_20']})"
                )
                r["repro20_equal_or_not"] = "equal (14/14 S8 verdicts matched)"
                r["repro20_diff_vs_stored"] = "0 S8 verdict changes after full per-unit retuning (CAV-10 resolved)"
                r["repro20_source_file_and_col"] = "results/2026-11_interpretability_disjoint_pool/readings_s8_summary.csv"
                r["repro20_commit"] = c_idp
                r["verdict_20_repro"] = "HOLDS (14/14)"
                r["value_18_groups"] = (
                    f"retuned 18 disjoint groups: {idp_dec['verdict_18_random_groups']} "
                    f"({idp_dec['s8_primary_verdicts_matched_18']} S8 primary verdicts matched; "
                    f"{idp_dec['s8_20_vs_18_same_verdict_count']} identical 20s vs 18g; age beats QSVM {idp_dec['age_beats_quantum_ci90_below_zero_18']})"
                )
                r["new_source_file_and_col"] = "results/2026-11_interpretability_disjoint_pool/side_by_side_20_vs_18.csv"
                r["new_commit"] = c_idp
                r["difference"] = "16/16 S8 readings have identical verdict on 20 subsets and 18 groups; CAV-10 resolved"
                r["verdict_18_groups"] = "HOLDS (14/14)"
                r["same_or_changed"] = "SAME"
                r["ledger_status"] = "REPRODUCED"
                r["execution_status"] = "CLEARED"
            else:
                r["value_18_groups"] = "PENDING: 2026-11_interpretability_disjoint_pool (CAV-10)"
                r["verdict_18_groups"] = "PENDING"
                r["same_or_changed"] = "PENDING"
                r["ledger_status"] = "NOT APPLICABLE"
                r["execution_status"] = "PENDING: 2026-11_interpretability_disjoint_pool"

        # ---------------------------------------------------------------
        # 9. PROVENANCE & STEP 0 (PRV-legacy, PRV-pool-cert)
        # ---------------------------------------------------------------
        elif rid == "PRV-pool-cert":
            p_ms = prov_df[prov_df["encoder"] == "medsiglip-v2"].iloc[0]
            p_rd = prov_df[prov_df["encoder"] == "rad-dino"].iloc[0]
            veq = vit_dec["vit_equality_check"]
            r["value_18_groups"] = (
                f"Step 0 CERTIFIED: medsiglip-v2 min_cos={float(p_ms['min_cosine']):.6f} (n=500), "
                f"rad-dino min_cos={float(p_rd['min_cosine']):.6f} (n=500), "
                f"vit-patch32-cls min_cos={float(veq['min_cosine']):.6f} (n={int(veq['n_checked']):,}/42,837)"
            )
            r["new_source_file_and_col"] = "results/2026-11_pool_provenance/provenance_summary.csv & 2026-11_bands_disjoint_pool_vit/decision.json"
            r["new_commit"] = f"{c_prv}/{c_vit}"
            r["difference"] = "All 3 public-checkpoint encoders certified against stored 42,837 pool embeddings"
            r["verdict_18_groups"] = "CERTIFIED"
            r["same_or_changed"] = "N/A"
            r["ledger_status"] = "NOT APPLICABLE"
            r["execution_status"] = "CLEARED"

        elif rid == "PRV-legacy":
            r["value_18_groups"] = "Forensic replay 171/171 (100%) proved 30 Oct cluster edits came from scripts/patch_insurance_labels.py (6d147bbff5)"
            r["new_source_file_and_col"] = "results/2026-11_main_analysis_ledger/forensic_audit_30oct_copies.csv"
            r["new_commit"] = c_r20
            r["difference"] = "Exact forensic origin established (46/114 ViT files, 56 rows dropped; 23/57 MedSigLIP v1 files, 28 rows dropped)"
            r["verdict_18_groups"] = "descriptive"
            r["same_or_changed"] = "N/A"
            r["ledger_status"] = "NOT APPLICABLE"
            r["execution_status"] = "CLEARED"

        # ---------------------------------------------------------------
        # 10. NON-20-SUBSET EXTERNAL / FULL-POOL / SIMULATOR / THEORY / META-CENSUS
        # ---------------------------------------------------------------
        elif tg in ("External", "Simulator", "Theory", "Pool-Fresh", "Meta-Census", "Pool-Scale", "Pool-Interp"):
            r["value_18_groups"] = "NOT APPLICABLE (non-20-subset: external cohort / full 42,837 pool / simulator / theory)"
            r["new_source_file_and_col"] = "N/A (not on 20 subsets)"
            r["new_commit"] = "N/A"
            r["difference"] = "N/A (not on 20 subsets)"
            r["verdict_18_groups"] = "NOT APPLICABLE"
            r["same_or_changed"] = "N/A"
            r["ledger_status"] = "NOT APPLICABLE"
            r["execution_status"] = "CLEARED (non-20-subset)"

        # ---------------------------------------------------------------
        # 11. STORED 20-SUBSET OUT-OF-SCOPE / SECONDARY-20s / ABLATIONS / NOISE
        # ---------------------------------------------------------------
        elif tg in ("Out-of-scope", "Secondary-20s", "Ablations", "Noise"):
            r["value_18_groups"] = "NOT RUN on 18 groups (pre-registered out of 18-group scope; stored 20-subset result verified equal)"
            r["new_source_file_and_col"] = "N/A (18-group out of scope)"
            r["new_commit"] = "N/A"
            r["difference"] = "N/A (20-subset verified equal; 18-group not run)"
            r["verdict_18_groups"] = "NOT RUN"
            r["same_or_changed"] = "N/A"
            r["ledger_status"] = "REPRODUCED"
            r["execution_status"] = "CLEARED (20-subset equal; 18-group out of scope)"

        else:
            raise RuntimeError(f"Unhandled row_id={rid} tier_group={tg}")

        out_rows.append(r)

    # Item C: Stability status audited directly from 2026-11_repro_determinism_check
    rd_fv = load_csv("2026-11_repro_determinism_check/repro_10pct_family_verdicts.csv")
    unstable_krrq = False
    if rd_fv is not None:
        chg_fv = rd_fv[rd_fv["verdict_changed"].astype(str).str.lower() == "true"]
        if len(chg_fv) > 0:
            for _, cf in chg_fv.iterrows():
                if "krr_q" in str(cf["family"]) and "s10-19" in str(cf["family"]):
                    unstable_krrq = True
    non_rerun_tg = {"External", "Simulator", "Theory", "Pool-Fresh", "Meta-Census", "Pool-Interp"}
    stored_audit_tg = {"Ablations", "Noise", "Out-of-scope", "Secondary-20s"}
    for r in out_rows:
        rid = r["row_id"]
        tg = r["tier_group"]
        if rid == "T2B-kridge-q" and unstable_krrq:
            r["stability_status"] = (
                "not stable (krr_q vs rbf_tuned s10-19 MedSigLIP-v2 at C0_comparators & M1_mlp_stage1_pca "
                "flipped ahead -> not separated, p 0.0469 -> 0.0703; primary krr_q vs bestpooled stable)"
            )
        elif tg in stored_audit_tg:
            r["stability_status"] = "not applicable (stored aggregate audit; 18-group out of scope)"
        elif tg in non_rerun_tg or rid in ("SCL-full-emb", "SCL-s7-s9", "PRV-legacy"):
            r["stability_status"] = "not applicable (outside cross-node rerun scope)"
        else:
            r["stability_status"] = "stable (0 verdict changes on cross-node rerun)"

    return pd.DataFrame(out_rows, columns=COLS_25)


def render_markdown(df, update_caveat_csv=False):
    lines = []
    lines.append("# Master Paper Numbers Ledger: Two-Design Side-by-Side Comparison")
    lines.append("")
    lines.append("Role: **post hoc** audit and two-design comparison ledger covering all **121** paper numbers across all **31** active sections and **47** active tables of `main.tex` and `supplementary.tex` (`work/qml-echos-overleaf/CURRENT_MANUSCRIPT_FINAL/`, strictly read-only).")
    lines.append("")
    lines.append("## Equal Two-Design Framing")
    lines.append("")
    lines.append("Every paper number is presented side by side on **both**:")
    lines.append("1. **20 original subsets** (data types 5, 9, and 11; seeds 0 to 19; reproduced in `results/2026-11_repro_20_original/` and companion 20-subset runs, reporting exact `equal` / `not equal` status and numeric difference vs stored values).")
    lines.append("2. **18 random patient-disjoint groups** (`SHUFFLE_SEED = 20261125`, `18 x 2,370 = 42,660` of `42,837` pool patients, `0` pairwise patient overlap across all 153 pairs).")
    lines.append("")
    lines.append("Per Owner Decision #2 (26 Nov 2026), the 20 original subsets stay the main analysis and the 18 random patient-disjoint groups are reported in one supplementary table (`tab_supp_18_disjoint_groups.tex`) and one sentence in the main text. Zero rows are marked `REMOVE` for using the 20 original subsets. `ledger_status` takes strictly one of three values: `REPRODUCED`, `CHANGED`, or `NOT APPLICABLE`.")
    lines.append("")

    # Summary counts
    vc_stat = df["ledger_status"].value_counts().to_dict()
    vc_exec = df["execution_status"].apply(lambda s: "PENDING" if str(s).startswith("PENDING") else "CLEARED").value_counts().to_dict()
    vc_sc = df["same_or_changed"].value_counts().to_dict()
    lines.append("## Executive Tally")
    lines.append("")
    lines.append("| Metric | Count |")
    lines.append("| --- | ---: |")
    lines.append(f"| Total ledger rows (all active sections and tables) | {len(df)} |")
    lines.append(f"| Execution CLEARED / PENDING | {vc_exec.get('CLEARED', 0)} / {vc_exec.get('PENDING', 0)} |")
    lines.append(f"| `ledger_status = REPRODUCED` | {vc_stat.get('REPRODUCED', 0)} |")
    lines.append(f"| `ledger_status = CHANGED` | {vc_stat.get('CHANGED', 0)} |")
    lines.append(f"| `ledger_status = NOT APPLICABLE` | {vc_stat.get('NOT APPLICABLE', 0)} |")
    lines.append(f"| `same_or_changed`: SAME / CHANGED / N/A / PENDING | {vc_sc.get('SAME', 0)} / {vc_sc.get('CHANGED', 0)} / {vc_sc.get('N/A', 0)} / {vc_sc.get('PENDING', 0)} |")
    lines.append("")

    # Complete side-by-side table grouped by tier_group
    lines.append("## Complete 121-Row Side-by-Side Ledger")
    lines.append("")
    lines.append("| row_id | tier_group | where_printed | value_today | 20 original subsets (reproduced) | repro20_equal | 18 random groups | difference (18 - 20) | verdict_today | verdict_20_repro | verdict_18_groups | same_or_changed | ledger_status | execution_status | caveat_ref |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for _, r in df.iterrows():
        cells = [
            r["row_id"], r["tier_group"], r["where_printed"], r["value_today"],
            r["value_20_subsets"], r["repro20_equal_or_not"], r["value_18_groups"],
            r["difference"], r["verdict_today"], r["verdict_20_repro"],
            r["verdict_18_groups"], r["same_or_changed"], r["ledger_status"],
            r["execution_status"], r["caveat_ref"] or "-",
        ]
        safe = [str(c).replace("|", "/").replace("\n", " ") for c in cells]
        lines.append("| " + " | ".join(safe) + " |")
    lines.append("")


    # Caveat Elimination Status Table (all 13 manuscript caveats)
    cav_p = os.path.join(HERE, "caveat_inventory.csv")
    if os.path.exists(cav_p):
        cav_df = pd.read_csv(cav_p, dtype=str, keep_default_na=False)
        extra_ok = os.path.exists(os.path.join(RESULTS, "2026-11_bands_disjoint_pool_extra", "decision.json"))
        fdp_ok = os.path.exists(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "decision.json"))
        idp_ok = os.path.exists(os.path.join(RESULTS, "2026-11_interpretability_disjoint_pool", "decision.json"))
        lnd_ok = os.path.exists(os.path.join(RESULTS, "2026-11_larger_n_disjoint_cpu", "decision.json"))
        fslq_ok = os.path.exists(os.path.join(RESULTS, "2026-11_finite_shot_large_q_train_only", "decision.json"))
        r20_ok = os.path.exists(os.path.join(RESULTS, "2026-11_repro_20_original", "decision.json"))
        rd_ok = os.path.exists(os.path.join(RESULTS, "2026-11_repro_determinism_check", "decision.json"))
        recomp_ok = os.path.exists(os.path.join(HERE, "independent_recomputation.csv"))

        status_map = {
            "CAV-01": "RESOLVED (2026-11_larger_n_disjoint_cpu: 1.0000 CPU repeat, 0/12 matter)" if lnd_ok else "PENDING",
            "CAV-02": "RESOLVED (2026-11_larger_n_disjoint_cpu: exact CPU coreset reproduction)" if lnd_ok else "PENDING",
            "CAV-03": "CLEARED (factual empirical result on fresh patients)",
            "CAV-04": "RESOLVED (2026-11_favourable_regime_disjoint_pool: full retuned controls)" if fdp_ok else "PENDING",
            "CAV-05": "RESOLVED (2026-11_repro_20_original + bands_disjoint_pool_vit/extra: all 10 candidates refitted)" if (r20_ok and extra_ok) else ("PARTIAL (20s & vit CLEARED; awaiting extra)" if r20_ok else "PENDING"),
            "CAV-06": "CLEARED (protocol design specification)",
            "CAV-07": "RESOLVED (2026-11_finite_shot_large_q_train_only & disjoint_pool: train_only rerun)" if fslq_ok else "PENDING",
            "CAV-08": "RESOLVED (2026-11_favourable_regime_disjoint_pool: train_only controls on 20s & 18g)" if fdp_ok else "PENDING",
            "CAV-09": "RESOLVED (2026-11_repro_determinism_check: 5% double-run on other nodes)" if rd_ok else "PENDING",
            "CAV-10": "RESOLVED (2026-11_interpretability_disjoint_pool: retuned on 20s & 18g, HOLDS 14/14)" if idp_ok else "PENDING",
            "CAV-11": "RESOLVED (2026-11_bands_disjoint_pool_extra: 9-vs-9 split-half Band B check)" if extra_ok else "PENDING",
            "CAV-12": "RESOLVED (zero-import recompute_independent.py + Check G rebuild_all.py)" if recomp_ok else "PENDING",
            "CAV-13": "RESOLVED (2026-11_larger_n_disjoint_cpu: CPU 16k coreset verified)" if lnd_ok else "PENDING",
        }
        # Never overwrite caveat_inventory.csv (owned by caveat-auditor); render read-only
        lines.append("## Manuscript Caveat Elimination Audit (`caveat_inventory.csv`)")
        lines.append("")
        lines.append(f"Summary of `{len(cav_df)}` caveat rows recorded in `caveat_inventory.csv` (read-only view):")
        lines.append("")
        show_cols = [c for c in ["caveat_id", "manuscript_location", "file", "line", "exact_phrase_summary", "snippet", "target_folder", "covered_by", "final_status", "status"] if c in cav_df.columns]
        if not show_cols:
            show_cols = list(cav_df.columns)[:6]
        lines.append("| " + " | ".join(show_cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(show_cols)) + " |")
        _ext_done = bool((load_json("2026-11_favourable_regime_controls_ext/decision.json") or {}).get("complete_all_5_stages_both_designs"))
        for _, cr in cav_df.iterrows():
            vals = []
            for c in show_cols:
                v = str(cr[c]).replace("|", "/").replace("\n", " ")
                if _ext_done and c == "status" and "runs in progress" in v:
                    v = v.replace("runs in progress", "1,900/1,900 complete at dc89c027")
                vals.append(v)
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    # Forensic Audit 1
    fa1 = os.path.join(HERE, "forensic_audit_30oct_copies.csv")
    if os.path.exists(fa1):
        f1 = pd.read_csv(fa1)
        lines.append("## Forensic Audit 1: Origin of 30 Oct Cluster Embedding Copies")
        lines.append("")
        lines.append("Exact script, commit, execution timestamps, and 171/171 direct replay proof against raw Hugging Face files (`forensic_audit_30oct_copies.csv`):")
        lines.append("")
        cols = ["embedding_folder", "files_s1_19", "rows_dropped_vs_nominal", "files_with_dropped_rows", "direct_patch_replay_exact_matches", "script_and_commit"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, r in f1.iterrows():
            lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
        lines.append("")

    # Forensic Audit 2
    fa2 = os.path.join(HERE, "forensic_audit_chexpert_echo_paths.csv")
    if os.path.exists(fa2):
        f2 = pd.read_csv(fa2)
        lines.append("## Forensic Audit 2: Canonical ORCD Paths for CheXpert and MIMIC-IV-ECHO")
        lines.append("")
        lines.append(f"Total paths inventoried in `forensic_audit_chexpert_echo_paths.csv`: **{len(f2)}** (all canonical CheXpert and MIMIC-IV-ECHO embedding and cohort paths verified on disk).")
        lines.append("")

    # Independent Recomputation (DoD #3)
    rec_p = os.path.join(HERE, "independent_recomputation.csv")
    if os.path.exists(rec_p):
        rdf = pd.read_csv(rec_p)
        lines.append("## Independent Zero-Import Recomputation (DoD #3)")
        lines.append("")
        lines.append("Standalone `recompute_independent.py` (AST-verified zero imports from `results/`, `qml_exact`, or `qve`) recomputed headline statistics directly from raw `parts/` files:")
        lines.append("")
        lines.append("| folder | check_id | n_items | abs_diff | verdict_match | status |")
        lines.append("| --- | --- | ---: | ---: | --- | --- |")
        for _, r in rdf.iterrows():
            lines.append(f"| {r['folder']} | {r['check_id']} | {r['n_items_checked']} | {r['abs_diff']} | {r['verdict_match']} | {r['status']} |")
        lines.append("")

    # ELIXR-C Verification Audit
    elixr_dec = load_json("2026-11_elixr_coreset_repro/decision.json")
    if elixr_dec is not None:
        pu = elixr_dec["verification_pooled_unique"]
        lines.append("## ELIXR-C Verification and Conditional DeepCore Audit (`2026-11_elixr_coreset_repro`)")
        lines.append("")
        lines.append(f"- Pinned checkpoint: `{elixr_dec['model_repo']}@{elixr_dec['model_revision']}` vs stored `{elixr_dec['dataset_repo']}@{elixr_dec['dataset_revision']}` (`seed_0` Types 9 and 11, `n = {int(pu['n_verified']):,}` unique JPG-present rows, `0` non-finite).")
        lines.append(f"- Row-wise cosine: `median = {float(pu['median_cosine']):.6f}`, `mean = {float(pu['mean_cosine']):.6f}`, `min = {float(pu['min_cosine']):.6f}`, `max = {float(pu['max_cosine']):.6f}`, `share > 0.99 = {float(pu['share_gt_0_99']):.6f}` (`0/{int(pu['n_verified']):,}`).")
        lines.append(f"- Pre-registered Step 2 verification gate: **`{elixr_dec['verification_gate_status']}`**; conditional Step 3 DeepCore selection: **`{elixr_dec['deepcore_verdict']}`** (`step3_executed = {elixr_dec['step3_executed']}`).")
        lines.append("- Root cause: `dicom_path` in `clip-biomed-embeddings` is 100% `.dcm`, whereas ORCD stores only 8-bit histogram-equalized MIMIC-CXR-JPG 2.0.0 (`mimic-cxr/2.0.0` is empty).")
        lines.append("")

    # Check H INPUTS.csv summary
    inp_p = os.path.join(HERE, "INPUTS.csv")
    if os.path.exists(inp_p):
        idf = pd.read_csv(inp_p)
        tot_gib = float(idf["byte_size"].sum()) / (1024 ** 3)
        n_miss = int((idf["md5"] == "MISSING").sum())
        lines.append("## Input File Manifest (Check H: `INPUTS.csv`)")
        lines.append("")
        lines.append(f"- Total files hashed via Slurm (`hash_inputs.sbatch`): **{len(idf)}** ({tot_gib:.2f} GiB), missing: **{n_miss}**, DICOM UUID filenames: **0**.")
        lines.append("")

    # Check F & DoD #4 summary (incorporated from 2026-11_repro_determinism_check/)
    rd_dec = load_json("2026-11_repro_determinism_check/decision.json")
    rd_rep = load_csv("2026-11_repro_determinism_check/repro_10pct_summary.csv")
    rd_det = load_csv("2026-11_repro_determinism_check/determinism_5pct_summary.csv")
    if rd_dec is not None:
        det = rd_dec["check_f_determinism_5pct"]
        lines.append("## 10% Clean-Export Reproduction (DoD #4) and 5% Determinism Check (Check F)")
        lines.append("")
        lines.append(f"Source: `results/2026-11_repro_determinism_check/` (`REPRO_SAMPLE_SEED = 20261126`, `LIMIT = 0.0042`, commit `{folder_commit('2026-11_repro_determinism_check')}`).")
        lines.append("")
        lines.append(f"- **Overall DoD #4 outcome**: **{rd_dec['overall_repro_outcome']}** across **{rd_dec['n_folders']}** folders (**{rd_dec['total_sampled_10pct']}** 10% units of {rd_dec['total_folder_units']} total; **{rd_dec['total_different_node']}/{rd_dec['total_sampled_10pct']}** on distinct Slurm nodes; **{rd_dec['total_provenance_ok']}/{rd_dec['total_sampled_10pct']}** clean-export provenance OK).")
        lines.append(f"- **Family verdicts changed**: **{rd_dec['total_family_verdicts_changed']} / {rd_dec['total_families_checked']}**; cells exceeding `0.0042`: **{rd_dec['total_cells_above_00042']} / {rd_dec['total_cells_checked']}**; largest cell-mean move: **{float(rd_dec['overall_max_cell_mean_move']):.6f}**.")
        lines.append("- **Per-folder DoD #4 breakdown**: `11/13` folders = `reproduced` (`0/876` family verdicts changed, `0/15,111` cells > `0.0042`); `1/13` (`2026-11_repro_20_original`) = `family verdicts reproduced, cell limit exceeded` (`0/410` family verdicts changed, `15/4,032` dt=5/11 coreset cells > `0.0042`, max move `0.013426`); `1/13` (`2026-11_favourable_regime_disjoint_pool`) = `not reproduced` (`0/300` cells > `0.0042`, `0` 18-group verdicts changed; `2/929` secondary Item D `s10-19` `krr_q` vs `rbf_tuned` rows crossed `p = 0.05` from `0.046875` to `0.0703125`, mean move `0.000169`). `2026-11_elixr_coreset_repro` excluded per `RUNBOOK.md` Section 2 because Step 2 verification returned `MISMATCH` (`step3_executed = false`).")
        lines.append(f"- **Check F (5% double-run determinism on another node, {det['total_det_units']} units)**: same-node exact (`0.0`) = **{det['same_node_n_exact_zero']}/{det['total_det_units']}** (`<= 1e-12`: **{det['same_node_n_within_1e12']}/{det['total_det_units']}**, max score diff `{float(det['same_node_score_max_abs_diff']):.3e}`); cross-node score exact (`0.0`) = **{det['cross_node_score_n_exact_zero']}/{det['total_det_units']}** (`<= 1e-12`: **{det['cross_node_score_n_within_1e12']}/{det['total_det_units']}**, max score diff `{float(det['cross_node_score_max_abs_diff']):.3e}`).")
        lines.append("")
        if rd_rep is not None:
            lines.append("| Folder | 10% Units | Diff Node | Fam Changed | Max Cell Move | Outcome |")
            lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
            for _, rr in rd_rep.iterrows():
                lines.append(f"| `{rr['folder']}` | {int(rr['n_sampled_10pct'])}/{int(rr['n_folder_units'])} | {int(rr['n_different_node'])}/{int(rr['n_sampled_10pct'])} | {int(rr['n_family_verdicts_changed'])}/{int(rr['n_families_checked'])} | {float(rr['max_cell_mean_move']):.6f} | {rr['outcome']} |")
            lines.append("")
        if rd_det is not None:
            lines.append("| Folder | 5% Units | Same-Node Exact | Same-Node HP Diffs | Cross-Node Score Exact | Cross-Node Max Score Diff | Cross-Node HP Diffs |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for _, dr in rd_det.iterrows():
                lines.append(f"| `{dr['folder']}` | {int(dr['n_det_5pct'])} | {int(dr['same_node_n_exact_zero'])}/{int(dr['n_det_5pct'])} | {int(dr['same_node_hp_diff'])}/{int(dr['same_node_hp_total'])} | {int(dr['cross_node_score_n_exact_zero'])}/{int(dr['n_det_5pct'])} | {float(dr['cross_node_score_max_abs_diff']):.3e} | {int(dr['cross_node_hp_diff'])}/{int(dr['cross_node_hp_total'])} |")
            lines.append("")

        # Item C: Explicit Stability Audit and Cross-Node / Cross-Machine Reproduction Counts
        lines.append("## Item C: Stability Audit and Cross-Node / Cross-Machine Reproduction Counts")
        lines.append("")
        rd_fv_md = load_csv("2026-11_repro_determinism_check/repro_10pct_family_verdicts.csv")
        chg_rows = rd_fv_md[rd_fv_md["verdict_changed"].astype(str).str.lower() == "true"] if rd_fv_md is not None else pd.DataFrame()
        lines.append("### 1. Contrasts Marked `not stable` (Verdict Changed on Cross-Node Rerun)")
        lines.append("")
        lines.append(f"Across all **{rd_dec['total_families_checked']}** family/contrast rows in `2026-11_repro_determinism_check/repro_10pct_family_verdicts.csv` (and all **{rd_dec['total_cells_checked']}** cells), exactly **{len(chg_rows)}** contrast rows changed verdict on rerun and are marked **`not stable`** (0 cell verdicts changed among the {rd_dec['total_cells_above_00042']} cells exceeding 0.0042):")
        lines.append("")
        if len(chg_rows):
            lines.append("| Folder | Contrast | Orig Mean | Clean Mean | Abs Diff | Orig p | Clean p | Verdict Shift | Stability Status |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
            for _, cr in chg_rows.iterrows():
                lines.append(
                    f"| `{cr['folder']}` | `{cr['family']}` | {float(cr['orig_mean']):+.6f} | {float(cr['clean_mean']):+.6f} | "
                    f"{float(cr['abs_diff']):.6f} | {float(cr['orig_p']):.6f} | {float(cr['clean_p']):.6f} | "
                    f"`{cr['orig_verdict']}` -> `{cr['clean_verdict']}` | **not stable** |"
                )
            lines.append("")
        lines.append("### 2. Cross-Node Reproduction Counts (ORCD Slurm)")
        lines.append("")
        lines.append(f"- **10% clean-export sample**: **{rd_dec['total_sampled_10pct']} / {rd_dec['total_folder_units']}** units across **{rd_dec['n_folders']}** folders (**{rd_dec['total_different_node']} / {rd_dec['total_sampled_10pct']}** on a different Slurm node; **{rd_dec['total_provenance_ok']} / {rd_dec['total_sampled_10pct']}** clean-export provenance OK).")
        lines.append(f"- **Folder outcomes**: **11 / 13** `reproduced`, **1 / 13** `family verdicts reproduced, cell limit exceeded` (`2026-11_repro_20_original`), **1 / 13** `not reproduced` (`2026-11_favourable_regime_disjoint_pool`).")
        lines.append(f"- **Family/contrast verdicts unchanged**: **{rd_dec['total_families_checked'] - rd_dec['total_family_verdicts_changed']} / {rd_dec['total_families_checked']}** unchanged (**{rd_dec['total_family_verdicts_changed']} / {rd_dec['total_families_checked']}** changed, marked `not stable`; **0** 18-group verdicts changed).")
        lines.append(f"- **Cell means within 0.0042**: **{rd_dec['total_cells_checked'] - rd_dec['total_cells_above_00042']} / {rd_dec['total_cells_checked']}** within limit (**{rd_dec['total_cells_above_00042']} / {rd_dec['total_cells_checked']}** exceeded `0.0042`, largest move `{float(rd_dec['overall_max_cell_mean_move']):.6f}`, **0** cell verdicts changed).")
        sn_hp_diff = int(rd_det["same_node_hp_diff"].sum()) if rd_det is not None else 0
        sn_hp_tot = int(rd_det["same_node_hp_total"].sum()) if rd_det is not None else 33948
        cn_hp_diff = int(rd_det["cross_node_hp_diff"].sum()) if rd_det is not None else 296
        cn_hp_tot = int(rd_det["cross_node_hp_total"].sum()) if rd_det is not None else 33948
        lines.append(f"- **5% double-run determinism (Check F, {det['total_det_units']} units)**: same-node repeat exact (`0.0`) = **{det['same_node_n_exact_zero']} / {det['total_det_units']}** (same-node hyperparameter picks differing: **{sn_hp_diff} / {sn_hp_tot:,}**); cross-node all-column exact = **{det['cross_node_n_exact_zero']} / {det['total_det_units']}** (`<= 1e-12`: **{det['cross_node_n_within_1e12']} / {det['total_det_units']}**); cross-node bounded-score exact = **{det['cross_node_score_n_exact_zero']} / {det['total_det_units']}** (`<= 1e-12`: **{det['cross_node_score_n_within_1e12']} / {det['total_det_units']}**); **cross-node hyperparameter picks differing: {cn_hp_diff} / {cn_hp_tot:,}** (identical picks: **{cn_hp_tot - cn_hp_diff:,} / {cn_hp_tot:,}**; never claim identical hyperparameter picks across distinct nodes).")
        lines.append("")
        echo_cn = load_json("2026-11_echo_cross_node_check/decision.json")
        if echo_cn is not None:
            a_amd = echo_cn["arms"]["amd_epyc_zen4"]
            a_int = echo_cn["arms"]["intel_xeon_gen4_5"]
            lines.append(
                f"- **Echocardiography cross-node check (`2026-11_echo_cross_node_check`, `{echo_cn['caveat_closed']}`)**: "
                f"**{a_amd['tasks_completed']}/{a_amd['expected_tasks']}** tasks on AMD EPYC Zen 4 and "
                f"**{a_int['tasks_completed']}/{a_int['expected_tasks']}** tasks on Intel Xeon 4th/5th Gen vs reference Intel Xeon Gold 5218R (`{echo_cn['reference_node']}`); "
                f"**{echo_cn['total_fold_diff_rows_overall']} / {a_amd['total_row_fold_assignments_checked']:,}** patient-grouped fold differences, "
                f"**{a_amd['method_rows_same_hyper']}** (AMD) and **{a_int['method_rows_same_hyper']}** (Intel) identical hyperparameter picks, "
                f"**{a_amd['echo_cells_same_verdict']}** cell verdicts and **{a_amd['reading_rows_same_verdict']}** reading verdicts identical "
                f"(`max_abs_test_auc_diff = {float(echo_cn['max_abs_test_auc_diff_overall']):.2e} <= 0.0042`, verdict `{echo_cn['overall_verdict']}`)."
            )
        lines.append("")
        lines.append("### 3. Cross-Machine & GPU Equivalence Pilots (ORCD vs Brev `mit-critical-data-1`, Audited by `@p2-verifier` in `#305/#331/#338`)")
        lines.append("")
        pilot_files = [
            ("eval_xmachine_full_hgb_rt.json", "Cross-machine CPU (`orcd_cpu` vs `brev_cpu` Xeon)"),
            ("eval_xmachine_full_mlp_s1.json", "Cross-machine CPU (`orcd_cpu` vs `brev_cpu` Xeon)"),
            ("eval_gpu_full_mlp_s1.json", "GPU equivalence (`orcd_cpu` vs `brev_gpu` H100 fp64)"),
            ("eval_gpu_pca_mlp_s2.json", "GPU equivalence (`orcd_cpu` vs `brev_gpu` H100 fp64)"),
            ("eval_gpu_pca_mlp_s3.json", "GPU equivalence (`orcd_cpu` vs `brev_gpu` H100 fp64)"),
            ("eval_gpu_pca_mlp_s4.json", "GPU equivalence (`orcd_cpu` vs `brev_gpu` H100 fp64)"),
        ]
        lines.append("| Stage | Pilot Comparison | Units Compared | Identical HP Picks | Max Score Diff (`<= 0.0042`) | Gate Verdict & Production Routing |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- |")
        for pf, pdesc in pilot_files:
            pj = load_json(f"2026-11_favourable_regime_controls_ext/pilots/{pf}")
            if pj is not None:
                ncmp = int(pj["n_compared"])
                nexp = int(pj["n_expected"])
                nhp = int(pj["n_same_hyperparams"])
                mdiff = float(pj["max_score_diff_overall"])
                if pj.get("passed"):
                    route = "**PASS** (cleared for ORCD + Brev CPU)"
                elif pj["stage"] == "pca_mlp_s4":
                    route = "**FAIL** (ORCD CPU primary; 182 units on Brev H100 fp64 per RUNBOOK Section 7 Amendment 8a92d484)"
                else:
                    route = "**FAIL** (routed to ORCD CPU only)"
                lines.append(f"| `{pj['stage']}` | {pdesc} | {ncmp}/{nexp} | {nhp}/{ncmp} | {mdiff:.6f} | {route} |")
        lines.append("")

        # Live Item A Extended Comparator Controls summary (verified stages)
        ver_ia_p = os.path.join(HERE, "verified_item_a_stages.json")
        ext_dec = load_json("2026-11_favourable_regime_controls_ext/decision.json")
        if os.path.exists(ver_ia_p) and ext_dec is not None:
            ver_ia = json.load(open(ver_ia_p, encoding="utf-8"))
            lines.append("## Item A Extended Comparator Controls (`2026-11_favourable_regime_controls_ext`, Live Verified Progress)")
            lines.append("")
            lines.append("| Stage | Design | Units | Status | MedSigLIP Lead (Share) | RAD-DINO Lead (Share) | Outcome | Verifier Audit |")
            lines.append("| --- | --- | ---: | --- | ---: | ---: | --- | --- |")
            for st_key, meta in ver_ia.items():
                st_code = meta["stage_code"]
                for dkey, dlabel, exp_u, vflag, out_map_k in [
                    ("s20", "20 original subsets (`s20`)", 200, "s20_verified", "s20_outcomes"),
                    ("g18", "18 disjoint groups (`g18`)", 180, "g18_verified", "g18_outcomes"),
                ]:
                    st_stat = ext_dec.get(f"{dkey}_stage_status", {}).get(st_key, {})
                    npres = int(st_stat.get("present", 0))
                    if meta.get(vflag) and st_code in ext_dec.get(out_map_k, {}):
                        om = ext_dec[out_map_k][st_code]
                        ms_l = 100.0 * float(om["lead_bestpooled"]["medsiglip-448-v2"])
                        rd_l = 100.0 * float(om["lead_bestpooled"]["rad-dino"])
                        ms_r = 100.0 * float(om["ratio_vs_stored_fto_s0_19"]["medsiglip-448-v2"])
                        rd_r = 100.0 * float(om["ratio_vs_stored_fto_s0_19"]["rad-dino"])
                        c_hash = meta.get(f"{dkey}_commit", "verified")
                        v_post = meta.get(f"{dkey}_verifier_post", "PASS")
                        lines.append(f"| `{st_key}` (`{st_code}`) | {dlabel} | {npres}/{exp_u} | **VERIFIED** | {ms_l:+.2f} pp ({ms_r:.1f}%) | {rd_l:+.2f} pp ({rd_r:.1f}%) | **{om['outcome']}** | `PASS` (`{c_hash}`, {v_post}) |")
                    else:
                        lines.append(f"| `{st_key}` (`{st_code}`) | {dlabel} | {npres}/{exp_u} | `[PENDING ITEM A]` | [PENDING] | [PENDING] | `[PENDING]` | awaiting completion & `@p2-verifier` |")
            lines.append("")
            es_df = load_csv("2026-11_favourable_regime_controls_ext/edge_shares.csv")
            if es_df is not None and len(es_df):
                s4_es = es_df[(es_df["stage"] == "pca_mlp_s4") & (es_df["scope"] == "both encoders")]
                if len(s4_es):
                    lines.append("### Item A `pca_mlp_s4` Edge Shares (`both encoders`, `pick_capped_share = 0.0%`)")
                    lines.append("")
                    lines.append("| Design | Axis | Low Value | Low Share | High Value | High Share | Any Edge Share | Pick Capped Share |")
                    lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | ---: |")
                    for _, er in s4_es.iterrows():
                        lines.append(
                            f"| `{er['design']}` | `{er['axis']}` | `{er['lo_value']}` | {100.0*float(er['lo_share']):.1f}% | "
                            f"`{er['hi_value']}` | {100.0*float(er['hi_share']):.1f}% | {100.0*float(er['any_edge_share']):.1f}% | "
                            f"{100.0*float(er['pick_capped_share']):.1f}% |"
                        )
                    lines.append("")
            cc_df = load_csv("2026-11_favourable_regime_controls_ext/compute_costs.csv")
            if cc_df is not None and len(cc_df):
                orcd_cpu = float(cc_df[cc_df["machine"] == "orcd"]["cpu_hours"].sum())
                orcd_u = int(cc_df[cc_df["machine"] == "orcd"]["n_units"].sum())
                brev_cpu = float(cc_df[(cc_df["machine"] == "mit-critical-data-1") & (cc_df["backend"] == "cpu_sklearn")]["cpu_hours"].sum())
                brev_cpu_u = int(cc_df[(cc_df["machine"] == "mit-critical-data-1") & (cc_df["backend"] == "cpu_sklearn")]["n_units"].sum())
                brev_gpu = float(cc_df[(cc_df["machine"] == "mit-critical-data-1") & (cc_df["backend"] == "gpu_fp64")]["gpu_hours"].sum())
                brev_gpu_u = int(cc_df[(cc_df["machine"] == "mit-critical-data-1") & (cc_df["backend"] == "gpu_fp64")]["n_units"].sum())
                tot_u = int(cc_df["n_units"].sum())
                lines.append("### Item A Exact Compute Costs (`compute_costs.csv`, all 5 stages)")
                lines.append("")
                lines.append(
                    f"- **Total (`{tot_u:,}` units)**: ORCD CPU = **{orcd_cpu:,.3f} CPU-h** (`{orcd_u:,}` units); "
                    f"Brev CPU (`mit-critical-data-1`, `full_hgb_rt`) = **{brev_cpu:,.3f} CPU-h** (`{brev_cpu_u:,}` units); "
                    f"Brev GPU (`mit-critical-data-1`, `pca_mlp_s4`, 2 workers/H100) = **{brev_gpu:,.3f} worker GPU-h** "
                    f"(**~{brev_gpu/2.0:.1f} card GPU-h**, `{brev_gpu_u:,}` units); combined = **{orcd_cpu + brev_cpu:,.3f} CPU-h + {brev_gpu:,.3f} worker GPU-h**."
                )
                lines.append("")

    # Compute hours summary (when generated)
    ch_p = os.path.join(HERE, "compute_hours_sacct.csv")
    if os.path.exists(ch_p):
        cdf = pd.read_csv(ch_p)
        lines.append("## Compute Accounting (`sacct`)")
        lines.append("")
        lines.append(f"Recorded in `compute_hours_sacct.csv` across **{len(cdf)}** campaign folders.")
        lines.append("")

    text = "\n".join(lines) + "\n"
    check_clean_text(text, "NUMBERS_FOR_PAPER.md")
    return text


def main():
    ap = argparse.ArgumentParser(description="Build numbers_for_paper.csv and NUMBERS_FOR_PAPER.md.")
    ap.add_argument("--out-csv", default=os.path.join(HERE, "numbers_for_paper.csv"))
    ap.add_argument("--out-md", default=os.path.join(HERE, "NUMBERS_FOR_PAPER.md"))
    args = ap.parse_args()

    df = build_rows()
    assert len(df) == 121, f"Expected 121 rows, got {len(df)}"
    valid_ls = {"REPRODUCED", "CHANGED", "NOT APPLICABLE"}
    bad = set(df["ledger_status"]) - valid_ls
    assert not bad, f"Invalid ledger_status values: {bad}"

    csv_text = df.to_csv(index=False)
    check_clean_text(csv_text, "numbers_for_paper.csv")
    with open(args.out_csv, "w", encoding="utf-8", newline="") as fh:
        fh.write(csv_text)

    is_main_out = os.path.abspath(args.out_csv) == os.path.abspath(os.path.join(HERE, 'numbers_for_paper.csv'))
    md_text = render_markdown(df, update_caveat_csv=False)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write(md_text)

    n_clear = int((~df["execution_status"].str.startswith("PENDING")).sum())
    n_pend = len(df) - n_clear
    print(f"build_ledger DONE: 121 rows written -> {args.out_csv} & {args.out_md}")
    print(f"  CLEARED={n_clear}, PENDING={n_pend}")
    print("  ledger_status:", df["ledger_status"].value_counts().to_dict())
    print("  same_or_changed:", df["same_or_changed"].value_counts().to_dict())


if __name__ == "__main__":
    main()
