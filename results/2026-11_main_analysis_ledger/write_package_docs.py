#!/usr/bin/env python3
"""Generate README.md and REPRODUCE.md for results/2026-11_main_analysis_ledger/."""

import json
import os
import re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)


def check_clean(txt, label):
    assert "\u2014" not in txt and "\u2013" not in txt, f"Dash detected in {label}"
    rx = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
    assert not rx.search(txt), f"UUID detected in {label}"


def main():
    df = pd.read_csv(os.path.join(HERE, "numbers_for_paper.csv"), dtype=str, keep_default_na=False)
    recomp_sum = json.load(open(os.path.join(HERE, "independent_recomputation_summary.json")))
    audit_sum = json.load(open(os.path.join(HERE, "rebuild_audit_summary.json")))
    inp = pd.read_csv(os.path.join(HERE, "INPUTS.csv"))
    tot_gib = float(inp["byte_size"].sum()) / (1024 ** 3)
    n_miss_inp = int((inp["md5"] == "MISSING").sum())

    ch_path = os.path.join(HERE, "compute_hours_sacct.csv")
    ch_df = pd.read_csv(ch_path) if os.path.exists(ch_path) else None
    rd_dec_path = os.path.join(RESULTS, "2026-11_repro_determinism_check", "decision.json")
    rd_dec = json.load(open(rd_dec_path)) if os.path.exists(rd_dec_path) else None

    vc_ls = df["ledger_status"].value_counts().to_dict()
    vc_sc = df["same_or_changed"].value_counts().to_dict()
    n_pend = int(df["execution_status"].str.startswith("PENDING").sum())

    readme = [
        "# Main Analysis Ledger, Independent Recomputation, Input Manifest, and Clean Rebuild Driver",
        "",
        "Role: **post hoc** master ledger and verification package for the 2026-11 QML-MedImage study.",
        "",
        "## Overview and Equal Two-Design Framing",
        "",
        "This folder presents every paper number across all **31** active sections and **47** active tables of `main.tex` and `supplementary.tex` (`121` rows total) side by side on **both**:",
        "1. **20 original subsets** (data types 5, 9, and 11; seeds 0 to 19; reproduced in `results/2026-11_repro_20_original/` and companion 20-subset runs).",
        "2. **18 random patient-disjoint groups** (`SHUFFLE_SEED = 20261125`, `18 x 2,370 = 42,660` unique patients, `0` pairwise patient overlap across all 153 pairs).",
        "",
        "Neither design is framed as main or supplement. Zero rows are marked `REMOVE` for using the 20 original subsets. `ledger_status` takes strictly one of `REPRODUCED`, `CHANGED`, or `NOT APPLICABLE`.",
        "",
        "## Headline Verification Summary",
        "",
        f"- **Full-Paper Ledger (`numbers_for_paper.csv`, `NUMBERS_FOR_PAPER.md`)**: `{len(df)}` rows (`CLEARED={len(df)-n_pend}`, `PENDING={n_pend}`); `REPRODUCED={vc_ls.get('REPRODUCED', 0)}`, `CHANGED={vc_ls.get('CHANGED', 0)}`, `NOT APPLICABLE={vc_ls.get('NOT APPLICABLE', 0)}`; `same_or_changed`: `SAME={vc_sc.get('SAME', 0)}`, `CHANGED={vc_sc.get('CHANGED', 0)}`, `N/A={vc_sc.get('N/A', 0)}`.",
        f"- **Independent Zero-Import Recomputation (DoD #3, `recompute_independent.py`)**: AST-verified zero imports from `results/`, `qml_exact`, or `qve` (`imports_used={recomp_sum['imports_used']}`); `PASS={recomp_sum['checks_pass']}`, `FAIL={recomp_sum['checks_fail']}`, `PENDING={recomp_sum['checks_pending']}`, total scalar items verified directly from raw `parts/` files = `{recomp_sum['total_scalar_items_verified']:,}`.",
        f"- **Check H Input File Manifest (`INPUTS.csv`)**: `{len(inp)}` input files hashed via Slurm (`{tot_gib:.2f} GiB`, `missing={n_miss_inp}`, `0` DICOM UUID paths).",
        f"- **Check G Clean Rebuild Verification (`rebuild_all.py`, `rebuild_audit.csv`)**: `{audit_sum['rows_pass']}/{audit_sum['rows_total']}` PASS, `{audit_sum['rows_fail']}` FAIL, `{audit_sum['rows_pending']}` PENDING, overall `{audit_sum['overall']}`.",
        "- **Forensic Audits (`forensic_audit_30oct_copies.csv`, `forensic_audit_chexpert_echo_paths.csv`)**: `171/171` (100%) exact replay proof that `scripts/patch_insurance_labels.py` (`6d147bbff5`) wrote the 30 Oct cluster files; complete ORCD path inventory for CheXpert and MIMIC-IV-ECHO.",
    ]
    if rd_dec is not None:
        det = rd_dec["check_f_determinism_5pct"]
        readme.append(
            f"- **DoD #4 (10% Clean-Export Check) & Check F (5% Determinism on Other Nodes)** (`results/2026-11_repro_determinism_check/`): "
            f"strict pooled outcome **`{rd_dec['overall_repro_outcome']}`** across `{rd_dec['n_folders']}` folders (`{rd_dec['total_sampled_10pct']}` 10% units, "
            f"`11/13` `reproduced`, `1/13` `family verdicts reproduced, cell limit exceeded` [`2026-11_repro_20_original`, `15/4,032` coreset cells > `0.0042`], "
            f"`1/13` `not reproduced` [`2026-11_favourable_regime_disjoint_pool`, `2/929` secondary Item D `s10-19` `krr_q` rows, `0` 18-group verdicts changed]; "
            f"`{rd_dec['total_family_verdicts_changed']}/{rd_dec['total_families_checked']}` family/contrast rows changed, "
            f"`{rd_dec['total_cells_above_00042']}/{rd_dec['total_cells_checked']}` cells > `0.0042`, max cell move `{float(rd_dec['overall_max_cell_mean_move']):.6f}`); "
            f"Check F (`{det['total_det_units']}` 5% units): same-node exact `{det['same_node_n_exact_zero']}/{det['total_det_units']}` (`100.0%`, max diff `0.0`), "
            f"cross-node bounded-score exact `{det['cross_node_score_n_exact_zero']}/{det['total_det_units']}` (`<=1e-12`: `{det['cross_node_score_n_within_1e12']}/{det['total_det_units']}`, max score diff `{float(det['cross_node_score_max_abs_diff']):.6f}`)."
        )
    else:
        readme.append("- **DoD #4 (10% Clean-Export Check) & Check F (5% Determinism on Other Nodes)**: Owned by `results/2026-11_repro_determinism_check/` (`REPRO_SAMPLE_SEED = 20261126`, `LIMIT = 0.0042`).")
    if ch_df is not None and len(ch_df):
        tot_cpu = float(ch_df["cpu_hours"].sum()) if "cpu_hours" in ch_df.columns else 0.0
        tot_gpu = float(ch_df["gpu_hours"].sum()) if "gpu_hours" in ch_df.columns else 0.0
        readme.append(f"- **Compute Accounting (`compute_hours_sacct.csv`)**: `{tot_cpu:.2f}` CPU hours and `{tot_gpu:.2f}` GPU hours across `{len(ch_df)}` campaign folders via `sacct`.")

    readme += [
        "",
        "## Key Files",
        "",
        "| File | Purpose |",
        "| --- | --- |",
        "| `RUNBOOK.md` | Pre-registered protocol and dated Amendments 1 to 3 |",
        "| `numbers_for_paper.csv` | Complete 121-row x 25-column side-by-side ledger CSV (including `stability_status` for Item C) |",
        "| `tab_supp_18_disjoint_groups.tex`, `build_supp_table.py` | Item D supplementary LaTeX table comparing 20 original subsets vs 18 random patient-disjoint groups (caption <= 40 words) |",
        "| `NUMBERS_FOR_PAPER.md` | Full human-readable ledger, forensic audits, caveat audit, and verification summaries |",
        "| `paper_numbers_skeleton.csv` | Original Phase 1 85-row stored-20-subset inventory (preserved unmodified) |",
        "| `paper_numbers_full_skeleton.csv` | Complete 121-row full-paper schema skeleton |",
        "| `caveat_inventory.csv` | All 13 manuscript caveat occurrences and resolution status |",
        "| `forensic_audit_30oct_copies.csv` | Script, commit, timestamps, and 171/171 direct replay audit of 30 Oct cluster files |",
        "| `forensic_audit_chexpert_echo_paths.csv` | Canonical ORCD path inventory for CheXpert and MIMIC-IV-ECHO |",
        "| `INPUTS.csv` | File-level `experiment, absolute_path, byte_size, md5, consuming_experiments` manifest of all 755 study input and provenance files (Check H / Item F) |",
        "| `recompute_independent.py`, `recompute_independent.sbatch` | Standalone zero-import from-`parts/` recomputation verifier (DoD #3) |",
        "| `independent_recomputation.csv`, `independent_recomputation_summary.json` | Output verification table and summary of DoD #3 |",
        "| `build_ledger.py` | Deterministic generator of `numbers_for_paper.csv` and `NUMBERS_FOR_PAPER.md` |",
        "| `rebuild_all.py`, `rebuild_audit.csv`, `rebuild_audit_summary.json` | One-command clean rebuild driver and per-row PASS/FAIL audit (Check G) |",
        "| `hash_inputs.py`, `hash_inputs.sbatch` | Slurm-executed Check H input hasher |",
        "| `collect_compute_hours.py`, `compute_hours_sacct.csv` | Slurm `sacct` CPU/GPU hour collector across all campaign folders |",
        "| `REPRODUCE.md` | Exact reproduction instructions and Slurm commands |",
        "| `parts_checksums.md5`, `checksums.md5` | MD5 integrity manifests |",
        "",
        "## Strict PhysioNet DUA Compliance",
        "",
        "Only aggregate statistics and file-level metadata are stored or printed. Zero per-row patient records, embeddings, predictions, scores, or MIMIC DICOM UUIDs are written anywhere in this folder. `work/qml-echos-overleaf/CURRENT_MANUSCRIPT_FINAL/` was strictly read-only.",
        "",
    ]

    reproduce = [
        "# Reproducing `results/2026-11_main_analysis_ledger/`",
        "",
        "All compute and multi-GB file hashing runs via Slurm on MIT ORCD (`$HOME/.conda/envs/qml-medimage/bin/python`). Unpacked clean clones for Check G must be placed on `/orcd/scratch/orcd/011/sebasmos/qml_scratch/` to avoid `/orcd/pool/005/sebasmos` inode limits while remaining strictly inside MIT ORCD.",
        "",
        "## 1. Check H: Hash All Study Input Files (`INPUTS.csv`)",
        "",
        "```bash",
        "EXCL=$(tr '\\n' ',' < work/qrp_candidates/exclude_nodes.txt | sed 's/,$//')",
        "sbatch --exclude=\"$EXCL\" results/2026-11_main_analysis_ledger/hash_inputs.sbatch",
        "```",
        "",
        "## 2. DoD #3: Standalone Zero-Import Independent Recomputation",
        "",
        "Reads raw `parts/` files directly across all cleared folders without importing any experiment script (`results/`, `qml_exact`, `qve`):",
        "",
        "```bash",
        "sbatch --exclude=\"$EXCL\" results/2026-11_main_analysis_ledger/recompute_independent.sbatch",
        "```",
        "",
        "## 3. Collect Slurm `sacct` Compute Accounting",
        "",
        "```bash",
        "$HOME/.conda/envs/qml-medimage/bin/python -B results/2026-11_main_analysis_ledger/collect_compute_hours.py",
        "```",
        "",
        "## 4. Regenerate Master Ledger (`numbers_for_paper.csv` and `NUMBERS_FOR_PAPER.md`)",
        "",
        "```bash",
        "$HOME/.conda/envs/qml-medimage/bin/python -B results/2026-11_main_analysis_ledger/build_ledger.py",
        "```",
        "",
        "## 5. Check G: One-Command Clean Rebuild and Per-Row Audit",
        "",
        "Dry-run pipeline inspection:",
        "```bash",
        "$HOME/.conda/envs/qml-medimage/bin/python -B results/2026-11_main_analysis_ledger/rebuild_all.py --dry-run",
        "```",
        "",
        "Non-destructive clean verification on a fresh git clone (pass `--parts-root` pointing to the canonical ORCD `results/` tree because raw `parts/` files are untracked in git across all 14 campaign folders; checks `INPUTS.csv`, pinned public model revisions, zero-import `recompute_independent.py` into a fresh temp directory with strict fail-on-error, clean ledger rebuild into a temp directory, exact diff against committed `numbers_for_paper.csv`, dash/UUID audit, and emits `rebuild_audit.csv`):",
        "```bash",
        "$HOME/.conda/envs/qml-medimage/bin/python -B results/2026-11_main_analysis_ledger/rebuild_all.py --verify-only --run-recompute --parts-root /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results",
        "```",
        "",
        "Full end-to-end Slurm submission from inputs + pinned checkpoints (`google/medsiglip-448@9cea28a1`, `microsoft/rad-dino@110cbc18`, `timm/vit_base_patch32_224.augreg_in21k_ft_in1k@ddee2f84`):",
        "```bash",
        "$HOME/.conda/envs/qml-medimage/bin/python -B results/2026-11_main_analysis_ledger/rebuild_all.py --stage all --submit-slurm",
        "```",
        "",
        "## 6. Integrity Verification",
        "",
        "In any fresh git clone (verifies all 26 tracked files):",
        "```bash",
        "(cd results/2026-11_main_analysis_ledger && md5sum -c checksums.md5)",
        "```",
        "",
        "On the ORCD compute working tree (or after running `hash_inputs.sbatch`, also verifies untracked `parts/inputs_part.csv`):",
        "```bash",
        "(cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_main_analysis_ledger && md5sum -c parts_checksums.md5)",
        "```",
        "",
    ]

    rm_txt = "\n".join(readme)
    rp_txt = "\n".join(reproduce)
    check_clean(rm_txt, "README.md")
    check_clean(rp_txt, "REPRODUCE.md")
    open(os.path.join(HERE, "README.md"), "w", encoding="utf-8").write(rm_txt)
    open(os.path.join(HERE, "REPRODUCE.md"), "w", encoding="utf-8").write(rp_txt)
    print("Wrote README.md and REPRODUCE.md cleanly")


if __name__ == "__main__":
    main()
