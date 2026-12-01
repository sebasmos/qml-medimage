#!/usr/bin/env python3
"""Aggregate production parts/ for results/2026-11_elixr_coreset_repro/.

Reads parts/ ONLY and NEVER reads smoke/.
Handles both pre-registered outcomes cleanly:
- If parts/verify_summary.json has gate_status == MISMATCH: packages verification metrics and records Step 3 skipped.
- If gate_status == VERIFIED: validates full pool extraction + 20-seed DeepCore selection parts and packages all outputs.

Strict PhysioNet DUA compliance: aggregate summaries and file hashes only.
"""
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
WORK = os.path.join(REPO, "work", "elixr_maps")
REF_DIR = os.path.join(WORK, "ref_clip_biomed")

INPUT_FILES = [
    (
        "elixr_c_saved_model_pb",
        "/orcd/pool/006/lceli_shared/models/hf/hub/models--google--cxr-foundation/snapshots/"
        "e5af8ea44a17bad5504f7e485388d6b05786860f/elixr-c-v2-pooled/saved_model.pb",
        "google/cxr-foundation@e5af8ea44a17bad5504f7e485388d6b05786860f",
    ),
    (
        "elixr_c_variables_index",
        "/orcd/pool/006/lceli_shared/models/hf/hub/models--google--cxr-foundation/snapshots/"
        "e5af8ea44a17bad5504f7e485388d6b05786860f/elixr-c-v2-pooled/variables/variables.index",
        "google/cxr-foundation@e5af8ea44a17bad5504f7e485388d6b05786860f",
    ),
    (
        "ref_clip_biomed_s0_type9",
        os.path.join(REF_DIR, "clip-biomed-embeddings/20-seeds/seed_0/data_type9_n2371.parquet"),
        "MITCriticalData/qml-mimic-cxr-embeddings@106e53ce3d31093ad26930f8ec352c355d69d33f",
    ),
    (
        "ref_clip_biomed_s0_type11",
        os.path.join(REF_DIR, "clip-biomed-embeddings/20-seeds/seed_0/data_type11_n2371.parquet"),
        "MITCriticalData/qml-mimic-cxr-embeddings@106e53ce3d31093ad26930f8ec352c355d69d33f",
    ),
    (
        "coreset_orig_meta_csv",
        os.path.join(REPO, "work", "s5_scale", "orig_meta.csv"),
        "work/s5_scale/orig_meta.csv (bit-identical to coreset-selection-inputs/sibjid_gender_insurance_has_pathology.csv)",
    ),
    (
        "pool_rad_dino_npz",
        os.path.join(REPO, "work", "s5_scale", "pool_rad-dino.npz"),
        "canonical 42,837-patient pool index and insurance labels",
    ),
    (
        "labels_npz",
        os.path.join(REPO, "work", "s5_scale", "labels.npz"),
        "canonical study-level CheXpert has_pathology labels",
    ),
    (
        "mimic_cxr_metadata_csv_gz",
        "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz",
        "MIMIC-CXR-JPG 2.0.0 metadata",
    ),
]


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path, text):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path, df):
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def safe_wilcoxon_greater(diffs):
    arr = np.asarray(diffs, dtype=np.float64)
    if np.allclose(arr, 0.0):
        return 1.0
    try:
        res = wilcoxon(arr, alternative="greater")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def classify_deepcore_arm(summary_by_method):
    verdicts = {}
    for method, st in summary_by_method.items():
        mean_in = st["mean_overlap_in_split"]
        mean_ch = st["mean_chance_in_split"]
        diff_ch = mean_in - mean_ch
        diff_oth = st["mean_same_minus_other_in_split"]
        p_ch = st["wilcoxon_p_gt_chance_in_split"]
        p_oth = st["wilcoxon_p_gt_other_in_split"]
        if mean_in >= 0.50 and diff_ch > 0 and diff_oth > 0 and p_ch < 0.05 and p_oth < 0.05:
            verdicts[method] = "EXACT_OR_HIGH_REPRO"
        elif diff_ch >= 0.02 and diff_oth > 0 and p_ch < 0.05 and p_oth < 0.05:
            verdicts[method] = "PARTIAL_ABOVE_CHANCE"
        else:
            verdicts[method] = "AT_CHANCE"
    return verdicts


def main():
    vpath = os.path.join(PARTS, "verify_summary.json")
    vcsv = os.path.join(PARTS, "verify_by_source.csv")
    if not os.path.exists(vpath) or not os.path.exists(vcsv):
        raise RuntimeError("Missing Step 2 verification outputs in parts/")

    verify = json.load(open(vpath))
    df_ver = pd.read_csv(vcsv)
    atomic_write_csv(os.path.join(HERE, "verification_summary.csv"), df_ver)

    # Record input hashes (safe metadata only, zero MIMIC row IDs)
    in_rows = []
    for key, fpath, note in INPUT_FILES:
        if os.path.exists(fpath):
            in_rows.append(
                {
                    "input_key": key,
                    "basename": os.path.basename(fpath),
                    "bytes": int(os.path.getsize(fpath)),
                    "md5": file_md5(fpath),
                    "source_note": note,
                }
            )
    atomic_write_csv(os.path.join(HERE, "input_hashes.csv"), pd.DataFrame(in_rows))

    gate = verify["gate_status"]
    pooled = verify["pooled_unique"]

    decision = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": "post hoc",
        "model_repo": verify["model_repo"],
        "model_revision": verify["model_revision"],
        "dataset_repo": verify["dataset_repo"],
        "dataset_revision": verify["dataset_revision"],
        "verification_gate_status": gate,
        "verification_gate_checks": verify["gate_checks"],
        "verification_pooled_unique": pooled,
        "step3_executed": False,
    }

    md_lines = [
        "# ELIXR-C Verification and Conditional DeepCore Selection Summary (post hoc)",
        "",
        "Source: production `parts/` only (`smoke/` is never read). Strict PhysioNet DUA: aggregate metrics only.",
        "",
        "## Step 2 Verification Against Stored `clip-biomed-embeddings/`",
        "",
        f"- Model: `{verify['model_repo']}` @ `{verify['model_revision']}` (`elixr-c-v2-pooled`, shape `8 x 8 x 1376`).",
        f"- Reference: `{verify['dataset_repo']}` @ `{verify['dataset_revision']}` (`seed_0` Type 9 and Type 11 parquets).",
        f"- Pre-registered gate status: **`{gate}`**.",
        "",
        "| Source | Stored rows | JPG found | Verified | Non-finite | Min cos | p05 cos | Median cos | Mean cos | p95 cos | Max cos | Share > 0.99 | Share > 0.999 | Mean rel L2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_ver.iterrows():
        md_lines.append(
            f"| `{r['source']}` | {int(r['n_total_stored'])} | {int(r['n_jpg_found'])} | "
            f"{int(r['n_verified'])} | {int(r['n_nonfinite'])} | {r['min_cosine']:.6f} | "
            f"{r['p05_cosine']:.6f} | {r['median_cosine']:.6f} | {r['mean_cosine']:.6f} | "
            f"{r['p95_cosine']:.6f} | {r['max_cosine']:.6f} | {r['share_gt_0_99']:.6f} | "
            f"{r['share_gt_0_999']:.6f} | {r['mean_rel_l2_diff']:.6f} |"
        )
    md_lines.append("")

    if gate != "VERIFIED":
        decision["deepcore_verdict"] = "SKIPPED_VERIFY_MISMATCH"
        md_lines.extend(
            [
                "## Step 3 Conditional DeepCore Selection",
                "",
                "- **Not executed**: Step 2 verification returned `MISMATCH`, so full ELIXR-C extraction and DeepCore selection were skipped per the pre-registered RUNBOOK gate.",
                "",
            ]
        )
        atomic_write_json(os.path.join(HERE, "decision.json"), decision)
        atomic_write_text(os.path.join(HERE, "summary.md"), "\n".join(md_lines))
        print(json.dumps({"gate": gate, "step3_executed": False}, indent=2))
        return

    # Step 3 VERIFIED path: validate pool assembly and DeepCore parts
    pool_sum_path = os.path.join(PARTS, "pool_extract_summary.json")
    if not os.path.exists(pool_sum_path):
        raise RuntimeError("Gate is VERIFIED but parts/pool_extract_summary.json is missing.")
    pool_sum = json.load(open(pool_sum_path))
    decision["step3_executed"] = True
    decision["pool_extract_summary"] = pool_sum

    all_seed_rows = []
    arm_summaries = {}
    arm_pairwise = {}
    arms_present = []
    for arm in ("fixed_split_42", "per_seed_split"):
        arm_files = [
            os.path.join(PARTS, f"dc_{arm}_{m}_s{s:02d}.json")
            for m in ("GradMatch", "Uncertainty")
            for s in range(20)
        ]
        if arm == "fixed_split_42":
            missing = [f for f in arm_files if not os.path.exists(f)]
            if missing:
                raise RuntimeError(f"Missing {len(missing)} primary DeepCore parts (first: {missing[0]})")
        else:
            if not all(os.path.exists(f) for f in arm_files):
                continue
        arms_present.append(arm)
        arm_rows = [json.load(open(f)) for f in arm_files]
        all_seed_rows.extend(arm_rows)

        pw_path = os.path.join(PARTS, f"dc_{arm}_pairwise.json")
        if os.path.exists(pw_path):
            arm_pairwise[arm] = json.load(open(pw_path))

        arm_summaries[arm] = {}
        for m in ("GradMatch", "Uncertainty"):
            sub = [r for r in arm_rows if r["method"] == m]
            ov_st = np.array([r["overlap_same_seed_over_stored"] for r in sub])
            ch_st = np.array([r["chance_overlap_over_stored"] for r in sub])
            ov_in = np.array([r["overlap_same_seed_in_split"] for r in sub])
            ch_in = np.array([r["chance_overlap_in_split"] for r in sub])
            oth_st = np.array([r["mean_other_seed_overlap_over_stored"] for r in sub])
            oth_in = np.array([r["mean_other_seed_overlap_in_split"] for r in sub])
            j_all = np.array([r["jaccard_same_seed_overall"] for r in sub])
            j_in = np.array([r["jaccard_same_seed_in_split"] for r in sub])
            p_up = np.array([r["hypergeom_p_upper"] for r in sub])
            st_in_tr = np.array([r["share_stored_in_train_split"] for r in sub])
            sel_priv = np.array([r["selected_private_rate"] for r in sub])
            sto_priv = np.array([r["stored_private_rate"] for r in sub])
            sel_path = np.array([r["selected_has_pathology_rate"] for r in sub])
            sto_path = np.array([r["stored_has_pathology_rate"] for r in sub])

            pw_m = arm_pairwise.get(arm, {}).get("methods", {}).get(m, {})
            arm_summaries[arm][m] = {
                "arm": arm,
                "method": m,
                "type_id": 9 if m == "GradMatch" else 11,
                "n_seeds": len(sub),
                "mean_n_selected": float(np.mean([r["n_selected"] for r in sub])),
                "mean_n_stored_raw": float(np.mean([r["n_stored_seed_raw"] for r in sub])),
                "mean_share_stored_in_train_split": float(st_in_tr.mean()),
                "mean_overlap_over_stored": float(ov_st.mean()),
                "sd_overlap_over_stored": float(ov_st.std(ddof=1)),
                "min_overlap_over_stored": float(ov_st.min()),
                "median_overlap_over_stored": float(np.median(ov_st)),
                "max_overlap_over_stored": float(ov_st.max()),
                "mean_chance_over_stored": float(ch_st.mean()),
                "mean_overlap_in_split": float(ov_in.mean()),
                "sd_overlap_in_split": float(ov_in.std(ddof=1)),
                "min_overlap_in_split": float(ov_in.min()),
                "median_overlap_in_split": float(np.median(ov_in)),
                "max_overlap_in_split": float(ov_in.max()),
                "mean_chance_in_split": float(ch_in.mean()),
                "mean_ratio_to_chance": float((ov_in / ch_in).mean()),
                "mean_other_seed_overlap_over_stored": float(oth_st.mean()),
                "mean_other_seed_overlap_in_split": float(oth_in.mean()),
                "mean_same_minus_other_in_split": float((ov_in - oth_in).mean()),
                "mean_jaccard_overall": float(j_all.mean()),
                "mean_jaccard_in_split": float(j_in.mean()),
                "n_seeds_hypergeom_p_lt_0_05": int(np.sum(p_up < 0.05)),
                "n_seeds_hypergeom_p_lt_0_0025_bonf": int(np.sum(p_up < 0.05 / 20.0)),
                "wilcoxon_p_gt_chance_in_split": safe_wilcoxon_greater(ov_in - ch_in),
                "wilcoxon_p_gt_other_in_split": safe_wilcoxon_greater(ov_in - oth_in),
                "mean_selected_private_rate": float(sel_priv.mean()),
                "mean_stored_private_rate": float(sto_priv.mean()),
                "mean_selected_has_pathology_rate": float(sel_path.mean()),
                "mean_stored_has_pathology_rate": float(sto_path.mean()),
                "new_seed_to_seed_jaccard": pw_m.get("new_pairwise_jaccard_mean"),
                "stored_seed_to_seed_jaccard": pw_m.get("stored_pairwise_jaccard_mean"),
                "new_union_20_seeds_n": pw_m.get("new_union_20_seeds_n"),
                "stored_union_20_seeds_n": pw_m.get("stored_union_20_seeds_n"),
            }

    df_per_seed = pd.DataFrame(all_seed_rows).sort_values(["arm", "method", "seed"]).reset_index(drop=True)
    atomic_write_csv(os.path.join(HERE, "deepcore_per_seed.csv"), df_per_seed)

    sum_rows = []
    for arm in arms_present:
        for m in ("GradMatch", "Uncertainty"):
            sum_rows.append(arm_summaries[arm][m])
    df_dc_sum = pd.DataFrame(sum_rows)
    atomic_write_csv(os.path.join(HERE, "deepcore_summary.csv"), df_dc_sum)

    verdicts_primary = classify_deepcore_arm(arm_summaries["fixed_split_42"])
    decision["arms_executed"] = arms_present
    decision["deepcore_summary"] = arm_summaries
    decision["deepcore_pairwise"] = arm_pairwise
    decision["deepcore_verdict_by_method_primary"] = verdicts_primary
    if all(v == "EXACT_OR_HIGH_REPRO" for v in verdicts_primary.values()):
        overall_dc = "EXACT_OR_HIGH_REPRO"
    elif any(v in ("EXACT_OR_HIGH_REPRO", "PARTIAL_ABOVE_CHANCE") for v in verdicts_primary.values()):
        overall_dc = "PARTIAL_ABOVE_CHANCE"
    else:
        overall_dc = "AT_CHANCE"
    decision["deepcore_verdict"] = overall_dc

    md_lines.extend(
        [
            "## Step 3 Full Pool Extraction (`Pool V`)",
            "",
            f"- Pool: `{pool_sum['pool_name']}` (`{pool_sum['n_rows']}` unique patients/images, shape `({pool_sum['n_rows']}, 8, 8, 1376)` `float32`, `{pool_sum['n_nonfinite']}` non-finite rows).",
            f"- Pool prevalence: `Private` = `{pool_sum['pool_private_rate']:.4f}`, `has_pathology` = `{pool_sum['pool_has_pathology_rate']:.4f}`.",
            f"- Assembled array cross-check on `seed_0` overlapping rows (`n = {pool_sum['assembled_cross_check_s0_overlap']['n_verified']}`): `median_cosine = {pool_sum['assembled_cross_check_s0_overlap']['median_cosine']:.6f}`, `mean_cosine = {pool_sum['assembled_cross_check_s0_overlap']['mean_cosine']:.6f}`, `share_gt_0_99 = {pool_sum['assembled_cross_check_s0_overlap']['share_gt_0_99']:.6f}` (`{pool_sum['assembled_cross_check_gate']}`).",
            "",
            "## Step 3 DeepCore Selection Overlap vs Stored 20-Seed ID Lists",
            "",
            f"- Primary arm (`fixed_split_42`) pre-registered verdict: **`{overall_dc}`** (`GradMatch`: `{verdicts_primary['GradMatch']}`, `Uncertainty`: `{verdicts_primary['Uncertainty']}`).",
            "",
            "| Arm | Method | Type | Seeds | Mean N sel | Stored in train | Mean ov (stored) | Chance (stored) | Mean ov (in-split) | Chance (in-split) | Ratio | Other-seed ov (in-split) | Wilcoxon p (>chance) | Wilcoxon p (>other) | New vs stored Jaccard |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, r in df_dc_sum.iterrows():
        j_pair = (
            f"{r['new_seed_to_seed_jaccard']:.4f} vs {r['stored_seed_to_seed_jaccard']:.4f}"
            if pd.notna(r["new_seed_to_seed_jaccard"])
            else "n/a"
        )
        md_lines.append(
            f"| `{r['arm']}` | `{r['method']}` | {int(r['type_id'])} | {int(r['n_seeds'])} | "
            f"{r['mean_n_selected']:.1f} | {r['mean_share_stored_in_train_split']:.4f} | "
            f"{r['mean_overlap_over_stored']:.4f} | {r['mean_chance_over_stored']:.4f} | "
            f"{r['mean_overlap_in_split']:.4f} | {r['mean_chance_in_split']:.4f} | "
            f"{r['mean_ratio_to_chance']:.3f}x | {r['mean_other_seed_overlap_in_split']:.4f} | "
            f"{r['wilcoxon_p_gt_chance_in_split']:.4g} | {r['wilcoxon_p_gt_other_in_split']:.4g} | {j_pair} |"
        )
    md_lines.append("")

    atomic_write_json(os.path.join(HERE, "decision.json"), decision)
    atomic_write_text(os.path.join(HERE, "summary.md"), "\n".join(md_lines))
    print(json.dumps({"gate": gate, "step3_executed": True, "deepcore_verdict": overall_dc}, indent=2))


if __name__ == "__main__":
    main()
