#!/usr/bin/env python3
"""Check G: One-command clean rebuild and verification driver for the 2026-11 study.

Orchestrates the end-to-end pipeline from raw PhysioNet inputs and pinned public
model revisions:
  - google/medsiglip-448 @ 9cea28a1
  - microsoft/rad-dino @ 110cbc18
  - timm/vit_base_patch32_224.augreg_in21k_ft_in1k @ ddee2f84
through:
  Stage 1 (inputs):      Verify all input files in INPUTS.csv (byte size + optional MD5)
  Stage 2 (extract):     Step 0 provenance + pool coverage + ViT-B/32 pool rebuild
  Stage 3 (experiments): All production compute stages across BOTH designs
                         (20 original subsets AND 18 random patient-disjoint groups)
                         plus Check F / DoD #4 determinism & 10% clean-export check
  Stage 4 (aggregate):   Run production aggregators across all cleared folders
  Stage 5 (recompute):   Run standalone zero-import recompute_independent.py (DoD #3)
  Stage 6 (ledger):      Run build_ledger.py to regenerate numbers_for_paper.csv
                         and NUMBERS_FOR_PAPER.md into a clean audit directory
  Stage 7 (verify):      Emit per-row PASS/FAIL rebuild_audit.csv covering all 121 rows

Modes:
  --dry-run            Print exact stage commands and verify script/input presence only.
  --verify-only        Execute non-destructive verification (inputs byte-size & revision
                       check, zero-import recompute_independent.py, clean ledger rebuild
                       to a temp audit dir, byte/value diff vs committed ledger, dash/DUA
                       checks, and emit rebuild_audit.csv). Safe on a fresh clone!
  --stage <stage>      Run one stage or 'all' (inputs, extract, experiments, aggregate,
                       recompute, ledger, verify, all).
  --submit-slurm       For Slurm stages (inputs/extract/experiments/aggregate/recompute),
                       submit Slurm jobs with --requeue and --exclude.
  --verify-md5         During verify, also verify MD5 hashes of INPUTS.csv (run via Slurm!).

Strict PhysioNet DUA: aggregates and file metadata only. Zero per-row data or UUIDs.
Zero em dashes or en dashes.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
PY = os.environ.get("QML_PYTHON", os.path.expanduser("~/.conda/envs/qml-medimage/bin/python"))

PINNED_MODELS = [
    ("medsiglip-v2", "google/medsiglip-448", "9cea28a1"),
    ("rad-dino", "microsoft/rad-dino", "110cbc18"),
    ("vit-patch32-cls", "timm/vit_base_patch32_224.augreg_in21k_ft_in1k", "ddee2f84"),
]

# Ordered pipeline manifest covering BOTH designs (20 original subsets & 18 random groups)
PIPELINE_FOLDERS = [
    {
        "stage": "extract",
        "folder": "2026-11_pool_coverage",
        "design": "pool_census",
        "run_sbatch": ["pc_run.sbatch"],
        "agg_script": "pc_aggregate.py",
        "marker": "coverage_summary.csv",
    },
    {
        "stage": "extract",
        "folder": "2026-11_pool_provenance",
        "design": "step0_provenance",
        "run_sbatch": ["pp_run.sbatch"],
        "agg_script": "pp_aggregate.py",
        "marker": "provenance_summary.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_repro_20_original",
        "design": "20_original_subsets",
        "run_sbatch": ["r20_array.sbatch"],
        "agg_script": "r20_aggregate.py",
        "marker": "ledger_20_original_reproduced.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_bands_disjoint_pool",
        "design": "18_random_groups",
        "run_sbatch": ["dp_array.sbatch"],
        "agg_script": "dp_aggregate.py",
        "marker": "family_level.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_bands_disjoint_pool_vit",
        "design": "18_random_groups",
        "run_sbatch": ["vit_extract.sbatch", "vit_bands_array.sbatch"],
        "agg_script": "vit_aggregate.py",
        "marker": "family_level.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_bands_disjoint_pool_extra",
        "design": "18_random_groups",
        "run_sbatch": ["extra_array.sbatch"],
        "agg_script": "extra_aggregate.py",
        "marker": "decision.json",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_favourable_regime_disjoint_pool",
        "design": "both_20_and_18",
        "run_sbatch": ["fdp_array.sbatch", "fdp_ctrl_array.sbatch", "fdp_s20_array.sbatch"],
        "agg_script": "fdp_aggregate.py",
        "marker": "decision.json",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_scale_disjoint_pool",
        "design": "18_random_groups",
        "run_sbatch": ["scale_dp_array.sbatch"],
        "agg_script": "scale_dp_aggregate.py",
        "marker": "paired_tests.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_finite_shot_disjoint_pool",
        "design": "18_random_groups",
        "run_sbatch": ["fsd_array.sbatch"],
        "agg_script": "fsd_aggregate.py",
        "marker": "contrasts.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_finite_shot_large_q_train_only",
        "design": "20_original_subsets",
        "run_sbatch": ["fslq_array.sbatch"],
        "agg_script": "fslq_aggregate.py",
        "marker": "contrasts.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_finite_shot_large_q_disjoint_pool",
        "design": "18_random_groups",
        "run_sbatch": ["fslqd_array.sbatch"],
        "agg_script": "fslqd_aggregate.py",
        "marker": "contrasts.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_larger_n_disjoint_cpu",
        "design": "full_pool_disjoint_cpu",
        "run_sbatch": ["lnd_array.sbatch"],
        "agg_script": "lnd_aggregate.py",
        "marker": "cells_summary.csv",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_interpretability_disjoint_pool",
        "design": "both_20_and_18",
        "run_sbatch": ["idp_array.sbatch"],
        "agg_script": "idp_aggregate.py",
        "marker": "decision.json",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_elixr_coreset_repro",
        "design": "20_original_subsets_coreset",
        "run_sbatch": ["elixr_verify.sbatch"],
        "agg_script": "elixr_aggregate.py",
        "marker": "decision.json",
    },
    {
        "stage": "experiments",
        "folder": "2026-11_repro_determinism_check",
        "design": "dod4_and_check_f",
        "run_sbatch": ["rd_array.sbatch"],
        "agg_script": "rd_aggregate.py",
        "marker": "decision.json",
    },
]

UUID_RX = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs_manifest(verify_md5=False, hf_root=""):
    inp_csv = os.path.join(HERE, "INPUTS.csv")
    if not os.path.exists(inp_csv):
        return {"ok": False, "error": "INPUTS.csv missing", "n_total": 0, "n_ok": 0, "n_missing": 0, "n_size_mismatch": 0, "n_uuid": 0}
    df = pd.read_csv(inp_csv)
    hf_root = hf_root or os.environ.get("QML_HF_ROOT", "")
    hf_by_md5 = {}
    if hf_root and os.path.isdir(hf_root):
        m_csv = os.path.join(hf_root, "MANIFEST.csv")
        if os.path.exists(m_csv):
            mdf = pd.read_csv(m_csv)
            if "md5" in mdf.columns and "path" in mdf.columns:
                for _, mr in mdf.iterrows():
                    cand = os.path.join(hf_root, str(mr["path"]).lstrip("/"))
                    if os.path.exists(cand):
                        hf_by_md5[str(mr["md5"])] = cand
    n_total = len(df)
    n_missing = 0
    n_size_mismatch = 0
    n_md5_mismatch = 0
    n_uuid = 0
    for _, r in df.iterrows():
        p = str(r["absolute_path"])
        rmd5 = str(r["md5"])
        if UUID_RX.search(p):
            n_uuid += 1
        if rmd5 in hf_by_md5:
            p = hf_by_md5[rmd5]
        elif hf_root and "/qml-mimic-cxr-embeddings/" in p:
            rel = p.split("/qml-mimic-cxr-embeddings/", 1)[1]
            cand = os.path.join(hf_root, rel)
            if os.path.exists(cand):
                p = cand
        if rmd5 == "MISSING" or not os.path.exists(p):
            n_missing += 1
            continue
        sz = os.path.getsize(p)
        if int(sz) != int(r["byte_size"]):
            n_size_mismatch += 1
        if verify_md5 and md5_file(p) != rmd5:
            n_md5_mismatch += 1
    ok = (n_missing == 0 and n_size_mismatch == 0 and n_md5_mismatch == 0 and n_uuid == 0 and n_total > 0)
    return {
        "ok": ok,
        "n_total": n_total,
        "n_missing": n_missing,
        "n_size_mismatch": n_size_mismatch,
        "n_md5_mismatch": n_md5_mismatch,
        "n_uuid": n_uuid,
    }


def check_pinned_revisions():
    out = {}
    prov_csv = os.path.join(RESULTS, "2026-11_pool_provenance", "provenance_summary.csv")
    if os.path.exists(prov_csv):
        df = pd.read_csv(prov_csv).set_index("encoder")
        for enc, ckpt, rev in PINNED_MODELS[:2]:
            if enc in df.index:
                r = df.loc[enc]
                ok = (str(r["revision"]).startswith(rev) and str(r["verdict"]) == "CERTIFIED")
                out[enc] = {"ok": ok, "revision": str(r["revision"]), "verdict": str(r["verdict"])}
            else:
                out[enc] = {"ok": False, "revision": "MISSING", "verdict": "MISSING"}
    vit_dec = os.path.join(RESULTS, "2026-11_bands_disjoint_pool_vit", "decision.json")
    if os.path.exists(vit_dec):
        d = json.load(open(vit_dec))
        eq = d.get("vit_equality_check", {})
        ok = (int(eq.get("n_checked", 0)) == 42837 and float(eq.get("min_cosine", 0.0)) >= 0.999)
        out["vit-patch32-cls"] = {"ok": ok, "revision": "ddee2f84", "min_cosine": eq.get("min_cosine")}
    return out


def extract_first_path(cell_val):
    if pd.isna(cell_val):
        return ""
    s = str(cell_val).strip()
    if not s or s.upper() in {"N/A", "NA", "NONE", "PENDING", "NOT APPLICABLE"}:
        return ""
    # Extract first results/... or work/... path token
    m = re.search(r"((?:results|work)/[^\s;,()]+)", s)
    if not m:
        return ""
    tok = m.group(1).rstrip(":.,;")
    # Strip brace expansion like {a,b}
    if "{" in tok:
        tok = tok.split("{")[0].rstrip("/")
    return tok


def folder_of_path(rel_path):
    parts = rel_path.split("/")
    if len(parts) >= 2 and parts[0] == "results":
        return parts[1]
    return ""


def check_clean_text_files():
    issues = []
    targets = [
        "RUNBOOK.md", "NUMBERS_FOR_PAPER.md", "numbers_for_paper.csv", "README.md", "REPRODUCE.md",
        "tab_supp_18_disjoint_groups.tex", "build_supp_table.py", "test_supp_table.py",
        "build_extended_ledger.py", "numbers_for_paper_extended.csv", "NUMBERS_FOR_PAPER_extended.md",
        "PAPER_EDITS_PROPOSAL_TRAIN_ONLY.md",
        "../2026-11_minmax_audit/RUNBOOK.md",
        "../2026-11_minmax_audit/SUMMARY_FOR_OWNER.md",
        "../2026-11_minmax_audit/paper_numbers_by_variant_post_part2.csv",
        "../2026-11_minmax_audit/band_c_12cell_to.csv",
    ]
    for fname in targets:
        p = os.path.join(HERE, fname)
        if not os.path.exists(p):
            continue
        txt = open(p, encoding="utf-8", errors="ignore").read()
        if "\u2014" in txt or "\u2013" in txt:
            issues.append(f"dash_found:{fname}")
        if UUID_RX.search(txt):
            issues.append(f"uuid_found:{fname}")
    return issues


def run_verify(args):
    print("=== Check G Verification Start ===")
    parts_root = os.path.abspath(args.parts_root)
    inp_res = check_inputs_manifest(verify_md5=args.verify_md5, hf_root=getattr(args, "hf_root", ""))
    rev_res = check_pinned_revisions()
    rev_ok = (len(rev_res) == len(PINNED_MODELS)) and all(bool(v.get("ok")) for v in rev_res.values())
    print(f"Parts root: {parts_root}")
    print(f"Inputs manifest: {json.dumps(inp_res)}")
    print(f"Pinned revisions (all_ok={rev_ok}): {json.dumps(rev_res)}")

    # Run or load independent recomputation (NEVER reuse stale committed CSV when --run-recompute is requested!)
    recomp_ok = True
    recomp_error = ""
    recomp_summary = None
    recomp_status_by_folder = {}

    if args.run_recompute:
        with tempfile.TemporaryDirectory(prefix="rebuild_recomp_audit_") as rtmp:
            tmp_rcsv = os.path.join(rtmp, "independent_recomputation.csv")
            tmp_rjson = os.path.join(rtmp, "independent_recomputation_summary.json")
            cmd = [
                PY, "-B", os.path.join(HERE, "recompute_independent.py"),
                "--out-csv", tmp_rcsv, "--out-json", tmp_rjson, "--parts-root", parts_root,
            ]
            print("Running independent recomputation:", " ".join(cmd))
            rc = subprocess.run(cmd, cwd=REPO)
            if rc.returncode != 0 or not os.path.exists(tmp_rcsv) or not os.path.exists(tmp_rjson):
                recomp_ok = False
                recomp_error = f"recompute_independent_exit_{rc.returncode}"
                print(f"ERROR: recompute_independent.py FAILED (rc={rc.returncode})")
            else:
                rdf = pd.read_csv(tmp_rcsv)
                recomp_summary = json.load(open(tmp_rjson, encoding="utf-8"))
                for fol, grp in rdf.groupby("folder"):
                    sts = set(grp["status"].astype(str))
                    if "FAIL" in sts:
                        recomp_status_by_folder[fol] = "FAIL"
                    elif "PENDING" in sts:
                        recomp_status_by_folder[fol] = "PENDING"
                    else:
                        recomp_status_by_folder[fol] = "PASS"
                if (
                    int(recomp_summary.get("checks_fail", 1)) > 0
                    or int(recomp_summary.get("checks_pending", 1)) > 0
                    or int(recomp_summary.get("checks_pass", 0)) == 0
                ):
                    recomp_ok = False
                    recomp_error = f"recompute_incomplete_or_failed:{recomp_summary.get('overall_status')}"
    else:
        recomp_csv = os.path.join(HERE, "independent_recomputation.csv")
        recomp_json = os.path.join(HERE, "independent_recomputation_summary.json")
        if not os.path.exists(recomp_csv) or not os.path.exists(recomp_json):
            recomp_ok = False
            recomp_error = "missing_independent_recomputation_csv"
        else:
            rdf = pd.read_csv(recomp_csv)
            recomp_summary = json.load(open(recomp_json, encoding="utf-8"))
            for fol, grp in rdf.groupby("folder"):
                sts = set(grp["status"].astype(str))
                if "FAIL" in sts:
                    recomp_status_by_folder[fol] = "FAIL"
                elif "PENDING" in sts:
                    recomp_status_by_folder[fol] = "PENDING"
                else:
                    recomp_status_by_folder[fol] = "PASS"
            if int(recomp_summary.get("checks_fail", 1)) > 0 or int(recomp_summary.get("checks_pass", 0)) == 0:
                recomp_ok = False
                recomp_error = f"recompute_failed:{recomp_summary.get('overall_status')}"

    # Rebuild ledger cleanly into a temp dir and verify exact row-for-row agreement with committed numbers_for_paper.csv
    ledger_csv = os.path.join(HERE, "numbers_for_paper.csv")
    build_script = os.path.join(HERE, "build_ledger.py")
    rebuilt_df = None
    build_ledger_ok = False
    if os.path.exists(build_script):
        with tempfile.TemporaryDirectory(prefix="rebuild_ledger_audit_") as tmpd:
            tmp_csv = os.path.join(tmpd, "numbers_for_paper.csv")
            tmp_md = os.path.join(tmpd, "NUMBERS_FOR_PAPER.md")
            rc = subprocess.run([PY, "-B", build_script, "--out-csv", tmp_csv, "--out-md", tmp_md], cwd=REPO)
            if rc.returncode == 0 and os.path.exists(tmp_csv):
                rebuilt_df = pd.read_csv(tmp_csv, dtype=str, keep_default_na=False)
                build_ledger_ok = True
            else:
                print(f"ERROR: build_ledger.py FAILED (rc={rc.returncode})")

    supp_test_script = os.path.join(HERE, "test_supp_table.py")
    supp_table_ok = False
    if os.path.exists(supp_test_script):
        rc = subprocess.run([PY, "-B", supp_test_script], cwd=REPO)
        supp_table_ok = (rc.returncode == 0)
        if not supp_table_ok:
            print(f"ERROR: test_supp_table.py FAILED (rc={rc.returncode})")
    else:
        print(f"ERROR: missing {supp_test_script}")

    if os.path.exists(ledger_csv):
        comm_df = pd.read_csv(ledger_csv, dtype=str, keep_default_na=False)
    else:
        comm_df = pd.read_csv(os.path.join(HERE, "paper_numbers_full_skeleton.csv"), dtype=str, keep_default_na=False)

    ext_script = os.path.join(HERE, "build_extended_ledger.py")
    ext_csv = os.path.join(HERE, "numbers_for_paper_extended.csv")
    audit_post2_csv = os.path.join(RESULTS, "2026-11_minmax_audit", "paper_numbers_by_variant_post_part2.csv")
    extended_ledger_ok = False
    if os.path.exists(ext_script) and os.path.exists(ext_csv) and os.path.exists(audit_post2_csv):
        with tempfile.TemporaryDirectory(prefix="rebuild_ext_ledger_") as etmp:
            rc = subprocess.run([PY, "-B", ext_script, "--out-ledger-dir", etmp, "--out-audit-dir", etmp], cwd=REPO)
            tmp_ext = os.path.join(etmp, "numbers_for_paper_extended.csv")
            tmp_aud = os.path.join(etmp, "paper_numbers_by_variant_post_part2.csv")
            if rc.returncode == 0 and os.path.exists(tmp_ext) and os.path.exists(tmp_aud):
                df_tmp_ext = pd.read_csv(tmp_ext, dtype=str, keep_default_na=False)
                df_com_ext = pd.read_csv(ext_csv, dtype=str, keep_default_na=False)
                df_tmp_aud = pd.read_csv(tmp_aud, dtype=str, keep_default_na=False)
                df_com_aud = pd.read_csv(audit_post2_csv, dtype=str, keep_default_na=False)
                req_ext_cols = [
                    "variant_printed_today", "value_T", "value_T_s20", "value_T_g18",
                    "t_source_file_and_col", "t_commit", "value_TO", "value_TO_s20",
                    "value_TO_g18", "to_source_file_and_col", "to_commit", "verdict_T",
                    "verdict_TO", "same_or_changed_T_vs_TO",
                ]
                ext_nonblank = all((c in df_com_ext.columns) and (df_com_ext[c].astype(str).str.strip() != "").all() for c in req_ext_cols)
                ext_shape_ok = (len(df_com_ext) == 121 and len(df_com_ext.columns) == 39 and df_com_ext[list(comm_df.columns)].equals(comm_df) and len(df_com_aud) == 155)
                ext_match = (df_tmp_ext.equals(df_com_ext) and df_tmp_aud.equals(df_com_aud))
                extended_ledger_ok = bool(ext_nonblank and ext_shape_ok and ext_match)
                if not extended_ledger_ok:
                    print(f"ERROR: extended ledger verify failed (nonblank={ext_nonblank}, shape={ext_shape_ok}, match={ext_match})")
            else:
                print(f"ERROR: build_extended_ledger.py FAILED (rc={rc.returncode})")
    else:
        print("ERROR: missing build_extended_ledger.py or extended CSV outputs")

    rebuilt_by_id = {}
    if rebuilt_df is not None:
        rebuilt_by_id = {r["row_id"]: r for _, r in rebuilt_df.iterrows()}

    required_nonblank = [
        "row_id", "tier_group", "where_printed", "value_today", "source_file", "commit",
        "value_20_subsets", "repro20_equal_or_not", "repro20_diff_vs_stored",
        "value_18_groups", "difference", "verdict_today", "verdict_20_repro",
        "verdict_18_groups", "same_or_changed", "ledger_status", "execution_status", "stability_status",
    ]
    valid_statuses = {"REPRODUCED", "CHANGED", "NOT APPLICABLE"}

    audit_rows = []
    for _, r in comm_df.iterrows():
        rid = r["row_id"]
        src_p = extract_first_path(r.get("source_file", ""))
        r20_p = extract_first_path(r.get("repro20_source_file_and_col", ""))
        new_p = extract_first_path(r.get("new_source_file_and_col", ""))

        src_ok = bool(src_p and os.path.exists(os.path.join(REPO, src_p)))
        r20_ok = (not r20_p) or os.path.exists(os.path.join(REPO, r20_p))
        new_ok = (not new_p) or os.path.exists(os.path.join(REPO, new_p))

        # Check recomputation status of referenced new / repro20 folder if any
        fols = [f for f in [folder_of_path(new_p), folder_of_path(r20_p)] if f in recomp_status_by_folder]
        if any(recomp_status_by_folder[f] == "FAIL" for f in fols):
            rec_st = "FAIL"
        elif any(recomp_status_by_folder[f] == "PENDING" for f in fols):
            rec_st = "PENDING"
        elif fols:
            rec_st = "PASS"
        else:
            rec_st = "N/A_STORED_OR_EXTERNAL"

        blanks = [c for c in required_nonblank if not str(r.get(c, "")).strip()]
        lstat = str(r.get("ledger_status", "")).strip()
        estat = str(r.get("execution_status", "")).strip()
        stat_valid = lstat in valid_statuses

        if rid in rebuilt_by_id and os.path.exists(ledger_csv):
            rr = rebuilt_by_id[rid]
            diffs = [c for c in comm_df.columns if str(r.get(c, "")) != str(rr.get(c, ""))]
            rebuilt_match = "EXACT" if not diffs else f"DIFF({','.join(diffs[:4])})"
        elif rebuilt_df is None:
            rebuilt_match = "NO_BUILD_SCRIPT"
        else:
            rebuilt_match = "NOT_YET_COMMITTED"

        notes = []
        if not src_ok:
            notes.append(f"missing_source:{src_p}")
        if not r20_ok:
            notes.append(f"missing_repro20:{r20_p}")
        if not new_ok:
            notes.append(f"missing_new:{new_p}")
        if blanks:
            notes.append(f"blank:{','.join(blanks[:4])}")
        if not stat_valid:
            notes.append(f"invalid_ledger_status:{lstat}")
        if rec_st == "FAIL" or not recomp_ok:
            notes.append(recomp_error or "recompute_failed")
        if rebuilt_match != "EXACT":
            notes.append(f"rebuild_mismatch:{rebuilt_match}")

        if "PENDING" in estat.upper() or rec_st == "PENDING":
            res = "PENDING"
            if not notes:
                notes.append("awaiting_inflight_folder")
        elif notes:
            res = "FAIL"
        else:
            res = "PASS"

        audit_rows.append({
            "row_id": rid,
            "tier_group": r.get("tier_group", ""),
            "ledger_status": lstat,
            "execution_status": estat,
            "source_file_exists": src_ok,
            "repro20_source_exists": r20_ok,
            "new_source_exists": new_ok,
            "recompute_folder_status": rec_st,
            "rebuilt_matches_committed": rebuilt_match,
            "no_blank_fields": len(blanks) == 0,
            "audit_result": res,
            "audit_note": "; ".join(notes) if notes else "OK",
        })

    out_audit = os.path.join(HERE, "rebuild_audit.csv")
    pd.DataFrame(audit_rows).to_csv(out_audit, index=False)

    text_issues = check_clean_text_files()
    n_pass = sum(1 for x in audit_rows if x["audit_result"] == "PASS")
    n_fail = sum(1 for x in audit_rows if x["audit_result"] == "FAIL")
    n_pend = sum(1 for x in audit_rows if x["audit_result"] == "PENDING")

    hard_fail = (
        n_fail > 0
        or not inp_res["ok"]
        or not rev_ok
        or not recomp_ok
        or not build_ledger_ok
        or not supp_table_ok
        or not extended_ledger_ok
        or bool(text_issues)
    )
    summary = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "parts_root": parts_root,
        "inputs_check": inp_res,
        "pinned_revisions": rev_res,
        "pinned_revisions_all_ok": rev_ok,
        "recompute_ok": recomp_ok,
        "recompute_error": recomp_error,
        "recompute_summary": recomp_summary,
        "build_ledger_ok": build_ledger_ok,
        "supp_table_ok": supp_table_ok,
        "extended_ledger_ok": extended_ledger_ok,
        "text_clean_issues": text_issues,
        "rows_total": len(audit_rows),
        "rows_pass": n_pass,
        "rows_fail": n_fail,
        "rows_pending": n_pend,
        "overall": "FAIL" if hard_fail else ("PASS_PARTIAL" if n_pend > 0 else "PASS_ALL"),
    }
    with open(os.path.join(HERE, "rebuild_audit_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"rebuild_audit.csv written ({len(audit_rows)} rows): PASS={n_pass}, FAIL={n_fail}, PENDING={n_pend}, supp_table_ok={supp_table_ok}, extended_ledger_ok={extended_ledger_ok}, text_issues={text_issues}, overall={summary['overall']}")
    return 0 if summary["overall"] != "FAIL" else 1


def main():
    ap = argparse.ArgumentParser(description="Check G one-command clean rebuild driver.")
    ap.add_argument("--stage", default="all", choices=["inputs", "extract", "experiments", "aggregate", "recompute", "ledger", "verify", "all"])
    ap.add_argument("--dry-run", action="store_true", help="Print planned pipeline commands without executing.")
    ap.add_argument("--verify-only", action="store_true", help="Non-destructive Check G audit (inputs, revisions, recompute, ledger rebuild diff, rebuild_audit.csv).")
    ap.add_argument("--run-recompute", action="store_true", help="Force re-running recompute_independent.py during --verify-only.")
    ap.add_argument("--hf-root", default=os.environ.get("QML_HF_ROOT", ""), help="Optional fresh-download HF dataset root for Step 4 verification.")
    ap.add_argument("--parts-root", default=RESULTS, help="Root results/ directory containing untracked parts/ subdirs (pass canonical ORCD results/ path when running inside a fresh git clone).")
    ap.add_argument("--verify-md5", action="store_true", help="Verify MD5 hashes in INPUTS.csv (run inside Slurm).")
    ap.add_argument("--submit-slurm", action="store_true", help="Submit Slurm jobs for compute stages.")
    args = ap.parse_args()

    if args.verify_only or args.stage == "verify":
        sys.exit(run_verify(args))

    if args.dry_run:
        print("=== Check G Clean Rebuild Plan (--dry-run) ===")
        print("Pinned models:", PINNED_MODELS)
        print("Stage 1 [inputs]: sbatch results/2026-11_main_analysis_ledger/hash_inputs.sbatch")
        for item in PIPELINE_FOLDERS:
            fdir = os.path.join(RESULTS, item["folder"])
            marker_ok = os.path.exists(os.path.join(fdir, item["marker"]))
            print(f"Stage [{item['stage']:11s}] {item['folder']:42s} ({item['design']:24s}) | sbatch={item['run_sbatch']} | agg={item['agg_script']} | present={marker_ok}")
        print("Stage 5 [recompute]: sbatch results/2026-11_main_analysis_ledger/recompute_independent.sbatch")
        print("Stage 6 [ledger]:    python results/2026-11_main_analysis_ledger/build_ledger.py")
        print("Stage 7 [verify]:    python results/2026-11_main_analysis_ledger/rebuild_all.py --verify-only")
        sys.exit(0)

    stages = ["inputs", "extract", "experiments", "aggregate", "recompute", "ledger", "verify"] if args.stage == "all" else [args.stage]
    excl_path = os.path.join(REPO, "work", "qrp_candidates", "exclude_nodes.txt")
    excl_arg = []
    if os.path.exists(excl_path):
        nodes = ",".join(ln.strip() for ln in open(excl_path) if ln.strip())
        if nodes:
            excl_arg = [f"--exclude={nodes}"]

    for st in stages:
        if st == "inputs":
            if args.submit_slurm:
                subprocess.run(["sbatch", *excl_arg, os.path.join(HERE, "hash_inputs.sbatch")], cwd=REPO, check=True)
            else:
                res = check_inputs_manifest(verify_md5=args.verify_md5)
                print("inputs check:", res)
                if not res["ok"]:
                    sys.exit(1)
        elif st in ("extract", "experiments"):
            for item in [x for x in PIPELINE_FOLDERS if x["stage"] == st]:
                fdir = os.path.join(RESULTS, item["folder"])
                for sb in item["run_sbatch"]:
                    sbp = os.path.join(fdir, sb)
                    if not os.path.exists(sbp):
                        print(f"SKIP missing sbatch: {sbp}")
                        continue
                    if args.submit_slurm:
                        subprocess.run(["sbatch", *excl_arg, sbp], cwd=REPO, check=True)
                    else:
                        print(f"[INFO] Ready sbatch (pass --submit-slurm to submit): {sbp}")
        elif st == "aggregate":
            for item in PIPELINE_FOLDERS:
                agg = os.path.join(RESULTS, item["folder"], item["agg_script"])
                if os.path.exists(agg):
                    print(f"Running aggregator: {agg}")
                    subprocess.run([PY, agg], cwd=REPO, check=True)
        elif st == "recompute":
            if args.submit_slurm:
                subprocess.run(["sbatch", *excl_arg, os.path.join(HERE, "recompute_independent.sbatch")], cwd=REPO, check=True)
            else:
                subprocess.run([PY, "-B", os.path.join(HERE, "recompute_independent.py"), "--parts-root", os.path.abspath(args.parts_root)], cwd=REPO, check=True)
        elif st == "ledger":
            subprocess.run([PY, os.path.join(HERE, "build_ledger.py")], cwd=REPO, check=True)
            subprocess.run([PY, os.path.join(HERE, "build_supp_table.py")], cwd=REPO, check=True)
            subprocess.run([PY, os.path.join(HERE, "test_supp_table.py")], cwd=REPO, check=True)
        elif st == "verify":
            rc = run_verify(args)
            if rc != 0:
                sys.exit(rc)


if __name__ == "__main__":
    main()
