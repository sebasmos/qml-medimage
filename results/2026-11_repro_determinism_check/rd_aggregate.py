#!/usr/bin/env python3
"""rd_aggregate.py: Step 4 aggregation for 10% clean-export reproduction and 5% determinism check.

Reads ONLY production parts/ (NEVER smoke/). Evaluates:
1. Check F (5% double-run determinism on another node):
   - Same-node repeat (run_a vs run_b) and cross-node (run_a vs original, run_b vs original)
   - Exact equality count (max_abs_diff == 0.0), float equality count (<= 1e-12),
     largest numerical difference across all scientific metrics (with metric name),
     and hyperparameter agreement.
2. DoD #4 (10% clean-export reproduction on other nodes, fixed rule from clean_export_2026-11-14):
   - Substitutes the 10% cleanly rerun run_a unit files into each folder's clean export parts/
     (keeping unsampled 90% symlinked read-only from original parts/), runs the clean export's
     unmodified aggregator script, and compares all cell means against LIMIT = 0.0042 and all
     family verdicts for 0 changes.
   - Decision categories:
     * "reproduced": 0 family verdicts changed and max cell-mean move <= 0.0042
     * "family verdicts reproduced, cell limit exceeded": 0 family verdicts changed and max move > 0.0042
     * "not reproduced": >= 1 family verdict changed

Strict PhysioNet DUA: aggregates and metadata only; zero per-row outputs or em/en dashes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
WORK_BASE = os.path.join(REPO, "work", "clean_export_repro_det")
PYHOOK = os.path.join(HERE, "pyhook")
PARTS_ROOT = os.path.join(HERE, "parts")

LIMIT = 0.0042
TOL_EXACT = 0.0
TOL_FLOAT = 1e-12

# Timing / host / system metadata fields excluded from scientific metric equality diff
SKIP_KEYS = {
    "host", "cpu", "elapsed_sec", "total_sec", "tune_sec", "kernel_sec",
    "t_kernel_s", "t_total_s", "load_sec", "extract_sec", "img_per_sec",
    "check_sec", "slurm_job_id", "n_jobs", "inputs", "sec",
}

HP_KEYS = {
    "hyperparams", "C", "bw", "bw_label", "qcv_C", "rbfcv_C", "rbfcv_gamma",
    "lincv_C", "rbfwide_C", "rbfwide_gamma_mult", "best_C", "best_beta",
    "best_gamma", "best_gamma_factor", "best_params",
}

# Clean-export aggregator script per folder
AGG_SCRIPTS = {
    "2026-11_repro_20_original": "r20_aggregate.py",
    "2026-11_bands_disjoint_pool": "dp_aggregate.py",
    "2026-11_bands_disjoint_pool_vit": "vit_aggregate.py",
    "2026-11_scale_disjoint_pool": "scale_dp_aggregate.py",
    "2026-11_larger_n_disjoint_cpu": "lnd_aggregate.py",
    "2026-11_finite_shot_large_q_train_only": "fslq_aggregate.py",
    "2026-11_finite_shot_disjoint_pool": "fsd_aggregate.py",
    "2026-11_finite_shot_large_q_disjoint_pool": "fslqd_aggregate.py",
    "2026-11_pool_coverage": "pc_aggregate.py",
    "2026-11_pool_provenance": "pp_aggregate.py",
    "2026-11_interpretability_disjoint_pool": "idp_aggregate.py",
    "2026-11_bands_disjoint_pool_extra": "extra_aggregate.py",
    "2026-11_favourable_regime_disjoint_pool": "fdp_aggregate.py",
}


def check_clean_text(text, label):
    for bad, name in [("\u2014", "em dash"), ("\u2013", "en dash")]:
        assert bad not in text, f"Forbidden {name} found in {label}"


def is_skip_key(k):
    return k in SKIP_KEYS or k.endswith("_sec") or k.startswith("sec_")


def is_score_key(k):
    """Identify bounded scientific performance/embedding score metrics (F1, AUC, accuracy, precision, recall, cosine, share)."""
    kl = str(k).lower()
    if kl == "c" or kl.endswith("_c") or kl.endswith("_c_at_edge"):
        return False
    if any(bad in kl for bad in ("n_sv", "n_iter", "max_iter", "n_pred", "n_train", "n_test", "n_neg", "n_pos", "n_feat", "n_sampled", "n_cos", "n_rep", "collapse", "warn", "flag", "seed", "subset", "draw", "shots", "rep", "emb_dim", "dim", "best_c", "gamma", "beta", "lambda", "rank", "eig", "outside", "angle", "s_half", "s_z01", "s_snr", "blind_", "z_s", "capped", "timed_out", "_hp")):
        return False
    return any(tok in kl for tok in ("f1", "auc", "acc", "precision", "recall", "cosine", "share", "overlap", "spearman", "sp_", "rho_", "gap_"))


def flatten_json(obj, prefix=""):
    """Flatten nested JSON dicts/lists into {dotted_key: leaf_val}, excluding timing/host keys."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if is_skip_key(str(k)):
                continue
            nk = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_json(v, nk))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            nk = f"{prefix}[{i}]"
            out.update(flatten_json(v, nk))
    else:
        out[prefix] = obj
    return out


def compare_csv_pair(path_a, path_b, label_prefix=""):
    """Compare two unit CSV files across all numeric scientific columns and hyperparameter columns."""
    da = pd.read_csv(path_a)
    db = pd.read_csv(path_b)
    assert len(da) == len(db), f"Row count mismatch: {path_a} ({len(da)}) vs {path_b} ({len(db)})"
    assert list(da.columns) == list(db.columns), f"Columns mismatch: {path_a} vs {path_b}"

    n_metrics = 0
    n_exact = 0
    n_within_1e12 = 0
    n_gt_1e12 = 0
    max_diff = 0.0
    max_metric = ""
    score_max_diff = 0.0
    score_max_metric = ""
    hp_total = 0
    hp_diff = 0

    for col in da.columns:
        if is_skip_key(str(col)):
            continue
        sa, sb = da[col], db[col]
        is_num = pd.api.types.is_numeric_dtype(sa) and pd.api.types.is_numeric_dtype(sb)
        col_is_score = is_score_key(col)
        if col in HP_KEYS:
            for va, vb in zip(sa, sb):
                hp_total += 1
                if pd.isna(va) and pd.isna(vb):
                    continue
                if str(va) != str(vb):
                    hp_diff += 1
        if is_num:
            va_arr = sa.to_numpy(dtype=np.float64)
            vb_arr = sb.to_numpy(dtype=np.float64)
            for idx in range(len(va_arr)):
                x, y = va_arr[idx], vb_arr[idx]
                if math.isnan(x) and math.isnan(y):
                    continue
                n_metrics += 1
                if math.isnan(x) != math.isnan(y):
                    diff = float("inf")
                else:
                    diff = abs(float(x) - float(y))
                if diff == 0.0:
                    n_exact += 1
                    n_within_1e12 += 1
                elif diff <= TOL_FLOAT:
                    n_within_1e12 += 1
                else:
                    n_gt_1e12 += 1
                if diff > max_diff:
                    max_diff = diff
                    max_metric = f"{label_prefix}{col}" if label_prefix else col
                if col_is_score and diff > score_max_diff:
                    score_max_diff = diff
                    score_max_metric = f"{label_prefix}{col}" if label_prefix else col
        else:
            # Categorical scientific columns (e.g. fold_sig, collapse, verdict)
            for va, vb in zip(sa, sb):
                if pd.isna(va) and pd.isna(vb):
                    continue
                if str(va) != str(vb) and col not in HP_KEYS:
                    n_metrics += 1
                    n_gt_1e12 += 1
                    if 1.0 > max_diff:
                        max_diff = 1.0
                        max_metric = f"{label_prefix}{col}(cat_diff)"

    return {
        "n_metrics": n_metrics,
        "n_exact": n_exact,
        "n_within_1e12": n_within_1e12,
        "n_gt_1e12": n_gt_1e12,
        "max_abs_diff": float(max_diff),
        "max_diff_metric": max_metric,
        "score_max_abs_diff": float(score_max_diff),
        "score_max_diff_metric": score_max_metric,
        "hp_total": hp_total,
        "hp_diff": hp_diff,
    }


def compare_json_pair(path_a, path_b, label_prefix=""):
    """Compare two unit JSON files across all flattened scientific keys."""
    fa = flatten_json(json.load(open(path_a, "r", encoding="utf-8")))
    fb = flatten_json(json.load(open(path_b, "r", encoding="utf-8")))
    keys = sorted(set(fa.keys()) | set(fb.keys()))

    n_metrics = 0
    n_exact = 0
    n_within_1e12 = 0
    n_gt_1e12 = 0
    max_diff = 0.0
    max_metric = ""
    score_max_diff = 0.0
    score_max_metric = ""
    hp_total = 0
    hp_diff = 0

    for k in keys:
        leaf = k.split(".")[-1]
        va = fa.get(k, None)
        vb = fb.get(k, None)
        if leaf in HP_KEYS or "best_" in leaf:
            hp_total += 1
            if str(va) != str(vb):
                hp_diff += 1
        if isinstance(va, (int, float, bool)) and isinstance(vb, (int, float, bool)):
            x, y = float(va), float(vb)
            if math.isnan(x) and math.isnan(y):
                continue
            n_metrics += 1
            diff = float("inf") if (math.isnan(x) != math.isnan(y)) else abs(x - y)
            if diff == 0.0:
                n_exact += 1
                n_within_1e12 += 1
            elif diff <= TOL_FLOAT:
                n_within_1e12 += 1
            else:
                n_gt_1e12 += 1
            if diff > max_diff:
                max_diff = diff
                max_metric = f"{label_prefix}{k}" if label_prefix else k
            if is_score_key(k) and diff > score_max_diff:
                score_max_diff = diff
                score_max_metric = f"{label_prefix}{k}" if label_prefix else k
        elif va != vb and not (leaf in HP_KEYS or "best_" in leaf):
            n_metrics += 1
            n_gt_1e12 += 1
            if 1.0 > max_diff:
                max_diff = 1.0
                max_metric = f"{label_prefix}{k}(cat_diff)"

    return {
        "n_metrics": n_metrics,
        "n_exact": n_exact,
        "n_within_1e12": n_within_1e12,
        "n_gt_1e12": n_gt_1e12,
        "max_abs_diff": float(max_diff),
        "max_diff_metric": max_metric,
        "score_max_abs_diff": float(score_max_diff),
        "score_max_diff_metric": score_max_metric,
        "hp_total": hp_total,
        "hp_diff": hp_diff,
    }


def compare_unit_files(dir_a, dir_b, files):
    """Compare all files belonging to a single logical unit."""
    tot = {
        "n_metrics": 0, "n_exact": 0, "n_within_1e12": 0, "n_gt_1e12": 0,
        "max_abs_diff": 0.0, "max_diff_metric": "",
        "score_max_abs_diff": 0.0, "score_max_diff_metric": "",
        "hp_total": 0, "hp_diff": 0,
    }
    for fn in files:
        pa = os.path.join(dir_a, fn)
        pb = os.path.join(dir_b, fn)
        assert os.path.isfile(pa), f"Missing file: {pa}"
        assert os.path.isfile(pb), f"Missing file: {pb}"
        pref = f"{fn}:" if len(files) > 1 else ""
        if fn.endswith(".csv"):
            r = compare_csv_pair(pa, pb, pref)
        elif fn.endswith(".json"):
            r = compare_json_pair(pa, pb, pref)
        else:
            continue
        for k in ("n_metrics", "n_exact", "n_within_1e12", "n_gt_1e12", "hp_total", "hp_diff"):
            tot[k] += r[k]
        if r["max_abs_diff"] > tot["max_abs_diff"]:
            tot["max_abs_diff"] = r["max_abs_diff"]
            tot["max_diff_metric"] = r["max_diff_metric"]
        if r["score_max_abs_diff"] > tot["score_max_abs_diff"]:
            tot["score_max_abs_diff"] = r["score_max_abs_diff"]
            tot["score_max_diff_metric"] = r["score_max_diff_metric"]
    return tot


def run_clean_export_agg(folder, commit, run_a_files_map, work_base):
    """Unpack clean git-archive export into node-local work_base, substitute 10% run_a, run unmodified aggregator."""
    exp_root = os.path.join(work_base, folder, "export")
    if os.path.exists(exp_root):
        shutil.rmtree(exp_root)
    os.makedirs(exp_root, exist_ok=True)
    cmd = f"git -C '{REPO}' archive --format=tar '{commit}' | tar -x -C '{exp_root}'"
    subprocess.run(["bash", "-c", cmd], check=True)
    assert not os.path.exists(os.path.join(exp_root, ".git")), "Clean export must not contain .git"

    # Symlink strictly read-only input data directories (zero .py code)
    exp_work = os.path.join(exp_root, "work")
    os.makedirs(exp_work, exist_ok=True)
    for sub_name in ("s5_scale", "hf_upload_2026-11-25"):
        src_sub = os.path.join(REPO, "work", sub_name)
        if os.path.isdir(src_sub):
            dst_sub = os.path.join(exp_work, sub_name)
            if os.path.islink(dst_sub) or os.path.exists(dst_sub):
                os.unlink(dst_sub)
            os.symlink(src_sub, dst_sub)
    for rel_sub in (os.path.join("qtq_bands_tuned", "units"), os.path.join("qe6_bands_widegrid", "units")):
        src_sub = os.path.join(REPO, "work", rel_sub)
        if os.path.isdir(src_sub):
            dst_sub = os.path.join(exp_work, rel_sub)
            os.makedirs(os.path.dirname(dst_sub), exist_ok=True)
            if os.path.islink(dst_sub) or os.path.exists(dst_sub):
                os.unlink(dst_sub)
            os.symlink(src_sub, dst_sub)

    exp_fdir = os.path.join(exp_root, "results", folder)
    exp_parts = os.path.join(exp_fdir, "parts")
    orig_parts = os.path.join(RESULTS, folder, "parts")

    assert os.path.isdir(exp_fdir), f"Missing clean export folder: {exp_fdir}"
    assert os.path.isdir(orig_parts), f"Missing original parts folder: {orig_parts}"

    if os.path.exists(exp_parts):
        shutil.rmtree(exp_parts)
    os.makedirs(exp_parts, exist_ok=True)

    # Symlink all original files (unsampled 90% + metadata JSONs)
    for fn in os.listdir(orig_parts):
        if fn.startswith("."):
            continue
        src = os.path.join(orig_parts, fn)
        if os.path.isfile(src):
            os.symlink(src, os.path.join(exp_parts, fn))

    # Overwrite sampled 10% files with freshly computed run_a copies
    n_substituted = 0
    for fn, run_a_path in run_a_files_map.items():
        dst = os.path.join(exp_parts, fn)
        if os.path.islink(dst) or os.path.exists(dst):
            os.unlink(dst)
        shutil.copy2(run_a_path, dst)
        n_substituted += 1

    # Special dependency: upstream read-only parts/ needed by vit, extra, and fdp aggregators
    if folder in ("2026-11_bands_disjoint_pool_vit", "2026-11_bands_disjoint_pool_extra"):
        dep_folders = ["2026-11_bands_disjoint_pool"]
        if folder == "2026-11_bands_disjoint_pool_extra":
            dep_folders.append("2026-11_bands_disjoint_pool_vit")
        for dep_f in dep_folders:
            dep_orig = os.path.join(RESULTS, dep_f, "parts")
            dep_exp = os.path.join(exp_root, "results", dep_f, "parts")
            if os.path.exists(dep_exp):
                shutil.rmtree(dep_exp)
            os.makedirs(dep_exp, exist_ok=True)
            for fn in os.listdir(dep_orig):
                if fn.startswith("."):
                    continue
                src = os.path.join(dep_orig, fn)
                if os.path.isfile(src):
                    os.symlink(src, os.path.join(dep_exp, fn))
            dep_run_a = os.path.join(PARTS_ROOT, dep_f, "run_a")
            if os.path.isdir(dep_run_a):
                for fn in os.listdir(dep_run_a):
                    if fn.endswith(".csv"):
                        dst = os.path.join(dep_exp, fn)
                        if os.path.islink(dst) or os.path.exists(dst):
                            os.unlink(dst)
                        shutil.copy2(os.path.join(dep_run_a, fn), dst)
    elif folder == "2026-11_favourable_regime_disjoint_pool":
        for dep_f in ("2026-11_favourable_regime_train_only", "2026-11_favourable_regime"):
            dep_orig = os.path.join(RESULTS, dep_f, "parts")
            dep_exp = os.path.join(exp_root, "results", dep_f, "parts")
            if os.path.isdir(dep_orig):
                if os.path.islink(dep_exp) or os.path.exists(dep_exp):
                    if os.path.islink(dep_exp):
                        os.unlink(dep_exp)
                    else:
                        shutil.rmtree(dep_exp)
                os.symlink(dep_orig, dep_exp)

    agg_script = os.path.join(exp_fdir, AGG_SCRIPTS[folder])
    assert os.path.isfile(agg_script), f"Missing aggregator in clean export: {agg_script}"

    env = os.environ.copy()
    env["RD_EXPORT"] = exp_root
    env["PYTHONPATH"] = f"{PYHOOK}:{exp_root}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    cmd_agg = [sys.executable, "-B", "-u", agg_script]
    if folder == "2026-11_bands_disjoint_pool_extra":
        cmd_agg.append("--require-vit")
    res = subprocess.run(
        cmd_agg,
        cwd=exp_root, env=env, capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Clean-export aggregator failed for {folder} (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    return exp_fdir, exp_root, n_substituted


def compare_folder_tables(folder, orig_dir, clean_dir):
    """Compare clean-export substituted aggregate tables vs original committed tables under LIMIT = 0.0042."""
    cell_changes = []
    fam_changes = []
    n_cells_total = 0
    n_cells_changed = 0
    n_cells_gt_limit = 0
    max_cell_move = 0.0
    max_cell_label = ""
    n_fam_total = 0
    n_fam_changed = 0
    n_raw_verdict_changed = 0
    n_holm_verdict_changed = 0

    if folder == "2026-11_repro_20_original":
        oc = pd.read_csv(os.path.join(orig_dir, "coreset_strategies_5_9_11_cells.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "coreset_strategies_5_9_11_cells.csv"))
        keys = ["data_type", "prep", "seeds_set", "metric", "band", "family", "model", "q", "first", "second"]
        m = oc.merge(cc, on=keys, suffixes=("_orig", "_clean"))
        assert len(m) == len(oc) == len(cc)
        for _, r in m.iterrows():
            n_cells_total += 1
            d_orig, d_clean = float(r["mean_delta_orig"]), float(r["mean_delta_clean"])
            move = abs(d_clean - d_orig)
            v_chg = str(r["verdict_holm_orig"]) != str(r["verdict_holm_clean"])
            if move > TOL_FLOAT:
                n_cells_changed += 1
            if v_chg:
                n_holm_verdict_changed += 1
            if move > max_cell_move:
                max_cell_move = move
                max_cell_label = f"dt{r['data_type']}|{r['seeds_set']}|{r['family']}|{r['model']}|q={r['q']}"
            if move > LIMIT:
                n_cells_gt_limit += 1
            if move > LIMIT or v_chg:
                cell_changes.append({
                    "folder": folder, "scope": f"dt{r['data_type']}/{r['seeds_set']}/{r['metric']}",
                    "cell": f"{r['family']}|{r['model']}|q={r['q']}",
                    "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                    "exceeds_00042": bool(move > LIMIT),
                    "verdict_orig": str(r["verdict_holm_orig"]), "verdict_clean": str(r["verdict_holm_clean"]),
                })
        # Also check band_c_candidates_20subsets mean_test_f1 & mean_test_auc
        obc = pd.read_csv(os.path.join(orig_dir, "band_c_candidates_20subsets.csv"))
        cbc = pd.read_csv(os.path.join(clean_dir, "band_c_candidates_20subsets.csv"))
        mbc = obc.merge(cbc, on=["prep", "seeds_set", "feature_space", "candidate"], suffixes=("_orig", "_clean"))
        for _, r in mbc.iterrows():
            for col in ("mean_test_f1", "mean_test_auc"):
                n_cells_total += 1
                d_orig, d_clean = float(r[f"{col}_orig"]), float(r[f"{col}_clean"])
                move = abs(d_clean - d_orig)
                if move > TOL_FLOAT:
                    n_cells_changed += 1
                if move > max_cell_move:
                    max_cell_move = move
                    max_cell_label = f"bandC|{r['seeds_set']}|{r['feature_space']}|{r['candidate']}|{col}"
                if move > LIMIT:
                    n_cells_gt_limit += 1
                    cell_changes.append({
                        "folder": folder, "scope": f"bandC/{r['seeds_set']}/{col}",
                        "cell": f"{r['feature_space']}|{r['candidate']}",
                        "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                        "exceeds_00042": True, "verdict_orig": "", "verdict_clean": "",
                    })
        # Family tables: wpool_refit_20subsets.csv + coreset_strategies_5_9_11_summary.csv + decision.json
        owp = pd.read_csv(os.path.join(orig_dir, "wpool_refit_20subsets.csv"))
        cwp = pd.read_csv(os.path.join(clean_dir, "wpool_refit_20subsets.csv"))
        mwp = owp.merge(cwp, on=["seeds_set", "prep", "metric", "family", "first", "second"], suffixes=("_orig", "_clean"))
        for _, r in mwp.iterrows():
            n_fam_total += 1
            chg = str(r["verdict_orig"]) != str(r["verdict_clean"])
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": f"wpool/{r['seeds_set']}/{r['metric']}",
                "family": str(r["family"]), "primary": True,
                "orig_mean": float(r["mean_delta_orig"]), "clean_mean": float(r["mean_delta_clean"]),
                "abs_diff": abs(float(r["mean_delta_clean"]) - float(r["mean_delta_orig"])),
                "orig_p": float(r["p_signflip_orig"]), "clean_p": float(r["p_signflip_clean"]),
                "orig_verdict": str(r["verdict_orig"]), "clean_verdict": str(r["verdict_clean"]),
                "verdict_changed": chg,
            })
        ocs = pd.read_csv(os.path.join(orig_dir, "coreset_strategies_5_9_11_summary.csv"))
        ccs = pd.read_csv(os.path.join(clean_dir, "coreset_strategies_5_9_11_summary.csv"))
        mcs = ocs.merge(ccs, on=["data_type", "prep", "seeds_set", "metric", "band", "family", "encoders"], suffixes=("_orig", "_clean"))
        for _, r in mcs.iterrows():
            n_fam_total += 1
            chg = str(r["verdict_orig"]) != str(r["verdict_clean"])
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": f"dt{r['data_type']}/{r['seeds_set']}/{r['metric']}",
                "family": str(r["family"]), "primary": True,
                "orig_mean": float(r["mean_delta_orig"]), "clean_mean": float(r["mean_delta_clean"]),
                "abs_diff": abs(float(r["mean_delta_clean"]) - float(r["mean_delta_orig"])),
                "orig_p": float(r["p_signflip_orig"]), "clean_p": float(r["p_signflip_clean"]),
                "orig_verdict": str(r["verdict_orig"]), "clean_verdict": str(r["verdict_clean"]),
                "verdict_changed": chg,
            })
        od = json.load(open(os.path.join(orig_dir, "decision.json"), "r", encoding="utf-8"))
        cd = json.load(open(os.path.join(clean_dir, "decision.json"), "r", encoding="utf-8"))
        for fname in ("reproduced_equal_20subset_rows", "not_equal_20subset_rows"):
            n_fam_total += 1
            vo, vc = od.get(fname), cd.get(fname)
            chg = str(vo) != str(vc)
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "decision", "family": fname, "primary": True,
                "orig_mean": np.nan, "clean_mean": np.nan, "abs_diff": np.nan,
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": str(vo), "clean_verdict": str(vc), "verdict_changed": chg,
            })

    elif folder in ("2026-11_bands_disjoint_pool", "2026-11_bands_disjoint_pool_vit"):
        oc = pd.read_csv(os.path.join(orig_dir, "cells.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "cells.csv"))
        keys = ["prep", "metric", "holm_group", "family", "model", "q", "first", "second"]
        m = oc.merge(cc, on=keys, suffixes=("_orig", "_clean"))
        assert len(m) == len(oc) == len(cc)
        for _, r in m.iterrows():
            n_cells_total += 1
            d_orig = float(r["delta_mean_orig"])
            d_clean = float(r["delta_mean_clean"])
            move = abs(d_clean - d_orig)
            raw_chg = str(r["verdict_raw_orig"]) != str(r["verdict_raw_clean"])
            holm_chg = str(r["verdict_holm_orig"]) != str(r["verdict_holm_clean"])
            if move > TOL_FLOAT:
                n_cells_changed += 1
            if raw_chg:
                n_raw_verdict_changed += 1
            if holm_chg:
                n_holm_verdict_changed += 1
            if move > max_cell_move:
                max_cell_move = move
                max_cell_label = f"{r['prep']}|{r['metric']}|{r['family']}|{r['model']}|q={r['q']}"
            if move > LIMIT:
                n_cells_gt_limit += 1
            if move > LIMIT or raw_chg or holm_chg:
                cell_changes.append({
                    "folder": folder,
                    "scope": f"{r['prep']}/{r['metric']}",
                    "cell": f"{r['family']}|{r['model']}|q={r['q']}",
                    "orig_value": d_orig,
                    "clean_value": d_clean,
                    "abs_diff": move,
                    "exceeds_00042": bool(move > LIMIT),
                    "verdict_orig": f"raw={r['verdict_raw_orig']};holm={r['verdict_holm_orig']}",
                    "verdict_clean": f"raw={r['verdict_raw_clean']};holm={r['verdict_holm_clean']}",
                })

        of = pd.read_csv(os.path.join(orig_dir, "family_level.csv"))
        cf = pd.read_csv(os.path.join(clean_dir, "family_level.csv"))
        fkeys = ["prep", "metric", "holm_group", "family", "first", "second"]
        fm = of.merge(cf, on=fkeys, suffixes=("_orig", "_clean"))
        assert len(fm) == len(of) == len(cf)
        for _, r in fm.iterrows():
            n_fam_total += 1
            chg = str(r["verdict_orig"]) != str(r["verdict_clean"])
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder,
                "scope": f"{r['prep']}/{r['metric']}",
                "family": str(r["family"]),
                "primary": bool(r["primary_11_orig"]),
                "orig_mean": float(r["mean_delta_orig"]),
                "clean_mean": float(r["mean_delta_clean"]),
                "abs_diff": abs(float(r["mean_delta_clean"]) - float(r["mean_delta_orig"])),
                "orig_p": float(r["p_holm_orig"]),
                "clean_p": float(r["p_holm_clean"]),
                "orig_verdict": str(r["verdict_orig"]),
                "clean_verdict": str(r["verdict_clean"]),
                "verdict_changed": chg,
            })

    elif folder == "2026-11_scale_disjoint_pool":
        op = pd.read_csv(os.path.join(orig_dir, "paired_tests.csv"))
        cp = pd.read_csv(os.path.join(clean_dir, "paired_tests.csv"))
        keys = ["reading", "contrast", "metric", "prep", "model", "q_label"]
        m = op.merge(cp, on=keys, suffixes=("_orig", "_clean"))
        assert len(m) == len(op) == len(cp)
        for _, r in m.iterrows():
            n_cells_total += 1
            d_orig = float(r["mean_diff_orig"])
            d_clean = float(r["mean_diff_clean"])
            move = abs(d_clean - d_orig)
            v_chg = (str(r["verdict_orig"]) != str(r["verdict_clean"])) or (
                str(r["verdict_signflip_orig"]) != str(r["verdict_signflip_clean"])
            )
            if move > TOL_FLOAT:
                n_cells_changed += 1
            if v_chg:
                n_holm_verdict_changed += 1
            if move > max_cell_move:
                max_cell_move = move
                max_cell_label = f"{r['reading']}|{r['prep']}|{r['metric']}|{r['contrast']}|{r['model']}|q={r['q_label']}"
            if move > LIMIT:
                n_cells_gt_limit += 1
            if move > LIMIT or v_chg:
                cell_changes.append({
                    "folder": folder,
                    "scope": f"{r['reading']}/{r['prep']}/{r['metric']}",
                    "cell": f"{r['contrast']}|{r['model']}|q={r['q_label']}",
                    "orig_value": d_orig,
                    "clean_value": d_clean,
                    "abs_diff": move,
                    "exceeds_00042": bool(move > LIMIT),
                    "verdict_orig": f"t={r['verdict_orig']};sf={r['verdict_signflip_orig']}",
                    "verdict_clean": f"t={r['verdict_clean']};sf={r['verdict_signflip_clean']}",
                })
        # Family-level verdicts from threshold.csv + decision.json
        od = json.load(open(os.path.join(orig_dir, "decision.json"), "r", encoding="utf-8"))
        cd = json.load(open(os.path.join(clean_dir, "decision.json"), "r", encoding="utf-8"))
        fam_checks = [
            ("outcome", od.get("outcome"), cd.get("outcome")),
            ("c1_brackets_match", od.get("c1_all_brackets_match_stored"), cd.get("c1_all_brackets_match_stored")),
            ("any_quantum_higher", od.get("any_quantum_higher_c2_or_s3"), cd.get("any_quantum_higher_c2_or_s3")),
            ("c3_unscaled_fails", od.get("c3_unscaled_fails_majority_and_auc_collapses"), cd.get("c3_unscaled_fails_majority_and_auc_collapses")),
            ("c2_f1_stored_counts", json.dumps(od.get("c2_f1_stored_rule"), sort_keys=True), json.dumps(cd.get("c2_f1_stored_rule"), sort_keys=True)),
            ("c2_f1_signflip_counts", json.dumps(od.get("c2_f1_signflip_rule"), sort_keys=True), json.dumps(cd.get("c2_f1_signflip_rule"), sort_keys=True)),
        ]
        for fname, vo, vc in fam_checks:
            n_fam_total += 1
            chg = str(vo) != str(vc)
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "decision", "family": fname, "primary": True,
                "orig_mean": np.nan, "clean_mean": np.nan, "abs_diff": np.nan,
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": str(vo), "clean_verdict": str(vc), "verdict_changed": chg,
            })

    elif folder == "2026-11_larger_n_disjoint_cpu":
        oc = pd.read_csv(os.path.join(orig_dir, "cells_summary.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "cells_summary.csv"))
        keys = ["arm", "encoder", "q", "N_train"]
        m = oc.merge(cc, on=keys, suffixes=("_orig", "_clean"))
        assert len(m) == len(oc) == len(cc)
        for _, r in m.iterrows():
            for mcol in ("gap_auc_q_minus_rbf", "gap_f1_q_minus_rbf"):
                n_cells_total += 1
                d_orig, d_clean = float(r[f"{mcol}_orig"]), float(r[f"{mcol}_clean"])
                move = abs(d_clean - d_orig)
                v_chg = (str(r["advantage_0005_orig"]) != str(r["advantage_0005_clean"])) or (
                    str(r["equivalent_0005_orig"]) != str(r["equivalent_0005_clean"])
                )
                if move > TOL_FLOAT:
                    n_cells_changed += 1
                if v_chg and mcol == "gap_auc_q_minus_rbf":
                    n_holm_verdict_changed += 1
                if move > max_cell_move:
                    max_cell_move = move
                    max_cell_label = f"{r['arm']}|{r['encoder']}|q={r['q']}|N={r['N_train']}|{mcol}"
                if move > LIMIT:
                    n_cells_gt_limit += 1
                if move > LIMIT or (v_chg and mcol == "gap_auc_q_minus_rbf"):
                    cell_changes.append({
                        "folder": folder, "scope": mcol,
                        "cell": f"{r['arm']}|{r['encoder']}|q={r['q']}|N={r['N_train']}",
                        "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                        "exceeds_00042": bool(move > LIMIT),
                        "verdict_orig": f"adv={r['advantage_0005_orig']};eq={r['equivalent_0005_orig']}",
                        "verdict_clean": f"adv={r['advantage_0005_clean']};eq={r['equivalent_0005_clean']}",
                    })
        od = json.load(open(os.path.join(orig_dir, "decision.json"), "r", encoding="utf-8"))
        cd = json.load(open(os.path.join(clean_dir, "decision.json"), "r", encoding="utf-8"))
        for fname in ("verdict", "cpu_coreset_16k_reproducible", "coreset_vs_random_16k_cells_that_matter"):
            n_fam_total += 1
            vo, vc = od.get(fname), cd.get(fname)
            chg = str(vo) != str(vc)
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "decision", "family": fname, "primary": True,
                "orig_mean": np.nan, "clean_mean": np.nan, "abs_diff": np.nan,
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": str(vo), "clean_verdict": str(vc), "verdict_changed": chg,
            })

    elif folder in (
        "2026-11_finite_shot_large_q_train_only",
        "2026-11_finite_shot_disjoint_pool",
        "2026-11_finite_shot_large_q_disjoint_pool",
    ):
        oc = pd.read_csv(os.path.join(orig_dir, "cell_summary.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "cell_summary.csv"))
        keys = [k for k in ["model", "q", "beta_name", "arm", "shots", "level"] if k in oc.columns]
        m = oc.merge(cc, on=keys, suffixes=("_orig", "_clean"))
        assert len(m) == len(oc) == len(cc)
        for _, r in m.iterrows():
            for mcol in ("f1_mean", "auc_mean"):
                n_cells_total += 1
                d_orig, d_clean = float(r[f"{mcol}_orig"]), float(r[f"{mcol}_clean"])
                move = abs(d_clean - d_orig)
                if move > TOL_FLOAT:
                    n_cells_changed += 1
                if move > max_cell_move:
                    max_cell_move = move
                    max_cell_label = f"{r['model']}|q={r['q']}|{r['level']}|{mcol}"
                if move > LIMIT:
                    n_cells_gt_limit += 1
                    cell_changes.append({
                        "folder": folder, "scope": mcol,
                        "cell": f"{r['model']}|q={r['q']}|{r['level']}",
                        "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                        "exceeds_00042": True, "verdict_orig": "", "verdict_clean": "",
                    })
        # Family verdicts: R1 (S_tol + within_4096) and R2 (ahead_holm, behind_holm)
        or1 = pd.read_csv(os.path.join(orig_dir, "reading_R1_shot_tolerance.csv"))
        cr1 = pd.read_csv(os.path.join(clean_dir, "reading_R1_shot_tolerance.csv"))
        r1_keys = [k for k in ["metric", "mode", "model", "q", "beta_name"] if k in or1.columns]
        mr1 = or1.merge(cr1, on=r1_keys, suffixes=("_orig", "_clean"))
        stol_col = "S_tol_boot90" if "S_tol_boot90" in or1.columns else "S_tol"
        w4096_col = "within_boot90_4096" if "within_boot90_4096" in or1.columns else "within_4096"
        for _, r in mr1.iterrows():
            n_fam_total += 1
            vo = f"S_tol={r[stol_col + '_orig']};w4096={r[w4096_col + '_orig']}"
            vc = f"S_tol={r[stol_col + '_clean']};w4096={r[w4096_col + '_clean']}"
            chg = vo != vc
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": f"R1/{r['metric']}/{r['mode']}",
                "family": f"{r['model']}|q={r['q']}", "primary": str(r["metric"]) == "test_f1" and str(r["mode"]) == "psd",
                "orig_mean": float(r["delta_4096_orig"]), "clean_mean": float(r["delta_4096_clean"]),
                "abs_diff": abs(float(r["delta_4096_clean"]) - float(r["delta_4096_orig"])),
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": vo, "clean_verdict": vc, "verdict_changed": chg,
            })
        or2 = pd.read_csv(os.path.join(orig_dir, "reading_R2_parity.csv"))
        cr2 = pd.read_csv(os.path.join(clean_dir, "reading_R2_parity.csv"))
        mr2 = or2.merge(cr2, on=["metric", "level"], suffixes=("_orig", "_clean"))
        for _, r in mr2.iterrows():
            n_fam_total += 1
            vo = f"ahead={r['ahead_holm_orig']};behind={r['behind_holm_orig']}"
            vc = f"ahead={r['ahead_holm_clean']};behind={r['behind_holm_clean']}"
            chg = vo != vc
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": f"R2/{r['metric']}", "family": str(r["level"]),
                "primary": str(r["metric"]) == "test_f1",
                "orig_mean": float(r["mean_delta_over_cells_orig"]),
                "clean_mean": float(r["mean_delta_over_cells_clean"]),
                "abs_diff": abs(float(r["mean_delta_over_cells_clean"]) - float(r["mean_delta_over_cells_orig"])),
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": vo, "clean_verdict": vc, "verdict_changed": chg,
            })

    elif folder == "2026-11_pool_coverage":
        oc = pd.read_csv(os.path.join(orig_dir, "coverage_summary.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "coverage_summary.csv"))
        m = oc.merge(cc, on=["definition"], suffixes=("_orig", "_clean"))
        for _, r in m.iterrows():
            for col in ("pool_coverage_share", "total_private_share", "outside_private_share"):
                n_cells_total += 1
                move = abs(float(r[f"{col}_clean"]) - float(r[f"{col}_orig"]))
                if move > TOL_FLOAT:
                    n_cells_changed += 1
                if move > max_cell_move:
                    max_cell_move = move
                    max_cell_label = f"{r['definition']}|{col}"
                if move > LIMIT:
                    n_cells_gt_limit += 1
            n_fam_total += 1
            vo = f"n_elig={r['n_eligible_patients_orig']};out={r['n_outside_pool_eligible_orig']};met={r['exp_d_threshold_11850_met_orig']}"
            vc = f"n_elig={r['n_eligible_patients_clean']};out={r['n_outside_pool_eligible_clean']};met={r['exp_d_threshold_11850_met_clean']}"
            chg = vo != vc
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "coverage", "family": str(r["definition"]),
                "primary": bool(r["is_primary_orig"]),
                "orig_mean": float(r["pool_coverage_share_orig"]), "clean_mean": float(r["pool_coverage_share_clean"]),
                "abs_diff": abs(float(r["pool_coverage_share_clean"]) - float(r["pool_coverage_share_orig"])),
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": vo, "clean_verdict": vc, "verdict_changed": chg,
            })

    elif folder == "2026-11_interpretability_disjoint_pool":
        oc = pd.read_csv(os.path.join(orig_dir, "readings_s8_cells.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "readings_s8_cells.csv"))
        m = oc.merge(cc, on=["design", "reading", "encoder", "q"], suffixes=("_orig", "_clean"))
        assert len(m) == len(oc) == len(cc)
        for _, r in m.iterrows():
            n_cells_total += 1
            d_orig, d_clean = float(r["metric_point_orig"]), float(r["metric_point_clean"])
            move = abs(d_clean - d_orig)
            v_chg = str(r["holds_orig"]) != str(r["holds_clean"])
            if move > TOL_FLOAT:
                n_cells_changed += 1
            if v_chg:
                n_holm_verdict_changed += 1
            if move > max_cell_move:
                max_cell_move = move
                max_cell_label = f"{r['design']}|{r['reading']}|{r['encoder']}|q={r['q']}"
            if move > LIMIT:
                n_cells_gt_limit += 1
            if move > LIMIT or v_chg:
                cell_changes.append({
                    "folder": folder, "scope": f"{r['design']}/{r['reading']}",
                    "cell": f"{r['encoder']}|q={r['q']}",
                    "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                    "exceeds_00042": bool(move > LIMIT),
                    "verdict_orig": str(r["holds_orig"]), "verdict_clean": str(r["holds_clean"]),
                })
        # Family verdicts from readings_s8_summary.csv + decision.json
        os_sum = pd.read_csv(os.path.join(orig_dir, "readings_s8_summary.csv"))
        cs_sum = pd.read_csv(os.path.join(clean_dir, "readings_s8_summary.csv"))
        ms = os_sum.merge(cs_sum, on=["reading", "encoder"], suffixes=("_orig", "_clean"))
        for _, r in ms.iterrows():
            for dcol in ("original_20_verdict", "groups_18_verdict"):
                n_fam_total += 1
                vo, vc = str(r[f"{dcol}_orig"]), str(r[f"{dcol}_clean"])
                chg = vo != vc
                if chg:
                    n_fam_changed += 1
                fam_changes.append({
                    "folder": folder, "scope": dcol, "family": f"{r['reading']}|{r['encoder']}", "primary": True,
                    "orig_mean": np.nan, "clean_mean": np.nan, "abs_diff": np.nan,
                    "orig_p": np.nan, "clean_p": np.nan,
                    "orig_verdict": vo, "clean_verdict": vc, "verdict_changed": chg,
                })
        od = json.load(open(os.path.join(orig_dir, "decision.json"), "r", encoding="utf-8"))
        cd = json.load(open(os.path.join(clean_dir, "decision.json"), "r", encoding="utf-8"))
        for fname in ("verdict_20_original_subsets", "verdict_18_random_groups", "s8_primary_verdicts_matched_20", "s8_primary_verdicts_matched_18"):
            n_fam_total += 1
            vo, vc = od.get(fname), cd.get(fname)
            chg = str(vo) != str(vc)
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "decision", "family": fname, "primary": True,
                "orig_mean": np.nan, "clean_mean": np.nan, "abs_diff": np.nan,
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": str(vo), "clean_verdict": str(vc), "verdict_changed": chg,
            })

    elif folder == "2026-11_bands_disjoint_pool_extra":
        oc = pd.read_csv(os.path.join(orig_dir, "widegrid_cells.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "widegrid_cells.csv"))
        keys = ["encoder_set", "subset_set", "prep", "metric", "holm_group", "family", "model", "q", "first", "second"]
        m = oc.merge(cc, on=keys, suffixes=("_orig", "_clean"))
        assert len(m) == len(oc) == len(cc)
        for _, r in m.iterrows():
            n_cells_total += 1
            d_orig, d_clean = float(r["delta_mean_orig"]), float(r["delta_mean_clean"])
            move = abs(d_clean - d_orig)
            raw_chg = str(r["verdict_raw_orig"]) != str(r["verdict_raw_clean"])
            holm_chg = str(r["verdict_holm_orig"]) != str(r["verdict_holm_clean"])
            if move > TOL_FLOAT:
                n_cells_changed += 1
            if raw_chg:
                n_raw_verdict_changed += 1
            if holm_chg:
                n_holm_verdict_changed += 1
            if move > max_cell_move:
                max_cell_move = move
                max_cell_label = f"{r['encoder_set']}|{r['subset_set']}|{r['prep']}|{r['metric']}|{r['family']}|{r['model']}|q={r['q']}"
            if move > LIMIT:
                n_cells_gt_limit += 1
            if move > LIMIT or raw_chg or holm_chg:
                cell_changes.append({
                    "folder": folder, "scope": f"{r['encoder_set']}/{r['subset_set']}/{r['prep']}/{r['metric']}",
                    "cell": f"{r['family']}|{r['model']}|q={r['q']}",
                    "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                    "exceeds_00042": bool(move > LIMIT),
                    "verdict_orig": f"raw={r['verdict_raw_orig']};holm={r['verdict_holm_orig']}",
                    "verdict_clean": f"raw={r['verdict_raw_clean']};holm={r['verdict_holm_clean']}",
                })
        # Family tables: widegrid_family_level.csv + nocx_family_level.csv
        for fname_csv in ("widegrid_family_level.csv", "nocx_family_level.csv"):
            of = pd.read_csv(os.path.join(orig_dir, fname_csv))
            cf = pd.read_csv(os.path.join(clean_dir, fname_csv))
            fkeys = ["encoder_set", "subset_set", "prep", "metric", "holm_group", "family", "first", "second"]
            fm = of.merge(cf, on=fkeys, suffixes=("_orig", "_clean"))
            assert len(fm) == len(of) == len(cf)
            for _, r in fm.iterrows():
                n_fam_total += 1
                chg = str(r["verdict_orig"]) != str(r["verdict_clean"])
                if chg:
                    n_fam_changed += 1
                fam_changes.append({
                    "folder": folder,
                    "scope": f"{fname_csv[:-4]}/{r['encoder_set']}/{r['subset_set']}/{r['prep']}/{r['metric']}",
                    "family": str(r["family"]),
                    "primary": str(r["encoder_set"]) == "3enc" and str(r["subset_set"]) == "full18" and str(r["prep"]) == "train_only",
                    "orig_mean": float(r["mean_delta_orig"]), "clean_mean": float(r["mean_delta_clean"]),
                    "abs_diff": abs(float(r["mean_delta_clean"]) - float(r["mean_delta_orig"])),
                    "orig_p": float(r["p_holm_orig"]), "clean_p": float(r["p_holm_clean"]),
                    "orig_verdict": str(r["verdict_orig"]), "clean_verdict": str(r["verdict_clean"]),
                    "verdict_changed": chg,
                })

    elif folder == "2026-11_favourable_regime_disjoint_pool":
        # Cell-level tables: cells.csv (Tier 2a by q), stage_by_q.csv (Tier 2b by q), s20_stage_by_q.csv (Item D by q)
        cell_specs = [
            ("cells.csv", ["prep", "variant", "model", "q", "quantum_arm", "comparator", "metric"], "t2a"),
            ("stage_by_q.csv", ["stage", "quantum_arm", "model", "q", "comparator"], "t2b"),
            ("s20_stage_by_q.csv", ["cohort", "stage", "quantum_arm", "model", "q", "comparator"], "s20"),
        ]
        for fname_csv, keys, tag in cell_specs:
            oc = pd.read_csv(os.path.join(orig_dir, fname_csv))
            cc = pd.read_csv(os.path.join(clean_dir, fname_csv))
            m = oc.merge(cc, on=keys, suffixes=("_orig", "_clean"))
            assert len(m) == len(oc) == len(cc), f"{folder} {fname_csv} merge mismatch"
            for _, r in m.iterrows():
                n_cells_total += 1
                d_orig, d_clean = float(r["delta_mean_orig"]), float(r["delta_mean_clean"])
                move = abs(d_clean - d_orig)
                v_chg = str(r["reading_adj_12_orig"]) != str(r["reading_adj_12_clean"])
                if move > TOL_FLOAT:
                    n_cells_changed += 1
                if v_chg:
                    n_holm_verdict_changed += 1
                lbl = "|".join(str(r[k]) for k in keys)
                if move > max_cell_move:
                    max_cell_move = move
                    max_cell_label = f"{tag}|{lbl}"
                if move > LIMIT:
                    n_cells_gt_limit += 1
                if move > LIMIT or v_chg:
                    cell_changes.append({
                        "folder": folder, "scope": tag, "cell": lbl,
                        "orig_value": d_orig, "clean_value": d_clean, "abs_diff": move,
                        "exceeds_00042": bool(move > LIMIT),
                        "verdict_orig": str(r["reading_adj_12_orig"]),
                        "verdict_clean": str(r["reading_adj_12_clean"]),
                    })
        # Family-level tables: contrasts.csv, stage_contrasts.csv, s20_stage_contrasts.csv, decision.json
        fam_specs = [
            ("contrasts.csv", ["prep", "label", "variant", "model", "quantum_arm", "comparator", "metric"], "t2a_contrasts"),
            ("stage_contrasts.csv", ["stage", "quantum_arm", "model", "comparator"], "t2b_stages"),
            ("s20_stage_contrasts.csv", ["cohort", "seedset", "stage", "quantum_arm", "model", "comparator"], "s20_stages"),
        ]
        for fname_csv, fkeys, tag in fam_specs:
            of = pd.read_csv(os.path.join(orig_dir, fname_csv))
            cf = pd.read_csv(os.path.join(clean_dir, fname_csv))
            fm = of.merge(cf, on=fkeys, suffixes=("_orig", "_clean"))
            assert len(fm) == len(of) == len(cf), f"{folder} {fname_csv} merge mismatch"
            has_h2 = "reading_holm_2_orig" in fm.columns
            for _, r in fm.iterrows():
                n_fam_total += 1
                vo = f"adj12={r['reading_adj_12_orig']};h2={r['reading_holm_2_orig']}" if has_h2 else str(r["reading_adj_12_orig"])
                vc = f"adj12={r['reading_adj_12_clean']};h2={r['reading_holm_2_clean']}" if has_h2 else str(r["reading_adj_12_clean"])
                chg = vo != vc
                if chg:
                    n_fam_changed += 1
                is_prim = (
                    (str(r.get("prep", "train_only")) == "train_only")
                    and (str(r.get("variant", "bsp_r2")) == "bsp_r2")
                    and (str(r.get("label", "huang")) == "huang")
                )
                fam_changes.append({
                    "folder": folder, "scope": tag,
                    "family": "|".join(str(r[k]) for k in fkeys),
                    "primary": bool(is_prim),
                    "orig_mean": float(r["delta_mean_orig"]), "clean_mean": float(r["delta_mean_clean"]),
                    "abs_diff": abs(float(r["delta_mean_clean"]) - float(r["delta_mean_orig"])),
                    "orig_p": float(r["p_adj_12_orig"]), "clean_p": float(r["p_adj_12_clean"]),
                    "orig_verdict": vo, "clean_verdict": vc, "verdict_changed": chg,
                })
        od = json.load(open(os.path.join(orig_dir, "decision.json"), "r", encoding="utf-8"))
        cd = json.load(open(os.path.join(clean_dir, "decision.json"), "r", encoding="utf-8"))
        dec_pairs = [
            ("tier2a_outcome", od.get("tier2a_outcome"), cd.get("tier2a_outcome")),
            ("tier2a_T1_lead_holds_adj_12", od.get("tier2a_T1_lead_holds_adj_12"), cd.get("tier2a_T1_lead_holds_adj_12")),
            ("tier2a_T2_size_holds", od.get("tier2a_T2_size_holds"), cd.get("tier2a_T2_size_holds")),
        ]
        for st_k, st_v in sorted((od.get("tier2b_stage_outcomes") or {}).items()):
            dec_pairs.append((f"t2b_{st_k}", st_v.get("outcome"), (cd.get("tier2b_stage_outcomes") or {}).get(st_k, {}).get("outcome")))
        for st_k, st_v in sorted((od.get("s20_stage_outcomes") or {}).items()):
            dec_pairs.append((f"s20_{st_k}", st_v.get("outcome"), (cd.get("s20_stage_outcomes") or {}).get(st_k, {}).get("outcome")))
        for fname, vo, vc in dec_pairs:
            n_fam_total += 1
            chg = str(vo) != str(vc)
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "decision", "family": fname, "primary": True,
                "orig_mean": np.nan, "clean_mean": np.nan, "abs_diff": np.nan,
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": str(vo), "clean_verdict": str(vc), "verdict_changed": chg,
            })

    elif folder == "2026-11_pool_provenance":
        oc = pd.read_csv(os.path.join(orig_dir, "provenance_summary.csv"))
        cc = pd.read_csv(os.path.join(clean_dir, "provenance_summary.csv"))
        m = oc.merge(cc, on=["encoder"], suffixes=("_orig", "_clean"))
        for _, r in m.iterrows():
            for col in ("mean_cosine", "min_cosine", "mean_abs_diff"):
                n_cells_total += 1
                move = abs(float(r[f"{col}_clean"]) - float(r[f"{col}_orig"]))
                if move > TOL_FLOAT:
                    n_cells_changed += 1
                if move > max_cell_move:
                    max_cell_move = move
                    max_cell_label = f"{r['encoder']}|{col}"
                if move > LIMIT:
                    n_cells_gt_limit += 1
            n_fam_total += 1
            vo, vc = str(r["verdict_orig"]), str(r["verdict_clean"])
            chg = vo != vc
            if chg:
                n_fam_changed += 1
            fam_changes.append({
                "folder": folder, "scope": "provenance", "family": str(r["encoder"]), "primary": True,
                "orig_mean": float(r["mean_cosine_orig"]), "clean_mean": float(r["mean_cosine_clean"]),
                "abs_diff": abs(float(r["mean_cosine_clean"]) - float(r["mean_cosine_orig"])),
                "orig_p": np.nan, "clean_p": np.nan,
                "orig_verdict": vo, "clean_verdict": vc, "verdict_changed": chg,
            })

    if n_fam_changed > 0:
        outcome = "not reproduced"
    elif n_cells_gt_limit > 0:
        outcome = "family verdicts reproduced, cell limit exceeded"
    else:
        outcome = "reproduced"

    return {
        "n_cells_total": n_cells_total,
        "n_cells_changed": n_cells_changed,
        "n_cells_gt_limit": n_cells_gt_limit,
        "max_cell_mean_move": float(max_cell_move),
        "max_cell_label": max_cell_label,
        "n_raw_verdict_changed": n_raw_verdict_changed,
        "n_holm_verdict_changed": n_holm_verdict_changed,
        "n_families_total": n_fam_total,
        "n_families_changed": n_fam_changed,
        "outcome": outcome,
    }, cell_changes, fam_changes


def build_env_check():
    """Compare current qml-medimage pip list against results/ENVIRONMENT_qml-medimage.txt."""
    ref_path = os.path.join(RESULTS, "ENVIRONMENT_qml-medimage.txt")
    rows = []
    if not os.path.isfile(ref_path):
        return pd.DataFrame(columns=["package", "expected_version", "actual_version", "status"])
    ref = {}
    for line in open(ref_path, "r", encoding="utf-8"):
        line = line.strip()
        if "==" in line:
            pkg, ver = line.split("==", 1)
            ref[pkg.lower()] = ver.strip()
    res = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True, check=False)
    actual = {}
    if res.returncode == 0:
        for item in json.loads(res.stdout):
            actual[item["name"].lower()] = item["version"]
    for pkg in sorted(set(ref) | set(actual)):
        ev, av = ref.get(pkg, ""), actual.get(pkg, "")
        if ev == av:
            st = "match"
        elif not ev:
            st = "extra_in_current"
        elif not av:
            st = "missing_in_current"
        else:
            st = "version_diff"
        if st != "match":
            rows.append({"package": pkg, "expected_version": ev, "actual_version": av, "status": st})
    return pd.DataFrame(rows, columns=["package", "expected_version", "actual_version", "status"])


def main():
    ap = argparse.ArgumentParser(description="Aggregate production parts/ for DoD #4 and Check F.")
    ap.add_argument("--manifest", default=os.path.join(HERE, "manifest_units.csv"))
    ap.add_argument("--parts-root", default=PARTS_ROOT)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--skip-reagg", action="store_true", help="Skip clean-export re-aggregation (unit diffs only).")
    args = ap.parse_args()

    # Safety guard: NEVER read smoke/
    assert os.path.basename(os.path.normpath(args.parts_root)) != "smoke", "rd_aggregate.py must NEVER read smoke/"
    assert os.path.isfile(args.manifest), f"Missing manifest: {args.manifest}"
    manifest = pd.read_csv(args.manifest)

    repro_unit_rows = []
    det_unit_rows = []
    repro_summary_rows = []
    det_summary_rows = []
    all_cell_changes = []
    all_fam_changes = []

    folders = list(dict.fromkeys(manifest["folder"].tolist()))
    folder_work = []
    for folder in folders:
        sub = manifest[manifest["folder"] == folder].sort_values("sample_order")
        orig_parts = os.path.join(RESULTS, folder, "parts")
        run_a_dir = os.path.join(args.parts_root, folder, "run_a")
        run_b_dir = os.path.join(args.parts_root, folder, "run_b")
        commit = str(sub["commit"].iloc[0])
        n_folder_units = int(sub["n_folder_units"].iloc[0])

        run_a_files_map = {}
        n_diff_node = 0
        n_prov_ok = 0
        f_repro_exact_zero = 0
        f_repro_within_1e12 = 0
        f_repro_max_diff = 0.0
        f_repro_max_metric = ""
        f_repro_score_exact = 0
        f_repro_score_max_diff = 0.0
        f_repro_score_max_metric = ""
        f_repro_hp_diff = 0
        f_repro_hp_total = 0

        det_same_exact = 0
        det_same_1e12 = 0
        det_same_max_diff = 0.0
        det_same_max_metric = ""
        det_same_score_max_diff = 0.0
        det_same_score_max_metric = ""
        det_same_hp_diff = 0
        det_same_hp_total = 0
        det_cross_exact = 0
        det_cross_1e12 = 0
        det_cross_max_diff = 0.0
        det_cross_max_metric = ""
        det_cross_score_exact = 0
        det_cross_score_1e12 = 0
        det_cross_score_max_diff = 0.0
        det_cross_score_max_metric = ""
        det_cross_hp_diff = 0
        det_cross_hp_total = 0
        det_n_same_node_ab = 0
        det_n_diff_node_orig = 0
        n_det = 0

        for _, row in sub.iterrows():
            uid = str(row["unit_id"])
            files = [x for x in str(row["expected_files"]).split(";") if x]
            is_det = int(row["is_det_5pct"]) == 1
            orig_node_str = str(row["orig_node"])
            orig_nodes = {n for n in orig_node_str.split("|") if n and n != "unknown"}

            meta_a_path = os.path.join(run_a_dir, f"meta_{uid}.json")
            assert os.path.isfile(meta_a_path), f"Missing run_a metadata: {meta_a_path}"
            meta_a = json.load(open(meta_a_path, "r", encoding="utf-8"))
            assert meta_a.get("provenance_ok") is True, f"Provenance failed for {folder}/{uid}"
            n_prov_ok += 1
            node_a = str(meta_a["host"])
            diff_node_a = (node_a not in orig_nodes) if orig_nodes else True
            if diff_node_a:
                n_diff_node += 1

            for fn in files:
                run_a_files_map[fn] = os.path.join(run_a_dir, fn)

            cmp_a_orig = compare_unit_files(run_a_dir, orig_parts, files)
            if cmp_a_orig["max_abs_diff"] == 0.0:
                f_repro_exact_zero += 1
            if cmp_a_orig["max_abs_diff"] <= TOL_FLOAT:
                f_repro_within_1e12 += 1
            if cmp_a_orig["max_abs_diff"] > f_repro_max_diff:
                f_repro_max_diff = cmp_a_orig["max_abs_diff"]
                f_repro_max_metric = f"{uid}:{cmp_a_orig['max_diff_metric']}"
            if cmp_a_orig["score_max_abs_diff"] == 0.0:
                f_repro_score_exact += 1
            if cmp_a_orig["score_max_abs_diff"] > f_repro_score_max_diff:
                f_repro_score_max_diff = cmp_a_orig["score_max_abs_diff"]
                f_repro_score_max_metric = f"{uid}:{cmp_a_orig['score_max_diff_metric']}"
            f_repro_hp_diff += cmp_a_orig["hp_diff"]
            f_repro_hp_total += cmp_a_orig["hp_total"]

            repro_unit_rows.append({
                "folder": folder,
                "commit": commit[:8],
                "unit_id": uid,
                "encoder": str(row["encoder"]),
                "is_det_5pct": int(is_det),
                "orig_node": orig_node_str,
                "run_a_node": node_a,
                "different_node": bool(diff_node_a),
                "provenance_ok": True,
                "elapsed_sec_a": float(meta_a["elapsed_sec"]),
                "n_metrics": cmp_a_orig["n_metrics"],
                "n_exact_zero": cmp_a_orig["n_exact"],
                "n_within_1e12": cmp_a_orig["n_within_1e12"],
                "n_gt_1e12": cmp_a_orig["n_gt_1e12"],
                "max_abs_diff_vs_orig": cmp_a_orig["max_abs_diff"],
                "max_diff_metric_vs_orig": cmp_a_orig["max_diff_metric"],
                "score_max_abs_diff_vs_orig": cmp_a_orig["score_max_abs_diff"],
                "score_max_diff_metric_vs_orig": cmp_a_orig["score_max_diff_metric"],
                "hp_total": cmp_a_orig["hp_total"],
                "hp_diff": cmp_a_orig["hp_diff"],
            })

            if is_det:
                n_det += 1
                meta_b_path = os.path.join(run_b_dir, f"meta_{uid}.json")
                assert os.path.isfile(meta_b_path), f"Missing run_b metadata: {meta_b_path}"
                meta_b = json.load(open(meta_b_path, "r", encoding="utf-8"))
                assert meta_b.get("provenance_ok") is True, f"Provenance failed (run_b) for {folder}/{uid}"
                node_b = str(meta_b["host"])
                same_ab_node = (node_a == node_b)
                if same_ab_node:
                    det_n_same_node_ab += 1
                if diff_node_a and (node_b not in orig_nodes if orig_nodes else True):
                    det_n_diff_node_orig += 1

                cmp_ab = compare_unit_files(run_a_dir, run_b_dir, files)
                cmp_b_orig = compare_unit_files(run_b_dir, orig_parts, files)

                if cmp_ab["max_abs_diff"] == 0.0:
                    det_same_exact += 1
                if cmp_ab["max_abs_diff"] <= TOL_FLOAT:
                    det_same_1e12 += 1
                if cmp_ab["max_abs_diff"] > det_same_max_diff:
                    det_same_max_diff = cmp_ab["max_abs_diff"]
                    det_same_max_metric = f"{uid}:{cmp_ab['max_diff_metric']}"
                if cmp_ab["score_max_abs_diff"] > det_same_score_max_diff:
                    det_same_score_max_diff = cmp_ab["score_max_abs_diff"]
                    det_same_score_max_metric = f"{uid}:{cmp_ab['score_max_diff_metric']}"
                det_same_hp_diff += cmp_ab["hp_diff"]
                det_same_hp_total += cmp_ab["hp_total"]

                if cmp_a_orig["max_abs_diff"] == 0.0:
                    det_cross_exact += 1
                if cmp_a_orig["max_abs_diff"] <= TOL_FLOAT:
                    det_cross_1e12 += 1
                if cmp_a_orig["max_abs_diff"] > det_cross_max_diff:
                    det_cross_max_diff = cmp_a_orig["max_abs_diff"]
                    det_cross_max_metric = f"{uid}:{cmp_a_orig['max_diff_metric']}"
                if cmp_a_orig["score_max_abs_diff"] == 0.0:
                    det_cross_score_exact += 1
                if cmp_a_orig["score_max_abs_diff"] <= TOL_FLOAT:
                    det_cross_score_1e12 += 1
                if cmp_a_orig["score_max_abs_diff"] > det_cross_score_max_diff:
                    det_cross_score_max_diff = cmp_a_orig["score_max_abs_diff"]
                    det_cross_score_max_metric = f"{uid}:{cmp_a_orig['score_max_diff_metric']}"
                det_cross_hp_diff += cmp_a_orig["hp_diff"]
                det_cross_hp_total += cmp_a_orig["hp_total"]

                det_unit_rows.append({
                    "folder": folder,
                    "commit": commit[:8],
                    "unit_id": uid,
                    "encoder": str(row["encoder"]),
                    "orig_node": orig_node_str,
                    "run_a_node": node_a,
                    "run_b_node": node_b,
                    "same_node_ab": bool(same_ab_node),
                    "different_node_from_orig": bool(diff_node_a),
                    "n_metrics": cmp_ab["n_metrics"],
                    "same_node_exact_zero": bool(cmp_ab["max_abs_diff"] == 0.0),
                    "same_node_within_1e12": bool(cmp_ab["max_abs_diff"] <= TOL_FLOAT),
                    "same_node_max_abs_diff": cmp_ab["max_abs_diff"],
                    "same_node_max_diff_metric": cmp_ab["max_diff_metric"],
                    "same_node_score_max_abs_diff": cmp_ab["score_max_abs_diff"],
                    "same_node_hp_diff": cmp_ab["hp_diff"],
                    "cross_node_exact_zero": bool(cmp_a_orig["max_abs_diff"] == 0.0),
                    "cross_node_within_1e12": bool(cmp_a_orig["max_abs_diff"] <= TOL_FLOAT),
                    "cross_node_max_abs_diff": cmp_a_orig["max_abs_diff"],
                    "cross_node_max_diff_metric": cmp_a_orig["max_diff_metric"],
                    "cross_node_score_max_abs_diff": cmp_a_orig["score_max_abs_diff"],
                    "cross_node_score_max_diff_metric": cmp_a_orig["score_max_diff_metric"],
                    "cross_node_hp_diff": cmp_a_orig["hp_diff"],
                    "run_b_vs_orig_max_abs_diff": cmp_b_orig["max_abs_diff"],
                })

        n_sampled = int(len(sub))
        print(
            f"[rd_aggregate] unit diffs OK: {folder} (10%={n_sampled}, 5%={n_det}, "
            f"same_exact={det_same_exact}/{n_det} score_max={det_same_score_max_diff:.6g}, "
            f"cross_exact={det_cross_exact}/{n_det} score_exact={det_cross_score_exact}/{n_det} "
            f"cross_score_max={det_cross_score_max_diff:.6g})",
            flush=True,
        )
        folder_work.append((folder, commit, run_a_files_map, {
            "folder": folder,
            "commit": commit[:8],
            "n_folder_units": n_folder_units,
            "n_sampled_10pct": n_sampled,
            "n_provenance_ok": n_prov_ok,
            "n_different_node": n_diff_node,
            "n_units_exact_zero_vs_orig": f_repro_exact_zero,
            "n_units_within_1e12_vs_orig": f_repro_within_1e12,
            "max_unit_abs_diff_vs_orig": f_repro_max_diff,
            "max_unit_diff_metric": f_repro_max_metric,
            "score_n_exact_zero_vs_orig": f_repro_score_exact,
            "score_max_abs_diff_vs_orig": f_repro_score_max_diff,
            "score_max_diff_metric": f_repro_score_max_metric,
            "hp_diff_count": f_repro_hp_diff,
            "hp_total_count": f_repro_hp_total,
        }))

        det_summary_rows.append({
            "folder": folder,
            "commit": commit[:8],
            "n_folder_units": n_folder_units,
            "n_det_5pct": n_det,
            "n_same_node_ab": det_n_same_node_ab,
            "n_different_node_from_orig": det_n_diff_node_orig,
            "same_node_n_exact_zero": det_same_exact,
            "same_node_n_within_1e12": det_same_1e12,
            "same_node_max_abs_diff": det_same_max_diff,
            "same_node_max_diff_metric": det_same_max_metric,
            "same_node_score_max_abs_diff": det_same_score_max_diff,
            "same_node_score_max_diff_metric": det_same_score_max_metric,
            "same_node_hp_diff": det_same_hp_diff,
            "same_node_hp_total": det_same_hp_total,
            "cross_node_n_exact_zero": det_cross_exact,
            "cross_node_n_within_1e12": det_cross_1e12,
            "cross_node_max_abs_diff": det_cross_max_diff,
            "cross_node_max_diff_metric": det_cross_max_metric,
            "cross_node_score_n_exact_zero": det_cross_score_exact,
            "cross_node_score_n_within_1e12": det_cross_score_1e12,
            "cross_node_score_max_abs_diff": det_cross_score_max_diff,
            "cross_node_score_max_diff_metric": det_cross_score_max_metric,
            "cross_node_hp_diff": det_cross_hp_diff,
            "cross_node_hp_total": det_cross_hp_total,
        })

    # Clean-export 10%-substituted re-aggregation in parallel across up to 4 workers (node-local /tmp)
    agg_tmp = os.path.join(os.environ.get("SLURM_TMPDIR", "/tmp"), f"rd_agg_{os.getpid()}")

    def _eval_one(item):
        folder, commit, run_a_files_map, base_row = item
        if args.skip_reagg:
            agg_res = {
                "n_cells_total": 0, "n_cells_changed": 0, "n_cells_gt_limit": 0,
                "max_cell_mean_move": float("nan"), "max_cell_label": "",
                "n_raw_verdict_changed": 0, "n_holm_verdict_changed": 0,
                "n_families_total": 0, "n_families_changed": 0, "outcome": "SKIPPED",
            }
            return base_row, agg_res, [], []
        t0 = time.time()
        print(f"[rd_aggregate] START clean-export reagg: {folder} @ {commit[:8]}", flush=True)
        clean_fdir, exp_root_tmp, _ = run_clean_export_agg(folder, commit, run_a_files_map, agg_tmp)
        try:
            agg_res, c_chgs, f_chgs = compare_folder_tables(folder, os.path.join(RESULTS, folder), clean_fdir)
        finally:
            shutil.rmtree(exp_root_tmp, ignore_errors=True)
        print(
            f"[rd_aggregate] DONE  clean-export reagg: {folder} in {time.time() - t0:.1f}s -> "
            f"outcome={agg_res['outcome']} fam_chg={agg_res['n_families_changed']}/{agg_res['n_families_total']} "
            f"max_cell_move={agg_res['max_cell_mean_move']:.6f}",
            flush=True,
        )
        return base_row, agg_res, c_chgs, f_chgs

    n_workers = max(1, min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        results_list = list(ex.map(_eval_one, folder_work))
    shutil.rmtree(agg_tmp, ignore_errors=True)

    for base_row, agg_res, c_chgs, f_chgs in results_list:
        all_cell_changes.extend(c_chgs)
        all_fam_changes.extend(f_chgs)
        repro_summary_rows.append({
            **base_row,
            "n_cells_checked": agg_res["n_cells_total"],
            "n_cells_changed": agg_res["n_cells_changed"],
            "n_cells_above_00042": agg_res["n_cells_gt_limit"],
            "max_cell_mean_move": agg_res["max_cell_mean_move"],
            "max_cell_label": agg_res["max_cell_label"],
            "n_raw_cell_verdicts_changed": agg_res["n_raw_verdict_changed"],
            "n_holm_cell_verdicts_changed": agg_res["n_holm_verdict_changed"],
            "n_families_checked": agg_res["n_families_total"],
            "n_family_verdicts_changed": agg_res["n_families_changed"],
            "cell_limit": LIMIT,
            "outcome": agg_res["outcome"],
        })

    # Write CSV outputs
    os.makedirs(args.out_dir, exist_ok=True)
    df_repro_u = pd.DataFrame(repro_unit_rows)
    df_det_u = pd.DataFrame(det_unit_rows)
    df_repro_s = pd.DataFrame(repro_summary_rows)
    df_det_s = pd.DataFrame(det_summary_rows)
    df_cchg = pd.DataFrame(all_cell_changes)
    df_fchg = pd.DataFrame(all_fam_changes)
    df_env = build_env_check()

    df_repro_u.to_csv(os.path.join(args.out_dir, "repro_10pct_units.csv"), index=False)
    df_det_u.to_csv(os.path.join(args.out_dir, "determinism_5pct_units.csv"), index=False)
    df_repro_s.to_csv(os.path.join(args.out_dir, "repro_10pct_summary.csv"), index=False)
    df_det_s.to_csv(os.path.join(args.out_dir, "determinism_5pct_summary.csv"), index=False)
    df_cchg.to_csv(os.path.join(args.out_dir, "repro_10pct_changed_cells.csv"), index=False)
    df_fchg.to_csv(os.path.join(args.out_dir, "repro_10pct_family_verdicts.csv"), index=False)
    df_env.to_csv(os.path.join(args.out_dir, "env_check.csv"), index=False)

    # Overall verdict across all evaluated folders
    outcomes = df_repro_s["outcome"].tolist()
    if any(o == "not reproduced" for o in outcomes):
        overall_outcome = "not reproduced"
    elif any(o == "family verdicts reproduced, cell limit exceeded" for o in outcomes):
        overall_outcome = "family verdicts reproduced, cell limit exceeded"
    elif all(o == "reproduced" for o in outcomes):
        overall_outcome = "reproduced"
    else:
        overall_outcome = "INCOMPLETE"

    decision = {
        "experiment": "2026-11_repro_determinism_check",
        "status": "COMPLETE",
        "role": "post hoc",
        "repro_sample_seed": 20261126,
        "cell_mean_limit": LIMIT,
        "tol_exact": TOL_EXACT,
        "tol_float": TOL_FLOAT,
        "n_folders": int(len(df_repro_s)),
        "total_folder_units": int(df_repro_s["n_folder_units"].sum()),
        "total_sampled_10pct": int(df_repro_s["n_sampled_10pct"].sum()),
        "total_different_node": int(df_repro_s["n_different_node"].sum()),
        "total_provenance_ok": int(df_repro_s["n_provenance_ok"].sum()),
        "total_families_checked": int(df_repro_s["n_families_checked"].sum()),
        "total_family_verdicts_changed": int(df_repro_s["n_family_verdicts_changed"].sum()),
        "total_cells_checked": int(df_repro_s["n_cells_checked"].sum()),
        "total_cells_above_00042": int(df_repro_s["n_cells_above_00042"].sum()),
        "overall_max_cell_mean_move": float(df_repro_s["max_cell_mean_move"].max()),
        "overall_repro_outcome": overall_outcome,
        "check_f_determinism_5pct": {
            "total_det_units": int(df_det_s["n_det_5pct"].sum()),
            "same_node_ab_count": int(df_det_s["n_same_node_ab"].sum()),
            "different_node_from_orig_count": int(df_det_s["n_different_node_from_orig"].sum()),
            "same_node_n_exact_zero": int(df_det_s["same_node_n_exact_zero"].sum()),
            "same_node_n_within_1e12": int(df_det_s["same_node_n_within_1e12"].sum()),
            "same_node_max_abs_diff": float(df_det_s["same_node_max_abs_diff"].max()),
            "same_node_score_max_abs_diff": float(df_det_s["same_node_score_max_abs_diff"].max()),
            "cross_node_n_exact_zero": int(df_det_s["cross_node_n_exact_zero"].sum()),
            "cross_node_n_within_1e12": int(df_det_s["cross_node_n_within_1e12"].sum()),
            "cross_node_max_abs_diff": float(df_det_s["cross_node_max_abs_diff"].max()),
            "cross_node_score_n_exact_zero": int(df_det_s["cross_node_score_n_exact_zero"].sum()),
            "cross_node_score_n_within_1e12": int(df_det_s["cross_node_score_n_within_1e12"].sum()),
            "cross_node_score_max_abs_diff": float(df_det_s["cross_node_score_max_abs_diff"].max()),
        },
        "env_diff_count": int(len(df_env)),
        "per_folder_outcomes": {r["folder"]: r["outcome"] for _, r in df_repro_s.iterrows()},
    }
    dec_txt = json.dumps(decision, indent=2)
    check_clean_text(dec_txt, "decision.json")
    with open(os.path.join(args.out_dir, "decision.json"), "w", encoding="utf-8") as f:
        f.write(dec_txt + "\n")

    # Build summary.md (strictly zero em/en dashes)
    lines = [
        "# 10% Clean-Export Reproduction Check and 5% Double-Run Determinism Summary",
        "",
        f"- Overall DoD #4 outcome (`LIMIT = {LIMIT}`): **{overall_outcome}**",
        f"- Folders verified: **{decision['n_folders']}** ({decision['total_folder_units']} total units)",
        f"- 10% clean-export sample (`REPRO_SAMPLE_SEED = 20261126`): **{decision['total_sampled_10pct']}** units "
        f"({decision['total_different_node']}/{decision['total_sampled_10pct']} on a distinct Slurm node, "
        f"{decision['total_provenance_ok']}/{decision['total_sampled_10pct']} clean-export provenance OK)",
        f"- Family verdicts changed: **{decision['total_family_verdicts_changed']} / {decision['total_families_checked']}**; "
        f"cells above `0.0042`: **{decision['total_cells_above_00042']} / {decision['total_cells_checked']}** "
        f"(largest cell-mean move: **{decision['overall_max_cell_mean_move']:.6f}**)",
        f"- Check F (5% double-run determinism on another node, **{decision['check_f_determinism_5pct']['total_det_units']}** units):",
        f"  - Same-node repeat (`run_a` vs `run_b`): **{decision['check_f_determinism_5pct']['same_node_n_exact_zero']} / {decision['check_f_determinism_5pct']['total_det_units']}** exact (`max_abs_diff == 0.0`), "
        f"**{decision['check_f_determinism_5pct']['same_node_n_within_1e12']} / {decision['check_f_determinism_5pct']['total_det_units']}** within `1e-12`, "
        f"largest diff **{decision['check_f_determinism_5pct']['same_node_max_abs_diff']:.6g}**",
        f"  - Cross-node (`run_a` vs original): **{decision['check_f_determinism_5pct']['cross_node_n_exact_zero']} / {decision['check_f_determinism_5pct']['total_det_units']}** exact across all columns (`max_abs_diff == 0.0`), "
        f"**{decision['check_f_determinism_5pct']['cross_node_score_n_exact_zero']} / {decision['check_f_determinism_5pct']['total_det_units']}** exact on bounded score metrics (`<= 1e-12`: **{decision['check_f_determinism_5pct']['cross_node_score_n_within_1e12']} / {decision['check_f_determinism_5pct']['total_det_units']}**), "
        f"largest score diff **{decision['check_f_determinism_5pct']['cross_node_score_max_abs_diff']:.6g}** (largest all-column diff **{decision['check_f_determinism_5pct']['cross_node_max_abs_diff']:.6g}**)",
        f"- Conditional Wave 2 exclusion: `2026-11_elixr_coreset_repro` (`0f5323c3`) excluded per `RUNBOOK.md` Section 2 because Step 2 embedding verification returned `MISMATCH` (`step3_executed = false`, zero production model units executed).",
        f"- Environment diffs vs `results/ENVIRONMENT_qml-medimage.txt`: **{decision['env_diff_count']}**",
        "",
        "## DoD #4: 10% Clean-Export Reproduction Summary by Folder",
        "",
        "| Folder | Commit | Units (10% / N) | Diff Node | Exact / <=1e-12 | Max Unit Diff | Family Changed | Cells > 0.0042 | Max Cell Move | Outcome |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df_repro_s.iterrows():
        lines.append(
            f"| `{r['folder']}` | `{r['commit']}` | {r['n_sampled_10pct']} / {r['n_folder_units']} | "
            f"{r['n_different_node']}/{r['n_sampled_10pct']} | "
            f"{r['n_units_exact_zero_vs_orig']} / {r['n_units_within_1e12_vs_orig']} | "
            f"{r['max_unit_abs_diff_vs_orig']:.6g} | "
            f"{r['n_family_verdicts_changed']}/{r['n_families_checked']} | "
            f"{r['n_cells_above_00042']}/{r['n_cells_checked']} | "
            f"{r['max_cell_mean_move']:.6f} | {r['outcome']} |"
        )
    lines.extend([
        "",
        "## Check F: 5% Double-Run Determinism on Another Node by Folder",
        "",
        "| Folder | 5% Units | Same-Node Exact (0.0) | Same-Node <=1e-12 | Same-Node Max Score Diff | Cross-Node Score Exact (0.0) | Cross-Node Score <=1e-12 | Cross-Node Max Score Diff | Cross-Node Max All-Col Diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_det_s.iterrows():
        lines.append(
            f"| `{r['folder']}` | {r['n_det_5pct']} | "
            f"{r['same_node_n_exact_zero']}/{r['n_det_5pct']} | "
            f"{r['same_node_n_within_1e12']}/{r['n_det_5pct']} | "
            f"{r['same_node_score_max_abs_diff']:.6g} | "
            f"{r['cross_node_score_n_exact_zero']}/{r['n_det_5pct']} | "
            f"{r['cross_node_score_n_within_1e12']}/{r['n_det_5pct']} | "
            f"{r['cross_node_score_max_abs_diff']:.6g} | "
            f"{r['cross_node_max_abs_diff']:.6g} |"
        )

    summary_txt = "\n".join(lines) + "\n"
    check_clean_text(summary_txt, "summary.md")
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_txt)

    print(
        f"[rd_aggregate] DONE overall={overall_outcome} folders={decision['n_folders']} "
        f"repro={decision['total_sampled_10pct']} det={decision['check_f_determinism_5pct']['total_det_units']} "
        f"fam_changed={decision['total_family_verdicts_changed']} max_cell_move={decision['overall_max_cell_mean_move']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
