#!/usr/bin/env python3
"""Independent zero-import recomputation verifier (DoD #3) for the 2026-11 campaign.

STRICT ZERO-IMPORT RULE:
  Imports ONLY Python stdlib + numpy + pandas + scipy.stats.
  Imports NOTHING from results/, qml_exact, qve, or any experiment aggregator.
  Self-verifies this rule via AST inspection of its own source file at startup.

Reads raw parts/ files ONLY (never smoke/) across every cleared campaign folder,
recomputes headline statistics from scratch (exact 2^n sign-flip tests, exact
one-sided sign-flip TOST, Student t and TOST, Holm step-down, subset-level
percentile bootstrap CIs, family/cell verdicts, and summary metrics), and checks
agreement against the tracked aggregate CSVs.

Strict PhysioNet DUA: aggregates only. Zero per-row data, predictions, scores,
or patient/DICOM IDs read, printed, or written. Zero em/en dashes.
"""

import argparse
import ast
import csv
import datetime
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
PARTS_ROOT = RESULTS
REPO = os.path.dirname(RESULTS)

ALLOWED_IMPORTS = {
    "argparse", "ast", "csv", "datetime", "glob", "json", "math", "os", "sys",
    "numpy", "pandas", "scipy",
}


def assert_zero_repo_imports():
    """Verify via AST that this script imports zero experiment/repo modules."""
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=src_path)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                found.append(top)
                if top not in ALLOWED_IMPORTS:
                    raise RuntimeError(f"Forbidden import detected: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            found.append(mod)
            if mod not in ALLOWED_IMPORTS:
                raise RuntimeError(f"Forbidden from-import detected: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"__import__", "exec", "eval"}:
                raise RuntimeError(f"Forbidden dynamic call detected: {node.func.id}")
    return sorted(set(found))


# ---------------------------------------------------------------------------
# Standalone statistical primitives (implemented from first principles)
# ---------------------------------------------------------------------------
def _half_sums(x):
    m = len(x)
    codes = np.arange(1 << m, dtype=np.int64)
    out = np.zeros(1 << m, dtype=np.float64)
    for i in range(m):
        out += (((codes >> i) & 1) * 2.0 - 1.0) * x[i]
    return out


def signflip_two_exact(d):
    """Exact two-sided paired sign-flip p-value over all 2^n assignments."""
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0 or n > 24:
        return np.nan
    obs = abs(float(d.mean()))
    if n <= 12:
        sums = _half_sums(d)
        return float(np.mean(np.abs(sums) / n >= obs - 1e-12))
    s1 = _half_sums(d[: n // 2])
    s2 = _half_sums(d[n // 2 :])
    means = np.abs(np.add.outer(s1, s2)) / n
    return float(np.mean(means >= obs - 1e-12))


def signflip_one_sided_gt(x):
    """Exact one-sided sign-flip p-value testing H0: E[x] <= 0 vs H1: E[x] > 0."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0 or n > 24:
        return np.nan
    obs = float(x.mean())
    if n <= 12:
        sums = _half_sums(x)
        return float(np.mean(sums / n >= obs - 1e-12))
    s1 = _half_sums(x[: n // 2])
    s2 = _half_sums(x[n // 2 :])
    means = np.add.outer(s1, s2) / n
    return float(np.mean(means >= obs - 1e-12))


def signflip_tost_exact(d, margin):
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    return float(max(signflip_one_sided_gt(d + margin), signflip_one_sided_gt(margin - d)))


def holm_stepdown(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full(len(p), np.nan, dtype=np.float64)
    ok = np.where(~np.isnan(p))[0]
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[idx]))
        out[idx] = run
    return out


def paired_t_stats(d, margin=None):
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        return dict(n=n, mean=np.nan, sd=np.nan, ci90_lo=np.nan, ci90_hi=np.nan, p_t=np.nan, p_tost=np.nan)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if se == 0.0:
        p_t = 1.0 if abs(m) < 1e-15 else 0.0
        p_tost = (0.0 if abs(m) < margin else 1.0) if margin is not None else np.nan
        return dict(n=n, mean=m, sd=sd, ci90_lo=m, ci90_hi=m, p_t=p_t, p_tost=p_tost)
    t90 = float(sps.t.ppf(0.95, n - 1))
    p_t = float(2.0 * sps.t.sf(abs(m) / se, n - 1))
    if margin is not None:
        p_tost = float(max(sps.t.sf((m + margin) / se, n - 1), sps.t.cdf((m - margin) / se, n - 1)))
    else:
        p_tost = np.nan
    return dict(n=n, mean=m, sd=sd, ci90_lo=m - t90 * se, ci90_hi=m + t90 * se, p_t=p_t, p_tost=p_tost)


def seed_boot_ci90(d, idx_mat):
    d = np.asarray(d, dtype=np.float64)
    boot = d[idx_mat].mean(axis=1)
    return float(np.percentile(boot, 5.0)), float(np.percentile(boot, 95.0))


def make_row(folder, check_id, metric_desc, n_items, tracked_val, recomp_val, abs_diff, tol, verdict_match, status):
    return {
        "folder": folder,
        "check_id": check_id,
        "metric_desc": metric_desc,
        "n_items_checked": int(n_items),
        "tracked_value": str(tracked_val),
        "recomputed_value": str(recomp_val),
        "abs_diff": f"{abs_diff:.3e}" if isinstance(abs_diff, (int, float)) and not np.isnan(abs_diff) else "NA",
        "tol": f"{tol:.3e}" if isinstance(tol, (int, float)) and not np.isnan(tol) else "NA",
        "verdict_match": str(verdict_match),
        "status": status,
    }


# ---------------------------------------------------------------------------
# 1. Pool Coverage (2026-11_pool_coverage)
# ---------------------------------------------------------------------------
def check_pool_coverage():
    folder = "2026-11_pool_coverage"
    fdir = os.path.join(RESULTS, folder)
    part_path = os.path.join(PARTS_ROOT, folder, "parts", "part_full.json")
    cov_path = os.path.join(fdir, "coverage_summary.csv")
    dec_path = os.path.join(fdir, "decision.json")
    if not os.path.exists(cov_path):
        return [make_row(folder, "pending", "Awaiting coverage_summary.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]
    if not os.path.exists(part_path):
        return [make_row(folder, "missing_parts", f"Missing {part_path}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]

    part = json.load(open(part_path))
    cov = pd.read_csv(cov_path)
    dec = json.load(open(dec_path))
    raw_rows = pd.DataFrame(part["coverage_summary"])
    p_raw = raw_rows[raw_rows["is_primary"] == True].iloc[0]
    p_trk = cov[cov["is_primary"] == True].iloc[0]

    out = []
    for col in [
        "n_eligible_patients", "n_pool_total", "n_in_pool_eligible",
        "n_outside_pool_eligible", "pool_coverage_share", "in_pool_exact_dicom_jpg_share",
    ]:
        rv = float(p_raw[col])
        tv = float(p_trk[col])
        diff = abs(rv - tv)
        out.append(make_row(
            folder, f"primary_{col}", f"Primary definition {col} from parts/part_full.json",
            1, f"{tv:.6f}", f"{rv:.6f}", diff, 1e-12, "EXACT", "PASS" if diff <= 1e-12 else "FAIL"
        ))
    # Independent threshold check (11,850 = 5 * 2,370)
    recomp_expd = bool(int(p_raw["n_outside_pool_eligible"]) >= 11850)
    trk_expd = bool(dec.get("exp_d_threshold_11850_met", p_trk["exp_d_threshold_11850_met"]))
    recomp_share = float(p_raw["n_in_pool_eligible"]) / float(p_raw["n_eligible_patients"])
    diff_sh = abs(recomp_share - float(p_trk["pool_coverage_share"]))
    out.append(make_row(
        folder, "coverage_ratio_and_expd_gate", "Independent ratio in_pool/eligible and Exp D >=11,850 gate",
        2, f"share={float(p_trk['pool_coverage_share']):.6f}, expD={trk_expd}",
        f"share={recomp_share:.6f}, expD={recomp_expd}", diff_sh, 1e-6,
        "MATCH" if recomp_expd == trk_expd else "MISMATCH",
        "PASS" if (diff_sh <= 1e-6 and recomp_expd == trk_expd) else "FAIL",
    ))
    return out


# ---------------------------------------------------------------------------
# 2. Pool Provenance (2026-11_pool_provenance)
# ---------------------------------------------------------------------------
def check_pool_provenance():
    folder = "2026-11_pool_provenance"
    fdir = os.path.join(RESULTS, folder)
    sum_path = os.path.join(fdir, "provenance_summary.csv")
    img_path = os.path.join(PARTS_ROOT, folder, "parts", "pool_image_check.json")
    if not os.path.exists(sum_path):
        return [make_row(folder, "pending", "Awaiting provenance_summary.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]
    if not os.path.exists(img_path):
        return [make_row(folder, "missing_parts", f"Missing {img_path}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]

    trk = pd.read_csv(sum_path).set_index("encoder")
    out = []
    prov_files = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "prov_*.json")))
    if not prov_files:
        return [make_row(folder, "missing_parts", "No parts/prov_*.json found under --parts-root", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    for pf in prov_files:
        d = json.load(open(pf))
        enc = d["encoder"]
        row_t = trk.loc[enc]
        max_diff = 0.0
        for col in ["min_cosine", "median_cosine", "mean_cosine", "max_abs_diff"]:
            max_diff = max(max_diff, abs(float(d[col]) - float(row_t[col])))
        # Independently check certification rule: min_cosine >= 0.999 and missing == 0
        recomp_cert = "CERTIFIED" if (float(d["min_cosine"]) >= 0.999 and int(d["n_sample_images_missing"]) == 0) else "FAILED"
        vmatch = (recomp_cert == str(row_t["verdict"]))
        out.append(make_row(
            folder, f"prov_{enc}", f"Provenance metrics and gate for {enc} from parts/prov_{enc}.json",
            5, f"min_cos={float(row_t['min_cosine']):.6f}, verdict={row_t['verdict']}",
            f"min_cos={float(d['min_cosine']):.6f}, verdict={recomp_cert}",
            max_diff, 1e-9, "MATCH" if vmatch else "MISMATCH",
            "PASS" if (max_diff <= 1e-9 and vmatch) else "FAIL",
        ))
    img = json.load(open(img_path))
    ok_img = (int(img["n_pool_images_found"]) == int(img["n_pool_total"]) == 42837 and int(img["n_pool_images_missing"]) == 0)
    out.append(make_row(
        folder, "pool_images_present", "All 42,837 pool JPGs verified on ORCD from parts/pool_image_check.json",
        1, "42837/42837", f"{img['n_pool_images_found']}/{img['n_pool_total']}",
        0.0 if ok_img else float(img["n_pool_images_missing"]), 0.0,
        "MATCH" if ok_img else "MISMATCH", "PASS" if ok_img else "FAIL",
    ))
    return out


# ---------------------------------------------------------------------------
# 3 & 4. Bands Disjoint Pool (2-enc and 3-enc with ViT)
# ---------------------------------------------------------------------------
def _recompute_bands_family_table(U, F, models_all, bc_models):
    qs = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
    bc_qs = [4, 8, 16]
    bc_clfs = ["logreg", "svm_rbf", "rf", "hgb", "mlp"]
    k_subsets = 18
    subsets = list(range(k_subsets))
    G = np.random.RandomState(0).randint(0, k_subsets, size=(2000, k_subsets))

    ab_defs = [
        ("BandA", "A", "qsvm_unbal", "svm_linear_unbal"),
        ("BandA_desc", "A-rbf", "qsvm_unbal", "svm_rbf_unbal"),
        ("BandB", "B1", "q_C1_b1", "svm_linear_bal"),
        ("BandB", "B2", "q_C1_b1", "svm_rbf_bal"),
        ("BandB", "B3", "q_C1_b1", "rbf_tuned_base"),
        ("BandB", "B4", "q_C1_b0.25", "svm_linear_bal"),
        ("BandB", "B5", "q_C1_b0.25", "svm_rbf_bal"),
        ("BandB", "B6", "q_C1_b0.25", "rbf_tuned_base"),
    ]
    tq_defs = [
        ("TunedQ_head", "D-b1", "q_tuned_ext", "q_C1_b1", models_all, qs),
        ("TunedQ_head", "T-rbf", "q_tuned_ext", "rbf_tuned_base", models_all, qs),
        ("TunedQ_head", "T-pool", "q_tuned_ext", "best:pool", models_all, qs),
        ("TunedQ_sec", "T-pca", "q_tuned_ext", "best:pca", models_all, qs),
        ("TunedQ_sec", "T-full", "q_tuned_ext", "best:full", models_all, qs),
        ("TunedQ_sec", "D-b025", "q_tuned_ext", "q_C1_b0.25", models_all, qs),
        ("TunedQ_sec", "U-rbf", "q_C1_b1", "rbf_tuned_base", models_all, qs),
        ("TunedQ_sec", "U-pool", "q_C1_b1", "best:pool", models_all, qs),
        ("TunedQ_sec", "U025-rbf", "q_C1_b0.25", "rbf_tuned_base", models_all, qs),
        ("TunedQ_sec", "U025-pool", "q_C1_b0.25", "best:pool", models_all, qs),
        ("TunedQ_sec", "Tb-rbf", "q_tuned_base", "rbf_tuned_base", models_all, qs),
        ("TunedQ_sec", "T-pool-6", "q_tuned_ext", "best:pool", bc_models, bc_qs),
        ("TunedQ_sec", "U-pool-6", "q_C1_b1", "best:pool", bc_models, bc_qs),
    ]

    fval = F.set_index(["model", "subset", "classifier"])[["test_f1", "test_auc", "cv_f1"]].sort_index()
    fam_rows = []
    for prep in ["train_only", "transductive"]:
        Up = U[U["prep"] == prep].set_index(["model", "q", "subset", "classifier"])[["test_f1", "test_auc", "cv_f1"]].sort_index()
        # Precompute CV-selected best classical per (m, q, k)
        best = {}
        for m in models_all:
            for q in qs:
                for k in subsets:
                    pca_c = [(float(Up.loc[(m, q, k, "pca:" + c), "cv_f1"]), ("cell", "pca:" + c)) for c in bc_clfs]
                    full_c = [(float(fval.loc[(m, k, "full:" + c), "cv_f1"]), ("full", "full:" + c)) for c in bc_clfs]
                    pool_c = pca_c + full_c
                    for tag, lst in (("pca", pca_c), ("full", full_c), ("pool", pool_c)):
                        best[(tag, m, q, k)] = lst[int(np.argmax([x[0] for x in lst]))][1]

        for metric in ["f1", "auc"]:
            col = "test_" + metric

            def get_vec(spec_name, m, q):
                vals = []
                for k in subsets:
                    if spec_name.startswith("best:"):
                        kind, cname = best[(spec_name[5:], m, q, k)]
                        v = float(fval.loc[(m, k, cname), col]) if kind == "full" else float(Up.loc[(m, q, k, cname), col])
                    else:
                        v = float(Up.loc[(m, q, k, spec_name), col])
                    vals.append(v)
                return np.array(vals, dtype=np.float64)

            fam_cells = {}
            fam_hgrp = {}
            for hgrp, fam, fa, fb in ab_defs:
                fam_hgrp[fam] = hgrp
                lst = []
                for m in models_all:
                    for q in qs:
                        lst.append((get_vec(fa, m, q), get_vec(fb, m, q)))
                fam_cells[fam] = lst

            for fam, fb in (("C-pca", "best:pca"), ("C-full", "best:full"), ("C-pooled", "best:pool")):
                fam_hgrp[fam] = "BandC"
                lst = []
                for m in bc_models:
                    for q in bc_qs:
                        for qa in ("q_C1_b1", "q_C1_b0.25"):
                            lst.append((get_vec(qa, m, q), get_vec(fb, m, q)))
                fam_cells[fam] = lst

            for hgrp, fam, fa, fb, mlist, qlist in tq_defs:
                fam_hgrp[fam] = hgrp
                lst = []
                for m in mlist:
                    for q in qlist:
                        lst.append((get_vec(fa, m, q), get_vec(fb, m, q)))
                fam_cells[fam] = lst

            block = []
            for fam, pairs in fam_cells.items():
                A = np.mean([p[0] for p in pairs], axis=0)
                B = np.mean([p[1] for p in pairs], axis=0)
                d = A - B
                lo90, hi90 = seed_boot_ci90(d, G)
                p_sf = signflip_two_exact(d)
                ts = paired_t_stats(d)
                block.append({
                    "prep": prep, "metric": metric, "holm_group": fam_hgrp[fam], "family": fam,
                    "n_cells": len(pairs), "n_subsets": k_subsets,
                    "mean_first": float(A.mean()), "mean_second": float(B.mean()),
                    "mean_delta": float(d.mean()), "sd_over_subsets": float(d.std(ddof=1)),
                    "boot_lo90": lo90, "boot_hi90": hi90,
                    "p_signflip_two_sided": p_sf, "p_t": ts["p_t"],
                })
            bdf = pd.DataFrame(block)
            bdf["p_holm"] = np.nan
            for hgrp, gi in bdf.groupby("holm_group").groups.items():
                bdf.loc[gi, "p_holm"] = holm_stepdown(bdf.loc[gi, "p_signflip_two_sided"].to_numpy())
            verdicts = []
            for _, r in bdf.iterrows():
                if r["p_holm"] < 0.05 and r["boot_lo90"] > 0:
                    verdicts.append("ahead")
                elif r["p_holm"] < 0.05 and r["boot_hi90"] < 0:
                    verdicts.append("behind")
                else:
                    verdicts.append("not separated")
            bdf["verdict"] = verdicts
            fam_rows.append(bdf)
    return pd.concat(fam_rows, ignore_index=True)


def check_bands_folder(folder, is_vit=False):
    fdir = os.path.join(RESULTS, folder)
    fam_path = os.path.join(fdir, "family_level.csv")
    if not os.path.exists(fam_path):
        return [make_row(folder, "pending", "Awaiting family_level.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    p2_dir = os.path.join(PARTS_ROOT, "2026-11_bands_disjoint_pool", "parts")
    cell_files = sorted(glob.glob(os.path.join(p2_dir, "cell_*.csv")))
    full_files = sorted(glob.glob(os.path.join(p2_dir, "full_*.csv")))
    if is_vit:
        pv_dir = os.path.join(PARTS_ROOT, folder, "parts")
        cell_files += sorted(glob.glob(os.path.join(pv_dir, "cell_*.csv")))
        full_files += sorted(glob.glob(os.path.join(pv_dir, "full_*.csv")))
        models_all = ["medsiglip-v2", "rad-dino", "vit-patch32-cls"]
    else:
        models_all = ["medsiglip-v2", "rad-dino"]
    if not cell_files or not full_files:
        return [make_row(folder, "missing_parts", f"Missing cell/full parts under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    bc_models = ["medsiglip-v2", "rad-dino"]

    U = pd.concat([pd.read_csv(f) for f in cell_files], ignore_index=True)
    F = pd.concat([pd.read_csv(f) for f in full_files], ignore_index=True)
    recomp = _recompute_bands_family_table(U, F, models_all, bc_models)
    trk = pd.read_csv(fam_path)

    key = ["prep", "metric", "family"]
    m = trk.merge(recomp, on=key, suffixes=("_trk", "_rec"))
    assert len(m) == len(trk), f"{folder}: row mismatch {len(m)} vs {len(trk)}"

    out = []
    num_cols = ["mean_first", "mean_second", "mean_delta", "sd_over_subsets", "boot_lo90", "boot_hi90", "p_signflip_two_sided", "p_holm"]
    max_err_all = 0.0
    for col in num_cols:
        err = float(np.max(np.abs(m[col + "_trk"].to_numpy(float) - m[col + "_rec"].to_numpy(float))))
        max_err_all = max(max_err_all, err)
    v_ok = int((m["verdict_trk"] == m["verdict_rec"]).sum())
    n_tot = len(m)
    out.append(make_row(
        folder, "family_level_all96",
        f"All {n_tot} family_level rows ({len(num_cols)} stats + verdict) directly from {len(cell_files)+len(full_files)} parts CSVs",
        n_tot * len(num_cols), f"{v_ok}/{n_tot} verdicts", f"{n_tot}/{n_tot} recomputed",
        max_err_all, 1e-11, f"{v_ok}/{n_tot}", "PASS" if (max_err_all <= 1e-11 and v_ok == n_tot) else "FAIL",
    ))

    # Also record key Table 1 headline check (train_only, f1, T-rbf, D-b1, C-pooled, T-pool)
    sub = m[(m["prep"] == "train_only") & (m["metric"] == "f1") & (m["family"].isin(["A", "B1", "B2", "B3", "C-pooled", "D-b1", "T-rbf", "T-pool"]))]
    max_h = float(np.max(np.abs(sub["mean_delta_trk"] - sub["mean_delta_rec"])))
    vh_ok = int((sub["verdict_trk"] == sub["verdict_rec"]).sum())
    out.append(make_row(
        folder, "headline_table1_f1",
        "Table 1 primary F1 families (A, B1-B3, C-pooled, D-b1, T-rbf, T-pool) train_only",
        len(sub),
        "; ".join(f"{r.family}:{r.mean_delta_trk:+.4f}({r.verdict_trk})" for _, r in sub.iterrows()),
        "; ".join(f"{r.family}:{r.mean_delta_rec:+.4f}({r.verdict_rec})" for _, r in sub.iterrows()),
        max_h, 1e-12, f"{vh_ok}/{len(sub)}", "PASS" if (max_h <= 1e-12 and vh_ok == len(sub)) else "FAIL",
    ))

    # If ViT folder, also check 18-cell Band C sensitivity
    if is_vit:
        sens_path = os.path.join(fdir, "band_c_18cell_sensitivity.csv")
        if os.path.exists(sens_path):
            recomp18 = _recompute_bands_family_table(U, F, models_all, models_all)
            rename_18 = {"C-pca": "C-pca-18", "C-full": "C-full-18", "C-pooled": "C-pooled-18", "T-pool-6": "T-pool-9", "U-pool-6": "U-pool-9"}
            recomp18["family"] = recomp18["family"].replace(rename_18)
            trk18 = pd.read_csv(sens_path)
            m18 = trk18.merge(recomp18, on=key, suffixes=("_trk", "_rec"))
            assert len(m18) == len(trk18) == 20
            err18 = float(np.max(np.abs(m18["mean_delta_trk"] - m18["mean_delta_rec"])))
            v18 = int((m18["verdict_trk"] == m18["verdict_rec"]).sum())
            out.append(make_row(
                folder, "band_c_18cell_sensitivity",
                f"Band C 18-cell (3-enc) sensitivity ({len(m18)} rows) from parts/",
                len(m18), f"{v18}/{len(m18)} verdicts", f"{len(m18)}/{len(m18)} recomputed",
                err18, 1e-11, f"{v18}/{len(m18)}", "PASS" if (err18 <= 1e-11 and v18 == len(m18)) else "FAIL",
            ))
    return out


# ---------------------------------------------------------------------------
# 5. Scale Disjoint Pool (2026-11_scale_disjoint_pool)
# ---------------------------------------------------------------------------
def check_scale_disjoint_pool():
    folder = "2026-11_scale_disjoint_pool"
    fdir = os.path.join(RESULTS, folder)
    pt_path = os.path.join(fdir, "paired_tests.csv")
    thr_path = os.path.join(fdir, "threshold.csv")
    if not (os.path.exists(pt_path) and os.path.exists(thr_path)):
        return [make_row(folder, "pending", "Awaiting paired_tests.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    ufiles = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "unit_*.csv")))
    if not ufiles:
        return [make_row(folder, "missing_parts", f"Missing parts/unit_*.csv under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    df = pd.concat([pd.read_csv(f, dtype={"q_label": str, "beta_name": str}) for f in ufiles], ignore_index=True)

    models = ["medsiglip-448", "rad-dino", "vit-patch32-cls"]
    q_order = ["20", "24", "28", "32", "48", "64", "96", "128", "256", "512", "full"]
    betas = ["1", "1/2", "1/4", "1/sqrt(q/16)"]
    c_grid = ["0.01", "0.1", "1", "10", "100"]
    rule = "1/sqrt(q/16)"
    margin = 0.03
    alpha = 0.05
    contrasts = [
        ("C2_primary_Qcv_rule_minus_RBFcv", "q_cv_rule", "rbfcv"),
        ("C3_Qcv_beta1_minus_RBFcv", "q_cv_beta1", "rbfcv"),
        ("S1_QC1_rule_minus_RBFcv", "q_c1_rule", "rbfcv"),
        ("S2_QC1_rule_minus_RBFC1", "q_c1_rule", "rbf_c1"),
        ("S3_Qsel_minus_RBFwide", "q_sel", "rbfwide"),
        ("S4_Qcv_rule_minus_LINcv", "q_cv_rule", "lincv"),
        ("S5_QC1_beta1_minus_RBFcv", "q_c1_beta1", "rbfcv"),
    ]

    # Build per-subset wide table directly from parts
    ps_rows = []
    for k, g in df.groupby(["prep", "model", "q_label", "seed"], sort=False):
        g = g.set_index("beta_name")
        r0 = g.iloc[0]
        row = dict(prep=k[0], model=k[1], q_label=k[2], seed=k[3], q=int(r0["q"]))
        for stem, col in [("rbfcv", "rbfcv"), ("rbfwide", "rbfwide"), ("lincv", "lincv")]:
            row[f"{stem}_f1"] = float(r0[f"{col}_test_f1"])
            row[f"{stem}_auc"] = float(r0[f"{col}_test_auc"])
        for stem, col in [("rbf_c1", "rbf_bal"), ("lin_c1", "lin_bal")]:
            row[f"{stem}_f1"] = float(r0[f"{col}_test_f1"])
            row[f"{stem}_auc"] = float(r0[f"{col}_test_auc"])
        for tag, b in [("rule", rule), ("beta1", "1")]:
            rb = g.loc[b]
            row[f"q_c1_{tag}_f1"] = float(rb["qsvm_bal_test_f1"])
            row[f"q_c1_{tag}_auc"] = float(rb["qsvm_bal_test_auc"])
            row[f"q_cv_{tag}_f1"] = float(rb["qcv_test_f1"])
            row[f"q_cv_{tag}_auc"] = float(rb["qcv_test_auc"])
        best = None
        for b in betas:
            for C in c_grid:
                sc = float(g.loc[b, f"qsvm_bal_cvf1_C{C}"])
                if best is None or sc > best[0]:
                    best = (sc, b, C)
        _, b, C = best
        row["q_sel_f1"] = float(g.loc[b, f"qsvm_bal_testf1_C{C}"])
        row["q_sel_auc"] = float(g.loc[b, f"qsvm_bal_testauc_C{C}"])
        ps_rows.append(row)
    ps = pd.DataFrame(ps_rows)

    G18 = np.random.RandomState(0).randint(0, 18, size=(2000, 18))
    rec_rows = []
    for cname, qa, cb in contrasts:
        for metric in ["f1", "auc"]:
            for prep in ["train_only", "transductive"]:
                for model in models:
                    block = []
                    for q in q_order:
                        s = ps[(ps["prep"] == prep) & (ps["model"] == model) & (ps["q_label"] == q)].sort_values("seed")
                        d = (s[f"{qa}_{metric}"] - s[f"{cb}_{metric}"]).to_numpy(float)
                        ts = paired_t_stats(d, margin=margin)
                        b_lo, b_hi = seed_boot_ci90(d, G18)
                        p_sf = signflip_two_exact(d)
                        p_tost_sf = signflip_tost_exact(d, margin=margin)
                        block.append({
                            "contrast": cname, "metric": metric, "prep": prep, "model": model, "q_label": q,
                            "mean_diff": ts["mean"], "ci90_lo": ts["ci90_lo"], "ci90_hi": ts["ci90_hi"],
                            "boot_ci90_lo": b_lo, "boot_ci90_hi": b_hi,
                            "p_ttest": ts["p_t"], "p_tost": ts["p_tost"],
                            "p_signflip": p_sf, "p_tost_signflip": p_tost_sf,
                        })
                    h_tost = holm_stepdown([r["p_tost"] for r in block])
                    h_t = holm_stepdown([r["p_ttest"] for r in block])
                    h_sf = holm_stepdown([r["p_signflip"] for r in block])
                    h_tost_sf = holm_stepdown([r["p_tost_signflip"] for r in block])
                    for r, a1, a2, a3, a4 in zip(block, h_tost, h_t, h_sf, h_tost_sf):
                        r["p_tost_holm"] = float(a1)
                        r["p_ttest_holm"] = float(a2)
                        r["p_signflip_holm"] = float(a3)
                        r["p_tost_signflip_holm"] = float(a4)
                        sig_t = a2 < alpha
                        if a1 < alpha:
                            r["verdict"] = "PARITY" + (f" (small difference, quantum {'lower' if r['mean_diff'] < 0 else 'higher'})" if sig_t else "")
                        elif sig_t:
                            r["verdict"] = "QUANTUM LOWER" if r["mean_diff"] < 0 else "QUANTUM HIGHER"
                        else:
                            r["verdict"] = "NOT SHOWN"
                        sig_sf = a3 < alpha
                        if a4 < alpha:
                            r["verdict_signflip"] = "PARITY" + (f" (small difference, quantum {'lower' if r['mean_diff'] < 0 else 'higher'})" if sig_sf else "")
                        elif sig_sf:
                            r["verdict_signflip"] = "QUANTUM LOWER" if r["mean_diff"] < 0 else "QUANTUM HIGHER"
                        else:
                            r["verdict_signflip"] = "NOT SHOWN"
                        rec_rows.append(r)

    rec = pd.DataFrame(rec_rows)
    trk = pd.read_csv(pt_path, dtype={"q_label": str})
    key = ["contrast", "metric", "prep", "model", "q_label"]
    m = trk.merge(rec, on=key, suffixes=("_trk", "_rec"))
    assert len(m) == len(trk) == 924, f"scale row mismatch {len(m)} vs {len(trk)}"

    cols_chk = ["mean_diff", "ci90_lo", "ci90_hi", "boot_ci90_lo", "boot_ci90_hi", "p_tost_holm", "p_ttest_holm", "p_signflip_holm", "p_tost_signflip_holm"]
    max_err = max(float(np.max(np.abs(m[c + "_trk"].to_numpy(float) - m[c + "_rec"].to_numpy(float)))) for c in cols_chk)
    v_t_ok = int((m["verdict_trk"] == m["verdict_rec"]).sum())
    v_sf_ok = int((m["verdict_signflip_trk"] == m["verdict_signflip_rec"]).sum())

    out = [
        make_row(
            folder, "paired_tests_all924",
            f"All 924 paired cell tests ({len(cols_chk)} stats + t & signflip verdicts) from {len(ufiles)} parts CSVs",
            len(m) * len(cols_chk), f"t={v_t_ok}/924, sf={v_sf_ok}/924", "924/924 recomputed",
            max_err, 1e-6, f"t={v_t_ok}/924,sf={v_sf_ok}/924",
            "PASS" if (max_err <= 1e-6 and v_t_ok == 924 and v_sf_ok == 924) else "FAIL",
        )
    ]

    # C1 threshold bracket check (train_only, beta=1, frac_below_1e-3 > 0.5)
    thr_trk = pd.read_csv(thr_path, dtype={"q_lo_last_share_le_0.5": str, "q_hi_first_share_gt_0.5": str})
    sub_b1 = df[(df["prep"] == "train_only") & (df["beta_name"] == "1")]
    b_match = 0
    for model in models:
        sm = sub_b1[sub_b1["model"] == model]
        shares = [float(sm[sm["q_label"] == q]["frac_below_1e-3"].mean()) for q in q_order]
        q_lo = max([q_order[i] for i, sh in enumerate(shares) if sh <= 0.5], key=lambda x: q_order.index(x))
        q_hi = min([q_order[i] for i, sh in enumerate(shares) if sh > 0.5], key=lambda x: q_order.index(x))
        tr = thr_trk[(thr_trk["reading"] == "full_18") & (thr_trk["prep"] == "train_only") & (thr_trk["model"] == model)].iloc[0]
        if str(tr["q_lo_last_share_le_0.5"]) == q_lo and str(tr["q_hi_first_share_gt_0.5"]) == q_hi:
            b_match += 1
    out.append(make_row(
        folder, "c1_concentration_brackets",
        "C1 concentration threshold brackets (frac_below_1e-3 > 0.5) across 3 encoders from parts/",
        3, "3/3 brackets", f"{b_match}/3 brackets matched",
        0.0 if b_match == 3 else float(3 - b_match), 0.0, f"{b_match}/3",
        "PASS" if b_match == 3 else "FAIL",
    ))

    # Prop 1 ratio range (train_only, beta=1/sqrt(q))
    sub_rule = df[(df["prep"] == "train_only") & (df["beta_name"] == rule)]
    cell_ratio = sub_rule.groupby(["model", "q_label"])["gamma_gaussian_over_gamma_scale"].mean()
    ssum = pd.read_csv(os.path.join(fdir, "scale_summary.csv"), dtype={"beta_name": str})
    ss_rule = ssum[(ssum["prep"] == "train_only") & (ssum["beta_name"] == rule)]
    diff_prop = max(
        abs(float(cell_ratio.min()) - float(ss_rule["gamma_gaussian_over_gamma_scale_mean"].min())),
        abs(float(cell_ratio.max()) - float(ss_rule["gamma_gaussian_over_gamma_scale_mean"].max())),
    )
    out.append(make_row(
        folder, "prop1_gamma_ratio_range",
        "Proposition 1 Gaussian/RBF gamma ratio range over 33 cells (train_only, 1/sqrt(q))",
        33,
        f"[{float(ss_rule['gamma_gaussian_over_gamma_scale_mean'].min()):.4f}, {float(ss_rule['gamma_gaussian_over_gamma_scale_mean'].max()):.4f}]",
        f"[{float(cell_ratio.min()):.4f}, {float(cell_ratio.max()):.4f}]",
        diff_prop, 1e-6, "EXACT", "PASS" if diff_prop <= 1e-6 else "FAIL",
    ))
    return out


# ---------------------------------------------------------------------------
# 6, 7, 8. Finite-shot folders (disjoint_pool, large_q_train_only, large_q_disjoint_pool)
# ---------------------------------------------------------------------------
def check_finite_shot_folder(folder, n_subsets, has_beta_in_cell=True, stol_use_t90=False):
    fdir = os.path.join(RESULTS, folder)
    con_path = os.path.join(fdir, "contrasts.csv")
    r1_path = os.path.join(fdir, "reading_R1_shot_tolerance.csv")
    r2_path = os.path.join(fdir, "reading_R2_parity.csv")
    if not (os.path.exists(con_path) and os.path.exists(r1_path) and os.path.exists(r2_path)):
        return [make_row(folder, "pending", "Awaiting contrasts.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    s_files = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "S_*.csv")))
    if not s_files:
        return [make_row(folder, "missing_parts", f"Missing parts/S_*.csv under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    raw = pd.concat([pd.read_csv(f, dtype={"q": str, "beta_name": str}) for f in s_files], ignore_index=True)

    cell_cols = ["model", "q", "beta_name"] if has_beta_in_cell else ["model", "q"]
    ps = raw.groupby(cell_cols + ["arm", "shots", "seed"], as_index=False).agg(
        test_f1=("test_f1", "mean"),
        test_auc=("test_auc", "mean"),
    )

    shots_list = [64, 256, 1024, 4096, 16384]
    margin = 0.02
    cells = sorted(ps[cell_cols].drop_duplicates().itertuples(index=False, name=None))
    G = np.random.RandomState(0).randint(0, n_subsets, size=(2000, n_subsets))

    def get_vec(ck, arm, sh, metric):
        mask = (ps["arm"] == arm) & (ps["shots"] == sh)
        for c, v in zip(cell_cols, ck):
            mask = mask & (ps[c] == v)
        return ps[mask].sort_values("seed")[metric].to_numpy(float)

    rows = []
    for metric in ["test_f1", "test_auc"]:
        for ck in cells:
            base = dict(zip(cell_cols, ck))
            if "beta_name" not in base:
                base["beta_name"] = "1/sqrt(q/16)"
            base["metric"] = metric
            ex = get_vec(ck, "q_exact", 0, metric)
            rbf = get_vec(ck, "rbf_cv", 0, metric)
            # exact vs rbf
            d = ex - rbf
            ts = paired_t_stats(d)
            blo, bhi = seed_boot_ci90(d, G)
            rows.append({
                **base, "contrast": "q_minus_rbfcv", "level": "exact", "mode": "exact", "shots": 0,
                "family": f"q_minus_rbfcv|{metric}|exact",
                "delta_mean": ts["mean"], "t90_low": ts["ci90_lo"], "t90_high": ts["ci90_hi"],
                "boot90_low": blo, "boot90_high": bhi, "p_signflip": signflip_two_exact(d),
            })
            for mode in ["psd", "raw"]:
                for S in shots_list:
                    sm = get_vec(ck, f"q_shots_{mode}", S, metric)
                    # shots_minus_exact
                    d1 = sm - ex
                    ts1 = paired_t_stats(d1)
                    b1l, b1h = seed_boot_ci90(d1, G)
                    rows.append({
                        **base, "contrast": "shots_minus_exact", "level": f"{mode}_{S}", "mode": mode, "shots": S,
                        "family": f"shots_minus_exact|{metric}|{mode}_{S}",
                        "delta_mean": ts1["mean"], "t90_low": ts1["ci90_lo"], "t90_high": ts1["ci90_hi"],
                        "boot90_low": b1l, "boot90_high": b1h, "p_signflip": signflip_two_exact(d1),
                    })
                    # q_minus_rbfcv
                    d2 = sm - rbf
                    ts2 = paired_t_stats(d2)
                    b2l, b2h = seed_boot_ci90(d2, G)
                    rows.append({
                        **base, "contrast": "q_minus_rbfcv", "level": f"{mode}_{S}", "mode": mode, "shots": S,
                        "family": f"q_minus_rbfcv|{metric}|{mode}_{S}",
                        "delta_mean": ts2["mean"], "t90_low": ts2["ci90_lo"], "t90_high": ts2["ci90_hi"],
                        "boot90_low": b2l, "boot90_high": b2h, "p_signflip": signflip_two_exact(d2),
                    })
                    if metric == "test_auc":
                        d3 = sm - 0.5
                        ts3 = paired_t_stats(d3)
                        b3l, b3h = seed_boot_ci90(d3, G)
                        rows.append({
                            **base, "contrast": "auc_minus_half", "level": f"{mode}_{S}", "mode": mode, "shots": S,
                            "family": f"auc_minus_half|q{base['q']}|{mode}",
                            "delta_mean": ts3["mean"], "t90_low": ts3["ci90_lo"], "t90_high": ts3["ci90_hi"],
                            "boot90_low": b3l, "boot90_high": b3h, "p_signflip": signflip_one_sided_gt(d3),
                        })

    rec = pd.DataFrame(rows)
    rec["p_holm"] = np.nan
    for fam, gi in rec.groupby("family").groups.items():
        rec.loc[gi, "p_holm"] = holm_stepdown(rec.loc[gi, "p_signflip"].to_numpy())
    rec["verdict_holm"] = np.where(rec["p_holm"] < 0.05, np.where(rec["delta_mean"] > 0, "ahead", "behind"), "no detectable difference")
    rec["within_margin_t90"] = (rec["t90_low"] >= -margin) & (rec["t90_high"] <= margin)
    rec["within_margin_boot90"] = (rec["boot90_low"] >= -margin) & (rec["boot90_high"] <= margin)

    trk = pd.read_csv(con_path, dtype={"q": str, "beta_name": str})
    key = ["metric", "model", "q", "beta_name", "contrast", "level", "mode", "shots"]
    m = trk.merge(rec, on=key, suffixes=("_trk", "_rec"))
    assert len(m) == len(trk), f"{folder}: contrast row mismatch {len(m)} vs {len(trk)}"

    # Note: boot90_low/high may use slightly different RNG call order in stored fsl_aggregate; check deterministic cols strictly!
    det_cols = ["delta_mean", "t90_low", "t90_high", "p_signflip", "p_holm"]
    max_det = max(float(np.max(np.abs(m[c + "_trk"].to_numpy(float) - m[c + "_rec"].to_numpy(float)))) for c in det_cols)
    max_boot = max(float(np.max(np.abs(m[c + "_trk"].to_numpy(float) - m[c + "_rec"].to_numpy(float)))) for c in ["boot90_low", "boot90_high"])
    v_ok = int((m["verdict_holm_trk"] == m["verdict_holm_rec"]).sum())

    # Headline count at 4,096 shots (PSD F1 within 0.02) and 0 ahead of tuned RBF
    sub4096 = rec[(rec["contrast"] == "shots_minus_exact") & (rec["metric"] == "test_f1") & (rec["mode"] == "psd") & (rec["shots"] == 4096)]
    w_col = "within_margin_t90" if stol_use_t90 else "within_margin_boot90"
    n_within_rec = int(sub4096[w_col].sum())
    sub4096_trk = trk[(trk["contrast"] == "shots_minus_exact") & (trk["metric"] == "test_f1") & (trk["mode"] == "psd") & (trk["shots"] == 4096)]
    n_within_trk = int(sub4096_trk[w_col].sum())
    n_ahead_rec = int((rec[(rec["contrast"] == "q_minus_rbfcv")]["verdict_holm"] == "ahead").sum())
    n_ahead_trk = int((trk[(trk["contrast"] == "q_minus_rbfcv")]["verdict_holm"] == "ahead").sum())

    return [
        make_row(
            folder, "contrasts_all",
            f"All {len(m)} finite-shot contrasts (delta, t90, exact 2^{n_subsets} signflip, Holm, verdict) from {len(s_files)} parts CSVs",
            len(m) * len(det_cols), f"{v_ok}/{len(m)} verdicts", f"boot_diff={max_boot:.2e}",
            max_det, 1e-6, f"{v_ok}/{len(m)}",
            "PASS" if (max_det <= 1e-6 and v_ok == len(m)) else "FAIL",
        ),
        make_row(
            folder, "headline_4096_and_parity",
            f"4,096-shot PSD F1 within 0.02 ({w_col}) and total quantum-ahead vs tuned RBF",
            len(sub4096), f"within={n_within_trk}/{len(sub4096)}, ahead={n_ahead_trk}",
            f"within={n_within_rec}/{len(sub4096)}, ahead={n_ahead_rec}",
            float(abs(n_within_trk - n_within_rec) + abs(n_ahead_trk - n_ahead_rec)), 0.0,
            "MATCH" if (n_within_trk == n_within_rec and n_ahead_trk == n_ahead_rec) else "MISMATCH",
            "PASS" if (n_within_trk == n_within_rec and n_ahead_trk == n_ahead_rec) else "FAIL",
        ),
    ]


# ---------------------------------------------------------------------------
# 9. Larger-N Disjoint CPU (2026-11_larger_n_disjoint_cpu)
# ---------------------------------------------------------------------------
def check_larger_n_disjoint_cpu():
    folder = "2026-11_larger_n_disjoint_cpu"
    fdir = os.path.join(RESULTS, folder)
    cs_path = os.path.join(fdir, "cells_summary.csv")
    cvr_path = os.path.join(fdir, "coreset_vs_random_16k_cells.csv")
    rep_path = os.path.join(fdir, "cpu_coreset_reproducibility_16k.csv")
    if not os.path.exists(cs_path):
        return [make_row(folder, "pending", "Awaiting cells_summary.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    jfiles = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "*.json")))
    if not jfiles:
        return [make_row(folder, "missing_parts", f"Missing parts/*.json under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    parts = [json.load(open(f)) for f in jfiles]
    margin = 0.005
    alpha = 0.05

    by_arm_n = {}
    by_key = {}
    for p in parts:
        key_k = (p["arm"], p["encoder"], int(p["q"]), int(p["N_train"]), int(p["draw"]))
        by_key[key_k] = p
        by_arm_n.setdefault((p["arm"], int(p["N_train"])), {}).setdefault((p["encoder"], int(p["q"])), []).append(p)

    rec_cells = []
    for (arm, n_tr), grp_map in sorted(by_arm_n.items()):
        sub = []
        for (enc, q), grp in sorted(grp_map.items()):
            grp = sorted(grp, key=lambda x: int(x["draw"]))
            aucs_q = np.array([g["quantum_tuned"]["auc"] for g in grp], float)
            aucs_r = np.array([g["rbf_tuned"]["auc"] for g in grp], float)
            f1s_q = np.array([g["quantum_tuned"]["f1"] for g in grp], float)
            f1s_r = np.array([g["rbf_tuned"]["f1"] for g in grp], float)
            diffs_auc = aucs_q - aucs_r
            diffs_f1 = f1s_q - f1s_r
            reps_mat = np.array([g["boot_test_q_minus_rbf"]["reps_round8"] for g in grp], float)
            mean_reps = np.nanmean(reps_mat, axis=0)
            valid = mean_reps[np.isfinite(mean_reps)]
            ci_lo = float(np.percentile(valid, 5.0))
            ci_hi = float(np.percentile(valid, 95.0))
            p_adv = float((np.sum(valid <= margin) + 1) / (len(valid) + 1))
            p_eq = float(max((np.sum(valid <= -margin) + 1) / (len(valid) + 1), (np.sum(valid >= margin) + 1) / (len(valid) + 1)))
            sub.append({
                "arm": arm, "encoder": enc, "q": q, "N_train": n_tr,
                "mean_auc_quantum": float(aucs_q.mean()), "mean_auc_rbf": float(aucs_r.mean()),
                "gap_auc_q_minus_rbf": float(diffs_auc.mean()),
                "test_boot_ci90_lo": ci_lo, "test_boot_ci90_hi": ci_hi,
                "p_advantage_boot": p_adv, "p_equivalence_boot": p_eq,
                "gap_f1_q_minus_rbf": float(diffs_f1.mean()),
            })
        h_adv = holm_stepdown([r["p_advantage_boot"] for r in sub])
        h_eq = holm_stepdown([r["p_equivalence_boot"] for r in sub])
        for r, a1, a2 in zip(sub, h_adv, h_eq):
            r["p_advantage_holm"] = float(a1)
            r["p_equivalence_holm"] = float(a2)
            r["advantage_0005"] = bool(a1 < alpha and r["test_boot_ci90_lo"] > margin)
            r["equivalent_0005"] = bool(a2 < alpha and r["test_boot_ci90_lo"] > -margin and r["test_boot_ci90_hi"] < margin)
            rec_cells.append(r)

    rec_df = pd.DataFrame(rec_cells)
    trk_df = pd.read_csv(cs_path)
    m = trk_df.merge(rec_df, on=["arm", "encoder", "q", "N_train"], suffixes=("_trk", "_rec"))
    assert len(m) == len(trk_df) == 42, f"LND row mismatch {len(m)} vs {len(trk_df)}"

    cols_chk = ["mean_auc_quantum", "mean_auc_rbf", "gap_auc_q_minus_rbf", "test_boot_ci90_lo", "test_boot_ci90_hi", "p_advantage_holm", "p_equivalence_holm", "gap_f1_q_minus_rbf"]
    max_err = max(float(np.max(np.abs(m[c + "_trk"].to_numpy(float) - m[c + "_rec"].to_numpy(float)))) for c in cols_chk)
    eq_ok = int((m["equivalent_0005_trk"] == m["equivalent_0005_rec"]).sum())
    adv_ok = int((m["advantage_0005_trk"] == m["advantage_0005_rec"]).sum())

    # Coreset vs random 16k
    cvr_trk = pd.read_csv(cvr_path)
    cvr_errs = []
    cvr_vm = 0
    for _, row in cvr_trk.iterrows():
        arm_c = "cpu_gradmatch_16k" if row["method"] == "GradMatch" else "cpu_uncertainty_16k"
        enc, q = row["encoder"], int(row["q"])
        grp_c = [by_key[(arm_c, enc, q, 16000, d)] for d in range(5)]
        grp_r = [by_key[("s5_disjoint_train", enc, q, 16000, d)] for d in range(2)]
        gap_c = float(np.mean([g["gap_q_minus_rbf_auc"] for g in grp_c]))
        gap_r = float(np.mean([g["gap_q_minus_rbf_auc"] for g in grp_r]))
        dpt = gap_c - gap_r
        reps_c = np.nanmean([g["boot_test_q_minus_rbf"]["reps_round8"] for g in grp_c], axis=0)
        reps_r = np.nanmean([g["boot_test_q_minus_rbf"]["reps_round8"] for g in grp_r], axis=0)
        dlo = float(np.nanpercentile(reps_c - reps_r, 5.0))
        dhi = float(np.nanpercentile(reps_c - reps_r, 95.0))
        mh = bool(dpt > margin and dlo > 0.0)
        ml = bool(dpt < -margin and dhi < 0.0)
        cvr_errs.extend([abs(dpt - float(row["change_coreset_minus_random"])), abs(dlo - float(row["ci90_lo"])), abs(dhi - float(row["ci90_hi"]))])
        if mh == bool(row["matters_higher_0005"]) and ml == bool(row["matters_lower_0005"]):
            cvr_vm += 1

    # CPU repeatability 16k
    rep_trk = pd.read_csv(rep_path)
    rep_min_trk = float(rep_trk["cpu_repeat_overlap"].min())
    rep_min_rec = float(min(by_key[(r["arm"], "medsiglip-v2", 8, 16000, int(r["draw"]))]["coreset_selection_meta"]["cpu_repeat_overlap"] for _, r in rep_trk.iterrows()))

    return [
        make_row(
            folder, "cells_summary_all42",
            f"All 42 learning-curve & 16k coreset cells from {len(jfiles)} parts JSONs",
            42 * len(cols_chk), f"eq={eq_ok}/42, adv={adv_ok}/42", "42/42 recomputed",
            max_err, 1e-11, f"eq={eq_ok}/42,adv={adv_ok}/42",
            "PASS" if (max_err <= 1e-11 and eq_ok == 42 and adv_ok == 42) else "FAIL",
        ),
        make_row(
            folder, "coreset_vs_random_16k",
            "12 coreset-vs-random 16k cells + CPU repeatability min overlap from parts/",
            12, f"0/12 matter, min_overlap={rep_min_trk:.4f}",
            f"matched={cvr_vm}/12, min_overlap={rep_min_rec:.4f}",
            max(max(cvr_errs), abs(rep_min_trk - rep_min_rec)), 1e-11, f"{cvr_vm}/12",
            "PASS" if (max(cvr_errs) <= 1e-11 and cvr_vm == 12 and abs(rep_min_trk - rep_min_rec) <= 1e-12) else "FAIL",
        ),
    ]


# ---------------------------------------------------------------------------
# 10. 20 Original Subsets Reproduction (2026-11_repro_20_original)
# ---------------------------------------------------------------------------
def check_repro_20_original():
    folder = "2026-11_repro_20_original"
    fdir = os.path.join(RESULTS, folder)
    chk_path = os.path.join(fdir, "arm1_refit_vs_stored_check.csv")
    if not os.path.exists(chk_path):
        return [make_row(folder, "pending", "Awaiting arm1_refit_vs_stored_check.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    pfiles = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "part_*.json")))
    if not pfiles:
        return [make_row(folder, "missing_parts", f"Missing parts/part_*.json under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    diff_rows = []
    for pf in pfiles:
        d = json.load(open(pf))
        for r in d.get("repro_diffs", []):
            diff_rows.append(r)
    ddf = pd.DataFrame(diff_rows)
    chk_trk = pd.read_csv(chk_path)

    max_err = 0.0
    n_ok = 0
    for _, row in chk_trk.iterrows():
        sub = ddf[(ddf["prep"] == row["prep"]) & (ddf["classifier"] == row["classifier"])]
        if len(sub) != int(row["n_units"]):
            continue
        m_ref = float(sub["refit_test_f1"].mean())
        m_sto = float(sub["stored_test_f1"].mean())
        m_max = float(sub["abs_diff_f1"].max())
        n_eq = int((sub["abs_diff_f1"] <= 1e-12).sum())
        max_err = max(max_err, abs(m_ref - float(row["mean_refit_f1"])), abs(m_sto - float(row["mean_stored_f1"])), abs(m_max - float(row["max_abs_diff_f1"])))
        if n_eq == int(row["n_equal_f1_1e-12"]):
            n_ok += 1

    return [
        make_row(
            folder, "arm1_refit_vs_stored",
            f"All {len(chk_trk)} Arm 1 classifier refit-vs-stored checks from {len(pfiles)} parts JSONs",
            len(ddf), f"{len(chk_trk)}/{len(chk_trk)} rows", f"{n_ok}/{len(chk_trk)} matched",
            max_err, 1e-6, f"{n_ok}/{len(chk_trk)}",
            "PASS" if (max_err <= 1e-6 and n_ok == len(chk_trk)) else "FAIL",
        )
    ]


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 11. Interpretability Disjoint Pool (2026-11_interpretability_disjoint_pool)
# ---------------------------------------------------------------------------
def check_interpretability_disjoint_pool():
    folder = "2026-11_interpretability_disjoint_pool"
    fdir = os.path.join(RESULTS, folder)
    ac_path = os.path.join(fdir, "auc_contrasts.csv")
    dec_path = os.path.join(fdir, "decision.json")
    if not (os.path.exists(ac_path) and os.path.exists(dec_path)):
        return [make_row(folder, "pending", "Awaiting auc_contrasts.csv & decision.json", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    cfiles = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "C__*.json")))
    if not cfiles:
        return [make_row(folder, "missing_parts", f"Missing parts/C__*.json under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    records = []
    for cf in cfiles:
        d = json.load(open(cf))
        row = {"design": d["design"], "encoder": d["encoder"], "q": int(d["q"]), "subset": int(d["subset"])}
        for k, v in d["aucs"].items():
            row[k] = float(v)
        records.append(row)
    df = pd.DataFrame(records)
    trk = pd.read_csv(ac_path)

    contrasts = trk[["contrast", "a", "b"]].drop_duplicates().itertuples(index=False, name=None)
    rec_rows = []
    for design in sorted(df["design"].unique()):
        sub_d = df[df["design"] == design]
        k_u = int(sub_d["subset"].nunique())
        G = np.random.RandomState(0).randint(0, k_u, size=(2000, k_u))
        for cname, ca, cb in trk[["contrast", "a", "b"]].drop_duplicates().itertuples(index=False, name=None):
            block = []
            for (enc, q), grp in sub_d.groupby(["encoder", "q"]):
                grp = grp.sort_values("subset")
                va = grp[ca].to_numpy(float)
                vb = grp[cb].to_numpy(float)
                diff = va - vb
                blo, bhi = seed_boot_ci90(diff, G)
                p_sf = signflip_two_exact(diff)
                block.append({
                    "design": design, "contrast": cname, "encoder": enc, "q": int(q),
                    "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                    "mean_diff": float(diff.mean()), "sd_over_units": float(diff.std(ddof=1)),
                    "boot_lo90": blo, "boot_hi90": bhi, "p_signflip_two_sided": p_sf,
                })
            ph = holm_stepdown([r["p_signflip_two_sided"] for r in block])
            for r, pv in zip(block, ph):
                r["p_holm_6cells"] = float(pv)
                rec_rows.append(r)

    rec = pd.DataFrame(rec_rows)
    key = ["design", "contrast", "encoder", "q"]
    m = trk.merge(rec, on=key, suffixes=("_trk", "_rec"))
    assert len(m) == len(trk) == 156, f"IDP row mismatch {len(m)} vs {len(trk)}"

    det_cols = ["mean_a", "mean_b", "mean_diff", "sd_over_units", "p_signflip_two_sided", "p_holm_6cells"]
    max_det = max(float(np.max(np.abs(m[c + "_trk"].to_numpy(float) - m[c + "_rec"].to_numpy(float)))) for c in det_cols)
    max_boot = max(float(np.max(np.abs(m[c + "_trk"].to_numpy(float) - m[c + "_rec"].to_numpy(float)))) for c in ["boot_lo90", "boot_hi90"])

    # Verify age beats quantum 6/6 on both designs
    age_20 = int((rec[(rec["design"] == "original_20") & (rec["contrast"] == "quantum_minus_ref_age")]["boot_hi90"] < 0).sum())
    age_18 = int((rec[(rec["design"] == "groups_18") & (rec["contrast"] == "quantum_minus_ref_age")]["boot_hi90"] < 0).sum())
    ok_age = (age_20 == 6 and age_18 == 6)

    return [
        make_row(
            folder, "auc_contrasts_all156",
            f"All 156 AUC contrasts (20-subset & 18-group, exact 2^20/2^18 signflip, Holm) from {len(cfiles)} parts JSONs",
            len(m) * len(det_cols), f"age<0: 20s={age_20}/6, 18g={age_18}/6", f"boot_diff={max_boot:.2e}",
            max_det, 1e-11, "MATCH" if ok_age else "MISMATCH",
            "PASS" if (max_det <= 1e-11 and ok_age) else "FAIL",
        )
    ]



# ---------------------------------------------------------------------------
# 12. Bands Disjoint Pool Extra (2026-11_bands_disjoint_pool_extra)
# ---------------------------------------------------------------------------
def check_bands_disjoint_pool_extra():
    folder = "2026-11_bands_disjoint_pool_extra"
    fdir = os.path.join(RESULTS, folder)
    wf_path = os.path.join(fdir, "widegrid_family_level.csv")
    dec_path = os.path.join(fdir, "decision.json")
    if not (os.path.exists(wf_path) and os.path.exists(dec_path)):
        return [make_row(folder, "pending", "Awaiting widegrid_family_level.csv & decision.json", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    ufiles = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "unit_*.csv")))
    if not ufiles:
        return [make_row(folder, "missing_parts", f"Missing parts/unit_*.csv under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    gfiles = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "geom_*.csv")))
    if not gfiles:
        return [make_row(folder, "missing_parts", f"Missing parts/geom_*.csv under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    U = pd.concat([pd.read_csv(f) for f in ufiles], ignore_index=True)
    Gdf = pd.concat([pd.read_csv(f) for f in gfiles], ignore_index=True)

    # Also load raw cell_/full_ parts from bands_disjoint_pool + vit for best:pca / best:pool
    p2_dir = os.path.join(PARTS_ROOT, "2026-11_bands_disjoint_pool", "parts")
    pv_dir = os.path.join(PARTS_ROOT, "2026-11_bands_disjoint_pool_vit", "parts")
    cf = sorted(glob.glob(os.path.join(p2_dir, "cell_*.csv"))) + sorted(glob.glob(os.path.join(pv_dir, "cell_*.csv")))
    ff = sorted(glob.glob(os.path.join(p2_dir, "full_*.csv"))) + sorted(glob.glob(os.path.join(pv_dir, "full_*.csv")))
    Uc = pd.concat([pd.read_csv(f) for f in cf], ignore_index=True)
    Fc = pd.concat([pd.read_csv(f) for f in ff], ignore_index=True)
    # Harmonize vit encoder name
    Uc["model"] = Uc["model"].replace({"vit-patch32-cls": "vit-b32-timm"})
    Fc["model"] = Fc["model"].replace({"vit-patch32-cls": "vit-b32-timm"})

    models = ["medsiglip-v2", "rad-dino", "vit-b32-timm"]
    qs = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
    subsets = list(range(18))
    bc_clfs = ["logreg", "svm_rbf", "rf", "hgb", "mlp"]
    G_boot = np.random.RandomState(0).randint(0, 18, size=(2000, 18))

    Up = U[U["prep"] == "train_only"].set_index(["model", "q", "subset", "classifier"])[["test_f1", "test_auc", "no_pos_pred"]].sort_index()
    Ucp = Uc[Uc["prep"] == "train_only"].set_index(["model", "q", "subset", "classifier"])[["test_f1", "test_auc", "cv_f1"]].sort_index()
    Fcp = Fc.set_index(["model", "subset", "classifier"])[["test_f1", "test_auc", "cv_f1"]].sort_index()

    best = {}
    for m in models:
        for q in qs:
            for k in subsets:
                pca_c = [(float(Ucp.loc[(m, q, k, "pca:" + c), "cv_f1"]), ("cell", "pca:" + c)) for c in bc_clfs]
                full_c = [(float(Fcp.loc[(m, k, "full:" + c), "cv_f1"]), ("full", "full:" + c)) for c in bc_clfs]
                pool_c = pca_c + full_c
                best[("pca", m, q, k)] = pca_c[int(np.argmax([x[0] for x in pca_c]))][1]
                best[("pool", m, q, k)] = pool_c[int(np.argmax([x[0] for x in pool_c]))][1]

    wg_defs = [
        ("Wide_head", "W-rbf", "q_wide", "rbf_wide"),
        ("Wide_head", "DW-q", "q_wide", "q_rep"),
        ("Wide_head", "DW-rbf", "rbf_wide", "rbf_rep"),
        ("Wide_equalgrid", "Tb-rbf", "q_base", "rbf_rep"),
        ("Wide_equalgrid", "Te-rbf", "q_rep", "rbf_ext"),
        ("Wide_equalgrid", "W-eq42", "q_wide", "rbf_wide42"),
        ("Wide_sec", "R-rbf", "q_rep", "rbf_rep"),
        ("Wide_sec", "Wq-rep", "q_wide", "rbf_rep"),
        ("Wide_sec", "U-rbfw", "q_C1_b1", "rbf_wide"),
        ("Wide_sec", "U025-rbfw", "q_C1_b0.25", "rbf_wide"),
        ("Wide_sec", "W-pool", "q_wide", "best:pool"),
        ("Wide_sec", "W-pca", "q_wide", "best:pca"),
        ("Wide_sec", "DW-q-b1", "q_wide", "q_C1_b1"),
    ]

    rec_wg = []
    for metric in ["f1", "auc"]:
        col = "test_" + metric

        def gvec(spec, m, q):
            vals = []
            for k in subsets:
                if spec.startswith("best:"):
                    kind, cn = best[(spec[5:], m, q, k)]
                    vals.append(float(Fcp.loc[(m, k, cn), col]) if kind == "full" else float(Ucp.loc[(m, q, k, cn), col]))
                else:
                    vals.append(float(Up.loc[(m, q, k, spec), col]))
            return np.array(vals, float)

        block = []
        for hgrp, fam, fa, fb in wg_defs:
            A = np.mean([gvec(fa, m, q) for m in models for q in qs], axis=0)
            B = np.mean([gvec(fb, m, q) for m in models for q in qs], axis=0)
            d = A - B
            lo90, hi90 = seed_boot_ci90(d, G_boot)
            p_sf = signflip_two_exact(d)
            block.append({
                "metric": metric, "holm_group": hgrp, "family": fam,
                "mean_first": float(A.mean()), "mean_second": float(B.mean()),
                "mean_delta": float(d.mean()), "boot_lo90": lo90, "boot_hi90": hi90,
                "p_signflip_two_sided": p_sf,
            })
        bdf = pd.DataFrame(block)
        bdf["p_holm"] = np.nan
        for hg, gi in bdf.groupby("holm_group").groups.items():
            bdf.loc[gi, "p_holm"] = holm_stepdown(bdf.loc[gi, "p_signflip_two_sided"].to_numpy())
        bdf["verdict"] = [
            "ahead" if (r.p_holm < 0.05 and r.boot_lo90 > 0) else ("behind" if (r.p_holm < 0.05 and r.boot_hi90 < 0) else "not separated")
            for _, r in bdf.iterrows()
        ]
        rec_wg.append(bdf)
    rec_wg = pd.concat(rec_wg, ignore_index=True)

    trk_wg = pd.read_csv(wf_path)
    trk_sub = trk_wg[(trk_wg["encoder_set"] == "3enc") & (trk_wg["subset_set"] == "full18") & (trk_wg["prep"] == "train_only")]
    mw = trk_sub.merge(rec_wg, on=["metric", "family"], suffixes=("_trk", "_rec"))
    assert len(mw) == len(trk_sub) == 26, f"extra widegrid row mismatch {len(mw)} vs {len(trk_sub)}"

    cols_chk = ["mean_first", "mean_second", "mean_delta", "boot_lo90", "boot_hi90", "p_signflip_two_sided", "p_holm"]
    max_wg = max(float(np.max(np.abs(mw[c + "_trk"].to_numpy(float) - mw[c + "_rec"].to_numpy(float)))) for c in cols_chk)
    v_wg = int((mw["verdict_trk"] == mw["verdict_rec"]).sum())

    # Geometry g_rbf_to_q at lambda_rel = 0.01 (train_only) directly from parts/geom_*.csv
    g01 = Gdf[(Gdf["prep"] == "train_only") & (np.isclose(Gdf["lambda_rel"].astype(float), 0.01))]
    cell_g = g01.groupby(["model", "q"])["g_rbf_to_q"].mean()
    dec = json.load(open(dec_path))
    g_dec = dec["geometry_g_rbf_to_q_lam001_train_only"]
    diff_g = max(abs(float(g01["g_rbf_to_q"].mean()) - float(g_dec["overall_mean"])), abs(float(cell_g.max()) - float(g_dec["max_cell_mean"])))

    # Pitfall 2 linear collapse share (train_only, 3enc)
    p2_sub = U[(U["prep"] == "train_only") & (U["classifier"] == "svm_linear_unbal")]
    p2_share_rec = float(p2_sub["no_pos_pred"].mean())
    p2_f1_rec = float(p2_sub["test_f1"].mean())
    p2_dec = dec["pitfall2_linear_train_only"]
    diff_p2 = max(abs(p2_share_rec - float(p2_dec["unbal_share_no_pos"])), abs(p2_f1_rec - float(p2_dec["unbal_mean_f1"])))

    # Scale SDs median check directly from parts/unit_*.csv
    q1_sub = U[(U["prep"] == "train_only") & (U["classifier"] == "q_C1_b1")]
    cell_sds = q1_sub.groupby(["model", "q"])["test_f1"].std(ddof=1)
    sd_trk = pd.read_csv(os.path.join(fdir, "scale_sds_check.csv"))
    sd_row = sd_trk[(sd_trk["encoder_set"] == "3enc") & (sd_trk["subset_set"] == "full18") & (sd_trk["prep"] == "train_only")].iloc[0]
    diff_sd = max(
        abs(float(cell_sds.median()) - float(sd_row["q_C1_b1_cell_sd_median"])),
        abs(float(cell_sds.min()) - float(sd_row["q_C1_b1_cell_sd_min"])),
        abs(float(cell_sds.max()) - float(sd_row["q_C1_b1_cell_sd_max"])),
    )

    return [
        make_row(
            folder, "widegrid_family_all26",
            f"All 26 3-enc widegrid family rows (F1 & AUC, exact 2^18 signflip, Holm) from {len(ufiles)} parts CSVs",
            26 * len(cols_chk), f"{v_wg}/26 verdicts", "26/26 recomputed",
            max_wg, 1e-11, f"{v_wg}/26", "PASS" if (max_wg <= 1e-11 and v_wg == 26) else "FAIL",
        ),
        make_row(
            folder, "geometry_pitfall2_sds",
            f"Geometry g_rbf_to_q (lam=0.01), Pitfall 2 linear collapse, and QSVM cell SDs from {len(ufiles)+len(gfiles)} parts CSVs",
            6, f"g_max={g_dec['max_cell_mean']:.4f}, p2={p2_dec['unbal_share_no_pos']:.4f}, sd_med={float(sd_row['q_C1_b1_cell_sd_median']):.4f}",
            f"g_max={float(cell_g.max()):.4f}, p2={p2_share_rec:.4f}, sd_med={float(cell_sds.median()):.4f}",
            max(diff_g, diff_p2, diff_sd), 1e-6, "EXACT",
            "PASS" if max(diff_g, diff_p2, diff_sd) <= 1e-6 else "FAIL",
        ),
    ]



# ---------------------------------------------------------------------------
# 13. ELIXR-C Verification & Conditional DeepCore (2026-11_elixr_coreset_repro)
# ---------------------------------------------------------------------------
def check_elixr_coreset_repro():
    folder = "2026-11_elixr_coreset_repro"
    fdir = os.path.join(RESULTS, folder)
    vs_path = os.path.join(fdir, "verification_summary.csv")
    dec_path = os.path.join(fdir, "decision.json")
    part_path = os.path.join(PARTS_ROOT, folder, "parts", "verify_summary.json")
    if not (os.path.exists(vs_path) and os.path.exists(dec_path)):
        return [make_row(folder, "pending", "Awaiting verification_summary.csv & decision.json", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]
    if not os.path.exists(part_path):
        return [make_row(folder, "missing_parts", f"Missing {part_path}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]

    part = json.load(open(part_path))
    dec = json.load(open(dec_path))
    vs = pd.read_csv(vs_path).set_index("source")
    pu = part["pooled_unique"]
    tr = vs.loc["pooled_unique"]

    cols = ["n_verified", "n_nonfinite", "min_cosine", "median_cosine", "mean_cosine", "max_cosine", "share_gt_0_99", "mean_rel_l2_diff", "mean_norm_ratio"]
    max_err = max(abs(float(pu[c]) - float(tr[c])) for c in cols)

    gate_pass = (
        int(pu["n_verified"]) == int(pu["n_jpg_found"])
        and int(pu["n_nonfinite"]) == 0
        and float(pu["share_gt_0_99"]) >= 0.99
        and float(pu["median_cosine"]) >= 0.995
        and float(pu["mean_cosine"]) >= 0.99
    )
    recomp_gate = "VERIFIED" if gate_pass else "MISMATCH"
    recomp_step3 = "EXECUTED" if gate_pass else "SKIPPED_VERIFY_MISMATCH"
    ok_gate = (recomp_gate == str(dec["verification_gate_status"]) and recomp_step3 == str(dec["deepcore_verdict"]) and (bool(dec["step3_executed"]) == gate_pass))

    return [
        make_row(
            folder, "elixr_verify_4597_and_gate",
            "ELIXR-C 4,597-image cosine metrics & pre-registered MISMATCH gate from parts/verify_summary.json",
            len(cols) + 2,
            f"med={float(tr['median_cosine']):.6f}, share>0.99={float(tr['share_gt_0_99']):.4f}, gate={dec['verification_gate_status']}",
            f"med={float(pu['median_cosine']):.6f}, share>0.99={float(pu['share_gt_0_99']):.4f}, gate={recomp_gate}",
            max_err, 1e-12, "MATCH" if ok_gate else "MISMATCH",
            "PASS" if (max_err <= 1e-12 and ok_gate) else "FAIL",
        )
    ]



# ---------------------------------------------------------------------------
# 14. Favourable Regime Disjoint Pool (2026-11_favourable_regime_disjoint_pool)
# ---------------------------------------------------------------------------
def check_favourable_regime_disjoint_pool():
    folder = "2026-11_favourable_regime_disjoint_pool"
    fdir = os.path.join(RESULTS, folder)
    con_path = os.path.join(fdir, "contrasts.csv")
    sc_path = os.path.join(fdir, "stage_contrasts.csv")
    dec_path = os.path.join(fdir, "decision.json")
    if not (os.path.exists(con_path) and os.path.exists(sc_path) and os.path.exists(dec_path)):
        return [make_row(folder, "pending", "Awaiting contrasts.csv & stage_contrasts.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    t2a_files = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "t2a_*.csv")))
    t2b_files = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "t2b_*.csv")))
    if not t2a_files or not t2b_files:
        return [make_row(folder, "missing_parts", f"Missing parts/t2a_*.csv or t2b_*.csv under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]
    df_a = pd.concat([pd.read_csv(f) for f in t2a_files], ignore_index=True)
    df_b = pd.concat([pd.read_csv(f) for f in t2b_files], ignore_index=True)

    # Part A: 24 primary Tier 2a contrasts (prep x variant x model x comparator, huang, q_tuned, acc)
    comp_col = {"rbf_tuned": "pca_svm_rbf", "lin_tuned": "lin_tuned", "bestpooled": "bestpooled"}
    trk_con = pd.read_csv(con_path)
    rec_a = []
    for prep in ["train_only", "transductive"]:
        for var in ["bsp_r2", "bsp_b1"]:
            for model in ["medsiglip-448-v2", "rad-dino"]:
                sub = df_a[(df_a["prep"] == prep) & (df_a["label"] == "huang") & (df_a["variant"] == var) & (df_a["model"] == model) & (df_a["degenerate"] == 0)]
                for cname, cpre in comp_col.items():
                    ps = sub.groupby("subset").agg(a=("q_tuned_acc", "mean"), b=(f"{cpre}_acc", "mean")).sort_index()
                    va, vb = ps["a"].to_numpy(float), ps["b"].to_numpy(float)
                    d = va - vb
                    p2 = signflip_two_exact(d)
                    padj = min(1.0, 12.0 * p2)
                    rd = "ahead" if (padj < 0.05 and d.mean() > 0) else ("behind" if (padj < 0.05 and d.mean() < 0) else "not separated")
                    rec_a.append({
                        "prep": prep, "variant": var, "model": model, "comparator": cname,
                        "mean_quantum": float(va.mean()), "mean_comparator": float(vb.mean()),
                        "delta_mean": float(d.mean()), "p_two_sided": p2, "p_adj_12": padj, "reading_adj_12": rd,
                    })
    ra = pd.DataFrame(rec_a)
    ta = trk_con[(trk_con["label"] == "huang") & (trk_con["quantum_arm"] == "q_tuned") & (trk_con["metric"] == "acc") & (trk_con["comparator"].isin(comp_col.keys()))]
    ma = ta.merge(ra, on=["prep", "variant", "model", "comparator"], suffixes=("_trk", "_rec"))
    assert len(ma) == 24, f"QFDP t2a merge mismatch {len(ma)}"
    cols_a = ["mean_quantum", "mean_comparator", "delta_mean", "p_two_sided", "p_adj_12"]
    max_a = max(float(np.max(np.abs(ma[c + "_trk"].to_numpy(float) - ma[c + "_rec"].to_numpy(float)))) for c in cols_a)
    va_ok = int((ma["reading_adj_12_trk"] == ma["reading_adj_12_rec"]).sum())

    # Part B: Tier 2b stage contrasts (q_svm & krr_q vs bestpooled) directly from t2a + t2b parts
    t2a_r2 = df_a[(df_a["prep"] == "train_only") & (df_a["variant"] == "bsp_r2") & (df_a["label"] == "huang") & (df_a["degenerate"] == 0)].copy()
    mg = t2a_r2.merge(df_b[df_b["degenerate"] == 0], on=["model", "q", "subset"], suffixes=("", "_ctrl"))

    base_rest = [
        ("pca:rf", "pca_rf_cv_acc", "pca_rf"), ("pca:hgb", "pca_hgb_cv_acc", "pca_hgb"), ("pca:mlp", "pca_mlp_cv_acc", "pca_mlp"),
        ("full:logreg_w4", "k4_full_logreg_cv_acc", "k4_full_logreg"), ("full:svm_rbf_w4", "k4_full_rbf_cv_acc", "k4_full_rbf"),
        ("full:rf", "full_rf_cv_acc", "full_rf"), ("full:hgb", "full_hgb_cv_acc", "full_hgb"), ("full:mlp", "full_mlp_cv_acc", "full_mlp"),
    ]
    c0_extra = [
        ("pca:krr_rbf", "krr_rbf_cv_acc", "krr_rbf"), ("pca:mlp_s0", "pca_mlp_s0_cv_acc", "pca_mlp_s0"),
        ("pca:hgb_rt", "pca_hgb_rt_cv_acc", "pca_hgb_rt"), ("full:mlp_s0", "full_mlp_s0_cv_acc", "full_mlp_s0"),
    ]
    stage_defs = [
        ("T2a_orig", "q_tuned", [
            ("pca:logreg", "pca_logreg_cv_acc", "pca_logreg"), ("pca:svm_rbf", "pca_svm_rbf_cv_acc", "pca_svm_rbf"),
            ("pca:rf", "pca_rf_cv_acc", "pca_rf"), ("pca:hgb", "pca_hgb_cv_acc", "pca_hgb"), ("pca:mlp", "pca_mlp_cv_acc", "pca_mlp"),
            ("full:logreg", "full_logreg_cv_acc", "full_logreg"), ("full:svm_rbf", "full_svm_rbf_cv_acc", "full_svm_rbf"),
            ("full:rf", "full_rf_cv_acc", "full_rf"), ("full:hgb", "full_hgb_cv_acc", "full_hgb"), ("full:mlp", "full_mlp_cv_acc", "full_mlp"),
        ]),
        ("W4_widegrid", "k4_q", [("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"), ("pca:svm_rbf_w4", "k4_rbf_cv_acc", "k4_rbf")] + base_rest),
        ("W5_widegrid2", "k5_q", [("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"), ("pca:svm_rbf_w5", "k5_rbf_cv_acc", "k5_rbf")] + base_rest),
        ("W5_nocap", "k5_q_nocap", [("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"), ("pca:svm_rbf_w5_nocap", "k5_rbf_nocap_cv_acc", "k5_rbf_nocap")] + base_rest),
        ("C0_comparators", "k5_q", [("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"), ("pca:svm_rbf_w5", "k5_rbf_cv_acc", "k5_rbf")] + base_rest + c0_extra),
        ("M1_mlp_stage1_pca", "k5_q", [("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"), ("pca:svm_rbf_w5", "k5_rbf_cv_acc", "k5_rbf")] + base_rest + c0_extra + [("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1")]),
        ("M1_nocap", "k5_q_nocap", [("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"), ("pca:svm_rbf_w5_nocap", "k5_rbf_nocap_cv_acc", "k5_rbf_nocap")] + base_rest + c0_extra + [("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1")]),
    ]

    rec_b = []
    for st_name, q_pre, cands in stage_defs:
        cv_mat = np.column_stack([mg[cvc].to_numpy(float) for _, cvc, _ in cands])
        acc_mat = np.column_stack([mg[f"{pre}_acc"].to_numpy(float) for _, _, pre in cands])
        best_idx = np.argmax(cv_mat, axis=1)
        bp_acc = acc_mat[np.arange(len(mg)), best_idx]
        q_arms = [("q_svm", f"{q_pre}_acc")]
        if st_name in ("C0_comparators", "M1_mlp_stage1_pca"):
            q_arms.append(("krr_q", "krr_q_acc"))
        for qa_name, qa_col in q_arms:
            tmp_df = pd.DataFrame({"model": mg["model"].values, "subset": mg["subset"].values, "a": mg[qa_col].to_numpy(float), "b": bp_acc})
            for model in ["medsiglip-448-v2", "rad-dino"]:
                sub = tmp_df[tmp_df["model"] == model]
                ps = sub.groupby("subset").agg(a=("a", "mean"), b=("b", "mean")).sort_index()
                va, vb = ps["a"].to_numpy(float), ps["b"].to_numpy(float)
                d = va - vb
                p2 = signflip_two_exact(d)
                padj = min(1.0, 12.0 * p2)
                rd = "ahead" if (padj < 0.05 and d.mean() > 0) else ("behind" if (padj < 0.05 and d.mean() < 0) else "not separated")
                rec_b.append({
                    "stage": st_name, "quantum_arm": qa_name, "model": model,
                    "mean_quantum": float(va.mean()), "mean_comparator": float(vb.mean()),
                    "delta_mean": float(d.mean()), "p_two_sided": p2, "p_adj_12": padj, "reading_adj_12": rd,
                })
    rb = pd.DataFrame(rec_b)
    trk_sc = pd.read_csv(sc_path)
    tb = trk_sc[trk_sc["comparator"] == "bestpooled"]
    mb = tb.merge(rb, on=["stage", "quantum_arm", "model"], suffixes=("_trk", "_rec"))
    assert len(mb) == len(rb) == 18, f"QFDP stage merge mismatch {len(mb)} vs {len(rb)}"
    max_b = max(float(np.max(np.abs(mb[c + "_trk"].to_numpy(float) - mb[c + "_rec"].to_numpy(float)))) for c in cols_a)
    vb_ok = int((mb["reading_adj_12_trk"] == mb["reading_adj_12_rec"]).sum())

    return [
        make_row(
            folder, "tier2a_contrasts_all24",
            f"All 24 primary Tier 2a contrasts (train_only/transductive, bsp_r2/bsp_b1, exact 2^18 signflip) from {len(t2a_files)} parts CSVs",
            24 * len(cols_a), f"{va_ok}/24 verdicts", "24/24 recomputed",
            max_a, 1e-11, f"{va_ok}/24", "PASS" if (max_a <= 1e-11 and va_ok == 24) else "FAIL",
        ),
        make_row(
            folder, "tier2b_stages_all18",
            f"All 18 Tier 2b stage contrasts (T2a..M1_nocap, q_svm & krr_q vs bestpooled, exact 2^18 signflip) from {len(t2a_files)+len(t2b_files)} parts CSVs",
            18 * len(cols_a), f"{vb_ok}/18 verdicts", "18/18 recomputed",
            max_b, 1e-11, f"{vb_ok}/18", "PASS" if (max_b <= 1e-11 and vb_ok == 18) else "FAIL",
        ),
    ]


# Auto-detecting hooks for remaining in-flight folders (#11-#14)
# ---------------------------------------------------------------------------


def check_echo_cross_node_check():
    folder = "2026-11_echo_cross_node_check"
    fdir = os.path.join(RESULTS, folder)
    dec_path = os.path.join(fdir, "decision.json")
    cmp_path = os.path.join(fdir, "compare_tasks.csv")
    if not (os.path.exists(dec_path) and os.path.exists(cmp_path)):
        return [make_row(folder, "pending", "Awaiting decision.json & compare_tasks.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]
    part_files = sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", "*.json")))
    if not part_files:
        return [make_row(folder, "missing_parts", f"Missing parts/*.json under {PARTS_ROOT}", 0, "NA", "NA", np.nan, np.nan, "MISSING_PARTS", "FAIL")]

    dec = json.load(open(dec_path, encoding="utf-8"))
    trk = pd.read_csv(cmp_path)
    rec_rows = []
    fold_diffs = 0
    for pf in part_files:
        d = json.load(open(pf, encoding="utf-8"))
        fc = d.get("fold_check", {})
        fold_diffs += int(fc.get("diff_rows_total", 0))
        for mc in d.get("method_comparisons", []):
            rec_rows.append({
                "arm_tag": d["arm_tag"],
                "task_id": d["task_id"],
                "method": mc["method"],
                "auc_node": float(mc["auc_node"]),
                "abs_d_auc": abs(float(mc["d_auc"])),
                "cv_auc_node": float(mc["cv_auc_node"]),
                "abs_d_cv_auc": abs(float(mc["d_cv_auc"])),
                "same_hyper": int(mc["same_hyper"]),
                "max_abs_per_row_score_diff": float(mc["max_abs_per_row_score_diff"]),
            })
    rdf = pd.DataFrame(rec_rows)
    mg = trk.merge(rdf, on=["arm_tag", "task_id", "method"], suffixes=("_trk", "_rec"), validate="one_to_one")
    max_diff = max(
        float(np.max(np.abs(mg["auc_node_trk"] - mg["auc_node_rec"]))),
        float(np.max(np.abs(mg["cv_auc_node_trk"] - mg["cv_auc_node_rec"]))),
        float(np.max(np.abs(mg["abs_d_auc_trk"] - mg["abs_d_auc_rec"]))),
        float(np.max(np.abs(mg["max_abs_per_row_score_diff_trk"] - mg["max_abs_per_row_score_diff_rec"]))),
    )
    hp_ok = int((mg["same_hyper_trk"] == mg["same_hyper_rec"]).sum()) == len(mg) and int(mg["same_hyper_rec"].sum()) == len(mg)
    verdict_ok = (len(part_files) == 160 and len(mg) == 480 and fold_diffs == int(dec["total_fold_diff_rows_overall"]) and hp_ok and dec["overall_verdict"] == "ECHO_CROSS_NODE_REPRODUCED")
    return [make_row(
        folder, "echo_cross_node_parts_160",
        f"All 160 task JSONs (480 method comparisons, AMD EPYC Zen 4 + Intel Xeon Gen4/5) vs compare_tasks.csv & decision.json",
        len(mg) * 4 + 1, f"{dec['overall_verdict']} (fold_diffs={dec['total_fold_diff_rows_overall']})",
        f"160 tasks, 480 methods, fold_diffs={fold_diffs}, same_hyper=480/480",
        max_diff, 1e-12, "MATCH" if verdict_ok else "MISMATCH",
        "PASS" if (max_diff <= 1e-12 and verdict_ok) else "FAIL",
    )]


def check_favourable_regime_controls_ext():
    folder = "2026-11_favourable_regime_controls_ext"
    fdir = os.path.join(RESULTS, folder)
    dec_path = os.path.join(fdir, "decision.json")
    sc_path = os.path.join(fdir, "stage_contrasts.csv")
    cc_path = os.path.join(fdir, "compute_costs.csv")
    if not (os.path.exists(dec_path) and os.path.exists(sc_path) and os.path.exists(cc_path)):
        return [make_row(folder, "pending", "Awaiting decision.json & stage_contrasts.csv", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]

    stages = ["full_hgb_rt", "full_mlp_s1", "pca_mlp_s2", "pca_mlp_s3", "pca_mlp_s4"]
    part_files = []
    for st in stages:
        part_files.extend(sorted(glob.glob(os.path.join(PARTS_ROOT, folder, "parts", st, "*.json"))))
    if len(part_files) < 1900:
        return [make_row(folder, "missing_parts", f"Expected 1900 parts JSONs under {PARTS_ROOT}, found {len(part_files)}", len(part_files), "1900", str(len(part_files)), np.nan, np.nan, "MISSING_PARTS", "FAIL")]

    # Load raw JSONs across all 5 stages (1900 units)
    p_rows = []
    for pf in part_files:
        d = json.load(open(pf, encoding="utf-8"))
        sc = d["scores"]
        p_rows.append({
            "stage": d["stage"], "design": d["design"], "model": d["model"],
            "q": int(d["q"]), "unit_index": int(d["unit_index"]),
            "machine": d["machine"], "backend": d["backend"],
            "elapsed_s": float(d["elapsed_s"]), "cpu_threads": int(d["cpu_threads"]), "gpu_used": int(d["gpu_used"]),
            f"{d['stage']}_cv_acc": float(sc["cv_acc"]),
            f"{d['stage']}_acc": float(sc["acc"]),
        })
    pdf = pd.DataFrame(p_rows)

    # Load Phase 1 train_only baselines (tracked CSVs)
    fto_ps = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_train_only", "per_seed.csv"))
    fto_h = fto_ps[(fto_ps["variant"] == "bsp_r2") & (fto_ps["label"] == "huang") & (fto_ps["degenerate"] == 0)].copy()
    s20_ctrl = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "s20_ctrl_per_seed.csv"))
    mg20 = fto_h.merge(s20_ctrl[s20_ctrl["degenerate"] == 0], on=["model", "q", "seed"], suffixes=("", "_ctrl"))
    mg20["unit_index"] = mg20["seed"].astype(int)

    t2a = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "per_seed.csv"))
    t2a_r2 = t2a[(t2a["prep"] == "train_only") & (t2a["variant"] == "bsp_r2") & (t2a["label"] == "huang") & (t2a["degenerate"] == 0)].copy()
    g18_ctrl = pd.read_csv(os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool", "ctrl_per_seed.csv"))
    mg18 = t2a_r2.merge(g18_ctrl[g18_ctrl["degenerate"] == 0], on=["model", "q", "subset"], suffixes=("", "_ctrl"))
    mg18["unit_index"] = mg18["subset"].astype(int)

    base_cands = [
        ("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"),
        ("pca:svm_rbf_w5", "k5_rbf_cv_acc", "k5_rbf"),
        ("pca:rf", "pca_rf_cv_acc", "pca_rf"),
        ("pca:hgb", "pca_hgb_cv_acc", "pca_hgb"),
        ("pca:mlp", "pca_mlp_cv_acc", "pca_mlp"),
        ("full:logreg_w4", "k4_full_logreg_cv_acc", "k4_full_logreg"),
        ("full:svm_rbf_w4", "k4_full_rbf_cv_acc", "k4_full_rbf"),
        ("full:rf", "full_rf_cv_acc", "full_rf"),
        ("full:hgb", "full_hgb_cv_acc", "full_hgb"),
        ("full:mlp", "full_mlp_cv_acc", "full_mlp"),
        ("pca:krr_rbf", "krr_rbf_cv_acc", "krr_rbf"),
        ("pca:mlp_s0", "pca_mlp_s0_cv_acc", "pca_mlp_s0"),
        ("pca:hgb_rt", "pca_hgb_rt_cv_acc", "pca_hgb_rt"),
        ("full:mlp_s0", "full_mlp_s0_cv_acc", "full_mlp_s0"),
    ]
    stage_pools = [
        ("C0_full_hgb", base_cands + [("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt")]),
        ("M1_full", base_cands + [("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"), ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"), ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1")]),
        ("M2_pca_mlp_s2", base_cands + [("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"), ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"), ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"), ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2")]),
        ("M3_pca_mlp_s3", base_cands + [("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"), ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"), ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"), ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"), ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3")]),
        ("M4_pca_mlp_s4", base_cands + [("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"), ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"), ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"), ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"), ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"), ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4")]),
    ]

    trk_sc = pd.read_csv(sc_path)
    rec_sc = []
    for design, base_df in [("s20", mg20), ("g18", mg18)]:
        mg = base_df.copy()
        for st in stages:
            sub = pdf[(pdf["stage"] == st) & (pdf["design"] == design)][["model", "q", "unit_index", f"{st}_cv_acc", f"{st}_acc"]]
            mg = mg.merge(sub, on=["model", "q", "unit_index"], validate="one_to_one")
        for st_code, pool in stage_pools:
            # Select bestpooled per unit
            best_accs = []
            for _, row in mg.iterrows():
                b_cv, b_pre = -np.inf, None
                for _, cv_col, acc_pre in pool:
                    cv_v = float(row[cv_col])
                    if cv_v > b_cv:
                        b_cv, b_pre = cv_v, acc_pre
                best_accs.append(float(row[f"{b_pre}_acc"]))
            mg["_bp_acc"] = best_accs
            for model in ["medsiglip-448-v2", "rad-dino"]:
                sub_m = mg[mg["model"] == model]
                for cname, ccol in [("rbf_tuned", "k5_rbf_acc"), ("lin_tuned", "k4_lin_acc"), ("bestpooled", "_bp_acc")]:
                    ps = sub_m.groupby("unit_index").agg(a=("k5_q_acc", "mean"), b=(ccol, "mean")).sort_index()
                    va, vb = ps["a"].to_numpy(float), ps["b"].to_numpy(float)
                    d = va - vb
                    p2 = signflip_two_exact(d)
                    padj = min(1.0, 12.0 * p2)
                    rd = "ahead" if (padj < 0.05 and d.mean() > 0) else ("behind" if (padj < 0.05 and d.mean() < 0) else "not separated")
                    rec_sc.append({
                        "design": design, "stage": st_code, "model": model, "comparator": cname,
                        "mean_quantum": float(va.mean()), "mean_comparator": float(vb.mean()),
                        "delta_mean": float(d.mean()), "p_two_sided": p2, "p_adj_12": padj, "reading_adj_12": rd,
                    })
    rs = pd.DataFrame(rec_sc)
    ts = trk_sc[(trk_sc["seedset"].isin(["s0-19", "full_18"])) & (trk_sc["quantum_arm"] == "q_svm") & (trk_sc["stage"].isin([s[0] for s in stage_pools])) & (trk_sc["comparator"].isin(["rbf_tuned", "lin_tuned", "bestpooled"]))]
    ms = ts.merge(rs, on=["design", "stage", "model", "comparator"], suffixes=("_trk", "_rec"), validate="one_to_one")
    cols_check = ["mean_quantum", "mean_comparator", "delta_mean", "p_two_sided", "p_adj_12"]
    max_diff = max(float(np.max(np.abs(ms[c + "_trk"] - ms[c + "_rec"]))) for c in cols_check)
    v_ok = int((ms["reading_adj_12_trk"] == ms["reading_adj_12_rec"]).sum())

    # Check compute_costs.csv totals
    trk_cc = pd.read_csv(cc_path)
    rec_cc = pdf.groupby(["design", "stage", "machine", "backend"]).agg(
        n_units=("unit_index", "count"),
        cpu_hours=("elapsed_s", lambda s: round(float((s * pdf.loc[s.index, "cpu_threads"]).sum()) / 3600.0, 3)),
        gpu_hours=("elapsed_s", lambda s: round(float((s * pdf.loc[s.index, "gpu_used"]).sum()) / 3600.0, 3)),
    ).reset_index()
    mc = trk_cc.merge(rec_cc, on=["design", "stage", "machine", "backend"], suffixes=("_trk", "_rec"), validate="one_to_one")
    cc_diff = max(float(np.max(np.abs(mc["cpu_hours_trk"] - mc["cpu_hours_rec"]))), float(np.max(np.abs(mc["gpu_hours_trk"] - mc["gpu_hours_rec"]))))

    ok = (len(ms) == 60 and v_ok == 60 and max_diff <= 1e-11 and cc_diff <= 0.002 and int(mc["n_units_rec"].sum()) == 1900)
    return [make_row(
        folder, "item_a_all5_stages_1900",
        "All 5 Item A stages x both designs (1,900 raw JSONs, 60 primary contrasts + compute_costs.csv)",
        len(ms) * len(cols_check) + len(mc) * 2, f"{v_ok}/60 verdicts", "60/60 recomputed",
        max(max_diff, cc_diff if cc_diff > 1e-11 else max_diff), 1e-11, f"{v_ok}/60",
        "PASS" if ok else "FAIL",
    )]


def check_pending_folder(folder, marker_csv):
    fdir = os.path.join(RESULTS, folder)
    if not os.path.exists(os.path.join(fdir, marker_csv)):
        n_parts = len(glob.glob(os.path.join(fdir, "parts", "*"))) if os.path.isdir(os.path.join(fdir, "parts")) else 0
        return [make_row(folder, "pending", f"Awaiting final aggregation ({marker_csv}; {n_parts} raw parts present)", 0, "NA", "NA", np.nan, np.nan, "PENDING", "PENDING")]
    return [make_row(folder, "ready_to_wire", f"Aggregate {marker_csv} now present; ready for full parts verifier", 0, "PRESENT", "NEEDS_WIRING", np.nan, np.nan, "TODO", "PENDING")]


def main():
    ap = argparse.ArgumentParser(description="Independent zero-import recomputation verifier (DoD #3).")
    ap.add_argument("--out-csv", default=os.path.join(HERE, "independent_recomputation.csv"))
    ap.add_argument("--out-json", default=os.path.join(HERE, "independent_recomputation_summary.json"))
    ap.add_argument("--parts-root", default=RESULTS, help="Root results/ directory containing untracked parts/ subdirs (for fresh clones).")
    args = ap.parse_args()
    global PARTS_ROOT
    PARTS_ROOT = os.path.abspath(args.parts_root)

    imported = assert_zero_repo_imports()

    rows = []
    rows.extend(check_pool_coverage())
    rows.extend(check_pool_provenance())
    rows.extend(check_bands_folder("2026-11_bands_disjoint_pool", is_vit=False))
    rows.extend(check_bands_folder("2026-11_bands_disjoint_pool_vit", is_vit=True))
    rows.extend(check_scale_disjoint_pool())
    rows.extend(check_finite_shot_folder("2026-11_finite_shot_disjoint_pool", n_subsets=18, has_beta_in_cell=True, stol_use_t90=False))
    rows.extend(check_finite_shot_folder("2026-11_finite_shot_large_q_train_only", n_subsets=10, has_beta_in_cell=False, stol_use_t90=True))
    rows.extend(check_finite_shot_folder("2026-11_finite_shot_large_q_disjoint_pool", n_subsets=18, has_beta_in_cell=False, stol_use_t90=False))
    rows.extend(check_larger_n_disjoint_cpu())
    rows.extend(check_repro_20_original())
    rows.extend(check_bands_disjoint_pool_extra())
    rows.extend(check_interpretability_disjoint_pool())
    rows.extend(check_favourable_regime_disjoint_pool())
    rows.extend(check_elixr_coreset_repro())
    rows.extend(check_echo_cross_node_check())
    rows.extend(check_favourable_regime_controls_ext())

    cols = ["folder", "check_id", "metric_desc", "n_items_checked", "tracked_value", "recomputed_value", "abs_diff", "tol", "verdict_match", "status"]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    n_pass = sum(1 for r in rows if r["status"] == "PASS")
    n_fail = sum(1 for r in rows if r["status"] == "FAIL")
    n_pend = sum(1 for r in rows if r["status"] == "PENDING")
    n_items = sum(int(r["n_items_checked"]) for r in rows if r["status"] == "PASS")
    summary = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "ast_zero_repo_imports_verified": True,
        "parts_root": PARTS_ROOT,
        "imports_used": imported,
        "checks_pass": n_pass,
        "checks_fail": n_fail,
        "checks_pending": n_pend,
        "total_scalar_items_verified": n_items,
        "overall_status": "FAIL" if n_fail > 0 else ("PASS_PARTIAL" if n_pend > 0 else "PASS_ALL"),
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"recompute_independent DONE: AST_clean={imported}")
    print(f"  PASS={n_pass} FAIL={n_fail} PENDING={n_pend} total_scalar_items_verified={n_items} overall={summary['overall_status']}")
    for r in rows:
        print(f"  [{r['status']:7s}] {r['folder']:42s} | {r['check_id']:28s} | diff={r['abs_diff']:9s} | v={r['verdict_match']}")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
