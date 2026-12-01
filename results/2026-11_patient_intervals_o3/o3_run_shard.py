#!/usr/bin/env python3
"""o3_run_shard.py: Post hoc patient-resampled bootstrap intervals from stored per-row scores (O3).

ZERO new model fits. Reads existing stored per-row .npz prediction archives under work/
in read-only mode, computes 5 side-by-side interval estimators (old_seed_t, old_seed_boot,
clu, primary two-level two, sensitivity nested_in_seed), verifies exact agreement against
stored reference intervals, and writes aggregate-only shard CSVs (strict PhysioNet DUA:
zero per-row IDs, labels, embeddings, predictions, or scores are ever printed or written).
"""
import argparse
import glob
import json
import math
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

R_BOOT = 2000

SHARD_TAGS = {
    0: "t07c_to",
    1: "t07d_to",
    2: "hybrid_b_c13",
    3: "hybrid_l56_t07b",
    4: "echo_10splits",
    5: "pool_s5_s6",
    6: "p4_bottleneck",
    7: "bands_tunedq",
    8: "bands_widegrid_ab",
    9: "bands_2rep_ins_find",
    10: "bands_pool_x8",
}


# ---------------------------------------------------------------------------
# Vectorized weighted metrics (exact match to bands_tuned_quantum & t07c/t07d)
# ---------------------------------------------------------------------------
def weighted_auc_matrix(y, s, W):
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    order = np.argsort(s, kind="stable")
    y_o = y[order]
    s_o = s[order]
    W_o = W[:, order]
    start = np.r_[0, np.flatnonzero(np.diff(s_o) != 0) + 1]
    Pg = np.add.reduceat(W_o * y_o, start, axis=1)
    Ng = np.add.reduceat(W_o * (~y_o), start, axis=1)
    below = np.cumsum(Ng, axis=1) - Ng
    num = (Pg * (below + 0.5 * Ng)).sum(axis=1)
    den = Pg.sum(axis=1) * Ng.sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.5)


def point_auc(y, s):
    return float(weighted_auc_matrix(y, s, np.ones((1, len(y)), dtype=np.float64))[0])


def weighted_f1_matrix(y, pred, W):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(pred, dtype=bool)
    W = np.asarray(W, dtype=np.float64)
    tp = y & p
    fp = (~y) & p
    fn = y & (~p)
    TP = W[:, tp].sum(axis=1, dtype=np.float64)
    FP = W[:, fp].sum(axis=1, dtype=np.float64)
    FN = W[:, fn].sum(axis=1, dtype=np.float64)
    den = 2.0 * TP + FP + FN
    return np.where(den > 0, 2.0 * TP / np.where(den > 0, den, 1.0), 0.0)


def point_f1(y, pred):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(pred, dtype=bool)
    tp = int((y & p).sum())
    fp = int(((~y) & p).sum())
    fn = int((y & (~p)).sum())
    den = 2 * tp + fp + fn
    return 0.0 if den == 0 else float(2 * tp / den)


def zero_class(lo, hi):
    if np.isnan(lo) or np.isnan(hi):
        return "NA"
    if lo > 0.0:
        return "above 0"
    if hi < 0.0:
        return "below 0"
    return "contains 0"


def seed_t_stats(pts):
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    m = float(pts.mean())
    if n < 2:
        return m, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    sd = float(pts.std(ddof=1))
    se = sd / math.sqrt(n)
    if se == 0.0:
        return m, sd, m, m, m, m, (1.0 if m == 0.0 else 0.0)
    t90 = float(stats.t.ppf(0.95, n - 1))
    t95 = float(stats.t.ppf(0.975, n - 1))
    p = float(2.0 * stats.t.sf(abs(m) / se, n - 1))
    return m, sd, m - t90 * se, m + t90 * se, m - t95 * se, m + t95 * se, p


def seed_boot_stats(pts, R=R_BOOT):
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.RandomState(0)
    idx = rng.randint(0, n, size=(R, n))
    bm = pts[idx].mean(axis=1)
    q025, q05, q95, q975 = np.percentile(bm, [2.5, 5.0, 95.0, 97.5])
    return float(q05), float(q95), float(q025), float(q975)


def pct_4(arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan, np.nan
    q025, q05, q95, q975 = np.percentile(arr, [2.5, 5.0, 95.0, 97.5])
    return float(q05), float(q95), float(q025), float(q975)


def safe_ratio(a_lo, a_hi, b_lo, b_hi):
    if any(np.isnan(x) for x in (a_lo, a_hi, b_lo, b_hi)):
        return np.nan
    wb = b_hi - b_lo
    if wb <= 1e-15:
        return np.nan
    return float((a_hi - a_lo) / wb)


def make_row(
    shard_id,
    experiment,
    group,
    variant,
    design,
    metric,
    native_level,
    seeds_set,
    model,
    cell_or_regime,
    contrast,
    n_seeds,
    n_subjects_union,
    n_test_rows_per_seed,
    pts,
    D_clu,
    D_ind,
    G,
    stored_interval_type,
    stored_lo,
    stored_hi,
    verdict_fn,
    job_id,
    node_name,
):
    m, sd, st_lo90, st_hi90, st_lo95, st_hi95, p_tt = seed_t_stats(pts)
    sb_lo90, sb_hi90, sb_lo95, sb_hi95 = seed_boot_stats(pts, R=D_clu.shape[1])

    clu_dist = D_clu.mean(axis=0)
    two_dist = D_clu[G, np.arange(D_clu.shape[1])[:, None]].mean(axis=1)
    clu_lo90, clu_hi90, clu_lo95, clu_hi95 = pct_4(clu_dist)
    two_lo90, two_hi90, two_lo95, two_hi95 = pct_4(two_dist)

    if D_ind is not None:
        nest_dist = D_ind[G, np.arange(D_ind.shape[1])[:, None]].mean(axis=1)
        nes_lo90, nes_hi90, nes_lo95, nes_hi95 = pct_4(nest_dist)
    else:
        nes_lo90, nes_hi90, nes_lo95, nes_hi95 = np.nan, np.nan, np.nan, np.nan

    if native_level == 95:
        st_lo, st_hi = st_lo95, st_hi95
        sb_lo, sb_hi = sb_lo95, sb_hi95
        c_lo, c_hi = clu_lo95, clu_hi95
        t_lo, t_hi = two_lo95, two_hi95
        n_lo, n_hi = nes_lo95, nes_hi95
    else:
        st_lo, st_hi = st_lo90, st_hi90
        sb_lo, sb_hi = sb_lo90, sb_hi90
        c_lo, c_hi = clu_lo90, clu_hi90
        t_lo, t_hi = two_lo90, two_hi90
        n_lo, n_hi = nes_lo90, nes_hi90

    # Compare against stored interval if supplied
    if stored_interval_type == "seed_t":
        ref_lo, ref_hi = st_lo, st_hi
    elif stored_interval_type == "clu":
        ref_lo, ref_hi = c_lo, c_hi
    elif stored_interval_type == "two":
        ref_lo, ref_hi = t_lo, t_hi
    elif stored_interval_type == "seed_boot":
        ref_lo, ref_hi = sb_lo, sb_hi
    else:
        ref_lo, ref_hi = np.nan, np.nan

    if not np.isnan(stored_lo) and not np.isnan(stored_hi) and not np.isnan(ref_lo):
        max_diff_stored = float(max(abs(ref_lo - stored_lo), abs(ref_hi - stored_hi)))
        use_stored_lo, use_stored_hi = float(stored_lo), float(stored_hi)
    else:
        max_diff_stored = np.nan
        use_stored_lo, use_stored_hi = ref_lo, ref_hi

    cls_st = zero_class(st_lo, st_hi)
    cls_stored = zero_class(use_stored_lo, use_stored_hi)
    cls_clu = zero_class(c_lo, c_hi)
    cls_two = zero_class(t_lo, t_hi)
    cls_nes = zero_class(n_lo, n_hi)

    v_st = verdict_fn(m, st_lo, st_hi)
    v_stored = verdict_fn(m, use_stored_lo, use_stored_hi)
    v_clu = verdict_fn(m, c_lo, c_hi)
    v_two = verdict_fn(m, t_lo, t_hi)
    v_nes = verdict_fn(m, n_lo, n_hi) if not np.isnan(n_lo) else "NA"

    sc_seed = "SAME" if (cls_st == cls_two and v_st == v_two) else "CHANGED"
    sc_stored = "SAME" if (cls_stored == cls_two and v_stored == v_two) else "CHANGED"

    return {
        "shard_id": int(shard_id),
        "shard_tag": SHARD_TAGS[shard_id],
        "experiment": experiment,
        "group": group,
        "variant": variant,
        "design": design,
        "metric": metric,
        "native_level": int(native_level),
        "seeds_set": seeds_set,
        "model": model,
        "cell_or_regime": cell_or_regime,
        "contrast": contrast,
        "n_seeds": int(n_seeds),
        "n_subjects_union": int(n_subjects_union),
        "n_test_rows_per_seed": float(n_test_rows_per_seed),
        "mean_diff": m,
        "sd_over_seeds": sd,
        "seed_t_lo90": st_lo90,
        "seed_t_hi90": st_hi90,
        "seed_t_lo95": st_lo95,
        "seed_t_hi95": st_hi95,
        "p_ttest": p_tt,
        "seed_boot_lo90": sb_lo90,
        "seed_boot_hi90": sb_hi90,
        "seed_boot_lo95": sb_lo95,
        "seed_boot_hi95": sb_hi95,
        "clu_lo90": clu_lo90,
        "clu_hi90": clu_hi90,
        "clu_lo95": clu_lo95,
        "clu_hi95": clu_hi95,
        "two_lo90": two_lo90,
        "two_hi90": two_hi90,
        "two_lo95": two_lo95,
        "two_hi95": two_hi95,
        "nested_lo90": nes_lo90,
        "nested_hi90": nes_hi90,
        "nested_lo95": nes_lo95,
        "nested_hi95": nes_hi95,
        "stored_interval_type": stored_interval_type,
        "stored_lo": stored_lo,
        "stored_hi": stored_hi,
        "max_abs_diff_vs_stored": max_diff_stored,
        "width_ratio_two_over_seed_t": safe_ratio(t_lo, t_hi, st_lo, st_hi),
        "width_ratio_two_over_seed_boot": safe_ratio(t_lo, t_hi, sb_lo, sb_hi),
        "width_ratio_clu_over_seed_t": safe_ratio(c_lo, c_hi, st_lo, st_hi),
        "width_ratio_two_over_nested": safe_ratio(t_lo, t_hi, n_lo, n_hi),
        "class_seed_t": cls_st,
        "class_stored": cls_stored,
        "class_clu": cls_clu,
        "class_two": cls_two,
        "class_nested": cls_nes,
        "verdict_seed_t": v_st,
        "verdict_stored": v_stored,
        "verdict_clu": v_clu,
        "verdict_two": v_two,
        "verdict_nested": v_nes,
        "same_or_changed_seed_vs_two": sc_seed,
        "same_or_changed_stored_vs_two": sc_stored,
        "slurm_job_id": str(job_id),
        "slurm_node": str(node_name),
    }


def nested_ind_weights(subj_arr, seed_idx, R=R_BOOT):
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    p = len(uniq)
    rng = np.random.RandomState(1000 + int(seed_idx))
    C_s = rng.multinomial(p, np.ones(p) / p, size=R).astype(np.float64)
    return C_s[:, inv]


# ---------------------------------------------------------------------------
# Shard 0: trained_circuit_t07c_train_only (TO) + trained_circuit_t07c (T)
# ---------------------------------------------------------------------------
def run_shard_0(repo, work, job_id, node):
    rows = []
    configs = [
        ("trained_circuit_t07c_train_only", "TO", os.path.join(work, "t07c_to_private/scores"),
         os.path.join(repo, "results/2026-11_trained_circuit_t07c_train_only")),
        ("trained_circuit_t07c", "T", os.path.join(work, "qml_t07c_private/scores"),
         os.path.join(repo, "results/2026-11_trained_circuit_t07c")),
    ]
    for exp_name, var, sc_dir, res_dir in configs:
        sel = json.load(open(os.path.join(res_dir, "selection.json"), encoding="utf-8"))
        passed = {k: [q for q in [4, 8, 12, 64] if sel["cells"][f"{k}_q{q}"]["status"] == "passed"] for k in ["fid", "pqk"]}
        cells_df = pd.read_csv(os.path.join(res_dir, "t07c_cells.csv"))
        clu_df = pd.read_csv(os.path.join(res_dir, "t07c_clustered.csv"))
        for kernel in ["fid", "pqk"]:
            for q in passed[kernel]:
                for model in ["medsiglip-448-v2", "rad-dino"]:
                    files = []
                    for s in range(10):
                        fp = os.path.join(sc_dir, f"{model}_q{q}_s{s}.npz")
                        if os.path.exists(fp):
                            files.append((s, dict(np.load(fp, allow_pickle=False))))
                    assert len(files) == 10, f"{exp_name} {model} q{q}: {len(files)}"
                    subj = sorted({x for _, d in files for x in d["subject"].tolist()})
                    idx = {x: i for i, x in enumerate(subj)}
                    rng = np.random.RandomState(0)
                    C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
                    G = rng.randint(0, len(files), size=(R_BOOT, len(files)))
                    ka, kb = f"dec_{kernel}T", f"dec_{kernel}U"
                    D_clu, D_ind, pts, nrows = [], [], [], []
                    for s, d in files:
                        W = C[:, np.array([idx[x] for x in d["subject"].tolist()])]
                        Wi = nested_ind_weights(d["subject"], s, R_BOOT)
                        D_clu.append(weighted_auc_matrix(d["y"], d[ka], W) - weighted_auc_matrix(d["y"], d[kb], W))
                        D_ind.append(weighted_auc_matrix(d["y"], d[ka], Wi) - weighted_auc_matrix(d["y"], d[kb], Wi))
                        pts.append(point_auc(d["y"], d[ka]) - point_auc(d["y"], d[kb]))
                        nrows.append(len(d["y"]))
                    D_clu = np.asarray(D_clu)
                    D_ind = np.asarray(D_ind)
                    cname = f"{kernel}T minus {kernel}U"
                    c_ref = clu_df[(clu_df.kernel == kernel) & (clu_df.model == model) & (clu_df.cell == f"q{q}")]
                    t_ref = cells_df[(cells_df.contrast == cname) & (cells_df.model == model) & (cells_df.cell == f"q{q}")]
                    # Verify exact match to stored clustered 90/95 AND stored seed_t 95
                    if len(c_ref):
                        cr = c_ref.iloc[0]
                        clu_m = D_clu.mean(axis=0)
                        assert abs(float(np.percentile(clu_m, 5)) - float(cr.lo90)) <= 1e-12
                        assert abs(float(np.percentile(clu_m, 95)) - float(cr.hi90)) <= 1e-12
                        if "lo95" in cr.index:
                            assert abs(float(np.percentile(clu_m, 2.5)) - float(cr.lo95)) <= 1e-12
                            assert abs(float(np.percentile(clu_m, 97.5)) - float(cr.hi95)) <= 1e-12
                    st_lo95 = float(t_ref.iloc[0].lo) if len(t_ref) else np.nan
                    st_hi95 = float(t_ref.iloc[0].hi) if len(t_ref) else np.nan
                    p_holm_ref = float(t_ref.iloc[0].p_holm) if len(t_ref) else 1.0
                    # Primary 95% row (matching t07c_cells.csv seed_t) + 90% row (matching t07c_clustered.csv)
                    for lvl, stype, slo, shi in [
                        (95, "seed_t", st_lo95, st_hi95),
                        (90, "clu", float(c_ref.iloc[0].lo90) if len(c_ref) else np.nan, float(c_ref.iloc[0].hi90) if len(c_ref) else np.nan),
                    ]:
                        def vfn(m, lo, hi, lvl=lvl, ph=p_holm_ref):
                            if lvl == 95:
                                return "ahead" if (m >= 0.002 and lo > 0.0 and ph < 0.05) else zero_class(lo, hi)
                            return zero_class(lo, hi)
                        rows.append(make_row(
                            0, exp_name, "I_seed_only" if lvl == 95 else "I_clu_only", var, "s20", "auc", lvl,
                            "s0_9", model, f"q{q}", cname, len(files), len(subj), float(np.mean(nrows)),
                            pts, D_clu, D_ind, G, stype, slo, shi, vfn, job_id, node
                        ))
    return rows


# ---------------------------------------------------------------------------
# Shard 1: trained_circuit_t07d_train_only (TO) + trained_circuit_t07d (T)
# ---------------------------------------------------------------------------
def run_shard_1(repo, work, job_id, node):
    rows = []
    configs = [
        ("trained_circuit_t07d_train_only", "TO", os.path.join(work, "t07d_to_private/scores"),
         os.path.join(repo, "results/2026-11_trained_circuit_t07d_train_only")),
        ("trained_circuit_t07d", "T", os.path.join(work, "qml_t07d_private/scores"),
         os.path.join(repo, "results/2026-11_trained_circuit_t07d")),
    ]
    stageA_pairs = [
        ("fid", "fidT200w", "fidUw", True),
        ("fid", "fidT200w", "fidT200n", False),
        ("fid", "fidUw", "fidUn", False),
        ("fid", "fidT200n", "fidUn", False),
        ("pqk", "pqkT200w", "pqkUw", True),
        ("pqk", "pqkT200w", "pqkT200n", False),
        ("pqk", "pqkUw", "pqkUn", False),
        ("pqk", "pqkT200n", "pqkUn", False),
    ]
    stageB_pairs = [
        ("fid", "fidT800w", "fidUw", True),
        ("fid", "fidT800w", "fidT200w", False),
        ("pqk", "pqkT800w", "pqkUw", True),
        ("pqk", "pqkT800w", "pqkT200w", False),
    ]
    for exp_name, var, sc_dir, res_dir in configs:
        a_cells = pd.read_csv(os.path.join(res_dir, "t07d_A_cells.csv"))
        a_clu = pd.read_csv(os.path.join(res_dir, "t07d_A_clustered.csv"))
        b_cells = pd.read_csv(os.path.join(res_dir, "t07d_B_cells.csv"))
        b_clu = pd.read_csv(os.path.join(res_dir, "t07d_B_clustered.csv"))

        # Stage A (10 seeds: 0..9, 80 files total)
        for model in ["medsiglip-448-v2", "rad-dino"]:
            for q in [4, 8, 12, 64]:
                files = [(s, dict(np.load(os.path.join(sc_dir, f"A_{model}_q{q}_s{s}.npz"), allow_pickle=False))) for s in range(10)]
                subj = sorted({x for _, d in files for x in d["subject"].tolist()})
                idx = {x: i for i, x in enumerate(subj)}
                rng = np.random.RandomState(0)
                C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
                G = rng.randint(0, len(files), size=(R_BOOT, len(files)))
                W_list = [C[:, np.array([idx[x] for x in d["subject"].tolist()])] for _, d in files]
                Wi_list = [nested_ind_weights(d["subject"], s, R_BOOT) for s, d in files]
                nrows = float(np.mean([len(d["y"]) for _, d in files]))
                # Cache weighted AUCs per arm
                w_cache, wi_cache, pt_cache = {}, {}, {}
                for arm in ["fidT200w", "fidT200n", "fidUw", "fidUn", "pqkT200w", "pqkT200n", "pqkUw", "pqkUn"]:
                    w_cache[arm] = np.asarray([weighted_auc_matrix(d["y"], d["dec_" + arm], W_list[j]) for j, (_, d) in enumerate(files)])
                    wi_cache[arm] = np.asarray([weighted_auc_matrix(d["y"], d["dec_" + arm], Wi_list[j]) for j, (_, d) in enumerate(files)])
                    pt_cache[arm] = np.asarray([point_auc(d["y"], d["dec_" + arm]) for _, d in files])
                for kernel, a, b, has_clu in stageA_pairs:
                    cname = f"{a} minus {b}"
                    D_clu = w_cache[a] - w_cache[b]
                    D_ind = wi_cache[a] - wi_cache[b]
                    pts = pt_cache[a] - pt_cache[b]
                    t_ref = a_cells[(a_cells.contrast == cname) & (a_cells.model == model) & (a_cells.cell == f"q{q}")]
                    st_lo95 = float(t_ref.iloc[0].lo) if len(t_ref) else np.nan
                    st_hi95 = float(t_ref.iloc[0].hi) if len(t_ref) else np.nan
                    p_h16 = float(t_ref.iloc[0].p_holm16) if (len(t_ref) and "p_holm16" in t_ref.columns) else (float(t_ref.iloc[0].p_holm) if len(t_ref) else 1.0)
                    def vfn95(m, lo, hi, ph=p_h16):
                        return "ahead" if (m >= 0.002 and lo > 0.0 and ph < 0.05) else zero_class(lo, hi)
                    rows.append(make_row(
                        1, f"{exp_name}_stageA", "I_seed_only", var, "s20", "auc", 95,
                        "s0_9", model, f"q{q}", cname, 10, len(subj), nrows,
                        pts, D_clu, D_ind, G, "seed_t", st_lo95, st_hi95, vfn95, job_id, node
                    ))
                    if has_clu:
                        c_ref = a_clu[(a_clu.kernel == kernel) & (a_clu.model == model) & (a_clu.cell == f"q{q}")]
                        if len(c_ref):
                            cr = c_ref.iloc[0]
                            clu_m = D_clu.mean(axis=0)
                            assert abs(float(np.percentile(clu_m, 5)) - float(cr.lo90)) <= 1e-12
                            assert abs(float(np.percentile(clu_m, 95)) - float(cr.hi90)) <= 1e-12
                            rows.append(make_row(
                                1, f"{exp_name}_stageA", "I_clu_only", var, "s20", "auc", 90,
                                "s0_9", model, f"q{q}", cname, 10, len(subj), nrows,
                                pts, D_clu, D_ind, G, "clu", float(cr.lo90), float(cr.hi90),
                                lambda m, lo, hi: zero_class(lo, hi), job_id, node
                            ))

        # Stage B (10 seeds 0..9; B_*_{fid,pqk}.npz paired with A_*.npz)
        for model in ["medsiglip-448-v2", "rad-dino"]:
            for q in [4, 8, 12, 64]:
                files_a = [(s, dict(np.load(os.path.join(sc_dir, f"A_{model}_q{q}_s{s}.npz"), allow_pickle=False))) for s in range(10)]
                subj = sorted({x for _, d in files_a for x in d["subject"].tolist()})
                idx = {x: i for i, x in enumerate(subj)}
                rng = np.random.RandomState(0)
                C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
                G = rng.randint(0, 10, size=(R_BOOT, 10))
                W_list = [C[:, np.array([idx[x] for x in d["subject"].tolist()])] for _, d in files_a]
                Wi_list = [nested_ind_weights(d["subject"], s, R_BOOT) for s, d in files_a]
                nrows = float(np.mean([len(d["y"]) for _, d in files_a]))
                for kernel in ["fid", "pqk"]:
                    files_b = [(s, dict(np.load(os.path.join(sc_dir, f"B_{model}_q{q}_s{s}_{kernel}.npz"), allow_pickle=False))) for s in range(10)]
                    for (_, da), (_, db) in zip(files_a, files_b):
                        assert np.array_equal(da["subject"], db["subject"]) and np.array_equal(da["y"], db["y"])
                    a_name = f"{kernel}T800w"
                    wa = np.asarray([weighted_auc_matrix(db["y"], db["dec_" + a_name], W_list[j]) for j, (_, db) in enumerate(files_b)])
                    wia = np.asarray([weighted_auc_matrix(db["y"], db["dec_" + a_name], Wi_list[j]) for j, (_, db) in enumerate(files_b)])
                    pta = np.asarray([point_auc(db["y"], db["dec_" + a_name]) for _, db in files_b])
                    for _, _, b_name, has_clu in [p for p in stageB_pairs if p[0] == kernel]:
                        cname = f"{a_name} minus {b_name}"
                        wb = np.asarray([weighted_auc_matrix(da["y"], da["dec_" + b_name], W_list[j]) for j, (_, da) in enumerate(files_a)])
                        wib = np.asarray([weighted_auc_matrix(da["y"], da["dec_" + b_name], Wi_list[j]) for j, (_, da) in enumerate(files_a)])
                        ptb = np.asarray([point_auc(da["y"], da["dec_" + b_name]) for _, da in files_a])
                        D_clu, D_ind, pts = wa - wb, wia - wib, pta - ptb
                        t_ref = b_cells[(b_cells.contrast == cname) & (b_cells.model == model) & (b_cells.cell == f"q{q}")]
                        st_lo95 = float(t_ref.iloc[0].lo) if len(t_ref) else np.nan
                        st_hi95 = float(t_ref.iloc[0].hi) if len(t_ref) else np.nan
                        p_h16 = float(t_ref.iloc[0].p_holm16) if (len(t_ref) and "p_holm16" in t_ref.columns) else (float(t_ref.iloc[0].p_holm) if len(t_ref) else 1.0)
                        def vfn95(m, lo, hi, ph=p_h16):
                            return "ahead" if (m >= 0.002 and lo > 0.0 and ph < 0.05) else zero_class(lo, hi)
                        rows.append(make_row(
                            1, f"{exp_name}_stageB", "I_seed_only", var, "s20", "auc", 95,
                            "s0_9", model, f"q{q}", cname, 10, len(subj), nrows,
                            pts, D_clu, D_ind, G, "seed_t", st_lo95, st_hi95, vfn95, job_id, node
                        ))
                        if has_clu:
                            c_ref = b_clu[(b_clu.kernel == kernel) & (b_clu.model == model) & (b_clu.cell == f"q{q}")]
                            if len(c_ref):
                                cr = c_ref.iloc[0]
                                clu_m = D_clu.mean(axis=0)
                                assert abs(float(np.percentile(clu_m, 5)) - float(cr.lo90)) <= 1e-12
                                assert abs(float(np.percentile(clu_m, 95)) - float(cr.hi90)) <= 1e-12
                                rows.append(make_row(
                                    1, f"{exp_name}_stageB", "I_clu_only", var, "s20", "auc", 90,
                                    "s0_9", model, f"q{q}", cname, 10, len(subj), nrows,
                                    pts, D_clu, D_ind, G, "clu", float(cr.lo90), float(cr.hi90),
                                    lambda m, lo, hi: zero_class(lo, hi), job_id, node
                                ))
    return rows


# ---------------------------------------------------------------------------
# Shard 2: method_hybrid_kernels_pqk Exp B / C13 (r4_scores, 24 regime + 72 per-q)
# ---------------------------------------------------------------------------
def run_shard_2(repo, work, job_id, node):
    rows = []
    sc_dir = os.path.join(work, "data_private/r4_scores")
    c13_ref = pd.read_csv(os.path.join(repo, "results/2026-11_method_hybrid_kernels_pqk/c13_intervals.csv"))
    contrasts = [
        ("HB_cv_select", "C7t_cv_select"),
        ("HB_alignf", "C7t_alignf"),
        ("HB_cka_select", "C7t_cka_select"),
        ("pqk_cv", "rbf_cv"),
        ("fid_cv", "rbf_cv"),
        ("HB_alignf", "rbf_cv"),
    ]
    qs_all = [4, 8, 12, 64, 128, 256]
    regimes = [("small(4,8,12)", [4, 8, 12]), ("large(64,128,256)", [64, 128, 256])]
    arms = sorted({x for pair in contrasts for x in pair})

    rng_c = np.random.RandomState(0)
    for model in ["medsiglip-448-v2", "rad-dino"]:
        store = {}
        for q in qs_all:
            for s in range(20):
                z = np.load(os.path.join(sc_dir, f"{model}_q{q}_s{s}.npz"), allow_pickle=True)
                store[(q, s)] = {"y": z["y"], "subject": z["subject"], **{f"dec_{a}": z[f"dec_{a}"] for a in arms}}
                z.close()
        # Exact C13 subject union: all subjects across all seeds & q of this encoder
        subj = sorted({x for d in store.values() for x in d["subject"].tolist()})
        idx = {x: i for i, x in enumerate(subj)}
        C = rng_c.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
        G = np.random.RandomState(0).randint(0, 20, size=(R_BOOT, 20))

        # Precompute weighted AUCs per (q, s, arm)
        W_by_s = {}
        Wi_by_s = {}
        for s in range(20):
            sub_s = store[(4, s)]["subject"]
            W_by_s[s] = C[:, np.array([idx[x] for x in sub_s.tolist()])]
            Wi_by_s[s] = nested_ind_weights(sub_s, s, R_BOOT)

        w_auc, wi_auc, pt_auc = {}, {}, {}
        for q in qs_all:
            for s in range(20):
                d = store[(q, s)]
                assert np.array_equal(d["subject"], store[(4, s)]["subject"])
                for a in arms:
                    w_auc[(q, s, a)] = weighted_auc_matrix(d["y"], d["dec_" + a], W_by_s[s])
                    wi_auc[(q, s, a)] = weighted_auc_matrix(d["y"], d["dec_" + a], Wi_by_s[s])
                    pt_auc[(q, s, a)] = point_auc(d["y"], d["dec_" + a])
        nrows = float(np.mean([len(store[(4, s)]["y"]) for s in range(20)]))

        # 24 regime-pooled rows (matching C13)
        for rname, rqs in regimes:
            for a, b in contrasts:
                cname = f"{a} minus {b}"
                D_clu = np.asarray([np.mean([w_auc[(q, s, a)] - w_auc[(q, s, b)] for q in rqs], axis=0) for s in range(20)])
                D_ind = np.asarray([np.mean([wi_auc[(q, s, a)] - wi_auc[(q, s, b)] for q in rqs], axis=0) for s in range(20)])
                pts = np.asarray([np.mean([pt_auc[(q, s, a)] - pt_auc[(q, s, b)] for q in rqs]) for s in range(20)])
                ref = c13_ref[(c13_ref.model == model) & (c13_ref.regime == rname) & (c13_ref.contrast == cname)]
                assert len(ref) == 1
                rr = ref.iloc[0]
                clu_m = D_clu.mean(axis=0)
                assert abs(float(np.percentile(clu_m, 2.5)) - float(rr.clus_lo95)) <= 5e-4, f"c13 lo95 diff {abs(float(np.percentile(clu_m, 2.5)) - float(rr.clus_lo95))}"
                assert abs(float(np.percentile(clu_m, 97.5)) - float(rr.clus_hi95)) <= 5e-4, f"c13 hi95 diff {abs(float(np.percentile(clu_m, 97.5)) - float(rr.clus_hi95))}" 
                rows.append(make_row(
                    2, "hybrid_kernels_pqk_expB_regime", "I_seed_only", "T", "s20", "auc", 95,
                    "s0_19", model, rname, cname, 20, len(subj), nrows,
                    pts, D_clu, D_ind, G, "clu", float(rr.clus_lo95), float(rr.clus_hi95),
                    lambda m, lo, hi: "ahead_002" if (m >= 0.002 and lo > 0.0) else zero_class(lo, hi),
                    job_id, node
                ))
        # 72 per-q cell rows (never previously patient-bootstrapped!)
        for q in qs_all:
            for a, b in contrasts:
                cname = f"{a} minus {b}"
                D_clu = np.asarray([w_auc[(q, s, a)] - w_auc[(q, s, b)] for s in range(20)])
                D_ind = np.asarray([wi_auc[(q, s, a)] - wi_auc[(q, s, b)] for s in range(20)])
                pts = np.asarray([pt_auc[(q, s, a)] - pt_auc[(q, s, b)] for s in range(20)])
                rows.append(make_row(
                    2, "hybrid_kernels_pqk_expB_per_q", "I_seed_only", "T", "s20", "auc", 95,
                    "s0_19", model, f"q{q}", cname, 20, len(subj), nrows,
                    pts, D_clu, D_ind, G, "seed_t", np.nan, np.nan,
                    lambda m, lo, hi: "ahead_002" if (m >= 0.002 and lo > 0.0) else zero_class(lo, hi),
                    job_id, node
                ))
    return rows


# ---------------------------------------------------------------------------
# Shard 3: hybrid L56b, L56c, and T07b (clu-only stored -> upgraded to two)
# ---------------------------------------------------------------------------
def run_shard_3(repo, work, job_id, node):
    rows = []
    # L56b (fair, null) and L56c (rand, pca)
    l56_specs = [
        ("hybrid_l56b", os.path.join(work, "data_private/l56b_scores"),
         pd.read_csv(os.path.join(repo, "results/2026-11_method_hybrid_kernels_pqk/l56b_cells.csv"), keep_default_na=False),
         ["fair", "null"]),
        ("hybrid_l56c", os.path.join(work, "data_private/l56c_scores"),
         pd.read_csv(os.path.join(repo, "results/2026-11_method_hybrid_kernels_pqk/l56c_cells.csv"), keep_default_na=False),
         ["rand", "pca"]),
    ]
    l56_contrasts = [("pqk_cv", "rbf_cv"), ("fid_cv", "rbf_cv"), ("HB_alignf", "C7t_alignf")]
    l56_regimes = [("small(4,8,12)", [4, 8, 12]), ("q64", [64]), ("q128", [128])]
    l56_arms = ["pqk_cv", "fid_cv", "rbf_cv", "HB_alignf", "C7t_alignf"]

    for exp_name, sc_dir, ref_df, arm_tags in l56_specs:
        for arm_tag in arm_tags:
            rng_c = np.random.RandomState(0)
            for model in ["medsiglip-448-v2", "rad-dino"]:
                store = {}
                for q in [4, 8, 12, 64, 128]:
                    for s in range(20):
                        fp = os.path.join(sc_dir, f"{arm_tag}_{model}_q{q}_s{s}.npz")
                        z = np.load(fp, allow_pickle=False)
                        store[(q, s)] = {k: z[k] for k in z.files}
                        z.close()
                subj = sorted({x for d in store.values() for x in d["subject"].tolist()})
                idx = {x: i for i, x in enumerate(subj)}
                C = rng_c.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
                G = np.random.RandomState(0).randint(0, 20, size=(R_BOOT, 20))
                W_s = {s: C[:, np.array([idx[x] for x in store[(4, s)]["subject"].tolist()])] for s in range(20)}
                Wi_s = {s: nested_ind_weights(store[(4, s)]["subject"], s, R_BOOT) for s in range(20)}
                w_auc, wi_auc, pt_auc = {}, {}, {}
                for q in [4, 8, 12, 64, 128]:
                    for s in range(20):
                        d = store[(q, s)]
                        for a in l56_arms:
                            w_auc[(q, s, a)] = weighted_auc_matrix(d["y"], d["dec_" + a], W_s[s])
                            wi_auc[(q, s, a)] = weighted_auc_matrix(d["y"], d["dec_" + a], Wi_s[s])
                            pt_auc[(q, s, a)] = point_auc(d["y"], d["dec_" + a])
                nrows = float(np.mean([len(store[(4, s)]["y"]) for s in range(20)]))
                for rname, rqs in l56_regimes:
                    for a, b in l56_contrasts:
                        cname = f"{a} minus {b}"
                        D_clu = np.asarray([np.mean([w_auc[(q, s, a)] - w_auc[(q, s, b)] for q in rqs], axis=0) for s in range(20)])
                        D_ind = np.asarray([np.mean([wi_auc[(q, s, a)] - wi_auc[(q, s, b)] for q in rqs], axis=0) for s in range(20)])
                        pts = np.asarray([np.mean([pt_auc[(q, s, a)] - pt_auc[(q, s, b)] for q in rqs]) for s in range(20)])
                        rr = ref_df[(ref_df.arm == arm_tag) & (ref_df.model == model) & (ref_df.regime == rname) & (ref_df.contrast == cname)]
                        assert len(rr) == 1
                        slo, shi = float(rr.iloc[0].lo90), float(rr.iloc[0].hi90)
                        clu_m = D_clu.mean(axis=0)
                        assert abs(float(np.percentile(clu_m, 5)) - slo) <= 5e-4, f"l56 lo90 diff {abs(float(np.percentile(clu_m, 5)) - slo)}"
                        assert abs(float(np.percentile(clu_m, 95)) - shi) <= 5e-4, f"l56 hi90 diff {abs(float(np.percentile(clu_m, 95)) - shi)}" 
                        rows.append(make_row(
                            3, f"{exp_name}_{arm_tag}", "I_clu_only", "T", "s20", "auc", 90,
                            "s0_19", model, rname, cname, 20, len(subj), nrows,
                            pts, D_clu, D_ind, G, "clu", slo, shi,
                            lambda m, lo, hi: zero_class(lo, hi), job_id, node
                        ))

    # T07b (5 seeds, q64 and small(4,8,12))
    t07b_dir = os.path.join(work, "data_private/r4_t07b")
    t07b_ref = pd.read_csv(os.path.join(repo, "results/2026-11_method_hybrid_kernels_pqk/t07b_cells.csv"))
    for grp_name, qs in [("q64", [64]), ("q4_8_12", [4, 8, 12])]:
        for model in ["medsiglip-448-v2", "rad-dino"]:
            store = {}
            for q in qs:
                for s in range(5):
                    z = np.load(os.path.join(t07b_dir, f"{model}_q{q}_s{s}.npz"), allow_pickle=False)
                    store[(q, s)] = {k: z[k] for k in z.files}
                    z.close()
            subj = sorted({x for d in store.values() for x in d["subject"].tolist()})
            idx = {x: i for i, x in enumerate(subj)}
            rng = np.random.RandomState(0)
            C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
            G = rng.randint(0, 5, size=(R_BOOT, 5))
            W_s = {s: C[:, np.array([idx[x] for x in store[(qs[0], s)]["subject"].tolist()])] for s in range(5)}
            Wi_s = {s: nested_ind_weights(store[(qs[0], s)]["subject"], s, R_BOOT) for s in range(5)}
            nrows = float(np.mean([len(store[(qs[0], s)]["y"]) for s in range(5)]))
            for kernel, a, b in [("fidelity", "fidT", "fidU"), ("projected", "pqkT", "pqkU")]:
                D_clu = np.asarray([
                    np.mean([weighted_auc_matrix(store[(q, s)]["y"], store[(q, s)]["dec_" + a], W_s[s]) -
                             weighted_auc_matrix(store[(q, s)]["y"], store[(q, s)]["dec_" + b], W_s[s]) for q in qs], axis=0)
                    for s in range(5)
                ])
                D_ind = np.asarray([
                    np.mean([weighted_auc_matrix(store[(q, s)]["y"], store[(q, s)]["dec_" + a], Wi_s[s]) -
                             weighted_auc_matrix(store[(q, s)]["y"], store[(q, s)]["dec_" + b], Wi_s[s]) for q in qs], axis=0)
                    for s in range(5)
                ])
                pts = np.asarray([
                    np.mean([point_auc(store[(q, s)]["y"], store[(q, s)]["dec_" + a]) -
                             point_auc(store[(q, s)]["y"], store[(q, s)]["dec_" + b]) for q in qs])
                    for s in range(5)
                ])
                rr = t07b_ref[(t07b_ref.group == grp_name) & (t07b_ref.kernel == kernel) & (t07b_ref.model == model)]
                assert len(rr) == 1
                slo, shi = float(rr.iloc[0].lo90), float(rr.iloc[0].hi90)
                clu_m = D_clu.mean(axis=0)
                assert abs(float(np.percentile(clu_m, 5)) - slo) <= 5e-4, f"t07b lo90 diff {abs(float(np.percentile(clu_m, 5)) - slo)}"
                assert abs(float(np.percentile(clu_m, 95)) - shi) <= 5e-4, f"t07b hi90 diff {abs(float(np.percentile(clu_m, 95)) - shi)}" 
                rows.append(make_row(
                    3, "hybrid_t07b", "I_clu_only", "T", "s20", "auc", 90,
                    "s0_4", model, grp_name, f"{a} minus {b}", 5, len(subj), nrows,
                    pts, D_clu, D_ind, G, "clu", slo, shi,
                    lambda m, lo, hi: "better" if (m > 0.002 and lo > 0.0) else "no effect",
                    job_id, node
                ))
    return rows


# ---------------------------------------------------------------------------
# Shard 4: echo_new_splits (10 patient-level splits across 4,212-patient cohort)
# ---------------------------------------------------------------------------
def echo_split_local(subject, y, seed):
    pats, first = np.unique(subject, return_index=True)
    py = y[first]
    rs = np.random.RandomState(seed)
    te_p = []
    for c in (0, 1):
        pc = pats[py == c]
        te_p += list(rs.choice(pc, int(round(0.2 * len(pc))), replace=False))
    te = np.where(np.isin(subject, te_p))[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    return tr, te


def run_shard_4(repo, work, job_id, node):
    rows = []
    splits = list(range(2027, 2037))
    echo_dir = os.path.join(work, "s7_scale")
    ens_dir = os.path.join(work, "qsec_runs/echo_new_splits")
    rc = pd.read_csv(os.path.join(repo, "results/2026-11_echo_new_splits/reading_cells.csv"))
    EQ = 0.005

    def eq_vfn(m, lo, hi):
        if abs(m) < EQ and lo > -EQ and hi < EQ:
            return "equivalent"
        if lo > 0.0:
            return "quantum higher"
        if hi < 0.0:
            return "quantum lower"
        return "not shown"

    for enc in ["vjepa2-vitl", "vjepa2.1-vitl-mimic-pt-100"]:
        P = np.load(os.path.join(echo_dir, f"echo_{enc}.npz"), allow_pickle=False)
        subj_all = P["subject"]
        for lab in ["ins", "gender"]:
            y_all = P[lab]
            split_te = {}
            union_sub = set()
            for sp in splits:
                _, te = echo_split_local(subj_all, y_all, seed=sp)
                split_te[sp] = (y_all[te], subj_all[te])
                union_sub.update(subj_all[te].tolist())
            subj = sorted(union_sub)
            idx = {x: i for i, x in enumerate(subj)}
            rng = np.random.RandomState(0)
            C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
            G = rng.randint(0, len(splits), size=(R_BOOT, len(splits)))
            W_sp = {sp: C[:, np.array([idx[x] for x in split_te[sp][1].tolist()])] for sp in splits}
            Wi_sp = {sp: nested_ind_weights(split_te[sp][1], j, R_BOOT) for j, sp in enumerate(splits)}
            nrows = float(np.mean([len(split_te[sp][0]) for sp in splits]))

            for d_tag in ["full", "128"]:
                for b_arm, cname in [("rbf_tuned", "quantum_tuned minus rbf_tuned"), ("logreg_d_tuned", "quantum_tuned minus logreg_d_tuned")]:
                    D_clu, D_ind, pts = [], [], []
                    for sp in splits:
                        sc = np.load(os.path.join(ens_dir, f"split_{sp}/scores/echo_{lab}_{enc}_{d_tag}_full_0.npz"), allow_pickle=False)
                        yt = split_te[sp][0]
                        D_clu.append(weighted_auc_matrix(yt, sc["quantum_tuned"], W_sp[sp]) - weighted_auc_matrix(yt, sc[b_arm], W_sp[sp]))
                        D_ind.append(weighted_auc_matrix(yt, sc["quantum_tuned"], Wi_sp[sp]) - weighted_auc_matrix(yt, sc[b_arm], Wi_sp[sp]))
                        pts.append(point_auc(yt, sc["quantum_tuned"]) - point_auc(yt, sc[b_arm]))
                        sc.close()
                    D_clu = np.asarray(D_clu)
                    D_ind = np.asarray(D_ind)
                    # Cross-check mean against reading_cells.csv when d_tag == full and b_arm == rbf_tuned
                    if d_tag == "full" and b_arm == "rbf_tuned":
                        rr = rc[(rc.label == lab) & (rc.encoder == enc)].iloc[0]
                        assert abs(float(np.mean(pts)) - float(rr.gap_mean)) <= 1e-12
                    rows.append(make_row(
                        4, "echo_new_splits_10split_pooled", "I_seed_only", "TO", "echo_10splits", "auc", 90,
                        "splits_2027_2036", f"{enc}:{lab}", f"d={d_tag}" + (" (d_star)" if d_tag == "full" else ""),
                        cname, len(splits), len(subj), nrows,
                        pts, D_clu, D_ind, G, "seed_t", np.nan, np.nan, eq_vfn, job_id, node
                    ))
        P.close()
    return rows


# ---------------------------------------------------------------------------
# Shard 5: pool_s5_s6 (S5 multi-draw learning curves + low-N + coreset9, and S6)
# ---------------------------------------------------------------------------
def run_shard_5(repo, work, job_id, node):
    rows = []
    s5_dir = os.path.join(work, "s5_scale")
    sp = np.load(os.path.join(s5_dir, "split.npz"), allow_pickle=False)
    te_base = sp["test"]
    sp.close()
    lab_npz = np.load(os.path.join(s5_dir, "labels.npz"), allow_pickle=False)

    yte_cache = {}
    for enc in ["medsiglip", "rad-dino"]:
        p = np.load(os.path.join(s5_dir, f"pool_{enc}.npz"), allow_pickle=False)
        y_ins = p["y"]
        p.close()
        yte_cache[(enc, "ins")] = y_ins[te_base].astype(bool)
        for lab in ["pe", "sd"]:
            yl = lab_npz[lab]
            keep = yl >= 0
            te = te_base[keep[te_base]]
            yte_cache[(enc, lab)] = yl[te].astype(bool)
    lab_npz.close()

    # Precompute shared multinomial patient weights per test-set size (one patient per test row in pool!)
    C_cache = {}
    def get_C_G(n_rows, n_draws):
        if n_rows not in C_cache:
            rng = np.random.RandomState(0)
            C_cache[n_rows] = rng.multinomial(n_rows, np.ones(n_rows) / n_rows, size=R_BOOT).astype(np.float64)
        rng_g = np.random.RandomState(0)
        G = rng_g.randint(0, n_draws, size=(R_BOOT, n_draws))
        return C_cache[n_rows], G

    EQ = 0.005
    def eq_vfn(m, lo, hi):
        if abs(m) < EQ and lo > -EQ and hi < EQ:
            return "equivalent"
        if lo > 0.0:
            return "quantum higher"
        if hi < 0.0:
            return "quantum lower"
        return "not shown"

    # 1) S5 gaps_large (multi-draw medical: D=5, N < full)
    gl = pd.read_csv(os.path.join(repo, "results/2026-11_method_larger_n/S5/gaps_large.csv"))
    gl_med = gl[(gl.encoder.isin(["medsiglip", "rad-dino"])) & (gl.n_draws > 1)].copy()
    for r in gl_med.itertuples():
        enc, lab, q, N_str, D = r.encoder, r.label, int(r.q), str(r.N), int(r.n_draws)
        yt = yte_cache[(enc, lab)]
        C, G = get_C_G(len(yt), D)
        D_clu, pts = [], []
        for dr in range(D):
            fp = os.path.join(s5_dir, f"scores/large_{lab}_{enc}_{q}_{N_str}_{dr}.npz")
            sc = np.load(fp, allow_pickle=False)
            D_clu.append(weighted_auc_matrix(yt, sc["quantum_tuned"], C) - weighted_auc_matrix(yt, sc["rbf_tuned"], C))
            pts.append(point_auc(yt, sc["quantum_tuned"]) - point_auc(yt, sc["rbf_tuned"]))
            sc.close()
        D_clu = np.asarray(D_clu)
        assert abs(float(np.mean(pts)) - float(r.gap_auc)) <= 1e-12
        rows.append(make_row(
            5, "larger_n_S5_learning_curves", "I_clu_only", "TO", "pool", "auc", 90,
            f"draws_0_{D-1}", f"{enc}:{lab}", f"q{q}_N{N_str}", "quantum_tuned minus rbf_tuned",
            D, len(yt), float(len(yt)), pts, D_clu, None, G, "clu", float(r.ci90_low), float(r.ci90_high),
            eq_vfn, job_id, node
        ))

    # 2) S5 gaps_low (D=50 draws, N in {100, 200, 400})
    glow = pd.read_csv(os.path.join(repo, "results/2026-11_method_larger_n/S5/gaps_low.csv"))
    for r in glow.itertuples():
        enc, q, N_tr, D = r.encoder, int(r.q), int(r.N_train), int(r.n_draws)
        yt = yte_cache[(enc, "ins")]
        C, G = get_C_G(len(yt), D)
        D_clu, pts = [], []
        for dr in range(D):
            fp = os.path.join(s5_dir, f"scores/low_ins_{enc}_{q}_{N_tr}_{dr}.npz")
            sc = np.load(fp, allow_pickle=False)
            D_clu.append(weighted_auc_matrix(yt, sc["quantum_tuned"], C) - weighted_auc_matrix(yt, sc["rbf_tuned"], C))
            pts.append(point_auc(yt, sc["quantum_tuned"]) - point_auc(yt, sc["rbf_tuned"]))
            sc.close()
        D_clu = np.asarray(D_clu)
        assert abs(float(np.mean(pts)) - float(r.gap_vs_rbf)) <= 1e-12
        rows.append(make_row(
            5, "larger_n_S5_low_N", "I_seed_only", "TO", "pool", "auc", 90,
            f"draws_0_{D-1}", f"{enc}:ins", f"q{q}_N{N_tr}", "quantum_tuned minus rbf_tuned",
            D, len(yt), float(len(yt)), pts, D_clu, None, G, "seed_boot", float(r.ci90_low), float(r.ci90_high),
            eq_vfn, job_id, node
        ))

    # 3) S6 coreset vs random (48 cells, D=5 draws, diff = gap_coreset - gap_random)
    s6 = pd.read_csv(os.path.join(repo, "results/2026-11_method_larger_n/S6/gaps_s6.csv"))
    def s6_vfn(m, lo, hi):
        return "matters" if (abs(m) > 0.005 and (lo > 0.0 or hi < 0.0)) else "does not matter"
    for r in s6.itertuples():
        meth, N_val, enc, q, D = r.method, int(r.N), r.encoder, int(r.q), int(r.n_draws)
        yt = yte_cache[(enc, "ins")]
        C, G = get_C_G(len(yt), D)
        D_clu, pts = [], []
        for dr in range(D):
            f_co = os.path.join(s5_dir, f"scores_s6/{meth}_ins_{enc}_{q}_{N_val}_{dr}.npz")
            f_rn = os.path.join(s5_dir, f"scores_s6/rand_s6_ins_{enc}_{q}_{N_val}_{dr}.npz")
            if not os.path.exists(f_rn):
                f_rn = os.path.join(s5_dir, f"scores/large_ins_{enc}_{q}_{N_val}_{dr}.npz")
            sc_c = np.load(f_co, allow_pickle=False)
            sc_r = np.load(f_rn, allow_pickle=False)
            gc_w = weighted_auc_matrix(yt, sc_c["quantum_tuned"], C) - weighted_auc_matrix(yt, sc_c["rbf_tuned"], C)
            gr_w = weighted_auc_matrix(yt, sc_r["quantum_tuned"], C) - weighted_auc_matrix(yt, sc_r["rbf_tuned"], C)
            D_clu.append(gc_w - gr_w)
            gc_p = point_auc(yt, sc_c["quantum_tuned"]) - point_auc(yt, sc_c["rbf_tuned"])
            gr_p = point_auc(yt, sc_r["quantum_tuned"]) - point_auc(yt, sc_r["rbf_tuned"])
            pts.append(gc_p - gr_p)
            sc_c.close()
            sc_r.close()
        D_clu = np.asarray(D_clu)
        assert abs(float(np.mean(pts)) - float(r.diff)) <= 1e-12
        rows.append(make_row(
            5, "larger_n_S6_coreset_vs_random", "I_clu_only", "TO", "pool", "auc", 90,
            f"draws_0_{D-1}", f"{enc}:{meth}", f"q{q}_N{N_val}", "gap_coreset minus gap_random",
            D, len(yt), float(len(yt)), pts, D_clu, None, G, "clu", float(r.ci90_low), float(r.ci90_high),
            s6_vfn, job_id, node
        ))
    return rows


# ---------------------------------------------------------------------------
# Shard 6: pos_p4_bottleneck (44 cells x 9 contrasts, D=5 draws, stratified val)
# ---------------------------------------------------------------------------
def run_shard_6(repo, work, job_id, node):
    rows = []
    p4_priv = os.path.join(work, "p4_bottleneck")
    gc = pd.read_csv(os.path.join(repo, "results/2026-11_pos_p4_bottleneck/gate_contrasts.csv"))
    gs = pd.read_csv(os.path.join(repo, "results/2026-11_pos_p4_bottleneck/gate_summary.csv"))
    gm = pd.read_csv(os.path.join(repo, "results/2026-11_pos_p4_bottleneck/gate_models.csv"))

    def slug(f):
        return f.replace(" ", "_")

    # Stratified multinomial weights per finding (matching p4_aggregate.py exact class stratification)
    strat_W_cache = {}
    cohort_y_cache = {}
    for finding in sorted(gc["finding"].unique()):
        co = np.load(os.path.join(p4_priv, f"cohort_{slug(finding)}.npz"), allow_pickle=False)
        y = co["yva"].astype(bool)
        co.close()
        cohort_y_cache[finding] = y
        i1 = np.flatnonzero(y)
        i0 = np.flatnonzero(~y)
        rng = np.random.RandomState(0)
        W = np.zeros((R_BOOT, len(y)), dtype=np.float64)
        c1 = rng.multinomial(len(i1), np.ones(len(i1)) / len(i1), size=R_BOOT)
        c0 = rng.multinomial(len(i0), np.ones(len(i0)) / len(i0), size=R_BOOT)
        W[:, i1] = c1
        W[:, i0] = c0
        strat_W_cache[finding] = W

    rng_g = np.random.RandomState(0)
    G5 = rng_g.randint(0, 5, size=(R_BOOT, 5))

    contrast_pairs = [
        ("q_conn", "lr_full", "q_conn minus lr_full"),
        ("q_conn", "dkl_rbf", "q_conn minus dkl_rbf"),
        ("q_conn", "dkl_mlp", "q_conn minus dkl_mlp"),
        ("q_conn_pls", "pls_rbf", "q_conn_pls minus pls_rbf"),
        ("q_conn", "q_noent", "q_conn minus q_noent"),
        ("q_conn", "q_1rdm", "q_conn minus q_1rdm"),
        ("q_conn", "q_conn_pls", "q_conn minus q_conn_pls"),
        ("dkl_rbf", "lr_full", "dkl_rbf minus lr_full"),
    ]
    all_arms = sorted({x for a, b, _ in contrast_pairs for x in (a, b)} | {"rbf_full", "poly_p32", "hgb_p32", "mlp_full"})

    for (enc, finding, n_tr), gcell in gs.groupby(["encoder", "finding", "n_train"], sort=True):
        y = cohort_y_cache[finding]
        W = strat_W_cache[finding]
        scs = [dict(np.load(os.path.join(p4_priv, f"scores/{enc}__{slug(finding)}__n{int(n_tr)}_d{d}.npz"), allow_pickle=False)) for d in range(5)]
        w_auc = {a: np.asarray([weighted_auc_matrix(y, sc[a], W) for sc in scs]) for a in all_arms}
        pt_auc = {a: np.asarray([point_auc(y, sc[a]) for sc in scs]) for a in all_arms}
        best_nl = str(gcell.iloc[0]["best_nonlinear"])

        pairs_here = contrast_pairs + [(best_nl, "lr_full", f"check1: {best_nl} minus lr_full")]
        for a, b, cname in pairs_here:
            D_clu = w_auc[a] - w_auc[b]
            pts = pt_auc[a] - pt_auc[b]
            ref_c = gc[(gc.encoder == enc) & (gc.finding == finding) & (gc.n_train == n_tr) & (gc.contrast == f"{a} - {b}")]
            slo = float(ref_c.iloc[0].lo90) if len(ref_c) else (float(gcell.iloc[0].check1_lo90) if cname.startswith("check1") else np.nan)
            shi = float(ref_c.iloc[0].hi90) if len(ref_c) else (float(gcell.iloc[0].check1_hi90) if cname.startswith("check1") else np.nan)
            def vfn(m, lo, hi, cn=cname):
                if cn.startswith("check1"):
                    return "pass_check1" if (m >= 0.03 and lo > 0.0) else "fail_check1"
                if cn == "q_conn minus q_noent":
                    return "pass_check3" if (m >= 0.015 and lo > 0.0) else "fail_check3"
                return zero_class(lo, hi)
            rows.append(make_row(
                6, "pos_p4_bottleneck", "I_clu_only", "TO", "pool", "auc", 90,
                "draws_0_4", enc, f"{finding}_n{int(n_tr)}", cname,
                5, len(y), float(len(y)), pts, D_clu, None, G5, "clu", slo, shi,
                vfn, job_id, node
            ))
    return rows


# ---------------------------------------------------------------------------
# Helper for Bands Boot (exact match to bands_tuned_quantum/analyze.py::Boot)
# ---------------------------------------------------------------------------
def build_band_boot(store_dir, models, q_for_subj, seeds, full_dir=None, dtype=np.float32):
    subj_set = set()
    for m in models:
        for s in seeds:
            z = np.load(os.path.join(store_dir, f"{m}_q{q_for_subj}_s{s}.npz"), allow_pickle=False)
            subj_set.update(z["subject"].tolist())
            z.close()
    subj = np.array(sorted(subj_set))
    rng = np.random.RandomState(0)
    n = len(subj)
    C = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(dtype)
    G = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))

    W_map = {}
    Wi_map = {}
    y_map = {}
    for m in models:
        for j, s in enumerate(seeds):
            z = np.load(os.path.join(store_dir, f"{m}_q{q_for_subj}_s{s}.npz"), allow_pickle=False)
            sub = z["subject"]
            pos = np.searchsorted(subj, sub)
            assert np.array_equal(subj[pos], sub)
            W_map[(m, s)] = C[:, pos].astype(np.float64)
            Wi_map[(m, s)] = nested_ind_weights(sub, s, R_BOOT)
            y_map[(m, s)] = z["y"].astype(bool)
            z.close()
    return subj, C, G, W_map, Wi_map, y_map


def eval_band_model_key(npz_cache, W_map, Wi_map, y_map, store_dir, full_dir, kind, name, col, seed, metric):
    # kind in ('pca', 'full')
    k_file = (kind, name, seed)
    if k_file not in npz_cache:
        fp = os.path.join(full_dir if kind == "full" else store_dir, f"{name}_s{seed}.npz")
        npz_cache[k_file] = dict(np.load(fp, allow_pickle=False))
    d = npz_cache[k_file]
    enc = name if kind == "full" else name.rsplit("_q", 1)[0]
    W = W_map[(enc, seed)]
    Wi = Wi_map[(enc, seed)]
    yb = y_map[(enc, seed)]
    if metric == "f1":
        p = d["pred_" + col].astype(bool)
        return point_f1(yb, p), weighted_f1_matrix(yb, p, W), weighted_f1_matrix(yb, p, Wi)
    sc = d["score_" + col]
    return point_auc(yb, sc), weighted_auc_matrix(yb, sc, W), weighted_auc_matrix(yb, sc, Wi)


# ---------------------------------------------------------------------------
# Shard 7: bands_tuned_quantum (TO primary, 13 families x 2 metrics x 3 seed sets)
# ---------------------------------------------------------------------------
def run_shard_7(repo, work, job_id, node):
    rows = []
    res_dir = os.path.join(repo, "results/2026-11_bands_tuned_quantum")
    st_dir = os.path.join(work, "data_private/bands_tunedq/train_only")
    full_dir = os.path.join(work, "data_private/bands_tunedq/full")
    models = ["medsiglip-v2", "rad-dino", "vit-b32-timm"]
    qs_all = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
    cells_33 = [(m, q) for m in models for q in qs_all]
    cells_6 = [(m, q) for m in ["medsiglip-v2", "rad-dino"] for q in [4, 8, 16]]

    # Load all_results for exact inner-CV picks of best:pca, best:full, best:pool
    ar_disc = pd.read_csv(os.path.join(res_dir, "all_results.csv"))
    ar_hold = pd.read_csv(os.path.join(res_dir, "holdout_all_results.csv"))
    ar_all = pd.concat([ar_disc, ar_hold], ignore_index=True)
    ar_to = ar_all[ar_all.prep.isin(["train_only", "full"])].copy()
    pca_cands = ["pca:logreg", "pca:rf", "pca:hgb", "pca:mlp", "pca:svm_rbf"]
    full_cands = ["full:logreg", "full:rf", "full:hgb", "full:mlp", "full:svm_rbf"]

    # Map (model, q, seed) -> best classical classifier by cv_f1 (tie-break: order in cands)
    best_pick = {}
    for m in models:
        for s in range(20):
            gf = ar_to[(ar_to.model == m) & (ar_to.seed == s) & (ar_to.classifier.isin(full_cands))]
            bf = max(full_cands, key=lambda c: float(gf[gf.classifier == c].cv_f1.iloc[0]))
            bf_cv = float(gf[gf.classifier == bf].cv_f1.iloc[0])
            for q in qs_all:
                gp = ar_to[(ar_to.model == m) & (ar_to.q.astype(str) == str(q)) & (ar_to.seed == s) & (ar_to.classifier.isin(pca_cands))]
                bp = max(pca_cands, key=lambda c: float(gp[gp.classifier == c].cv_f1.iloc[0]))
                bp_cv = float(gp[gp.classifier == bp].cv_f1.iloc[0])
                best_pick[("best:pca", m, q, s)] = ("pca", f"{m}_q{q}", bp)
                best_pick[("best:full", m, q, s)] = ("full", m, bf)
                best_pick[("best:pool", m, q, s)] = ("pca", f"{m}_q{q}", bp) if bp_cv >= bf_cv else ("full", m, bf)

    fams = [
        ("T-rbf", "q_tuned_ext", "rbf_tuned_base", cells_33),
        ("T-pool", "q_tuned_ext", "best:pool", cells_33),
        ("D-b1", "q_tuned_ext", "q_C1_b1", cells_33),
        ("T-pca", "q_tuned_ext", "best:pca", cells_33),
        ("T-full", "q_tuned_ext", "best:full", cells_33),
        ("D-b025", "q_tuned_ext", "q_C1_b0.25", cells_33),
        ("U-rbf", "q_C1_b1", "rbf_tuned_base", cells_33),
        ("U-pool", "q_C1_b1", "best:pool", cells_33),
        ("U025-rbf", "q_C1_b0.25", "rbf_tuned_base", cells_33),
        ("U025-pool", "q_C1_b0.25", "best:pool", cells_33),
        ("Tb-rbf", "q_tuned_base", "rbf_tuned_base", cells_33),
        ("T-pool-6", "q_tuned_ext", "best:pool", cells_6),
        ("U-pool-6", "q_C1_b1", "best:pool", cells_6),
    ]

    seed_sets = [
        ("s0_9", list(range(10)), "family_level.csv"),
        ("s10_19", list(range(10, 20)), "holdout_family_level.csv"),
        ("pooled20", list(range(20)), "pooled20_family_level.csv"),
    ]
    for sset, seeds, ref_fn in seed_sets:
        ref_df = pd.read_csv(os.path.join(res_dir, ref_fn))
        ref_df = ref_df[ref_df.prep == "train_only"]
        subj, C, G, W_map, Wi_map, y_map = build_band_boot(st_dir, models, qs_all[0], seeds, full_dir=full_dir, dtype=np.float32)
        nrows = float(np.mean([len(y_map[(m, s)]) for m in models for s in seeds]))
        npz_cache = {}
        stat_cache = {}
        def get_stat(kind, name, col, s, metric):
            k = (kind, name, col, s, metric)
            if k not in stat_cache:
                stat_cache[k] = eval_band_model_key(npz_cache, W_map, Wi_map, y_map, st_dir, full_dir, kind, name, col, s, metric)
            return stat_cache[k]

        for metric in ["f1", "auc"]:
            for fam, fa, fb, fcells in fams:
                D_clu_cells, D_ind_cells, pts_cells = [], [], []
                for m, q in fcells:
                    dc_s, di_s, pt_s = [], [], []
                    for s in seeds:
                        ka = ("pca", f"{m}_q{q}", fa)
                        kb = best_pick[(fb, m, q, s)] if fb.startswith("best:") else ("pca", f"{m}_q{q}", fb)
                        pa, wa, wia = get_stat(*ka, s, metric)
                        pb, wb, wib = get_stat(*kb, s, metric)
                        dc_s.append(wa - wb)
                        di_s.append(wia - wib)
                        pt_s.append(pa - pb)
                    D_clu_cells.append(np.asarray(dc_s))
                    D_ind_cells.append(np.asarray(di_s))
                    pts_cells.append(np.asarray(pt_s))
                D_clu = np.mean(D_clu_cells, axis=0)
                D_ind = np.mean(D_ind_cells, axis=0)
                pts = np.mean(pts_cells, axis=0)
                rr = ref_df[(ref_df.metric == metric) & (ref_df.family == fam)].iloc[0]
                p_holm = float(rr.p_holm)
                slo, shi = float(rr.two_lo90), float(rr.two_hi90)
                two_m = D_clu[G, np.arange(R_BOOT)[:, None]].mean(axis=1)
                assert abs(float(np.percentile(two_m, 5)) - slo) <= 1e-6, f"bands_tunedq {sset} {metric} {fam} lo mismatch"
                assert abs(float(np.percentile(two_m, 95)) - shi) <= 1e-6, f"bands_tunedq {sset} {metric} {fam} hi mismatch"
                def vfn(m, lo, hi, ph=p_holm):
                    if ph < 0.05 and lo > 0.0:
                        return "ahead"
                    if ph < 0.05 and hi < 0.0:
                        return "behind"
                    return "not separated"
                rows.append(make_row(
                    7, "bands_tuned_quantum", "II_calibration_two", "TO", "s20", metric, 90,
                    sset, "all_3_encoders" if len(fcells) == 33 else "2_encoders", f"{len(fcells)}_cells",
                    f"{fam}: {fa} minus {fb}", len(seeds), len(subj), nrows,
                    pts, D_clu, D_ind, G, "two", slo, shi, vfn, job_id, node
                ))
    return rows


# ---------------------------------------------------------------------------
# Shard 8: bands_tuned_quantum_widegrid (TO primary: Table 1 Bands A/B + Widegrid)
# ---------------------------------------------------------------------------
def run_shard_8(repo, work, job_id, node):
    rows = []
    res_dir = os.path.join(repo, "results/2026-11_bands_tuned_quantum_widegrid")
    st_dir = os.path.join(work, "data_private/bands_tunedq_wide/train_only")
    models = ["medsiglip-v2", "rad-dino", "vit-b32-timm"]
    qs_all = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
    cells_33 = [(m, q) for m in models for q in qs_all]

    bfl = pd.read_csv(os.path.join(res_dir, "bands_family_level.csv"))
    bfl = bfl[bfl.prep == "train_only"]
    wfl = pd.read_csv(os.path.join(res_dir, "family_level.csv"))
    wfl = wfl[wfl.prep == "train_only"]
    comb = pd.concat([bfl.assign(src="bands_AB"), wfl.assign(src="widegrid")], ignore_index=True)

    bt_res = os.path.join(repo, "results/2026-11_bands_tuned_quantum")
    bt_st = os.path.join(work, "data_private/bands_tunedq/train_only")
    bt_full = os.path.join(work, "data_private/bands_tunedq/full")
    ar_bt = pd.concat([
        pd.read_csv(os.path.join(bt_res, "all_results.csv")),
        pd.read_csv(os.path.join(bt_res, "holdout_all_results.csv")),
    ], ignore_index=True)
    ar_bt = ar_bt[ar_bt.prep.isin(["train_only", "full"])]
    pca_cands = ["pca:logreg", "pca:rf", "pca:hgb", "pca:mlp", "pca:svm_rbf"]
    full_cands = ["full:logreg", "full:rf", "full:hgb", "full:mlp", "full:svm_rbf"]
    best_pool_pick = {}
    for m in models:
        for s in range(20):
            gf = ar_bt[(ar_bt.model == m) & (ar_bt.seed == s) & (ar_bt.classifier.isin(full_cands))]
            bf = max(full_cands, key=lambda c: float(gf[gf.classifier == c].cv_f1.iloc[0]))
            bf_cv = float(gf[gf.classifier == bf].cv_f1.iloc[0])
            for q in qs_all:
                gp = ar_bt[(ar_bt.model == m) & (ar_bt.q.astype(str) == str(q)) & (ar_bt.seed == s) & (ar_bt.classifier.isin(pca_cands))]
                bp = max(pca_cands, key=lambda c: float(gp[gp.classifier == c].cv_f1.iloc[0]))
                bp_cv = float(gp[gp.classifier == bp].cv_f1.iloc[0])
                best_pool_pick[(m, q, s)] = ("bt_pca", f"{m}_q{q}", bp) if bp_cv >= bf_cv else ("bt_full", m, bf)

    for sset, seeds in [("s0_9", list(range(10))), ("s10_19", list(range(10, 20))), ("pooled20", list(range(20)))]:
        subj, C, G, W_map, Wi_map, y_map = build_band_boot(st_dir, models, qs_all[0], seeds, dtype=np.float32)
        nrows = float(np.mean([len(y_map[(m, s)]) for m in models for s in seeds]))
        npz_cache, bt_npz_cache, stat_cache = {}, {}, {}
        def get_stat(kind, name, col, s, metric):
            k = (kind, name, col, s, metric)
            if k not in stat_cache:
                if kind == "wide":
                    stat_cache[k] = eval_band_model_key(npz_cache, W_map, Wi_map, y_map, st_dir, None, "pca", name, col, s, metric)
                elif kind == "bt_pca":
                    stat_cache[k] = eval_band_model_key(bt_npz_cache, W_map, Wi_map, y_map, bt_st, bt_full, "pca", name, col, s, metric)
                else:
                    stat_cache[k] = eval_band_model_key(bt_npz_cache, W_map, Wi_map, y_map, bt_st, bt_full, "full", name, col, s, metric)
            return stat_cache[k]

        sub_s = comb[comb.seeds_set == sset]
        for r in sub_s.itertuples():
            fa, fb, metric = r.first, r.second, r.metric
            D_clu_cells, D_ind_cells, pts_cells = [], [], []
            for m, q in cells_33:
                dc_s, di_s, pt_s = [], [], []
                for s in seeds:
                    pa, wa, wia = get_stat("wide", f"{m}_q{q}", fa, s, metric)
                    if fb == "best:pool":
                        kb = best_pool_pick[(m, q, s)]
                        pb, wb, wib = get_stat(kb[0], kb[1], kb[2], s, metric)
                    else:
                        pb, wb, wib = get_stat("wide", f"{m}_q{q}", fb, s, metric)
                    dc_s.append(wa - wb)
                    di_s.append(wia - wib)
                    pt_s.append(pa - pb)
                D_clu_cells.append(np.asarray(dc_s))
                D_ind_cells.append(np.asarray(di_s))
                pts_cells.append(np.asarray(pt_s))
            D_clu = np.mean(D_clu_cells, axis=0)
            D_ind = np.mean(D_ind_cells, axis=0)
            pts = np.mean(pts_cells, axis=0)
            slo, shi = float(r.two_lo90), float(r.two_hi90)
            two_m = D_clu[G, np.arange(R_BOOT)[:, None]].mean(axis=1)
            assert abs(float(np.percentile(two_m, 5)) - slo) <= 1e-6, f"widegrid {sset} {metric} {r.family} lo mismatch"
            assert abs(float(np.percentile(two_m, 95)) - shi) <= 1e-6, f"widegrid {sset} {metric} {r.family} hi mismatch"
            ph = float(r.p_holm)
            def vfn(m, lo, hi, ph=ph, met=metric, grp=r.group):
                if ph < 0.05 and lo > 0.0:
                    return "ahead"
                if ph < 0.05 and hi < 0.0:
                    return "behind"
                if met == "f1" and grp == "band B" and lo > -0.01 and hi < 0.01:
                    return "not separated (level_0.01)"
                return "not separated"
            rows.append(make_row(
                8, f"bands_widegrid_{r.src}", "II_calibration_two", "TO", "s20", metric, 90,
                sset, "all_3_encoders", "33_cells", f"{r.family}: {fa} minus {fb}",
                len(seeds), len(subj), nrows, pts, D_clu, D_ind, G, "two", slo, shi, vfn, job_id, node
            ))
    return rows


# ---------------------------------------------------------------------------
# Shard 9: bands_2rep_ins_find (d2 insurance widegrid, e1 edges, e2 6 findings)
# ---------------------------------------------------------------------------
def run_shard_9(repo, work, job_id, node):
    rows = []
    models = ["medsiglip-v2", "rad-dino", "vit-b32-timm"]
    qs_15 = [4, 6, 8, 11, 16]
    cells_15 = [(m, q) for m in models for q in qs_15]

    # 1) d2: bands_two_repetition_widegrid (TO)
    d2_res = os.path.join(repo, "results/2026-11_bands_two_repetition_widegrid")
    d2_dir = os.path.join(work, "qfl_two_rep/d2/private/train_only")
    d2_fl = pd.read_csv(os.path.join(d2_res, "family_level.csv"))
    d2_fl = d2_fl[(d2_fl.prep == "train_only") & (d2_fl.group == "wide headline")].copy()
    d2_key_map = {"r2_wide": "q_wide", "r2_rep": "q_rep", "r2_base": "q_base", "r2_C1": "qsvm_bal"}
    for sset, seeds in [("s0_9", list(range(10))), ("s10_19", list(range(10, 20))), ("pooled20", list(range(20)))]:
        subj, C, G, W_map, Wi_map, y_map = build_band_boot(d2_dir, models, qs_15[0], seeds, dtype=np.float32)
        nrows = float(np.mean([len(y_map[(m, s)]) for m in models for s in seeds]))
        npz_cache, stat_cache = {}, {}
        def get_s(m, q, col, s, metric):
            c_real = d2_key_map.get(col, col)
            k = (m, q, c_real, s, metric)
            if k not in stat_cache:
                stat_cache[k] = eval_band_model_key(npz_cache, W_map, Wi_map, y_map, d2_dir, None, "pca", f"{m}_q{q}", c_real, s, metric)
            return stat_cache[k]
        for r in d2_fl[d2_fl.seeds_set == sset].itertuples():
            D_clu_c, D_ind_c, pts_c = [], [], []
            for m, q in cells_15:
                dc_s, di_s, pt_s = [], [], []
                for s in seeds:
                    pa, wa, wia = get_s(m, q, r.first, s, r.metric)
                    pb, wb, wib = get_s(m, q, r.second, s, r.metric)
                    dc_s.append(wa - wb)
                    di_s.append(wia - wib)
                    pt_s.append(pa - pb)
                D_clu_c.append(np.asarray(dc_s))
                D_ind_c.append(np.asarray(di_s))
                pts_c.append(np.asarray(pt_s))
            D_clu, D_ind, pts = np.mean(D_clu_c, axis=0), np.mean(D_ind_c, axis=0), np.mean(pts_c, axis=0)
            slo, shi, ph = float(r.two_lo90), float(r.two_hi90), float(r.p_holm)
            def vfn(m, lo, hi, ph=ph, met=r.metric):
                if ph < 0.05 and lo > 0.0:
                    return "ahead"
                if ph < 0.05 and hi < 0.0:
                    return "behind"
                if met == "f1" and lo > -0.01 and hi < 0.01:
                    return "level"
                return "not separated"
            rows.append(make_row(
                9, "bands_2rep_insurance_widegrid", "II_calibration_two", "TO", "s20", r.metric, 90,
                sset, "all_3_encoders", "15_cells", f"{r.family}: {r.first} minus {r.second}",
                len(seeds), len(subj), nrows, pts, D_clu, D_ind, G, "two", slo, shi, vfn, job_id, node
            ))

    # 2) e2: two_repetition_finding_labels_widegrid (TO, 6 chest finding labels: T-rbf overall + per-label)
    e2_res = os.path.join(repo, "results/2026-11_two_repetition_finding_labels_widegrid")
    e2_root = os.path.join(work, "qfl_two_rep/e2/private/r1")
    labels6 = ["Atelectasis", "Cardiomegaly", "Lung Opacity", "No Finding", "Pleural Effusion", "Support Devices"]
    e2_ar = {
        "disc": pd.read_csv(os.path.join(e2_res, "train_only_all_results.csv")),
        "holdout": pd.read_csv(os.path.join(e2_res, "train_only_holdout_all_results.csv")),
        "pooled20": pd.read_csv(os.path.join(e2_res, "train_only_pooled20_all_results.csv")),
    }
    e2_ll = {
        "disc": pd.read_csv(os.path.join(e2_res, "train_only_label_level.csv")),
        "holdout": pd.read_csv(os.path.join(e2_res, "train_only_holdout_label_level.csv")),
        "pooled20": pd.read_csv(os.path.join(e2_res, "train_only_pooled20_label_level.csv")),
    }
    e2_ov = {
        "disc": pd.read_csv(os.path.join(e2_res, "train_only_overall_level.csv")),
        "holdout": pd.read_csv(os.path.join(e2_res, "train_only_holdout_overall_level.csv")),
        "pooled20": pd.read_csv(os.path.join(e2_res, "train_only_pooled20_overall_level.csv")),
    }

    # Build lookup of selected (C, bw) for r2_tuned & svm_rbf_cv per (label, model, q, seed)
    ar_pool = e2_ar["pooled20"]
    sel_q = {}
    sel_r = {}
    for r in ar_pool[ar_pool.classifier == "r2_tuned"].itertuples():
        sel_q[(r.label, r.model, int(r.q), int(r.seed))] = (float(r.C), float(r.bw))
    for r in ar_pool[ar_pool.classifier == "svm_rbf_cv"].itertuples():
        sel_r[(r.label, r.model, int(r.q), int(r.seed))] = (float(r.C), float(r.bw))

    for sset, seeds in [("disc", list(range(10))), ("holdout", list(range(10, 20))), ("pooled20", list(range(20)))]:
        # Subject union across all 6 labels x 3 encoders x seeds
        subj_set = set()
        for lab in labels6:
            for m in models:
                for s in seeds:
                    z = np.load(os.path.join(e2_root, f"{lab.replace(' ', '_')}/train_only/{m}_q4_s{s}.npz"), allow_pickle=False)
                    subj_set.update(z["subject"].tolist())
                    z.close()
        subj = np.array(sorted(subj_set))
        rng = np.random.RandomState(0)
        n = len(subj)
        C_mat = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(np.float32)
        G_mat = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))

        for metric in ["f1", "auc"]:
            ov_D_clu, ov_D_ind, ov_pts = [], [], []
            for lab in labels6:
                lab_D_clu, lab_D_ind, lab_pts, nrows_l = [], [], [], []
                for m in models:
                    W_ms = {}
                    Wi_ms = {}
                    for s in seeds:
                        z0 = np.load(os.path.join(e2_root, f"{lab.replace(' ', '_')}/train_only/{m}_q4_s{s}.npz"), allow_pickle=False)
                        sub = z0["subject"]
                        pos = np.searchsorted(subj, sub)
                        W_ms[s] = C_mat[:, pos].astype(np.float64)
                        Wi_ms[s] = nested_ind_weights(sub, s, R_BOOT)
                        nrows_l.append(len(sub))
                        z0.close()
                    for q in qs_15:
                        dc_s, di_s, pt_s = [], [], []
                        for s in seeds:
                            z = np.load(os.path.join(e2_root, f"{lab.replace(' ', '_')}/train_only/{m}_q{q}_s{s}.npz"), allow_pickle=False)
                            yb = z["y"].astype(bool)
                            cq, bq = sel_q[(lab, m, q, s)]
                            cr, br = sel_r[(lab, m, q, s)]
                            iq = int(np.flatnonzero(np.isclose(z["q_C"], cq) & np.isclose(z["q_bw"], bq))[0])
                            ir = int(np.flatnonzero(np.isclose(z["rbf_C"], cr) & np.isclose(z["rbf_bw"], br))[0])
                            if metric == "f1":
                                pq, pr = z["q_pred"][iq].astype(bool), z["rbf_pred"][ir].astype(bool)
                                pa, pb = point_f1(yb, pq), point_f1(yb, pr)
                                wa, wb = weighted_f1_matrix(yb, pq, W_ms[s]), weighted_f1_matrix(yb, pr, W_ms[s])
                                wia, wib = weighted_f1_matrix(yb, pq, Wi_ms[s]), weighted_f1_matrix(yb, pr, Wi_ms[s])
                            else:
                                sq, sr = z["q_score"][iq], z["rbf_score"][ir]
                                pa, pb = point_auc(yb, sq), point_auc(yb, sr)
                                wa, wb = weighted_auc_matrix(yb, sq, W_ms[s]), weighted_auc_matrix(yb, sr, W_ms[s])
                                wia, wib = weighted_auc_matrix(yb, sq, Wi_ms[s]), weighted_auc_matrix(yb, sr, Wi_ms[s])
                            z.close()
                            dc_s.append(wa - wb)
                            di_s.append(wia - wib)
                            pt_s.append(pa - pb)
                        lab_D_clu.append(np.asarray(dc_s))
                        lab_D_ind.append(np.asarray(di_s))
                        lab_pts.append(np.asarray(pt_s))
                        ov_D_clu.append(np.asarray(dc_s))
                        ov_D_ind.append(np.asarray(di_s))
                        ov_pts.append(np.asarray(pt_s))
                D_clu = np.mean(lab_D_clu, axis=0)
                D_ind = np.mean(lab_D_ind, axis=0)
                pts = np.mean(lab_pts, axis=0)
                ll_df = e2_ll[sset]
                rr = ll_df[(ll_df.contrast == "T-rbf") & (ll_df.label == lab) & (ll_df.metric == metric)].iloc[0]
                slo, shi, ph = float(rr.two_lo90), float(rr.two_hi90), float(rr.p_holm)
                def vfn(m, lo, hi, ph=ph, met=metric):
                    if ph < 0.05 and lo > 0.0:
                        return "ahead"
                    if ph < 0.05 and hi < 0.0:
                        return "behind"
                    if met == "f1" and lo > -0.01 and hi < 0.01:
                        return "level"
                    return "not separated"
                rows.append(make_row(
                    9, "two_rep_finding_labels_widegrid", "II_calibration_two", "TO", "s20", metric, 90,
                    sset, "all_3_encoders", lab, "T-rbf: r2_tuned minus svm_rbf_cv",
                    len(seeds), len(subj), float(np.mean(nrows_l)), pts, D_clu, D_ind, G_mat, "two", slo, shi, vfn, job_id, node
                ))
            # Overall across all 6 labels (90 cells)
            D_clu = np.mean(ov_D_clu, axis=0)
            D_ind = np.mean(ov_D_ind, axis=0)
            pts = np.mean(ov_pts, axis=0)
            ov_df = e2_ov[sset]
            rr = ov_df[(ov_df.contrast == "T-rbf") & (ov_df.metric == metric)].iloc[0]
            slo, shi, ph = float(rr.two_lo90), float(rr.two_hi90), float(rr.p_holm)
            def vfn_ov(m, lo, hi, ph=ph, met=metric):
                if ph < 0.05 and lo > 0.0:
                    return "ahead"
                if ph < 0.05 and hi < 0.0:
                    return "behind"
                if met == "f1" and lo > -0.01 and hi < 0.01:
                    return "level"
                return "not separated"
            rows.append(make_row(
                9, "two_rep_finding_labels_widegrid", "II_calibration_two", "TO", "s20", metric, 90,
                sset, "all_3_encoders", "overall_6_labels", "T-rbf: r2_tuned minus svm_rbf_cv",
                len(seeds), len(subj), 225.0, pts, D_clu, D_ind, G_mat, "two", slo, shi, vfn_ov, job_id, node
            ))
    return rows


# ---------------------------------------------------------------------------
# Shard 10: bands_pool (X8, TO trainfit, 8 cells x 2 primary contrasts x F1/AUC)
# ---------------------------------------------------------------------------
def run_shard_10(repo, work, job_id, node):
    rows = []
    x8_dir = os.path.join(work, "x8_bands_pool")
    ts = np.load(os.path.join(x8_dir, "test_subsets.npz"), allow_pickle=False)
    y_test = ts["y_test"].astype(bool)
    ts.close()
    comp = pd.read_csv(os.path.join(repo, "results/2026-11_bands_pool/comparison.csv"))
    comp = comp[(comp.prep == "trainfit") & (comp.subset == "all_6000") & (comp.contrast.isin(["A", "B"]))]

    n_rows = len(y_test)
    rng = np.random.RandomState(0)
    C = rng.multinomial(n_rows, np.ones(n_rows) / n_rows, size=R_BOOT).astype(np.float64)
    G = rng.randint(0, 20, size=(R_BOOT, 20))

    for enc in ["medsiglip", "rad-dino"]:
        for q in [4, 8, 12, 16]:
            preds = []
            decs = []
            model_names = None
            for dr in range(20):
                z = np.load(os.path.join(x8_dir, f"scores/{enc}_q{q}_trainfit_d{dr:02d}.npz"), allow_pickle=False)
                preds.append(z["pred"].astype(bool))
                decs.append(z["dec"].astype(np.float64))
                if model_names is None:
                    model_names = [str(x) for x in z["models"].tolist()]
                z.close()
            mi = {m: i for i, m in enumerate(model_names)}
            for cname, ma, mb in [("A", "qsvm_unbal", "svm_linear_unbal"), ("B", "qsvm_bal", "svm_rbf_bal")]:
                rr = comp[(comp.encoder == enc) & (comp.q == q) & (comp.contrast == cname)].iloc[0]
                ia, ib = mi[ma], mi[mb]
                for metric in ["f1", "auc"]:
                    D_clu, pts = [], []
                    for dr in range(20):
                        if metric == "f1":
                            D_clu.append(weighted_f1_matrix(y_test, preds[dr][ia], C) - weighted_f1_matrix(y_test, preds[dr][ib], C))
                            pts.append(point_f1(y_test, preds[dr][ia]) - point_f1(y_test, preds[dr][ib]))
                        else:
                            D_clu.append(weighted_auc_matrix(y_test, decs[dr][ia], C) - weighted_auc_matrix(y_test, decs[dr][ib], C))
                            pts.append(point_auc(y_test, decs[dr][ia]) - point_auc(y_test, decs[dr][ib]))
                    D_clu = np.asarray(D_clu)
                    slo = float(rr.lo90_two_level) if metric == "f1" else float(rr.auc_lo90_two_level)
                    shi = float(rr.hi90_two_level) if metric == "f1" else float(rr.auc_hi90_two_level)
                    def vfn(m, lo, hi, cn=cname, met=metric):
                        if cn == "B" and met == "f1":
                            return "within_0.03" if (lo > -0.03 and hi < 0.03) else "outside_0.03"
                        return zero_class(lo, hi)
                    rows.append(make_row(
                        10, "bands_pool_x8", "II_calibration_two", "TO", "pool", metric, 90,
                        "draws_0_19", enc, f"q{q}", f"{cname}: {ma} minus {mb}",
                        20, n_rows, float(n_rows), pts, D_clu, None, G, "two", slo, shi, vfn, job_id, node
                    ))
    return rows


DISPATCH = {
    0: run_shard_0,
    1: run_shard_1,
    2: run_shard_2,
    3: run_shard_3,
    4: run_shard_4,
    5: run_shard_5,
    6: run_shard_6,
    7: run_shard_7,
    8: run_shard_8,
    9: run_shard_9,
    10: run_shard_10,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=sorted(DISPATCH.keys()))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    t0 = time.time()
    repo = os.path.abspath(args.repo_root)
    work = os.path.abspath(args.work_root) if args.work_root else os.path.join(repo, "work")
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    node = os.environ.get("SLURMD_NODENAME", socket.gethostname())

    rows = DISPATCH[args.shard](repo, work, job_id, node)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    n_chg_seed = int((df["same_or_changed_seed_vs_two"] == "CHANGED").sum())
    n_chg_st = int((df["same_or_changed_stored_vs_two"] == "CHANGED").sum())
    print(
        f"O3_SHARD_OK shard={args.shard} tag={SHARD_TAGS[args.shard]} rows={len(df)} "
        f"changed_seed_vs_two={n_chg_seed} changed_stored_vs_two={n_chg_st} "
        f"node={node} job={job_id} sec={time.time()-t0:.1f}"
    )


if __name__ == "__main__":
    main()
