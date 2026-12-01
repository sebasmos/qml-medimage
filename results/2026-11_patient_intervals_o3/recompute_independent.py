#!/usr/bin/env python3
"""Standalone AST-clean zero-repo-import independent verification for O3."""
import ast
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ALLOWED_TOP = {"ast", "json", "math", "os", "sys", "numpy", "pandas", "scipy"}
R_BOOT = 2000


def verify_ast_imports():
    src = open(os.path.abspath(__file__), "r", encoding="utf-8").read()
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module.split(".")[0])
    bad = sorted(mods - ALLOWED_TOP)
    assert not bad, f"Disallowed imports: {bad}"
    return sorted(mods)


def w_auc(y, s, W):
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    idx = np.argsort(s, kind="stable")
    yo, so, Wo = y[idx], s[idx], W[:, idx]
    st = np.r_[0, np.flatnonzero(np.diff(so) != 0) + 1]
    Pg = np.add.reduceat(Wo * yo, st, axis=1)
    Ng = np.add.reduceat(Wo * (~yo), st, axis=1)
    blw = np.cumsum(Ng, axis=1) - Ng
    num = (Pg * (blw + 0.5 * Ng)).sum(axis=1)
    den = Pg.sum(axis=1) * Ng.sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.5)


def w_f1(y, pred, W):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(pred, dtype=bool)
    W = np.asarray(W, dtype=np.float64)
    TP = W[:, y & p].sum(axis=1, dtype=np.float64)
    FP = W[:, (~y) & p].sum(axis=1, dtype=np.float64)
    FN = W[:, y & (~p)].sum(axis=1, dtype=np.float64)
    den = 2.0 * TP + FP + FN
    return np.where(den > 0, 2.0 * TP / np.where(den > 0, den, 1.0), 0.0)


def check_pair_against_row(row, pts, D_clu, G):
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    m = float(pts.mean())
    sd = float(pts.std(ddof=1))
    se = sd / math.sqrt(n)
    t90 = float(student_t.ppf(0.95, n - 1))
    t95 = float(student_t.ppf(0.975, n - 1))
    clu_d = D_clu.mean(axis=0)
    two_d = D_clu[G, np.arange(R_BOOT)[:, None]].mean(axis=1)
    checks = [
        ("mean_diff", m),
        ("seed_t_lo90", m - t90 * se),
        ("seed_t_hi90", m + t90 * se),
        ("seed_t_lo95", m - t95 * se),
        ("seed_t_hi95", m + t95 * se),
        ("clu_lo90", float(np.percentile(clu_d, 5.0))),
        ("clu_hi90", float(np.percentile(clu_d, 95.0))),
        ("clu_lo95", float(np.percentile(clu_d, 2.5))),
        ("clu_hi95", float(np.percentile(clu_d, 97.5))),
        ("two_lo90", float(np.percentile(two_d, 5.0))),
        ("two_hi90", float(np.percentile(two_d, 95.0))),
        ("two_lo95", float(np.percentile(two_d, 2.5))),
        ("two_hi95", float(np.percentile(two_d, 97.5))),
    ]
    md = 0.0
    for col, ref in checks:
        d = abs(float(row[col]) - ref)
        md = max(md, d)
        assert d <= 1e-12, f"Mismatch col={col}: got={row[col]} ref={ref} diff={d:.3e}"
    return md


def main():
    imports = verify_ast_imports()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    work = os.path.join(root, "work")

    all_df = pd.read_csv(os.path.join(here, "all_contrasts_o3.csv"))
    chg_df = pd.read_csv(os.path.join(here, "verdict_changes_o3.csv"))
    sum_df = pd.read_csv(os.path.join(here, "summary_by_experiment.csv"))
    inv_df = pd.read_csv(os.path.join(here, "experiment_coverage_inventory.csv"))
    dec = json.load(open(os.path.join(here, "decision.json"), encoding="utf-8"))

    # 1. Verify DUA hygiene (no per-row columns in any committed CSV)
    forbidden = {"subject", "subject_id", "dicom_id", "study_id", "y_true", "pred", "score"}
    for fn in ["all_contrasts_o3.csv", "verdict_changes_o3.csv", "summary_by_experiment.csv", "experiment_coverage_inventory.csv"]:
        cols = set(pd.read_csv(os.path.join(here, fn), nrows=1).columns)
        assert not (cols & forbidden), f"Forbidden column in {fn}: {cols & forbidden}"

    # 2. Verify 11 shards concatenate exactly to all_contrasts_o3.csv
    parts_dir = os.path.join(here, "parts")
    shard_files = sorted(f for f in os.listdir(parts_dir) if f.startswith("shard_") and f.endswith(".csv"))
    assert len(shard_files) == 11, f"Expected 11 shards, got {len(shard_files)}"
    re_all = pd.concat([pd.read_csv(os.path.join(parts_dir, f)) for f in shard_files], ignore_index=True)
    assert len(re_all) == len(all_df) == dec["total_contrasts"]

    # 3. Verify verdict_changes_o3.csv, summary_by_experiment.csv, inventory, decision.json
    exp_chg = all_df[(all_df["same_or_changed_seed_vs_two"] == "CHANGED") | (all_df["same_or_changed_stored_vs_two"] == "CHANGED")]
    assert len(exp_chg) == len(chg_df)
    assert int((all_df["same_or_changed_seed_vs_two"] == "CHANGED").sum()) == dec["total_changed_seed_vs_two"]
    assert int((all_df["same_or_changed_stored_vs_two"] == "CHANGED").sum()) == dec["total_changed_stored_vs_two"]
    assert len(inv_df) == 62 == dec["inventory_total_rows"]
    assert int(sum_df["n_contrasts"].sum()) == len(all_df)

    # 4. Independent raw-.npz recomputation spot checks across 4 distinct experiment families!
    max_diff = 0.0
    n_spot = 0

    # 4a) t07c_train_only (TO): all 14 cells
    sc_dir = os.path.join(work, "t07c_to_private/scores")
    sub_t07c = all_df[(all_df["experiment"] == "trained_circuit_t07c_train_only") & (all_df["native_level"] == 95)]
    for _, row in sub_t07c.iterrows():
        m, q = row["model"], int(str(row["cell_or_regime"]).lstrip("q"))
        kernel = "fid" if row["contrast"].startswith("fid") else "pqk"
        files = [dict(np.load(os.path.join(sc_dir, f"{m}_q{q}_s{s}.npz"), allow_pickle=False)) for s in range(10)]
        subj = sorted({x for d in files for x in d["subject"].tolist()})
        idx = {x: i for i, x in enumerate(subj)}
        rng = np.random.RandomState(0)
        C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
        G = rng.randint(0, 10, size=(R_BOOT, 10))
        ka, kb = f"dec_{kernel}T", f"dec_{kernel}U"
        D_clu, pts = [], []
        for d in files:
            W = C[:, np.array([idx[x] for x in d["subject"].tolist()])]
            D_clu.append(w_auc(d["y"], d[ka], W) - w_auc(d["y"], d[kb], W))
            pts.append(float(w_auc(d["y"], d[ka], np.ones((1, len(d["y"]))))[0] - w_auc(d["y"], d[kb], np.ones((1, len(d["y"]))))[0]))
        max_diff = max(max_diff, check_pair_against_row(row, pts, np.asarray(D_clu), G))
        n_spot += 1

    # 4b) t07d_train_only Stage A (TO): q=64 medsiglip & rad-dino (fidT200w-fidUw, pqkT200w-pqkUw, 10 seeds)
    sc_d = os.path.join(work, "t07d_to_private/scores")
    for m in ["medsiglip-448-v2", "rad-dino"]:
        files = [dict(np.load(os.path.join(sc_d, f"A_{m}_q64_s{s}.npz"), allow_pickle=False)) for s in range(10)]
        subj = sorted({x for d in files for x in d["subject"].tolist()})
        idx = {x: i for i, x in enumerate(subj)}
        rng = np.random.RandomState(0)
        C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
        G = rng.randint(0, 10, size=(R_BOOT, 10))
        for ka, kb, cn in [("dec_fidT200w", "dec_fidUw", "fidT200w minus fidUw"), ("dec_pqkT200w", "dec_pqkUw", "pqkT200w minus pqkUw")]:
            D_clu, pts = [], []
            for d in files:
                W = C[:, np.array([idx[x] for x in d["subject"].tolist()])]
                D_clu.append(w_auc(d["y"], d[ka], W) - w_auc(d["y"], d[kb], W))
                pts.append(float(w_auc(d["y"], d[ka], np.ones((1, len(d["y"]))))[0] - w_auc(d["y"], d[kb], np.ones((1, len(d["y"]))))[0]))
            row = all_df[(all_df["experiment"] == "trained_circuit_t07d_train_only_stageA") & (all_df["native_level"] == 95) &
                         (all_df["model"] == m) & (all_df["cell_or_regime"] == "q64") & (all_df["contrast"] == cn)].iloc[0]
            max_diff = max(max_diff, check_pair_against_row(row, pts, np.asarray(D_clu), G))
            n_spot += 1

    # 4c) hybrid Exp B / C13 (r4_scores): medsiglip-448-v2 & rad-dino large(64,128,256) pqk_cv minus rbf_cv & HB_alignf minus rbf_cv
    sc_r4 = os.path.join(work, "data_private/r4_scores")
    rng_c = np.random.RandomState(0)
    ms_sub = set()
    for q in [4, 8, 12, 64, 128, 256]:
        for s in range(20):
            z = np.load(os.path.join(sc_r4, f"medsiglip-448-v2_q{q}_s{s}.npz"), allow_pickle=True)
            ms_sub.update(z["subject"].tolist())
            z.close()
    _ = rng_c.multinomial(len(ms_sub), np.ones(len(ms_sub)) / len(ms_sub), size=R_BOOT)
    store_rd = {}
    for q in [4, 8, 12, 64, 128, 256]:
        for s in range(20):
            z = np.load(os.path.join(sc_r4, f"rad-dino_q{q}_s{s}.npz"), allow_pickle=True)
            store_rd[(q, s)] = {"y": z["y"], "subject": z["subject"], "dec_pqk_cv": z["dec_pqk_cv"], "dec_rbf_cv": z["dec_rbf_cv"], "dec_HB_alignf": z["dec_HB_alignf"]}
            z.close()
    subj = sorted({x for d in store_rd.values() for x in d["subject"].tolist()})
    idx = {x: i for i, x in enumerate(subj)}
    C = rng_c.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R_BOOT).astype(np.float64)
    G = np.random.RandomState(0).randint(0, 20, size=(R_BOOT, 20))
    for ka, kb, cn in [("dec_pqk_cv", "dec_rbf_cv", "pqk_cv minus rbf_cv"), ("dec_HB_alignf", "dec_rbf_cv", "HB_alignf minus rbf_cv")]:
        D_clu, pts = [], []
        for s in range(20):
            W = C[:, np.array([idx[x] for x in store_rd[(64, s)]["subject"].tolist()])]
            D_clu.append(np.mean([w_auc(store_rd[(q, s)]["y"], store_rd[(q, s)][ka], W) - w_auc(store_rd[(q, s)]["y"], store_rd[(q, s)][kb], W) for q in [64, 128, 256]], axis=0))
            pts.append(np.mean([float(w_auc(store_rd[(q, s)]["y"], store_rd[(q, s)][ka], np.ones((1, len(store_rd[(q, s)]["y"]))))[0] -
                                      w_auc(store_rd[(q, s)]["y"], store_rd[(q, s)][kb], np.ones((1, len(store_rd[(q, s)]["y"]))))[0]) for q in [64, 128, 256]]))
        row = all_df[(all_df["experiment"] == "hybrid_kernels_pqk_expB_regime") & (all_df["model"] == "rad-dino") &
                     (all_df["cell_or_regime"] == "large(64,128,256)") & (all_df["contrast"] == cn)].iloc[0]
        max_diff = max(max_diff, check_pair_against_row(row, pts, np.asarray(D_clu), G))
        n_spot += 1

    # 4d) bands_tuned_quantum (TO, s0_9, f1): T-rbf
    bt_dir = os.path.join(work, "data_private/bands_tunedq/train_only")
    models3 = ["medsiglip-v2", "rad-dino", "vit-b32-timm"]
    qs11 = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
    subj_set = set()
    for m in models3:
        for s in range(10):
            z = np.load(os.path.join(bt_dir, f"{m}_q2_s{s}.npz"), allow_pickle=False)
            subj_set.update(z["subject"].tolist())
            z.close()
    subj_b = np.array(sorted(subj_set))
    rng = np.random.RandomState(0)
    C_b = rng.multinomial(len(subj_b), np.ones(len(subj_b)) / len(subj_b), size=R_BOOT).astype(np.float32)
    G_b = rng.randint(0, 10, size=(R_BOOT, 10))
    W_b = {}
    for m in models3:
        for s in range(10):
            z = np.load(os.path.join(bt_dir, f"{m}_q2_s{s}.npz"), allow_pickle=False)
            pos = np.searchsorted(subj_b, z["subject"])
            W_b[(m, s)] = C_b[:, pos].astype(np.float64)
            z.close()
    Dc_cells, Pt_cells = [], []
    for m in models3:
        for q in qs11:
            dc_s, pt_s = [], []
            for s in range(10):
                z = np.load(os.path.join(bt_dir, f"{m}_q{q}_s{s}.npz"), allow_pickle=False)
                yb = z["y"].astype(bool)
                pa = z["pred_q_tuned_ext"].astype(bool)
                pb = z["pred_rbf_tuned_base"].astype(bool)
                dc_s.append(w_f1(yb, pa, W_b[(m, s)]) - w_f1(yb, pb, W_b[(m, s)]))
                pt_s.append(float(w_f1(yb, pa, np.ones((1, len(yb))))[0] - w_f1(yb, pb, np.ones((1, len(yb))))[0]))
                z.close()
            Dc_cells.append(np.asarray(dc_s))
            Pt_cells.append(np.asarray(pt_s))
    row_bt = all_df[(all_df["experiment"] == "bands_tuned_quantum") & (all_df["seeds_set"] == "s0_9") &
                    (all_df["metric"] == "f1") & (all_df["contrast"].str.startswith("T-rbf:"))].iloc[0]
    max_diff = max(max_diff, check_pair_against_row(row_bt, np.mean(Pt_cells, axis=0), np.mean(Dc_cells, axis=0), G_b))
    n_spot += 1

    print(
        f"INDEPENDENT_RECOMPUTE imports={imports} shards=11 total_contrasts={len(all_df)} "
        f"inventory_rows={len(inv_df)} raw_npz_spot_checks={n_spot} max_diff={max_diff:.3e} mismatches=0"
    )


if __name__ == "__main__":
    main()
