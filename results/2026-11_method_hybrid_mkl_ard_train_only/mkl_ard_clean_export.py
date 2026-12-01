#!/usr/bin/env python
"""
mkl_ard_clean_export.py -- Path-scoped git-archive 10% cross-node clean-export check for GAP-10f
(seeds 0 and 10 across 8 L55 + 6 L57 + 6 L57b cells = 40/400 seed-runs).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
HK_DIR = os.path.join(REPO, "results", "2026-11_method_hybrid_kernels_pqk")
WORK_BASE = os.path.join(REPO, "work", "gap10_clean_export", "10f_mkl_ard")
OUT_CE = os.path.join(WORK_BASE, "out_ce")
PY = "/home/sebasmos/.conda/envs/qml-medimage/bin/python"

ARCHIVE_PATHS = [
    "qml_exact",
    "qve",
    "results/2026-11_method_hybrid_kernels_pqk/run.py",
    "results/2026-11_method_hybrid_kernels_pqk/run_b.py",
    "results/2026-11_method_hybrid_kernels_pqk/pqk_mps.py",
    "results/2026-11_method_hybrid_kernels_pqk/run_r4.py",
    "results/2026-11_method_hybrid_kernels_pqk/run_r4b.py",
    "results/2026-11_method_hybrid_mkl_ard_train_only/mkl_ard_run.py",
]


def run_slice(slice_id, commit):
    os.makedirs(OUT_CE, exist_ok=True)
    exp_dir = os.path.join(WORK_BASE, f"export_s{slice_id}_{os.getpid()}")
    if os.path.exists(exp_dir):
        shutil.rmtree(exp_dir)
    os.makedirs(exp_dir, exist_ok=True)
    try:
        cmd_arc = f"git -C {REPO} archive {commit} -- {' '.join(ARCHIVE_PATHS)} | tar -x -C {exp_dir}"
        subprocess.run(cmd_arc, shell=True, check=True)
        n_files = sum(len(fs) for _, _, fs in os.walk(exp_dir))
        print(f"Unpacked path-scoped archive ({commit}) -> {exp_dir} ({n_files} files)", flush=True)
        runner = os.path.join(exp_dir, "results", "2026-11_method_hybrid_mkl_ard_train_only", "mkl_ard_run.py")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--clean-export-slice", str(slice_id), "--out-base", OUT_CE],
            check=True,
            env=env,
        )
    finally:
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir)
            print(f"Cleaned temporary export dir {exp_dir}", flush=True)


def verify(commit):
    rows = []
    prod_nodes, clean_nodes = set(), set()
    auc_diffs, f1_diffs = [], []

    # Exclude tree learners (gb, rf, bar_cvsel) from deterministic tolerance check per stored RUNBOOK,
    # and check all kernel/MKL/ARD methods used in L55, L57, L57b!
    tree_exclude = {"gb", "rf", "bar_cvsel"}

    for mode, qs in [("l55", (4, 8, 12, 64)), ("l57", (4, 8, 12)), ("l57b", (4, 8, 12))]:
        for m in ("medsiglip-448-v2", "rad-dino"):
            for q in qs:
                for s in (0, 10):
                    bn = f"res_{m}_q{q}_insurance_none_n0_d0_s{s}.csv"
                    pf = os.path.join(HERE, f"parts_{mode}", bn)
                    cf = os.path.join(OUT_CE, f"parts_{mode}", bn)
                    assert os.path.exists(pf) and os.path.exists(cf), f"Missing {mode}/{bn}"
                    dp = pd.read_csv(pf)
                    dc = pd.read_csv(cf)
                    pnode = str(dp["slurm_node"].iloc[0])
                    cnode = str(dc["slurm_node"].iloc[0])
                    prod_nodes.add(pnode)
                    clean_nodes.add(cnode)
                    assert pnode != cnode, f"Node collision on {mode}/{bn}: {pnode} == {cnode}"

                    dp_k = dp[~dp["method"].isin(tree_exclude)]
                    dc_k = dc[~dc["method"].isin(tree_exclude)]
                    mg = dp_k.merge(dc_k, on=["model", "q", "seed", "method"], suffixes=("_p", "_c"))
                    dauc = (mg["auc_p"] - mg["auc_c"]).abs()
                    df1 = (mg["f1_p"] - mg["f1_c"]).abs()
                    auc_diffs.extend(dauc.tolist())
                    f1_diffs.extend(df1.tolist())
                    rows.append({
                        "mode": mode,
                        "model": m,
                        "q": q,
                        "seed": s,
                        "prod_node": pnode,
                        "clean_node": cnode,
                        "disjoint_node": pnode != cnode,
                        "n_methods_checked": int(len(mg)),
                        "mean_abs_diff_auc": float(dauc.mean()),
                        "max_abs_diff_auc": float(dauc.max()),
                        "mean_abs_diff_f1": float(df1.mean()),
                        "max_abs_diff_f1": float(df1.max()),
                    })

    chk_df = pd.DataFrame(rows)
    assert len(chk_df) == 40
    chk_df.to_csv(os.path.join(HERE, "clean_export_check.csv"), index=False)

    # Substituted verdict check across all 92 contrast rows (l55 + l57 + l57b)
    sub_dir = os.path.join(WORK_BASE, f"sub_verify_{os.getpid()}")
    try:
        for mode in ("l55", "l57", "l57b"):
            os.makedirs(os.path.join(sub_dir, f"parts_{mode}"), exist_ok=True)
            for f in glob.glob(os.path.join(HERE, f"parts_{mode}", "res_*.csv")):
                bn = os.path.basename(f)
                ce_cand = os.path.join(OUT_CE, f"parts_{mode}", bn)
                src = ce_cand if (bn.endswith("_s0.csv") or bn.endswith("_s10.csv")) else f
                shutil.copy2(src, os.path.join(sub_dir, f"parts_{mode}", bn))

        if HK_DIR not in sys.path:
            sys.path.insert(0, HK_DIR)
        import aggregate_r4 as A
        import aggregate_r4b as AB
        cwd0 = os.getcwd()
        try:
            os.chdir(sub_dir)
            A.B = A.load(os.path.join(HK_DIR, "parts_m22b"))
            A.row_l55()
            A.row_l57()
            AB.row_l57b()
        finally:
            os.chdir(cwd0)

        m_sub = 0
        for sub in ("l55", "l57", "l57b"):
            tp = pd.read_csv(os.path.join(HERE, f"{sub}_cells.csv")).sort_values(["contrast", "model", "cell"]).reset_index(drop=True)
            ts = pd.read_csv(os.path.join(sub_dir, f"{sub}_cells.csv")).sort_values(["contrast", "model", "cell"]).reset_index(drop=True)
            m_sub += int((tp["cls"] != ts["cls"]).sum())
    finally:
        shutil.rmtree(sub_dir, ignore_errors=True)

    mean_auc = float(np.mean(auc_diffs))
    max_auc = float(np.max(auc_diffs))
    mean_f1 = float(np.mean(f1_diffs))
    max_f1 = float(np.max(f1_diffs))
    disjoint = bool(chk_df["disjoint_node"].all())
    reproduced = bool(disjoint and m_sub == 0 and mean_auc <= 0.0042 and mean_f1 <= 0.0042)

    summary = {
        "experiment": "2026-11_method_hybrid_mkl_ard_train_only",
        "export_commit": commit,
        "units_checked": 40,
        "total_units": 400,
        "fraction_checked": 0.10,
        "prod_nodes": sorted(prod_nodes),
        "clean_nodes": sorted(clean_nodes),
        "strictly_disjoint_nodes": disjoint,
        "mean_abs_diff_auc": mean_auc,
        "max_abs_diff_auc": max_auc,
        "mean_abs_diff_f1": mean_f1,
        "max_abs_diff_f1": max_f1,
        "tolerance_auc_f1": 0.0042,
        "substituted_cls_mismatches": m_sub,
        "verdict": "REPRODUCED" if reproduced else "FAILED",
    }
    with open(os.path.join(HERE, "clean_export_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(HERE, "export_commit.txt"), "w", encoding="utf-8") as f:
        f.write(commit + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not reproduced:
        raise SystemExit("Clean-export verification FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", type=int, choices=[0, 1])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    if a.slice is not None:
        run_slice(a.slice, a.commit)
    if a.verify:
        verify(a.commit)


if __name__ == "__main__":
    main()
