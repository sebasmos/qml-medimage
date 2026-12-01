#!/usr/bin/env python
"""
tk_to_clean_export.py -- Path-scoped git-archive 10% cross-node clean-export check for GAP-10g
(seed 0 across 8 main + 6 null + 4 layer-2 = 18/180 runs + seed 0 baselines).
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
WORK_BASE = os.path.join(REPO, "work", "gap10_clean_export", "10g_kta")
PARTS_CE = os.path.join(WORK_BASE, "parts_ce")
BASE_CE_PARTS = os.path.join(WORK_BASE, "parts_baselines_ce")
BASE_CE_CSV = os.path.join(WORK_BASE, "baselines_ce_s0.csv")
PY = "/home/sebasmos/.conda/envs/qml-medimage/bin/python"

ARCHIVE_PATHS = [
    "qml_exact",
    "qve",
    "results/2026-11_method_trained_kernel/run.py",
    "results/2026-11_rerun_v2/run.py",
    "results/2026-11_method_trained_kernel_train_only/tk_to_run.py",
]


def run_slice(slice_id, commit, n_jobs):
    os.makedirs(PARTS_CE, exist_ok=True)
    os.makedirs(BASE_CE_PARTS, exist_ok=True)
    exp_dir = os.path.join(WORK_BASE, f"export_s{slice_id}_{os.getpid()}")
    if os.path.exists(exp_dir):
        shutil.rmtree(exp_dir)
    os.makedirs(exp_dir, exist_ok=True)
    try:
        cmd_arc = f"git -C {REPO} archive {commit} -- {' '.join(ARCHIVE_PATHS)} | tar -x -C {exp_dir}"
        subprocess.run(cmd_arc, shell=True, check=True)
        n_files = sum(len(fs) for _, _, fs in os.walk(exp_dir))
        print(f"Unpacked path-scoped archive ({commit}) -> {exp_dir} ({n_files} files)", flush=True)
        runner = os.path.join(exp_dir, "results", "2026-11_method_trained_kernel_train_only", "tk_to_run.py")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        if slice_id == 0:
            # 2 q=16 main seed-0 runs
            for m in ("medsiglip-v2", "rad-dino"):
                subprocess.run(
                    [PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--model", m, "--q", "16", "--seeds", "0-0", "--out", PARTS_CE, "--n_jobs", str(n_jobs)],
                    check=True,
                    env=env,
                cwd=exp_dir,
                )
        elif slice_id == 1:
            # remaining 16 seed-0 runs (6 main q<=11 + 6 null + 4 layer2) + seed-0 baselines
            for m in ("medsiglip-v2", "rad-dino"):
                for q in (4, 8, 11):
                    subprocess.run([PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--model", m, "--q", str(q), "--seeds", "0-0", "--out", PARTS_CE, "--n_jobs", str(n_jobs)], check=True, env=env, cwd=exp_dir)
                    subprocess.run([PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--model", m, "--q", str(q), "--seeds", "0-0", "--null", "--out", PARTS_CE, "--n_jobs", str(n_jobs)], check=True, env=env, cwd=exp_dir)
                for q in (8, 11):
                    subprocess.run([PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--model", m, "--q", str(q), "--seeds", "0-0", "--layer2", "--out", PARTS_CE, "--n_jobs", str(n_jobs)], check=True, env=env, cwd=exp_dir)
            subprocess.run(
                [PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--baselines-only", "--seeds", "0-0", "--out-baselines-parts", BASE_CE_PARTS, "--out-baselines", BASE_CE_CSV, "--n_jobs", str(n_jobs)],
                check=True,
                env=env,
                cwd=exp_dir,
            )
    finally:
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir)
            print(f"Cleaned temporary export dir {exp_dir}", flush=True)


def verify(commit):
    prod_parts = os.path.join(HERE, "parts")
    s0_files = sorted(glob.glob(os.path.join(prod_parts, "*_s0.csv")))
    assert len(s0_files) == 18, f"Expected 18 seed-0 prod files, got {len(s0_files)}"

    rows = []
    prod_nodes, clean_nodes = set(), set()
    f1_diffs, auc_diffs = [], []
    for pf in s0_files:
        bn = os.path.basename(pf)
        cf = os.path.join(PARTS_CE, bn)
        assert os.path.exists(cf), f"Missing clean-export file {cf}"
        dp = pd.read_csv(pf, keep_default_na=False)
        dc = pd.read_csv(cf, keep_default_na=False)
        pnode = str(dp["slurm_node"].iloc[0])
        cnode = str(dc["slurm_node"].iloc[0])
        prod_nodes.add(pnode)
        clean_nodes.add(cnode)
        assert pnode != cnode, f"Node collision on {bn}: {pnode} == {cnode}"
        df1 = abs(float(dp["trained_test_f1"].iloc[0]) - float(dc["trained_test_f1"].iloc[0]))
        dauc = abs(float(dp["trained_auc_decision"].iloc[0]) - float(dc["trained_auc_decision"].iloc[0]))
        df1_u = abs(float(dp["untrained_test_f1"].iloc[0]) - float(dc["untrained_test_f1"].iloc[0]))
        f1_diffs.append(df1)
        auc_diffs.append(dauc)
        rows.append({
            "file": bn,
            "variant": str(dp["variant"].iloc[0]),
            "model": str(dp["model"].iloc[0]),
            "q": int(dp["q"].iloc[0]),
            "seed": 0,
            "prod_node": pnode,
            "clean_node": cnode,
            "disjoint_node": pnode != cnode,
            "abs_diff_trained_f1": df1,
            "abs_diff_trained_auc": dauc,
            "abs_diff_untrained_f1": df1_u,
        })

    chk_df = pd.DataFrame(rows)
    chk_df.to_csv(os.path.join(HERE, "clean_export_check.csv"), index=False)

    # Substituted verdict check across all 40 comparison rows
    sub_dir = os.path.join(WORK_BASE, f"sub_verify_{os.getpid()}")
    os.makedirs(os.path.join(sub_dir, "parts"), exist_ok=True)
    try:
        for f in glob.glob(os.path.join(prod_parts, "*.csv")):
            bn = os.path.basename(f)
            src = os.path.join(PARTS_CE, bn) if bn.endswith("_s0.csv") else f
            shutil.copy2(src, os.path.join(sub_dir, "parts", bn))
        b_prod = pd.read_csv(os.path.join(HERE, "baselines_to.csv"))
        b_ce = pd.read_csv(BASE_CE_CSV)
        b_sub = pd.concat([b_prod[b_prod["seed"] != 0], b_ce[b_ce["seed"] == 0]], ignore_index=True)
        b_sub_path = os.path.join(sub_dir, "baselines_sub.csv")
        b_sub.to_csv(b_sub_path, index=False)

        import importlib.util
        spec = importlib.util.spec_from_file_location("tk_orig", os.path.join(REPO, "results", "2026-11_method_trained_kernel", "run.py"))
        tk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tk)
        tk.BASELINE_CSV = b_sub_path

        def load_parts_fixed(pdir, variant):
            fs = sorted(glob.glob(os.path.join(pdir, f"{variant}_*_q*_s*.csv")))
            df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs], ignore_index=True) if fs else pd.DataFrame()
            if len(df):
                df = df[df.variant == variant].reset_index(drop=True)
                for c in df.columns:
                    if c not in ("variant", "model", "positive_class", "source_file", "prep", "slurm_node"):
                        df[c] = pd.to_numeric(df[c])
            return df

        tk.load_parts = load_parts_fixed
        tk.aggregate(os.path.join(sub_dir, "parts"), sub_dir)
        comp_sub = pd.read_csv(os.path.join(sub_dir, "comparison.csv"))
    finally:
        shutil.rmtree(sub_dir, ignore_errors=True)

    from tk_to_aggregate import holm, verdict_two_sided
    comp_prod = pd.read_csv(os.path.join(HERE, "comparison.csv")).sort_values(["reference", "model", "q"]).reset_index(drop=True)
    comp_sub = comp_sub.sort_values(["reference", "model", "q"]).reset_index(drop=True)
    for df in (comp_prod, comp_sub):
        df["p_holm_8"] = np.nan
        for _, idx in df.groupby("reference").groups.items():
            df.loc[idx, "p_holm_8"] = holm(df.loc[idx, "p_signflip_two_sided"].values)
        df["vh"] = [verdict_two_sided(r.delta_mean, r.p_holm_8) for r in df.itertuples()]

    m_sub = int((comp_prod["vh"] != comp_sub["vh"]).sum())
    mean_f1 = float(np.mean(f1_diffs))
    max_f1 = float(np.max(f1_diffs))
    mean_auc = float(np.mean(auc_diffs))
    max_auc = float(np.max(auc_diffs))
    disjoint = bool(chk_df["disjoint_node"].all())
    reproduced = bool(disjoint and m_sub == 0 and mean_f1 <= 0.0042 and mean_auc <= 0.0042)

    summary = {
        "experiment": "2026-11_method_trained_kernel_train_only",
        "export_commit": commit,
        "units_checked": int(len(chk_df)),
        "total_units": 180,
        "fraction_checked": 0.10,
        "prod_nodes": sorted(prod_nodes),
        "clean_nodes": sorted(clean_nodes),
        "strictly_disjoint_nodes": disjoint,
        "mean_abs_diff_f1": mean_f1,
        "max_abs_diff_f1": max_f1,
        "mean_abs_diff_auc": mean_auc,
        "max_abs_diff_auc": max_auc,
        "tolerance_f1_auc": 0.0042,
        "substituted_holm_mismatches": m_sub,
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
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    if a.slice is not None:
        run_slice(a.slice, a.commit, a.n_jobs)
    if a.verify:
        verify(a.commit)


if __name__ == "__main__":
    main()
