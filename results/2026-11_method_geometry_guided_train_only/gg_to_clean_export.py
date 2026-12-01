#!/usr/bin/env python
"""
gg_to_clean_export.py -- Path-scoped git-archive 10% cross-node clean-export check for GAP-10h
(seed 0 across all 10 (encoder, q) cells = 10/100 units + seed 0 baselines).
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
WORK_BASE = os.path.join(REPO, "work", "gap10_clean_export", "10h_gg")
PARTS_CE = os.path.join(WORK_BASE, "parts_ce")
BASE_CE_PARTS = os.path.join(WORK_BASE, "parts_baselines_ce")
BASE_CE_CSV = os.path.join(WORK_BASE, "baselines_ce_s0.csv")
PY = "/home/sebasmos/.conda/envs/qml-medimage/bin/python"

ARCHIVE_PATHS = [
    "qml_exact",
    "qve",
    "results/2026-11_method_geometry_guided/run.py",
    "results/2026-11_rerun_v2/run.py",
    "results/2026-11_method_geometry_guided_train_only/gg_to_run.py",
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
        runner = os.path.join(exp_dir, "results", "2026-11_method_geometry_guided_train_only", "gg_to_run.py")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        if slice_id == 0:
            units = [("medsiglip-448-v2", 16)]
        elif slice_id == 1:
            units = [("rad-dino", 16)]
        elif slice_id == 2:
            units = [(m, q) for m in ("medsiglip-448-v2", "rad-dino") for q in (4, 6, 8, 11)]
        else:
            raise ValueError(slice_id)

        for m, q in units:
            subprocess.run(
                [PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--model", m, "--q", str(q), "--seed", "0", "--out", PARTS_CE, "--n_jobs", str(n_jobs)],
                check=True,
                env=env,
                cwd=exp_dir,
            )
        if slice_id == 2:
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
    rows = []
    prod_nodes, clean_nodes = set(), set()
    f1_diffs, auc_diffs = [], []

    for m in ("medsiglip-448-v2", "rad-dino"):
        for q in (4, 6, 8, 11, 16):
            base = f"{m}_q{q}_seed0"
            pk = pd.read_csv(os.path.join(prod_parts, base + "_kernels.csv"))
            ck = pd.read_csv(os.path.join(PARTS_CE, base + "_kernels.csv"))
            ps = pd.read_csv(os.path.join(prod_parts, base + "_selected.csv"))
            cs = pd.read_csv(os.path.join(PARTS_CE, base + "_selected.csv"))
            pnode = str(pk["slurm_node"].iloc[0])
            cnode = str(ck["slurm_node"].iloc[0])
            prod_nodes.add(pnode)
            clean_nodes.add(cnode)
            assert pnode != cnode, f"Node collision on {base}: {pnode} == {cnode}"

            mk = pk.merge(ck, on=["model", "q", "seed", "kernel"], suffixes=("_p", "_c"))
            df1_k = (mk["test_f1_p"] - mk["test_f1_c"]).abs()
            dauc_k = (mk["test_auc_p"] - mk["test_auc_c"]).abs()
            ms = ps[ps.kind.isin(["real", "bound"])].merge(cs[cs.kind.isin(["real", "bound"])], on=["model", "q", "seed", "rule", "kind"], suffixes=("_p", "_c"))
            df1_s = (ms["test_f1_p"] - ms["test_f1_c"]).abs()
            dauc_s = (ms["test_auc_p"] - ms["test_auc_c"]).abs()

            f1_diffs.extend(df1_k.tolist())
            auc_diffs.extend(dauc_k.tolist())
            rows.append({
                "model": m,
                "q": q,
                "seed": 0,
                "prod_node": pnode,
                "clean_node": cnode,
                "disjoint_node": pnode != cnode,
                "mean_abs_diff_f1_36k": float(df1_k.mean()),
                "max_abs_diff_f1_36k": float(df1_k.max()),
                "mean_abs_diff_auc_36k": float(dauc_k.mean()),
                "max_abs_diff_auc_36k": float(dauc_k.max()),
                "max_abs_diff_f1_selected": float(df1_s.max()),
                "max_abs_diff_auc_selected": float(dauc_s.max()),
            })

    chk_df = pd.DataFrame(rows)
    chk_df.to_csv(os.path.join(HERE, "clean_export_check.csv"), index=False)

    # Substituted verdict check: replace seed 0 parts + seed 0 baselines with clean-export outputs in a temp dir
    sub_dir = os.path.join(WORK_BASE, f"sub_verify_{os.getpid()}")
    os.makedirs(os.path.join(sub_dir, "parts"), exist_ok=True)
    try:
        for f in glob.glob(os.path.join(prod_parts, "*.csv")):
            bn = os.path.basename(f)
            src = os.path.join(PARTS_CE, bn) if "_seed0_" in bn else f
            shutil.copy2(src, os.path.join(sub_dir, "parts", bn))
        b_prod = pd.read_csv(os.path.join(HERE, "baselines_to.csv"))
        b_ce = pd.read_csv(BASE_CE_CSV)
        b_sub = pd.concat([b_prod[b_prod["seed"] != 0], b_ce[b_ce["seed"] == 0]], ignore_index=True)
        b_sub_path = os.path.join(sub_dir, "baselines_sub.csv")
        b_sub.to_csv(b_sub_path, index=False)

        import importlib.util
        spec = importlib.util.spec_from_file_location("gg_orig", os.path.join(REPO, "results", "2026-11_method_geometry_guided", "run.py"))
        gg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gg)
        os.environ["BASELINES"] = b_sub_path
        _, _, _, _, pst_sub = gg.aggregate(os.path.join(sub_dir, "parts"), sub_dir)
    finally:
        shutil.rmtree(sub_dir, ignore_errors=True)

    from gg_to_aggregate import holm, verdict_two_sided
    pst_prod = pd.read_csv(os.path.join(HERE, "paired_stats.csv")).sort_values(["method", "baseline", "model", "q"]).reset_index(drop=True)
    pst_sub = pst_sub.sort_values(["method", "baseline", "model", "q"]).reset_index(drop=True)
    for df in (pst_prod, pst_sub):
        df["p_holm_10"] = np.nan
        for _, idx in df.groupby(["method", "baseline"]).groups.items():
            df.loc[idx, "p_holm_10"] = holm(df.loc[idx, "p_signflip_two_sided"].values)
        df["vh"] = [verdict_two_sided(r.delta_mean, r.p_holm_10) for r in df.itertuples()]

    m_sub = int((pst_prod["vh"] != pst_sub["vh"]).sum())
    mean_f1 = float(np.mean(f1_diffs))
    max_f1 = float(np.max(f1_diffs))
    mean_auc = float(np.mean(auc_diffs))
    max_auc = float(np.max(auc_diffs))
    disjoint = bool((chk_df["disjoint_node"]).all())
    reproduced = bool(disjoint and m_sub == 0 and mean_f1 <= 0.0042 and mean_auc <= 0.0042)

    summary = {
        "experiment": "2026-11_method_geometry_guided_train_only",
        "export_commit": commit,
        "units_checked": int(len(chk_df)),
        "total_units": 100,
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
    ap.add_argument("--slice", type=int, choices=[0, 1, 2])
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
