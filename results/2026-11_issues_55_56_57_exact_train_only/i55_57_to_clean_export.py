#!/usr/bin/env python
"""
i55_57_to_clean_export.py -- Path-scoped git-archive 10% cross-node clean-export check for GAP-10e
(seed 0 across 3 issues x 2 encoders x 4 q = 24/240 JSON units).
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
T_DIR = os.path.join(REPO, "results", "2026-11_issues_55_56_57_exact")
WORK_BASE = os.path.join(REPO, "work", "gap10_clean_export", "10e_i55_57")
PARTS_CE = os.path.join(WORK_BASE, "parts_ce")
PY = "/home/sebasmos/.conda/envs/qml-medimage/bin/python"

ARCHIVE_PATHS = [
    "qml_exact",
    "qve",
    "results/2026-11_issues_55_56_57_exact/run.py",
    "results/2026-11_issues_55_56_57_exact/aggregate.py",
    "results/2026-11_rerun_v2/run.py",
    "results/2026-11_issues_55_56_57_exact_train_only/i55_57_to_run.py",
]


def run_slice(slice_id, commit, n_jobs):
    os.makedirs(PARTS_CE, exist_ok=True)
    exp_dir = os.path.join(WORK_BASE, f"export_s{slice_id}_{os.getpid()}")
    if os.path.exists(exp_dir):
        shutil.rmtree(exp_dir)
    os.makedirs(exp_dir, exist_ok=True)
    try:
        cmd_arc = f"git -C {REPO} archive {commit} -- {' '.join(ARCHIVE_PATHS)} | tar -x -C {exp_dir}"
        subprocess.run(cmd_arc, shell=True, check=True)
        n_files = sum(len(fs) for _, _, fs in os.walk(exp_dir))
        print(f"Unpacked path-scoped archive ({commit}) -> {exp_dir} ({n_files} files)", flush=True)
        runner = os.path.join(exp_dir, "results", "2026-11_issues_55_56_57_exact_train_only", "i55_57_to_run.py")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        orig_tasks = (0, 20, 40) if slice_id == 0 else (10, 30, 50)
        for ot in orig_tasks:
            subprocess.run(
                [PY, "-B", "-u", runner, "--assert-export-root", exp_dir, "--orig-task", str(ot), "--parts", PARTS_CE, "--n_jobs", str(n_jobs)],
                check=True,
                env=env,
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

    for iss in (55, 56, 57):
        for m in ("medsiglip-448-v2", "rad-dino"):
            for q in (4, 8, 11, 16):
                bn = f"{m}_s0_q{q}.json"
                pf = os.path.join(prod_parts, f"i{iss}", bn)
                cf = os.path.join(PARTS_CE, f"i{iss}", bn)
                assert os.path.exists(pf) and os.path.exists(cf), f"Missing i{iss}/{bn}"
                op = json.load(open(pf, encoding="utf-8"))
                oc = json.load(open(cf, encoding="utf-8"))
                pnode = str(op["slurm_node"])
                cnode = str(oc["slurm_node"])
                prod_nodes.add(pnode)
                clean_nodes.add(cnode)
                assert pnode != cnode, f"Node collision on i{iss}/{bn}: {pnode} == {cnode}"

                dp = pd.DataFrame(op["rows"])
                dc = pd.DataFrame(oc["rows"])
                keys = ["method", "beta"] if iss == 55 else (["projection", "method"] if iss == 56 else ["method"])
                mg = dp.merge(dc, on=keys, suffixes=("_p", "_c"))
                df1 = (mg["f1_p"] - mg["f1_c"]).abs()
                dauc = (mg["auc_p"] - mg["auc_c"]).abs()
                f1_diffs.extend(df1.tolist())
                auc_diffs.extend(dauc.tolist())
                rows.append({
                    "issue": iss,
                    "model": m,
                    "q": q,
                    "seed": 0,
                    "prod_node": pnode,
                    "clean_node": cnode,
                    "disjoint_node": pnode != cnode,
                    "n_rows": int(len(mg)),
                    "mean_abs_diff_f1": float(df1.mean()),
                    "max_abs_diff_f1": float(df1.max()),
                    "mean_abs_diff_auc": float(dauc.mean()),
                    "max_abs_diff_auc": float(dauc.max()),
                })

    chk_df = pd.DataFrame(rows)
    assert len(chk_df) == 24
    chk_df.to_csv(os.path.join(HERE, "clean_export_check.csv"), index=False)

    # Substituted verdict check across all 3 issues
    sub_dir = os.path.join(WORK_BASE, f"sub_verify_{os.getpid()}")
    try:
        for iss in (55, 56, 57):
            os.makedirs(os.path.join(sub_dir, "parts", f"i{iss}"), exist_ok=True)
            for f in glob.glob(os.path.join(prod_parts, f"i{iss}", "*.json")):
                bn = os.path.basename(f)
                src = os.path.join(PARTS_CE, f"i{iss}", bn) if "_s0_" in bn else f
                shutil.copy2(src, os.path.join(sub_dir, "parts", f"i{iss}", bn))

        import importlib.util
        spec = importlib.util.spec_from_file_location("i55_agg_orig", os.path.join(T_DIR, "aggregate.py"))
        ag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ag)
        ag.V2 = os.path.join(HERE, "baselines_to.csv")
        ag.qst.paired_bootstrap = _vec_paired_bootstrap
        T = {}
        ag.agg55(os.path.join(sub_dir, "parts"), sub_dir, T)
        ag.agg56(os.path.join(sub_dir, "parts"), sub_dir, T)
        ag.agg57(os.path.join(sub_dir, "parts"), sub_dir, T)

        from i55_57_to_aggregate import outcome_codes
        oc_prod = outcome_codes(
            pd.read_csv(os.path.join(HERE, "i55_contrasts.csv")),
            pd.read_csv(os.path.join(HERE, "i55_weights_table.csv")),
            pd.read_csv(os.path.join(HERE, "i56_contrasts.csv")),
            pd.read_csv(os.path.join(HERE, "i57_contrasts.csv")),
        )
        oc_sub = outcome_codes(
            pd.read_csv(os.path.join(sub_dir, "i55_contrasts.csv")),
            pd.read_csv(os.path.join(sub_dir, "i55_weights_table.csv")),
            pd.read_csv(os.path.join(sub_dir, "i56_contrasts.csv")),
            pd.read_csv(os.path.join(sub_dir, "i57_contrasts.csv")),
        )
        m_out = sum(1 for k in oc_prod if oc_prod[k] != oc_sub[k])

        m_prim = 0
        for fn in ("i55_contrasts.csv", "i56_contrasts.csv", "i57_contrasts.csv"):
            cp = pd.read_csv(os.path.join(HERE, fn))
            cs = pd.read_csv(os.path.join(sub_dir, fn))
            cp = cp[cp.metric == "f1"].sort_values(["variant", "contrast", "model", "cell"]).reset_index(drop=True)
            cs = cs[cs.metric == "f1"].sort_values(["variant", "contrast", "model", "cell"]).reset_index(drop=True)
            dp_dir = [v if v in ("ahead", "behind") else "ns" for v in cp["verdict"]]
            ds_dir = [v if v in ("ahead", "behind") else "ns" for v in cs["verdict"]]
            m_prim += sum(a != b for a, b in zip(dp_dir, ds_dir))
    finally:
        shutil.rmtree(sub_dir, ignore_errors=True)

    mean_f1 = float(np.mean(f1_diffs))
    max_f1 = float(np.max(f1_diffs))
    mean_auc = float(np.mean(auc_diffs))
    max_auc = float(np.max(auc_diffs))
    disjoint = bool(chk_df["disjoint_node"].all())
    reproduced = bool(disjoint and m_out == 0 and m_prim == 0 and mean_f1 <= 0.0042 and mean_auc <= 0.0042)

    summary = {
        "experiment": "2026-11_issues_55_56_57_exact_train_only",
        "export_commit": commit,
        "units_checked": 24,
        "total_units": 240,
        "fraction_checked": 0.10,
        "prod_nodes": sorted(prod_nodes),
        "clean_nodes": sorted(clean_nodes),
        "strictly_disjoint_nodes": disjoint,
        "mean_abs_diff_f1": mean_f1,
        "max_abs_diff_f1": max_f1,
        "mean_abs_diff_auc": mean_auc,
        "max_abs_diff_auc": max_auc,
        "tolerance_f1_auc": 0.0042,
        "substituted_outcome_mismatches": m_out,
        "substituted_primary_mismatches": m_prim,
        "verdict": "REPRODUCED" if reproduced else "FAILED",
    }
    with open(os.path.join(HERE, "clean_export_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(HERE, "export_commit.txt"), "w", encoding="utf-8") as f:
        f.write(commit + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not reproduced:
        raise SystemExit("Clean-export verification FAILED")



def _vec_paired_bootstrap(a, b, n_iters=10000, rng=None):
    if rng is None:
        rng = np.random.RandomState(42)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    deltas = a - b
    idx = rng.randint(0, n, size=(n_iters, n))
    boot = (a[idx] - b[idx]).mean(axis=1)
    return {
        "delta_mean": float(np.mean(deltas)),
        "delta_std": float(np.std(deltas, ddof=1)) if n > 1 else float("nan"),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
    }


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
