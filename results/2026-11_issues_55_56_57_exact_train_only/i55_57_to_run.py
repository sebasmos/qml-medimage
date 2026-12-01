#!/usr/bin/env python
"""
i55_57_to_run.py -- results/2026-11_issues_55_56_57_exact_train_only (GAP-10e):
Issues 55, 56, and 57 exact F1 design with train-only MinMax scaling.

Imports results/2026-11_issues_55_56_57_exact/run.py unchanged via importlib.util and
changes ONLY the MinMax fit to train-only without test-angle clipping:
  1. qd.data_prepare_cv(..., fix_leakage=True, pi_angles=False)
  2. project() line 248: MinMaxScaler(-1, 1).fit(P_fit) on training/inner-fit rows only
Also generates matched train-only baselines_to.csv for validity.csv.
"""
import argparse
import glob
import importlib.util
import json
import os
import socket
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
I55_DIR = os.path.join(REPO, "results", "2026-11_issues_55_56_57_exact")
RV2_DIR = os.path.join(REPO, "results", "2026-11_rerun_v2")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("i55_orig", os.path.join(I55_DIR, "run.py"))
i55 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(i55)

_proc_spec = importlib.util.spec_from_file_location("qve_process_to", os.path.join(REPO, "qve", "process.py"))
_proc_mod = importlib.util.module_from_spec(_proc_spec)
_proc_spec.loader.exec_module(_proc_mod)

_RANGE = {}


def _record_range(Fte):
    n_out = int((np.abs(Fte) > 1.0).any(axis=1).sum())
    mx = float(np.abs(Fte).max())
    _RANGE["test_rows_outside_range"] = max(n_out, _RANGE.get("test_rows_outside_range", 0))
    _RANGE["max_abs_test_angle"] = max(mx, _RANGE.get("max_abs_test_angle", 0.0))


def _data_prepare_cv_to(n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=False, svd_solver="full", random_state=0):
    Ftr, Fte = _proc_mod.data_prepare_cv(
        n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=pi_angles, svd_solver=svd_solver, random_state=random_state
    )
    if int(n_dim) == int(_RANGE.get("target_q", n_dim)):
        _record_range(Fte)
    return Ftr, Fte


i55.qd.data_prepare_cv = _data_prepare_cv_to


def project_train_only(kind, q, X_fit, y_proj, X_other):
    tf, n_fit = i55.fit_projection(kind, q, X_fit, y_proj)
    P_fit, P_other = tf(X_fit), tf(X_other)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(P_fit)
    F_fit = np.asarray(mm.transform(P_fit), dtype=np.float64)
    F_other = np.asarray(mm.transform(P_other), dtype=np.float64)
    if int(q) == int(_RANGE.get("target_q", q)):
        _record_range(F_other)
    return F_fit, F_other, P_fit, n_fit


i55.project = project_train_only


def _worker_paths(_i):
    import qml_exact
    import qml_exact.data
    return {"qml_exact": os.path.realpath(qml_exact.__file__), "qml_exact.data": os.path.realpath(qml_exact.data.__file__)}


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "i55_57_to_run.py": os.path.realpath(__file__),
        "i55.run.py": os.path.realpath(i55.__file__),
        "qml_exact.data": os.path.realpath(i55.qd.__file__),
        "qml_exact.kernels": os.path.realpath(i55.qk.__file__),
        "qml_exact.geometry": os.path.realpath(i55.qg.__file__),
        "qml_exact.svm": os.path.realpath(i55.qs.__file__),
        "qve.process": os.path.realpath(_proc_mod.__file__),
    }
    for k, p in checked.items():
        if not p.startswith(prefix):
            raise RuntimeError(f"Clean-export import failed for {k}: {p} not under {root}")
    for name, mod in list(sys.modules.items()):
        mf = getattr(mod, "__file__", None)
        if mf and "QML-MedImage-draft" in os.path.realpath(mf) and not os.path.realpath(mf).startswith(prefix):
            raise RuntimeError(f"Clean-export sys.modules leak [{name}]: {os.path.realpath(mf)}")
    for wp in Parallel(n_jobs=2, backend="loky")(delayed(_worker_paths)(i) for i in range(2)):
        for k, p in wp.items():
            if not p.startswith(prefix):
                raise RuntimeError(f"Clean-export loky leak [{k}]: {p}")
    print(f"clean_export_import_check=PASS export_root={root}", flush=True)


def run_orig_task(orig_t, parts_dir, qs_list=None):
    issue = i55.ISSUES[orig_t // 20]
    model = i55.MODELS[(orig_t % 20) // 10]
    seed = orig_t % 10
    qs_use = qs_list if qs_list is not None else i55.QS
    missing_qs = [
        q for q in qs_use
        if not os.path.exists(os.path.join(parts_dir, f"i{issue}", f"{i55.LABEL[model]}_s{seed}_q{q}.json"))
    ]
    if not missing_qs:
        print(f"skip (all done): i{issue} {i55.LABEL[model]} s{seed}", flush=True)
        return
    host = socket.gethostname()
    X, y = i55.load(model, seed)
    for q in qs_use:
        path = os.path.join(parts_dir, f"i{issue}", f"{i55.LABEL[model]}_s{seed}_q{q}.json")
        if os.path.exists(path):
            print(f"skip (exists): {path}", flush=True)
            continue
        _RANGE.clear()
        _RANGE["target_q"] = int(q)
        i55.run_units(issue, model, seed, [q], X, y, parts_dir)
        obj = json.load(open(path, encoding="utf-8"))
        obj["prep"] = "train_only"
        obj["slurm_node"] = host
        obj["test_rows_outside_range"] = _RANGE.get("test_rows_outside_range", 0)
        obj["max_abs_test_angle"] = _RANGE.get("max_abs_test_angle", None)
        i55.write_part(path, obj)


def run_baselines(out_parts, out_csv, n_jobs, seeds_str="0-9"):
    rspec = importlib.util.spec_from_file_location("rv2_orig", os.path.join(RV2_DIR, "run.py"))
    rv2 = importlib.util.module_from_spec(rspec)
    rspec.loader.exec_module(rv2)
    rv2.data.data_prepare_cv = _data_prepare_cv_to
    os.makedirs(out_parts, exist_ok=True)
    host = socket.gethostname()
    seeds = rv2.data.parse_seeds(seeds_str)
    for m in ["medsiglip-v2", "rad-dino"]:
        for q in i55.QS:
            dest = os.path.join(out_parts, f"{m}_q{q}.csv")
            if not os.path.exists(dest):
                df = rv2.run_cell(m, q, seeds, out_parts, n_jobs)
                df["prep"] = "train_only"
                df["slurm_node"] = host
                tmp = dest + f".tmp{os.getpid()}"
                df.to_csv(tmp, index=False)
                os.replace(tmp, dest)
    all_df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out_parts, "*_q*.csv")))], ignore_index=True)
    tmp = out_csv + f".tmp{os.getpid()}"
    all_df.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    print(f"wrote {out_csv} ({len(all_df)} rows) host={host}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, help="0..11 packed tasks (5 orig tasks = 20 JSON units each)")
    ap.add_argument("--orig-task", type=int, help="0..59 single original task (4 JSON units)")
    ap.add_argument("--smoke", action="store_true", help="selfcheck + q=4 seed=0 for rad-dino across all 3 issues into smoke/")
    ap.add_argument("--clean-export-seed0", action="store_true", help="run all 24 seed-0 units across all 3 issues x 2 encoders x 4 q")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out-baselines-parts", default=os.path.join(HERE, "parts_baselines"))
    ap.add_argument("--out-baselines", default=os.path.join(HERE, "baselines_to.csv"))
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    i55.NCPU = max(1, a.n_jobs)
    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if a.baselines_only:
        run_baselines(a.out_baselines_parts, a.out_baselines, a.n_jobs, a.seeds)
        return

    if a.smoke:
        smk_dir = os.path.join(HERE, "smoke")
        os.makedirs(smk_dir, exist_ok=True)
        X, y = i55.load("rad-dino", 0)
        i55.selfcheck(X, y, "rad-dino", 0, smk_dir)
        sc = json.load(open(os.path.join(smk_dir, "selfcheck.json"), encoding="utf-8"))
        assert sc["pca_projection_maxdiff_vs_split_and_prepare"] < 1e-9, sc
        for orig_t in (10, 30, 50):
            run_orig_task(orig_t, smk_dir, qs_list=[4])
        print(f"smoke=PASS host={socket.gethostname()}", flush=True)
        return

    if a.clean_export_seed0:
        for orig_t in (0, 10, 20, 30, 40, 50):
            run_orig_task(orig_t, a.parts)
    elif a.task is not None:
        if not (0 <= a.task < 12):
            raise SystemExit(f"Invalid --task {a.task} (expected 0..11)")
        for orig_t in range(a.task * 5, (a.task + 1) * 5):
            run_orig_task(orig_t, a.parts)
    elif a.orig_task is not None:
        run_orig_task(a.orig_task, a.parts)
    else:
        raise SystemExit("Specify --task, --orig-task, --smoke, --clean-export-seed0, or --baselines-only")
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
