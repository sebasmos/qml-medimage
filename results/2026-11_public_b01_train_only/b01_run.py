#!/usr/bin/env python
"""
b01_run.py -- results/2026-11_public_b01_train_only: public non-medical B01 (DYRK1A + FMNIST,
1,200 units) and B01b controls (C12 + C7m on FMNIST q=64, 200 units) with train-only MinMax
scaling (fix_leakage=True, test angles unclipped). Design and rule: RUNBOOK.md.

  python b01_run.py --task-index 0           one bundled task (0..35)
  python b01_run.py --mode b01 --model dyrk1a --q 8 --planted none --seeds 0
  python b01_run.py --mode b01b --ctrl c12 --seeds 0
  python b01_run.py --clean-export-group 0 --out-root <dir> --assert-export-root <root>
"""
import argparse
import importlib.util
import os
import socket
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
HK_DIR = os.path.join(REPO, "results", "2026-11_method_hybrid_kernels_pqk")

if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)
if HK_DIR not in sys.path:
    sys.path.insert(1, HK_DIR)

# Pre-import qml_exact strictly from REPO BEFORE loading HK modules
from qml_exact import data, geometry, kernels, stats  # noqa: E402

import run_b  # noqa: E402
import run_b_public  # noqa: E402  (patches run_b.load_xy = load_xy_public)
run_b_public.FM = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/r5_datasets/fmnist.npz"
import run_c12  # noqa: E402
import run_c7m  # noqa: E402

_RANGE = {}


def prepare_features_train_only(q, X_tr, X_te):
    """One-line MinMax change: fix_leakage=True, pi_angles=False, test angles strictly unclipped."""
    F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    if not _RANGE:
        _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
        _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
        _RANGE["max_abs_train_angle"] = float(np.abs(F_tr).max())
    return F_tr, F_te


data.prepare_features = prepare_features_train_only

# 18 bundled tasks covering all 1,200 B01 + 200 B01b units (each ~10-40 min wall time)
TASKS = []
for model in ("dyrk1a", "fmnist_coat_pullover"):
    for q, pl in [(4, "none"), (8, "none"), (12, "none"), (8, "pqk")]:
        TASKS.append(("b01", model, q, pl, list(range(0, 100))))
for model in ("dyrk1a", "fmnist_coat_pullover"):
    for q, pl in [(64, "none"), (64, "pqk")]:
        TASKS.append(("b01", model, q, pl, list(range(0, 50))))
        TASKS.append(("b01", model, q, pl, list(range(50, 100))))
for ctrl in ("c12", "c7m"):
    TASKS.append(("b01b", ctrl, 64, "none", list(range(0, 100))))

CE_SEEDS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
CE_GROUPS = [
    [("b01", "dyrk1a", 4, "none"), ("b01", "dyrk1a", 8, "none"), ("b01", "dyrk1a", 12, "none"), ("b01", "dyrk1a", 8, "pqk")],
    [("b01", "dyrk1a", 64, "none"), ("b01", "dyrk1a", 64, "pqk")],
    [("b01", "fmnist_coat_pullover", 4, "none"), ("b01", "fmnist_coat_pullover", 8, "none"), ("b01", "fmnist_coat_pullover", 12, "none"), ("b01", "fmnist_coat_pullover", 8, "pqk")],
    [("b01", "fmnist_coat_pullover", 64, "none"), ("b01", "fmnist_coat_pullover", 64, "pqk"), ("b01b", "c12", 64, "none"), ("b01b", "c7m", 64, "none")],
]


def _worker_module_paths(_idx):
    import qml_exact
    import qml_exact.data
    import qml_exact.kernels
    return {
        "qml_exact": os.path.realpath(qml_exact.__file__),
        "qml_exact.data": os.path.realpath(qml_exact.data.__file__),
        "qml_exact.kernels": os.path.realpath(qml_exact.kernels.__file__),
    }


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "b01_run.py": os.path.realpath(__file__),
        "run_b.py": os.path.realpath(run_b.__file__),
        "run_b_public.py": os.path.realpath(run_b_public.__file__),
        "run_c12.py": os.path.realpath(run_c12.__file__),
        "run_c7m.py": os.path.realpath(run_c7m.__file__),
        "qml_exact.data": os.path.realpath(data.__file__),
        "qml_exact.kernels": os.path.realpath(kernels.__file__),
        "qve.process": os.path.realpath(data.data_prepare_cv.__code__.co_filename),
    }
    for label, path in checked.items():
        if not path.startswith(prefix):
            raise RuntimeError(f"Clean-export import check failed for {label}: {path} not under {root}")
    clone_marker = "QML-MedImage-draft"
    for name, mod in list(sys.modules.items()):
        mfile = getattr(mod, "__file__", None)
        if not mfile:
            continue
        rpath = os.path.realpath(mfile)
        if clone_marker in rpath and not rpath.startswith(prefix):
            raise RuntimeError(f"Clean-export leak in sys.modules[{name}]: {rpath} outside {root}")
    worker_res = Parallel(n_jobs=2, backend="loky")(delayed(_worker_module_paths)(i) for i in range(2))
    for w_idx, paths in enumerate(worker_res):
        for label, path in paths.items():
            if not path.startswith(prefix):
                raise RuntimeError(f"Clean-export loky worker {w_idx} leak for {label}: {path} not under {root}")
    print(f"clean_export_import_check=PASS export_root={root}", flush=True)


def write_atomic(df, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + f".tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


def run_b01_seeds(model, q, planted, seeds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    host = socket.gethostname()
    ns = SimpleNamespace(model=model, q=q, label="public", planted=planted, ntrain=0, draw=0, flip=0.10, out=out_dir)
    for s in seeds:
        tag = f"{model}_q{q}_public_{planted}_n0_d0_s{s}"
        p_res = os.path.join(out_dir, f"res_{tag}.csv")
        p_geo = os.path.join(out_dir, f"geo_{tag}.csv")
        if os.path.exists(p_res) and os.path.exists(p_geo):
            print(f"skip (done): {tag}", flush=True)
            continue
        _RANGE.clear()
        rows, geo = run_b.one_seed(model, q, s, ns)
        if not rows:
            raise RuntimeError(f"Degenerate unit {tag}")
        for r in rows:
            r["prep"] = "train_only"
            r["slurm_node"] = host
            r.update(_RANGE)
        for g in geo:
            g["prep"] = "train_only"
            g["slurm_node"] = host
            g.update(_RANGE)
        write_atomic(pd.DataFrame(rows), p_res)
        write_atomic(pd.DataFrame(geo), p_geo)


def run_b01b_seeds(ctrl, seeds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    host = socket.gethostname()
    mod = run_c12 if ctrl == "c12" else run_c7m
    ns = SimpleNamespace(model="fmnist_coat_pullover", q=64, label="public", ntrain=0, draw=0, out=out_dir)
    for s in seeds:
        tag = f"fmnist_coat_pullover_q64_public_n0_d0_s{s}"
        p_res = os.path.join(out_dir, f"res_{tag}.csv")
        if os.path.exists(p_res):
            print(f"skip (done): {ctrl} {tag}", flush=True)
            continue
        _RANGE.clear()
        rows = mod.one_seed("fmnist_coat_pullover", 64, s, ns)
        for r in rows:
            r["prep"] = "train_only"
            r["slurm_node"] = host
            r.update(_RANGE)
        write_atomic(pd.DataFrame(rows), p_res)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-index", type=int, help="SLURM array index 0..35")
    ap.add_argument("--mode", choices=["b01", "b01b"])
    ap.add_argument("--model", choices=["dyrk1a", "fmnist_coat_pullover"], default="dyrk1a")
    ap.add_argument("--ctrl", choices=["c12", "c7m"], default="c12")
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--planted", choices=["none", "pqk"], default="none")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out-root", default=HERE)
    ap.add_argument("--clean-export-group", type=int, help="0..3 for 10%% clean-export check")
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if a.clean_export_group is not None:
        for mode, arg1, q, pl in CE_GROUPS[a.clean_export_group]:
            if mode == "b01":
                run_b01_seeds(arg1, q, pl, CE_SEEDS, os.path.join(a.out_root, "parts_b01"))
            else:
                run_b01b_seeds(arg1, CE_SEEDS, os.path.join(a.out_root, f"parts_b01b_{arg1}"))
    elif a.task_index is not None:
        mode, arg1, q, pl, seeds = TASKS[a.task_index]
        if mode == "b01":
            run_b01_seeds(arg1, q, pl, seeds, os.path.join(a.out_root, "parts_b01"))
        else:
            run_b01b_seeds(arg1, seeds, os.path.join(a.out_root, f"parts_b01b_{arg1}"))
    else:
        seeds = data.parse_seeds(a.seeds)
        if a.mode == "b01":
            run_b01_seeds(a.model, a.q, a.planted, seeds, os.path.join(a.out_root, "parts_b01"))
        elif a.mode == "b01b":
            run_b01b_seeds(a.ctrl, seeds, os.path.join(a.out_root, f"parts_b01b_{a.ctrl}"))
        else:
            raise SystemExit("Need --task-index, --clean-export-group, or --mode")
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
