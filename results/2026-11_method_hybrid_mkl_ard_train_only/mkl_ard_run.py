#!/usr/bin/env python
"""
mkl_ard_run.py -- results/2026-11_method_hybrid_mkl_ard_train_only (GAP-10f):
learned kernel weights (L55) and per-feature bandwidths (L57, L57b) with train-only MinMax scaling.

Imports results/2026-11_method_hybrid_kernels_pqk/{run_r4.py, run_r4b.py} unchanged and
applies the exact 1-line m22b wrapper: data_prepare_cv(..., fix_leakage=True, pi_angles=False),
with test angles unclipped. Writes outputs strictly into this folder (never touching stored T).
"""
import argparse
import os
import socket
import sys
from types import SimpleNamespace

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
HK_DIR = os.path.join(REPO, "results", "2026-11_method_hybrid_kernels_pqk")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)
if HK_DIR not in sys.path:
    sys.path.insert(1, HK_DIR)

import qml_exact.data as _qdata  # noqa: E402
import run_r4 as r4  # noqa: E402
import run_r4b as r4b  # noqa: E402

_ORIG_PREP_CV = r4.data.data_prepare_cv
_ORIG_ALIGNF = r4.RB.alignf_weights
_RANGE = {}


def _data_prepare_cv_to(n_dim, tr, te, fix_leakage=True, pi_angles=False):
    Ftr, Fte = _ORIG_PREP_CV(n_dim, tr, te, fix_leakage=True, pi_angles=pi_angles)
    Ftr, Fte = np.asarray(Ftr, dtype=np.float64), np.asarray(Fte, dtype=np.float64)
    if int(n_dim) == int(_RANGE.get("target_q", n_dim)):
        _RANGE["test_rows_outside_range"] = int((np.abs(Fte) > 1.0).any(axis=1).sum())
        _RANGE["max_abs_test_angle"] = float(np.abs(Fte).max())
    return Ftr, Fte


r4.data.data_prepare_cv = _data_prepare_cv_to
_qdata.data_prepare_cv = _data_prepare_cv_to


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "mkl_ard_run.py": os.path.realpath(__file__),
        "run_r4.py": os.path.realpath(r4.__file__),
        "run_r4b.py": os.path.realpath(r4b.__file__),
        "run_b.py": os.path.realpath(r4.RB.__file__),
        "run.py": os.path.realpath(r4.s1.__file__),
        "qml_exact.data": os.path.realpath(r4.data.__file__),
        "qml_exact.kernels": os.path.realpath(r4.kernels.__file__),
        "qve.process": os.path.realpath(r4.s1._mod.__file__),
    }
    for k, p in checked.items():
        if not p.startswith(prefix):
            raise RuntimeError(f"Clean-export import failed for {k}: {p} not under {root}")
    for name, mod in list(sys.modules.items()):
        mf = getattr(mod, "__file__", None)
        if mf and "QML-MedImage-draft" in os.path.realpath(mf) and not os.path.realpath(mf).startswith(prefix):
            raise RuntimeError(f"Clean-export sys.modules leak [{name}]: {os.path.realpath(mf)}")
    print(f"clean_export_import_check=PASS export_root={root}", flush=True)


def run_one(mode, model, q, seed, out_base):
    out_dir = os.path.join(out_base, f"parts_{mode}")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{model}_q{q}_insurance_none_n0_d0_s{seed}"
    dest = os.path.join(out_dir, f"res_{tag}.csv")
    if os.path.exists(dest):
        print(f"skip (done): {mode} {tag}", flush=True)
        return

    _RANGE.clear()
    _RANGE["target_q"] = int(q)
    r4.CAP.clear()
    r4.LASTLAM.clear()
    r4.CUR["model"] = model
    host = socket.gethostname()

    if mode == "l55":
        r4.RB.alignf_weights = r4.mkl_weights
        ns = SimpleNamespace(label="insurance", planted="none", ntrain=0, draw=0, flip=0.10)
        rows, geo = r4.RB.one_seed(model, q, seed, ns)
        if r4.LASTLAM:
            med_lam = float(np.median(r4.LASTLAM))
            for rw in rows:
                rw["lam_median"] = med_lam
    elif mode == "l57":
        r4.RB.alignf_weights = _ORIG_ALIGNF
        rows, geo = r4.l57_seed(model, q, seed)
    elif mode == "l57b":
        r4.RB.alignf_weights = _ORIG_ALIGNF
        rows, geo = r4b.l57b_seed(model, q, seed)
    else:
        raise ValueError(mode)

    for rw in rows:
        rw["prep"] = "train_only"
        rw["slurm_node"] = host
        rw["test_rows_outside_range"] = _RANGE.get("test_rows_outside_range", 0)
        rw["max_abs_test_angle"] = _RANGE.get("max_abs_test_angle", np.nan)

    if geo:
        gtmp = os.path.join(out_dir, f"geo_{tag}.csv.tmp{os.getpid()}")
        pd.DataFrame(geo).to_csv(gtmp, index=False)
        os.replace(gtmp, os.path.join(out_dir, f"geo_{tag}.csv"))
    tmp = dest + f".tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, dest)


def build_task_list():
    models = ["medsiglip-448-v2", "rad-dino"]
    tasks = []
    # Tasks 0..7: l55 q=64 (5 seeds per task = 40 runs)
    for m in models:
        for blk in range(0, 20, 5):
            tasks.append([("l55", m, 64, s) for s in range(blk, blk + 5)])
    # Tasks 8..13: l55 q in {4,8,12} (20 seeds per task = 120 runs)
    for m in models:
        for q in (4, 8, 12):
            tasks.append([("l55", m, q, s) for s in range(20)])
    # Tasks 14..19: l57 q in {4,8,12} (20 seeds per task = 120 runs)
    for m in models:
        for q in (4, 8, 12):
            tasks.append([("l57", m, q, s) for s in range(20)])
    # Tasks 20..25: l57b q in {4,8,12} (20 seeds per task = 120 runs)
    for m in models:
        for q in (4, 8, 12):
            tasks.append([("l57b", m, q, s) for s in range(20)])
    assert len(tasks) == 26 and sum(len(t) for t in tasks) == 400
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, help="0..25 covering all 400 seed-runs (160 l55 + 120 l57 + 120 l57b)")
    ap.add_argument("--mode", choices=["l55", "l57", "l57b"])
    ap.add_argument("--model", choices=["medsiglip-448-v2", "rad-dino"])
    ap.add_argument("--q", type=int)
    ap.add_argument("--seeds", default="0-0")
    ap.add_argument("--clean-export-slice", type=int, choices=[0, 1], help="0 -> seed 0 (20 runs), 1 -> seed 10 (20 runs)")
    ap.add_argument("--out-base", default=HERE)
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if a.clean_export_slice is not None:
        s = 0 if a.clean_export_slice == 0 else 10
        models = ["medsiglip-448-v2", "rad-dino"]
        units = (
            [("l55", m, q, s) for m in models for q in (4, 8, 12, 64)]
            + [("l57", m, q, s) for m in models for q in (4, 8, 12)]
            + [("l57b", m, q, s) for m in models for q in (4, 8, 12)]
        )
    elif a.task is not None:
        all_tasks = build_task_list()
        if not (0 <= a.task < len(all_tasks)):
            raise SystemExit(f"Invalid --task {a.task}")
        units = all_tasks[a.task]
    else:
        if not (a.mode and a.model and a.q is not None):
            raise SystemExit("Specify --task or (--mode, --model, --q)")
        seeds = r4.data.parse_seeds(a.seeds)
        units = [(a.mode, a.model, a.q, s) for s in seeds]

    for mode, m, q, s in units:
        run_one(mode, m, q, s, a.out_base)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
