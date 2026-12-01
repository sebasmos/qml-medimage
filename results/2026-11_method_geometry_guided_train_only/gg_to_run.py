#!/usr/bin/env python
"""
gg_to_run.py -- results/2026-11_method_geometry_guided_train_only (GAP-10h):
geometry-guided kernel selection from 36 candidates (S2) with train-only MinMax scaling.

Imports results/2026-11_method_geometry_guided/run.py unchanged via importlib.util and
changes ONLY the MinMax fit to train-only without test-angle clipping (data_prepare_cv
with fix_leakage=True, pi_angles=False, and features() fitting MinMaxScaler on P(X_tr) only).
Also generates matched train-only baselines_to.csv via results/2026-11_rerun_v2/run.py.
"""
import argparse
import glob
import importlib.util
import os
import socket
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
GG_DIR = os.path.join(REPO, "results", "2026-11_method_geometry_guided")
RV2_DIR = os.path.join(REPO, "results", "2026-11_rerun_v2")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("gg_orig", os.path.join(GG_DIR, "run.py"))
gg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gg)

_proc_spec = importlib.util.spec_from_file_location("qve_process_to", os.path.join(REPO, "qve", "process.py"))
_proc_mod = importlib.util.module_from_spec(_proc_spec)
_proc_spec.loader.exec_module(_proc_mod)

_RANGE = {}


def _data_prepare_cv_to(n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=False, svd_solver="full", random_state=0):
    return _proc_mod.data_prepare_cv(
        n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=pi_angles, svd_solver=svd_solver, random_state=random_state
    )


gg.data.data_prepare_cv = _data_prepare_cv_to


def features_train_only(model, q, seed):
    X, y, classes, fname = gg.data.load_xy_model(model, seed)
    X_tr, y_tr, X_va, y_va, X_te, y_te = gg.data.split_like_qsvm(X, y, seed)
    F_tr, F_te = gg.data.prepare_features(q, X_tr, X_te)
    std = StandardScaler().fit(X_tr)
    pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(std.transform(X_tr))
    P = lambda Z: pca.transform(std.transform(Z))
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(P(X_tr))
    assert np.allclose(mm.transform(P(X_tr)), F_tr, atol=1e-9) and np.allclose(mm.transform(P(X_te)), F_te, atol=1e-9)
    F_va = np.asarray(mm.transform(P(X_va)), dtype=np.float64)
    _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
    _RANGE["val_rows_outside_range"] = int((np.abs(F_va) > 1.0).any(axis=1).sum())
    return F_tr, F_va, F_te, np.asarray(y_tr), np.asarray(y_va), np.asarray(y_te), fname


gg.features = features_train_only


def _worker_paths(_i):
    import qml_exact
    import qml_exact.data
    return {"qml_exact": os.path.realpath(qml_exact.__file__), "qml_exact.data": os.path.realpath(qml_exact.data.__file__)}


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "gg_to_run.py": os.path.realpath(__file__),
        "gg.run.py": os.path.realpath(gg.__file__),
        "qml_exact.data": os.path.realpath(gg.data.__file__),
        "qml_exact.kernels": os.path.realpath(gg.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(gg.geometry.__file__),
        "qml_exact.svm": os.path.realpath(gg.svm.__file__),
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


def run_one_unit(model, q, seed, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    base = f"{model}_q{q}_seed{seed}"
    kpath = os.path.join(out_dir, base + "_kernels.csv")
    spath = os.path.join(out_dir, base + "_selected.csv")
    if os.path.exists(kpath) and os.path.exists(spath):
        print(f"skip (done): {base}", flush=True)
        return
    _RANGE.clear()
    host = socket.gethostname()
    gg.compute(model, q, seed, out_dir)
    for p in (kpath, spath):
        df = pd.read_csv(p)
        df["prep"] = "train_only"
        df["slurm_node"] = host
        for rk, rv in _RANGE.items():
            df[rk] = rv
        tmp = p + f".tmp{os.getpid()}"
        df.to_csv(tmp, index=False)
        os.replace(tmp, p)


def run_baselines(out_parts, out_csv, n_jobs, seeds_str="0-9"):
    rspec = importlib.util.spec_from_file_location("rv2_orig", os.path.join(RV2_DIR, "run.py"))
    rv2 = importlib.util.module_from_spec(rspec)
    rspec.loader.exec_module(rv2)
    rv2.data.data_prepare_cv = _data_prepare_cv_to
    os.makedirs(out_parts, exist_ok=True)
    host = socket.gethostname()
    seeds = rv2.data.parse_seeds(seeds_str)
    for m in ["medsiglip-v2", "rad-dino"]:
        for q in gg.QS:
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
    ap.add_argument("--task", type=int, help="0..27: 0..19 single q=16 units; 20..27 blocks of 10 units for q in {11,8,6,4}")
    ap.add_argument("--model", choices=gg.MODELS)
    ap.add_argument("--q", type=int, choices=gg.QS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out-baselines-parts", default=os.path.join(HERE, "parts_baselines"))
    ap.add_argument("--out-baselines", default=os.path.join(HERE, "baselines_to.csv"))
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if a.baselines_only:
        run_baselines(a.out_baselines_parts, a.out_baselines, a.n_jobs, a.seeds)
        return

    if a.task is not None:
        if 0 <= a.task < 20:
            units = [gg.GRID[a.task]]
        elif 20 <= a.task < 28:
            lo = 20 + (a.task - 20) * 10
            units = gg.GRID[lo : lo + 10]
        else:
            raise SystemExit(f"Invalid --task {a.task} (expected 0..27)")
    else:
        if a.model is None or a.q is None or a.seed is None:
            raise SystemExit("Specify --task or (--model, --q, --seed)")
        units = [(a.model, a.q, a.seed)]

    for m, q, s in units:
        run_one_unit(m, q, s, a.out)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
