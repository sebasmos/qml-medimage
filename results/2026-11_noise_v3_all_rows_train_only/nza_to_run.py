#!/usr/bin/env python
"""
nza_to_run.py -- results/2026-11_noise_v3_all_rows_train_only:
Noise-model coverage at 8 qubits on every training row (~1,896 rows/seed, base level + noiseless,
2 encoders x 10 seeds = 20 units) with train-only MinMax scaling (fix_leakage=True, test angles unclipped).
Design: RUNBOOK.md.

Environment: /orcd/pool/005/sebasmos/envs/qml-medimage-aer/bin/python (Qiskit Aer 0.15.1).
"""
import argparse
import importlib.util
import os
import socket
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

DEFAULT_WORK = os.path.join(REPO, "work", "qnz_noise_v3_all_rows_to_work")
os.environ.setdefault("QSEC_NZA_WORK", DEFAULT_WORK)
os.environ.setdefault("QNZ_WORK", os.environ["QSEC_NZA_WORK"])

_NZA_PATH = os.path.join(REPO, "results", "2026-11_noise_v3_all_rows", "nza_run.py")
_spec = importlib.util.spec_from_file_location("nza_run_orig", _NZA_PATH)
nza = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nza)

_RANGE = {}


def prepare_features_train_only(q, X_train, X_test):
    """Exact 1-line MinMax change on full training rows (test angles unclipped)."""
    F_tr, F_te = nza.data.data_prepare_cv(int(q), X_train, X_test, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
    _RANGE["max_abs_train_angle"] = float(np.abs(F_tr).max())
    return F_tr, F_te


nza.data.prepare_features = prepare_features_train_only
nza.nz.v1.data.prepare_features = prepare_features_train_only
assert nza.nz.v1.data is nza.data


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
        "nza_to_run.py": os.path.realpath(__file__),
        "nza_run.py": os.path.realpath(nza.__file__),
        "nz_run.py": os.path.realpath(nza.nz.__file__),
        "noise_v1": os.path.realpath(nza.v1.__file__),
        "qml_exact.data": os.path.realpath(nza.data.__file__),
        "qml_exact.kernels": os.path.realpath(nza.nz.kernels.__file__),
        "qml_exact.svm": os.path.realpath(nza.nz.svm.__file__),
        "qve.process": os.path.realpath(nza.data.data_prepare_cv.__code__.co_filename),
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


def run_one_task(task, rows_mode, threads, batch, smoke, out_dir, work_dir):
    e, qi, seed, model, q = nza.unit(task)
    assert q == 8, f"Expected q=8 task, got q={q} for task={task}"
    tag = f"{model}_q{q}_s{seed}"
    dest_m = os.path.join(out_dir, f"M_{tag}.csv")
    dest_k = os.path.join(out_dir, f"K_{tag}.csv")
    if not smoke and os.path.exists(dest_m) and os.path.exists(dest_k):
        print(f"{tag}: already done in {out_dir}, skipping", flush=True)
        return

    nza.WORK = work_dir
    nza.nz.WORK = work_dir
    nza.nz.LEVELS = {"base": nza.STORED_LEVELS["base"]}
    if rows_mode == "all":
        nza.v1.prepare = nza.prepare_all
        nza.nz.N_SUB = None
    else:
        nza.v1.prepare = nza._stored_prepare
        nza.nz.N_SUB = 400

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    src_sub = "smoke" if smoke else "parts"
    w_m = os.path.join(work_dir, src_sub, f"M_{tag}.csv")
    w_k = os.path.join(work_dir, src_sub, f"K_{tag}.csv")
    for p in (w_m, w_k):
        if os.path.exists(p):
            os.remove(p)

    _RANGE.clear()
    host = socket.gethostname()
    nza.nz.run_task(task, threads, batch, smoke)

    df_m = pd.read_csv(w_m)
    df_k = pd.read_csv(w_k)
    for d in (df_m, df_k):
        d["prep"] = "train_only"
        d["slurm_node"] = host
        for k, v in _RANGE.items():
            d[k] = v
    if not smoke:
        nza.nz.write_atomic(df_m, dest_m)
        nza.nz.write_atomic(df_k, dest_k)
    else:
        nza.nz.write_atomic(df_m, os.path.join(work_dir, "smoke", f"M_{tag}_meta.csv"))
        nza.nz.write_atomic(df_k, os.path.join(work_dir, "smoke", f"K_{tag}_meta.csv"))
    n_out = _RANGE["test_rows_outside_range"]
    m_te = _RANGE["max_abs_test_angle"]
    m_tr = _RANGE["max_abs_train_angle"]
    print(f"meta {tag}: host={host} rows={rows_mode} out={n_out} maxang={m_te:.4f} maxtr={m_tr:.4f}", flush=True)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task IDs (20..29, 50..59)")
    ap.add_argument("--rows", choices=["all", "400"], default="all")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--subset-check", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--work-dir", default=DEFAULT_WORK)
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    tasks = [int(x) for x in a.tasks.split(",") if x.strip()]
    if a.subset_check:
        for t in tasks:
            ok = nza.subsample_is_subset(t)
            if not ok:
                raise SystemExit(f"subset check failed for task {t}")
    for t in tasks:
        run_one_task(t, a.rows, a.threads, a.batch, a.smoke, a.out, a.work_dir)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
