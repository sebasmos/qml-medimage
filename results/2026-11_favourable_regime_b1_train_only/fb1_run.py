#!/usr/bin/env python
"""
fb1_run.py -- results/2026-11_favourable_regime_b1_train_only: one-repetition engineered-label
control (bsp_b1) with the MinMax step fitted on the training rows only. Design and rule:
RUNBOOK.md (committed and pushed before any job).

  python fb1_run.py --seed 0                        one array task: both encoders, five q (10 units)
  python fb1_run.py --model rad-dino --q 4 --seed 0 one unit

Imports results/2026-11_favourable_regime/fv_run.py::run_seed unchanged. One line changes:
data_prepare_cv(..., fix_leakage=True, pi_angles=False), fitting MinMax to [-1, 1] on the
training rows only without clipping test angles. Writes one CSV of per-seed aggregates per unit
under parts/ (no per-row IDs, embeddings, labels, kernels, scores, or predictions).
"""
import argparse
import importlib.util
import os
import socket
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FV_DIR = os.path.join(REPO, "results", "2026-11_favourable_regime")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("fv_run_original", os.path.join(FV_DIR, "fv_run.py"))
fv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fv)

VARIANT = "bsp_b1"
_RANGE = {}


def prepare_features_train_only(q, X_tr, X_te):
    """Paper features with MinMaxScaler fitted on training rows only (fix_leakage=True, no clipping)."""
    F_tr, F_te = fv.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
    _RANGE["max_abs_train_angle"] = float(np.abs(F_tr).max())
    return F_tr, F_te


fv.data.prepare_features = prepare_features_train_only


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
        "fb1_run.py": os.path.realpath(__file__),
        "fv_run.py": os.path.realpath(fv.__file__),
        "qml_exact.data": os.path.realpath(fv.data.__file__),
        "qml_exact.kernels": os.path.realpath(fv.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(fv.geometry.__file__),
        "qml_exact.svm": os.path.realpath(fv.svm.__file__),
        "qve.process": os.path.realpath(fv._mod.__file__),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", choices=fv.MODEL_LIST, help="one encoder; default both")
    ap.add_argument("--q", type=int, help="one q; default the five of the original run")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--assert-export-root", default=None, help="verify all project modules load strictly from this export root")
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    models = [a.model] if a.model is not None else fv.MODEL_LIST
    qs = [a.q] if a.q is not None else fv.Q_LIST
    host = socket.gethostname()
    os.makedirs(a.out, exist_ok=True)

    for model in models:
        for q in qs:
            dest = os.path.join(a.out, f"{fv.MODEL_LABEL[model]}_{VARIANT}_q{q}_s{a.seed}.csv")
            if os.path.exists(dest):
                print(f"skip (done): {os.path.basename(dest)}", flush=True)
                continue
            _RANGE.clear()
            rows = fv.run_seed(model, VARIANT, q, a.seed, a.n_jobs)
            for r in rows:
                r["prep"] = "train_only"
                r["slurm_node"] = host
                r.update(_RANGE)
            tmp = dest + f".tmp{os.getpid()}"
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, dest)
    print(f"task done host={host}", flush=True)


if __name__ == "__main__":
    main()
