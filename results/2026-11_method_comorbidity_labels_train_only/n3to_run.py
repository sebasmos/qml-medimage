#!/usr/bin/env python
"""
n3to_run.py -- results/2026-11_method_comorbidity_labels_train_only: three composite CheXpert
comorbidity labels with train-only MinMax scaling (post hoc sensitivity; GAP-2c).

Imports results/2026-11_method_comorbidity_labels/run.py::run_label unchanged via importlib.util
and replaces only n3.data.prepare_features -> data_prepare_cv(..., fix_leakage=True, pi_angles=False)
(no test-angle clipping).
"""
import argparse
import importlib.util
import json
import os
import shutil
import socket
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
N3_PATH = os.path.join(REPO, "results", "2026-11_method_comorbidity_labels", "run.py")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("n3_run_orig", N3_PATH)
n3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n3)
data = n3.data

n3.HERE = HERE
n3.TESTABLE = os.path.join(HERE, "testable.json")

_RANGES = []


def prepare_features_train_only(q, X_tr, X_te):
    """Train-only MinMaxScaler(-1, 1) via qve/process.py (fix_leakage=True, no test clipping)."""
    F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    _RANGES.append({
        "test_rows_outside_range": int((np.abs(F_te) > 1.0).any(axis=1).sum()),
        "max_abs_test_angle": float(np.abs(F_te).max()),
        "max_abs_train_angle": float(np.abs(F_tr).max()),
    })
    return F_tr, F_te


n3.data.prepare_features = prepare_features_train_only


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
        "n3to_run.py": os.path.realpath(__file__),
        "n3/run.py": os.path.realpath(n3.__file__),
        "qml_exact.data": os.path.realpath(n3.data.__file__),
        "qml_exact.kernels": os.path.realpath(n3.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(n3.geometry.__file__),
        "qml_exact.svm": os.path.realpath(n3.svm.__file__),
        "qml_exact.stats": os.path.realpath(n3.stats.__file__),
        "qve_process_wt": os.path.realpath(n3._mod.__file__),
    }
    for label, path in checked.items():
        if not path.startswith(prefix):
            raise RuntimeError(f"Clean-export check failed for {label}: {path} not under {root}")
    for name, mod in list(sys.modules.items()):
        mfile = getattr(mod, "__file__", None)
        if mfile:
            rpath = os.path.realpath(mfile)
            if "QML-MedImage-draft" in rpath and not rpath.startswith(prefix):
                raise RuntimeError(f"Clean-export leak in sys.modules[{name}]: {rpath}")
    worker_res = Parallel(n_jobs=2, backend="loky")(delayed(_worker_module_paths)(i) for i in range(2))
    for w_idx, paths in enumerate(worker_res):
        for label, path in paths.items():
            if not path.startswith(prefix):
                raise RuntimeError(f"Clean-export loky worker {w_idx} leak for {label}: {path}")
    print(f"clean_export_import_check=PASS export_root={root}", flush=True)


def run_one_label(model, q, label, seeds, out_dir, null, n_jobs, host):
    tag = ("null_" if null else "") + f"{model}_q{q}_{n3.slug(label)}"
    dest = os.path.join(out_dir, tag + ".csv")
    dest_geo = os.path.join(out_dir, "geo_" + tag + ".csv")
    if os.path.exists(dest) and (null or os.path.exists(dest_geo)):
        print(f"skip (done): {tag}", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".tmp_{tag}_", dir=out_dir)
    try:
        _RANGES.clear()
        n3.SEEDS[:] = list(seeds)
        n3.run_label(model, q, label, tmp, null, n_jobs)
        assert len(_RANGES) == len(seeds), f"range count mismatch: {len(_RANGES)} != {len(seeds)}"
        rmap = {s: _RANGES[i] for i, s in enumerate(seeds)}

        df = pd.read_csv(os.path.join(tmp, tag + ".csv"))
        df["prep"] = "train_only"
        df["test_rows_outside_range"] = df["seed"].map(lambda s: rmap[int(s)]["test_rows_outside_range"])
        df["max_abs_test_angle"] = df["seed"].map(lambda s: rmap[int(s)]["max_abs_test_angle"])
        df["max_abs_train_angle"] = df["seed"].map(lambda s: rmap[int(s)]["max_abs_train_angle"])
        df["prod_node"] = host
        tmp_res = dest + f".tmp{os.getpid()}"
        df.to_csv(tmp_res, index=False)

        if not null:
            geo = pd.read_csv(os.path.join(tmp, "geo_" + tag + ".csv"))
            geo["prep"] = "train_only"
            geo["prod_node"] = host
            tmp_geo = dest_geo + f".tmp{os.getpid()}"
            geo.to_csv(tmp_geo, index=False)
            os.replace(tmp_geo, dest_geo)
        os.replace(tmp_res, dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"done {tag} on {host}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["counts", "compute"])
    ap.add_argument("--model", choices=n3.ENCODERS)
    ap.add_argument("--q", type=int, choices=n3.QS)
    ap.add_argument("--label", choices=n3.FINDINGS, help="single composite; default all testable")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    seeds = data.parse_seeds(a.seeds)
    if a.mode == "counts":
        n3.SEEDS[:] = seeds
        n3.run_counts()
        return

    if a.model is None or a.q is None:
        raise ValueError("need --model and --q for compute mode")
    if not os.path.exists(n3.TESTABLE):
        raise FileNotFoundError(f"missing {n3.TESTABLE}; run counts mode first")
    testable = json.load(open(n3.TESTABLE))["testable"]
    labels = ([a.label] if a.label in testable else []) if a.label is not None else list(testable)
    host = socket.gethostname()
    out_dir = a.out or os.path.join(HERE, "parts_null" if a.null else "parts")
    for lbl in labels:
        run_one_label(a.model, a.q, lbl, seeds, out_dir, a.null, a.n_jobs, host)
    print("task done", flush=True)


if __name__ == "__main__":
    main()
