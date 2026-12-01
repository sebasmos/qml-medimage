#!/usr/bin/env python
"""
subgroup_run.py -- results/2026-11_method_subgroup_behaviour_train_only (GAP-10d).
Post hoc unclipped train-only MinMax refit of Section 6 subgroup behaviour ablation (N4).

Imports results/2026-11_method_subgroup_behaviour/run.py unchanged via importlib.util
and wraps only data.data_prepare_cv with fix_leakage=True, pi_angles=False (unclipped).
Writes one CSV per (encoder, q, seed) under parts/ using atomic replacement.
"""
import argparse
import importlib.util
import os
import socket
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED_DIR = os.path.join(REPO, "results", "2026-11_method_subgroup_behaviour")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("subgroup_run_stored", os.path.join(STORED_DIR, "run.py"))
orig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(orig)

_orig_data_prepare_cv = orig.data.data_prepare_cv
_ORIG_QVE_FILE = os.path.realpath(orig._mod.__file__)
_RANGE = {}


def _to_data_prepare_cv(n_dim, sample_train, sample_test, fix_leakage=None, pi_angles=False, **kwargs):
    F_tr, F_te = _orig_data_prepare_cv(
        n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=False, **kwargs
    )
    F_tr_arr = np.asarray(F_tr, dtype=np.float64)
    F_te_arr = np.asarray(F_te, dtype=np.float64)
    _RANGE[int(n_dim)] = {
        "test_rows_outside_range": int((np.abs(F_te_arr) > 1.0).any(axis=1).sum()),
        "max_abs_test_angle": float(np.abs(F_te_arr).max()),
        "max_abs_train_angle": float(np.abs(F_tr_arr).max()),
    }
    return F_tr, F_te


orig.data.data_prepare_cv = _to_data_prepare_cv


def _loky_module_paths(_idx):
    import qml_exact
    import qml_exact.data
    import qml_exact.kernels
    import qml_exact.svm
    return {
        "qml_exact": os.path.realpath(qml_exact.__file__),
        "qml_exact.data": os.path.realpath(qml_exact.data.__file__),
        "qml_exact.kernels": os.path.realpath(qml_exact.kernels.__file__),
        "qml_exact.svm": os.path.realpath(qml_exact.svm.__file__),
    }


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "subgroup_run.py": os.path.realpath(__file__),
        "stored_run.py": os.path.realpath(orig.__file__),
        "qml_exact.data": os.path.realpath(orig.data.__file__),
        "qml_exact.kernels": os.path.realpath(orig.kernels.__file__),
        "qml_exact.stats": os.path.realpath(orig.stats.__file__),
        "qml_exact.svm": os.path.realpath(orig.svm.__file__),
        "qve.process": _ORIG_QVE_FILE,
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
    sub_res = Parallel(n_jobs=2, backend="loky")(delayed(_loky_module_paths)(i) for i in range(2))
    for idx, paths in enumerate(sub_res):
        for label, path in paths.items():
            if not path.startswith(prefix):
                raise RuntimeError(f"Clean-export loky process {idx} leak for {label}: {path} outside {root}")
    print(f"clean_export_import_check=PASS export_root={root} loky_checked=2", flush=True)


def run_one(model, q, seed, out_dir, n_jobs, host):
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f"{model}_q{q}_seed{seed}.csv")
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        existing = pd.read_csv(dest)
        if len(existing) == 54 and "slurm_node" in existing.columns:
            print(f"skip existing {dest}", flush=True)
            return
    _RANGE.clear()
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".tmp_subgroup_") as tmp_dir:
        orig.run_cell(model, q, [seed], tmp_dir, n_jobs)
        raw_path = os.path.join(tmp_dir, f"{model}_q{q}.csv")
        df = pd.read_csv(raw_path)
        info = _RANGE.get(int(q), {})
        if not info:
            raise RuntimeError(f"Missing train-only range diagnostics for {model} q={q} seed={seed}")
        df["slurm_node"] = host
        df["test_rows_outside_range"] = info["test_rows_outside_range"]
        df["max_abs_test_angle"] = info["max_abs_test_angle"]
        df["max_abs_train_angle"] = info["max_abs_train_angle"]
        tmp_dest = os.path.join(out_dir, f".tmp_{model}_q{q}_seed{seed}_{os.getpid()}.csv")
        df.to_csv(tmp_dest, index=False)
        os.replace(tmp_dest, dest)
    print(
        f"saved {dest} rows={len(df)} node={host} outside={info['test_rows_outside_range']} "
        f"max_abs_test={info['max_abs_test_angle']:.6f}",
        flush=True,
    )


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=orig.ENCODERS)
    ap.add_argument("--q", type=int, choices=orig.QS)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--cell-index", type=int, help="0-5: encoder-major, then q")
    ap.add_argument("--all-cells", action="store_true", help="run all 6 (encoder, q) cells for --seeds")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    seeds = orig.data.parse_seeds(a.seeds)
    host = socket.gethostname().split(".")[0]

    if a.all_cells:
        cells = [(m, q) for m in orig.ENCODERS for q in orig.QS]
    elif a.cell_index is not None:
        m = orig.ENCODERS[a.cell_index // len(orig.QS)]
        q = orig.QS[a.cell_index % len(orig.QS)]
        cells = [(m, q)]
    else:
        if a.model is None or a.q is None:
            sys.exit("need --model and --q, or --cell-index, or --all-cells")
        cells = [(a.model, a.q)]

    for model, q in cells:
        for seed in seeds:
            run_one(model, q, seed, a.out, a.n_jobs, host)


if __name__ == "__main__":
    main()
