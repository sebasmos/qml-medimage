#!/usr/bin/env python
"""
r4to_run.py -- results/2026-11_method_chexpert_insurance_train_only: CheXpert insurance
(615 images, 513 patients) with train-only MinMax scaling (post hoc sensitivity; GAP-3).

Imports results/2026-11_method_chexpert_insurance/run.py::run_cell unchanged via importlib.util
and replaces only r4.data.prepare_features -> data_prepare_cv(..., fix_leakage=True, pi_angles=False)
(no test clipping), reading the frozen Nov 1 embeddings read-only.
"""
import argparse
import importlib.util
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
R4_PATH = os.path.join(REPO, "results", "2026-11_method_chexpert_insurance", "run.py")
DEFAULT_EMB = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings"
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("r4_run_orig", R4_PATH)
r4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r4)
data = r4.data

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


r4.data.prepare_features = prepare_features_train_only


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
        "r4to_run.py": os.path.realpath(__file__),
        "r4/run.py": os.path.realpath(r4.__file__),
        "qml_exact.data": os.path.realpath(r4.data.__file__),
        "qml_exact.kernels": os.path.realpath(r4.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(r4.geometry.__file__),
        "qml_exact.svm": os.path.realpath(r4.svm.__file__),
        "qml_exact.stats": os.path.realpath(r4.stats.__file__),
        "qve_process_wt": os.path.realpath(r4._mod.__file__),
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


def run_one(model, q, seeds, out_dir, n_jobs, host):
    dest_res = os.path.join(out_dir, f"{model}_q{q}.csv")
    dest_geo = os.path.join(out_dir, f"geom_{model}_q{q}.csv")
    if os.path.exists(dest_res) and os.path.exists(dest_geo):
        print(f"skip (done): {model}_q{q}", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".tmp_{model}_q{q}_", dir=out_dir)
    try:
        _RANGES.clear()
        r4.run_cell(model, q, seeds, tmp, n_jobs)
        assert len(_RANGES) == len(seeds), f"range count mismatch: {len(_RANGES)} != {len(seeds)}"
        rmap = {s: _RANGES[i] for i, s in enumerate(seeds)}

        df = pd.read_csv(os.path.join(tmp, f"{model}_q{q}.csv"))
        df["prep"] = "train_only"
        df["test_rows_outside_range"] = df["seed"].map(lambda s: rmap[int(s)]["test_rows_outside_range"])
        df["max_abs_test_angle"] = df["seed"].map(lambda s: rmap[int(s)]["max_abs_test_angle"])
        df["max_abs_train_angle"] = df["seed"].map(lambda s: rmap[int(s)]["max_abs_train_angle"])
        df["prod_node"] = host
        tmp_res = dest_res + f".tmp{os.getpid()}"
        df.to_csv(tmp_res, index=False)

        geo = pd.read_csv(os.path.join(tmp, f"geom_{model}_q{q}.csv"))
        geo["prep"] = "train_only"
        geo["prod_node"] = host
        tmp_geo = dest_geo + f".tmp{os.getpid()}"
        geo.to_csv(tmp_geo, index=False)

        os.replace(tmp_geo, dest_geo)
        os.replace(tmp_res, dest_res)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"done {model}_q{q} on {host}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=r4.MODELS, required=True)
    ap.add_argument("--q", type=int, choices=r4.QS, help="single q; default all 4 q")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--emb-dir", default=DEFAULT_EMB)
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if not os.path.isfile(os.path.join(a.emb_dir, "meta.npz")):
        raise FileNotFoundError(f"missing meta.npz in {a.emb_dir}")
    r4.EMB = a.emb_dir

    seeds = data.parse_seeds(a.seeds)
    qs = [a.q] if a.q is not None else list(r4.QS)
    host = socket.gethostname()
    for q in qs:
        run_one(a.model, q, seeds, a.out, a.n_jobs, host)
    print("task done", flush=True)


if __name__ == "__main__":
    main()
