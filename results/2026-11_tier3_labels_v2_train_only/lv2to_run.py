#!/usr/bin/env python
"""
lv2to_run.py -- results/2026-11_tier3_labels_v2_train_only: five clinical and metadata labels
with train-only MinMax scaling (post hoc sensitivity; GAP-2a).

Imports results/2026-11_tier3_labels/run.py::run_labels unchanged via importlib.util and wraps only
v1.data.prepare_features -> data_prepare_cv(..., fix_leakage=True, pi_angles=False) (no clipping).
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
V1_PATH = os.path.join(REPO, "results", "2026-11_tier3_labels", "run.py")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("tier3_labels_run_orig", V1_PATH)
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)
data = v1.data

MODEL_LIST = ["medsiglip-448", "rad-dino"]
Q_LIST = [4, 8, 16]
assert MODEL_LIST == v1.MODEL_LIST_G and Q_LIST == v1.Q_LIST_G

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


v1.data.prepare_features = prepare_features_train_only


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
        "lv2to_run.py": os.path.realpath(__file__),
        "tier3_labels/run.py": os.path.realpath(v1.__file__),
        "qml_exact.data": os.path.realpath(v1.data.__file__),
        "qml_exact.kernels": os.path.realpath(v1.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(v1.geometry.__file__),
        "qml_exact.svm": os.path.realpath(v1.svm.__file__),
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


def run_one(model, q, label, seeds, out_dir, host):
    tag = f"{model}_q{q}_{label}"
    dest_res = os.path.join(out_dir, f"{tag}.csv")
    dest_cpx = os.path.join(out_dir, f"{tag}_complexity.csv")
    if os.path.exists(dest_res) and os.path.exists(dest_cpx):
        print(f"skip (done): {tag}", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".tmp_{tag}_", dir=out_dir)
    try:
        _RANGES.clear()
        v1.run_labels(model, q, label, seeds, tmp)
        assert len(_RANGES) == len(seeds), f"range count mismatch: {len(_RANGES)} != {len(seeds)}"
        rmap = {s: _RANGES[i] for i, s in enumerate(seeds)}

        df = pd.read_csv(os.path.join(tmp, f"{tag}.csv"))
        df["prep"] = "train_only"
        df["test_rows_outside_range"] = df["seed"].map(lambda s: rmap[int(s)]["test_rows_outside_range"])
        df["max_abs_test_angle"] = df["seed"].map(lambda s: rmap[int(s)]["max_abs_test_angle"])
        df["max_abs_train_angle"] = df["seed"].map(lambda s: rmap[int(s)]["max_abs_train_angle"])
        df["prod_node"] = host
        tmp_res = dest_res + f".tmp{os.getpid()}"
        df.to_csv(tmp_res, index=False)

        cpx = pd.read_csv(os.path.join(tmp, f"{tag}_complexity.csv"))
        cpx["prep"] = "train_only"
        cpx["prod_node"] = host
        tmp_cpx = dest_cpx + f".tmp{os.getpid()}"
        cpx.to_csv(tmp_cpx, index=False)

        os.replace(tmp_cpx, dest_cpx)
        os.replace(tmp_res, dest_res)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"done {tag} on {host}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="0..5 for (model, q) running all 5 labels")
    ap.add_argument("--model", choices=MODEL_LIST)
    ap.add_argument("--q", type=int, choices=Q_LIST)
    ap.add_argument("--label", choices=data.LABEL_LIST)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    root = data.resolve_model("medsiglip-448")[0]
    if "medsiglip-448-embeddings-v2" not in root:
        raise RuntimeError(f"medsiglip-448 resolves to {root}, not v2")

    seeds = data.parse_seeds(a.seeds)
    host = socket.gethostname()
    if a.index is not None:
        m = MODEL_LIST[a.index // len(Q_LIST)]
        q = Q_LIST[a.index % len(Q_LIST)]
        labels = [a.label] if a.label is not None else list(data.LABEL_LIST)
        for lbl in labels:
            run_one(m, q, lbl, seeds, a.out, host)
    else:
        if a.model is None or a.q is None:
            raise ValueError("need --index or --model and --q")
        labels = [a.label] if a.label is not None else list(data.LABEL_LIST)
        for lbl in labels:
            run_one(a.model, a.q, lbl, seeds, a.out, host)
    print("task done", flush=True)


if __name__ == "__main__":
    main()
