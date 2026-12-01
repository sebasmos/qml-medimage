#!/usr/bin/env python
"""
g2to_run.py -- results/2026-11_method_chexpert_labels_train_only: six CheXpert finding labels
(1-rep QSVM, null, and S1) with train-only MinMax scaling (post hoc sensitivity; GAP-2b).

Imports results/2026-11_method_chexpert_labels/run.py and results/2026-11_method_trained_kernel/run.py
unchanged via importlib.util and replaces only MinMax fitting with train-only unclipped scaling
(fix_leakage=True, pi_angles=False; prep3 fits MinMaxScaler on training rows A only, unclipped).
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
G2_PATH = os.path.join(REPO, "results", "2026-11_method_chexpert_labels", "run.py")
S1_PATH = os.path.join(REPO, "results", "2026-11_method_trained_kernel", "run.py")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("g2_run_orig", G2_PATH)
g2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g2)
data = g2.data

# Redirect counts/testable paths into this folder so stored T is never touched
g2.HERE = HERE
g2.TESTABLE = os.path.join(HERE, "testable.json")

_RANGES = []
_S1_RANGES = {}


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


g2.data.prepare_features = prepare_features_train_only


def _worker_module_paths(_idx):
    import qml_exact
    import qml_exact.data
    import qml_exact.kernels
    return {
        "qml_exact": os.path.realpath(qml_exact.__file__),
        "qml_exact.data": os.path.realpath(qml_exact.data.__file__),
        "qml_exact.kernels": os.path.realpath(qml_exact.kernels.__file__),
    }


def assert_clean_export_imports(export_root, s1_mod=None):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "g2to_run.py": os.path.realpath(__file__),
        "g2/run.py": os.path.realpath(g2.__file__),
        "qml_exact.data": os.path.realpath(g2.data.__file__),
        "qml_exact.kernels": os.path.realpath(g2.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(g2.geometry.__file__),
        "qml_exact.svm": os.path.realpath(g2.svm.__file__),
        "qml_exact.stats": os.path.realpath(g2.stats.__file__),
        "qve_process_wt": os.path.realpath(g2._mod.__file__),
    }
    if s1_mod is not None:
        checked["s1/run.py"] = os.path.realpath(s1_mod.__file__)
        checked["s1_qve_process"] = os.path.realpath(s1_mod._mod.__file__)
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
    tag = ("null_" if null else "") + f"{model}_q{q}_{g2.slug(label)}"
    dest = os.path.join(out_dir, tag + ".csv")
    dest_geo = os.path.join(out_dir, "geo_" + tag + ".csv")
    if os.path.exists(dest) and (null or os.path.exists(dest_geo)):
        print(f"skip (done): {tag}", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".tmp_{tag}_", dir=out_dir)
    try:
        _RANGES.clear()
        g2.SEEDS[:] = list(seeds)
        g2.run_label(model, q, label, tmp, null, n_jobs)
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


def load_s1_train_only():
    import torch  # noqa: F401
    spec_s1 = importlib.util.spec_from_file_location("s1_run_orig", S1_PATH)
    s1 = importlib.util.module_from_spec(spec_s1)
    spec_s1.loader.exec_module(s1)
    s1.data.prepare_features = prepare_features_train_only

    def prep3_train_only(X, y, q, seed):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        Xtr, ytr, Xva, yva, Xte, yte = s1.data.split_like_qsvm(X, y, seed)
        std = StandardScaler().fit(Xtr)
        A, B, C = std.transform(Xtr), std.transform(Xva), std.transform(Xte)
        pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(A)
        A, B, C = pca.transform(A), pca.transform(B), pca.transform(C)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(A)
        Ftr, Fva, Fte = (np.asarray(mm.transform(M), dtype=np.float64) for M in (A, B, C))
        Ftr0, Fte0, ytr0, yte0 = s1.data.split_and_prepare(X, y, q, seed)
        assert np.allclose(Ftr, Ftr0, atol=1e-9) and np.allclose(Fte, Fte0, atol=1e-9)
        assert (np.asarray(ytr) == ytr0).all() and (np.asarray(yte) == yte0).all()
        _S1_RANGES[int(seed)] = {
            "test_rows_outside_range": int((np.abs(Fte) > 1.0).any(axis=1).sum()),
            "val_rows_outside_range": int((np.abs(Fva) > 1.0).any(axis=1).sum()),
            "max_abs_test_angle": float(np.abs(Fte).max()),
            "max_abs_val_angle": float(np.abs(Fva).max()),
            "max_abs_train_angle": float(np.abs(Ftr).max()),
        }
        return Ftr, Fva, Fte, np.asarray(ytr), np.asarray(yva), np.asarray(yte)

    s1.prep3 = prep3_train_only
    return s1


def run_s1_one(s1, model, label, q, seeds, out_root, host):
    out_label = os.path.join(out_root, g2.slug(label))
    os.makedirs(out_label, exist_ok=True)
    s1.data.load_xy_model = lambda m, s: (*g2.load_label(m, s, label)[:2], ["0", "1"], f"chexpert_{g2.slug(label)}")
    for seed in seeds:
        dest = os.path.join(out_label, f"main_{model}_q{q}_s{seed}.csv")
        if os.path.exists(dest):
            print(f"skip (done): {g2.slug(label)}/{os.path.basename(dest)}", flush=True)
            continue
        tmp = tempfile.mkdtemp(prefix=f".tmp_s1_{model}_q{q}_s{seed}_", dir=out_label)
        try:
            _S1_RANGES.clear()
            _RANGES.clear()
            s1.run_seed(model, q, seed, False, False, tmp)
            assert int(seed) in _S1_RANGES, f"missing s1 range for seed {seed}"
            rm = _S1_RANGES[int(seed)]
            df = pd.read_csv(os.path.join(tmp, f"main_{model}_q{q}_s{seed}.csv"))
            df["prep"] = "train_only"
            df["test_rows_outside_range"] = rm["test_rows_outside_range"]
            df["val_rows_outside_range"] = rm["val_rows_outside_range"]
            df["max_abs_test_angle"] = rm["max_abs_test_angle"]
            df["max_abs_val_angle"] = rm["max_abs_val_angle"]
            df["max_abs_train_angle"] = rm["max_abs_train_angle"]
            df["prod_node"] = host
            tmp_res = dest + f".tmp{os.getpid()}"
            df.to_csv(tmp_res, index=False)
            os.replace(tmp_res, dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"done s1 {label} {model} q={q} s={seed} on {host}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["counts", "compute", "s1"])
    ap.add_argument("--model", choices=g2.ENCODERS)
    ap.add_argument("--q", type=int, choices=g2.QS)
    ap.add_argument("--group", type=int, default=None, help="0 or 1 (3 labels each); omit for all testable labels")
    ap.add_argument("--label", choices=g2.FINDINGS, help="single finding label")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    host = socket.gethostname()
    if a.mode == "counts":
        if a.assert_export_root:
            assert_clean_export_imports(a.assert_export_root)
        g2.SEEDS[:] = data.parse_seeds(a.seeds or "0-4")
        g2.run_counts()
        return

    if a.mode == "s1":
        import torch
        torch.set_num_threads(a.n_jobs)
        s1 = load_s1_train_only()
        if a.assert_export_root:
            assert_clean_export_imports(a.assert_export_root, s1_mod=s1)
        if a.label is None:
            raise ValueError("need --label for s1 mode")
        models = [a.model] if a.model is not None else list(g2.ENCODERS)
        seeds = data.parse_seeds(a.seeds or "0-4")
        out_root = a.out or os.path.join(HERE, "parts_s1")
        for m in models:
            run_s1_one(s1, m, a.label, a.q or 8, seeds, out_root, host)
        print("task done", flush=True)
        return

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)
    if a.model is None or a.q is None:
        raise ValueError("need --model and --q for compute mode")
    if not os.path.exists(g2.TESTABLE):
        raise FileNotFoundError(f"missing {g2.TESTABLE}; run counts mode first")
    testable = json.load(open(g2.TESTABLE))["testable"]
    if a.label is not None:
        labels = [a.label] if a.label in testable else []
    elif a.group is not None:
        labels = testable[a.group::2]
    else:
        labels = list(testable)
    seeds = data.parse_seeds(a.seeds or "0-9")
    out_dir = a.out or os.path.join(HERE, "parts_null" if a.null else "parts")
    for lbl in labels:
        run_one_label(a.model, a.q, lbl, seeds, out_dir, a.null, a.n_jobs, host)
    print("task done", flush=True)


if __name__ == "__main__":
    main()
