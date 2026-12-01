#!/usr/bin/env python
"""
tk_to_run.py -- results/2026-11_method_trained_kernel_train_only (GAP-10g):
KTA-trained quantum kernel (S1) with train-only MinMax scaling.

Imports results/2026-11_method_trained_kernel/run.py unchanged via importlib.util and
changes ONLY the MinMax fit to train-only without test-angle clipping (data_prepare_cv
with fix_leakage=True, pi_angles=False, and prep3() fitting MinMaxScaler on A only).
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
TK_DIR = os.path.join(REPO, "results", "2026-11_method_trained_kernel")
RV2_DIR = os.path.join(REPO, "results", "2026-11_rerun_v2")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("tk_orig", os.path.join(TK_DIR, "run.py"))
tk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tk)

_proc_spec = importlib.util.spec_from_file_location("qve_process_to", os.path.join(REPO, "qve", "process.py"))
_proc_mod = importlib.util.module_from_spec(_proc_spec)
_proc_spec.loader.exec_module(_proc_mod)

_RANGE = {}


def _data_prepare_cv_to(n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=False, svd_solver="full", random_state=0):
    return _proc_mod.data_prepare_cv(
        n_dim, sample_train, sample_test, fix_leakage=True, pi_angles=pi_angles, svd_solver=svd_solver, random_state=random_state
    )


tk.data.data_prepare_cv = _data_prepare_cv_to


def prep3_train_only(X, y, q, seed):
    Xtr, ytr, Xva, yva, Xte, yte = tk.data.split_like_qsvm(X, y, seed)
    std = StandardScaler().fit(Xtr)
    A, B, C = std.transform(Xtr), std.transform(Xva), std.transform(Xte)
    pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(A)
    A, B, C = pca.transform(A), pca.transform(B), pca.transform(C)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(A)
    Ftr, Fva, Fte = (np.asarray(mm.transform(M), dtype=np.float64) for M in (A, B, C))
    Ftr0, Fte0, ytr0, yte0 = tk.data.split_and_prepare(X, y, q, seed)
    assert np.allclose(Ftr, Ftr0, atol=1e-9) and np.allclose(Fte, Fte0, atol=1e-9)
    assert (np.asarray(ytr) == ytr0).all() and (np.asarray(yte) == yte0).all()
    _RANGE["test_rows_outside_range"] = int((np.abs(Fte) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(Fte).max())
    _RANGE["val_rows_outside_range"] = int((np.abs(Fva) > 1.0).any(axis=1).sum())
    return Ftr, Fva, Fte, np.asarray(ytr), np.asarray(yva), np.asarray(yte)


tk.prep3 = prep3_train_only


def _worker_paths(_i):
    import qml_exact
    import qml_exact.data
    return {"qml_exact": os.path.realpath(qml_exact.__file__), "qml_exact.data": os.path.realpath(qml_exact.data.__file__)}


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "tk_to_run.py": os.path.realpath(__file__),
        "tk.run.py": os.path.realpath(tk.__file__),
        "qml_exact.data": os.path.realpath(tk.data.__file__),
        "qml_exact.kernels": os.path.realpath(tk.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(tk.geometry.__file__),
        "qml_exact.svm": os.path.realpath(tk.svm.__file__),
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


def run_one(model, q, seed, null, layer2, out_dir):
    tag = ("null" if null else "main") + ("_l2" if layer2 else "")
    dest = os.path.join(out_dir, f"{tag}_{model}_q{q}_s{seed}.csv")
    if os.path.exists(dest):
        print(f"skip (done): {os.path.basename(dest)}", flush=True)
        return
    _RANGE.clear()
    host = socket.gethostname()
    tk.run_seed(model, q, seed, null, layer2, out_dir)
    df = pd.read_csv(dest, keep_default_na=False)
    df["prep"] = "train_only"
    df["slurm_node"] = host
    for rk, rv in _RANGE.items():
        df[rk] = rv
    tmp = dest + f".tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


def run_baselines(out_parts, out_csv, n_jobs, seeds_str="0-9"):
    rspec = importlib.util.spec_from_file_location("rv2_orig", os.path.join(RV2_DIR, "run.py"))
    rv2 = importlib.util.module_from_spec(rspec)
    rspec.loader.exec_module(rv2)
    rv2.data.data_prepare_cv = _data_prepare_cv_to
    os.makedirs(out_parts, exist_ok=True)
    host = socket.gethostname()
    seeds = rv2.data.parse_seeds(seeds_str)
    for m in tk.MODELS:
        for q in tk.QS:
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


def build_task_list():
    tasks = []
    # Tasks 0..9: q=16 main (2 seeds per task = 20 runs)
    q16_pairs = [(m, 16, s, False, False) for m in tk.MODELS for s in range(10)]
    for i in range(0, 20, 2):
        tasks.append(q16_pairs[i : i + 2])
    # Tasks 10..15: q in {4,8,11} main + null (20 runs per task = 120 runs)
    for m in tk.MODELS:
        for q in [4, 8, 11]:
            tasks.append([(m, q, s, flg, False) for flg in (False, True) for s in range(10)])
    # Tasks 16..17: q in {8,11} layer2 (20 runs per task = 40 runs)
    for m in tk.MODELS:
        tasks.append([(m, q, s, False, True) for q in [8, 11] for s in range(10)])
    assert len(tasks) == 18 and sum(len(x) for x in tasks) == 180
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, help="0..17 covering all 180 runs (80 main + 60 null + 40 layer2)")
    ap.add_argument("--model", choices=tk.MODELS)
    ap.add_argument("--q", type=int, choices=tk.QS)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--layer2", action="store_true")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--clean-export-seed0", action="store_true", help="run all 18 seed-0 runs (8 main + 6 null + 4 layer2)")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out-baselines-parts", default=os.path.join(HERE, "parts_baselines"))
    ap.add_argument("--out-baselines", default=os.path.join(HERE, "baselines_to.csv"))
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    tk.torch.set_num_threads(max(1, a.n_jobs))
    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if a.baselines_only:
        run_baselines(a.out_baselines_parts, a.out_baselines, a.n_jobs, a.seeds)
        return

    if a.clean_export_seed0:
        units = (
            [(m, q, 0, False, False) for m in tk.MODELS for q in tk.QS]
            + [(m, q, 0, True, False) for m in tk.MODELS for q in [4, 8, 11]]
            + [(m, q, 0, False, True) for m in tk.MODELS for q in [8, 11]]
        )
    elif a.task is not None:
        all_tasks = build_task_list()
        if not (0 <= a.task < len(all_tasks)):
            raise SystemExit(f"Invalid --task {a.task}")
        units = all_tasks[a.task]
    else:
        if a.model is None or a.q is None:
            raise SystemExit("Specify --task or (--model and --q)")
        units = [(a.model, a.q, s, a.null, a.layer2) for s in tk.data.parse_seeds(a.seeds)]

    for m, q, s, null_f, l2_f in units:
        run_one(m, q, s, null_f, l2_f, a.out)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
