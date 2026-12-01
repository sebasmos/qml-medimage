#!/usr/bin/env python
"""
wgto_run.py -- results/2026-11_favourable_regime_widegrid_train_only (GAP-5b):
widened tuning grids (k = 0..4) for the 4 remaining non-bsp_r2 feature maps of
results/2026-11_favourable_regime_widegrid with unclipped train-only MinMax scaling
(fix_leakage=True, pi_angles=False). Design and rules: RUNBOOK.md.

  python wgto_run.py --index 0                                    array task 0..39 (map x 2-seed pair, 20 units)
  python wgto_run.py --variant bsp_r3 --seeds 0,10 --out DIR      clean-export / custom subset
  python wgto_run.py --variant zz_r2_b0.5 --model rad-dino --q 4 --seeds 0 --out smoke

Imports results/2026-11_favourable_regime_widegrid/wg_run.py::run_unit unchanged. One line changes:
data_prepare_cv(..., fix_leakage=True, pi_angles=False), fitting MinMax to [-1, 1] on training rows
only without clipping test angles. Consolidates outputs into one CSV per (variant, 2-seed pair) under
parts/ (40 files total across 800 units), updated atomically after every completed unit so preempted
tasks resume cleanly. No per-row IDs, embeddings, labels, kernels, scores, or predictions are ever
written.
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
WG_DIR = os.path.join(REPO, "results", "2026-11_favourable_regime_widegrid")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("wg_run_original", os.path.join(WG_DIR, "wg_run.py"))
wg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wg)

MAPS_4 = [v for v in wg.MAPS if v != "bsp_r2"]
assert MAPS_4 == ["bsp_r3", "zz_r2_b0.5", "zz_r1_b0.5", "proj_bsp"], f"Unexpected MAPS_4: {MAPS_4}"
SEED_PAIRS = [[2 * p, 2 * p + 1] for p in range(10)]  # 0-1, 2-3, ..., 18-19
_RANGE = {}


def prepare_features_train_only(q, X_tr, X_te):
    """Paper features with MinMaxScaler fitted on training rows only (fix_leakage=True, no clipping)."""
    F_tr, F_te = wg.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
    _RANGE["max_abs_train_angle"] = float(np.abs(F_tr).max())
    return F_tr, F_te


wg.data.prepare_features = prepare_features_train_only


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
        "wgto_run.py": os.path.realpath(__file__),
        "wg_run.py": os.path.realpath(wg.__file__),
        "qml_exact.data": os.path.realpath(wg.data.__file__),
        "qml_exact.kernels": os.path.realpath(wg.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(wg.geometry.__file__),
        "qve.process": os.path.realpath(wg._mod.__file__),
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


def parse_seed_list(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def atomic_write_df(df, dest):
    tmp = f"{dest}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="0..39: map (4, MAPS_4 order) x 2-seed pair (10)")
    ap.add_argument("--variant", choices=MAPS_4, help="single variant (when --index is not set)")
    ap.add_argument("--seeds", default=None, help="comma/range seed list, e.g. 0,10 or 0-1")
    ap.add_argument("--model", choices=wg.MODEL_LIST, help="one encoder; default both")
    ap.add_argument("--q", type=int, help="one q; default all five of Q_LIST")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--part-name", default=None, help="explicit output CSV filename inside --out")
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--assert-export-root", default=None, help="verify all project modules load from export root")
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    if a.index is not None:
        if not (0 <= a.index < len(MAPS_4) * len(SEED_PAIRS)):
            raise SystemExit(f"--index must be in 0..{len(MAPS_4) * len(SEED_PAIRS) - 1}")
        variant = MAPS_4[a.index // len(SEED_PAIRS)]
        seeds = SEED_PAIRS[a.index % len(SEED_PAIRS)]
        part_name = a.part_name or f"{variant}_s{seeds[0]:02d}-{seeds[-1]:02d}.csv"
    else:
        if not a.variant or not a.seeds:
            raise SystemExit("Provide either --index or both --variant and --seeds")
        variant = a.variant
        seeds = parse_seed_list(a.seeds)
        tag = "_".join(f"{s:02d}" for s in seeds)
        part_name = a.part_name or f"{variant}_s{tag}.csv"

    models = [a.model] if a.model is not None else wg.MODEL_LIST
    qs = [a.q] if a.q is not None else wg.Q_LIST
    host = socket.gethostname()
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, part_name)

    existing_df = pd.read_csv(dest) if os.path.exists(dest) else pd.DataFrame()
    done_units = set()
    if len(existing_df):
        done_units = set(
            zip(
                existing_df["model"].astype(str),
                existing_df["variant"].astype(str),
                existing_df["q"].astype(int),
                existing_df["seed"].astype(int),
            )
        )

    rows_buf = existing_df.to_dict(orient="records") if len(existing_df) else []

    for seed in seeds:
        for q in qs:
            for model in models:
                mlab = wg.MODEL_LABEL[model]
                key = (mlab, variant, int(q), int(seed))
                if key in done_units:
                    print(f"skip (done): {mlab} {variant} q={q} s={seed}", flush=True)
                    continue
                _RANGE.clear()
                rows = wg.run_unit(model, variant, q, seed, a.n_jobs)
                for r in rows:
                    r["prep"] = "train_only"
                    r["slurm_node"] = host
                    r["test_rows_outside_range"] = _RANGE["test_rows_outside_range"]
                    r["max_abs_test_angle"] = _RANGE["max_abs_test_angle"]
                    r["max_abs_train_angle"] = _RANGE["max_abs_train_angle"]
                rows_buf.extend(rows)
                out_df = pd.DataFrame(rows_buf).sort_values(
                    ["model", "variant", "q", "seed"]
                ).reset_index(drop=True)
                atomic_write_df(out_df, dest)
                done_units.add(key)
                print(
                    f"saved: {os.path.basename(dest)} unit={mlab}/{variant}/q{q}/s{seed} "
                    f"outside={_RANGE['test_rows_outside_range']} max_te={_RANGE['max_abs_test_angle']:.4f} "
                    f"node={host}",
                    flush=True,
                )
    print(f"task done: {os.path.basename(dest)} units={len(done_units)}", flush=True)


if __name__ == "__main__":
    main()
