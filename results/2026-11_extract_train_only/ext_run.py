#!/usr/bin/env python
"""
ext_run.py -- results/2026-11_extract_train_only: nine image encoders and ViT pooling/patch-size
screen with train-only MinMax scaling (fix_leakage=True, test angles unclipped).
Design and rule: RUNBOOK.md (committed and pushed before any job).

  python ext_run.py --index 0          one set (0..12), all its q values and seeds 0-9
  python ext_run.py --set biomedclip --qs 8 --seeds 0
  python ext_run.py --all-sets --seeds 0 --out <dir> --assert-export-root <root>
"""
import argparse
import importlib.util
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

# Pre-import qml_exact strictly from REPO BEFORE loading screen.py (whose module-level code
# inserts ~/orcd/pool/code/QML-MedImage-draft onto sys.path).
from qml_exact import data as qd, kernels as qk, geometry as qg, svm as qs  # noqa: E402

_ORIG_PATH = os.path.join(REPO, "results", "2026-11_extract", "_scripts", "screen.py")
_spec = importlib.util.spec_from_file_location("extract_screen_orig", _ORIG_PATH)
_scr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scr)

_repo_real = os.path.realpath(REPO)
sys.path[:] = [REPO] + [
    p for p in sys.path
    if os.path.realpath(p) != _repo_real and "QML-MedImage-draft" not in os.path.realpath(p)
]

ROOT = _scr.ROOT
SETS = _scr.SETS
LAM_MAIN = _scr.LAM_MAIN
LAM_EXTRA = _scr.LAM_EXTRA

ALL_Q11 = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
STD_Q3 = [4, 8, 16]
SET_ORDER = [
    "medsiglip-v2",
    "rad-dino",
    "vit32-timm-cls",
    "vit32-in21k-cls",
    "vit32-in21k-mean",
    "dinov2-base-cls",
    "dinov2-base-mean",
    "biomedclip",
    "xraysiglip",
    "vit16-in21k-cls",
    "vit16-in21k-mean",
    "medgemma-4b-it-vision",
    "medgemma-4b-it-lm",
]
SET_QS = {
    s: (ALL_Q11 if s in ("vit32-in21k-cls", "vit32-in21k-mean", "vit16-in21k-cls", "vit16-in21k-mean") else STD_Q3)
    for s in SET_ORDER
}

_RANGE = {}


def prepare_features_train_only(q, X_tr, X_te):
    """One-line MinMax change: fix_leakage=True, pi_angles=False, test angles strictly unclipped."""
    F_tr, F_te = qd.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
    _RANGE["max_abs_train_angle"] = float(np.abs(F_tr).max())
    return F_tr, F_te


qd.prepare_features = prepare_features_train_only


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "ext_run.py": os.path.realpath(__file__),
        "screen.py": os.path.realpath(_scr.__file__),
        "qml_exact.data": os.path.realpath(qd.__file__),
        "qml_exact.kernels": os.path.realpath(qk.__file__),
        "qml_exact.geometry": os.path.realpath(qg.__file__),
        "qml_exact.svm": os.path.realpath(qs.__file__),
        "qve.process": os.path.realpath(qd.data_prepare_cv.__code__.co_filename),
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
    print(f"clean_export_import_check=PASS export_root={root}", flush=True)


def run_one_set(set_name, qs_list, seeds, out_dir):
    folder, filt, model_id = SETS[set_name]
    host = socket.gethostname()
    try:
        ghash = subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        ghash = "export"
    os.makedirs(out_dir, exist_ok=True)
    for seed in seeds:
        needed = [q for q in qs_list if not os.path.exists(os.path.join(out_dir, f"{set_name}_q{q}_s{seed}.csv"))]
        if not needed:
            continue
        path = qd.find_input_file(f"{ROOT}/{folder}/20-seeds/seed_{seed}", filt)
        X, y, _classes = qd.load_xy(path)
        for q in needed:
            dest = os.path.join(out_dir, f"{set_name}_q{q}_s{seed}.csv")
            t0 = time.time()
            _RANGE.clear()
            Ftr, Fte, ytr, yte = qd.split_and_prepare(X, y, q, seed)
            kern, gamma = qk.all_kernels(Ftr, Fte)
            N = len(Ftr)
            y_pm = 2.0 * ytr - 1.0
            row = dict(
                set=set_name, model=model_id, file=os.path.basename(path), seed=seed, q=q,
                n=len(X), dim=X.shape[1], n_train=N, n_test=len(yte),
                pos_frac_train=float(ytr.mean()), gamma_scale=gamma, qml_exact_git=ghash,
                prep="train_only", slurm_node=host,
            )
            row.update(_RANGE)
            Kq_tr = kern["quantum"][0]
            row.update({f"conc_{k}": v for k, v in qg.concentration(Kq_tr).items()})
            row["conc_rbf_offdiag_mean"] = qg.concentration(kern["rbf_scale"][0])["offdiag_mean"]
            eig = {k: qg.eigh_trace_normalised(kern[k][0]) for k in kern}
            row.update(qg.geometry_block(eig, y_pm, LAM_MAIN * N, ""))
            row.update(qg.geometry_block(eig, y_pm, LAM_EXTRA * N, "_lam1e-3"))
            for k, short in [("quantum", "qsvm"), ("linear", "lin"), ("rbf_scale", "rbf")]:
                r = qs.fit_balanced_precomputed(kern[k][0], ytr, kern[k][1], yte, seed)
                row.update({
                    f"f1_{short}": r["test_f1"], f"acc_{short}": r["test_accuracy"],
                    f"auc_{short}": r["auc_decision"], f"npos_{short}": r["n_pred_pos"],
                    f"nsv_{short}": r["n_sv"],
                })
            row["t_s"] = round(time.time() - t0, 2)
            tmp = dest + f".tmp{os.getpid()}"
            pd.DataFrame([row]).to_csv(tmp, index=False)
            os.replace(tmp, dest)
            print(
                f"{set_name} s{seed} q{q}: g_rbf->q={row['g_rbf_to_q']:.3f} effrank={row['conc_eff_rank']:.1f} "
                f"F1 q/lin/rbf={row['f1_qsvm']:.3f}/{row['f1_lin']:.3f}/{row['f1_rbf']:.3f} "
                f"out={row['test_rows_outside_range']} maxang={row['max_abs_test_angle']:.3f} ({row['t_s']}s)",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="SLURM array index 0..12 -> one set")
    ap.add_argument("--set", choices=SET_ORDER)
    ap.add_argument("--all-sets", action="store_true", help="run all 13 sets (for 10%% clean-export seed 0)")
    ap.add_argument("--qs", default=None, help="comma-separated q override")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    seeds = qd.parse_seeds(a.seeds)
    if a.all_sets:
        for s in SET_ORDER:
            qs_l = [int(x) for x in a.qs.split(",")] if a.qs else SET_QS[s]
            run_one_set(s, qs_l, seeds, a.out)
    else:
        s = SET_ORDER[a.index] if a.index is not None else a.set
        if not s:
            raise SystemExit("Need --index, --set, or --all-sets")
        qs_l = [int(x) for x in a.qs.split(",")] if a.qs else SET_QS[s]
        run_one_set(s, qs_l, seeds, a.out)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
