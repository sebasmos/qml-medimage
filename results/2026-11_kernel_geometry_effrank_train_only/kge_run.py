#!/usr/bin/env python
"""
kge_run.py -- results/2026-11_kernel_geometry_effrank_train_only: kernel geometry D/E/F
(3 encoders x 11 q x 10 seeds = 330 units) and Shannon effective rank (medsiglip-448-v2
q in {4,6,8,11,16} x 10 seeds = 50 units, plus all 330 units) with train-only MinMax scaling
(fix_leakage=True, test angles unclipped). Design and rule: RUNBOOK.md.

  python kge_run.py --q-index 0          one q across all 3 encoders x seeds 0-9 (11 tasks)
  python kge_run.py --model medsiglip-448-v2 --q 4 --seeds 0
  python kge_run.py --all-cells --seeds 0 --out <dir> --assert-export-root <root>
"""
import argparse
import importlib.util
import os
import socket
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

from qml_exact import data, geometry, kernels, svm  # noqa: E402
data.MODELS["medsiglip-448-v2"] = data.MODELS["medsiglip-448"]

_KG_ORIG = os.path.join(REPO, "results", "2026-11_kernel_geometry", "run.py")
_ER_ORIG = os.path.join(REPO, "results", "2026-11_effrank", "run.py")

_spec_kg = importlib.util.spec_from_file_location("kgeom_v1_orig", _KG_ORIG)
kg_orig = importlib.util.module_from_spec(_spec_kg)
_spec_kg.loader.exec_module(kg_orig)

_spec_er = importlib.util.spec_from_file_location("effrank_v1_orig", _ER_ORIG)
er_orig = importlib.util.module_from_spec(_spec_er)
_spec_er.loader.exec_module(er_orig)

MODEL_LIST = ["medsiglip-448-v2", "rad-dino", "vit-patch32-cls"]
Q_LIST = list(kg_orig.Q_LIST)
KERNELS = list(kg_orig.KERNELS)
CLASSICAL = list(kg_orig.CLASSICAL)

_RANGE = {}


def prepare_features_train_only(q, X_tr, X_te):
    """One-line MinMax change: fix_leakage=True, pi_angles=False, test angles strictly unclipped."""
    F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    _RANGE["test_rows_outside_range"] = int((np.abs(F_te) > 1.0).any(axis=1).sum())
    _RANGE["max_abs_test_angle"] = float(np.abs(F_te).max())
    _RANGE["max_abs_train_angle"] = float(np.abs(F_tr).max())
    return F_tr, F_te


data.prepare_features = prepare_features_train_only


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "kge_run.py": os.path.realpath(__file__),
        "kgeom_v1_orig": os.path.realpath(kg_orig.__file__),
        "effrank_v1_orig": os.path.realpath(er_orig.__file__),
        "qml_exact.data": os.path.realpath(data.__file__),
        "qml_exact.kernels": os.path.realpath(kernels.__file__),
        "qml_exact.geometry": os.path.realpath(geometry.__file__),
        "qml_exact.svm": os.path.realpath(svm.__file__),
        "qve.process": os.path.realpath(data.data_prepare_cv.__code__.co_filename),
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


def write_atomic(df, dest):
    tmp = dest + f".tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


def run_unit(model, q, seed, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{model}_q{q}_s{seed}"
    suffixes = ["geometric_difference", "model_complexity", "learning_curves", "alignment", "label_variance_topk", "effrank"]
    paths = {s: os.path.join(out_dir, f"{tag}_{s}.csv") for s in suffixes}
    if all(os.path.exists(p) for p in paths.values()):
        print(f"skip (done): {tag}", flush=True)
        return

    t0 = time.time()
    host = socket.gethostname()
    X, y, _classes, _fname = data.load_xy_model(model, seed)
    _RANGE.clear()
    F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
    del X
    N = len(y_tr)
    y_pm = (2 * y_tr - 1).astype(np.float64)
    kern, gamma = kernels.all_kernels(F_tr, F_te)
    meta = dict(prep="train_only", slurm_node=host, **_RANGE)

    gd_rows, mc_rows, al_rows, vk_rows, er_rows = [], [], [], [], []
    eig = {k: geometry.eigh_trace_normalised(kern[k][0]) for k in KERNELS}
    for lr in geometry.LAMBDA_REL:
        lam = lr * N
        for c in CLASSICAL:
            g = geometry.geometric_differences_both(eig, c, lam)
            for direction in ["C->Q", "Q->C"]:
                gd_rows.append({
                    "model": model, "q": q, "seed": seed, "lambda_rel": lr, "lambda": lam,
                    "direction": direction, "classical_kernel": c, "g": g[direction], "N": N,
                    "sqrtN": float(np.sqrt(N)), **meta,
                })
        for k in KERNELS:
            s_K, s_simple = geometry.model_complexity(*eig[k], y_pm, lam)
            mc_rows.append({
                "model": model, "q": q, "seed": seed, "lambda_rel": lr, "lambda": lam,
                "kernel": k, "s_K": s_K, "s_simple": s_simple, "N": N, **meta,
            })
    del eig

    for k in KERNELS:
        kta, v_k = geometry.kta_and_label_variance(kern[k][0], y_pm)
        al_rows.append({"model": model, "q": q, "seed": seed, "kernel": k, "kta": kta, "N": N, **meta})
        for i, v in enumerate(v_k, start=1):
            vk_rows.append({"model": model, "q": q, "seed": seed, "kernel": k, "k": i, "v_k": float(v), **meta})
        er_rows.append({
            "model": model, "q": q, "seed": seed, "kernel": k,
            "eff_rank": float(geometry.eff_rank(kern[k][0])), "n_train": N,
            "gamma_scale": gamma if k == "rbf_scale" else "", **meta,
        })

    lc_rows = svm.learning_curves(kern, y_tr, y_te, model, q, seed)
    for r in lc_rows:
        r.update(meta)
    del kern

    write_atomic(pd.DataFrame(gd_rows), paths["geometric_difference"])
    write_atomic(pd.DataFrame(mc_rows), paths["model_complexity"])
    write_atomic(pd.DataFrame(lc_rows), paths["learning_curves"])
    write_atomic(pd.DataFrame(al_rows), paths["alignment"])
    write_atomic(pd.DataFrame(vk_rows), paths["label_variance_topk"])
    write_atomic(pd.DataFrame(er_rows), paths["effrank"])

    g01 = [r["g"] for r in gd_rows if r["lambda_rel"] == 1e-2 and r["direction"] == "C->Q" and r["classical_kernel"] == "rbf_scale"][0]
    erq = [r["eff_rank"] for r in er_rows if r["kernel"] == "quantum"][0]
    print(f"{tag}: g(RBF->Q)={g01:.3f} er_q={erq:.2f} out={meta['test_rows_outside_range']} maxang={meta['max_abs_test_angle']:.3f} ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q-index", type=int, help="SLURM array index 0..10 -> one q across all 3 encoders")
    ap.add_argument("--model", choices=MODEL_LIST)
    ap.add_argument("--q", type=int)
    ap.add_argument("--all-cells", action="store_true")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()

    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)

    seeds = data.parse_seeds(a.seeds)
    if a.all_cells:
        for m in MODEL_LIST:
            for q in Q_LIST:
                for s in seeds:
                    run_unit(m, q, s, a.out)
    elif a.q_index is not None:
        q = Q_LIST[a.q_index]
        for m in MODEL_LIST:
            for s in seeds:
                run_unit(m, q, s, a.out)
    else:
        if not a.model or a.q is None:
            raise SystemExit("Need --q-index, --all-cells, or (--model and --q)")
        for s in seeds:
            run_unit(a.model, a.q, s, a.out)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
