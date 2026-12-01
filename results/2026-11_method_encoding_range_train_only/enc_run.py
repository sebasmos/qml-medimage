#!/usr/bin/env python
"""
enc_run.py -- results/2026-11_method_encoding_range_train_only: eight angle encodings (E0..E7)
plus E0t control fitted strictly on training rows with ZERO test-angle clipping (removing np.clip
at method_encoding_range/run.py lines 70, 86, and 97, and switching E0/E4 line 164 to fix_leakage=True).
Design and rule: RUNBOOK.md (committed and pushed before any job).

  python enc_run.py --index 0          one (dataset, model, q) task (0..11), seeds 0-9
  python enc_run.py --dataset mimic --model rad-dino --q 4 --seeds 0
  python enc_run.py --all-cells --seeds 0 --out <dir> --assert-export-root <root>
"""
import argparse
import importlib.util
import os
import socket
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

from qml_exact import data, kernels, geometry, svm  # noqa: E402

_ORIG_PATH = os.path.join(REPO, "results", "2026-11_method_encoding_range", "run.py")
_spec = importlib.util.spec_from_file_location("encoding_range_orig", _ORIG_PATH)
orig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(orig)

PI = orig.PI
CELLS = [
    ("mimic", "medsiglip-448-v2", 4),
    ("mimic", "medsiglip-448-v2", 8),
    ("mimic", "medsiglip-448-v2", 11),
    ("mimic", "rad-dino", 4),
    ("mimic", "rad-dino", 8),
    ("mimic", "rad-dino", 11),
    ("breast_cancer", "", 4),
    ("breast_cancer", "", 8),
    ("breast_cancer", "", 11),
    ("synthetic_noisy", "", 4),
    ("synthetic_noisy", "", 8),
    ("synthetic_noisy", "", 11),
]


def prepare_features_train_only(q, Xtr, Xte):
    """Unclipped train-only MinMax to [-1, 1] via qve/process.py::data_prepare_cv."""
    Ftr, Fte = orig.data.data_prepare_cv(int(q), Xtr, Xte, fix_leakage=True, pi_angles=False)
    return np.asarray(Ftr, dtype=np.float64), np.asarray(Fte, dtype=np.float64)


def lin_map_unclipped(Ztr, Zte, lo, hi):
    """Unclipped train-only linear MinMax to [lo, hi] (removes np.clip at run.py:70)."""
    mn, mx = Ztr.min(0), Ztr.max(0)
    rg = np.where(mx > mn, mx - mn, 1.0)
    f = lambda Z: lo + (hi - lo) * (Z - mn) / rg
    return f(Ztr), f(Zte)


def atan_map_unclipped(Ztr, Zte, c):
    """Unclipped train-only arctan affine map to [-pi/2, pi/2] (removes np.clip at run.py:86)."""
    sd = Ztr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ttr, tte = np.arctan(c * Ztr / sd), np.arctan(c * Zte / sd)
    mn, mx = ttr.min(0), ttr.max(0)
    rg = np.where(mx > mn, mx - mn, 1.0)
    f = lambda T: -PI / 2 + PI * (T - mn) / rg
    return f(ttr), f(tte)


def build_unclipped(Ztr, Zte, F0tr, F0te):
    """Same 16 variants / 8 families as orig.build, with zero np.clip (removes run.py:70,86,97)."""
    cls = {
        "E0": (F0tr, F0te),
        "E0t": lin_map_unclipped(Ztr, Zte, -1.0, 1.0),
        "E1": lin_map_unclipped(Ztr, Zte, -PI, PI),
        "E2": lin_map_unclipped(Ztr, Zte, -PI / 2, PI / 2),
    }
    u = orig.quant_map(Ztr, Zte, "uniform")
    cls["E5"] = (PI * (2 * u[0] - 1), PI * (2 * u[1] - 1))
    nrm = orig.quant_map(Ztr, Zte, "normal")
    cls["E7"] = tuple(PI * a / 3.0 for a in nrm)
    cls["E6c1"] = atan_map_unclipped(Ztr, Zte, 1.0)
    cls["E6c2"] = atan_map_unclipped(Ztr, Zte, 2.0)

    V = [
        dict(name="E0", cl="E0", src="E0", reps=1, A=cls["E0"]),
        dict(name="E0t", cl="E0t", src="E0t", reps=1, A=cls["E0t"]),
        dict(name="E1", cl="E1", src="E1", reps=1, A=cls["E1"]),
        dict(name="E2", cl="E2", src="E2", reps=1, A=cls["E2"]),
    ]
    for n in (1, 2, 3, 4):
        V.append(dict(name=f"E3_n{n}", cl="E1", src="E1" if n == 1 else f"E3_n{n}", reps=n, A=tuple(a / n for a in cls["E1"])))
    for n in (2, 3, 4):
        V.append(dict(name=f"E4_n{n}", cl="E0", src=f"E4_n{n}", reps=n, A=tuple(a / n for a in cls["E0"])))
    V.append(dict(name="E5", cl="E5", src="E5", reps=1, A=cls["E5"]))
    V.append(dict(name="E6_c1", cl="E6c1", src="E6_c1", reps=1, A=cls["E6c1"]))
    V.append(dict(name="E6_c2", cl="E6c2", src="E6_c2", reps=1, A=cls["E6c2"]))
    V.append(dict(name="E7", cl="E7", src="E7", reps=1, A=cls["E7"]))
    return cls, V


orig.data.prepare_features = prepare_features_train_only
orig.lin_map = lin_map_unclipped
orig.atan_map = atan_map_unclipped
orig.build = build_unclipped


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "enc_run.py": os.path.realpath(__file__),
        "encoding_range_orig": os.path.realpath(orig.__file__),
        "qml_exact.data": os.path.realpath(orig.data.__file__),
        "qml_exact.kernels": os.path.realpath(orig.kernels.__file__),
        "qml_exact.geometry": os.path.realpath(orig.geometry.__file__),
        "qml_exact.svm": os.path.realpath(orig.svm.__file__),
        "qve.process": os.path.realpath(orig.data.data_prepare_cv.__code__.co_filename),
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


def run_unit(dataset, model, q, seed, out_dir):
    from sklearn.metrics.pairwise import rbf_kernel
    os.makedirs(out_dir, exist_ok=True)
    tag = dataset if dataset != "mimic" else model
    fname = f"{dataset}_{tag}_q{q}_s{seed}.csv" if dataset == "mimic" else f"{dataset}_q{q}_s{seed}.csv"
    dest = os.path.join(out_dir, fname)
    if os.path.exists(dest):
        print(f"skip (done): {fname}", flush=True)
        return
    t0 = time.time()
    host = socket.gethostname()
    X, y = orig.load_xy(dataset, model, seed)
    Xtr, ytr, _, _, Xte, yte = orig.data.split_like_qsvm(X, y, seed)
    ytr, yte = np.asarray(ytr), np.asarray(yte)
    ytr_pm = 2.0 * ytr - 1.0
    F0tr, F0te = orig.data.prepare_features(q, Xtr, Xte)
    Ztr, Zte = orig.pca_features(q, Xtr, Xte)
    cls, V = orig.build(Ztr, Zte, F0tr, F0te)

    chk_tr = float(np.abs(F0tr - cls["E0t"][0]).max())
    chk_te = float(np.abs(F0te - cls["E0t"][1]).max())
    assert chk_tr < 1e-5, f"E0 vs E0t train mismatch {chk_tr}"
    assert chk_te < 1e-5, f"E0 vs E0t test mismatch {chk_te}"

    common = {
        "dataset": dataset, "model": tag, "q": q, "seed": seed,
        "n_train": len(ytr), "n_test": len(yte), "prep": "train_only_unclipped", "slurm_node": host,
    }
    rows = []
    eig = {}
    for key in sorted({v["cl"] for v in V}):
        Ctr, Cte = cls[key]
        tr_min, tr_max = Ctr.min(0), Ctr.max(0)
        out_rows = int(((Cte < tr_min - 1e-12) | (Cte > tr_max + 1e-12)).any(axis=1).sum())
        max_te = float(np.abs(Cte).max())
        max_tr = float(np.abs(Ctr).max())
        Kr = rbf_kernel(Ctr, gamma=orig.kernels.gamma_scale(Ctr))
        eig[key] = orig.geometry.eigh_trace_normalised(Kr)
        for kn, kk in [("svm_linear_bal", "linear"), ("svm_rbf_bal", "rbf")]:
            rows.append({
                **common, "kind": kn, "variant": key, "family": "classical", "cl_key": key, "reps": 0,
                "test_rows_outside_range": out_rows, "max_abs_test_angle": max_te, "max_abs_train_angle": max_tr,
                **orig.feat_eval(kk, Ctr, ytr, Cte, yte, seed),
            })

    cache = {}
    for v in V:
        Atr, Ate = v["A"]
        tr_min, tr_max = Atr.min(0), Atr.max(0)
        out_rows = int(((Ate < tr_min - 1e-12) | (Ate > tr_max + 1e-12)).any(axis=1).sum())
        max_te = float(np.abs(Ate).max())
        max_tr = float(np.abs(Atr).max())
        if v["src"] not in cache:
            Ktr, Kte = orig.qkernels(Atr, Ate, v["reps"])
            r = orig.svm.fit_eval_raw(Ktr, ytr, Kte, yte, "balanced")
            keep = {k: r[k] for k in ("test_f1", "test_acc", "test_auc", "collapse", "n_pred_pos", "n_sv", "train_f1")}
            off = float((Ktr.sum() - np.trace(Ktr)) / (len(Ktr) * (len(Ktr) - 1)))
            cache[v["src"]] = {**keep, **orig.geom(Ktr, eig[v["cl"]], ytr_pm), "offdiag_mean": off}
            del Ktr, Kte
        rows.append({
            **common, "kind": "qsvm", "variant": v["name"], "family": v["name"].split("_")[0],
            "cl_key": v["cl"], "reps": v["reps"],
            "test_rows_outside_range": out_rows, "max_abs_test_angle": max_te, "max_abs_train_angle": max_tr,
            **cache[v["src"]],
        })
    tmp = dest + f".tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    e0_r = [r for r in rows if r["kind"] == "qsvm" and r["variant"] == "E0"][0]
    e7_r = [r for r in rows if r["kind"] == "qsvm" and r["variant"] == "E7"][0]
    print(
        f"{tag} q={q} s={seed}: E0={e0_r['test_f1']:.3f} (out={e0_r['test_rows_outside_range']}, max={e0_r['max_abs_test_angle']:.3f}) "
        f"E7={e7_r['test_f1']:.3f} (max={e7_r['max_abs_test_angle']:.3f}) | {time.time() - t0:.1f}s",
        flush=True,
    )


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="SLURM array index 0..11")
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--model", default="")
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
        for ds, md, q in CELLS:
            for s in seeds:
                run_unit(ds, md, q, s, a.out)
    else:
        if a.index is not None:
            ds, md, q = CELLS[a.index]
        else:
            ds, md, q = a.dataset, a.model, a.q
        for s in seeds:
            run_unit(ds, md, q, s, a.out)
    print(f"done host={socket.gethostname()}", flush=True)


if __name__ == "__main__":
    main()
