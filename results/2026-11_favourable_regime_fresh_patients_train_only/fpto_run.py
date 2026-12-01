#!/usr/bin/env python
"""
fpto_run.py -- results/2026-11_favourable_regime_fresh_patients_train_only (GAP-5c).

Refits the 7 fresh-patient engineered-label draws of bsp_r2 with the exact 1-line
train-only unclipped MinMax change (fix_leakage=True, pi_angles=False, zero clip()).
Every estimator, grid, draw, seed, and selection rule imports the stored read-only
modules unchanged. Per-row arrays live strictly in node-local --tmp; only aggregate
one-row CSVs enter parts/.
"""
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

FV = os.path.join(RES, "2026-11_favourable_regime")
CMP = os.path.join(RES, "2026-11_favourable_regime_comparators")
WG2 = os.path.join(RES, "2026-11_favourable_regime_widegrid2")
MLP = os.path.join(RES, "2026-11_favourable_regime_comparators_mlp")
SVC_DIR = os.path.join(RES, "2026-11_favourable_regime_svm_converged")

DEFAULT_DRAWS = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qfx_controls/fresh_patients/draws.npz"
DEFAULT_POOL = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s5_scale"
DEFAULT_CKPT = os.path.join(REPO, "work", "gap5c_to_ckpt")

ENC = {"medsiglip-448": "medsiglip", "rad-dino": "rad-dino"}
MODEL_LABEL = {"medsiglip-448": "medsiglip-448-v2", "rad-dino": "rad-dino"}
VARIANT = "bsp_r2"
SEED_BASE = 100
MLP_LAST = {"pca": 3, "full": 1}
METRICS = ["acc", "bacc", "f1", "auc"]
warnings.filterwarnings("ignore")

# Exact 17-candidate order of results/2026-11_favourable_regime_fresh_patients/fp_run.py
CANDIDATES = [
    ("pca:logreg", "k4_pca_logreg"),
    ("pca:svm_rbf", "rbf_cap"),
    ("pca:rf", "pca_rf"),
    ("pca:hgb", "pca_hgb"),
    ("pca:mlp", "pca_mlp"),
    ("full:logreg", "k4_full_logreg"),
    ("full:svm_rbf", "k4_full_rbf"),
    ("full:rf", "full_rf"),
    ("full:hgb", "full_hgb"),
    ("full:mlp", "full_mlp"),
    ("pca:krr_rbf", "krr_rbf"),
    ("pca:mlp_stage_grids", "pca_mlpw"),
    ("pca:hgb_retuned", "pca_hgb_rt"),
    ("full:mlp_stage_grids", "full_mlpw"),
    ("full:hgb_retuned", "full_hgb_rt"),
    ("pca:svm_rbf_no_cap", "rbf_A"),
    ("pca:svm_linear_no_cap", "lin_A"),
]
ARMS_NEEDED = [
    "svm",
    "pca_logreg",
    "full_rbf",
    "full_logreg",
    "orig_pca",
    "orig_full",
    "krr_rbf",
    "pca_hgb_rt",
    "full_hgb_rt",
    "pca_mlpw",
    "full_mlpw",
]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def code_md5():
    h = hashlib.md5()
    for f in [
        os.path.join(HERE, "fpto_run.py"),
        os.path.join(SVC_DIR, "svc_run.py"),
        os.path.join(CMP, "cmp_run.py"),
        os.path.join(WG2, "wg2_run.py"),
        os.path.join(FV, "fv_run.py"),
        os.path.join(MLP, "qcp_run.py"),
        os.path.join(MLP, "qcp_grid.py"),
        os.path.join(MLP, "stage_grids.json"),
        os.path.join(REPO, "qml_exact", "data.py"),
        os.path.join(REPO, "qml_exact", "kernels.py"),
        os.path.join(REPO, "qml_exact", "geometry.py"),
        os.path.join(REPO, "qve", "process.py"),
    ]:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def _worker_module_paths(_idx):
    import qml_exact
    import qml_exact.data
    import qml_exact.kernels
    return {
        "qml_exact": os.path.realpath(qml_exact.__file__),
        "qml_exact.data": os.path.realpath(qml_exact.data.__file__),
        "qml_exact.kernels": os.path.realpath(qml_exact.kernels.__file__),
    }


def assert_clean_export_imports(export_root, extra_mods=None):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {"fpto_run.py": os.path.realpath(__file__)}
    if extra_mods:
        for k, m in extra_mods.items():
            checked[k] = os.path.realpath(m.__file__)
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


class Ctx:
    """Names, paths, and single-JSON checkpoint manager for one unit."""

    def __init__(self, a):
        self.kind, num = a.source.split(":")
        self.num = int(num)
        assert self.kind in ("draw", "stored")
        self.model, self.q = a.model, a.q
        self.seed = SEED_BASE + self.num if self.kind == "draw" else self.num
        tag = f"d{self.num}" if self.kind == "draw" else f"s{self.num}"
        self.name = f"{MODEL_LABEL[self.model]}_{VARIANT}_q{self.q}_{tag}"
        self.out = a.out
        self.tmp = a.tmp
        self.ckpt_dir = a.ckpt_dir
        self.draws_file = a.draws_file
        self.pool_dir = a.pool_dir
        self.n_jobs = a.n_jobs
        self.limit = a.limit
        self.fix_leakage = not a.transductive_repro
        self.assert_export_root = a.assert_export_root
        self.cache = os.path.join(self.tmp, self.name + ".npz")
        self.kq_path = os.path.join(self.tmp, self.name + "_Kq.npy")
        self.ckpt_path = os.path.join(self.ckpt_dir, self.name + ".json")
        self.dest = os.path.join(self.out, self.name + ".csv")
        os.makedirs(self.out, exist_ok=True)
        os.makedirs(self.tmp, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def _read_ckpt(self):
        if os.path.exists(self.ckpt_path):
            with open(self.ckpt_path, encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    def _write_ckpt(self, obj):
        tmp = self.ckpt_path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        os.replace(tmp, self.ckpt_path)

    def done(self, arm):
        return arm in self._read_ckpt()

    def save(self, arm, d):
        ck = self._read_ckpt()
        ck[arm] = d
        self._write_ckpt(ck)

    def load(self, arm):
        return self._read_ckpt()[arm]

    def cleanup_ckpt(self):
        for suffix in [".json", "_fits.csv", "_pca_cv.csv", "_full_cv.csv"]:
            p = os.path.join(self.ckpt_dir, self.name + suffix)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def arrays(self):
        z = np.load(self.cache, allow_pickle=False)
        return z["F_tr"], z["F_te"], z["G_tr"], z["G_te"], z["y_tr"], z["y_te"], json.loads(str(z["info"]))

    def folds(self, y_tr):
        from sklearn.model_selection import StratifiedKFold
        return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed).split(np.zeros(len(y_tr)), y_tr))


def step_build(c):
    S = _load("svc_run", os.path.join(SVC_DIR, "svc_run.py"))
    cmp, wg2 = S.load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.preprocessing import StandardScaler

    data, kernels, geometry = cmp.data, cmp.kernels, cmp.geometry
    if c.assert_export_root:
        assert_clean_export_imports(
            c.assert_export_root,
            {"svc_run": S, "cmp_run": cmp, "wg2_run": wg2, "qml_exact.data": data, "qml_exact.kernels": kernels, "qml_exact.geometry": geometry},
        )
    variant = kernels.variant_by_name(VARIANT)
    t0 = time.time()
    if c.kind == "draw":
        z = np.load(c.draws_file)
        p = np.load(os.path.join(c.pool_dir, f"pool_{ENC[c.model]}.npz"), allow_pickle=True)
        X_tr = np.asarray(p["X"][z["train"][c.num]], dtype=np.float32)
        X_te = np.asarray(p["X"][z["test"][c.num]], dtype=np.float32)
    else:
        X, y_ins, _, _ = data.load_xy_model(c.model, c.num)
        X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, c.num)
        del X

    # Exact 1-line unclipped TO MinMax change (fix_leakage=True, pi_angles=False, zero clip())
    F_tr, F_te = data.data_prepare_cv(int(c.q), X_tr, X_te, fix_leakage=c.fix_leakage, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)

    max_abs_train = float(np.abs(F_tr).max())
    max_abs_test = float(np.abs(F_te).max())
    rows_outside = int((np.abs(F_te) > 1.0).any(axis=1).sum())

    sc = StandardScaler().fit(X_tr)
    G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
    del X_tr, X_te

    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
    s_pca = kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    del Kr_u
    y01 = wg2.canonical(syn["huang"])
    y_tr, y_te = y01[:N], y01[N:]
    ok = (
        min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS
        and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS
    )
    info = {
        "prep": "train_only" if c.fix_leakage else "transductive_repro",
        "n_train": int(N),
        "n_test": int(n_te),
        "pos_frac_train": float(y_tr.mean()),
        "pos_frac_test": float(y_te.mean()),
        "max_abs_train_angle": max_abs_train,
        "max_abs_test_angle": max_abs_test,
        "test_rows_outside_range": rows_outside,
        "rbf_gamma_scale": float(s_pca),
        "full_gamma_scale": float(1.0 / (G_tr.shape[1] * G_tr.var())),
        "degenerate": int(not ok),
        "host_build": socket.gethostname(),
        "cpu_model_build": cpu_model(),
        "sec_build": round(time.time() - t0, 1),
    }
    tmpf = c.cache + f".tmp{os.getpid()}.npz"
    np.savez(tmpf, F_tr=F_tr, F_te=F_te, G_tr=G_tr, G_te=G_te, y_tr=y_tr, y_te=y_te, info=np.array(json.dumps(info)))
    os.replace(tmpf, c.cache)
    tmpk = c.kq_path + f".tmp{os.getpid()}.npy"
    np.save(tmpk, Kq_u)
    os.replace(tmpk, c.kq_path)
    print(
        f"{c.name} built: prep={info['prep']} N={N}/{n_te} degenerate={info['degenerate']} "
        f"max_abs_train={max_abs_train:.6f} max_abs_test={max_abs_test:.6f} outside={rows_outside} "
        f"[{info['sec_build']:.1f}s]",
        flush=True,
    )


def step_svm(c):
    if c.done("svm"):
        print(f"{c.name} svm: done before (checkpoint)", flush=True)
        return
    S = _load("svc_run", os.path.join(SVC_DIR, "svc_run.py"))
    cmp, wg2 = S.load_code()
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root, {"svc_run": S, "cmp_run": cmp, "wg2_run": wg2})
    t0 = time.time()
    F_tr, F_te, _, _, y_tr, y_te, info = c.arrays()
    if info["degenerate"]:
        print(f"{c.name}: degenerate label, nothing fitted", flush=True)
        return
    Kq_u = np.load(c.kq_path)
    N = len(y_tr)
    S.U.update(
        {
            "seed": c.seed,
            "F_tr": F_tr,
            "F_te": F_te,
            "y_tr": y_tr,
            "y_te": y_te,
            "K_tr": Kq_u[:N, :N],
            "K_te": Kq_u[N:, :N],
            "s_pca": cmp.kernels.gamma_scale(F_tr),
            "folds": c.folds(y_tr),
        }
    )
    S.U["cands"] = {arm: S.candidates(arm) for arm in S.ARMS}
    fits_path = os.path.join(c.ckpt_dir, c.name + "_fits.csv")
    fits = S.Fits(fits_path, c.limit)
    cv = [(arm, pas, ci, f) for pas in ["cap", "nocap"] for arm in S.ARMS for ci in range(len(S.U["cands"][arm])) for f in range(5)]
    fits.run([t for t in cv if t[1] == "cap"], c.n_jobs, None)
    no = sorted([t for t in cv if t[1] == "nocap"], key=lambda t: (-S.U["cands"][t[0]][t[2]][0], S.ARMS.index(t[0]), t[2], t[3]))
    fits.run(no, c.n_jobs, c.limit)
    out = {"limit_sec": c.limit}
    for arm in S.ARMS:
        cands = S.U["cands"][arm]
        idx = list(range(len(cands)))
        a_cap, hit, a_no, conv = S.cv_table(fits, arm, len(cands))
        cv_cap = np.average(a_cap, axis=1)
        i_cap = S.first_max_index(cv_cap, idx)
        a_A = np.where(conv == 1, a_no, a_cap)
        cv_A = np.average(a_A, axis=1)
        i_A = S.first_max_index(cv_A, idx)
        fits.run(list(dict.fromkeys([(arm, "cap", i_cap, -1), (arm, "nocap", i_A, -1)])), c.n_jobs, c.limit)
        r_cap, r_A = fits.get(arm, "cap", i_cap, -1), fits.get(arm, "nocap", i_A, -1)
        ended = int(r_A["status"] == "ok")
        if not ended:
            fits.run([(arm, "cap", i_A, -1)], c.n_jobs, None)
            r_A = fits.get(arm, "cap", i_A, -1)
        ok_ = [fits.get(arm, "nocap", ci, f) for ci in idx for f in range(5)]
        ok_ = [r for r in ok_ if r["status"] == "ok"]
        out.update(
            {
                f"{arm}_n_cv_fits": int(a_cap.size),
                f"{arm}_cap_n_cv_hit": int(hit.sum()),
                f"{arm}_nocap_n_cv_not_ended": int(a_cap.size - conv.sum()),
                f"{arm}_nocap_max_iter": int(max((r["n_iter"] for r in ok_), default=0)),
                f"{arm}_nocap_max_sec": float(max((r["sec"] for r in ok_), default=0.0)),
                f"{arm}_cap_C": cands[i_cap][0],
                f"{arm}_cap_gamma": cands[i_cap][2],
                f"{arm}_cap_cv_acc": float(cv_cap[i_cap]),
                f"{arm}_cap_pick_hit_cap": int(r_cap["hit_cap"]),
                f"{arm}_A_C": cands[i_A][0],
                f"{arm}_A_gamma": cands[i_A][2],
                f"{arm}_A_cv_acc": float(cv_A[i_A]),
                f"{arm}_A_refit_ended_without_cap": ended,
                f"{arm}_A_same_pick_as_cap": int(i_A == i_cap),
                f"{arm}_A_C_lo": int(i_A < (12 if arm == "rbf" else 1)),
                f"{arm}_A_C_hi": int(cands[i_A][0] == cands[-1][0]),
            }
        )
        out.update({f"{arm}_cap_{m}": float(r_cap[m]) for m in METRICS})
        out.update({f"{arm}_A_{m}": float(r_A[m]) for m in METRICS})
    out["n_fits_failed"] = int(sum(str(r["status"]).startswith("failed") for r in fits.rows.values()))
    assert out["n_fits_failed"] == 0, f"{c.name}: SVM fit failed"
    out["svm_sec"] = round(time.time() - t0, 1)
    out["svm_host"] = socket.gethostname()
    c.save("svm", out)
    if os.path.exists(fits_path):
        try:
            os.remove(fits_path)
        except OSError:
            pass
    print(
        f"{c.name} svm: RBF cap hits {out['rbf_cap_n_cv_hit']}/{out['rbf_n_cv_fits']}, "
        f"nocap not ended {sum(out[f'{x}_nocap_n_cv_not_ended'] for x in S.ARMS)}, "
        f"longest {out['rbf_nocap_max_sec']:.0f}s [{out['svm_sec']:.0f}s]",
        flush=True,
    )


def step_classical(c):
    S = _load("svc_run", os.path.join(SVC_DIR, "svc_run.py"))
    cmp, wg2 = S.load_code()
    from sklearn.metrics.pairwise import rbf_kernel

    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root, {"svc_run": S, "cmp_run": cmp, "wg2_run": wg2})
    F_tr, F_te, G_tr, G_te, y_tr, y_te, info = c.arrays()
    if info["degenerate"]:
        print(f"{c.name}: degenerate label, nothing fitted", flush=True)
        return
    s_pca = cmp.kernels.gamma_scale(F_tr)
    F_u = np.vstack([F_tr, F_te])
    fv = None

    def run(arm, fn):
        if c.done(arm):
            print(f"{c.name} {arm}: done before (checkpoint)", flush=True)
            return
        t = time.time()
        d = fn()
        d[arm + "_sec"] = round(time.time() - t, 1)
        d[arm + "_host"] = socket.gethostname()
        c.save(arm, d)
        print(f"{c.name} {arm}: [{d[arm + '_sec']:.1f}s]", flush=True)

    def pick(d, keep):
        return {k: v for k, v in d.items() if any(k.startswith(p) for p in keep)}

    run("pca_logreg", lambda: pick(wg2.arm_classical("pca_logreg", "logreg", F_tr, y_tr, F_te, y_te, c.seed, c.n_jobs), ["k4_", "pca_logreg_n_"]))
    run(
        "full_rbf",
        lambda: pick(
            wg2.arm_classical("full_rbf", "rbf", G_tr, y_tr, G_te, y_te, c.seed, c.n_jobs, s=float(1.0 / (G_tr.shape[1] * G_tr.var())), cap=wg2.CAP_FULL),
            ["k4_", "full_rbf_n_"],
        ),
    )
    run("full_logreg", lambda: pick(wg2.arm_classical("full_logreg", "logreg", G_tr, y_tr, G_te, y_te, c.seed, c.n_jobs), ["k4_", "full_logreg_n_"]))
    for fs, A, B in [("pca", F_tr, F_te), ("full", G_tr, G_te)]:
        if not c.done("orig_" + fs):
            fv = fv or _load("fv_run", os.path.join(FV, "fv_run.py"))
            run("orig_" + fs, lambda A_=A, B_=B, fs_=fs: fv.classical_arms(A_, y_tr, B_, y_te, c.seed, c.n_jobs, fs_))
    grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g))) for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
    run("krr_rbf", lambda: cmp.arm_krr("krr_rbf", grams, y_tr, y_te, c.seed))
    run("pca_hgb_rt", lambda: cmp.arm_grid("pca_hgb_rt", "hgb", F_tr, y_tr, F_te, y_te, c.seed, c.n_jobs))
    run("full_hgb_rt", lambda: cmp.arm_grid("full_hgb_rt", "hgb", G_tr, y_tr, G_te, y_te, c.seed, c.n_jobs))


def step_mlp(c, last):
    if MLP not in sys.path:
        sys.path.insert(0, MLP)
    import qcp_grid as G
    import qcp_run as R

    R.load_cmp()
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root, {"qcp_grid": G, "qcp_run": R})
    grids = G.load()
    F_tr, F_te, G_tr, G_te, y_tr, y_te, info = c.arrays()
    if info["degenerate"]:
        print(f"{c.name}: degenerate label, nothing fitted", flush=True)
        return
    folds = c.folds(y_tr)
    for fs, A, B in [("pca", F_tr, F_te), ("full", G_tr, G_te)]:
        arm = fs + "_mlpw"
        if c.done(arm):
            print(f"{c.name} {arm}: done before (checkpoint)", flush=True)
            continue
        t0 = time.time()
        cv_path = os.path.join(c.ckpt_dir, f"{c.name}_{fs}_cv.csv")
        rows = R.load_table(cv_path)
        st = {
            "n_new_fits_per_fold": 0,
            "n_new_points": 0,
            "n_recomputed_points": 0,
            "recomputed_max_abs_diff": 0.0,
            "cv_fits_at_limit": 0,
            "max_cv_epochs": 0,
            "n_cv_fits_failed": 0,
        }
        for k in range(last[fs] + 1):
            s_ = R.cv_stage(rows, cv_path, A, y_tr, folds, grids["stages"][str(k)][fs], k, c.seed, c.n_jobs)
            for key in st:
                st[key] = max(st[key], s_[key]) if key in ("recomputed_max_abs_diff", "max_cv_epochs") else st[key] + s_[key]
        rows = R.load_table(cv_path)
        bp, pool = R.pick_of(rows, last[fs])
        sc, ep, lim = R.refit(A, y_tr, B, y_te, bp, c.seed)
        d = {
            f"{arm}_cv_acc": float(bp["cv"]),
            f"{arm}_alpha": float(bp["alpha"]),
            f"{arm}_net": str(bp["net"]),
            f"{arm}_lr": float(bp["lr"]),
            f"{arm}_pat": int(bp["pat"]),
            f"{arm}_pick_stage": int(bp["stage"]),
            f"{arm}_n_pool": len(pool),
            f"{arm}_last_stage": last[fs],
            f"{arm}_refit_epochs": ep,
            f"{arm}_refit_at_limit": lim,
            f"{arm}_sec": round(time.time() - t0, 1),
            f"{arm}_host": socket.gethostname(),
        }
        for k in range(last[fs] + 1):
            bpk, _ = R.pick_of(rows, k)
            d[f"{arm}_s{k}_cv_acc"] = float(bpk["cv"])
        d.update({f"{arm}_{m}": v for m, v in sc.items()})
        d.update({f"{arm}_{k}": v for k, v in st.items()})
        c.save(arm, d)
        if os.path.exists(cv_path):
            try:
                os.remove(cv_path)
            except OSError:
                pass
        print(
            f"{c.name} {arm}: stages 0..{last[fs]}, {len(pool)} pts, {st['n_new_fits_per_fold']} fits/fold, "
            f"max_ep={st['max_cv_epochs']} [{d[arm + '_sec']:.1f}s]",
            flush=True,
        )


def step_collect(c):
    _, _, _, _, _, _, info = c.arrays()
    row = {
        "prep": info["prep"],
        "model": MODEL_LABEL[c.model],
        "variant": VARIANT,
        "q": c.q,
        "source": c.kind,
        "draw_or_seed": c.num,
        "seed_used": c.seed,
        "code_md5": code_md5(),
        "slurm_node": socket.gethostname(),
    }
    row.update(
        {
            k: info[k]
            for k in [
                "n_train",
                "n_test",
                "pos_frac_train",
                "pos_frac_test",
                "max_abs_train_angle",
                "max_abs_test_angle",
                "test_rows_outside_range",
                "degenerate",
                "host_build",
                "cpu_model_build",
                "sec_build",
            ]
        }
    )
    if info["degenerate"]:
        tmp = c.dest + f".tmp{os.getpid()}"
        pd.DataFrame([row]).to_csv(tmp, index=False)
        os.replace(tmp, c.dest)
        c.cleanup_ckpt()
        print(f"{c.name} collected: degenerate label", flush=True)
        return
    for arm in ARMS_NEEDED:
        assert c.done(arm), f"{c.name}: arm {arm} is missing"
        row.update(c.load(arm))
    cv = np.array([row[p + "_cv_acc"] for _, p in CANDIDATES], dtype=float)
    j = int(np.argmax(cv))
    row.update(
        {
            "n_candidates": len(CANDIDATES),
            "best_pick": CANDIDATES[j][0],
            "best_cv_acc": float(cv[j]),
            "best_acc": float(row[CANDIDATES[j][1] + "_acc"]),
            "q_nc_acc": float(row["q_A_acc"]),
            "q_nc_cv_acc": float(row["q_A_cv_acc"]),
        }
    )
    row["lead"] = row["q_nc_acc"] - row["best_acc"]
    tmp = c.dest + f".tmp{os.getpid()}"
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, c.dest)
    c.cleanup_ckpt()
    print(f"{c.name} collected: {len(CANDIDATES)} candidates written -> {os.path.basename(c.dest)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["build", "svm", "classical", "mlp", "collect"], required=True)
    ap.add_argument("--source", required=True, help="draw:<d> or stored:<seed>")
    ap.add_argument("--model", choices=list(ENC), required=True)
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT)
    ap.add_argument("--draws-file", default=DEFAULT_DRAWS)
    ap.add_argument("--pool-dir", default=DEFAULT_POOL)
    ap.add_argument("--limit", type=float, default=7200.0)
    ap.add_argument("--mlp-last-pca", type=int, default=MLP_LAST["pca"])
    ap.add_argument("--mlp-last-full", type=int, default=MLP_LAST["full"])
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--assert-export-root", default=None)
    ap.add_argument("--transductive-repro", action="store_true", help="smoke check ONLY: fix_leakage=False T-repro test")
    a = ap.parse_args()
    c = Ctx(a)
    if os.path.exists(c.dest):
        print(f"skip (done): {c.name}", flush=True)
        return
    if a.step == "build":
        step_build(c)
    elif a.step == "svm":
        step_svm(c)
    elif a.step == "classical":
        step_classical(c)
    elif a.step == "mlp":
        step_mlp(c, {"pca": a.mlp_last_pca, "full": a.mlp_last_full})
    else:
        step_collect(c)
    print(f"step {a.step} done", flush=True)


if __name__ == "__main__":
    main()
