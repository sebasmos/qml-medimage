#!/usr/bin/env python
"""
flqto_run.py -- results/2026-11_favourable_regime_large_q_train_only (GAP-5d).

Refits the large-q engineered-label sweep (q in {20, 24, 28, 32}, 2 encoders, 20 seeds = 160 units)
plus q <= 16 concentration series (200 units) and q in {28, 32} exact statevector spot checks (8 units)
with the exact 1-line train-only unclipped MinMax change (fix_leakage=True, pi_angles=False, zero clip()).
Every estimator, kernel routine, grid, and selection rule imports the stored read-only modules unchanged.
Per-row arrays live strictly in node-local --tmp; only aggregate CSVs enter parts/.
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
from joblib import Parallel, delayed, parallel_backend  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

FV = os.path.join(RES, "2026-11_favourable_regime")
WG2 = os.path.join(RES, "2026-11_favourable_regime_widegrid2")
CMP = os.path.join(RES, "2026-11_favourable_regime_comparators")
MLP = os.path.join(RES, "2026-11_favourable_regime_comparators_mlp")
SVCD = os.path.join(RES, "2026-11_favourable_regime_svm_converged")
FLQ = os.path.join(RES, "2026-11_favourable_regime_large_q")

DEFAULT_CKPT = os.path.join(REPO, "work", "gap5d_to_ckpt")

MODEL_LIST = ["medsiglip-448", "rad-dino"]
MODEL_LABEL = {"medsiglip-448": "medsiglip-448-v2", "rad-dino": "rad-dino"}
VARIANT = "bsp_r2"
Q_STORED = [4, 6, 8, 11, 16]
Q_SV, Q_MPS = [20], [24, 28, 32]
Q_SV_SAMPLE = {24}
SV_SAMPLE_ROWS = 64
CHI = 4
TOL_K = 1e-10
LIMIT = 7200.0
CX = [10.0 ** e for e in range(-12, 15)]
MLP_TOP = {"pca": 3, "full": 1}
ARMS = ["svm", "qx", "wg2x", "orig", "cmp_pca", "cmp_full", "mlp_full", "mlp_pca"]

# Exact 19-candidate pool order of flq_aggregate.py
POOL = [
    ("pca:logreg", "wg2x", "k4_pca_logreg"),
    ("pca:svm_rbf", "svm", "rbf_cap"),
    ("pca:rf", "orig", "pca_rf"),
    ("pca:hgb", "orig", "pca_hgb"),
    ("pca:mlp", "orig", "pca_mlp"),
    ("full:logreg", "wg2x", "k4_full_logreg"),
    ("full:svm_rbf", "wg2x", "k4_full_rbf"),
    ("full:rf", "orig", "full_rf"),
    ("full:hgb", "orig", "full_hgb"),
    ("full:mlp", "orig", "full_mlp"),
    ("pca:krr_rbf", "cmp_pca", "krr_rbf"),
    ("pca:mlp_retuned", "cmp_pca", "pca_mlp_rt"),
    ("pca:hgb_retuned", "cmp_pca", "pca_hgb_rt"),
    ("full:mlp_retuned", "cmp_full", "full_mlp_rt"),
    ("full:hgb_retuned", "cmp_full", "full_hgb_rt"),
    ("pca:mlp_widest_stage", "mlp_pca", "mlp_pca"),
    ("full:mlp_widest_stage", "mlp_full", "mlp_full"),
    ("pca:svm_rbf_no_cap", "svm", "rbf_A"),
    ("pca:svm_linear_no_cap", "svm", "lin_A"),
]

warnings.filterwarnings("ignore")
cmp = wg2 = qcp = G = svc = fv = data = kernels = geometry = Kmod = None


def slug(name):
    return "c_" + name.replace(":", "_")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_code(which=("cmp",)):
    global cmp, wg2, qcp, G, svc, fv, data, kernels, geometry, Kmod
    if cmp is None:
        cmp = _load("cmp_run", os.path.join(CMP, "cmp_run.py"))
        wg2 = cmp.load_wg2()
        data, kernels, geometry = wg2.data, wg2.kernels, wg2.geometry
        assert wg2.CAP_Q == 50_000_000 and wg2.CAP_RBF == 50_000_000 and wg2.CAP_FULL == 5_000_000 and wg2.K_MAX == 4
    if "kern" in which and Kmod is None:
        Kmod = _load("flq_kernels", os.path.join(FLQ, "flq_kernels.py"))
    if "qcp" in which and qcp is None:
        if MLP not in sys.path:
            sys.path.insert(0, MLP)
        qcp = _load("qcp_run", os.path.join(MLP, "qcp_run.py"))
        qcp.load_cmp()
        G = qcp.G
    if "svc" in which and svc is None:
        svc = _load("svc_run", os.path.join(SVCD, "svc_run.py"))
        svc.load_code()
        assert svc.K_STAR == 5 and svc.ARMS == ["q", "rbf", "lin"]
    if "fv" in which and fv is None:
        fv = _load("fv_run", os.path.join(FV, "fv_run.py"))


def code_md5():
    h = hashlib.md5()
    for f in [
        os.path.join(HERE, "flqto_run.py"),
        os.path.join(FLQ, "flq_kernels.py"),
        os.path.join(FV, "fv_run.py"),
        os.path.join(WG2, "wg2_run.py"),
        os.path.join(CMP, "cmp_run.py"),
        os.path.join(MLP, "qcp_run.py"),
        os.path.join(MLP, "qcp_grid.py"),
        os.path.join(MLP, "stage_grids.json"),
        os.path.join(SVCD, "svc_run.py"),
        os.path.join(REPO, "qml_exact", "data.py"),
        os.path.join(REPO, "qml_exact", "kernels.py"),
        os.path.join(REPO, "qml_exact", "geometry.py"),
        os.path.join(REPO, "qml_exact", "svm.py"),
        os.path.join(REPO, "qve", "process.py"),
    ]:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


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
    checked = {"flqto_run.py": os.path.realpath(__file__)}
    for k, m in [
        ("cmp_run", cmp),
        ("wg2_run", wg2),
        ("qcp_run", qcp),
        ("qcp_grid", G),
        ("svc_run", svc),
        ("fv_run", fv),
        ("flq_kernels", Kmod),
        ("qml_exact.data", data),
        ("qml_exact.kernels", kernels),
        ("qml_exact.geometry", geometry),
    ]:
        if m is not None and getattr(m, "__file__", None):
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


def unit_name(model, q, seed):
    return f"{MODEL_LABEL[model]}_{VARIANT}_q{q}_s{seed}"


def parse_unit(s):
    model, q, seed = s.split(":")
    return model, int(q), int(seed)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def off_stats(K, tag):
    off = K[~np.eye(len(K), dtype=bool)]
    return {
        f"{tag}_mean": float(off.mean()),
        f"{tag}_sd": float(off.std()),
        f"{tag}_median": float(np.median(off)),
        f"{tag}_min": float(off.min()),
        f"{tag}_max": float(off.max()),
    }


class Ctx:
    def __init__(self, a, model, q, seed):
        self.model, self.q, self.seed = model, int(q), int(seed)
        self.name = unit_name(self.model, self.q, self.seed)
        self.out = a.out
        self.tmp = a.tmp
        self.ckpt_dir = a.ckpt_dir
        self.n_jobs = a.n_jobs
        self.sv_mem_gb = a.sv_mem_gb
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
            json.dump(obj, fh, default=_default)
        os.replace(tmp, self.ckpt_path)

    def done(self, key):
        return key in self._read_ckpt()

    def save(self, key, d):
        ck = self._read_ckpt()
        ck[key] = d
        self._write_ckpt(ck)

    def load(self, key):
        return self._read_ckpt()[key]

    def cleanup_ckpt(self):
        for suffix in [".json", "_fits.csv", "_fits_qx.csv", "_pca_cv.csv", "_full_cv.csv"]:
            p = os.path.join(self.ckpt_dir, self.name + suffix)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


class UnitData:
    def __init__(self, c):
        from sklearn.model_selection import StratifiedKFold

        self.c = c
        self.model, self.q, self.seed, self.name = c.model, c.q, c.seed, c.name
        z = np.load(c.cache, allow_pickle=False)
        self.F_tr, self.F_te, self.y_tr, self.y_te = z["F_tr"], z["F_te"], z["y_tr"], z["y_te"]
        self.info = json.loads(str(z["info"]))
        self.N = len(self.y_tr)
        self.folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed).split(np.zeros(self.N), self.y_tr))
        self._full = None

    def kernel(self):
        return np.load(self.c.kq_path)

    def full(self):
        if self._full is None:
            from sklearn.preprocessing import StandardScaler

            X, y_ins, _, _ = data.load_xy_model(self.model, self.seed)
            X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, self.seed)
            del X
            assert len(X_tr) == self.N and len(X_te) == len(self.y_te)
            sc = StandardScaler().fit(X_tr)
            self._full = (sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64))
        return self._full


def step_build(c):
    load_code(("cmp", "kern"))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    from sklearn.metrics.pairwise import rbf_kernel

    t0 = time.time()
    X, y_ins, _, _ = data.load_xy_model(c.model, c.seed)
    X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, c.seed)
    del X

    # Exact 1-line unclipped TO MinMax change (fix_leakage=True, pi_angles=False, zero clip())
    F_tr, F_te = data.data_prepare_cv(int(c.q), X_tr, X_te, fix_leakage=c.fix_leakage, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    del X_tr, X_te

    max_abs_train = float(np.abs(F_tr).max())
    max_abs_test = float(np.abs(F_te).max())
    rows_outside = int((np.abs(F_te) > 1.0).any(axis=1).sum())

    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    xp, backend = Kmod.get_xp(False)  # CPU numpy
    method = "sv" if c.q <= max(Q_SV) else "mps"
    info = {
        "prep": "train_only" if c.fix_leakage else "transductive_repro",
        "model": MODEL_LABEL[c.model],
        "variant": VARIANT,
        "q": c.q,
        "seed": c.seed,
        "n_train": int(N),
        "n_test": int(n_te),
        "max_abs_train_angle": max_abs_train,
        "max_abs_test_angle": max_abs_test,
        "test_rows_outside_range": rows_outside,
        "host_build": socket.gethostname(),
        "cpu_model_build": cpu_model(),
        "kernel_method": {"sv": "exact state vectors", "mps": f"matrix product state, bond dimension {CHI}"}[method],
        "backend": backend,
        "tol_kernel": TOL_K,
    }

    K_mps, i_mps = Kmod.mps_svd_gram(F_u, CHI, xp=xp)
    K_mpo, i_mpo = Kmod.mpo_gram(F_u, xp=xp)
    info.update(i_mps)
    info.update(i_mpo)
    info["check_max_abs_mps_vs_circuit_tensor_network"] = float(np.abs(K_mps - K_mpo).max())
    checks = [info["check_max_abs_mps_vs_circuit_tensor_network"]]

    if method == "sv":
        K_raw, i_sv = Kmod.sv_gram_cpu(F_u, threads=c.n_jobs, mem_bytes=c.sv_mem_gb * 1e9, log=lambda m: print(m, flush=True))
        i_sv["sv_device"] = "CPU"
        info.update(i_sv)
        info["check_max_abs_state_vector_vs_mps"] = float(np.abs(K_raw - K_mps).max())
        info["check_max_abs_state_vector_vs_circuit_tensor_network"] = float(np.abs(K_raw - K_mpo).max())
        checks += [info["check_max_abs_state_vector_vs_mps"], info["check_max_abs_state_vector_vs_circuit_tensor_network"]]
        info["check_n_rounded_entries_differ_state_vector_vs_mps"] = int((Kmod.as_stored(K_raw) != Kmod.as_stored(K_mps)).sum())
    else:
        K_raw = K_mps
        if c.q in Q_SV_SAMPLE:
            rng = np.random.RandomState(20261120 + 1000 * c.q + 10 * c.seed + MODEL_LIST.index(c.model))
            rows_s = np.sort(rng.choice(len(F_u), size=SV_SAMPLE_ROWS, replace=False))
            K_s, i_s = Kmod.sv_gram_cpu(F_u[rows_s], threads=c.n_jobs, mem_bytes=c.sv_mem_gb * 1e9)
            K_m = K_mps[np.ix_(rows_s, rows_s)]
            info.update(
                {
                    "sv_sample_rows": SV_SAMPLE_ROWS,
                    "sv_sample_pairs": SV_SAMPLE_ROWS * (SV_SAMPLE_ROWS - 1) // 2,
                    "sv_sample_device": "CPU",
                    "sv_sample_sec": i_s["sv_sec"],
                    "check_max_abs_state_vector_sample_vs_mps": float(np.abs(K_s - K_m).max()),
                    "check_n_rounded_entries_differ_state_vector_sample_vs_mps": int((np.round(K_s, 8) != np.round(K_m, 8)).sum()),
                }
            )
            checks.append(info["check_max_abs_state_vector_sample_vs_mps"])
            info["kernel_method"] = f"matrix product state, bond dimension {CHI} (exact state vectors on {info['sv_sample_pairs']} random pairs of the unit)"
            del K_s, K_m

    info["check_n_rounded_entries_differ_mps_vs_circuit_tensor_network"] = int((Kmod.as_stored(K_mps) != Kmod.as_stored(K_mpo)).sum())
    del K_mpo
    info["kernel_checks_within_tolerance"] = int(max(checks) <= TOL_K)
    info["kernel_checks_largest"] = float(max(checks))
    if not info["kernel_checks_within_tolerance"]:
        raise SystemExit(f"{c.name}: kernel checks differ by {max(checks):.2e} > {TOL_K:.0e}")

    Kq_u = Kmod.as_stored(K_raw)
    conc = geometry.concentration(Kq_u[:N, :N])
    info.update({k: conc[k] for k in ["offdiag_mean", "offdiag_sd", "offdiag_frac_lt_1e-3", "offdiag_frac_lt_1e-2", "eff_rank"]})
    info.update(off_stats(K_raw[:N, :N], "offdiag_unrounded"))
    off = Kq_u[:N, :N][~np.eye(N, dtype=bool)]
    info["offdiag_frac_rounded_to_zero"] = float((off == 0.0).mean())
    del off, K_raw, K_mps

    s_pca = kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    y01 = wg2.canonical(syn["huang"])
    y_tr, y_te = y01[:N], y01[N:]
    ok = (
        min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS
        and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS
    )
    lam = wg2.LAMBDA_MAIN * N
    eq, er = geometry.eigh_trace_normalised(Kq_u[:N, :N]), geometry.eigh_trace_normalised(Kr_u[:N, :N])
    info.update(
        {
            "pos_frac_train": float(y_tr.mean()),
            "pos_frac_test": float(y_te.mean()),
            "degenerate": int(not ok),
            "rbf_gamma_scale": float(s_pca),
            "g_rbf_to_q": geometry.geometric_difference(*er, *eq, lam),
            "g_centred_rbf_to_q_union": float(syn["g_centred_rbf_to_q"]),
            "min_eig_train_gram": float(np.linalg.eigvalsh(Kq_u[:N, :N])[0]),
            "build_sec": round(time.time() - t0, 1),
            "build_n_cpus": int(c.n_jobs),
        }
    )
    del Kr_u

    tmpk = c.kq_path + f".tmp{os.getpid()}.npy"
    np.save(tmpk, Kq_u)
    os.replace(tmpk, c.kq_path)
    tmpw = c.cache + f".tmp{os.getpid()}.npz"
    np.savez(tmpw, F_tr=F_tr, F_te=F_te, y_tr=y_tr, y_te=y_te, info=np.array(json.dumps(info, default=_default)))
    os.replace(tmpw, c.cache)
    c.save("build", info)
    print(
        f"{c.name} built: prep={info['prep']} N={N}/{n_te} degenerate={info['degenerate']} "
        f"max_abs_train={max_abs_train:.6f} max_abs_test={max_abs_test:.6f} outside={rows_outside} "
        f"kdiff={info['kernel_checks_largest']:.1e} offdiag={info['offdiag_mean']:.4f} [{info['build_sec']:.1f}s]",
        flush=True,
    )


def set_svc_unit(u, with_kernel=True):
    svc.U.clear()
    svc.U.update({"seed": u.seed, "F_tr": u.F_tr, "F_te": u.F_te, "y_tr": u.y_tr, "y_te": u.y_te, "s_pca": kernels.gamma_scale(u.F_tr), "folds": u.folds})
    if with_kernel:
        Kq_u = u.kernel()
        svc.U.update({"K_tr": Kq_u[: u.N, : u.N], "K_te": Kq_u[u.N :, : u.N]})


def arm_svm(u, c):
    load_code(("cmp", "svc"))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    set_svc_unit(u)
    svc.U["cands"] = {arm: svc.candidates(arm) for arm in svc.ARMS}
    fits_path = os.path.join(c.ckpt_dir, u.name + "_fits.csv")
    fits = svc.Fits(fits_path, LIMIT)
    row = {"limit_sec": LIMIT}
    t0 = time.time()
    cv_tasks = [(arm, "cap", ci, f) for arm in svc.ARMS for ci in range(len(svc.U["cands"][arm])) for f in range(5)]
    fits.run(cv_tasks, c.n_jobs, None)
    t_cap = time.time() - t0
    nocap_tasks = [(arm, "nocap", ci, f) for arm in svc.ARMS for ci in range(len(svc.U["cands"][arm])) for f in range(5)]
    nocap_tasks.sort(key=lambda t: (-svc.U["cands"][t[0]][t[2]][0], svc.ARMS.index(t[0]), t[2], t[3]))
    fits.run(nocap_tasks, c.n_jobs, LIMIT)
    t_nocap = time.time() - t0 - t_cap
    for arm in svc.ARMS:
        cands = svc.U["cands"][arm]
        idx = list(range(len(cands)))
        a_cap, hit, a_no, conv = svc.cv_table(fits, arm, len(cands))
        cv_cap = np.average(a_cap, axis=1)
        row.update({f"{arm}_n_cand": len(cands), f"{arm}_n_cv_fits": int(a_cap.size), f"{arm}_cap_n_cv_hit": int(hit.sum())})
        i_cap = svc.first_max_index(cv_cap, idx)
        fits.run([(arm, "cap", i_cap, -1)], c.n_jobs, None)
        r = fits.get(arm, "cap", i_cap, -1)
        row.update(
            {
                f"{arm}_cap_ci": i_cap,
                f"{arm}_cap_C": cands[i_cap][0],
                f"{arm}_cap_gamma": cands[i_cap][2],
                f"{arm}_cap_cv_acc": float(cv_cap[i_cap]),
                f"{arm}_cap_pick_hit_cap": int(r["hit_cap"]),
            }
        )
        row.update({f"{arm}_cap_{m}": float(r[m]) for m in svc.METRICS})
        nc = [fits.get(arm, "nocap", ci, f) for ci in idx for f in range(5)]
        ok_ = [x for x in nc if x["status"] == "ok"]
        row.update(
            {
                f"{arm}_nocap_n_cv_run": len(nc),
                f"{arm}_nocap_n_cv_ended": len(ok_),
                f"{arm}_nocap_n_cv_not_ended": len(nc) - len(ok_),
                f"{arm}_nocap_max_iter_ended": int(max([x["n_iter"] for x in ok_], default=0)),
                f"{arm}_nocap_max_sec_ended": float(max([x["sec"] for x in ok_], default=0.0)),
                f"{arm}_nocap_sum_sec": float(sum(x["sec"] for x in nc)),
            }
        )
        nohit = hit == 0
        d = np.abs(a_cap - a_no)[nohit]
        it_same = [
            int(fits.get(arm, "cap", ci, f)["n_iter"]) == int(fits.get(arm, "nocap", ci, f)["n_iter"])
            for ci in idx
            for f in range(5)
            if hit[ci, f] == 0 and conv[ci, f] == 1
        ]
        row.update(
            {
                f"{arm}_nohit_n": int(nohit.sum()),
                f"{arm}_nohit_max_absdiff_acc": float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                f"{arm}_nohit_n_iterations_differ": int(len(it_same) - sum(it_same)),
            }
        )
        a_A = np.where(conv == 1, a_no, a_cap)
        cv_A = np.average(a_A, axis=1)
        i_A = svc.first_max_index(cv_A, idx)
        ok_pts = [ci for ci in idx if conv[ci].sum() == 5]
        cv_B = np.average(np.where(conv == 1, a_no, -np.inf), axis=1)
        dropped = 0
        while True:
            assert ok_pts, f"{arm}: no grid point with five CV fits and a refit that ended without a cap"
            i_B = svc.first_max_index(cv_B, ok_pts)
            fits.run(list(dict.fromkeys([(arm, "nocap", i_A, -1), (arm, "nocap", i_B, -1)])), c.n_jobs, LIMIT)
            if fits.get(arm, "nocap", i_B, -1)["status"] == "ok":
                break
            ok_pts.remove(i_B)
            dropped += 1
        rA = fits.get(arm, "nocap", i_A, -1)
        A_ended = int(rA["status"] == "ok")
        if not A_ended:
            fits.run([(arm, "cap", i_A, -1)], c.n_jobs, None)
            rA = fits.get(arm, "cap", i_A, -1)
        rB = fits.get(arm, "nocap", i_B, -1)
        for tag, i, r_, cv in [("A", i_A, rA, cv_A), ("B", i_B, rB, cv_B)]:
            row.update(
                {
                    f"{arm}_{tag}_ci": i,
                    f"{arm}_{tag}_C": cands[i][0],
                    f"{arm}_{tag}_gamma": cands[i][2],
                    f"{arm}_{tag}_cv_acc": float(cv[i]),
                    f"{arm}_{tag}_same_pick_as_cap": int(i == i_cap),
                    f"{arm}_{tag}_refit_n_iter": int(r_["n_iter"]),
                }
            )
            row.update({f"{arm}_{tag}_{m}": float(r_[m]) for m in svc.METRICS})
        Cs = sorted(set(c_[0] for c_ in cands))
        row.update(
            {
                f"{arm}_A_pick_cv_fits_not_ended": int(5 - conv[i_A].sum()),
                f"{arm}_A_refit_ended_without_cap": A_ended,
                f"{arm}_A_C_lo": int(cands[i_A][0] == Cs[0]),
                f"{arm}_A_C_hi": int(cands[i_A][0] == Cs[-1]),
                f"{arm}_B_n_points_removed": len(idx) - len(ok_pts),
                f"{arm}_B_n_picks_dropped_for_the_refit": dropped,
                f"{arm}_B_same_pick_as_A": int(i_A == i_B),
            }
        )
        if arm == "rbf":
            nums = [c_[3] for c_ in cands]
            row.update(
                {
                    "rbf_A_gamma_value": float(cands[i_A][3]),
                    "rbf_A_gamma_lo": int(cands[i_A][3] <= min(nums)),
                    "rbf_A_gamma_hi": int(cands[i_A][3] >= max(nums)),
                }
            )
    row["sec_cap_pass"], row["sec_nocap_pass"] = round(t_cap, 1), round(t_nocap, 1)
    row["n_fits_failed"] = int(sum(str(r["status"]).startswith("failed") for r in fits.rows.values()))
    assert row["n_fits_failed"] == 0, "SVM fit failed"
    if os.path.exists(fits_path):
        try:
            os.remove(fits_path)
        except OSError:
            pass
    return row


def arm_qx(u, c):
    load_code(("cmp", "svc"))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    set_svc_unit(u)
    svc.U["cands"] = {"q": [(C, None, "", np.nan) for C in CX]}
    fits_path = os.path.join(c.ckpt_dir, u.name + "_fits_qx.csv")
    fits = svc.Fits(fits_path, LIMIT)
    tasks = [("q", "nocap", ci, f) for ci in range(len(CX)) for f in range(-1, 5)]
    tasks.sort(key=lambda t: (-CX[t[2]], t[3]))
    fits.run(tasks, c.n_jobs, LIMIT)
    redo = [("q", "cap", ci, f) for _, _, ci, f in tasks if fits.get("q", "nocap", ci, f)["status"] != "ok"]
    fits.run(redo, c.n_jobs, None)
    cv, acc, bacc, auc, itmax, n_not = [], [], [], [], [], 0
    for ci in range(len(CX)):
        rr = []
        for f in range(-1, 5):
            r = fits.get("q", "nocap", ci, f)
            if r["status"] != "ok":
                n_not += 1
                r = fits.get("q", "cap", ci, f)
            assert r["status"] == "ok", f"quantum SVM fit failed: C={CX[ci]} fold {f}: {r['status']}"
            rr.append(r)
        cv.append(float(np.average(np.array([[x["acc"] for x in rr[1:]]], dtype=float), axis=1)[0]))
        acc.append(float(rr[0]["acc"]))
        bacc.append(float(rr[0]["bacc"]))
        auc.append(float(rr[0]["auc"]))
        itmax.append(int(max(x["n_iter"] for x in rr)))
    if os.path.exists(fits_path):
        try:
            os.remove(fits_path)
        except OSError:
            pass
    return {
        "qx_C": ";".join(f"{C:g}" for C in CX),
        "qx_cv_acc": ";".join(repr(v) for v in cv),
        "qx_acc": ";".join(repr(v) for v in acc),
        "qx_bacc": ";".join(repr(v) for v in bacc),
        "qx_auc": ";".join(repr(v) for v in auc),
        "qx_max_iter": ";".join(str(v) for v in itmax),
        "qx_n_fits_not_ended_within_limit": int(n_not),
        "qx_n_fits": int(len(tasks)),
    }


def arm_wg2x(u, c):
    load_code(("cmp",))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    out = {}
    out.update(wg2.arm_classical("pca_logreg", "logreg", u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, c.n_jobs))
    G_tr, G_te = u.full()
    s_full = float(1.0 / (G_tr.shape[1] * G_tr.var()))
    out["full_gamma_scale"] = s_full
    out.update(wg2.arm_classical("full_rbf", "rbf", G_tr, u.y_tr, G_te, u.y_te, u.seed, c.n_jobs, s=s_full, cap=wg2.CAP_FULL))
    out.update(wg2.arm_classical("full_logreg", "logreg", G_tr, u.y_tr, G_te, u.y_te, u.seed, c.n_jobs))
    return out


def arm_orig(u, c):
    load_code(("cmp", "fv"))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    out = {}
    out.update(fv.classical_arms(u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, c.n_jobs, "pca"))
    G_tr, G_te = u.full()
    out.update(fv.classical_arms(G_tr, u.y_tr, G_te, u.y_te, u.seed, c.n_jobs, "full"))
    return out


def arm_cmp_pca(u, c):
    load_code(("cmp",))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    from sklearn.metrics.pairwise import rbf_kernel

    F_u = np.vstack([u.F_tr, u.F_te])
    s_pca = kernels.gamma_scale(u.F_tr)
    out = {}
    grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g))) for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
    out.update(cmp.arm_krr("krr_rbf", grams, u.y_tr, u.y_te, u.seed))
    out.update(cmp.arm_grid("pca_mlp_rt", "mlp", u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, c.n_jobs))
    out.update(cmp.arm_grid("pca_hgb_rt", "hgb", u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, c.n_jobs))
    return out


def arm_cmp_full(u, c):
    load_code(("cmp",))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    G_tr, G_te = u.full()
    out = {}
    out.update(cmp.arm_grid("full_mlp_rt", "mlp", G_tr, u.y_tr, G_te, u.y_te, u.seed, c.n_jobs))
    out.update(cmp.arm_grid("full_hgb_rt", "hgb", G_tr, u.y_tr, G_te, u.y_te, u.seed, c.n_jobs))
    return out


def ladder_points(fs, top_stage):
    grids = G.load()
    first, traj = {}, {}
    for k in range(top_stage + 1):
        lists = grids["stages"][str(k)].get(fs)
        if lists is None:
            continue
        for i, p in enumerate(G.points(lists)):
            kk = G.key(*p)
            if kk not in first:
                first[kk] = {
                    "key": kk,
                    "stage": k,
                    "order": i,
                    "alpha": float(p[0]),
                    "net": tuple(p[1]),
                    "lr": float(p[2]),
                    "pat": int(p[3]),
                    "cap": int(G.cap_of(*p)),
                }
                traj.setdefault((float(p[0]), tuple(p[1]), float(p[2])), []).append((int(p[3]), int(G.cap_of(*p))))
    return first, {t: sorted(v) for t, v in traj.items()}


def _traj_job(fn, t, f, X, y, tr, va, variants, seed):
    return t, f, fn(X, y, tr, va, t[0], t[1], t[2], variants, seed)


def ladder_cv(rows, path, X, y, folds, first, traj, seed, n_jobs):
    index = {r["key"] for r in rows}
    todo = [t for t in traj if not all(G.key(t[0], t[1], t[2], p) in index for p, _ in traj[t])]
    todo.sort(key=lambda t: -qcp.n_weights(t[1], X.shape[1]))
    nf = len(folds)
    st = {"n_new_fits_per_fold": len(todo), "cv_fits_at_limit": 0, "max_cv_epochs": 0, "n_cv_fits_failed": 0}
    got, last, n_done = {}, time.time(), 0
    if todo:
        with parallel_backend("loky", inner_max_num_threads=1):
            gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                delayed(_traj_job)(qcp.traj_fold, t, f, X, y, folds[f][0], folds[f][1], traj[t], seed) for t in todo for f in range(nf)
            )
            for t, f, res in gen:
                t = (float(t[0]), tuple(t[1]), float(t[2]))
                got.setdefault(t, {})[f] = res
                if len(got[t]) < nf:
                    continue
                rr = [got[t][k] for k in range(nf)]
                del got[t]
                sec = sum(r[1] for r in rr)
                for j, (p, cap) in enumerate(traj[t]):
                    kk = G.key(t[0], t[1], t[2], p)
                    if kk in index:
                        continue
                    acc = np.array([[r[0][j][0] for r in rr]], dtype=float)
                    ep = [r[0][j][1] for r in rr]
                    fr = first[kk]
                    row = {
                        "key": kk,
                        "stage": fr["stage"],
                        "order": fr["order"],
                        "alpha": float(t[0]),
                        "net": G.net_str(t[1]),
                        "lr": float(t[2]),
                        "pat": int(p),
                        "cap": int(cap),
                    }
                    row.update({f"f{k}": float(acc[0, k]) for k in range(nf)})
                    row["cv"] = float(np.average(acc, axis=1)[0])
                    row.update({"ep_mean": float(np.mean(ep)), "ep_max": int(max(ep)), "n_at_cap": int(sum(r[0][j][2] for r in rr)), "fit_sec": round(sec, 2)})
                    rows.append(row)
                    index.add(kk)
                n_done += 1
                if time.time() - last > 120:
                    qcp.save_table(rows, path)
                    last = time.time()
                    print(f"    perceptron: {n_done}/{len(todo)} fits/fold stored", flush=True)
        qcp.save_table(rows, path)
        print(f"    perceptron: {n_done}/{len(todo)} fits/fold stored", flush=True)
    for r in rows:
        st["cv_fits_at_limit"] += int(r["n_at_cap"])
        st["max_cv_epochs"] = max(st["max_cv_epochs"], int(r["ep_max"]))
        st["n_cv_fits_failed"] += int(sum(np.isnan(float(r[f"f{f}"])) for f in range(nf)))
    return st


def arm_mlp(u, c, fs, top_stage=None):
    load_code(("cmp", "qcp"))
    if c.assert_export_root:
        assert_clean_export_imports(c.assert_export_root)
    top = MLP_TOP[fs] if top_stage is None else int(top_stage)
    X_tr, X_te = (u.F_tr, u.F_te) if fs == "pca" else u.full()
    first, traj = ladder_points(fs, top)
    cv_path = os.path.join(c.ckpt_dir, f"{u.name}_{fs}_cv.csv")
    rows = qcp.load_table(cv_path)
    st = ladder_cv(rows, cv_path, X_tr, u.y_tr, u.folds, first, traj, u.seed, c.n_jobs)
    rows = qcp.load_table(cv_path)
    assert len(rows) == len(first) and {r["key"] for r in rows} == set(first), "stored CV table incomplete"
    out = {f"mlp_{fs}_top_stage": top, f"mlp_{fs}_n_points": len(rows), f"mlp_{fs}_n_fits_per_fold": len(traj)}
    out.update({f"mlp_{fs}_{k}": v for k, v in st.items()})
    for k in range(top + 1):
        bp, pool = qcp.pick_of(rows, k)
        out.update({f"mlp_{fs}_s{k}_cv_acc": float(bp["cv"]), f"mlp_{fs}_s{k}_key": bp["key"], f"mlp_{fs}_s{k}_n_pool": len(pool)})
    bp, pool = qcp.pick_of(rows, top)
    sc, ep, lim = qcp.refit(X_tr, u.y_tr, X_te, u.y_te, bp, u.seed)
    out.update(
        {
            f"mlp_{fs}_alpha": float(bp["alpha"]),
            f"mlp_{fs}_net": str(bp["net"]),
            f"mlp_{fs}_lr": float(bp["lr"]),
            f"mlp_{fs}_pat": int(bp["pat"]),
            f"mlp_{fs}_cap": int(bp["cap"]),
            f"mlp_{fs}_pick_stage": int(bp["stage"]),
            f"mlp_{fs}_cv_acc": float(bp["cv"]),
            f"mlp_{fs}_refit_epochs": ep,
            f"mlp_{fs}_refit_at_limit": lim,
        }
    )
    out.update({f"mlp_{fs}_{m}": float(v) for m, v in sc.items()})
    if os.path.exists(cv_path):
        try:
            os.remove(cv_path)
        except OSError:
            pass
    return out


def step_arm(c, arm, mlp_last_pca=None, mlp_last_full=None):
    if c.done(arm):
        print(f"{c.name} {arm}: done before (checkpoint)", flush=True)
        return
    load_code(("cmp",))
    u = UnitData(c)
    if u.info.get("degenerate", 0):
        print(f"{c.name} {arm}: degenerate label, skipped", flush=True)
        return
    t0 = time.time()
    fn_map = {
        "svm": arm_svm,
        "qx": arm_qx,
        "wg2x": arm_wg2x,
        "orig": arm_orig,
        "cmp_pca": arm_cmp_pca,
        "cmp_full": arm_cmp_full,
        "mlp_full": lambda u_, c_: arm_mlp(u_, c_, "full", mlp_last_full),
        "mlp_pca": lambda u_, c_: arm_mlp(u_, c_, "pca", mlp_last_pca),
    }
    out = fn_map[arm](u, c)
    out[f"{arm}_sec"] = round(time.time() - t0, 1)
    out[f"{arm}_host"] = socket.gethostname()
    out[f"{arm}_cpu_model"] = cpu_model()
    out[f"{arm}_n_cpus"] = int(c.n_jobs)
    c.save(arm, out)
    print(f"{c.name} {arm} done [{out[f'{arm}_sec']:.1f}s]", flush=True)


def step_collect(c):
    ck = c._read_ckpt()
    assert "build" in ck, f"{c.name}: build missing"
    row = dict(ck["build"])
    row["code_md5"] = code_md5()
    row["slurm_node"] = socket.gethostname()
    if row.get("degenerate", 0):
        tmp = c.dest + f".tmp{os.getpid()}"
        pd.DataFrame([row]).to_csv(tmp, index=False)
        os.replace(tmp, c.dest)
        c.cleanup_ckpt()
        print(f"{c.name} collected: degenerate label", flush=True)
        return
    for arm in ARMS:
        assert arm in ck, f"{c.name}: arm {arm} missing"
        row.update(ck[arm])
    # Exact 19-candidate best classical selection (POOL order, first max CV accuracy)
    cv_vals = []
    acc_vals = []
    for cname, _arm, pref in POOL:
        cv_v = float(row[f"{pref}_cv_acc"])
        acc_v = float(row[f"{pref}_acc"])
        row[f"{slug(cname)}_cv_acc"] = cv_v
        row[f"{slug(cname)}_acc"] = acc_v
        cv_vals.append(cv_v)
        acc_vals.append(acc_v)
    j = int(np.argmax(np.array(cv_vals, dtype=float)))
    row["n_candidates"] = len(POOL)
    row["best_all_pick"] = POOL[j][0]
    row["best_all_cv_acc"] = float(cv_vals[j])
    row["best_all_acc"] = float(acc_vals[j])
    row["lead_best"] = float(row["q_A_acc"]) - float(row["best_all_acc"])
    row["lead_rbf"] = float(row["q_A_acc"]) - float(row["rbf_A_acc"])
    tmp = c.dest + f".tmp{os.getpid()}"
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, c.dest)
    c.cleanup_ckpt()
    print(f"{c.name} collected -> {os.path.basename(c.dest)}", flush=True)


def step_conc_batch(a):
    """All 200 q <= 16 TO concentration units into ONE consolidated CSV parts/conc_q4_16.csv."""
    load_code(("cmp", "kern"))
    dest = os.path.join(a.out, "conc_q4_16.csv")
    os.makedirs(a.out, exist_ok=True)
    xp, backend = Kmod.get_xp(False)
    rows = []
    t_all = time.time()
    for model in MODEL_LIST:
        for q in Q_STORED:
            for seed in range(20):
                t0 = time.time()
                X, y_ins, _, _ = data.load_xy_model(model, seed)
                X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, seed)
                del X
                F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
                F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
                del X_tr, X_te
                N = len(F_tr)
                F_u = np.vstack([F_tr, F_te])
                K_mps, i_mps = Kmod.mps_svd_gram(F_u, CHI, xp=xp)
                K_mpo, i_mpo = Kmod.mpo_gram(F_u, xp=xp)
                diff = float(np.abs(K_mps - K_mpo).max())
                assert diff <= TOL_K, f"conc {model}:{q}:{seed} diff {diff:.2e} > {TOL_K}"
                Kq_u = Kmod.as_stored(K_mps)
                conc = geometry.concentration(Kq_u[:N, :N])
                off = Kq_u[:N, :N][~np.eye(N, dtype=bool)]
                r = {
                    "prep": "train_only",
                    "model": MODEL_LABEL[model],
                    "variant": VARIANT,
                    "q": int(q),
                    "seed": int(seed),
                    "n_train": int(N),
                    "n_test": int(len(F_te)),
                    "max_abs_train_angle": float(np.abs(F_tr).max()),
                    "max_abs_test_angle": float(np.abs(F_te).max()),
                    "test_rows_outside_range": int((np.abs(F_te) > 1.0).any(axis=1).sum()),
                    "check_max_abs_mps_vs_circuit_tensor_network": diff,
                    "mps_discarded_weight_max": float(i_mps["mps_discarded_weight_max"]),
                    "offdiag_frac_rounded_to_zero": float((off == 0.0).mean()),
                    "host": socket.gethostname(),
                    "sec": round(time.time() - t0, 2),
                }
                r.update({k: conc[k] for k in ["offdiag_mean", "offdiag_sd", "offdiag_frac_lt_1e-3", "offdiag_frac_lt_1e-2", "eff_rank"]})
                r.update(off_stats(K_mps[:N, :N], "offdiag_unrounded"))
                rows.append(r)
            print(f"conc done: {model} q={q} (20 seeds) [{time.time() - t_all:.1f}s]", flush=True)
    tmp = dest + f".tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    print(f"conc_q4_16 written: {len(rows)} rows -> {dest}", flush=True)


def step_svspot(a):
    """8 exact statevector spot checks on TO angles at q=28 (16 rows/120 pairs) and q=32 (4 rows/6 pairs)."""
    load_code(("cmp", "kern"))
    if FLQ not in sys.path:
        sys.path.insert(0, FLQ)
    svchk = _load("flq_svcheck", os.path.join(FLQ, "flq_svcheck.py"))
    dest = os.path.join(a.out, "sv_spot_check.csv")
    os.makedirs(a.out, exist_ok=True)
    xp, _ = Kmod.get_xp(False)
    rows = []
    for q, nrows, max_states in [(28, 16, 16), (32, 4, 2)]:
        for model in MODEL_LIST:
            for seed in [0, 10]:
                t0 = time.time()
                X, y_ins, _, _ = data.load_xy_model(model, seed)
                X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, seed)
                del X
                F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
                F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
                del X_tr, X_te
                F_u = np.vstack([F_tr, F_te])
                # Pin the test row with maximum |angle| (>1.0) plus random remaining rows so unclipped angles are always tested
                rng = np.random.RandomState(20261129 + 1000 * q + 10 * seed + MODEL_LIST.index(model))
                te_max_rel = int(np.argmax(np.abs(F_te).max(axis=1)))
                pin_idx = len(F_tr) + te_max_rel
                pool_idx = np.array([i for i in range(len(F_u)) if i != pin_idx], dtype=int)
                rest = rng.choice(pool_idx, size=nrows - 1, replace=False)
                idx = np.sort(np.concatenate([[pin_idx], rest]))
                F_s = F_u[idx]
                K_mps, i_mps = Kmod.mps_svd_gram(F_s, CHI, xp=xp)
                K_mpo, _ = Kmod.mpo_gram(F_s, xp=xp)
                K_lean, built_lean = svchk.lean_kernel(F_s, threads=a.n_jobs, max_states=max_states)
                diff_mps = float(np.abs(K_lean - K_mps).max())
                diff_mpo = float(np.abs(K_lean - K_mpo).max())
                diff_mm = float(np.abs(K_mps - K_mpo).max())
                assert max(diff_mps, diff_mpo, diff_mm) <= TOL_K, f"svspot {model}:{q}:{seed} exceeded TOL_K"
                r = {
                    "prep": "train_only",
                    "model": MODEL_LABEL[model],
                    "q": int(q),
                    "seed": int(seed),
                    "n_rows": int(nrows),
                    "n_pairs": int(nrows * (nrows - 1) // 2),
                    "sample_max_abs_angle": float(np.abs(F_s).max()),
                    "unit_max_abs_test_angle": float(np.abs(F_te).max()),
                    "max_abs_state_vector_vs_mps": diff_mps,
                    "max_abs_state_vector_vs_tensor_network": diff_mpo,
                    "max_abs_mps_vs_tensor_network": diff_mm,
                    "mps_discarded_weight_max": float(i_mps["mps_discarded_weight_max"]),
                    "tolerance": TOL_K,
                    "within_tolerance": int(max(diff_mps, diff_mpo, diff_mm) <= TOL_K),
                    "n_rounded_entries_differ_sv_vs_mps": int((Kmod.as_stored(K_lean) != Kmod.as_stored(K_mps)).sum()),
                    "lean_states_built": int(built_lean),
                    "lean_max_states_in_memory": int(max_states),
                    "max_abs_diag_minus_1": float(np.abs(np.diag(K_lean) - 1.0).max()),
                    "host": socket.gethostname(),
                    "cpu_model": cpu_model(),
                    "sec": round(time.time() - t0, 1),
                }
                rows.append(r)
                print(
                    f"svspot {model} q={q} s={seed}: sv_vs_mps={diff_mps:.2e} sample_max_angle={r['sample_max_abs_angle']:.4f} [{r['sec']:.1f}s]",
                    flush=True,
                )
    tmp = dest + f".tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    print(f"sv_spot_check written: {len(rows)} rows -> {dest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["build", "arm", "collect", "conc-batch", "svspot"], required=True)
    ap.add_argument("--unit", help="model:q:seed (required for build/arm/collect)")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--tmp", default="/tmp/flqto_tmp")
    ap.add_argument("--out", default=os.path.join(HERE, "parts"))
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--sv-mem-gb", type=float, default=36.0)
    ap.add_argument("--mlp-last-pca", type=int, default=None)
    ap.add_argument("--mlp-last-full", type=int, default=None)
    ap.add_argument("--assert-export-root", default=None)
    ap.add_argument("--transductive-repro", action="store_true", help="smoke check ONLY: fix_leakage=False T-repro test")
    a = ap.parse_args()

    if a.step == "conc-batch":
        step_conc_batch(a)
        return
    if a.step == "svspot":
        step_svspot(a)
        return
    assert a.unit, "--unit required"
    model, q, seed = parse_unit(a.unit)
    c = Ctx(a, model, q, seed)
    if os.path.exists(c.dest):
        print(f"skip (done): {c.name}", flush=True)
        return
    if a.step == "build":
        step_build(c)
    elif a.step == "arm":
        assert a.arm, "--arm required"
        step_arm(c, a.arm, a.mlp_last_pca, a.mlp_last_full)
    else:
        step_collect(c)
    print(f"step {a.step} done", flush=True)


if __name__ == "__main__":
    main()
