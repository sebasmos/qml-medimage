#!/usr/bin/env python
"""Cross-node verification of S9_rerun echocardiography patient-grouped GroupKFold(3) folds and fits (CAV-09).
Imports S9/s9_run.py and S9/s9_lib.py unchanged; writes per-task aggregate JSON parts to parts/<arm>__<tid>.json
and keeps all per-row scores, CV caches, and claims in /orcd/scratch/orcd/011/sebasmos/qml_scratch/echo_cross_node/.
Zero patient/study/row identifiers or per-row values are printed or written to parts/.
"""
import argparse, ctypes, glob, hashlib, json, os, platform, socket, subprocess, sys, tempfile, time
import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
S9 = os.path.join(REPO, "results", "2026-11_method_larger_n", "S9")
S9R = os.path.join(REPO, "results", "2026-11_method_larger_n", "S9_rerun")
sys.path.insert(0, REPO)
sys.path.insert(0, S9)

import s9_lib as L
import s9_run as R
from qml_exact.kernels import mps_kernel as repo_cpu_mps_kernel

# Redirect moved top-level work paths without modifying S9/s9_lib.py
L.WORK = os.path.join(REPO, "work", "s5_scale")
L.WORK9 = os.path.join(REPO, "work", "s9_scale")
L.ECHO = os.path.join(REPO, "work", "s7_scale")

SCRATCH_ROOT = os.environ.get("ECN_SCRATCH", "/orcd/scratch/orcd/011/sebasmos/qml_scratch/echo_cross_node")
S9R_WORK = os.path.join(REPO, "work", "s9r_scale")
F4_FOLDS = os.path.join(REPO, "work", "f4_scale", "folds")
EXCLUDE_FILE = os.path.join(REPO, "work", "qrp_candidates", "exclude_nodes.txt")
EXTRA_EXCLUDE = {"node3800", "node1399", "node1400", "node2603", "node2609", "node2616", "node2634", "node2806", "node4106", "node4207"}

EXPECTED_MD5 = {
    os.path.join(S9, "s9_run.py"): "0c92d048eb951c8c2e7dc868a374e368",
    os.path.join(S9, "s9_lib.py"): "32727f068062ad2dd7471738ac15604d",
    os.path.join(S9, "grids.json"): "0e5b6b2a15f7f2016497a0fb833ed085",
    os.path.join(L.ECHO, "echo_vjepa2-vitl.npz"): "c6f5a75f888213bdf112e1abccda8ce4",
    os.path.join(L.ECHO, "echo_vjepa2.1-vitl-mimic-pt-100.npz"): "d87bfc308af28b08ecb28f6d6d39e509",
}

_C_SRC = r"""
#include <omp.h>
void mps_gram_cpu(const double *A, const double *B, double *K, int n, int NA, int NB) {
    const int sa = n * NA;
    const int sb = n * NB;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < NA; ++i) {
        for (int j = 0; j < NB; ++j) {
            double v0r = 1.0, v0i = 0.0, v1r = 0.0, v1i = 0.0;
            for (int q = 0; q < n; ++q) {
                const int ao = q * NA + i;
                const int bo = q * NB + j;
                const double a0r = A[ao],          a0i = A[sa + ao];
                const double a1r = A[2 * sa + ao], a1i = A[3 * sa + ao];
                const double zar = A[4 * sa + ao], zai = A[5 * sa + ao];
                const double b0r = B[bo],          b0i = B[sb + bo];
                const double b1r = B[2 * sb + bo], b1i = B[3 * sb + bo];
                const double zbr = B[4 * sb + bo], zbi = B[5 * sb + bo];
                const double w0r = a0r * b0r + a0i * b0i;
                const double w0i = a0r * b0i - a0i * b0r;
                const double w1r = a1r * b1r + a1i * b1i;
                const double w1i = a1r * b1i - a1i * b1r;
                const double ur  = zar * zbr + zai * zbi;
                const double ui  = zar * zbi - zai * zbr;
                const double t0r = v0r * w0r - v0i * w0i + v1r * w1r - v1i * w1i;
                const double t0i = v0r * w0i + v0i * w0r + v1r * w1i + v1i * w1r;
                const double t1r = v0r * w1r - v0i * w1i + v1r * w0r - v1i * w0i;
                const double t1i = v0r * w1i + v0i * w1r + v1r * w0i + v1i * w0r;
                v0r = ur * t0r - ui * t0i;
                v0i = ur * t0i + ui * t0r;
                v1r = ur * t1r + ui * t1i;
                v1i = ur * t1i - ui * t1r;
            }
            const double orr = v0r + v1r;
            const double oi  = v0i + v1i;
            K[(long)i * NB + j] = orr * orr + oi * oi;
        }
    }
}
"""

_LIB_MPS = None


def _get_cpu_mps_lib():
    global _LIB_MPS
    if _LIB_MPS is not None:
        return _LIB_MPS
    gcc_candidates = [
        "/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/gcc",
        "gcc",
    ]
    gcc_bin = None
    for g in gcc_candidates:
        if os.path.exists(g) or subprocess.run(["which", g], capture_output=True).returncode == 0:
            gcc_bin = g
            break
    assert gcc_bin is not None, "gcc not found for CPU MPS kernel compilation"
    tmpdir = tempfile.mkdtemp(prefix="ecn_mps_", dir=os.environ.get("SLURM_TMPDIR", "/tmp"))
    c_path = os.path.join(tmpdir, "mps_cpu.c")
    so_path = os.path.join(tmpdir, "libmps_cpu.so")
    with open(c_path, "w") as f:
        f.write(_C_SRC)
    subprocess.run([gcc_bin, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path], check=True)
    lib = ctypes.CDLL(so_path)
    lib.mps_gram_cpu.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.mps_gram_cpu.restype = None
    _LIB_MPS = lib
    return lib


def mps_gram_cpu_exact(Fa, Fb, beta, unit_diag=False, round8=False):
    A = np.ascontiguousarray(L.site_pack(Fa, beta, device="cpu").numpy(), dtype=np.float64)
    B = np.ascontiguousarray(L.site_pack(Fb, beta, device="cpu").numpy(), dtype=np.float64)
    n, NA, NB = int(A.shape[1]), int(A.shape[2]), int(B.shape[2])
    K = np.empty((NA, NB), dtype=np.float64)
    lib = _get_cpu_mps_lib()
    lib.mps_gram_cpu(A.ravel(), B.ravel(), K.ravel(), n, NA, NB)
    if round8:
        K = np.round(K * 1e8) / 1e8
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


_ORIG_MPS_GRAM = L.mps_gram
_ORIG_GPU_RBF = L.gpu_rbf


def configure_kernel_backend(force_cpu=False):
    use_cuda = (not force_cpu) and torch.cuda.is_available()
    if use_cuda:
        L.mps_gram = _ORIG_MPS_GRAM
        L.gpu_rbf = _ORIG_GPU_RBF
        return "cuda:" + torch.cuda.get_device_name(0)
    else:
        _get_cpu_mps_lib()
        L.mps_gram = lambda Fa, Fb, beta, unit_diag=False, round8=False, rows=4096, dev="cpu": mps_gram_cpu_exact(Fa, Fb, beta, unit_diag=unit_diag, round8=round8)
        L.gpu_rbf = lambda Fa, Fb, gamma, device="cpu": _ORIG_GPU_RBF(Fa, Fb, gamma, device="cpu")
        return "cpu:openmp_fp64"


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def get_node_hardware():
    host = socket.gethostname()
    cpuinfo = open("/proc/cpuinfo").read()
    model_name = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")), "unknown")
    vendor_id = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("vendor_id")), "unknown")
    cpu_family = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("cpu family")), "unknown")
    model_num = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model\t")), "unknown")
    stepping = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("stepping")), "unknown")
    flags_line = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("flags")), "")
    flags = set(flags_line.split())
    lscpu_txt = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    lscpu_map = {}
    for line in lscpu_txt.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            lscpu_map[k.strip()] = v.strip()
    return {
        "host": host,
        "cpu_model": lscpu_map.get("Model name", model_name),
        "vendor_id": lscpu_map.get("Vendor ID", vendor_id),
        "cpu_family": lscpu_map.get("CPU family", cpu_family),
        "model": lscpu_map.get("Model", model_num),
        "stepping": lscpu_map.get("Stepping", stepping),
        "sockets": lscpu_map.get("Socket(s)", ""),
        "cores_per_socket": lscpu_map.get("Core(s) per socket", ""),
        "threads_per_core": lscpu_map.get("Thread(s) per core", ""),
        "cpus_total": lscpu_map.get("CPU(s)", ""),
        "l3_cache": lscpu_map.get("L3 cache", ""),
        "numa_nodes": lscpu_map.get("NUMA node(s)", ""),
        "avx512f": ("avx512f" in flags),
        "avx2": ("avx2" in flags),
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU-only)"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "nojob"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "S9_THREADS")},
    }


def check_environment_and_node(allow_any_node=False):
    hw = get_node_hardware()
    excl = set(open(EXCLUDE_FILE).read().strip().split(",")) | EXTRA_EXCLUDE
    if not allow_any_node:
        assert hw["host"] != "node3800", "Refusing to run on reference node3800"
        assert hw["host"] not in excl, f"Host {hw['host']} is in exclude list"
    for p, exp in EXPECTED_MD5.items():
        got = md5_file(p)
        assert got == exp, f"MD5 mismatch on {p}: got {got}, expected {exp}"
    return hw


def echo_tasks():
    return [t for t in R.tasks() if t[0] == "echo"]


def compare_folds_vs_ref(tid_str, P):
    ref_path = os.path.join(F4_FOLDS, f"{tid_str}.npz")
    assert os.path.exists(ref_path), f"Missing reference fold file: {ref_path}"
    z = np.load(ref_path)
    assert int(z["k"]) == len(P.folds) == 3
    exact_order = True
    diff_tr = 0
    diff_va = 0
    fold_sizes = []
    fold_sizes_ref = []
    for fi in range(3):
        tr_c, va_c = P.folds[fi]
        tr_r, va_r = z[f"tr{fi}"], z[f"va{fi}"]
        fold_sizes.append(int(len(va_c)))
        fold_sizes_ref.append(int(len(va_r)))
        if not (np.array_equal(tr_c, tr_r) and np.array_equal(va_c, va_r)):
            exact_order = False
        diff_tr += len(set(tr_c.tolist()) ^ set(tr_r.tolist()))
        diff_va += len(set(va_c.tolist()) ^ set(va_r.tolist()))
    return {
        "fold_exact_match": bool(exact_order and diff_tr == 0 and diff_va == 0),
        "diff_rows_train": int(diff_tr),
        "diff_rows_val": int(diff_va),
        "diff_rows_total": int(diff_tr + diff_va),
        "share_rows_in_another_fold": float(diff_va / (2.0 * P.n)),
        "fold_sizes": fold_sizes,
        "fold_sizes_ref": fold_sizes_ref,
    }


def boot_single_task_reps(y, sA, sB, groups, B=1000, seed=0):
    """Exact 1,000 patient-clustered bootstrap replicate diffs for a single task (seed=0),
    matching S9/s9_aggregate.py::boot so cell means over draws equal the average of replicate vectors."""
    rs = np.random.RandomState(seed)
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(u))]
    reps = np.empty(B, dtype=np.float64)
    for i in range(B):
        ix = np.concatenate([members[k] for k in rs.randint(0, len(u), len(u))])
        yy = y[ix]
        if yy.sum() in (0, len(yy)):
            reps[i] = np.nan
            continue
        reps[i] = L.auc_fast(yy, sA[ix]) - L.auc_fast(yy, sB[ix])
    return [float(x) for x in reps]


def run_one_echo_task(arm_tag, task_idx, hw, backend, smoke=False):
    T = echo_tasks()
    t = T[task_idx]
    tid_str = R.tid(t)
    arm_scratch = os.path.join(SCRATCH_ROOT, "smoke" if smoke else arm_tag)
    parts_dir = os.path.join(arm_scratch if smoke else HERE, "parts")
    cache_dir = os.path.join(arm_scratch, "cache")
    scores_dir = os.path.join(arm_scratch, "scores")
    for d in (parts_dir, cache_dir, scores_dir):
        os.makedirs(d, exist_ok=True)

    part_out = os.path.join(parts_dir, f"{arm_tag}__{tid_str}.json")
    cache_file = os.path.join(cache_dir, f"{tid_str}.json")
    score_file = os.path.join(scores_dir, f"{tid_str}.npz")
    if os.path.exists(cache_file):
        os.remove(cache_file)

    t0 = time.time()
    arm, lab, enc, d, N, dr = t
    dom = R.DOM[arm]
    P = R.Prep(t)
    n = P.n
    fold_cmp = compare_folds_vs_ref(tid_str, P)

    _, _, _, te_idx, sub_all = R.load(t)
    sub_te = sub_all[te_idx]

    base = dict(
        arm=arm, label=lab, encoder=enc, d=P.dd, q=P.dd, N=N,
        N_train=n, draw=dr, N_test=len(P.yte), pos_train=int(P.ytr.sum()), n_tune=P.nt,
    )
    G = R.grids()[dom]
    mode = G["mode"]
    qb, rb, Cq, Cr = G["q_bw"], G["r_bw"], G["C_q"], G["C_r"]
    tu = R.Tuner(P, mode, cache_file)
    (iq, Cqb), cvq = tu.best("q", qb, Cq)
    (ir, Crb), cvr = tu.best("r", rb, Cr)
    t_tune = time.time() - t0

    beta = P.beta(qb[iq], mode)
    tk = time.time()
    Ktr = P.gram_q(qb[iq], mode, P.Ftr, P.Ftr, True)
    Kte = P.gram_q(qb[iq], mode, P.Fte, P.Ftr, False)
    gram_q = time.time() - tk
    dec_q, fs_q, nsv_q = R.fit_kernel(Ktr, P.ytr, Kte, Cqb)
    del Ktr, Kte

    tk = time.time()
    Rtr = L.gpu_rbf(P.Ftr, P.Ftr, rb[ir] * P.gs)
    Rte = L.gpu_rbf(P.Fte, P.Ftr, rb[ir] * P.gs)
    gram_r = time.time() - tk
    dec_r, fs_r, nsv_r = R.fit_kernel(Rtr, P.ytr, Rte, Crb)
    del Rtr, Rte

    tk = time.time()
    dec_l, Cb, cv_l, edge_l = R.lr_tuned(P.Ftr, P.ytr, P.Fte, P.folds, "balanced", R.NTHR)
    fit_l = time.time() - tk

    rows = [
        dict(method="quantum_tuned", hyper=f"bw={qb[iq]};beta={beta:.5g};C={Cqb}", bw_index=iq,
             bw_edge=int(iq in (0, len(qb) - 1)), C_edge=int(Cqb in (Cq[0], Cq[-1])), cv_auc=cvq,
             gram_sec=round(gram_q, 1), fit_sec=round(fs_q, 1), n_sv=nsv_q, **R.metrics(P.yte, dec_q), **base, tune_sec=round(t_tune, 1)),
        dict(method="rbf_tuned", hyper=f"gamma_factor={rb[ir]};C={Crb}", bw_index=ir,
             bw_edge=int(ir in (0, len(rb) - 1)), C_edge=int(Crb in (Cr[0], Cr[-1])), cv_auc=cvr,
             gram_sec=round(gram_r, 1), fit_sec=round(fs_r, 1), n_sv=nsv_r, **R.metrics(P.yte, dec_r), **base, tune_sec=round(t_tune, 1)),
        dict(method="logreg_d_tuned", hyper=f"C={Cb:.3g}", cv_auc=cv_l, bw_edge=edge_l, bw_index=-1,
             fit_sec=round(fit_l, 1), n_sv=0, **R.metrics(P.yte, dec_l), **base, tune_sec=round(t_tune, 1)),
    ]
    scores = {"quantum_tuned": dec_q, "rbf_tuned": dec_r, "logreg_d_tuned": dec_l}
    np.savez(score_file, **scores)

    ref_part = json.load(open(os.path.join(S9R, "parts", f"{tid_str}.json")))
    ref_cache = json.load(open(os.path.join(S9R_WORK, "cache", f"{tid_str}.json")))
    ref_scores = np.load(os.path.join(S9R_WORK, "scores", f"{tid_str}.npz"))
    cur_cache = json.load(open(cache_file))

    q_diffs = [abs(cur_cache[k] - ref_cache[k]) for k in ref_cache if k.startswith("q|")]
    r_diffs = [abs(cur_cache[k] - ref_cache[k]) for k in ref_cache if k.startswith("r|")]
    cache_cmp = {
        "n_cv_cells_q": len(q_diffs),
        "max_abs_cv_cell_diff_q": float(max(q_diffs)) if q_diffs else 0.0,
        "mean_abs_cv_cell_diff_q": float(np.mean(q_diffs)) if q_diffs else 0.0,
        "n_cv_cells_r": len(r_diffs),
        "max_abs_cv_cell_diff_r": float(max(r_diffs)) if r_diffs else 0.0,
        "mean_abs_cv_cell_diff_r": float(np.mean(r_diffs)) if r_diffs else 0.0,
        "cells_symmetric_diff": int(len(set(cur_cache.keys()) ^ set(ref_cache.keys()))),
    }

    method_cmps = []
    for r_cur in rows:
        m = r_cur["method"]
        r_ref = [x for x in ref_part if x["method"] == m][0]
        sd = float(np.max(np.abs(scores[m] - ref_scores[m])))
        method_cmps.append({
            "method": m,
            "auc_S9R": float(r_ref["auc"]),
            "auc_node": float(r_cur["auc"]),
            "d_auc": float(r_cur["auc"] - r_ref["auc"]),
            "cv_auc_S9R": float(r_ref["cv_auc"]),
            "cv_auc_node": float(r_cur["cv_auc"]),
            "d_cv_auc": float(r_cur["cv_auc"] - r_ref["cv_auc"]),
            "f1_S9R": float(r_ref["f1"]),
            "f1_node": float(r_cur["f1"]),
            "d_f1": float(r_cur["f1"] - r_ref["f1"]),
            "acc_S9R": float(r_ref["acc"]),
            "acc_node": float(r_cur["acc"]),
            "n_pred_pos_S9R": int(r_ref["n_pred_pos"]),
            "n_pred_pos_node": int(r_cur["n_pred_pos"]),
            "n_sv_S9R": int(r_ref["n_sv"]),
            "n_sv_node": int(r_cur["n_sv"]),
            "same_n_sv": int(r_ref["n_sv"] == r_cur["n_sv"]),
            "hyper_S9R": r_ref["hyper"],
            "hyper_node": r_cur["hyper"],
            "same_hyper": int(r_ref["hyper"] == r_cur["hyper"]),
            "bw_edge_S9R": int(r_ref["bw_edge"]),
            "bw_edge_node": int(r_cur["bw_edge"]),
            "C_edge_S9R": int(r_ref.get("C_edge", -1)),
            "C_edge_node": int(r_cur.get("C_edge", -1)),
            "max_abs_per_row_score_diff": sd,
        })

    boot_q_rbf = boot_single_task_reps(P.yte, dec_q, dec_r, sub_te)
    boot_q_lr = boot_single_task_reps(P.yte, dec_q, dec_l, sub_te)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "arm_tag": arm_tag,
        "task_idx": int(task_idx),
        "task_id": tid_str,
        "label": lab,
        "encoder": enc,
        "d_req": str(d),
        "d_eff": int(P.dd),
        "N_req": str(N),
        "N_train": int(n),
        "N_test": int(len(P.yte)),
        "n_test_patients": int(len(set(sub_te.tolist()))),
        "pos_train": int(P.ytr.sum()),
        "draw": int(dr),
        "backend": backend,
        "elapsed_sec": elapsed,
        "hardware": hw,
        "fold_check": fold_cmp,
        "cache_check": cache_cmp,
        "rows": rows,
        "method_comparisons": method_cmps,
        "boot_reps_q_rbf": boot_q_rbf,
        "boot_reps_q_logreg": boot_q_lr,
    }
    tmp_out = part_out + ".tmp"
    with open(tmp_out, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp_out, part_out)

    max_d_auc = max(abs(x["d_auc"]) for x in method_cmps)
    max_d_cv = max(abs(x["d_cv_auc"]) for x in method_cmps)
    max_sd = max(x["max_abs_per_row_score_diff"] for x in method_cmps)
    print(
        f"[{arm_tag}] done idx={task_idx:02d} {tid_str} on {hw['host']} ({hw['cpu_model']}) in {elapsed:.1f}s | "
        f"fold_diff={fold_cmp['diff_rows_total']} max_d_auc={max_d_auc:.2e} max_d_cv={max_d_cv:.2e} max_score_diff={max_sd:.2e}",
        flush=True,
    )
    return payload


def run_smoke():
    hw = check_environment_and_node(allow_any_node=False)
    backend = configure_kernel_backend(force_cpu=False)
    print(f"SMOKE START host={hw['host']} cpu='{hw['cpu_model']}' avx512f={hw['avx512f']} backend={backend}", flush=True)

    rs = np.random.RandomState(42)
    Fa = rs.uniform(-1.0, 1.0, size=(40, 128))
    Fb = rs.uniform(-1.0, 1.0, size=(30, 128))
    beta = 0.25
    K_c = mps_gram_cpu_exact(Fa, Fb, beta, unit_diag=False, round8=False)
    K_py = repo_cpu_mps_kernel(Fa * beta, Fb * beta, row_chunk=32, workers=1, round8=False, unit_diag=False)
    k_diff = float(np.max(np.abs(K_c - K_py)))
    print(f"SMOKE SELFTEST mps_gram_cpu_exact vs qml_exact.kernels.mps_kernel: max_abs_diff={k_diff:.3e}", flush=True)
    assert k_diff <= 1e-13, f"Kernel self-test diff too large: {k_diff}"

    T = echo_tasks()
    n_fold_diff = 0
    for idx, t in enumerate(T):
        P = R.Prep(t)
        fc = compare_folds_vs_ref(R.tid(t), P)
        n_fold_diff += int(not fc["fold_exact_match"])
    print(f"SMOKE 80-TASK FOLD CHECK on {hw['host']} ({hw['cpu_model']}): tasks_differing={n_fold_diff} / {len(T)}", flush=True)
    assert n_fold_diff == 0, f"Expected 0 fold differences on AVX-512 node {hw['host']}, got {n_fold_diff}"

    T_ids = [R.tid(t) for t in T]
    for tid_test in ("echo_ins_vjepa2-vitl_128_1000_0", "echo_ins_vjepa2-vitl_full_1000_0"):
        idx = T_ids.index(tid_test)
        res = run_one_echo_task("smoke", idx, hw, backend, smoke=True)
        assert res["fold_check"]["diff_rows_total"] == 0
        assert max(abs(x["d_auc"]) for x in res["method_comparisons"]) <= 0.0042
        assert max(x["max_abs_per_row_score_diff"] for x in res["method_comparisons"]) <= 0.0042

    print("SMOKE PASSED 100%", flush=True)


def claim_and_run_worker(arm_tag, shard_idx=0, num_shards=1, force_cpu=False):
    hw = check_environment_and_node(allow_any_node=False)
    backend = configure_kernel_backend(force_cpu=force_cpu)
    print(
        f"WORKER START arm={arm_tag} shard={shard_idx}/{num_shards} host={hw['host']} "
        f"cpu='{hw['cpu_model']}' avx512f={hw['avx512f']} backend={backend}",
        flush=True,
    )
    T = echo_tasks()
    claims_dir = os.path.join(SCRATCH_ROOT, arm_tag, "claims")
    parts_dir = os.path.join(HERE, "parts")
    os.makedirs(claims_dir, exist_ok=True)
    os.makedirs(parts_dir, exist_ok=True)

    indices = [i for i in range(len(T)) if i % num_shards == shard_idx] + [i for i in range(len(T)) if i % num_shards != shard_idx]
    done_count = 0
    for idx in indices:
        tid_str = R.tid(T[idx])
        part_out = os.path.join(parts_dir, f"{arm_tag}__{tid_str}.json")
        if os.path.exists(part_out):
            continue
        claim_file = os.path.join(claims_dir, f"{tid_str}.claim")
        me = f"{os.environ.get('SLURM_JOB_ID', '0')}_{hw['host']}"
        claimed = False
        try:
            fd = os.open(claim_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode())
            os.close(fd)
            claimed = True
        except FileExistsError:
            try:
                owner = open(claim_file).read().strip().split("_")[0]
            except Exception:
                owner = ""
            alive = owner and owner != "0" and subprocess.run(["squeue", "-h", "-j", owner], capture_output=True, text=True).stdout.strip() != ""
            if not alive:
                with open(claim_file, "w") as f:
                    f.write(me)
                claimed = True
        if not claimed:
            continue
        run_one_echo_task(arm_tag, idx, hw, backend, smoke=False)
        done_count += 1
    print(f"WORKER FINISHED arm={arm_tag} host={hw['host']} tasks_completed_by_this_worker={done_count}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "worker", "task", "list"])
    ap.add_argument("--arm", default="amd_epyc_zen4", help="Arm tag (e.g. amd_epyc_zen4 or intel_xeon_gen4_5)")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--task-idx", type=int, default=0)
    ap.add_argument("--force-cpu", action="store_true")
    args = ap.parse_args()

    if args.mode == "list":
        T = echo_tasks()
        for i, t in enumerate(T):
            print(f"{i:02d}  {R.tid(t)}")
    elif args.mode == "smoke":
        run_smoke()
    elif args.mode == "task":
        hw = check_environment_and_node(allow_any_node=False)
        backend = configure_kernel_backend(force_cpu=args.force_cpu)
        run_one_echo_task(args.arm, args.task_idx, hw, backend, smoke=False)
    elif args.mode == "worker":
        claim_and_run_worker(args.arm, args.shard_idx, args.num_shards, force_cpu=args.force_cpu)


if __name__ == "__main__":
    main()
