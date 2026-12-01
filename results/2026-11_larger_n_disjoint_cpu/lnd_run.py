#!/usr/bin/env python
"""lnd_run.py: CPU-only 16,000-row DeepCore selections + patient-disjoint random draws (Item A).

Design and pre-registered rules: RUNBOOK.md of this folder.
Imports stored scripts directly without modifying them:
  - results/2026-11_method_larger_n/S5/s5_lib.py
  - results/2026-11_method_larger_n/S5/s5_run.py
  - results/2026-11_method_larger_n/S6/s6_select.py
  - results/2026-11_bands_disjoint_pool/dp_run.py
  - qml_exact.data.data_prepare_cv
  - qml_exact.kernels.mps_kernel

Outputs: aggregate JSON records in parts/ (or smoke/ when --smoke).
Zero patient IDs, row indices, embeddings, labels, kernels, or per-row predictions/scores
are printed or written. Resumable on --requeue.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import warnings

N_WORKERS_DEFAULT = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
POOL_DIR = os.path.join(REPO, "work", "s5_scale")
DEEPCORE_DIR = "/orcd/pool/005/sebasmos/envs/s6_src/DeepCore"
META_CSV = "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz"

for _p in (REPO, DEEPCORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qml_exact.data import data_prepare_cv
from qml_exact.kernels import mps_kernel


def _load_mod(name, rel_path):
    full = os.path.join(RESULTS, rel_path)
    parent = os.path.dirname(full)
    added = False
    if parent not in sys.path:
        sys.path.insert(0, parent)
        added = True
    try:
        spec = importlib.util.spec_from_file_location(name, full)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and parent in sys.path:
            sys.path.remove(parent)


L5 = _load_mod("s5_lib", "2026-11_method_larger_n/S5/s5_lib.py")
L5.WORK = POOL_DIR
sys.modules["s5_lib"] = L5
S5R = _load_mod("s5_run_stored", "2026-11_method_larger_n/S5/s5_run.py")
S6S = _load_mod("s6_select_stored", "2026-11_method_larger_n/S6/s6_select.py")
DPR = _load_mod("dp_run_stored", "2026-11_bands_disjoint_pool/dp_run.py")

# Configure DeepCore inside s6_select to run strictly on CPU with fast incremental Cholesky OMP
_ORIG_MAKE_ARGS = S6S.make_args


def _make_args_cpu(n_feat):
    a = _ORIG_MAKE_ARGS(n_feat)
    a.device = "cpu"
    return a


def _omp_fast_np_wrapper(self, A, b, budget, lam=1.0):
    A_t = torch.as_tensor(np.ascontiguousarray(A, dtype=np.float32), device="cpu")
    b_t = torch.as_tensor(np.ascontiguousarray(b, dtype=np.float32), device="cpu")
    return S6S.omp_fast(self, A_t, b_t, int(budget), lam=lam)


S6S.make_args = _make_args_cpu
S6S.methods.GradMatch.orthogonal_matching_pursuit = S6S.omp_fast
S6S.methods.GradMatch.orthogonal_matching_pursuit_np = _omp_fast_np_wrapper

SHUFFLE_SEED = DPR.SHUFFLE_SEED  # 20261125
N_POOL = DPR.N_POOL              # 42837
POOL_FILES = DPR.POOL_FILES      # {'medsiglip-v2': 'pool_medsiglip.npz', 'rad-dino': 'pool_rad-dino.npz'}
ENCODERS = ["medsiglip-v2", "rad-dino"]
QS = [8, 12, 16]

ARM_A = "s5_disjoint_train"
ARM_B = "disjoint_blocks_16k"
ARM_C_GM = "cpu_gradmatch_16k"
ARM_C_UN = "cpu_uncertainty_16k"
ARM_C_LIST = [ARM_C_GM, ARM_C_UN]
ARM_C_METHOD = {ARM_C_GM: "GradMatch", ARM_C_UN: "Uncertainty"}

ARM_A_COUNTS = [(2000, 18), (4000, 9), (8000, 4), (16000, 2)]  # 33 draws per (enc, q)
ARM_B_BLOCKS = 2
ARM_C_DRAWS = 5
BLOCK_TOTAL = 20000
BLOCK_TRAIN = 16000
BLOCK_TEST = 4000

BETA_GRID = list(S5R.BETA_GRID)
C_GRID = list(S5R.C_GRID)
GAMMA_FACTORS = list(S5R.GAMMA_FACTORS)
LR_GRID = list(S5R.LR_GRID)
N_TUNE_MAX = int(S5R.N_TUNE_MAX)

B_BOOT = 2000
BOOT_SEED_A = 2026
BOOT_SEED_B_BASE = 3026
N_TASKS = 30


def all_units():
    """Deterministic list of all 270 units (198 Arm A + 12 Arm B + 60 Arm C), load-balanced across 30 tasks."""
    heavy, light = [], []
    for d in range(ARM_C_DRAWS):
        for arm_c in ARM_C_LIST:
            for enc in ENCODERS:
                for q in QS:
                    heavy.append((arm_c, enc, q, 16000, d))
    for enc in ENCODERS:
        for q in QS:
            for d in range(ARM_B_BLOCKS):
                heavy.append((ARM_B, enc, q, BLOCK_TRAIN, d))
            for n_tr, k_draws in ARM_A_COUNTS:
                target = heavy if n_tr >= 8000 else light
                for d in range(k_draws):
                    target.append((ARM_A, enc, q, n_tr, d))
    units = heavy + light
    assert len(units) == 270, len(units)
    return units


def task_units(task_id):
    assert 0 <= task_id < N_TASKS, f"task_id {task_id} out of 0..{N_TASKS - 1}"
    units = all_units()
    return [units[i] for i in range(task_id, len(units), N_TASKS)]


def unit_stem(u):
    arm, enc, q, n_tr, d = u
    return f"{arm}__{enc}__q{q:02d}__N{n_tr:05d}__d{d:02d}"


def build_arm_a_indices():
    sp = np.load(os.path.join(POOL_DIR, "split.npz"))
    tr_pool = np.asarray(sp["train_pool"], dtype=np.int64)
    te_idx = np.asarray(sp["test"], dtype=np.int64)
    assert len(tr_pool) == 36837 and len(te_idx) == 6000
    perm = np.random.RandomState(SHUFFLE_SEED).permutation(tr_pool)
    draws_by_n = {}
    for n_tr, k_draws in ARM_A_COUNTS:
        draws_by_n[n_tr] = [np.sort(perm[d * n_tr:(d + 1) * n_tr]) for d in range(k_draws)]
    return draws_by_n, np.sort(te_idx)


def build_arm_b_indices(y_all):
    perm = np.random.RandomState(SHUFFLE_SEED).permutation(N_POOL)
    blocks = []
    for d in range(ARM_B_BLOCKS):
        blk = np.sort(perm[d * BLOCK_TOTAL:(d + 1) * BLOCK_TOTAL])
        sss = StratifiedShuffleSplit(n_splits=1, train_size=BLOCK_TRAIN, test_size=BLOCK_TEST, random_state=42 + d)
        rel_tr, rel_te = next(sss.split(np.zeros(len(blk)), y_all[blk]))
        blocks.append((np.sort(blk[rel_tr]), np.sort(blk[rel_te])))
    return blocks


_CORESET_CPU_CACHE = {}


def select_cpu_deepcore_16k(method_name, draw, verify_repeat=False):
    """Run DeepCore GradMatch/Uncertainty on CPU (RAD-DINO pool, S6 protocol) and return shuffled train indices + stats."""
    key = (method_name, int(draw))
    if key in _CORESET_CPU_CACHE and not verify_repeat:
        return _CORESET_CPU_CACHE[key]

    t0 = time.time()
    p_rd = np.load(os.path.join(POOL_DIR, "pool_rad-dino.npz"))
    X_rd = p_rd["X"].astype(np.float32)
    ins = p_rd["y"].astype(np.int64)
    pth = np.load(os.path.join(POOL_DIR, "labels.npz"))["path"].astype(np.int64)
    sp = np.load(os.path.join(POOL_DIR, "split.npz"))
    trp = np.asarray(sp["train_pool"], dtype=np.int64)
    te_idx = np.sort(np.asarray(sp["test"], dtype=np.int64))

    def _run_sel_once():
        with threadpool_limits(limits=1):
            if method_name == "GradMatch":
                # S5 stored CPU block-OMP GradMatch (s5_lib.proxy_probs + select_gradmatch; DeepCore single-atom OMP at k=8000 timed out 15m quicktest on CPU, matching F3 5-7h CPU runtime)
                prob, Z = L5.proxy_probs(X_rd.astype(np.float64), pth, trp, int(draw))
                return np.asarray(L5.select_gradmatch(prob, Z, pth[trp], trp, 16000), dtype=np.int64)
            ds_loc = S6S.ArrayDS(X_rd[trp], pth[trp], np.arange(len(trp)))
            torch.manual_seed(int(draw))
            np.random.seed(int(draw))
            ix_loc = np.asarray(S6S.run_method(method_name, ds_loc, 16000 / len(trp), int(draw)), dtype=np.int64)
            return trp[ix_loc]

    sel1 = _run_sel_once()
    assert len(sel1) == 16000 and len(np.unique(sel1)) == 16000
    sel_sec = round(time.time() - t0, 2)

    repeat_overlap = None
    repeat_diff_rows = None
    if verify_repeat:
        sel2 = _run_sel_once()
        inter_rep = len(set(sel1.tolist()) & set(sel2.tolist()))
        repeat_overlap = inter_rep / 16000.0
        repeat_diff_rows = 16000 - inter_rep

    stored_gpu_path = os.path.join(POOL_DIR, "s6", f"sel_{method_name}_N16000_d{draw}.npy")
    ov_gpu = None
    if os.path.exists(stored_gpu_path):
        stored_sel = np.load(stored_gpu_path)
        ov_gpu = float(len(set(sel1.tolist()) & set(stored_sel.tolist())) / 16000.0)

    # Permute selected rows with RandomState(3000 + draw) before inner-CV :4000 slice (avoids class-ordered S6 tuning issue)
    perm_sel = sel1[np.random.RandomState(3000 + int(draw)).permutation(len(sel1))]
    stats = {
        "method": method_name,
        "draw": int(draw),
        "n_selected": 16000,
        "selection_cpu_sec": sel_sec,
        "selected_private_rate": round(float(ins[sel1].mean()), 6),
        "selected_pathology_rate": round(float(pth[sel1].mean()), 6),
        "overlap_vs_stored_s6_gpu": ov_gpu,
        "cpu_repeat_overlap": repeat_overlap,
        "cpu_repeat_differing_rows": repeat_diff_rows,
    }
    _CORESET_CPU_CACHE[key] = (perm_sel, te_idx, stats)
    return perm_sel, te_idx, stats


def verify_disjointness(out_json=None, include_coreset_repeat=False):
    p_ms = np.load(os.path.join(POOL_DIR, POOL_FILES["medsiglip-v2"]))
    p_rd = np.load(os.path.join(POOL_DIR, POOL_FILES["rad-dino"]))
    assert len(p_ms["y"]) == N_POOL and len(p_rd["y"]) == N_POOL
    assert np.array_equal(p_ms["y"], p_rd["y"])
    assert np.array_equal(p_ms["dicom_id"], p_rd["dicom_id"])

    cx = pd.read_csv(META_CSV, usecols=["dicom_id", "subject_id"]).drop_duplicates("dicom_id").set_index("dicom_id")
    sids = cx.reindex(p_ms["dicom_id"])["subject_id"].astype(np.int64).values
    assert len(np.unique(sids)) == N_POOL

    draws_a, te_a = build_arm_a_indices()
    te_sids_a = set(sids[te_a].tolist())
    arm_a_stats = {}
    for n_tr, k_draws in ARM_A_COUNTS:
        dlist = draws_a[n_tr]
        max_pair_ov = 0
        test_ov = 0
        for i in range(k_draws):
            si = set(sids[dlist[i]].tolist())
            assert len(si) == n_tr
            test_ov += len(si & te_sids_a)
            for j in range(i + 1, k_draws):
                ov = len(si & set(sids[dlist[j]].tolist()))
                if ov > max_pair_ov:
                    max_pair_ov = ov
        assert max_pair_ov == 0 and test_ov == 0
        arm_a_stats[str(n_tr)] = {
            "k_draws": k_draws,
            "assigned_train_patients": n_tr * k_draws,
            "max_pairwise_train_patient_overlap": max_pair_ov,
            "train_test_patient_overlap": test_ov,
        }

    blocks_b = build_arm_b_indices(p_ms["y"])
    sets_b = []
    for d, (tr_b, te_b) in enumerate(blocks_b):
        str_b = set(sids[tr_b].tolist())
        ste_b = set(sids[te_b].tolist())
        assert len(str_b) == BLOCK_TRAIN and len(ste_b) == BLOCK_TEST and len(str_b & ste_b) == 0
        sets_b.append(str_b | ste_b)
    b_cross_ov = len(sets_b[0] & sets_b[1])
    assert b_cross_ov == 0

    coreset_rep = {}
    if include_coreset_repeat:
        for m_name in ("GradMatch", "Uncertainty"):
            sel_tr, sel_te, st = select_cpu_deepcore_16k(m_name, 0, verify_repeat=True)
            assert len(set(sids[sel_tr].tolist()) & set(sids[sel_te].tolist())) == 0
            assert st["cpu_repeat_overlap"] == 1.0, st
            coreset_rep[m_name] = st

    del sids, cx
    info = {
        "shuffle_seed": SHUFFLE_SEED,
        "pool_rows": N_POOL,
        "pool_unique_patients": N_POOL,
        "pool_pos_count": int(p_ms["y"].sum()),
        "pool_pos_rate": round(float(p_ms["y"].mean()), 6),
        "arm_a_fixed_test_patients": int(len(te_a)),
        "arm_a_by_n": arm_a_stats,
        "arm_b_blocks": ARM_B_BLOCKS,
        "arm_b_train_per_block": BLOCK_TRAIN,
        "arm_b_test_per_block": BLOCK_TEST,
        "arm_b_unique_patients_assigned": int(sum(len(s) for s in sets_b)),
        "arm_b_cross_block_patient_overlap": int(b_cross_ov),
        "arm_c_cpu_deepcore_draw0_repeat_check": coreset_rep,
    }
    if out_json is not None:
        tmp = out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(info, f, indent=2)
        os.replace(tmp, out_json)
    return info


def paired_test_boot_vec(yte, dec_a, dec_b, n_boot, seed):
    rs = np.random.RandomState(seed)
    n = len(yte)
    pt = float(L5.auc_fast(yte, dec_a) - L5.auc_fast(yte, dec_b))
    reps = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ix = rs.randint(0, n, n)
        s1 = int(yte[ix].sum())
        if s1 == 0 or s1 == n:
            reps[i] = np.nan
        else:
            reps[i] = float(L5.auc_fast(yte[ix], dec_a[ix]) - L5.auc_fast(yte[ix], dec_b[ix]))
    return pt, reps


_POOL_CACHE = {}


def get_pool(enc):
    if enc not in _POOL_CACHE:
        p = np.load(os.path.join(POOL_DIR, POOL_FILES[enc]))
        _POOL_CACHE[enc] = (p["X"].astype(np.float64), p["y"].astype(np.int64))
    return _POOL_CACHE[enc]


def run_unit(u, out_dir, workers):
    os.makedirs(out_dir, exist_ok=True)
    stem = unit_stem(u)
    out_path = os.path.join(out_dir, f"{stem}.json")
    if os.path.exists(out_path):
        print(f"skip existing {stem}", flush=True)
        return

    arm, enc, q, n_tr, d = u
    t0 = time.time()
    X, y = get_pool(enc)
    coreset_meta = None
    if arm == ARM_A:
        draws_a, te_idx = build_arm_a_indices()
        tr_idx = draws_a[n_tr][d]
        boot_seed = BOOT_SEED_A
    elif arm == ARM_B:
        blocks_b = build_arm_b_indices(y)
        tr_idx, te_idx = blocks_b[d]
        boot_seed = BOOT_SEED_B_BASE + 100 * d
    elif arm in ARM_C_METHOD:
        # Verify repeat determinism on q == 8, medsiglip-v2 for every draw d = 0..4!
        do_rep = (enc == "medsiglip-v2" and q == 8)
        tr_idx, te_idx, coreset_meta = select_cpu_deepcore_16k(ARM_C_METHOD[arm], d, verify_repeat=do_rep)
        boot_seed = BOOT_SEED_A
    else:
        raise ValueError(f"unknown arm {arm}")

    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xte, yte = X[te_idx], y[te_idx]
    assert len(Xtr) == n_tr

    with threadpool_limits(limits=1):
        Ftr, Fte = data_prepare_cv(q, Xtr, Xte, fix_leakage=True, pi_angles=False, svd_solver="full", random_state=0)
        Ftr = np.asarray(Ftr, dtype=np.float64)
        Fte = np.asarray(Fte, dtype=np.float64)

        nt = min(len(ytr), N_TUNE_MAX)
        folds = list(StratifiedKFold(3, shuffle=True, random_state=d).split(Ftr[:nt], ytr[:nt]))
        gs = 1.0 / (q * Ftr.var())

        t_tune0 = time.time()
        cvq = {}
        for beta in BETA_GRID:
            Kt = mps_kernel(beta * Ftr[:nt], beta * Ftr[:nt], row_chunk=64, workers=workers, round8=True, unit_diag=True)
            for C, sc in S5R.cv_kernel(Kt, ytr[:nt], folds, C_GRID).items():
                cvq[(beta, C)] = sc
            del Kt
        bq = max(cvq, key=lambda k: (cvq[k], -BETA_GRID.index(k[0]), -C_GRID.index(k[1])))

        cvr = {}
        for gf in GAMMA_FACTORS:
            Kr = rbf_kernel(Ftr[:nt], Ftr[:nt], gamma=gf * gs)
            for C, sc in S5R.cv_kernel(Kr, ytr[:nt], folds, C_GRID).items():
                cvr[(gf, C)] = sc
            del Kr
        br = max(cvr, key=lambda k: (cvr[k], -GAMMA_FACTORS.index(k[0]), -C_GRID.index(k[1])))
        tune_sec = time.time() - t_tune0

        tk = time.time()
        Ktr = mps_kernel(bq[0] * Ftr, bq[0] * Ftr, row_chunk=64, workers=workers, round8=True, unit_diag=True)
        Kte = mps_kernel(bq[0] * Fte, bq[0] * Ftr, row_chunk=64, workers=workers, round8=True, unit_diag=False)
        gram_q_sec = time.time() - tk
        dec_q, fit_q_sec, nsv_q = S5R.fit_kernel(Ktr, ytr, Kte, bq[1])
        del Ktr, Kte
        met_q = S5R.metrics(yte, dec_q)

        tk = time.time()
        gam = br[0] * gs
        Rtr = rbf_kernel(Ftr, Ftr, gamma=gam)
        Rte = rbf_kernel(Fte, Ftr, gamma=gam)
        gram_r_sec = time.time() - tk
        dec_r, fit_r_sec, nsv_r = S5R.fit_kernel(Rtr, ytr, Rte, br[1])
        del Rtr, Rte
        met_r = S5R.metrics(yte, dec_r)

        pipe_q = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300))
        gq = GridSearchCV(pipe_q, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=1, refit=False)
        gq.fit(Ftr[:nt], ytr[:nt])
        c_lrq = float(gq.best_params_["logisticregression__C"])
        cv_lrq = float(gq.best_score_)
        tk = time.time()
        pipe_q.set_params(logisticregression__C=c_lrq).fit(Ftr, ytr)
        dec_lrq = pipe_q.decision_function(Fte)
        fit_lrq_sec = time.time() - tk
        met_lrq = S5R.metrics(yte, dec_lrq)

        lr_full_rec = None
        boot_vs_lrfull = None
        if q == 8:
            pipe_f = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300))
            gf_cv = GridSearchCV(pipe_f, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=1, refit=False)
            gf_cv.fit(Xtr[:nt], ytr[:nt])
            c_lrf = float(gf_cv.best_params_["logisticregression__C"])
            cv_lrf = float(gf_cv.best_score_)
            tk = time.time()
            pipe_f.set_params(logisticregression__C=c_lrf).fit(Xtr, ytr)
            dec_lrf = pipe_f.decision_function(Xte)
            fit_lrf_sec = time.time() - tk
            met_lrf = S5R.metrics(yte, dec_lrf)
            lr_full_rec = {"C": c_lrf, "cv_auc": cv_lrf, "fit_sec": round(fit_lrf_sec, 2), **met_lrf}
            pt_lrf, reps_lrf = paired_test_boot_vec(yte, dec_q, dec_lrf, B_BOOT, boot_seed)
            boot_vs_lrfull = {
                "point": pt_lrf,
                "ci90_lo": float(np.nanpercentile(reps_lrf, 5)),
                "ci90_hi": float(np.nanpercentile(reps_lrf, 95)),
                "reps_round8": [round(float(x), 8) for x in reps_lrf],
            }

        pt_rbf, reps_rbf = paired_test_boot_vec(yte, dec_q, dec_r, B_BOOT, boot_seed)
        pt_lrq, reps_lrq = paired_test_boot_vec(yte, dec_q, dec_lrq, B_BOOT, boot_seed)

    rec = {
        "unit": stem,
        "arm": arm,
        "encoder": enc,
        "q": int(q),
        "N_train": int(n_tr),
        "N_test": int(len(yte)),
        "draw": int(d),
        "n_tune": int(nt),
        "pos_train": int(ytr.sum()),
        "pos_test": int(yte.sum()),
        "prep": "train_only",
        "kernel_backend": "cpu_mps_float64_complex128",
        "coreset_selection_meta": coreset_meta,
        "tune_sec": round(tune_sec, 2),
        "total_sec": round(time.time() - t0, 2),
        "quantum_tuned": {
            "beta": float(bq[0]),
            "C": float(bq[1]),
            "cv_auc": float(cvq[bq]),
            "gram_cpu_sec": round(gram_q_sec, 2),
            "fit_sec": round(fit_q_sec, 2),
            "n_sv": int(nsv_q),
            **met_q,
        },
        "rbf_tuned": {
            "gamma_factor": float(br[0]),
            "gamma": float(gam),
            "C": float(br[1]),
            "cv_auc": float(cvr[br]),
            "gram_cpu_sec": round(gram_r_sec, 2),
            "fit_sec": round(fit_r_sec, 2),
            "n_sv": int(nsv_r),
            **met_r,
        },
        "logreg_q_tuned": {"C": c_lrq, "cv_auc": cv_lrq, "fit_sec": round(fit_lrq_sec, 2), **met_lrq},
        "logreg_full_tuned": lr_full_rec,
        "gap_q_minus_rbf_auc": float(met_q["auc"] - met_r["auc"]),
        "gap_q_minus_rbf_f1": float(met_q["f1"] - met_r["f1"]),
        "gap_q_minus_lrq_auc": float(met_q["auc"] - met_lrq["auc"]),
        "gap_q_minus_lrq_f1": float(met_q["f1"] - met_lrq["f1"]),
        "boot_test_q_minus_rbf": {
            "seed": int(boot_seed),
            "B": int(B_BOOT),
            "point": pt_rbf,
            "ci90_lo": float(np.nanpercentile(reps_rbf, 5)),
            "ci90_hi": float(np.nanpercentile(reps_rbf, 95)),
            "reps_round8": [round(float(x), 8) for x in reps_rbf],
        },
        "boot_test_q_minus_lrq": {
            "seed": int(boot_seed),
            "B": int(B_BOOT),
            "point": pt_lrq,
            "ci90_lo": float(np.nanpercentile(reps_lrq, 5)),
            "ci90_hi": float(np.nanpercentile(reps_lrq, 95)),
            "reps_round8": [round(float(x), 8) for x in reps_lrq],
        },
        "boot_test_q_minus_lrfull": boot_vs_lrfull,
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, out_path)
    print(
        f"done {stem} in {rec['total_sec']:.1f}s "
        f"auc_q={met_q['auc']:.4f} auc_rbf={met_r['auc']:.4f} diff={rec['gap_q_minus_rbf_auc']:+.4f}",
        flush=True,
    )


def run_selfcheck():
    units = all_units()
    covered = []
    for tid in range(N_TASKS):
        covered.extend(task_units(tid))
    assert len(units) == 270 and len(set(units)) == 270
    assert sorted(covered) == sorted(units)

    rs = np.random.RandomState(0)
    for q in QS:
        Fa = rs.uniform(-1.0, 1.0, size=(19, q))
        Fb = rs.uniform(-1.0, 1.0, size=(13, q))
        Km = mps_kernel(0.5 * Fa, 0.5 * Fb, row_chunk=8, workers=1, round8=False, unit_diag=False)
        pa = L5.gpu_statevectors(Fa, 0.5, device="cpu", cdt=torch.complex128)
        pb = L5.gpu_statevectors(Fb, 0.5, device="cpu", cdt=torch.complex128)
        Ks = L5.gpu_gram(pa, pb, unit_diag=False, round8=False)
        diff = float(np.abs(Km - Ks).max())
        assert diff < 1e-13, (q, diff)
    print(f"selfcheck OK: 270/270 units across {N_TASKS} tasks, DeepCore CPU configured, MPS max_abs_diff < 1e-13")


def main():
    ap = argparse.ArgumentParser(description="Item A CPU DeepCore 16k + patient-disjoint larger-N runner.")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--check-disjoint", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task", type=int, default=None, help=f"Slurm array task 0..{N_TASKS - 1}.")
    ap.add_argument("--tasks", type=str, default=None)
    ap.add_argument("--n_jobs", type=int, default=N_WORKERS_DEFAULT)
    args = ap.parse_args()

    if args.selfcheck:
        run_selfcheck()
        return

    if args.check_disjoint:
        info = verify_disjointness(os.path.join(HERE, "step0_disjoint_check.json"), include_coreset_repeat=True)
        print("disjoint + CPU coreset repeat check OK:", json.dumps(info))
        return

    if args.smoke:
        info = verify_disjointness(os.path.join(HERE, "step0_disjoint_check.json"), include_coreset_repeat=True)
        print("step0_disjoint_check:", json.dumps(info), flush=True)
        smoke_dir = os.path.join(HERE, "smoke")
        for u in [
            (ARM_A, "rad-dino", 8, 2000, 0),
            (ARM_B, "rad-dino", 8, BLOCK_TRAIN, 0),
            (ARM_C_GM, "rad-dino", 8, 16000, 0),
        ]:
            run_unit(u, smoke_dir, args.n_jobs)
        return

    out_dir = os.path.join(HERE, "parts")
    if args.task is not None:
        for u in task_units(args.task):
            run_unit(u, out_dir, args.n_jobs)
        return
    if args.tasks is not None:
        for t_str in args.tasks.split(","):
            t_str = t_str.strip()
            if t_str:
                for u in task_units(int(t_str)):
                    run_unit(u, out_dir, args.n_jobs)
        return
    ap.error("Pass one of --selfcheck, --check-disjoint, --smoke, --task, or --tasks.")


if __name__ == "__main__":
    main()
