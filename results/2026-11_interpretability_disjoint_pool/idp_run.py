#!/usr/bin/env python
"""idp_run.py: Retuned interpretability supplement on BOTH 20 original subsets and 18 random groups (Item C).

Design and pre-registered rules: RUNBOOK.md of this folder.
Imports stored scripts directly without modifying them:
  - results/2026-11_method_larger_n/S5/s5_lib.py
  - results/2026-11_method_larger_n/S5/s5_run.py
  - results/2026-11_method_interpretability/s8_lib.py
  - results/2026-11_method_interpretability/pqk_mps.py
  - results/2026-11_method_interpretability/S9b/s9b_cpu.py
  - results/2026-11_round8_followups/F1/f1_run.py
  - results/2026-11_bands_disjoint_pool/dp_run.py
  - qml_exact.data (data_prepare_cv, split_like_qsvm, model_path, load_xy, INSURANCE_COLS)
  - qml_exact.kernels (mps_kernel, site_tensors, mps_overlap_block)

Outputs: aggregate JSON records in parts/ (or smoke/ when --smoke).
MIMIC-CXR and MIMIC-IV metadata are joined in memory only; subject_id and dicom_id are discarded immediately.
Zero per-row scores, predictions, embeddings, labels, or patient identifiers are printed or saved.
Resumable on --requeue.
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
POOL_DIR = os.path.join(REPO, "work", "s5_scale")

MIMIC_HOSP = "/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp"
CXR_META_CSV = "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz"

if REPO not in sys.path:
    sys.path.insert(0, REPO)

from qml_exact.data import INSURANCE_COLS, data_prepare_cv, load_xy, model_path, split_like_qsvm
from qml_exact.kernels import mps_kernel, mps_overlap_block, site_tensors


def _load_mod(name, rel_path, extra_paths=()):
    full = os.path.join(RESULTS, rel_path)
    added = []
    for p in (os.path.dirname(full), *[os.path.join(RESULTS, ep) for ep in extra_paths]):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    try:
        spec = importlib.util.spec_from_file_location(name, full)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for p in added:
            if p in sys.path:
                sys.path.remove(p)


L5 = _load_mod("s5_lib", "2026-11_method_larger_n/S5/s5_lib.py")
L5.WORK = POOL_DIR
sys.modules["s5_lib"] = L5
S5R = _load_mod("s5_run_stored", "2026-11_method_larger_n/S5/s5_run.py", ("2026-11_method_larger_n/S5",))
L8 = _load_mod("s8_lib_stored", "2026-11_method_interpretability/s8_lib.py", ("2026-11_method_interpretability",))
PQK = _load_mod("pqk_mps_stored", "2026-11_method_interpretability/pqk_mps.py")
S9C = _load_mod(
    "s9b_cpu_stored",
    "2026-11_method_interpretability/S9b/s9b_cpu.py",
    ("2026-11_method_interpretability", "2026-11_method_interpretability/S9b"),
)
F1R = _load_mod(
    "f1_run_stored",
    "2026-11_round8_followups/F1/f1_run.py",
    ("2026-11_method_interpretability", "2026-11_method_interpretability/S9b"),
)
DPR = _load_mod("dp_run_stored", "2026-11_bands_disjoint_pool/dp_run.py")

SHUFFLE_SEED = DPR.SHUFFLE_SEED  # 20261125
N_POOL = DPR.N_POOL              # 42837
K_GROUPS = DPR.K_SUBSETS         # 18
K_ORIG = 20                      # 20 original subsets (seeds 0..19)
POOL_FILES = DPR.POOL_FILES      # {'medsiglip-v2': 'pool_medsiglip.npz', 'rad-dino': 'pool_rad-dino.npz'}
QML_DATA_KEY = {"medsiglip-v2": "medsiglip-448", "rad-dino": "rad-dino"}

DESIGNS = ["original_20", "groups_18"]
DESIGN_K = {"original_20": K_ORIG, "groups_18": K_GROUPS}
ENCODERS = ["medsiglip-v2", "rad-dino"]
QS = [8, 12, 16]
SPLIT_SEED = 42

BETA_GRID = list(S5R.BETA_GRID)
C_GRID = list(S5R.C_GRID)
GAMMA_FACTORS = list(S5R.GAMMA_FACTORS)
LR_GRID = list(S5R.LR_GRID)
PQK_G = [0.1, 0.3, 1.0, 3.0]
PQK_C = [0.1, 0.3, 1.0, 3.0, 10.0]
NPERM = 2
N_TASKS = 38  # tasks 0..19 = original_20 seeds 0..19; tasks 20..37 = groups_18 groups 0..17


def gram_spectrum_cpu(K):
    lam = np.maximum(np.linalg.eigvalsh(np.asarray(K, dtype=np.float64)), 0.0)[::-1]
    p = lam / lam.sum()
    nz = p > 0
    return {
        "eff_rank": float(np.exp(-(p[nz] * np.log(p[nz])).sum())),
        "top10_mass": float(p[:10].sum()),
        "top1_mass": float(p[0]),
        "n_above_1e6": int((lam > 1e-6 * lam[0]).sum()),
        "n": int(len(lam)),
    }


class QModelCPU:
    def __init__(self, Ftr, ytr, beta, C, keep_gram=False, workers=1, Ktr_precomp=None):
        self.beta = float(beta)
        K = (
            Ktr_precomp
            if Ktr_precomp is not None
            else mps_kernel(self.beta * Ftr, self.beta * Ftr, row_chunk=64, workers=workers, round8=True, unit_diag=True)
        )
        svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ytr)
        self.spec = gram_spectrum_cpu(K) if keep_gram else None
        self.Bsv = site_tensors(self.beta * Ftr[svc.support_])
        self.dual = np.asarray(svc.dual_coef_[0], dtype=np.float64)
        self.b = float(svc.intercept_[0])
        self.n_sv = int(len(svc.support_))

    def dec(self, Fm):
        Fm_arr = np.asarray(Fm, dtype=np.float64)
        A = site_tensors(self.beta * Fm_arr)
        ov = mps_overlap_block(A, self.Bsv, np.arange(len(Fm_arr)))
        K = np.round(np.abs(ov) ** 2, 8)
        return K @ self.dual + self.b


class RModelCPU:
    def __init__(self, Ftr, ytr, gam, C, keep_gram=False, Ktr_precomp=None):
        self.gam = float(gam)
        K = Ktr_precomp if Ktr_precomp is not None else rbf_kernel(Ftr, Ftr, gamma=self.gam)
        svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ytr)
        self.spec = gram_spectrum_cpu(K) if keep_gram else None
        self.Xsv = np.asarray(Ftr[svc.support_], dtype=np.float64)
        self.dual = np.asarray(svc.dual_coef_[0], dtype=np.float64)
        self.b = float(svc.intercept_[0])
        self.n_sv = int(len(svc.support_))

    def dec(self, Fm):
        K = rbf_kernel(np.asarray(Fm, dtype=np.float64), self.Xsv, gamma=self.gam)
        return K @ self.dual + self.b


def prod_states_cpu(F, beta):
    half = (float(beta) * np.asarray(F, dtype=np.float64)) / 2.0
    c, s = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half), np.exp(1j * half)
    phi0 = (c * e_m - s * e_p) / np.sqrt(2.0)
    phi1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    return np.stack([phi0 * e_m, phi1 * e_p], axis=2)


def prod_logk_cpu(Ua, Ub, per_qubit=False):
    A, q, _ = Ua.shape
    B = Ub.shape[0]
    out = np.empty((q, A, B), dtype=np.float64) if per_qubit else None
    tot = np.zeros((A, B), dtype=np.float64)
    for k in range(q):
        ov = Ua[:, k, :].conj() @ Ub[:, k, :].T
        lk = np.log(np.maximum(ov.real ** 2 + ov.imag ** 2, 1e-300))
        if per_qubit:
            out[k] = lk
        tot += lk
    return out if per_qubit else tot


def prod_bloch_cpu(F, beta):
    U = prod_states_cpu(F, beta)
    c = U[:, :, 0].conj() * U[:, :, 1]
    return np.stack([2.0 * c.real, 2.0 * c.imag, np.abs(U[:, :, 0]) ** 2 - np.abs(U[:, :, 1]) ** 2], axis=2)


class NCModelCPU:
    def __init__(self, Ftr, ytr, beta, C, Ktr_precomp=None):
        self.beta = float(beta)
        if Ktr_precomp is None:
            U = prod_states_cpu(Ftr, self.beta)
            K = np.exp(prod_logk_cpu(U, U))
            np.fill_diagonal(K, 1.0)
        else:
            K = Ktr_precomp
        svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ytr)
        self.Bsv = prod_bloch_cpu(Ftr[svc.support_], self.beta)
        self.dual = np.asarray(svc.dual_coef_[0], dtype=np.float64)
        self.b = float(svc.intercept_[0])
        self.n_sv = int(len(svc.support_))

    def dec(self, Fm):
        B = prod_bloch_cpu(Fm, self.beta)
        lk = np.zeros((len(Fm), len(self.dual)), dtype=np.float64)
        for k in range(B.shape[1]):
            g = np.maximum((1.0 + B[:, k, :] @ self.Bsv[:, k, :].T) * 0.5, 1e-30)
            lk += np.log(g)
        return np.exp(lk) @ self.dual + self.b


def rot_matrix(q, idx):
    rs = np.random.RandomState(9000 + 100 * q + idx)
    Q, Rm = np.linalg.qr(rs.randn(q, q))
    return Q * np.sign(np.diag(Rm))[None, :]


def prep_rotated(Xtr, Xte, q, Q):
    ss = StandardScaler().fit(Xtr)
    a, b = ss.transform(Xtr), ss.transform(Xte)
    pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(a)
    Ztr, Zte = pca.transform(a) @ Q, pca.transform(b) @ Q
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(Ztr)
    return np.asarray(mm.transform(Ztr), dtype=np.float64), np.asarray(mm.transform(Zte), dtype=np.float64)


def pi_occ_cpu(decf, Fte, yte, med, q, a_all):
    n = len(yte)
    pi = np.zeros(q, dtype=np.float64)
    occ = np.zeros(q, dtype=np.float64)
    for j in range(q):
        rs = np.random.RandomState(100 + j)
        vals = []
        for _ in range(5):
            Fp = Fte.copy()
            Fp[:, j] = Fp[rs.permutation(n), j]
            vals.append(L8.auc(yte, decf(Fp)))
        pi[j] = a_all - float(np.mean(vals))
        Fo = Fte.copy()
        Fo[:, j] = med[j]
        occ[j] = a_all - L8.auc(yte, decf(Fo))
    return pi, occ


def bin_corr(a, b):
    a = np.asarray(a, dtype=np.float64) - np.mean(a)
    b = np.asarray(b, dtype=np.float64) - np.mean(b)
    den = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def safe_pcor_1d(V, i, j, ctrl):
    sub = V[:, [i, j] + list(ctrl)].astype(np.float64)
    sub = sub - sub.mean(axis=0, keepdims=True)
    keep_ctrl = [2 + c_idx for c_idx in range(len(ctrl)) if sub[:, 2 + c_idx].std() > 1e-12]
    if sub[:, 0].std() <= 1e-12 or sub[:, 1].std() <= 1e-12:
        return 0.0
    if not keep_ctrl:
        return bin_corr(sub[:, 0], sub[:, 1])
    X_ctrl = sub[:, keep_ctrl]
    r0 = sub[:, 0] - X_ctrl @ np.linalg.lstsq(X_ctrl, sub[:, 0], rcond=None)[0]
    r1 = sub[:, 1] - X_ctrl @ np.linalg.lstsq(X_ctrl, sub[:, 1], rcond=None)[0]
    return bin_corr(r0, r1)


def safe_partial_r2(y_vec, groups_dict):
    y = np.asarray(y_vec, dtype=np.float64)
    y = y - y.mean()
    tss = float((y ** 2).sum())
    if tss <= 1e-15:
        return {"r2_full": 0.0, **{f"partial_r2_{g}": 0.0 for g in groups_dict}}
    col_blocks = []
    group_slices = {}
    cur = 0
    for gname, mat in groups_dict.items():
        m2 = np.atleast_2d(np.asarray(mat, dtype=np.float64))
        if m2.shape[0] != len(y):
            m2 = m2.T
        m2 = m2 - m2.mean(axis=0, keepdims=True)
        col_blocks.append(m2)
        group_slices[gname] = list(range(cur, cur + m2.shape[1]))
        cur += m2.shape[1]
    X_full = np.hstack(col_blocks)
    beta_f = np.linalg.lstsq(X_full, y, rcond=None)[0]
    rss_full = float(((y - X_full @ beta_f) ** 2).sum())
    out = {"r2_full": float(max(0.0, 1.0 - rss_full / tss))}
    all_cols = list(range(X_full.shape[1]))
    for gname, gcols in group_slices.items():
        rem = [c for c in all_cols if c not in gcols]
        X_rem = X_full[:, rem]
        beta_r = np.linalg.lstsq(X_rem, y, rcond=None)[0]
        rss_wo = float(((y - X_rem @ beta_r) ** 2).sum())
        out[f"partial_r2_{gname}"] = float((rss_wo - rss_full) / rss_wo) if rss_wo > 1e-15 else 0.0
    return out


_POOL_CACHE = {}
_META_CXR_CACHE = None


def get_pool_with_did(enc):
    if enc not in _POOL_CACHE:
        p = np.load(os.path.join(POOL_DIR, POOL_FILES[enc]))
        _POOL_CACHE[enc] = (p["X"].astype(np.float64), p["y"].astype(np.int64), p["dicom_id"].astype(str))
    return _POOL_CACHE[enc]


def load_seed_with_did(enc, seed):
    path = model_path(QML_DATA_KEY[enc], int(seed))
    X_s, y_s, _ = load_xy(path)
    df = pd.read_parquet(path)
    col = next(c for c in INSURANCE_COLS if c in df.columns)
    df = df[["dicom_id", col, "embedding"]].dropna(subset=[col, "embedding"])
    dids = df["dicom_id"].astype(str).values
    assert len(dids) == len(X_s)
    return X_s.astype(np.float64), y_s.astype(np.int64), dids


def get_meta_table():
    """In-memory metadata join across MIMIC-CXR + MIMIC-IV keyed by dicom_id during alignment only."""
    global _META_CXR_CACHE
    if _META_CXR_CACHE is not None:
        return _META_CXR_CACHE

    cx = pd.read_csv(
        CXR_META_CSV,
        usecols=["dicom_id", "subject_id", "StudyDate", "StudyTime", "ViewPosition", "PerformedProcedureStepDescription"],
    ).drop_duplicates("dicom_id")
    sid = cx["subject_id"].astype(np.int64).values

    pt = pd.read_csv(os.path.join(MIMIC_HOSP, "patients.csv.gz"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"]).set_index("subject_id")
    sd = cx["StudyDate"].astype(int).astype(str)
    st = cx["StudyTime"].astype(float).astype(int).astype(str).str.zfill(6)
    year = pd.to_datetime(sd + st, format="%Y%m%d%H%M%S", errors="coerce").dt.year.fillna(0).astype(int).values
    p_al = pt.reindex(sid)
    age = (p_al["anchor_age"].values + (year - p_al["anchor_year"].values)).astype(np.float64)
    sex_f = (p_al["gender"].values == "F").astype(np.float64)

    ad = pd.read_csv(os.path.join(MIMIC_HOSP, "admissions.csv.gz"), usecols=["subject_id", "race"])
    ad["rg_s8"] = ad["race"].map(F1R.rgroup)
    mode_s8 = ad.groupby("subject_id")["rg_s8"].agg(lambda s: s.value_counts().index[0])
    race_s8 = pd.Series(sid).map(mode_s8).fillna("other").values

    raw_up = ad["race"].fillna("UNKNOWN").astype(str).str.upper()
    ad_rec = ad[~raw_up.isin(F1R.MISSING)].copy()
    ad_rec["rg_f1"] = ad_rec["race"].map(F1R.rgroup)
    mode_f1 = ad_rec.groupby("subject_id")["rg_f1"].agg(lambda s: s.value_counts().index[0])
    race_f1 = pd.Series(sid).map(mode_f1).values

    view_raw = cx["ViewPosition"].fillna("NA").astype(str).values
    view = np.where(
        np.isin(view_raw, ["PA", "AP", "LATERAL", "LL"]),
        np.where(view_raw == "LL", "LATERAL", view_raw),
        "other",
    )
    desc = cx["PerformedProcedureStepDescription"].fillna("").astype(str).str.upper().values
    portable = np.array(["PORTABLE" in d for d in desc], dtype=np.float64)

    meta_df = pd.DataFrame(
        {
            "age": age,
            "sex_f": sex_f,
            "race": race_s8,
            "race_f1": race_f1,
            "view": view,
            "portable": portable,
        },
        index=cx["dicom_id"].astype(str).values,
    )
    del cx, sid, pt, p_al, ad, ad_rec
    _META_CXR_CACHE = meta_df
    return _META_CXR_CACHE


def slice_meta_for_dids(dids):
    mdf = get_meta_table().reindex(dids)
    assert mdf["age"].notna().all(), "missing metadata row for dicom_id"
    return {
        "age": mdf["age"].values.astype(np.float64),
        "sex_f": mdf["sex_f"].values.astype(np.float64),
        "race": mdf["race"].values,
        "race_f1": mdf["race_f1"].values,
        "view": mdf["view"].values,
        "portable": mdf["portable"].values.astype(np.float64),
    }


def load_design_subset(design, enc, idx):
    """Return (X_sub, y_sub, meta_sub) for either original_20 (seed idx) or groups_18 (group idx)."""
    if design == "original_20":
        X_sub, y_sub, dids = load_seed_with_did(enc, idx)
    elif design == "groups_18":
        X_all, y_all, did_all = get_pool_with_did(enc)
        sub = DPR.make_subsets()[idx]
        X_sub, y_sub, dids = X_all[sub], y_all[sub], did_all[sub]
    else:
        raise ValueError(f"unknown design {design}")
    meta_sub = slice_meta_for_dids(dids)
    del dids
    return X_sub, y_sub, meta_sub


def all_tasks_map():
    """38 tasks (0..37): tasks 0..19 = original_20 seeds 0..19; tasks 20..37 = groups_18 groups 0..17."""
    tmap = {}
    for s in range(K_ORIG):
        ulist = [("C", "original_20", enc, q, s) for enc in ENCODERS for q in QS]
        if s == 0:
            for enc in ENCODERS:
                ulist.append(("T", "original_20", enc, 8, 0))
        tmap[s] = ulist
    for k in range(K_GROUPS):
        tid = K_ORIG + k
        ulist = [("C", "groups_18", enc, q, k) for enc in ENCODERS for q in QS]
        if k == 0:
            for enc in ENCODERS:
                ulist.append(("T", "groups_18", enc, 8, 0))
        tmap[tid] = ulist
    assert len(tmap) == N_TASKS
    return tmap


def unit_stem(u):
    kind, design, enc, q, idx = u
    if kind == "T":
        return f"T__{design}__{enc}__q{q:02d}"
    return f"C__{design}__{enc}__q{q:02d}__i{idx:02d}"


def verify_partition_and_meta(out_json=None):
    info = DPR.check_partition(out_json=None)
    stored_path = os.path.join(RESULTS, "2026-11_bands_disjoint_pool", "step0_partition_check.json")
    if os.path.exists(stored_path):
        st = json.load(open(stored_path))
        for key in ("shuffle_seed", "pool_rows", "pool_unique_patients", "n_subsets", "subset_size", "max_pairwise_patient_overlap"):
            assert info[key] == st[key], (key, info[key], st[key])
    # Also check seed_0 metadata alignment on original_20 for both encoders
    orig_sizes = {}
    for enc in ENCODERS:
        Xs, ys, ms = load_design_subset("original_20", enc, 0)
        assert len(Xs) == len(ys) == len(ms["age"]) and int(np.isnan(ms["age"]).sum()) == 0
        orig_sizes[enc] = int(len(Xs))
    info["original_20_seed0_rows"] = orig_sizes
    if out_json is not None:
        tmp = out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(info, f, indent=2)
        os.replace(tmp, out_json)
    return info


def tune_quantum_and_rbf(Ftr, ytr, folds, q, workers):
    gs = 1.0 / (q * Ftr.var())
    cvq, kq_cache = {}, {}
    for beta in BETA_GRID:
        Kt = mps_kernel(beta * Ftr, beta * Ftr, row_chunk=64, workers=workers, round8=True, unit_diag=True)
        kq_cache[beta] = Kt
        for C, sc in S5R.cv_kernel(Kt, ytr, folds, C_GRID).items():
            cvq[(beta, C)] = sc
    bq = max(cvq, key=lambda key: (cvq[key], -BETA_GRID.index(key[0]), -C_GRID.index(key[1])))
    K_best_q = kq_cache[bq[0]]
    del kq_cache

    cvr, kr_cache = {}, {}
    for gf in GAMMA_FACTORS:
        Kr = rbf_kernel(Ftr, Ftr, gamma=gf * gs)
        kr_cache[gf] = Kr
        for C, sc in S5R.cv_kernel(Kr, ytr, folds, C_GRID).items():
            cvr[(gf, C)] = sc
    br = max(cvr, key=lambda key: (cvr[key], -GAMMA_FACTORS.index(key[0]), -C_GRID.index(key[1])))
    K_best_r = kr_cache[br[0]]
    del kr_cache
    return bq, float(cvq[bq]), K_best_q, br, float(cvr[br]), float(br[0] * gs), K_best_r


def run_factorisation_unit(design, enc, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stem = unit_stem(("T", design, enc, 8, 0))
    out_path = os.path.join(out_dir, f"{stem}.json")
    if os.path.exists(out_path):
        print(f"skip existing {stem}", flush=True)
        return
    t0 = time.time()
    F_list = []
    with threadpool_limits(limits=1):
        for idx in range(DESIGN_K[design]):
            X_sub, y_sub, _ = load_design_subset(design, enc, idx)
            Xtr, _, _, _, Xte, _ = split_like_qsvm(X_sub, y_sub, SPLIT_SEED)
            _, Fte = data_prepare_cv(8, Xtr, Xte, fix_leakage=True, pi_angles=False, svd_solver="full", random_state=0)
            F_list.append(np.asarray(Fte, dtype=np.float64))
        F_all = np.vstack(F_list)
        n = 2000
        rs = np.random.RandomState(9)
        ia, ib, ic, id_ = (rs.randint(0, len(F_all), n) for _ in range(4))
        sp = rs.rand(n, 8) < 0.5
        for i in range(n):
            while sp[i].all() or not sp[i].any():
                sp[i] = rs.rand(8) < 0.5
        a, a2, b, b2 = F_all[ia], F_all[ib], F_all[ic], F_all[id_]
        x1, x2, x3, x4 = np.where(sp, a, a2), np.where(sp, b, b2), np.where(sp, a2, a), np.where(sp, b2, b)

        def k_ent(U, V, beta):
            pu = L5.gpu_statevectors(U, beta, device="cpu", cdt=torch.complex128)
            pv = L5.gpu_statevectors(V, beta, device="cpu", cdt=torch.complex128)
            ov = (pu.conj() * pv).sum(1)
            return (ov.real ** 2 + ov.imag ** 2).cpu().numpy()

        def k_nc(U, V, beta):
            pu, pv = prod_states_cpu(U, beta), prod_states_cpu(V, beta)
            ov = (pu.conj() * pv).sum(-1)
            return np.exp(np.log(np.maximum(ov.real ** 2 + ov.imag ** 2, 1e-300)).sum(1))

        res = {}
        for beta in (0.5, 1.0, 2.0):
            for nm, kf in (("entangled", k_ent), ("nocx", k_nc)):
                Lh = kf(a, b, beta) * kf(a2, b2, beta)
                Rh = kf(x1, x2, beta) * kf(x3, x4, beta)
                mx = np.maximum(Lh, Rh)
                ok = mx > 1e-12
                rel = np.abs(Lh - Rh)[ok] / mx[ok]
                res[f"{nm}_beta{beta}"] = {
                    "n": int(ok.sum()),
                    "max": float(rel.max()),
                    "q99": float(np.quantile(rel, 0.99)),
                    "median": float(np.median(rel)),
                    "share_above_1e6": float((rel > 1e-6).mean()),
                }
    rec = {
        "unit": stem,
        "kind": "T",
        "design": design,
        "encoder": enc,
        "q": 8,
        "n_pairs": 2000,
        "n_test_pool_rows": int(len(F_all)),
        "res": res,
        "sec": round(time.time() - t0, 2),
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, out_path)
    print(f"done {stem} in {rec['sec']:.1f}s max_ent={max(v['max'] for k, v in res.items() if k.startswith('entangled')):.3e}", flush=True)


def run_cell_unit(design, enc, q, idx, out_dir, workers):
    os.makedirs(out_dir, exist_ok=True)
    stem = unit_stem(("C", design, enc, q, idx))
    out_path = os.path.join(out_dir, f"{stem}.json")
    if os.path.exists(out_path):
        print(f"skip existing {stem}", flush=True)
        return

    t0 = time.time()
    X_sub, y_sub, meta_sub = load_design_subset(design, enc, idx)
    local_ids = np.arange(len(X_sub))[:, None]

    Xtr, ytr, _, _, Xte, yte = split_like_qsvm(X_sub, y_sub, SPLIT_SEED)
    idx_tr_2d, _, _, _, idx_te_2d, _ = split_like_qsvm(local_ids, y_sub, SPLIT_SEED)
    tr_idx = idx_tr_2d[:, 0]
    te_idx = idx_te_2d[:, 0]
    assert np.array_equal(X_sub[tr_idx], Xtr) and np.array_equal(X_sub[te_idx], Xte)
    assert np.array_equal(y_sub[tr_idx], ytr) and np.array_equal(y_sub[te_idx], yte)

    with threadpool_limits(limits=1):
        Ftr, Fte = data_prepare_cv(q, Xtr, Xte, fix_leakage=True, pi_angles=False, svd_solver="full", random_state=0)
        Ftr = np.asarray(Ftr, dtype=np.float64)
        Fte = np.asarray(Fte, dtype=np.float64)
        ytr = np.asarray(ytr, dtype=np.int64)
        yte = np.asarray(yte, dtype=np.int64)
        med = np.median(Ftr, axis=0)
        all_te_rows = np.arange(len(yte))
        folds = list(StratifiedKFold(3, shuffle=True, random_state=idx).split(Ftr, ytr))

        bq, cv_q, Ktr_q, br, cv_r, gam_r, Ktr_r = tune_quantum_and_rbf(Ftr, ytr, folds, q, workers)
        qm = QModelCPU(Ftr, ytr, bq[0], bq[1], keep_gram=True, workers=workers, Ktr_precomp=Ktr_q)
        rm = RModelCPU(Ftr, ytr, gam_r, br[1], keep_gram=True, Ktr_precomp=Ktr_r)
        del Ktr_q, Ktr_r

        pipe_lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
        glr = GridSearchCV(pipe_lr, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=1, refit=False).fit(Ftr, ytr)
        c_lr = float(glr.best_params_["logisticregression__C"])
        cv_lr = float(glr.best_score_)
        lm = L8.LRModel(Ftr, ytr, c_lr)

        dq, dr, dl = qm.dec(Fte), rm.dec(Fte), lm.dec(Fte)

        dtr_m, dte_m, mk_m = L8.reference_models(meta_sub, tr_idx, te_idx)
        dref = {name: fn().fit(dtr_m, ytr).decision_function(dte_m) for name, fn in mk_m.items()}

        aucs = {
            "quantum": L8.auc(yte, dq),
            "rbf": L8.auc(yte, dr),
            "lr": L8.auc(yte, dl),
            "ref_age": L8.auc(yte, dref["age"]),
            "ref_age_sex": L8.auc(yte, dref["age_sex"]),
            "ref_meta_all": L8.auc(yte, dref["meta_all"]),
        }
        f1s = {
            "quantum": S5R.metrics(yte, dq)["f1"],
            "rbf": S5R.metrics(yte, dr)["f1"],
            "lr": S5R.metrics(yte, dl)["f1"],
        }

        imp_q = L8.importance_suite(qm.dec, Fte, yte, med, q, all_te_rows)
        imp_r = L8.importance_suite(rm.dec, Fte, yte, med, q, all_te_rows)
        imp_l = L8.importance_suite(lm.dec, Fte, yte, med, q, all_te_rows)

        psi_te = L5.gpu_statevectors(Fte, bq[0], device="cpu", cdt=torch.complex128)
        ent_te, top3_schmidt = L8.mid_cut(psi_te, q, chunk=256)
        rho_ent_margin = float(L8.spearman(ent_te, np.abs(dq)))
        err_te = ((dq > 0).astype(int) != yte).astype(int)
        auc_ent_err = float(L8.auc(err_te, ent_te)) if 0 < err_te.sum() < len(err_te) else np.nan

        Ptr_chunks = []
        for a in range(0, len(Ftr), 512):
            psi_c = L5.gpu_statevectors(Ftr[a:a + 512], bq[0], device="cpu", cdt=torch.complex128)
            Ptr_chunks.append(L8.pauli_features(psi_c, q, chunk=256))
            del psi_c
        Ptr = np.concatenate(Ptr_chunks, axis=0)
        Pte = L8.pauli_features(psi_te, q, chunk=256)
        del psi_te

        gate_mps = float(np.abs(Ptr[:min(300, len(Ftr)), :3 * q] - PQK.pqk_bloch_mps(bq[0] * Ftr[:min(300, len(Ftr))])).max())
        assert gate_mps < 1e-12, f"Pauli vs MPS Bloch mismatch {gate_mps}"

        cols = L8.pauli_columns(q)
        ctype = np.array([t for _, t in cols])
        single = np.where(ctype < 3)[0]
        pair = np.where(ctype >= 3)[0]
        allc = np.arange(len(cols))

        pauli_res, pauli_fits = {}, {}
        for pname, ix in (("lr_all", allc), ("lr_single", single), ("lr_pair", pair)):
            pp = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
            gp = GridSearchCV(pp, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=1, refit=False).fit(Ptr[:, ix], ytr)
            cb = float(gp.best_params_["logisticregression__C"])
            pp.set_params(logisticregression__C=cb).fit(Ptr[:, ix], ytr)
            dp = pp.decision_function(Pte[:, ix])
            pauli_res[pname] = {"C": cb, "cv_auc": float(gp.best_score_), "auc": L8.auc(yte, dp), "f1": S5R.metrics(yte, dp)["f1"]}
            pauli_fits[pname] = pp

        pipe_all = pauli_fits["lr_all"]
        w_all = np.abs(pipe_all[-1].coef_[0])
        tot_w = float(w_all.sum()) if w_all.sum() > 0 else 1.0
        coef_type_share = [float(w_all[ctype == t].sum() / tot_w) for t in range(12)]
        coef_single_share = float(w_all[single].sum() / tot_w)

        sc_p = StandardScaler().fit(Ptr)
        Ztr_p, Zte_p = sc_p.transform(Ptr), sc_p.transform(Pte)
        dfe = Ztr_p.shape[1]
        cv_pqk = {}
        for gf in PQK_G:
            for cp in PQK_C:
                s_list = []
                for f_tr, f_va in folds:
                    mp = SVC(kernel="rbf", gamma=gf / dfe, C=cp, class_weight="balanced").fit(Ztr_p[f_tr], ytr[f_tr])
                    s_list.append(roc_auc_score(ytr[f_va], mp.decision_function(Ztr_p[f_va])))
                cv_pqk[(gf, cp)] = float(np.mean(s_list))
        bpqk = max(cv_pqk, key=lambda key: (cv_pqk[key], -PQK_G.index(key[0]), -PQK_C.index(key[1])))
        mpqk = SVC(kernel="rbf", gamma=bpqk[0] / dfe, C=bpqk[1], class_weight="balanced").fit(Ztr_p, ytr)
        dpqk = mpqk.decision_function(Zte_p)
        pauli_res["pqk_rbf"] = {"gf": bpqk[0], "C": bpqk[1], "cv_auc": cv_pqk[bpqk], "auc": L8.auc(yte, dpqk), "f1": S5R.metrics(yte, dpqk)["f1"]}
        del Ptr, Pte, Ztr_p, Zte_p

        cv_nc, knc_cache = {}, {}
        for b_nc in BETA_GRID:
            U_nc = prod_states_cpu(Ftr, b_nc)
            K_nc = np.exp(prod_logk_cpu(U_nc, U_nc))
            np.fill_diagonal(K_nc, 1.0)
            knc_cache[b_nc] = K_nc
            for C_nc, sc in S5R.cv_kernel(K_nc, ytr, folds, C_GRID).items():
                cv_nc[(b_nc, C_nc)] = sc
        b_nc_best = max(cv_nc, key=lambda key: (cv_nc[key], -BETA_GRID.index(key[0]), -C_GRID.index(key[1])))
        nc_tuned = NCModelCPU(Ftr, ytr, b_nc_best[0], b_nc_best[1], Ktr_precomp=knc_cache[b_nc_best[0]])
        d_nc_tuned = nc_tuned.dec(Fte)

        c_same_best = max(C_GRID, key=lambda c_val: (cv_nc[(bq[0], c_val)], -C_GRID.index(c_val)))
        nc_same = NCModelCPU(Ftr, ytr, bq[0], c_same_best, Ktr_precomp=knc_cache[bq[0]])
        d_nc_same = nc_same.dec(Fte)
        del knc_cache

        pauli_res["nocx_tuned"] = {
            "beta": float(b_nc_best[0]),
            "C": float(b_nc_best[1]),
            "cv_auc": float(cv_nc[b_nc_best]),
            "auc": L8.auc(yte, d_nc_tuned),
            "f1": S5R.metrics(yte, d_nc_tuned)["f1"],
            "n_sv": nc_tuned.n_sv,
        }
        pauli_res["nocx_same_beta"] = {
            "beta": float(bq[0]),
            "C": float(c_same_best),
            "cv_auc": float(cv_nc[(bq[0], c_same_best)]),
            "auc": L8.auc(yte, d_nc_same),
            "f1": S5R.metrics(yte, d_nc_same)["f1"],
            "n_sv": nc_same.n_sv,
        }
        for pk in ("lr_all", "lr_single", "lr_pair", "pqk_rbf", "nocx_tuned", "nocx_same_beta"):
            aucs[pk] = pauli_res[pk]["auc"]

        age_te = meta_sub["age"][te_idx]
        sex_te = meta_sub["sex_f"][te_idx]
        port_te = meta_sub["portable"][te_idx]
        view_te = meta_sub["view"][te_idx]
        race_s8_te = meta_sub["race"][te_idx]
        race_f1_te = meta_sub["race_f1"][te_idx]

        ap_te = (view_te == "AP").astype(np.float64)
        cov_bin = {
            "sex_f": sex_te,
            "white": (race_s8_te == "white").astype(np.float64),
            "black": (race_s8_te == "black").astype(np.float64),
            "hispanic": (race_s8_te == "hispanic").astype(np.float64),
            "asian": (race_s8_te == "asian").astype(np.float64),
            "other": (race_s8_te == "other").astype(np.float64),
            "ap": ap_te,
            "portable": port_te,
        }

        evr = PCA(n_components=q, svd_solver="full", random_state=0).fit(StandardScaler().fit_transform(Xtr)).explained_variance_ratio_
        comp_meta = {
            "evr": [float(x) for x in evr],
            "rho_age": [float(L8.spearman(Fte[:, j], age_te)) for j in range(q)],
            "r_label": [bin_corr(Fte[:, j], yte.astype(np.float64)) for j in range(q)],
        }
        for cname, cvec in cov_bin.items():
            comp_meta[f"r_{cname}"] = [bin_corr(Fte[:, j], cvec) for j in range(q)]

        top_shap_idx = int(np.argmax(imp_q["shap"]))
        top_pi_idx = int(np.argmax(imp_q["pi"]))
        top_comp_vec = Fte[:, top_shap_idx]

        strata = {}
        for sname, smask in (("lt65", age_te < 65), ("ge65", age_te >= 65)):
            yy = yte[smask]
            strata[sname] = {
                "n": int(smask.sum()),
                "private": float(yy.mean()) if len(yy) else np.nan,
                **(
                    {
                        "quantum": L8.auc(yy, dq[smask]),
                        "rbf": L8.auc(yy, dr[smask]),
                        "lr": L8.auc(yy, dl[smask]),
                        "ref_age": L8.auc(yy, dref["age"][smask]),
                    }
                    if 0 < yy.sum() < len(yy)
                    else {}
                ),
            }

        dis_mask = (dq > 0) != (dr > 0)
        agr_mask = ~dis_mask
        n_dis = int(dis_mask.sum())
        n_agr = int(agr_mask.sum())
        dis_stats = {
            "n_dis": n_dis,
            "n_agr": n_agr,
            "dis_age_sum": float(age_te[dis_mask].sum()) if n_dis else 0.0,
            "dis_age_sumsq": float((age_te[dis_mask] ** 2).sum()) if n_dis else 0.0,
            "agr_age_sum": float(age_te[agr_mask].sum()) if n_agr else 0.0,
            "agr_age_sumsq": float((age_te[agr_mask] ** 2).sum()) if n_agr else 0.0,
            "dis_cov_sums": {cn: float(cv[dis_mask].sum()) if n_dis else 0.0 for cn, cv in cov_bin.items()},
            "agr_cov_sums": {cn: float(cv[agr_mask].sum()) if n_agr else 0.0 for cn, cv in cov_bin.items()},
            "dis_private_sum": float(yte[dis_mask].sum()) if n_dis else 0.0,
            "agr_private_sum": float(yte[agr_mask].sum()) if n_agr else 0.0,
        }

        V_s9b_dq = np.column_stack([S9C.rank(dq), S9C.rank(age_te), S9C.rank(ap_te), S9C.rank(port_te)])
        V_s9b_top = np.column_stack([S9C.rank(top_comp_vec), S9C.rank(age_te), S9C.rank(ap_te), S9C.rank(port_te)])
        s9b_partials = {
            "dq_zero_age": bin_corr(V_s9b_dq[:, 0], V_s9b_dq[:, 1]),
            "dq_p_age_ctrl_ap_portable": safe_pcor_1d(V_s9b_dq, 0, 1, [2, 3]),
            "top_abs_zero_age": abs(bin_corr(V_s9b_top[:, 0], V_s9b_top[:, 1])),
            "top_abs_p_age_ctrl_ap_portable": abs(safe_pcor_1d(V_s9b_top, 0, 1, [2, 3])),
            "top_abs_p_ap_ctrl_age": abs(safe_pcor_1d(V_s9b_top, 0, 2, [1])),
            "top_abs_p_ap_ctrl_age_portable": abs(safe_pcor_1d(V_s9b_top, 0, 2, [1, 3])),
        }
        age_z = (age_te - age_te.mean()) / max(age_te.std(), 1e-12)
        race_dum_s8 = np.column_stack([cov_bin["black"], cov_bin["hispanic"], cov_bin["asian"], cov_bin["other"]])
        reg_s9b_q = safe_partial_r2(dq, {"age": age_z, "sex": sex_te, "race": race_dum_s8, "view": ap_te, "portable": port_te})
        reg_s9b_r = safe_partial_r2(dr, {"age": age_z, "sex": sex_te, "race": race_dum_s8, "view": ap_te, "portable": port_te})

        keep_race = pd.notna(race_f1_te)
        n_f1_retained = int(keep_race.sum())
        rk = race_f1_te[keep_race]
        dum_f1 = [
            (rk == "black").astype(np.float64),
            (rk == "hispanic").astype(np.float64),
            (rk == "asian").astype(np.float64),
            (rk == "other").astype(np.float64),
        ]
        V_f1_dq = np.column_stack(
            [S9C.rank(dq[keep_race]), S9C.rank(age_te[keep_race]), ap_te[keep_race], port_te[keep_race], sex_te[keep_race], *dum_f1]
        )
        V_f1_top = np.column_stack(
            [S9C.rank(top_comp_vec[keep_race]), S9C.rank(age_te[keep_race]), ap_te[keep_race], port_te[keep_race], sex_te[keep_race], *dum_f1]
        )
        f1_partials = {
            "n_test_total": int(len(yte)),
            "n_test_retained_race": n_f1_retained,
            "dq_abs_none": abs(bin_corr(S9C.rank(dq), S9C.rank(age_te))),
            "dq_abs_ctrl_view_portable": abs(s9b_partials["dq_p_age_ctrl_ap_portable"]),
            "dq_abs_ctrl_view_portable_sex_race": abs(safe_pcor_1d(V_f1_dq, 0, 1, [2, 3, 4, 5, 6, 7, 8])),
            "top_abs_none": s9b_partials["top_abs_zero_age"],
            "top_abs_ctrl_view_portable": s9b_partials["top_abs_p_age_ctrl_ap_portable"],
            "top_abs_ctrl_view_portable_sex_race": abs(safe_pcor_1d(V_f1_top, 0, 1, [2, 3, 4, 5, 6, 7, 8])),
        }

        gate_id = float(np.abs(prep_rotated(Xtr, Xte, q, np.eye(q))[0] - Ftr).max())
        assert gate_id < 1e-9, f"identity rotation mismatch {gate_id}"
        Q_rot = rot_matrix(q, idx)
        Ftr_rot, Fte_rot = prep_rotated(Xtr, Xte, q, Q_rot)
        med_rot = np.median(Ftr_rot, axis=0)
        bq_rot, cv_q_rot, Ktr_q_rot, br_rot, cv_r_rot, gam_r_rot, Ktr_r_rot = tune_quantum_and_rbf(Ftr_rot, ytr, folds, q, workers)
        qm_rot = QModelCPU(Ftr_rot, ytr, bq_rot[0], bq_rot[1], workers=workers, Ktr_precomp=Ktr_q_rot)
        rm_rot = RModelCPU(Ftr_rot, ytr, gam_r_rot, br_rot[1], Ktr_precomp=Ktr_r_rot)
        del Ktr_q_rot, Ktr_r_rot
        dq_rot, dr_rot = qm_rot.dec(Fte_rot), rm_rot.dec(Fte_rot)
        imp_q_rot = L8.importance_suite(qm_rot.dec, Fte_rot, yte, med_rot, q, all_te_rows)
        imp_r_rot = L8.importance_suite(rm_rot.dec, Fte_rot, yte, med_rot, q, all_te_rows)
        rot_rec = {
            "gate_identity": gate_id,
            "quantum_hyper": {"beta": float(bq_rot[0]), "C": float(bq_rot[1]), "cv_auc": cv_q_rot},
            "rbf_hyper": {"gamma_factor": float(br_rot[0]), "C": float(br_rot[1]), "cv_auc": cv_r_rot},
            "auc_quantum": L8.auc(yte, dq_rot),
            "auc_rbf": L8.auc(yte, dr_rot),
            "imp_quantum": imp_q_rot,
            "imp_rbf": imp_r_rot,
            "rho_dec_age_quantum": float(L8.spearman(dq_rot, age_te)),
        }

        gs_n = 1.0 / (q * Ftr.var())
        kq_grid = {b: mps_kernel(b * Ftr, b * Ftr, row_chunk=64, workers=workers, round8=True, unit_diag=True) for b in BETA_GRID}
        kr_grid = {gf: rbf_kernel(Ftr, Ftr, gamma=gf * gs_n) for gf in GAMMA_FACTORS}
        null_fits = []
        for p_idx in range(NPERM):
            rs_n = np.random.RandomState(70000 + 1000 * idx + 10 * p_idx + q)
            yp = ytr[rs_n.permutation(len(ytr))]
            folds_p = list(StratifiedKFold(3, shuffle=True, random_state=100 * idx + p_idx).split(Ftr, yp))
            cvq_p = {(b, c): sc for b in BETA_GRID for c, sc in S5R.cv_kernel(kq_grid[b], yp, folds_p, C_GRID).items()}
            bq_p = max(cvq_p, key=lambda key: (cvq_p[key], -BETA_GRID.index(key[0]), -C_GRID.index(key[1])))
            cvr_p = {(gf, c): sc for gf in GAMMA_FACTORS for c, sc in S5R.cv_kernel(kr_grid[gf], yp, folds_p, C_GRID).items()}
            br_p = max(cvr_p, key=lambda key: (cvr_p[key], -GAMMA_FACTORS.index(key[0]), -C_GRID.index(key[1])))

            qm_p = QModelCPU(Ftr, yp, bq_p[0], bq_p[1], workers=workers, Ktr_precomp=kq_grid[bq_p[0]])
            rm_p = RModelCPU(Ftr, yp, br_p[0] * gs_n, br_p[1], Ktr_precomp=kr_grid[br_p[0]])
            dqp, drp = qm_p.dec(Fte), rm_p.dec(Fte)
            aqp, arp = L8.auc(yte, dqp), L8.auc(yte, drp)
            pi_qp, _ = pi_occ_cpu(qm_p.dec, Fte, yte, med, q, aqp)
            pi_rp, _ = pi_occ_cpu(rm_p.dec, Fte, yte, med, q, arp)
            top_pi_p = int(np.argmax(pi_qp))
            null_fits.append({
                "perm_idx": p_idx,
                "quantum_beta": float(bq_p[0]),
                "quantum_C": float(bq_p[1]),
                "rbf_gf": float(br_p[0]),
                "rbf_C": float(br_p[1]),
                "auc_quantum": aqp,
                "auc_rbf": arp,
                "abs_rho_dec_age_quantum": abs(float(L8.spearman(dqp, age_te))),
                "top_pi_idx": top_pi_p,
                "abs_top_pi_rho_age": abs(float(comp_meta["rho_age"][top_pi_p])),
                "pi_spearman_q_vs_rbf": float(L8.spearman(pi_qp, pi_rp)),
                "max_pi_quantum": float(np.max(pi_qp)),
                "pi_quantum": [float(x) for x in pi_qp],
                "pi_rbf": [float(x) for x in pi_rp],
            })
        del kq_grid, kr_grid

    rec = {
        "unit": stem,
        "kind": "C",
        "design": design,
        "encoder": enc,
        "q": int(q),
        "subset": int(idx),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "pos_train": int(ytr.sum()),
        "pos_test": int(yte.sum()),
        "prep": "train_only",
        "precision": "complex128_float64_cpu",
        "hyper": {
            "quantum_tuned": {"beta": float(bq[0]), "C": float(bq[1]), "cv_auc": cv_q, "n_sv": qm.n_sv},
            "rbf_tuned": {"gamma_factor": float(br[0]), "gamma": gam_r, "C": float(br[1]), "cv_auc": cv_r, "n_sv": rm.n_sv},
            "logreg_q_tuned": {"C": c_lr, "cv_auc": cv_lr},
        },
        "aucs": aucs,
        "f1s": f1s,
        "imp": {"quantum": imp_q, "rbf": imp_r, "lr": imp_l},
        "top_shap_idx": top_shap_idx,
        "top_pi_idx": top_pi_idx,
        "top_shap_abs_rho_age": abs(float(comp_meta["rho_age"][top_shap_idx])),
        "top_pi_abs_rho_age": abs(float(comp_meta["rho_age"][top_pi_idx])),
        "sp_pi_q_rbf": float(L8.spearman(imp_q["pi"], imp_r["pi"])),
        "sp_shap_q_rbf": float(L8.spearman(imp_q["shap"], imp_r["shap"])),
        "rho_dec_age": {
            "quantum": float(L8.spearman(dq, age_te)),
            "rbf": float(L8.spearman(dr, age_te)),
            "lr": float(L8.spearman(dl, age_te)),
        },
        "ent": {
            "mean": float(ent_te.mean()),
            "q05": float(np.quantile(ent_te, 0.05)),
            "q50": float(np.median(ent_te)),
            "q95": float(np.quantile(ent_te, 0.95)),
            "max": float(ent_te.max()),
            "rank2_share": float((top3_schmidt[:, 1] > 1e-8).mean()),
            "max_third_weight": float(top3_schmidt[:, 2].max()),
            "rho_margin": rho_ent_margin,
            "auc_ent_error": auc_ent_err,
        },
        "spec": {"quantum": qm.spec, "rbf": rm.spec},
        "pauli": {
            "gate_pauli_vs_mps": gate_mps,
            "res": pauli_res,
            "coef_type_share": coef_type_share,
            "coef_single_share": coef_single_share,
        },
        "comp_meta": comp_meta,
        "strata": strata,
        "disagreement": dis_stats,
        "s9b_partials": s9b_partials,
        "s9b_reg_quantum": reg_s9b_q,
        "s9b_reg_rbf": reg_s9b_r,
        "f1_partials": f1_partials,
        "rotation": rot_rec,
        "null_fits": null_fits,
        "sec": round(time.time() - t0, 2),
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, out_path)
    print(
        f"done {stem} in {rec['sec']:.1f}s auc_q={aucs['quantum']:.4f} auc_rbf={aucs['rbf']:.4f} "
        f"auc_age={aucs['ref_age']:.4f} nocx={aucs['nocx_tuned']:.4f}",
        flush=True,
    )


def run_unit(u, out_dir, workers):
    kind, design, enc, q, idx = u
    if kind == "T":
        run_factorisation_unit(design, enc, out_dir)
    else:
        run_cell_unit(design, enc, q, idx, out_dir, workers)


def run_selfcheck():
    tmap = all_tasks_map()
    units = [u for tid in range(N_TASKS) for u in tmap[tid]]
    assert len(units) == 232 and len(set(units)) == 232

    rs = np.random.RandomState(11)
    Ftr = rs.uniform(-1.0, 1.0, size=(40, 8))
    Fte = rs.uniform(-1.0, 1.0, size=(17, 8))
    ytr = rs.randint(0, 2, size=40)
    qm = QModelCPU(Ftr, ytr, 0.5, 1.0, keep_gram=True, workers=1)
    dec_mps = qm.dec(Fte)
    p_tr = L5.gpu_statevectors(Ftr, 0.5, device="cpu", cdt=torch.complex128)
    p_te = L5.gpu_statevectors(Fte, 0.5, device="cpu", cdt=torch.complex128)
    Ktr_sv = L5.gpu_gram(p_tr, p_tr, unit_diag=True, round8=True)
    Kte_sv = L5.gpu_gram(p_te, p_tr, unit_diag=False, round8=True)
    svc_sv = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(Ktr_sv, ytr)
    dec_sv = svc_sv.decision_function(Kte_sv)
    max_dec_diff = float(np.abs(dec_mps - dec_sv).max())
    assert max_dec_diff < 1e-12, max_dec_diff

    pf = L8.pauli_features(p_te, 8, chunk=16)
    bl = PQK.pqk_bloch_mps(0.5 * Fte)
    max_pf_diff = float(np.abs(pf[:, :24] - bl).max())
    assert max_pf_diff < 1e-13, max_pf_diff
    print(f"selfcheck OK: 232/232 units across {N_TASKS} tasks, QModelCPU diff={max_dec_diff:.2e}, Pauli diff={max_pf_diff:.2e}")


def main():
    ap = argparse.ArgumentParser(description="Item C retuned interpretability runner on 20 subsets and 18 groups.")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--check-partition", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task", type=int, default=None, help=f"Slurm array task 0..{N_TASKS - 1}.")
    ap.add_argument("--tasks", type=str, default=None)
    ap.add_argument("--n_jobs", type=int, default=N_WORKERS_DEFAULT)
    args = ap.parse_args()

    if args.selfcheck:
        run_selfcheck()
        return

    if args.check_partition:
        info = verify_partition_and_meta(os.path.join(HERE, "step0_partition_check.json"))
        print("partition + meta check OK:", json.dumps(info))
        return

    if args.smoke:
        info = verify_partition_and_meta(os.path.join(HERE, "step0_partition_check.json"))
        print("step0_partition_check:", json.dumps(info), flush=True)
        smoke_dir = os.path.join(HERE, "smoke")
        run_unit(("T", "groups_18", "rad-dino", 8, 0), smoke_dir, args.n_jobs)
        run_unit(("C", "original_20", "rad-dino", 8, 0), smoke_dir, args.n_jobs)
        run_unit(("C", "groups_18", "rad-dino", 8, 0), smoke_dir, args.n_jobs)
        return

    tmap = all_tasks_map()
    out_dir = os.path.join(HERE, "parts")
    if args.task is not None:
        assert 0 <= args.task < N_TASKS
        for u in tmap[args.task]:
            run_unit(u, out_dir, args.n_jobs)
        return
    if args.tasks is not None:
        for ts in args.tasks.split(","):
            ts = ts.strip()
            if ts:
                for u in tmap[int(ts)]:
                    run_unit(u, out_dir, args.n_jobs)
        return
    ap.error("Pass one of --selfcheck, --check-partition, --smoke, --task, or --tasks.")


if __name__ == "__main__":
    main()
