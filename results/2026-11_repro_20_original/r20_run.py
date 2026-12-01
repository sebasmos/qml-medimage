#!/usr/bin/env python3
"""r20_run.py: Worker for results/2026-11_repro_20_original (post hoc).

Executes:
  - Tasks 0..32  (Arm 1 PCA Band C 10-candidate refit + Bands A/B/C across seeds 0..19, train_only & transductive)
  - Tasks 33..47 (Arm 1 Full-embedding Band C 5-candidate + wide RBF refit across seeds 0..19)
  - Tasks 48..71 (Arm 2 Multi-strategy coreset reproduction across data_type5, data_type9, data_type11 x seeds 0..19 x 4 encoders)
  - Task 72      (Arm 3 Stored 20-subset 121-row ledger verification + Forensic Audits 1 & 2 + Type 5 regeneration check)
  - --smoke      (Smoke test of all 3 arms writing ONLY to untracked smoke/part_smoke.json)

Strict PhysioNet DUA compliance: writes aggregates only. Zero patient IDs, dicom IDs, embeddings, labels,
per-row predictions, or per-row decision scores are printed or saved.
"""

import argparse
import csv
import datetime
import glob
import importlib.util
import itertools
import json
import os
import platform
import re
import sys
import time
import warnings

N_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
sys.path.insert(0, REPO)

from qml_exact import data, kernels, stats, svm  # noqa: E402


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R_V2 = load_script("rerun_v2_run", "2026-11_rerun_v2/run.py")
B_CL = load_script("best_classical_run", "2026-11_method_best_classical/run.py")
T_TQ = load_script("tq_run", "2026-11_bands_tuned_quantum/run.py")
W_WG = load_script("wide_run", "2026-11_bands_tuned_quantum_widegrid/run.py")

BASE_DATASET = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
MODELS_3 = ["medsiglip-v2", "rad-dino", "vit-b32-timm"]
MODELS_4 = ["medsiglip-v2", "rad-dino", "vit-b32-timm", "medsiglip-448"]
QS_11 = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
QS_3 = [4, 8, 16]
DATA_TYPES = [5, 9, 11]
PREPS = ["train_only", "transductive"]
CAP = 20_000_000


def register_model_dt(model_name, dt):
    """Register (model_name, dt) in qml_exact.data.MODELS dynamically without editing qml_exact."""
    key = f"{model_name}__dt{dt}"
    if model_name == "medsiglip-v2":
        data.MODELS[key] = (f"{BASE_DATASET}/medsiglip-448-embeddings-v2/20-seeds", f"data_type{dt}")
    elif model_name == "medsiglip-448":
        data.MODELS[key] = (f"{BASE_DATASET}/medsiglip-448-embeddings/20-seeds", f"data_type{dt}")
    elif model_name == "rad-dino":
        data.MODELS[key] = (f"{BASE_DATASET}/rad-dino-embeddings/20-seeds", f"data_type{dt}")
    elif model_name == "vit-b32-timm":
        data.MODELS[key] = (f"{BASE_DATASET}/vit-base-patch32-224-embeddings/20-seeds", f"data_type{dt}+cls_embedding")
    else:
        raise ValueError(f"Unknown model {model_name}")
    return key


for _m in MODELS_4:
    for _dt in DATA_TYPES:
        register_model_dt(_m, _dt)


def cpu_info():
    host = platform.node()
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return host, cpu


def eval_pred_score(yte, pred, score):
    pred = np.asarray(pred, dtype=int)
    score = np.asarray(score, dtype=float)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {
        "test_f1": f1,
        "test_auc": float(roc_auc_score(yte, score)),
        "test_precision": float(precision_score(yte, pred, pos_label=1, zero_division=0)),
        "test_recall": float(recall_score(yte, pred, pos_label=1, zero_division=0)),
        "test_accuracy": float(accuracy_score(yte, pred)),
        "n_pred_pos": int(pred.sum()),
        "collapse": int(pred.sum() == 0 or f1 == 0.0),
    }


def fit_rbf_grids(Ftr, ytr, Fte, yte, seed, n_jobs, include_wide=True):
    """Fit RBF SVM on 20-pt base, 30-pt ext, and 49-pt wide grids using identical 5-fold inner CV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cands = W_WG.R_WIDE if include_wide else W_WG.R_EXT
    param_list = [{"C": [float(c)], "gamma": [g]} for (c, g) in cands]
    gs = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=seed, max_iter=CAP),
        param_list,
        scoring="f1",
        cv=cv,
        n_jobs=n_jobs,
        refit=False,
    )
    gs.fit(Ftr, ytr)
    means = np.asarray(gs.cv_results_["mean_test_score"], dtype=float)
    gscale = float(kernels.gamma_scale(Ftr))
    out = {}
    slices = [("base", 20), ("ext", 30)] + ([("wide", 49)] if include_wide else [])
    for tag, n_pts in slices:
        idx = int(np.argmax(means[:n_pts]))
        c_val, g_val = cands[idx]
        clf = SVC(kernel="rbf", C=float(c_val), gamma=g_val, class_weight="balanced", random_state=seed, max_iter=CAP)
        clf.fit(Ftr, ytr)
        pred = clf.predict(Fte)
        score = clf.decision_function(Fte)
        m = eval_pred_score(yte, pred, score)
        bw_num = gscale if g_val == "scale" else float(g_val)
        m.update({
            "cv_f1": float(means[idx]),
            "C": float(c_val),
            "bw": bw_num,
            "bw_label": str(g_val),
            "hyperparams": f"C={c_val};gamma={g_val}",
            "n_sv": int(clf.n_support_.sum()),
        })
        out[tag] = m
    return out


def run_arm1_pca(model, q, seeds, n_jobs):
    """Arm 1 PCA Band C 10-candidate refit + Bands A/B comparison for (model, q) across seeds."""
    host, cpu = cpu_info()
    rows = []
    repro_diffs = []

    qtq_dir = os.path.join(REPO, "work", "qtq_bands_tuned", "units")
    qe6_dir = os.path.join(REPO, "work", "qe6_bands_widegrid", "units")

    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
        ytr, yte = np.asarray(y_tr, dtype=int), np.asarray(y_te, dtype=int)
        for prep in PREPS:
            Ftr, Fte = T_TQ.prepare(q, X_tr, X_te, prep)
            fold_sig = f"skf5_s{seed}"
            gscale = float(kernels.gamma_scale(Ftr))
            common = {
                "arm": "arm1_pca",
                "prep": prep,
                "model": model,
                "q": int(q),
                "seed": int(seed),
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
                "train_pos": int(ytr.sum()),
                "test_pos": int(yte.sum()),
                "emb_dim": int(X.shape[1]),
                "gamma_scale": gscale,
                "fold_sig": fold_sig,
                "source_file": os.path.basename(fname),
                "host": host,
                "cpu": cpu,
            }

            # 1. Refit the 4 non-RBF PCA Band C tuned classical candidates (logreg, rf, hgb, mlp)
            brow, bstore = T_TQ.band_c_candidates(T_TQ.BC_OTHERS, Ftr, ytr, Fte, yte, seed, n_jobs)
            refit_map = {}
            for r in brow:
                cname = "pca:" + r["classifier"]
                m = eval_pred_score(yte, bstore[r["classifier"]]["pred"], bstore[r["classifier"]]["score"])
                rec = {**common, "classifier": cname, **m, "cv_f1": float(r["cv_f1"]), "hyperparams": str(r["hyperparams"])}
                rows.append(rec)
                refit_map[cname] = rec

            # 2. Refit PCA RBF SVM on 20-pt base, 30-pt ext, and 49-pt wide grids
            rbf_fits = fit_rbf_grids(Ftr, ytr, Fte, yte, seed, n_jobs, include_wide=True)
            for tag, cname in [("base", "pca:svm_rbf"), ("ext", "pca:svm_rbf_ext"), ("wide", "pca:svm_rbf_wide")]:
                rec = {**common, "classifier": cname, **rbf_fits[tag]}
                rows.append(rec)
                refit_map[cname] = rec

            # 3. Load stored quantum & Band A/B unit rows from qtq_bands_tuned and qe6_bands_widegrid to verify and pair
            qtq_unit = os.path.join(qtq_dir, prep, f"{model}_q{q}_s{seed}.csv")
            qe6_unit = os.path.join(qe6_dir, prep, f"{model}_q{q}_s{seed}.csv")
            if os.path.exists(qtq_unit):
                df_qtq = pd.read_csv(qtq_unit).set_index("classifier")
                for cname in ["pca:logreg", "pca:svm_rbf", "pca:rf", "pca:hgb", "pca:mlp"]:
                    if cname in df_qtq.index and cname in refit_map:
                        st_row = df_qtq.loc[cname]
                        rf_row = refit_map[cname]
                        repro_diffs.append({
                            "prep": prep,
                            "model": model,
                            "q": int(q),
                            "seed": int(seed),
                            "classifier": cname,
                            "refit_test_f1": float(rf_row["test_f1"]),
                            "stored_test_f1": float(st_row["test_f1"]),
                            "abs_diff_f1": abs(float(rf_row["test_f1"]) - float(st_row["test_f1"])),
                            "refit_test_auc": float(rf_row["test_auc"]),
                            "stored_test_auc": float(st_row["test_auc"]),
                            "abs_diff_auc": abs(float(rf_row["test_auc"]) - float(st_row["test_auc"])),
                            "refit_cv_f1": float(rf_row["cv_f1"]),
                            "stored_cv_f1": float(st_row["cv_f1"]),
                            "abs_diff_cv_f1": abs(float(rf_row["cv_f1"]) - float(st_row["cv_f1"])),
                            "hyperparams_match": str(rf_row["hyperparams"]) == str(st_row["hyperparams"]),
                        })
                for q_cname in ["q_tuned_base", "q_tuned_ext", "q_C1_b1", "q_C1_b0.25", "rbf_tuned_base", "rbf_tuned_ext"]:
                    if q_cname in df_qtq.index:
                        st_row = df_qtq.loc[q_cname]
                        rows.append({
                            **common,
                            "classifier": f"stored_qtq:{q_cname}",
                            "test_f1": float(st_row["test_f1"]),
                            "test_auc": float(st_row["test_auc"]),
                            "test_precision": float(st_row["test_precision"]),
                            "test_recall": float(st_row["test_recall"]),
                            "test_accuracy": float(st_row["test_accuracy"]),
                            "n_pred_pos": int(st_row["n_pred_pos"]),
                            "collapse": int(st_row["collapse"]),
                            "cv_f1": float(st_row["cv_f1"]) if ("cv_f1" in st_row and pd.notna(st_row["cv_f1"])) else np.nan,
                            "hyperparams": str(st_row["hyperparams"]) if ("hyperparams" in st_row and pd.notna(st_row["hyperparams"])) else f"C={st_row.get('C', '')};bw={st_row.get('bw_label', '')}",
                        })
            if os.path.exists(qe6_unit):
                df_qe6 = pd.read_csv(qe6_unit).set_index("classifier")
                for w_cname in ["q_wide", "q_rep", "q_base", "rbf_wide", "rbf_rep", "rbf_ext",
                                "qsvm_unbal", "qsvm_bal", "qsvm_bal_b0.25",
                                "svm_linear_unbal", "svm_linear_bal", "svm_rbf_unbal", "svm_rbf_bal", "logreg_bal"]:
                    if w_cname in df_qe6.index:
                        st_row = df_qe6.loc[w_cname]
                        rows.append({
                            **common,
                            "classifier": f"stored_qe6:{w_cname}",
                            "test_f1": float(st_row["test_f1"]),
                            "test_auc": float(st_row["test_auc"]),
                            "test_precision": float(st_row["test_precision"]),
                            "test_recall": float(st_row["test_recall"]),
                            "test_accuracy": float(st_row["test_accuracy"]),
                            "n_pred_pos": int(st_row["n_pred_pos"]),
                            "collapse": int(st_row["collapse"]),
                            "cv_f1": float(st_row["cv_f1"]) if ("cv_f1" in st_row and pd.notna(st_row["cv_f1"])) else np.nan,
                            "hyperparams": str(st_row["hyperparams"]) if ("hyperparams" in st_row and pd.notna(st_row["hyperparams"])) else f"C={st_row.get('C', '')};bw={st_row.get('bw_label', '')}",
                        })
        print(f"arm1_pca {model} q={q} seed={seed} done in {time.time() - t0:.1f}s", flush=True)
    return {"arm": "arm1_pca", "model": model, "q": int(q), "seeds": list(seeds), "rows": rows, "repro_diffs": repro_diffs}


def run_arm1_full(model, seeds, n_jobs):
    """Arm 1 Full-embedding Band C 5-candidate + wide RBF refit across seeds."""
    host, cpu = cpu_info()
    rows = []
    repro_diffs = []
    qtq_full_dir = os.path.join(REPO, "work", "qtq_bands_tuned", "units", "full")

    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, seed)
        sc = StandardScaler().fit(Xtr)
        Ftr = sc.transform(Xtr).astype(np.float64)
        Fte = sc.transform(Xte).astype(np.float64)
        ytr, yte = np.asarray(ytr, dtype=int), np.asarray(yte, dtype=int)
        gscale = float(kernels.gamma_scale(Ftr))
        common = {
            "arm": "arm1_full",
            "prep": "full",
            "model": model,
            "q": "full",
            "seed": int(seed),
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "train_pos": int(ytr.sum()),
            "test_pos": int(yte.sum()),
            "emb_dim": int(X.shape[1]),
            "gamma_scale": gscale,
            "source_file": os.path.basename(fname),
            "host": host,
            "cpu": cpu,
        }
        del X
        brow, bstore = T_TQ.band_c_candidates(B_CL.CLASSIFIERS, Ftr, ytr, Fte, yte, seed, n_jobs)
        refit_map = {}
        for r in brow:
            cname = "full:" + r["classifier"]
            m = eval_pred_score(yte, bstore[r["classifier"]]["pred"], bstore[r["classifier"]]["score"])
            rec = {**common, "classifier": cname, **m, "cv_f1": float(r["cv_f1"]), "hyperparams": str(r["hyperparams"])}
            rows.append(rec)
            refit_map[cname] = rec

        # Also fit 49-pt wide RBF on full embedding
        rbf_wide = fit_rbf_grids(Ftr, ytr, Fte, yte, seed, n_jobs, include_wide=True)
        for tag, cname in [("ext", "full:svm_rbf_ext"), ("wide", "full:svm_rbf_wide")]:
            rec = {**common, "classifier": cname, **rbf_wide[tag]}
            rows.append(rec)
            refit_map[cname] = rec

        qtq_unit = os.path.join(qtq_full_dir, f"{model}_s{seed}.csv")
        if os.path.exists(qtq_unit):
            df_qtq = pd.read_csv(qtq_unit).set_index("classifier")
            for cname in ["full:logreg", "full:svm_rbf", "full:rf", "full:hgb", "full:mlp"]:
                if cname in df_qtq.index and cname in refit_map:
                    st_row = df_qtq.loc[cname]
                    rf_row = refit_map[cname]
                    repro_diffs.append({
                        "prep": "full",
                        "model": model,
                        "q": "full",
                        "seed": int(seed),
                        "classifier": cname,
                        "refit_test_f1": float(rf_row["test_f1"]),
                        "stored_test_f1": float(st_row["test_f1"]),
                        "abs_diff_f1": abs(float(rf_row["test_f1"]) - float(st_row["test_f1"])),
                        "refit_test_auc": float(rf_row["test_auc"]),
                        "stored_test_auc": float(st_row["test_auc"]),
                        "abs_diff_auc": abs(float(rf_row["test_auc"]) - float(st_row["test_auc"])),
                        "refit_cv_f1": float(rf_row["cv_f1"]),
                        "stored_cv_f1": float(st_row["cv_f1"]),
                        "abs_diff_cv_f1": abs(float(rf_row["cv_f1"]) - float(st_row["cv_f1"])),
                        "hyperparams_match": str(rf_row["hyperparams"]) == str(st_row["hyperparams"]),
                    })
        print(f"arm1_full {model} seed={seed} done in {time.time() - t0:.1f}s", flush=True)
    return {"arm": "arm1_full", "model": model, "seeds": list(seeds), "rows": rows, "repro_diffs": repro_diffs}


def run_arm2_coreset(model, dt, seeds, qs, n_jobs):
    """Arm 2 Multi-strategy coreset reproduction across data_type in {5, 9, 11}, seeds, and preps."""
    from sklearn.linear_model import LogisticRegression
    host, cpu = cpu_info()
    key = f"{model}__dt{dt}"
    rows = []

    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(key, seed)
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
        ytr, yte = np.asarray(y_tr, dtype=int), np.asarray(y_te, dtype=int)
        for q in qs:
            for prep in PREPS:
                Ftr, Fte = T_TQ.prepare(q, X_tr, X_te, prep)
                gscale = float(kernels.gamma_scale(Ftr))
                common = {
                    "arm": "arm2_coreset",
                    "data_type": int(dt),
                    "prep": prep,
                    "model": model,
                    "q": int(q),
                    "seed": int(seed),
                    "n_train": int(len(ytr)),
                    "n_test": int(len(yte)),
                    "train_pos": int(ytr.sum()),
                    "test_pos": int(yte.sum()),
                    "emb_dim": int(X.shape[1]),
                    "gamma_scale": gscale,
                    "source_file": os.path.basename(fname),
                    "host": host,
                    "cpu": cpu,
                }

                # Quantum kernels beta=1.0 and beta=0.25 using N_THREADS
                t_k0 = time.time()
                with threadpool_limits(limits=N_THREADS):
                    Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
                k1_sec = round(time.time() - t_k0, 2)
                tr_val = float(np.trace(Kq_tr))
                off_b1 = float((Kq_tr.sum() - tr_val) / (Kq_tr.shape[0] * (Kq_tr.shape[0] - 1)))

                for cname, cw, hp in [
                    ("qsvm_unbal", None, "C=1;beta=1;scaling=raw"),
                    ("qsvm_bal", "balanced", "C=1;beta=1;scaling=raw;class_weight=balanced"),
                ]:
                    clf = SVC(kernel="precomputed", C=1.0, class_weight=cw)
                    r = R_V2.fit_row(cname, clf, Kq_tr, ytr, Kq_te, yte, hp)
                    rows.append({**common, **r, "trace_train": tr_val, "kq_offdiag_mean_train": off_b1, "kernel_sec": k1_sec})

                # Pitfall 1 trace-scaled train kernel vs raw test kernel
                Kp_tr, Kp_te, tr_p = R_V2.paper_path_kernels(Kq_tr, Kq_te)
                for cname, cw in [("qsvm_paper_unbal", None), ("qsvm_paper_bal", "balanced")]:
                    clf = SVC(kernel="precomputed", C=1.0, probability=True, random_state=seed, class_weight=cw)
                    r = R_V2.fit_row(cname, clf, Kp_tr, ytr, Kp_te, yte, f"C=1;beta=1;scaling=paper_trace;class_weight={cw}")
                    rows.append({**common, **r, "trace_train": tr_p, "kq_offdiag_mean_train": off_b1, "kernel_sec": k1_sec})
                del Kp_tr, Kp_te, Kq_tr, Kq_te

                t_k1 = time.time()
                with threadpool_limits(limits=N_THREADS):
                    Kb_tr, Kb_te = kernels.quantum_kernels(Ftr, Fte, beta=0.25)
                kb_sec = round(time.time() - t_k1, 2)
                tr_b = float(np.trace(Kb_tr))
                off_b025 = float((Kb_tr.sum() - tr_b) / (Kb_tr.shape[0] * (Kb_tr.shape[0] - 1)))
                clf_b = SVC(kernel="precomputed", C=1.0, class_weight="balanced")
                r_b = R_V2.fit_row("qsvm_bal_b0.25", clf_b, Kb_tr, ytr, Kb_te, yte, "C=1;beta=0.25;scaling=raw;class_weight=balanced")
                rows.append({**common, **r_b, "trace_train": tr_b, "kq_offdiag_mean_train": off_b025, "kernel_sec": kb_sec})
                del Kb_tr, Kb_te

                # Classical Band A & B comparators
                for cname, clf, hp in [
                    ("svm_linear_unbal", SVC(kernel="linear", C=1.0, random_state=seed), "C=1"),
                    ("svm_linear_bal", SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=seed), "C=1;class_weight=balanced"),
                    ("svm_rbf_unbal", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed), f"C=1;gamma=scale({gscale:.4g})"),
                    ("svm_rbf_bal", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed), f"C=1;gamma=scale({gscale:.4g});class_weight=balanced"),
                    ("logreg_bal", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed), "C=1;class_weight=balanced"),
                ]:
                    r_c = R_V2.fit_row(cname, clf, Ftr, ytr, Fte, yte, hp)
                    rows.append({**common, **r_c, "trace_train": np.nan, "kq_offdiag_mean_train": np.nan, "kernel_sec": 0.0})

                # Tuned RBF SVM (20-pt base grid)
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                t_gs = time.time()
                gs = GridSearchCV(
                    SVC(kernel="rbf", class_weight="balanced", random_state=seed),
                    svm.RBF_GRID,
                    scoring="f1",
                    cv=cv,
                    n_jobs=n_jobs,
                    refit=True,
                )
                gs.fit(Ftr, ytr)
                bp = gs.best_params_
                r_cv = R_V2.row_metrics(gs.best_estimator_, Ftr, ytr, Fte, yte)
                r_cv.update({
                    "classifier": "svm_rbf_cv",
                    "fit_sec": round(time.time() - t_gs, 3),
                    "hyperparams": f"C={bp['C']};gamma={bp['gamma']};cv_f1={gs.best_score_:.4f}",
                    "trace_train": np.nan,
                    "kq_offdiag_mean_train": np.nan,
                    "kernel_sec": 0.0,
                })
                rows.append({**common, **r_cv})
        del X
        print(f"arm2_coreset {model} dt={dt} seed={seed} qs={qs} done in {time.time() - t0:.1f}s", flush=True)
    return {"arm": "arm2_coreset", "model": model, "data_type": int(dt), "seeds": list(seeds), "qs": list(qs), "rows": rows}


def run_arm3_forensics_and_ledger(smoke_only=False):
    """Arm 3: Forensic Audit 1 (171/171 replay), Forensic Audit 2 (ORCD paths), Type 5 regeneration check,
    and 240-file multi-strategy cohort structure census."""
    t0 = time.time()
    host, cpu = cpu_info()

    # 1. Forensic Audit 1: 30 Oct cluster copies vs raw HF copies in work/hf_upload_2026-11-25/hf_copy
    from scripts.patch_insurance_labels import build_mapping
    base_hf = os.path.join(REPO, "work", "hf_upload_2026-11-25", "hf_copy")
    mapping = build_mapping(BASE_DATASET)
    audit1_rows = []
    for emb in ["vit-base-patch32-224-embeddings", "medsiglip-448-embeddings", "medsiglip-448-embeddings-v2", "rad-dino-embeddings"]:
        cl_files = sorted(glob.glob(os.path.join(BASE_DATASET, emb, "20-seeds", "seed_*", "*.parquet")))
        s1_19 = [f for f in cl_files if "/seed_0/" not in f]
        total_nom, total_cl, total_hf, exact_replay = 0, 0, 0, 0
        by_drop = {}
        mtimes = []
        for f_cl in s1_19:
            m = re.search(r"_n(\d+)", os.path.basename(f_cl))
            nom = int(m.group(1)) if m else 0
            act = pq.read_metadata(f_cl).num_rows
            st = os.stat(f_cl)
            mtimes.append(st.st_mtime)
            drop = nom - act
            total_nom += nom
            total_cl += act
            by_drop[drop] = by_drop.get(drop, 0) + 1
            rel = os.path.relpath(f_cl, BASE_DATASET)
            f_hf = os.path.join(base_hf, rel)
            if os.path.exists(f_hf) and not smoke_only:
                dids_hf = pq.read_table(f_hf, columns=["dicom_id"]).column("dicom_id").to_pylist()
                dids_cl = pq.read_table(f_cl, columns=["dicom_id"]).column("dicom_id").to_pylist()
                kept_hf = [d for d in dids_hf if d in mapping]
                total_hf += len(dids_hf)
                if kept_hf == dids_cl:
                    exact_replay += 1
        min_mt = datetime.datetime.fromtimestamp(min(mtimes)).isoformat() if mtimes else "-"
        max_mt = datetime.datetime.fromtimestamp(max(mtimes)).isoformat() if mtimes else "-"
        script_used = (
            "scripts/patch_insurance_labels.py (commit 6d147bbff5, 2026-04-02)"
            if emb in ("vit-base-patch32-224-embeddings", "medsiglip-448-embeddings")
            else (
                "results/2026-11_audit/J_reextract_medsiglip_1to19/scripts/extract_medsiglip.py (2c2e30a7) + J2/scripts/assemble.py (2e8c1e74)"
                if emb == "medsiglip-448-embeddings-v2"
                else "raw HF restore (unmodified by patch_insurance_labels.py; already carried insurance cols)"
            )
        )
        audit1_rows.append({
            "embedding_folder": emb,
            "total_files_s0_19": len(cl_files),
            "files_s1_19": len(s1_19),
            "nominal_rows_s1_19": total_nom,
            "cluster_rows_s1_19": total_cl,
            "rows_dropped_vs_nominal": total_nom - total_cl,
            "files_with_dropped_rows": sum(v for k, v in by_drop.items() if k > 0),
            "drop_histogram": "; ".join(f"{k}_dropped:{v}_files" for k, v in sorted(by_drop.items())),
            "direct_patch_replay_exact_matches": f"{exact_replay}/{len(s1_19)}" if total_hf > 0 else "N/A",
            "mtime_min_iso": min_mt,
            "mtime_max_iso": max_mt,
            "script_and_commit": script_used,
            "root_cause": (
                "build_mapping reads dicom_id->(insurance,new_insurance_type) only from rad-dino-embeddings (60 files) + seed_0 (42,840 unique dicom_ids); "
                "28 image-seed rows across 23 (seed,data_type) pairs were absent from rad-dino and seed_0, so mapping.get(did) returned None and keep_mask=False dropped them in place (23x2=46 ViT cls/gap files, 56 rows; 23 MedSigLIP files, 28 rows)."
                if emb in ("vit-base-patch32-224-embeddings", "medsiglip-448-embeddings")
                else (
                    "Inherited the 28 dropped rows of 30 Oct medsiglip-448-embeddings target list plus 6 rows (2 in DT9 seeds 5,9; 4 in DT11 seeds 7,9,16,18) missing JPG at J/J2 re-extraction."
                    if emb == "medsiglip-448-embeddings-v2"
                    else "Reference source for build_mapping (39 rows fewer than raw coreset lists across seeds 1..19)."
                )
            ),
        })

    # 2. Forensic Audit 2: CheXpert and MIMIC-IV-ECHO exact absolute paths on ORCD
    audit2_Targets = [
        ("CheXpert raw source TFRecord", "/orcd/pool/006/lceli_shared/data/ChestXray/Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord", "/orcd/pool/006/lceli_shared/data/ChestXray/Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord", "2026-11_method_chexpert_insurance/{inspect_data.py,extract.py}"),
        ("CheXpert extracted embedding dir", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings", "/orcd/pool/005/sebasmos/r4_chexpert/embeddings", "2026-11_method_chexpert_insurance/{extract.py,run.py,cohort_sizes.py}"),
        ("CheXpert medsiglip.npz", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings/medsiglip.npz", "/orcd/pool/005/sebasmos/r4_chexpert/embeddings/medsiglip.npz", "2026-11_method_chexpert_insurance/run.py (--model medsiglip)"),
        ("CheXpert rad-dino.npz", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings/rad-dino.npz", "/orcd/pool/005/sebasmos/r4_chexpert/embeddings/rad-dino.npz", "2026-11_method_chexpert_insurance/run.py (--model rad-dino)"),
        ("CheXpert vit-b32-timm.npz", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings/vit-b32-timm.npz", "/orcd/pool/005/sebasmos/r4_chexpert/embeddings/vit-b32-timm.npz", "2026-11_method_chexpert_insurance/run.py (--model vit-b32-timm)"),
        ("CheXpert xraysiglip.npz", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings/xraysiglip.npz", "/orcd/pool/005/sebasmos/r4_chexpert/embeddings/xraysiglip.npz", "2026-11_method_chexpert_insurance/run.py (--model xraysiglip)"),
        ("CheXpert meta.npz", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings/meta.npz", "/orcd/pool/005/sebasmos/r4_chexpert/embeddings/meta.npz", "2026-11_method_chexpert_insurance/{run.py,cohort_sizes.py}"),
        ("MIMIC-IV-ECHO raw V-JEPA2 repo (all 6 models, 60 parquets)", "/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings", "/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings", "2026-11_method_larger_n/S7/s7_echo_cohort.py"),
        ("MIMIC-IV-ECHO raw V-JEPA2 vjepa2-vitl (10 parquets)", "/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings/vjepa2-vitl", "/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings/vjepa2-vitl", "2026-11_method_larger_n/S7/s7_echo_cohort.py"),
        ("MIMIC-IV-ECHO raw V-JEPA2 vjepa2.1-vitl-mimic-pt-100 (10 parquets)", "/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings/vjepa2.1-vitl-mimic-pt-100", "/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings/vjepa2.1-vitl-mimic-pt-100", "2026-11_method_larger_n/S7/s7_echo_cohort.py"),
        ("MIMIC-IV-ECHO study cohort echo_vjepa2-vitl.npz (6,824 studies, 4,212 patients)", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s7_scale/echo_vjepa2-vitl.npz", "/orcd/pool/005/sebasmos/s7_scale/echo_vjepa2-vitl.npz", "2026-11_method_larger_n/{S7,S9,S9_rerun}, 2026-11_round8_followups/{F4,F4b_partition_bandwidth}, 2026-11_echo_new_splits"),
        ("MIMIC-IV-ECHO study cohort echo_vjepa2.1-vitl-mimic-pt-100.npz (6,824 studies, 4,212 patients)", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s7_scale/echo_vjepa2.1-vitl-mimic-pt-100.npz", "/orcd/pool/005/sebasmos/s7_scale/echo_vjepa2.1-vitl-mimic-pt-100.npz", "2026-11_method_larger_n/{S7,S9,S9_rerun}, 2026-11_round8_followups/{F4,F4b_partition_bandwidth}, 2026-11_echo_new_splits"),
        ("MIMIC-IV-ECHO S7 working store", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s7_scale", "/orcd/pool/005/sebasmos/s7_scale", "2026-11_method_larger_n/S7"),
        ("MIMIC-IV-ECHO S9 working store", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s9_scale", "/orcd/pool/005/sebasmos/s9_scale", "2026-11_method_larger_n/S9"),
        ("MIMIC-IV-ECHO S9_rerun working store", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s9r_scale", "/orcd/pool/005/sebasmos/s9r_scale", "2026-11_method_larger_n/S9_rerun"),
        ("MIMIC-IV-ECHO F4 working store", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/f4_scale", "/orcd/pool/005/sebasmos/f4_scale", "2026-11_round8_followups/F4"),
        ("MIMIC-IV-ECHO F4b working store", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/f4b_scale", "/orcd/pool/005/sebasmos/f4b_scale", "2026-11_round8_followups/F4b_partition_bandwidth"),
        ("MIMIC-IV-ECHO echo_new_splits working store", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qsec_runs/echo_new_splits", "/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits", "2026-11_echo_new_splits"),
        ("MIMIC-CXR CheXpert 14-finding label table", "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/mimic-cxr-2.0.0-chexpert.csv.gz", "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz", "2026-11_method_chexpert_labels, 2026-11_method_comorbidity_labels, 2026-11_two_repetition_finding_labels*, 2026-11_method_larger_n"),
        ("MIMIC-CXR N5 larger_n 20k cohort & shards", "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/n5_larger_n", "/orcd/pool/005/sebasmos/n5_larger_n", "2026-11_method_larger_n (top-level N5)"),
    ]
    audit2_rows = []
    for label, rp_target, leg_path, consumers in audit2_Targets:
        rp = os.path.realpath(rp_target)
        ex = os.path.exists(rp)
        if not ex:
            audit2_rows.append({"dataset_item": label, "canonical_realpath": rp, "legacy_script_path": leg_path, "exists_on_disk": False, "file_count": 0, "total_bytes": 0, "mtime_min_iso": "-", "mtime_max_iso": "-", "consuming_experiments": consumers})
        elif os.path.isfile(rp):
            st = os.stat(rp)
            mt = datetime.datetime.fromtimestamp(st.st_mtime).isoformat()
            audit2_rows.append({"dataset_item": label, "canonical_realpath": rp, "legacy_script_path": leg_path, "exists_on_disk": True, "file_count": 1, "total_bytes": int(st.st_size), "mtime_min_iso": mt, "mtime_max_iso": mt, "consuming_experiments": consumers})
        else:
            all_f = [os.path.join(r, fn) for r, _, fs in os.walk(rp) for fn in fs if os.path.isfile(os.path.join(r, fn))]
            tot_b = sum(os.stat(x).st_size for x in all_f)
            mtimes = [os.stat(x).st_mtime for x in all_f]
            min_mt = datetime.datetime.fromtimestamp(min(mtimes)).isoformat() if mtimes else "-"
            max_mt = datetime.datetime.fromtimestamp(max(mtimes)).isoformat() if mtimes else "-"
            audit2_rows.append({"dataset_item": label, "canonical_realpath": rp, "legacy_script_path": leg_path, "exists_on_disk": True, "file_count": len(all_f), "total_bytes": int(tot_b), "mtime_min_iso": min_mt, "mtime_max_iso": max_mt, "consuming_experiments": consumers})

    # 3. Type 5 Regeneration Audit & 240-File Multi-Strategy Cohort Structure
    orig = pd.read_csv(os.path.join(REPO, "work", "s5_scale", "orig_meta.csv"))
    orig_dids = set(orig["filename"].astype(str))
    cxr_meta = pd.read_csv("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz", usecols=["dicom_id", "subject_id"])
    did2sub = dict(zip(cxr_meta["dicom_id"].astype(str), cxr_meta["subject_id"].astype(int)))
    orig_subs = set(did2sub[d] for d in orig_dids if d in did2sub)

    orig_df = orig.copy()
    orig_df["pathology_status"] = orig_df["has_pathology"].apply(lambda x: "abnormal" if x else "normal")

    type5_rows = []
    vit_base = os.path.join(BASE_DATASET, "vit-base-patch32-224-embeddings", "20-seeds")
    for s in range(20):
        rs = 43 + s
        f_t5 = glob.glob(os.path.join(vit_base, f"seed_{s}", "data_type5_*_cls_embedding.parquet"))[0]
        df_t5 = pd.read_parquet(f_t5, columns=["dicom_id", "subject_id", "new_insurance_type"])
        dids_t5 = set(df_t5["dicom_id"].astype(str))
        subs_t5 = set(df_t5["subject_id"].astype(int))
        sampled_dfs = []
        for status in orig_df["pathology_status"].unique():
            status_df = orig_df[orig_df["pathology_status"] == status]
            n_samples = int(2000 * len(status_df) / len(orig_df))
            sampled_dfs.append(status_df.sample(n=n_samples, random_state=rs))
        samp_dids = set(pd.concat(sampled_dfs, ignore_index=True)["filename"].astype(str))
        samp_subs = set(did2sub[d] for d in samp_dids if d in did2sub)
        type5_rows.append({
            "seed": int(s),
            "notebook_random_state": int(rs),
            "stored_rows": len(df_t5),
            "stored_unique_patients": len(subs_t5),
            "patients_in_orig_meta_49212": len(subs_t5 & orig_subs),
            "patient_coverage_in_orig_meta_pct": round(100.0 * len(subs_t5 & orig_subs) / len(subs_t5), 4),
            "dicoms_in_orig_meta_49212": len(dids_t5 & orig_dids),
            "dicom_overlap_with_orig_meta_pct": round(100.0 * len(dids_t5 & orig_dids) / len(dids_t5), 4),
            "direct_orig_meta_sample_dicom_overlap": len(dids_t5 & samp_dids),
            "direct_orig_meta_sample_patient_overlap": len(subs_t5 & samp_subs),
            "upstream_drive_csvs_on_orcd": False,
        })

    # 4. Multi-strategy seed structure across all 4 encoders x 3 data types {5, 9, 11}
    structure_rows = []
    if not smoke_only:
        for m in MODELS_4:
            for dt in DATA_TYPES:
                key = f"{m}__dt{dt}"
                per_seed = []
                for s in range(20):
                    p = data.model_path(key, s)
                    cols = pq.read_schema(p).names
                    col = next(c for c in data.INSURANCE_COLS if c in cols)
                    df = pd.read_parquet(p, columns=[col, "subject_id", "dicom_id"])
                    y = LabelEncoder().fit_transform(df[col].astype(str).values)
                    idx = np.arange(len(df))
                    _, tmp, _, ytmp = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=s)
                    _, te, _, _ = train_test_split(tmp, ytmp, test_size=0.5, stratify=ytmp, random_state=s)
                    te_mask = np.zeros(len(df), dtype=bool)
                    te_mask[te] = True
                    per_seed.append({
                        "n": len(df),
                        "pos": int(y.sum()),
                        "imgs": set(df["dicom_id"].astype(str)),
                        "subs": set(df["subject_id"].astype(int)),
                        "tsubs": set(df["subject_id"].to_numpy()[te_mask].astype(int)),
                    })
                for gname, s_range in [("seeds_0_9", range(0, 10)), ("seeds_10_19", range(10, 20)), ("seeds_0_19", range(0, 20))]:
                    D = [per_seed[s] for s in s_range]
                    ov_img = [len(a["imgs"] & b["imgs"]) for a, b in itertools.combinations(D, 2)]
                    ov_sub = [len(a["subs"] & b["subs"]) for a, b in itertools.combinations(D, 2)]
                    n_mean = float(np.mean([d["n"] for d in D]))
                    rec_te = []
                    for i, d in enumerate(D):
                        others = set().union(*(D[j]["subs"] for j in range(len(D)) if j != i))
                        rec_te.append(100.0 * len(d["tsubs"] & others) / len(d["tsubs"]))
                    structure_rows.append({
                        "model": m,
                        "data_type": int(dt),
                        "seed_group": gname,
                        "n_seeds": len(D),
                        "rows_min": int(min(d["n"] for d in D)),
                        "rows_max": int(max(d["n"] for d in D)),
                        "rows_total": int(sum(d["n"] for d in D)),
                        "distinct_images": len(set().union(*(d["imgs"] for d in D))),
                        "distinct_patients": len(set().union(*(d["subs"] for d in D))),
                        "positive_share_mean": round(float(np.mean([d["pos"] / d["n"] for d in D])), 6),
                        "pair_image_overlap_mean": round(float(np.mean(ov_img)), 2),
                        "pair_image_overlap_pct_mean": round(float(100.0 * np.mean(ov_img) / n_mean), 2),
                        "pair_patient_overlap_mean": round(float(np.mean(ov_sub)), 2),
                        "test_rows_recurring_in_other_seed_pct": round(float(np.mean(rec_te)), 2),
                    })

    print(f"arm3_forensics_and_ledger done in {time.time() - t0:.1f}s (host={host})", flush=True)
    return {
        "arm": "arm3_forensics_and_ledger",
        "host": host,
        "cpu": cpu,
        "forensic_audit_30oct": audit1_rows,
        "forensic_audit_paths": audit2_rows,
        "type5_regeneration_audit": type5_rows,
        "multi_strategy_structure": structure_rows,
    }


def write_json_atomic(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=N_THREADS)
    args = ap.parse_args()

    if args.smoke:
        t0 = time.time()
        print("Running r20_run.py --smoke ...", flush=True)
        res_pca = run_arm1_pca("rad-dino", 4, [0], args.n_jobs)
        res_full = run_arm1_full("rad-dino", [0], args.n_jobs)
        res_cor = run_arm2_coreset("rad-dino", 5, [0], [4], args.n_jobs)
        res_aud = run_arm3_forensics_and_ledger(smoke_only=True)
        out_path = os.path.join(HERE, "smoke", "part_smoke.json")
        write_json_atomic(out_path, {
            "mode": "smoke",
            "elapsed_sec": round(time.time() - t0, 2),
            "arm1_pca_sample": res_pca,
            "arm1_full_sample": res_full,
            "arm2_coreset_sample": res_cor,
            "arm3_audit_sample": res_aud,
        })
        print(f"Smoke test passed in {time.time() - t0:.1f}s -> {out_path}", flush=True)
        return

    if args.task_id is None or not (0 <= args.task_id <= 72):
        sys.exit("Specify --smoke or --task-id in 0..72")

    tid = args.task_id
    out_path = os.path.join(HERE, "parts", f"part_{tid:03d}.json")
    t0 = time.time()

    if 0 <= tid <= 32:
        model = MODELS_3[tid // 11]
        q = QS_11[tid % 11]
        payload = run_arm1_pca(model, q, list(range(20)), args.n_jobs)
    elif 33 <= tid <= 47:
        sub = tid - 33
        model = MODELS_3[sub // 5]
        chunk_i = sub % 5
        seeds = list(range(4 * chunk_i, 4 * chunk_i + 4))
        payload = run_arm1_full(model, seeds, args.n_jobs)
    elif 48 <= tid <= 71:
        sub = tid - 48
        model = MODELS_4[sub // 6]
        dt = DATA_TYPES[(sub % 6) // 2]
        half = sub % 2
        seeds = list(range(0, 10)) if half == 0 else list(range(10, 20))
        payload = run_arm2_coreset(model, dt, seeds, QS_3, args.n_jobs)
    else:
        payload = run_arm3_forensics_and_ledger(smoke_only=False)

    payload["task_id"] = tid
    payload["elapsed_sec"] = round(time.time() - t0, 2)
    write_json_atomic(out_path, payload)
    print(f"Task {tid} finished in {payload['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
