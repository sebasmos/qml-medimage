#!/usr/bin/env python3
"""
classical_baselines_multiseed.py -- Fair classical baselines for the QSVM Tier-1 grid.

Features are built with the *same* pipeline the QSVM runs use for their test
metrics (scripts/qsvm_cuda_embeddings_insurance.py -> run_qsvm_splits):

    80/10/10 stratified split (train_test_split, random_state=seed)   [identical]
    qve.process.data_prepare_cv(q, X_train, X_test)                    [identical]
        = StandardScaler(fit train) -> PCA(q, fit train) -> MinMaxScaler[-1,1]
          (fit on train+test, fix_leakage=False, the repo default)
    labels: LabelEncoder on new_insurance_type -> {Medicaid_Medicare: 0, Private: 1}
            positive class = 1 = Private (minority), f1_score default pos_label=1

The QSVM test model is trained on the train split only (val is used solely to
pick C, and the 10-seed runs use a single C=1.0), so the val split is unused here
except to reproduce the exact same test indices.

Baselines per (model, q, seed):
    svm_linear_bal   SVC(linear, C=1, class_weight=balanced)
    logreg_bal       LogisticRegression(C=1, class_weight=balanced)
    svm_rbf_cv       SVC(rbf, class_weight=balanced), C x gamma grid chosen by
                     5-fold StratifiedKFold CV (scoring=f1) on the TRAIN split only
    hgb_bal          HistGradientBoostingClassifier(defaults, class_weight=balanced)
Per (model, seed), q-independent ceiling:
    svm_linear_full  SVC(linear, C=1, class_weight=balanced) on the full embedding
                     after StandardScaler (no PCA, no MinMax)

Usage (one SLURM array task = one model x one seed):
    python scripts/classical_baselines_multiseed.py --model medsiglip-448 --seed 3 \
        --qubits 2,3,4,5,6,8,9,10,11,12,16 --output_dir results/2026-11_baselines/parts
"""
import argparse
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from qve.process import data_prepare_cv  # noqa: E402  (the repo's own preprocessing)

BASE = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"

# Same DATA_DIR / DATA_FILTER pairs as slurm/multiseed_{medsig,raddino,vit}_dt9.sh
MODELS = {
    "medsiglip-448":   (f"{BASE}/medsiglip-448-embeddings/20-seeds",         "data_type9"),
    "rad-dino":        (f"{BASE}/rad-dino-embeddings/20-seeds",              "data_type9"),
    "vit-patch32-cls": (f"{BASE}/vit-base-patch32-224-embeddings/20-seeds",  "data_type9+cls_embedding"),
    "vit-patch32-gap": (f"{BASE}/vit-base-patch32-224-embeddings/20-seeds",  "data_type9+gap_embedding"),
    "vit-patch16-cls": (f"{BASE}/vit-base-patch16-224-embeddings/20-seeds",  "data_type9+cls_embedding"),
}

RBF_GRID = {"C": [0.01, 0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}


# --------------------------------------------------------------------------
# Data loading (mirrors list_input_files / load_data / process_embeddings /
# get_insurance_column in scripts/qsvm_cuda_embeddings_insurance.py, which
# cannot be imported on CPU nodes because it pulls in cuQuantum + mpi4py).
# --------------------------------------------------------------------------
def find_input_file(seed_dir: str, data_filter: str) -> str:
    parts = data_filter.split("+")
    files = sorted(
        os.path.join(seed_dir, fn) for fn in os.listdir(seed_dir)
        if (fn.endswith(".parquet") or fn.endswith(".pkl")) and all(p in fn for p in parts)
    )
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one file in {seed_dir} matching {data_filter}, got {len(files)}")
    return files[0]


def load_xy(path: str):
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_pickle(path)
    if "embedding" not in df.columns:
        raise ValueError("Column 'embedding' not found")
    col = next(c for c in ["new_insurance_type", "insurance", "insurance_type"] if c in df.columns)
    df = df[[col, "embedding"]].dropna(subset=[col, "embedding"]).copy()
    le = LabelEncoder()
    y = le.fit_transform(df[col].astype(str).values)
    classes = le.classes_.tolist()
    if len(classes) != 2:
        raise ValueError(f"Binary expected, found {classes}")
    X = np.stack([np.asarray(e, dtype=np.float32) for e in df["embedding"].values]).reshape(len(df), -1)
    return X, y, classes


def split_like_qsvm(X, y, seed):
    indices = np.arange(len(X))
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, indices, test_size=0.2, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.5, stratify=y_temp, random_state=seed)
    return X_train, y_train, X_val, y_val, X_test, y_test


def metrics(y_true, y_pred, score):
    return {
        "test_accuracy":  float(accuracy_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "test_f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "test_auc":       float(roc_auc_score(y_true, score)),
        "n_pred_pos":     int(np.sum(y_pred == 1)),
    }


def fit_eval(name, clf, Xtr, ytr, Xte, yte, hp=None):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    fit_s = time.time() - t0
    y_pred = clf.predict(Xte)
    if hasattr(clf, "decision_function"):
        score = clf.decision_function(Xte)
    else:
        score = clf.predict_proba(Xte)[:, 1]
    row = {"method": name, **metrics(yte, y_pred, score), "fit_sec": round(fit_s, 3)}
    row["hyperparams"] = "" if hp is None else ";".join(f"{k}={v}" for k, v in hp.items())
    return row


def run_one_q(q, X_train, y_train, X_test, y_test, seed, n_jobs):
    # Identical to the QSVM test-path features (data_train_full, data_test)
    Ftr, Fte = data_prepare_cv(q, X_train, X_test, fix_leakage=False, pi_angles=False)
    rows = []

    rows.append(fit_eval("svm_linear_bal",
                         SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=seed),
                         Ftr, y_train, Fte, y_test, {"C": 1.0, "class_weight": "balanced"}))

    rows.append(fit_eval("logreg_bal",
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
                         Ftr, y_train, Fte, y_test, {"C": 1.0, "class_weight": "balanced"}))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=seed),
                      RBF_GRID, scoring="f1", cv=cv, n_jobs=n_jobs, refit=True)
    t0 = time.time()
    gs.fit(Ftr, y_train)  # train split only; test never seen
    best = gs.best_estimator_
    y_pred = best.predict(Fte)
    row = {"method": "svm_rbf_cv", **metrics(y_test, y_pred, best.decision_function(Fte)),
           "fit_sec": round(time.time() - t0, 3),
           "hyperparams": f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']};"
                          f"cv_f1={gs.best_score_:.4f};class_weight=balanced"}
    rows.append(row)

    rows.append(fit_eval("hgb_bal",
                         HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
                         Ftr, y_train, Fte, y_test, {"class_weight": "balanced", "defaults": True}))

    for r in rows:
        r["n_params"] = q
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--qubits", default="2,3,4,5,6,8,9,10,11,12,16")
    ap.add_argument("--output_dir", default="results/2026-11_baselines/parts")
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    base_dir, data_filter = MODELS[args.model]
    path = find_input_file(os.path.join(base_dir, f"seed_{args.seed}"), data_filter)
    X, y, classes = load_xy(path)
    X_train, y_train, X_val, y_val, X_test, y_test = split_like_qsvm(X, y, args.seed)
    print(f"[{args.model} seed {args.seed}] file={os.path.basename(path)} X={X.shape} "
          f"classes={classes} train/val/test={len(y_train)}/{len(y_val)}/{len(y_test)} "
          f"test_pos={int(y_test.sum())}", flush=True)

    rows = []
    for q in [int(v) for v in args.qubits.split(",")]:
        t0 = time.time()
        rows += run_one_q(q, X_train, y_train, X_test, y_test, args.seed, args.n_jobs)
        print(f"  q={q:2d} done in {time.time()-t0:6.1f}s  " +
              "  ".join(f"{r['method']}={r['test_f1']:.3f}" for r in rows[-4:]), flush=True)

    # Ceiling: full embedding, StandardScaler only, linear SVM C=1 balanced
    sc = StandardScaler().fit(X_train)
    row = fit_eval("svm_linear_full",
                   SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=args.seed),
                   sc.transform(X_train), y_train, sc.transform(X_test), y_test,
                   {"C": 1.0, "class_weight": "balanced", "features": "full_std"})
    row["n_params"] = X.shape[1]
    rows.append(row)
    print(f"  full-dim ceiling f1={row['test_f1']:.3f} acc={row['test_accuracy']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.insert(0, "seed", args.seed)
    out.insert(0, "model", args.model)
    out["positive_class"] = classes[1]
    out["n_train"], out["n_test"], out["emb_dim"] = len(y_train), len(y_test), X.shape[1]
    out["source_file"] = os.path.basename(path)
    os.makedirs(args.output_dir, exist_ok=True)
    dest = os.path.join(args.output_dir, f"{args.model}_seed{args.seed}.csv")
    out.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(out)} rows)")


if __name__ == "__main__":
    main()
