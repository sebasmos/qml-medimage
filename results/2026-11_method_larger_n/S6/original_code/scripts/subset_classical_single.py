#!/usr/bin/env python3
"""
Subset-based classical classification from per-subject H5 embeddings + labels from CSV
====================================================================================

Inputs:
- data_folder: contains multiple .txt files; each .txt lists subject IDs (one per line)
- embedding_h5_folder: contains per-subject .h5 files named "<subjid>.h5"
- labels_csv: CSV with columns including: filename, gender, insurance, has_pathology, ...
  Example row:
    02aa...4014,F,Medicaid_Medicare,False

For EACH txt file (subset):
- Loads embeddings for IDs listed
- Joins labels from labels_csv using filename (matched to subjid)
- Uses --target_col to pick the target label column
- Performs a single 80/10/10 train/val/test split (single seed)
- Trains one or more classifiers (via a Factory)
- Optionally applies PCA (fit on train only)
- Saves metrics, ROC curves, confusion matrices, timing, and split CSVs

Example:
python scripts/subset_classical_single.py \
  --data_folder /path/to/coreset_data \
  --embedding_h5_folder /path/to/embedding_h5 \
  --labels_csv /path/to/labels.csv \
  --target_col has_pathology \
  --output_dir Results/subsets_run1 \
  --classifiers svm,logreg,rf \
  --svm_kernels linear,rbf \
  --pca_components 16 \
  --seed 42
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm

import h5py

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier


# -----------------------------
# IO helpers
# -----------------------------

def read_id_list(txt_path: str) -> List[str]:
    ids = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            ids.append(s)
    # de-duplicate while preserving order
    seen = set()
    uniq = []
    for x in ids:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq


def _first_dataset_name(h5f: h5py.File) -> Optional[str]:
    def _walk(g, prefix=""):
        for k in g.keys():
            obj = g[k]
            name = f"{prefix}{k}"
            if isinstance(obj, h5py.Dataset):
                return name
            if isinstance(obj, h5py.Group):
                found = _walk(obj, prefix=f"{name}/")
                if found:
                    return found
        return None
    return _walk(h5f)


def load_embedding_from_h5(h5_path: str, embedding_key: Optional[str]) -> Tuple[np.ndarray, str]:
    """
    Returns: (embedding_vector, used_embedding_key)
    """
    common_emb = ["embedding", "emb", "features", "x", "X"]
    with h5py.File(h5_path, "r") as f:
        used_emb_key = None
        if embedding_key and embedding_key in f:
            used_emb_key = embedding_key
        else:
            for k in common_emb:
                if k in f:
                    used_emb_key = k
                    break
            if used_emb_key is None:
                used_emb_key = _first_dataset_name(f)
        if used_emb_key is None:
            raise KeyError(f"No embedding dataset found in {h5_path}")
        emb = np.array(f[used_emb_key], dtype=np.float32).reshape(-1)
        return emb, used_emb_key


def drop_non_serializable_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = []
    for c in df.columns:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        v = s.iloc[0]
        if isinstance(v, (np.ndarray, list, dict, tuple, set)):
            cols_to_drop.append(c)
    return df.drop(columns=cols_to_drop, errors="ignore")


def normalize_target_series(s: pd.Series) -> pd.Series:
    """
    Normalize common boolean encodings.
    Keeps strings for categorical targets.
    """
    if s.dtype == bool:
        return s.astype(str)  # LabelEncoder expects strings fine

    # handle typical True/False strings / 0/1 / yes/no
    ss = s.astype(str).str.strip()
    lower = ss.str.lower()
    mapping = {
        "true": "True", "false": "False",
        "1": "True", "0": "False",
        "yes": "True", "no": "False",
        "y": "True", "n": "False",
        "t": "True", "f": "False",
    }
    normalized = lower.map(mapping)
    # if many values map, use mapped where available else original string
    return normalized.fillna(ss)


# -----------------------------
# Plotting
# -----------------------------

def plot_roc_curves(fpr_tpr_auc: Dict[str, Tuple[np.ndarray, np.ndarray, float]], out_path: str, title: str):
    plt.figure(figsize=(10, 8))
    for k, (fpr, tpr, aucv) in fpr_tpr_auc.items():
        plt.plot(fpr, tpr, label=f"{k} (AUC={aucv:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], out_path: str, title: str):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            plt.text(j, i, str(v), ha="center", va="center",
                     color="white" if v > thresh else "black")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# -----------------------------
# Classifier Factory
# -----------------------------

@dataclass
class ClassifierSpec:
    name: str
    variant: Optional[str]

    def display_name(self) -> str:
        return f"{self.name}_{self.variant}" if self.variant else self.name


class ClassifierFactory:
    @staticmethod
    def make(spec: ClassifierSpec, seed: int):
        name = spec.name.lower()

        if name == "svm":
            kernel = (spec.variant or "rbf").lower()
            return SVC(kernel=kernel, probability=True, random_state=seed)

        if name in ("logreg", "logistic", "logistic_regression"):
            return LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=seed
            )

        if name in ("rf", "random_forest"):
            return RandomForestClassifier(
                n_estimators=500,
                random_state=seed,
                n_jobs=-1,
            )

        if name in ("xgb", "gboost", "gradient_boosting"):
            return GradientBoostingClassifier(random_state=seed)

        if name in ("knn", "k_neighbors"):
            return KNeighborsClassifier(n_neighbors=15)

        if name in ("mlp", "nn", "neural_net", "neural_network"):
            return MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size="auto",
                learning_rate="adaptive",
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=seed,
            )

        raise ValueError(
            f"Unknown classifier '{spec.name}'. "
            f"Supported: svm, logreg, rf, gb, knn, mlp."
        )


def get_score_vector(clf, X: np.ndarray) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.reshape(-1)
    if hasattr(clf, "decision_function"):
        s = clf.decision_function(X)
        return np.array(s).reshape(-1)
    return clf.predict(X).astype(np.float32).reshape(-1)


# -----------------------------
# Training / evaluation / saving
# -----------------------------

def compute_metrics_binary(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, split_name: str) -> Dict[str, float]:
    return {
        f"{split_name}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{split_name}_f1": float(f1_score(y_true, y_pred)),
        f"{split_name}_recall": float(recall_score(y_true, y_pred)),
        f"{split_name}_precision": float(precision_score(y_true, y_pred)),
        f"{split_name}_auc": float(roc_auc_score(y_true, y_score)),
    }


def train_eval_on_splits(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    clf_spec: ClassifierSpec,
    seed: int,
    use_pca: bool,
    pca_components: int,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    if use_pca and pca_components and pca_components > 0:
        pca = PCA(n_components=pca_components, random_state=seed)
        X_train = pca.fit_transform(X_train)
        X_val = pca.transform(X_val)
        X_test = pca.transform(X_test)

    clf = ClassifierFactory.make(clf_spec, seed=seed)

    t0 = time.time()
    clf.fit(X_train, y_train)
    t1 = time.time()
    train_time = t1 - t0

    def infer(Xs):
        ti0 = time.time()
        yp = clf.predict(Xs)
        yscores = get_score_vector(clf, Xs)
        ti1 = time.time()
        return yp, yscores, (ti1 - ti0)

    y_train_pred, y_train_score, infer_train = infer(X_train)
    y_val_pred, y_val_score, infer_val = infer(X_val)
    y_test_pred, y_test_score, infer_test = infer(X_test)

    metrics = {"model": clf_spec.display_name()}
    metrics.update(compute_metrics_binary(y_train, y_train_pred, y_train_score, "train"))
    metrics.update(compute_metrics_binary(y_val, y_val_pred, y_val_score, "val"))
    metrics.update(compute_metrics_binary(y_test, y_test_pred, y_test_score, "test"))
    metrics["train_time_sec"] = float(train_time)
    metrics["infer_train_time_sec"] = float(infer_train)
    metrics["infer_val_time_sec"] = float(infer_val)
    metrics["infer_test_time_sec"] = float(infer_test)

    results = {
        "train": {"y_true": y_train, "y_pred": y_train_pred, "y_score": y_train_score},
        "val": {"y_true": y_val, "y_pred": y_val_pred, "y_score": y_val_score},
        "test": {"y_true": y_test, "y_pred": y_test_pred, "y_score": y_test_score},
    }

    return pd.DataFrame([metrics]), results


def save_outputs(
    out_dir: str,
    metrics_df: pd.DataFrame,
    results: Dict[str, Dict[str, np.ndarray]],
    class_names: List[str],
    title_prefix: str,
):
    os.makedirs(out_dir, exist_ok=True)

    metrics_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    timing_cols = ["model", "train_time_sec", "infer_train_time_sec", "infer_val_time_sec", "infer_test_time_sec"]
    metrics_df[timing_cols].to_csv(os.path.join(out_dir, "timing_summary.csv"), index=False)

    for split in ["val", "test"]:
        y_true = results[split]["y_true"]
        y_score = results[split]["y_score"]
        fpr, tpr, _ = roc_curve(y_true, y_score)
        aucv = roc_auc_score(y_true, y_score)
        plot_roc_curves(
            {metrics_df.loc[0, "model"]: (fpr, tpr, float(aucv))},
            os.path.join(out_dir, f"roc_curves_{split}.png"),
            f"{title_prefix} - ROC Curves ({split.upper()})",
        )

    for split in ["train", "val", "test"]:
        y_true = results[split]["y_true"]
        y_pred = results[split]["y_pred"]
        cm = confusion_matrix(y_true, y_pred)

        plot_confusion_matrix(cm, class_names, os.path.join(out_dir, f"confusion_matrix_{split}.png"),
                              f"{title_prefix} - {split.upper()}")
        pd.DataFrame(
            cm,
            index=[f"true_{c}" for c in class_names],
            columns=[f"pred_{c}" for c in class_names],
        ).to_csv(os.path.join(out_dir, f"confusion_matrix_{split}.csv"))

    # Save per-sample predictions for fairness analysis
    for split in ["test"]:
        pd.DataFrame({
            "y_true": results[split]["y_true"].astype(int),
            "y_pred": results[split]["y_pred"].astype(int),
            "y_score": results[split]["y_score"],
        }).to_csv(os.path.join(out_dir, f"predictions_{split}.csv"), index=False)


def save_split_csvs(
    out_dir: str,
    df_meta: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
):
    os.makedirs(out_dir, exist_ok=True)

    df_out = drop_non_serializable_columns(df_meta.copy()).reset_index(drop=True)
    df_out["target_raw"] = df_meta["target_raw"].astype(str).values
    df_out["target_encoded"] = y.astype(int)
    df_out["seed"] = int(seed)

    train_df = df_out.iloc[train_idx].copy()
    val_df = df_out.iloc[val_idx].copy()
    test_df = df_out.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    train_df.to_csv(os.path.join(out_dir, "train_data.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "val_data.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "test_data.csv"), index=False)

    pd.DataFrame({
        "train_idx": pd.Series(train_idx, dtype="Int64"),
        "val_idx": pd.Series(val_idx, dtype="Int64"),
        "test_idx": pd.Series(test_idx, dtype="Int64"),
    }).to_csv(os.path.join(out_dir, "split_indices.csv"), index=False)


# -----------------------------
# Main
# -----------------------------

def parse_csv_list(s: str) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Subset-based classical classification from H5 embeddings + labels CSV (80/10/10 split, single seed)")

    parser.add_argument("--data_folder", type=str, required=True,
                        help="Folder containing subset .txt files (each lists subject IDs)")
    parser.add_argument("--embedding_h5_folder", type=str, required=True,
                        help="Folder containing per-subject H5 files named '<id>.h5'")
    parser.add_argument("--labels_csv", type=str, required=True,
                        help="CSV containing labels with a 'filename' column and target columns")
    parser.add_argument("--target_col", type=str, required=True,
                        help="Which column in labels_csv to use as the target label (e.g., has_pathology, insurance, gender)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")

    parser.add_argument("--classifiers", type=str, default="svm",
                        help="Comma-separated list of classifiers: svm,logreg,rf,gb,knn")
    parser.add_argument("--svm_kernels", type=str, default="linear,rbf,sigmoid,poly",
                        help="Comma-separated SVM kernels (used only when 'svm' is selected)")

    parser.add_argument("--pca_components", type=int, default=16, help="Number of PCA components (0 disables PCA)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")

    parser.add_argument("--embedding_key", type=str, default=None,
                        help="Optional H5 dataset key for embedding (e.g., 'embedding'). If omitted, auto-detected.")

    args = parser.parse_args()

    if not os.path.isdir(args.data_folder):
        raise FileNotFoundError(f"data_folder not found: {args.data_folder}")
    if not os.path.isdir(args.embedding_h5_folder):
        raise FileNotFoundError(f"embedding_h5_folder not found: {args.embedding_h5_folder}")
    if not os.path.isfile(args.labels_csv):
        raise FileNotFoundError(f"labels_csv not found: {args.labels_csv}")

    os.makedirs(args.output_dir, exist_ok=True)

    labels_df = pd.read_csv(args.labels_csv)
    if "filename" not in labels_df.columns:
        raise ValueError("labels_csv must contain a 'filename' column")
    if args.target_col not in labels_df.columns:
        raise ValueError(f"target_col '{args.target_col}' not found in labels_csv columns: {labels_df.columns.tolist()}")

    # Map: filename -> target value (and keep other meta cols for saving splits)
    labels_df["filename"] = labels_df["filename"].astype(str)
    labels_df["_target_norm"] = normalize_target_series(labels_df[args.target_col])

    # if multiple rows per filename, keep first (or implement aggregation if needed)
    labels_df = labels_df.drop_duplicates(subset=["filename"], keep="first").copy()

    label_map = dict(zip(labels_df["filename"].values, labels_df["_target_norm"].values))

    subset_txts = sorted([
        os.path.join(args.data_folder, f)
        for f in os.listdir(args.data_folder)
        if f.lower().endswith(".txt")
    ])
    if not subset_txts:
        raise FileNotFoundError(f"No .txt files found in data_folder: {args.data_folder}")

    selected_classifiers = [c.lower() for c in parse_csv_list(args.classifiers)]
    svm_kernels = [k.lower() for k in parse_csv_list(args.svm_kernels)]

    clf_specs: List[ClassifierSpec] = []
    for c in selected_classifiers:
        if c == "svm":
            for k in svm_kernels:
                clf_specs.append(ClassifierSpec(name="svm", variant=k))
        else:
            clf_specs.append(ClassifierSpec(name=c, variant=None))

    conditions = [("no_pca", False, 0)]
    if int(args.pca_components) > 0:
        conditions.append((f"pca_{int(args.pca_components)}", True, int(args.pca_components)))

    for txt_path in tqdm(subset_txts, desc="Running subsets", unit="subset"):
        subset_name = os.path.splitext(os.path.basename(txt_path))[0]
        subset_out_root = os.path.join(args.output_dir, subset_name)
        os.makedirs(subset_out_root, exist_ok=True)

        ids = read_id_list(txt_path)
        if not ids:
            print(f"[WARN] Empty subset file: {txt_path}. Skipping.")
            continue

        X_list = []
        target_raw = []
        meta_rows = []
        missing_h5 = []
        missing_label = []
        used_emb_keys = set()

        for sid in ids:
            h5_path = os.path.join(args.embedding_h5_folder, f"{sid}.h5")
            if not os.path.isfile(h5_path):
                missing_h5.append(sid)
                continue
            if sid not in label_map:
                missing_label.append(sid)
                continue

            emb, used_emb = load_embedding_from_h5(h5_path=h5_path, embedding_key=args.embedding_key)
            used_emb_keys.add(used_emb)

            X_list.append(emb)
            target_raw.append(label_map[sid])

            # attach other label columns (if present) for split CSV convenience
            row = labels_df[labels_df["filename"] == sid].iloc[0].to_dict()
            row["subjid"] = sid
            meta_rows.append(row)

        if len(X_list) < 10:
            print(f"[WARN] Too few samples after filtering for subset '{subset_name}' ({len(X_list)}). Skipping.")
            continue

        X = np.stack(X_list).astype(np.float32)
        df_meta = pd.DataFrame(meta_rows)
        df_meta["target_raw"] = pd.Series(target_raw, dtype="object")

        # Encode target
        le = LabelEncoder()
        y = le.fit_transform(df_meta["target_raw"].astype(str).values)
        class_names = le.classes_.tolist()

        if len(class_names) != 2:
            raise ValueError(
                f"Binary classification expected for target_col='{args.target_col}' in subset '{subset_name}'. "
                f"Found {len(class_names)} classes: {class_names}"
            )

        idx = np.arange(len(y))
        train_idx, temp_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=args.seed)
        val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=y[temp_idx], random_state=args.seed)

        save_split_csvs(
            out_dir=subset_out_root,
            df_meta=df_meta,
            y=y,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            seed=args.seed,
        )

        dataset_info = {
            "experiment": {
                "type": "Subset Classical Classification",
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "pca_components": int(args.pca_components),
                "seed": int(args.seed),
                "classifiers": [s.display_name() for s in clf_specs],
            },
            "inputs": {
                "subset_txt": os.path.abspath(txt_path),
                "data_folder": os.path.abspath(args.data_folder),
                "embedding_h5_folder": os.path.abspath(args.embedding_h5_folder),
                "labels_csv": os.path.abspath(args.labels_csv),
                "target_col": args.target_col,
            },
            "h5_keys_used": {
                "embedding_keys": sorted(list(used_emb_keys)),
            },
            "subset": {
                "name": subset_name,
                "n_ids_in_txt": int(len(ids)),
                "n_loaded": int(len(y)),
                "missing_h5_count": int(len(missing_h5)),
                "missing_label_count": int(len(missing_label)),
                "missing_h5_preview": missing_h5[:25],
                "missing_label_preview": missing_label[:25],
            },
            "samples": {
                "total": int(len(y)),
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
                "split_ratio": "80/10/10",
            },
            "features": {
                "original_dim": int(X.shape[1]),
                "after_pca": int(args.pca_components) if int(args.pca_components) > 0 else int(X.shape[1]),
            },
            "classes": class_names,
            "class_distribution": {
                "train": {class_names[0]: int(np.sum(y[train_idx] == 0)), class_names[1]: int(np.sum(y[train_idx] == 1))},
                "val":   {class_names[0]: int(np.sum(y[val_idx] == 0)),   class_names[1]: int(np.sum(y[val_idx] == 1))},
                "test":  {class_names[0]: int(np.sum(y[test_idx] == 0)),  class_names[1]: int(np.sum(y[test_idx] == 1))},
            },
        }
        with open(os.path.join(subset_out_root, "dataset_info.json"), "w", encoding="utf-8") as f:
            json.dump(dataset_info, f, indent=2)

        for clf_spec in tqdm(clf_specs, desc=f"Models ({subset_name})", unit="model", leave=False):
            model_root = os.path.join(subset_out_root, clf_spec.display_name())
            os.makedirs(model_root, exist_ok=True)

            for cond_name, use_pca, pca_k in tqdm(conditions, desc="Conditions", unit="cond", leave=False):
                cond_out = os.path.join(model_root, cond_name)
                title_prefix = f"{subset_name} - {clf_spec.display_name()} - {cond_name} - target={args.target_col}"

                metrics_df, results = train_eval_on_splits(
                    X=X,
                    y=y,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    test_idx=test_idx,
                    clf_spec=clf_spec,
                    seed=args.seed,
                    use_pca=use_pca,
                    pca_components=pca_k,
                )

                save_outputs(
                    out_dir=cond_out,
                    metrics_df=metrics_df,
                    results=results,
                    class_names=class_names,
                    title_prefix=title_prefix,
                )

    print(f"Done. Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()