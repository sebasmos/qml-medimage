"""
Classical SVM with Feature Selection Alternatives — MI + KernelPCA (seed_0 only)
==================================================================================

Experiment #34: Tests whether quantum advantage is robust to the choice of
dimensionality reduction. If classical SVM still collapses under MI/kPCA at k=4/6
(same as standard PCA), then PCA is not the cause of collapse — the claim strengthens.

Feature methods:
- pca  : Standard PCA (sklearn.decomposition.PCA)
- mi   : SelectKBest with mutual_info_classif (feature ranking by mutual information)
- kpca : KernelPCA with rbf kernel

Behavior:
- Reads all *.pkl files from --data_path directory
- Processes only seed_0 (num_seeds=1)
- 80/10/10 train/val/test split
- Fits feature selector on TRAIN only; transforms val + test
- Trains SVM with kernels: linear, rbf, poly  (C=1 forced, no grid search)
- Outputs metrics_summary.csv with same columns as svm_insurance-multi-seeds.py

Usage:
  python scripts/svm_feature_selection.py \
    --data_path /path/to/20-seeds \
    --data_type_filter data_type9 \
    --output_dir tests/feature_selection/svm/medsiglip-448/data_type9/mi_k4 \
    --k 4 \
    --feature_method mi \
    --c_values 1 \
    --num_seeds 1
"""

import argparse
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.decomposition import PCA, KernelPCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


# -----------------------------
# Helpers: discovery / loading  (copied from svm_insurance-multi-seeds.py)
# -----------------------------

def extract_seed_from_name(path: str) -> Optional[int]:
    """Extract seed from filename (e.g. seed10) or parent dir (e.g. seed_4/)."""
    name = os.path.basename(path)
    m = re.search(r"seed_?(\d+)", name)
    if m:
        return int(m.group(1))
    parent = os.path.basename(os.path.dirname(path))
    m = re.search(r"seed_?(\d+)", parent)
    return int(m.group(1)) if m else None


def list_input_files(data_path: str, data_type_filter: str = None) -> List[str]:
    """List .pkl/.parquet files from a flat dir, seed_N/ subdirs, or a single file."""
    if os.path.isfile(data_path):
        return [data_path]

    if not os.path.isdir(data_path):
        raise FileNotFoundError(f"--data_path is neither a file nor a directory: {data_path}")

    files = []
    filter_parts = data_type_filter.split("+") if data_type_filter else []
    for root, dirs, fnames in os.walk(data_path):
        dirs.sort()
        for fn in fnames:
            if not (fn.endswith(".pkl") or fn.endswith(".parquet")):
                continue
            if filter_parts and not all(p in fn for p in filter_parts):
                continue
            files.append(os.path.join(root, fn))

    def sort_key(p: str):
        s = extract_seed_from_name(p)
        return (s if s is not None else 10**9, os.path.basename(p))

    files.sort(key=sort_key)
    return files


def load_data(data_path: str) -> Tuple[pd.DataFrame, str]:
    """Load data from pickle or parquet format."""
    if data_path.endswith(".pkl") or data_path.endswith(".pickle"):
        return pd.read_pickle(data_path), "PICKLE"
    if data_path.endswith(".parquet"):
        return pd.read_parquet(data_path), "PARQUET"
    return pd.read_csv(data_path), "CSV"


def parse_embedding(x):
    """Parse embedding; for PKL/PARQUET typically already arrays."""
    if not isinstance(x, str):
        return np.array(x, dtype=np.float32)

    s = x.replace("\n", " ").replace("[", " ").replace("]", " ")
    tokens = s.split()
    nums = []
    for t in tokens:
        if t == "...":
            continue
        try:
            nums.append(float(t))
        except ValueError:
            pass
    return np.array(nums, dtype=np.float32)


def process_embeddings(df: pd.DataFrame, file_format: str) -> pd.DataFrame:
    if "embedding" not in df.columns:
        raise ValueError("Column 'embedding' not found in the dataframe.")

    if file_format in ("PICKLE", "PARQUET"):
        df["emb_array"] = df["embedding"].apply(lambda x: np.array(x, dtype=np.float32))
    else:
        df["emb_array"] = df["embedding"].apply(parse_embedding)

    return df


def get_insurance_column(df: pd.DataFrame) -> str:
    for col in ["new_insurance_type", "insurance", "insurance_type"]:
        if col in df.columns:
            return col
    raise ValueError(
        "No insurance column found. Expected one of: new_insurance_type, insurance, insurance_type"
    )


# -----------------------------
# Plotting  (copied from svm_insurance-multi-seeds.py)
# -----------------------------

def plot_roc_curves(
    fpr_tpr_auc: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    out_path: str,
    title: str,
):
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


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], out_path: str, title: str
):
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
            plt.text(
                j, i, str(v), ha="center", va="center",
                color="white" if v > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# -----------------------------
# Feature selection helpers
# -----------------------------

def apply_feature_selection(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    method: str,
    k: int,
    seed: int,
    y_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit selector on X_train; transform val and test.

    Returns (X_train_t, X_val_t, X_test_t).
    """
    if method == "pca":
        selector = PCA(n_components=k, random_state=seed)
        X_train_t = selector.fit_transform(X_train)
        X_val_t = selector.transform(X_val)
        X_test_t = selector.transform(X_test)

    elif method == "mi":
        # SelectKBest with mutual_info_classif — supervised, uses labels
        selector = SelectKBest(mutual_info_classif, k=k)
        X_train_t = selector.fit_transform(X_train, y_train)
        X_val_t = selector.transform(X_val)
        X_test_t = selector.transform(X_test)

    elif method == "kpca":
        selector = KernelPCA(n_components=k, kernel="rbf", random_state=seed)
        X_train_t = selector.fit_transform(X_train)
        X_val_t = selector.transform(X_val)
        X_test_t = selector.transform(X_test)

    else:
        raise ValueError(f"Unknown feature_method: {method!r}. Choose pca, mi, or kpca.")

    return X_train_t, X_val_t, X_test_t


# -----------------------------
# Training / evaluation
# -----------------------------

def train_svm_splits(
    X: np.ndarray,
    y: np.ndarray,
    kernels: List[str],
    seed: int,
    feature_method: str,
    k: int,
    c_values: list = None,
) -> Tuple[pd.DataFrame, Dict]:
    """
    80/10/10 train/val/test split with feature selection, then SVM training.

    Returns:
      - metrics_df  : per-kernel metrics for train/val/test + timing
      - results_dict: kernel -> {train/val/test predictions, probas}
    """
    # Split: 80% train, 20% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    # Split temp: 50% val, 50% test (10% each of original)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    print(f"  Split sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Feature selection/reduction — fit on train only
    print(f"  Applying feature selection: method={feature_method}, k={k}")
    X_train, X_val, X_test = apply_feature_selection(
        X_train, X_val, X_test,
        method=feature_method, k=k, seed=seed, y_train=y_train,
    )
    print(f"  Feature-selected shapes — Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    _c_values = c_values if c_values else [1.0]
    # C=1 forced — single value, no grid search
    best_c = _c_values[0]

    metrics_rows = []
    results_dict = {}

    for k_name in kernels:
        print(f"  Training SVM kernel={k_name}, C={best_c} ...")

        t_train_start = time.time()
        clf = SVC(kernel=k_name, C=best_c, probability=True, random_state=seed)
        clf.fit(X_train, y_train)
        train_time = time.time() - t_train_start

        # Predictions and probabilities
        t0 = time.time()
        y_train_pred = clf.predict(X_train)
        y_train_proba = clf.predict_proba(X_train)[:, 1]
        infer_train_time = time.time() - t0

        t0 = time.time()
        y_val_pred = clf.predict(X_val)
        y_val_proba = clf.predict_proba(X_val)[:, 1]
        infer_val_time = time.time() - t0

        t0 = time.time()
        y_test_pred = clf.predict(X_test)
        y_test_proba = clf.predict_proba(X_test)[:, 1]
        infer_test_time = time.time() - t0

        def compute_metrics(y_true, y_pred, y_proba, split_name):
            return {
                f"{split_name}_accuracy": float(accuracy_score(y_true, y_pred)),
                f"{split_name}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
                f"{split_name}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
                f"{split_name}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
                f"{split_name}_auc": float(roc_auc_score(y_true, y_proba)),
            }

        metrics = {"kernel": k_name}
        metrics.update(compute_metrics(y_train, y_train_pred, y_train_proba, "train"))
        metrics.update(compute_metrics(y_val, y_val_pred, y_val_proba, "val"))
        metrics.update(compute_metrics(y_test, y_test_pred, y_test_proba, "test"))
        metrics["train_time_sec"] = train_time
        metrics["infer_train_time_sec"] = infer_train_time
        metrics["infer_val_time_sec"] = infer_val_time
        metrics["infer_test_time_sec"] = infer_test_time

        metrics_rows.append(metrics)

        results_dict[k_name] = {
            "train": {"y_true": y_train, "y_pred": y_train_pred, "y_proba": y_train_proba},
            "val":   {"y_true": y_val,   "y_pred": y_val_pred,   "y_proba": y_val_proba},
            "test":  {"y_true": y_test,  "y_pred": y_test_pred,  "y_proba": y_test_proba},
        }

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values("test_auc", ascending=False)
        .reset_index(drop=True)
    )
    return metrics_df, results_dict


def save_outputs(
    out_dir: str,
    metrics_df: pd.DataFrame,
    results_dict: Dict,
    class_names: List[str],
    title_prefix: str,
):
    """Save metrics_summary.csv + ROC curves + confusion matrices."""
    os.makedirs(out_dir, exist_ok=True)
    metrics_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    for split in ["val", "test"]:
        roc_data = {}
        for k in results_dict.keys():
            y_true = results_dict[k][split]["y_true"]
            y_proba = results_dict[k][split]["y_proba"]
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            auc = roc_auc_score(y_true, y_proba)
            roc_data[k] = (fpr, tpr, auc)

        plot_roc_curves(
            roc_data,
            os.path.join(out_dir, f"roc_curves_{split}.png"),
            f"{title_prefix} — ROC Curves ({split.upper()})",
        )

    for split in ["train", "val", "test"]:
        for k in results_dict.keys():
            y_true = results_dict[k][split]["y_true"]
            y_pred = results_dict[k][split]["y_pred"]
            cm = confusion_matrix(y_true, y_pred)

            plot_confusion_matrix(
                cm, class_names,
                os.path.join(out_dir, f"confusion_matrix_{split}_{k}.png"),
                f"{title_prefix} — {split.upper()} — {k}",
            )
            pd.DataFrame(
                cm,
                index=[f"true_{c}" for c in class_names],
                columns=[f"pred_{c}" for c in class_names],
            ).to_csv(os.path.join(out_dir, f"confusion_matrix_{split}_{k}.csv"))


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="SVM Insurance Classification with feature selection alternatives (#34)"
    )
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to 20-seeds directory or a single data file")
    parser.add_argument("--data_type_filter", type=str, default=None,
                        help="Select only files containing this string (e.g. 'data_type9')")
    parser.add_argument("--num_seeds", type=int, default=1,
                        help="Max number of seed files to process (default: 1 = seed_0 only)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")
    parser.add_argument("--k", type=int, default=4,
                        help="Number of features / components to keep (default: 4)")
    parser.add_argument("--feature_method", type=str, default="pca",
                        choices=["pca", "mi", "kpca"],
                        help="Feature selection method: pca | mi | kpca (default: pca)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (fallback if not in filename)")
    parser.add_argument("--c_values", type=str, default="1",
                        help="C value for SVC (default: 1, single value enforced)")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Enforce C=1 single value
    c_values = [float(c) for c in args.c_values.split(",")]
    if len(c_values) > 1:
        print(f"[WARNING] Multiple C values provided ({c_values}) — using only C={c_values[0]} (forced C=1 design)")
        c_values = [c_values[0]]

    files = list_input_files(args.data_path, data_type_filter=args.data_type_filter)
    if not files:
        raise FileNotFoundError(f"No data files found in: {args.data_path}")
    if args.num_seeds > 0:
        files = files[:args.num_seeds]
    print(f"Found {len(files)} seed file(s) (num_seeds={args.num_seeds})")

    # Only linear/rbf/poly — standard kernels for C=1 Tier 1 comparison
    kernels = ["linear", "rbf", "poly"]

    summary_rows = []

    for fp in files:
        seed_from_file = extract_seed_from_name(fp)
        seed = seed_from_file if seed_from_file is not None else args.seed

        print("\n" + "=" * 80)
        print(f"[FILE]   {fp}")
        print(f"[SEED]   {seed}")
        print(f"[METHOD] {args.feature_method}  k={args.k}  C={c_values[0]}")
        print("=" * 80)

        try:
            df, fmt = load_data(fp)
            df = process_embeddings(df, fmt)

            insurance_col = get_insurance_column(df)
            df = df[[insurance_col, "emb_array"]].dropna(
                subset=[insurance_col, "emb_array"]
            ).copy()

            le = LabelEncoder()
            y = le.fit_transform(df[insurance_col].astype(str).values)
            class_names = le.classes_.tolist()

            if len(class_names) != 2:
                raise ValueError(
                    f"Binary classification expected. Found {len(class_names)}: {class_names}"
                )

            X = np.stack(df["emb_array"].values).reshape(len(df), -1).astype(np.float32)

            seed_out = os.path.join(args.output_dir, f"seed_{seed}")

            metrics_df, results_dict = train_svm_splits(
                X=X, y=y, kernels=kernels, seed=seed,
                feature_method=args.feature_method,
                k=args.k,
                c_values=c_values,
            )

            save_outputs(
                out_dir=seed_out,
                metrics_df=metrics_df,
                results_dict=results_dict,
                class_names=class_names,
                title_prefix=f"Seed {seed} — {args.feature_method.upper()} k={args.k}",
            )

            summary_rows.append({
                "file": fp,
                "seed_from_filename": seed_from_file,
                "seed_used": seed,
                "feature_method": args.feature_method,
                "k": args.k,
                "c": c_values[0],
                "samples_total": len(df),
                "status": "OK",
            })

            print(f"\n  [OK] Metrics saved to: {seed_out}/metrics_summary.csv")
            print(metrics_df[["kernel", "test_accuracy", "test_f1", "test_auc"]].to_string(index=False))

        except Exception as e:
            summary_rows.append({
                "file": fp,
                "seed_from_filename": seed_from_file,
                "seed_used": seed,
                "feature_method": args.feature_method,
                "k": args.k,
                "c": c_values[0],
                "samples_total": None,
                "status": f"FAIL: {repr(e)}",
            })
            print(f"[ERROR] {repr(e)}")
            import traceback; traceback.print_exc()

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(args.output_dir, "summary_runs.csv"), index=False
    )

    print("\n" + "=" * 80)
    print("DONE")
    print(f"Outputs written to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
