#!/usr/bin/env python3
"""
Classical SVM Insurance Classification (80/10/10 train/val/test split, single seed)
===================================================================================

Behavior:
- Reads a single .pkl file
- Performs 80% train, 10% val, 10% test split (single split, single seed)
- Trains SVM with different kernels on train set
- Evaluates on validation set and test set
- Records training and inference times
- Saves all results for this single seed

Additionally:
- Saves the exact train/val/test rows used (as CSV) into the output directory (no embeddings).

Progress bars:
- Uses tqdm to show progress over conditions and kernels.

Outputs per condition (no_pca / pca_K):
- metrics_summary.csv (train/val/test metrics + timing)
- roc_curves_val.png / roc_curves_test.png
- confusion_matrix_<split>_<kernel>.png/csv
- timing_summary.csv

Outputs at seed root (--output_dir):
- train_data.csv
- val_data.csv
- test_data.csv
- split_indices.csv

Usage:
python scripts/svm_insurance_single.py \
  --data_path /path/to/data_type6_insurance_seed1.pkl \
  --output_dir Results/svm_insurance_seed1 \
  --pca_components 16 \
  --seed 42

Dependency:
- tqdm (pip install tqdm) or (conda install -c conda-forge tqdm)
"""

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)


# -----------------------------
# Helpers: loading
# -----------------------------

def load_data(data_path: str) -> Tuple[pd.DataFrame, str]:
    """Load data from pickle, parquet, or CSV format."""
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
    raise ValueError("No insurance column found. Expected one of: new_insurance_type, insurance, insurance_type")


def drop_non_serializable_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops columns that often break CSV saving (arrays/lists/dicts).
    Keeps scalar-ish columns.
    """
    cols_to_drop = []
    for c in df.columns:
        if c in {"embedding", "emb_array"}:
            cols_to_drop.append(c)
            continue

        s = df[c].dropna()
        if len(s) == 0:
            continue
        v = s.iloc[0]
        if isinstance(v, (np.ndarray, list, dict, tuple, set)):
            cols_to_drop.append(c)

    return df.drop(columns=cols_to_drop, errors="ignore")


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
# Training / evaluation
# -----------------------------

def train_svm_on_splits(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    kernels: List[str],
    seed: int,
    use_pca: bool,
    pca_components: int
) -> Tuple[pd.DataFrame, Dict, Dict]:
    """
    Trains and evaluates SVMs on fixed train/val/test splits.

    Returns:
      - metrics_df: per-kernel metrics for train/val/test + timing
      - results_dict: kernel -> {train/val/test predictions, probas}
      - models_dict: kernel -> trained model
    """
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(f"Split sizes - Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Apply PCA if requested (fit only on train)
    if use_pca and pca_components and pca_components > 0:
        pca = PCA(n_components=pca_components, random_state=seed)
        X_train = pca.fit_transform(X_train)
        X_val = pca.transform(X_val)
        X_test = pca.transform(X_test)
        print(f"PCA applied: {pca_components} components")

    metrics_rows = []
    results_dict = {}
    models_dict = {}

    for k in tqdm(kernels, desc="Training kernels", unit="kernel", leave=False):
        # Training
        t_train_start = time.time()
        clf = SVC(kernel=k, probability=True, random_state=seed)
        clf.fit(X_train, y_train)
        t_train_end = time.time()
        train_time = t_train_end - t_train_start

        models_dict[k] = clf

        # Inference timing + predictions
        def infer(X_split):
            t0 = time.time()
            y_pred = clf.predict(X_split)
            y_proba = clf.predict_proba(X_split)[:, 1]
            t1 = time.time()
            return y_pred, y_proba, (t1 - t0)

        y_train_pred, y_train_proba, infer_train_time = infer(X_train)
        y_val_pred, y_val_proba, infer_val_time = infer(X_val)
        y_test_pred, y_test_proba, infer_test_time = infer(X_test)

        def compute_metrics(y_true, y_pred, y_proba, split_name):
            return {
                f"{split_name}_accuracy": float(accuracy_score(y_true, y_pred)),
                f"{split_name}_f1": float(f1_score(y_true, y_pred)),
                f"{split_name}_recall": float(recall_score(y_true, y_pred)),
                f"{split_name}_precision": float(precision_score(y_true, y_pred)),
                f"{split_name}_auc": float(roc_auc_score(y_true, y_proba)),
            }

        metrics = {"kernel": k}
        metrics.update(compute_metrics(y_train, y_train_pred, y_train_proba, "train"))
        metrics.update(compute_metrics(y_val, y_val_pred, y_val_proba, "val"))
        metrics.update(compute_metrics(y_test, y_test_pred, y_test_proba, "test"))

        metrics["train_time_sec"] = float(train_time)
        metrics["infer_train_time_sec"] = float(infer_train_time)
        metrics["infer_val_time_sec"] = float(infer_val_time)
        metrics["infer_test_time_sec"] = float(infer_test_time)

        metrics_rows.append(metrics)

        results_dict[k] = {
            "train": {"y_true": y_train, "y_pred": y_train_pred, "y_proba": y_train_proba},
            "val": {"y_true": y_val, "y_pred": y_val_pred, "y_proba": y_val_proba},
            "test": {"y_true": y_test, "y_pred": y_test_pred, "y_proba": y_test_proba},
        }

    metrics_df = pd.DataFrame(metrics_rows).sort_values("test_auc", ascending=False).reset_index(drop=True)
    return metrics_df, results_dict, models_dict


def save_condition_outputs(
    out_dir: str,
    metrics_df: pd.DataFrame,
    results_dict: Dict,
    class_names: List[str],
    title_prefix: str
):
    """Save outputs: metrics, ROC curves, confusion matrices, timing."""
    os.makedirs(out_dir, exist_ok=True)

    metrics_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    print(f"  Saved: {out_dir}/metrics_summary.csv")

    timing_cols = ["kernel", "train_time_sec", "infer_train_time_sec", "infer_val_time_sec", "infer_test_time_sec"]
    timing_df = metrics_df[timing_cols].copy()
    timing_df.to_csv(os.path.join(out_dir, "timing_summary.csv"), index=False)
    print(f"  Saved: {out_dir}/timing_summary.csv")

    for split in ["val", "test"]:
        roc_data = {}
        for k in results_dict.keys():
            y_true = results_dict[k][split]["y_true"]
            y_proba = results_dict[k][split]["y_proba"]
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            aucv = roc_auc_score(y_true, y_proba)
            roc_data[k] = (fpr, tpr, float(aucv))

        plot_roc_curves(
            roc_data,
            os.path.join(out_dir, f"roc_curves_{split}.png"),
            f"{title_prefix} - ROC Curves ({split.upper()})"
        )
        print(f"  Saved: {out_dir}/roc_curves_{split}.png")

    for split in ["train", "val", "test"]:
        for k in results_dict.keys():
            y_true = results_dict[k][split]["y_true"]
            y_pred = results_dict[k][split]["y_pred"]
            cm = confusion_matrix(y_true, y_pred)

            cm_png = os.path.join(out_dir, f"confusion_matrix_{split}_{k}.png")
            cm_csv = os.path.join(out_dir, f"confusion_matrix_{split}_{k}.csv")

            plot_confusion_matrix(cm, class_names, cm_png, f"{title_prefix} - {split.upper()} - {k}")
            pd.DataFrame(
                cm,
                index=[f"true_{c}" for c in class_names],
                columns=[f"pred_{c}" for c in class_names]
            ).to_csv(cm_csv)

    print("  Saved confusion matrices for all splits and kernels")


def save_split_csvs(
    out_dir: str,
    df_clean: pd.DataFrame,
    insurance_col: str,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int
):
    """Saves train/val/test CSVs with metadata (no embeddings)."""
    os.makedirs(out_dir, exist_ok=True)

    df_meta = df_clean.copy()
    df_meta = drop_non_serializable_columns(df_meta)
    df_meta = df_meta.reset_index(drop=False).rename(columns={"index": "row_index"})

    df_meta["insurance_raw"] = df_clean[insurance_col].astype(str).values
    df_meta["insurance_encoded"] = y.astype(int)
    df_meta["seed"] = int(seed)

    train_df = df_meta.iloc[train_idx].copy()
    val_df = df_meta.iloc[val_idx].copy()
    test_df = df_meta.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    train_df.to_csv(os.path.join(out_dir, "train_data.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "val_data.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "test_data.csv"), index=False)

    idx_df = pd.DataFrame({
        "train_idx": pd.Series(train_idx, dtype="Int64"),
        "val_idx": pd.Series(val_idx, dtype="Int64"),
        "test_idx": pd.Series(test_idx, dtype="Int64"),
    })
    idx_df.to_csv(os.path.join(out_dir, "split_indices.csv"), index=False)

    print(f"\nSaved split CSVs into: {out_dir}")
    print(f"  - train_data.csv ({len(train_df)})")
    print(f"  - val_data.csv   ({len(val_df)})")
    print(f"  - test_data.csv  ({len(test_df)})")
    print("  - split_indices.csv")


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="SVM Insurance Classification (80/10/10 split, single seed)")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to a single data file (.pkl recommended)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")
    parser.add_argument("--pca_components", type=int, default=16,
                        help="Number of PCA components (0 disables PCA)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.isfile(args.data_path):
        raise FileNotFoundError(f"Data file not found: {args.data_path}")

    print("=" * 80)
    print("SVM INSURANCE CLASSIFICATION - SINGLE SEED (80/10/10)")
    print("=" * 80)
    print(f"Data file: {args.data_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Random seed: {args.seed}")
    print(f"PCA components: {args.pca_components if args.pca_components > 0 else 'None'}")
    print("=" * 80)

    kernels = ["linear", "poly", "rbf", "sigmoid"]

    print("\nLoading data...")
    df, fmt = load_data(args.data_path)
    print(f"Loaded {len(df)} samples ({fmt} format)")

    df = process_embeddings(df, fmt)

    insurance_col = get_insurance_column(df)

    df_clean = df.dropna(subset=[insurance_col, "emb_array"]).copy()
    print(f"After cleaning: {len(df_clean)} samples")

    le = LabelEncoder()
    y = le.fit_transform(df_clean[insurance_col].astype(str).values)
    class_names = le.classes_.tolist()

    if len(class_names) != 2:
        raise ValueError(f"Binary classification expected. Found {len(class_names)}: {class_names}")

    print(f"Classes: {class_names}")
    print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")

    X = np.stack(df_clean["emb_array"].values).reshape(len(df_clean), -1).astype(np.float32)
    print(f"Feature shape: {X.shape}")

    idx = np.arange(len(df_clean))
    train_idx, temp_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=y[temp_idx], random_state=args.seed)

    save_split_csvs(
        out_dir=args.output_dir,
        df_clean=df_clean,
        insurance_col=insurance_col,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        seed=args.seed
    )

    # Save dataset_info.json
    import json
    from datetime import datetime

    dataset_info = {
        "experiment": {
            "type": "Classical SVM",
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pca_components": args.pca_components
        },
        "data": {
            "source_path": os.path.abspath(args.data_path),
            "source_filename": os.path.basename(args.data_path)
        },
        "output": {
            "path": os.path.abspath(args.output_dir)
        },
        "seed": args.seed,
        "pca_components": args.pca_components,
        "samples": {
            "total": len(df_clean),
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "split_ratio": "80/10/10"
        },
        "features": {
            "original": X.shape[1],
            "after_pca": args.pca_components if args.pca_components > 0 else X.shape[1]
        },
        "classes": class_names,
        "class_distribution": {
            "train": {
                class_names[0]: int(np.sum(y[train_idx] == 0)),
                class_names[1]: int(np.sum(y[train_idx] == 1))
            },
            "val": {
                class_names[0]: int(np.sum(y[val_idx] == 0)),
                class_names[1]: int(np.sum(y[val_idx] == 1))
            },
            "test": {
                class_names[0]: int(np.sum(y[test_idx] == 0)),
                class_names[1]: int(np.sum(y[test_idx] == 1))
            }
        }
    }

    with open(os.path.join(args.output_dir, "dataset_info.json"), "w") as f:
        json.dump(dataset_info, f, indent=2)
    print(f"Saved: {args.output_dir}/dataset_info.json")

    conditions = [("no_pca", False, 0)]
    if int(args.pca_components) > 0:
        conditions.append((f"pca_{int(args.pca_components)}", True, int(args.pca_components)))

    for cond_name, use_pca, pca_k in tqdm(conditions, desc="Running conditions", unit="condition"):
        print("\n" + "=" * 80)
        if use_pca:
            print(f"TRAINING: PCA({pca_k})")
            out_dir = os.path.join(args.output_dir, f"pca_{pca_k}")
            title_prefix = f"PCA({pca_k})"
        else:
            print("TRAINING: NO PCA")
            out_dir = os.path.join(args.output_dir, "no_pca")
            title_prefix = "NO PCA"
        print("=" * 80)

        metrics_df, results_dict, _ = train_svm_on_splits(
            X=X, y=y,
            train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
            kernels=kernels, seed=args.seed,
            use_pca=use_pca, pca_components=pca_k
        )

        print("\nSaving results...")
        save_condition_outputs(
            out_dir=out_dir,
            metrics_df=metrics_df,
            results_dict=results_dict,
            class_names=class_names,
            title_prefix=title_prefix
        )

    print("\n" + "=" * 80)
    print("DONE")
    print(f"Outputs saved to: {args.output_dir}")
    print("  - train_data.csv / val_data.csv / test_data.csv / split_indices.csv")
    print("  - no_pca/")
    if int(args.pca_components) > 0:
        print(f"  - pca_{int(args.pca_components)}/")
    print("=" * 80)


if __name__ == "__main__":
    main()
