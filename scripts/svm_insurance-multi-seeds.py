"""
Classical SVM Insurance Classification (80/10/10 train/val/test split, multi-seed)
===================================================================================

Behavior:
- Reads all *.pkl files from --data_path directory (20 seeds)
- For each seed: 80% train, 10% val, 10% test split
- Trains SVM with different kernels on train set
- Evaluates on validation set (for hyperparameter selection)
- Evaluates on test set (for final unbiased performance)
- Records training and inference times
- Aggregates results across all seeds

Per-seed outputs per condition (no_pca / pca_K):
- metrics_summary.csv (train/val/test metrics + timing)
- roc_curves_val.png / roc_curves_test.png
- confusion_matrix_<split>_<kernel>.png/csv

Global outputs per condition:
- metrics_over_seeds.csv (mean/std across seeds, per kernel, per split)
- timing_summary.csv (training/inference times across seeds)
- roc_global_test.png (ROC on test set, all seeds combined)
- confusion_matrix_global_test_<kernel>.png/csv
- summary_runs.csv

Usage:
python scripts/svm_insurance.py \
  --data_path /path/to/data_type6 \
  --output_dir Results/svm_insurance_80_10_10 \
  --pca_components 16 \
  --seed 42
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
# Helpers: discovery / loading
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
    """List .pkl/.parquet files from a flat dir, seed_N/ subdirs, or a single file.

    Args:
        data_path: path to a single file or directory (flat or seed_N/ nested).
        data_type_filter: if set, only include files whose name contains this string.
            Supports '+'-separated multi-part filters where ALL parts must match
            (e.g. 'data_type5+cls_embedding' selects only CLS files for data_type5).
    """
    if os.path.isfile(data_path):
        return [data_path]

    if not os.path.isdir(data_path):
        raise FileNotFoundError(f"--data_path is neither a file nor a directory: {data_path}")

    files = []
    filter_parts = data_type_filter.split("+") if data_type_filter else []
    for root, dirs, fnames in os.walk(data_path):
        dirs.sort()  # process seed_0, seed_1, ... in order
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
    raise ValueError("No insurance column found. Expected one of: new_insurance_type, insurance, insurance_type")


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

def train_svm_splits(
    X: np.ndarray,
    y: np.ndarray,
    kernels: List[str],
    seed: int,
    use_pca: bool,
    pca_components: int,
    balanced: bool = False,
    c_values: list = None,
) -> Tuple[pd.DataFrame, Dict, Dict]:
    """
    80/10/10 train/val/test split.

    Returns:
      - metrics_df: per-kernel metrics for train/val/test + timing
      - results_dict: kernel -> {train/val/test predictions, probas, times}
      - models_dict: kernel -> trained model
    """
    # Split: 80% train, 20% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    # Split temp: 50% val, 50% test (10% each of original)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    print(f"  Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Apply PCA if requested
    if use_pca and pca_components and pca_components > 0:
        pca = PCA(n_components=pca_components, random_state=seed)
        X_train = pca.fit_transform(X_train)
        X_val = pca.transform(X_val)
        X_test = pca.transform(X_test)

    metrics_rows = []
    results_dict = {}
    models_dict = {}

    cw = "balanced" if balanced else None
    for k in kernels:
        # Training
        _c_values = c_values if c_values else [1.0]
        best_c_for_kernel, best_val_acc_for_kernel = _c_values[0], -1.0
        if len(_c_values) > 1:
            for c in _c_values:
                clf_tmp = SVC(kernel=k, C=c, probability=False, random_state=seed, class_weight=cw)
                clf_tmp.fit(X_train, y_train)
                val_acc = clf_tmp.score(X_val, y_val)
                if val_acc > best_val_acc_for_kernel:
                    best_c_for_kernel, best_val_acc_for_kernel = c, val_acc
            best_c = best_c_for_kernel
        else:
            best_c = _c_values[0]
        t_train_start = time.time()
        clf = SVC(kernel=k, C=best_c, probability=True, random_state=seed, class_weight=cw)
        clf.fit(X_train, y_train)
        t_train_end = time.time()
        train_time = t_train_end - t_train_start

        models_dict[k] = clf

        # Train set evaluation
        t_infer_train_start = time.time()
        y_train_pred = clf.predict(X_train)
        y_train_proba = clf.predict_proba(X_train)[:, 1]
        t_infer_train_end = time.time()
        infer_train_time = t_infer_train_end - t_infer_train_start

        # Val set evaluation
        t_infer_val_start = time.time()
        y_val_pred = clf.predict(X_val)
        y_val_proba = clf.predict_proba(X_val)[:, 1]
        t_infer_val_end = time.time()
        infer_val_time = t_infer_val_end - t_infer_val_start

        # Test set evaluation
        t_infer_test_start = time.time()
        y_test_pred = clf.predict(X_test)
        y_test_proba = clf.predict_proba(X_test)[:, 1]
        t_infer_test_end = time.time()
        infer_test_time = t_infer_test_end - t_infer_test_start

        # Compute metrics for each split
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

        metrics["train_time_sec"] = train_time
        metrics["infer_train_time_sec"] = infer_train_time
        metrics["infer_val_time_sec"] = infer_val_time
        metrics["infer_test_time_sec"] = infer_test_time

        metrics_rows.append(metrics)

        # Store predictions for later use
        results_dict[k] = {
            "train": {"y_true": y_train, "y_pred": y_train_pred, "y_proba": y_train_proba},
            "val": {"y_true": y_val, "y_pred": y_val_pred, "y_proba": y_val_proba},
            "test": {"y_true": y_test, "y_pred": y_test_pred, "y_proba": y_test_proba},
        }

    metrics_df = pd.DataFrame(metrics_rows).sort_values("test_auc", ascending=False).reset_index(drop=True)
    return metrics_df, results_dict, models_dict


def save_seed_condition_outputs(
    out_dir: str,
    metrics_df: pd.DataFrame,
    results_dict: Dict,
    class_names: List[str],
    title_prefix: str
):
    """Save per-seed outputs: metrics, ROC curves, confusion matrices."""
    os.makedirs(out_dir, exist_ok=True)

    # Save metrics
    metrics_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    # ROC curves for val and test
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
            f"{title_prefix} - ROC Curves ({split.upper()})"
        )

    # Confusion matrices for train/val/test, per kernel
    for split in ["train", "val", "test"]:
        for k in results_dict.keys():
            y_true = results_dict[k][split]["y_true"]
            y_pred = results_dict[k][split]["y_pred"]
            cm = confusion_matrix(y_true, y_pred)

            cm_png = os.path.join(out_dir, f"confusion_matrix_{split}_{k}.png")
            cm_csv = os.path.join(out_dir, f"confusion_matrix_{split}_{k}.csv")

            plot_confusion_matrix(cm, class_names, cm_png,
                                f"{title_prefix} - {split.upper()} - {k}")
            pd.DataFrame(
                cm,
                index=[f"true_{c}" for c in class_names],
                columns=[f"pred_{c}" for c in class_names]
            ).to_csv(cm_csv)


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="SVM Insurance Classification (80/10/10 split, multi-seed)")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to 20-seeds directory or a single data file")
    parser.add_argument("--data_type_filter", type=str, default=None,
                        help="Select only files containing this string (e.g. 'data_type5')")
    parser.add_argument("--num_seeds", type=int, default=10,
                        help="Max number of seed files to process (default: 10, 0=all)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")
    parser.add_argument("--pca_components", type=int, default=16,
                        help="Number of PCA components (0 disables PCA)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting (fallback if not in filename)")
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Use class_weight='balanced' in SVC to handle class imbalance (default off)"
    )
    parser.add_argument("--c_values", type=str, default="1.0",
                        help="Comma-separated C values for SVC grid search (default: 1.0)")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    files = list_input_files(args.data_path, data_type_filter=args.data_type_filter)
    if not files:
        raise FileNotFoundError(f"No data files found in: {args.data_path}")
    if args.num_seeds > 0:
        files = files[:args.num_seeds]
    print(f"Found {len(files)} seed files")

    kernels = ["linear", "poly", "rbf", "sigmoid"]

    # Global accumulators
    global_no_rows = []
    global_pca_rows = []

    # For global test set aggregation
    global_test_no = {k: {"y_true": [], "y_pred": [], "y_proba": []} for k in kernels}
    global_test_pca = {k: {"y_true": [], "y_pred": [], "y_proba": []} for k in kernels}

    summary_rows = []
    global_class_names: Optional[List[str]] = None

    for fp in files:
        seed_from_file = extract_seed_from_name(fp)
        seed = seed_from_file if seed_from_file is not None else args.seed

        print("\n" + "=" * 80)
        print(f"[FILE] {fp}")
        print(f"[SEED] {seed}")
        print("=" * 80)

        try:
            df, fmt = load_data(fp)
            df = process_embeddings(df, fmt)

            insurance_col = get_insurance_column(df)
            df = df[[insurance_col, "emb_array"]].dropna(subset=[insurance_col, "emb_array"]).copy()

            # Label encoding
            le = LabelEncoder()
            y = le.fit_transform(df[insurance_col].astype(str).values)
            class_names = le.classes_.tolist()

            if len(class_names) != 2:
                raise ValueError(f"Binary classification expected. Found {len(class_names)}: {class_names}")

            # Ensure consistency
            if global_class_names is None:
                global_class_names = class_names
            else:
                if class_names != global_class_names:
                    raise ValueError(f"Class mismatch. Expected: {global_class_names}, Found: {class_names}")

            X = np.stack(df["emb_array"].values).reshape(len(df), -1).astype(np.float32)

            seed_root = os.path.join(args.output_dir, f"seed_{seed}")
            no_pca_dir = os.path.join(seed_root, "no_pca")
            pca_dir = os.path.join(seed_root, f"pca_{args.pca_components}")

            # ------------------ NO PCA ------------------
            print("  Training NO PCA...")
            metrics_no, results_no, models_no = train_svm_splits(
                X=X, y=y, kernels=kernels, seed=seed,
                use_pca=False, pca_components=0, balanced=args.balanced,
                c_values=[float(c) for c in args.c_values.split(",")]
            )
            save_seed_condition_outputs(
                out_dir=no_pca_dir,
                metrics_df=metrics_no,
                results_dict=results_no,
                class_names=class_names,
                title_prefix=f"Seed {seed} - NO PCA"
            )

            m_no = metrics_no.copy()
            m_no.insert(0, "seed", seed)
            m_no.insert(1, "condition", "no_pca")
            global_no_rows.append(m_no)

            # Accumulate test predictions for global analysis
            for k in kernels:
                global_test_no[k]["y_true"].extend(results_no[k]["test"]["y_true"].tolist())
                global_test_no[k]["y_pred"].extend(results_no[k]["test"]["y_pred"].tolist())
                global_test_no[k]["y_proba"].extend(results_no[k]["test"]["y_proba"].tolist())

            # ------------------ PCA ------------------
            if int(args.pca_components) > 0:
                print(f"  Training PCA({args.pca_components})...")
                metrics_p, results_p, models_p = train_svm_splits(
                    X=X, y=y, kernels=kernels, seed=seed,
                    use_pca=True, pca_components=int(args.pca_components),
                    balanced=args.balanced,
                    c_values=[float(c) for c in args.c_values.split(",")]
                )
                save_seed_condition_outputs(
                    out_dir=pca_dir,
                    metrics_df=metrics_p,
                    results_dict=results_p,
                    class_names=class_names,
                    title_prefix=f"Seed {seed} - PCA({args.pca_components})"
                )

                m_p = metrics_p.copy()
                m_p.insert(0, "seed", seed)
                m_p.insert(1, "condition", f"pca_{args.pca_components}")
                global_pca_rows.append(m_p)

                # Accumulate test predictions
                for k in kernels:
                    global_test_pca[k]["y_true"].extend(results_p[k]["test"]["y_true"].tolist())
                    global_test_pca[k]["y_pred"].extend(results_p[k]["test"]["y_pred"].tolist())
                    global_test_pca[k]["y_proba"].extend(results_p[k]["test"]["y_proba"].tolist())

            summary_rows.append({
                "file": fp,
                "seed_from_filename": seed_from_file,
                "seed_used": seed,
                "samples_total": len(df),
                "samples_train": int(len(df) * 0.8),
                "samples_val": int(len(df) * 0.1),
                "samples_test": int(len(df) * 0.1),
                "status": "OK"
            })

        except Exception as e:
            summary_rows.append({
                "file": fp,
                "seed_from_filename": seed_from_file,
                "seed_used": seed,
                "samples_total": None,
                "samples_train": None,
                "samples_val": None,
                "samples_test": None,
                "status": f"FAIL: {repr(e)}"
            })
            print(f"[ERROR] {repr(e)}")

    # -----------------------------
    # GLOBAL AGGREGATION
    # -----------------------------
    print("\n" + "=" * 80)
    print("AGGREGATING GLOBAL RESULTS")
    print("=" * 80)

    global_root = os.path.join(args.output_dir, "global")
    os.makedirs(global_root, exist_ok=True)

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.output_dir, "summary_runs.csv"), index=False)

    # ---- Global NO PCA ----
    if global_no_rows:
        g_no_dir = os.path.join(global_root, "no_pca")
        os.makedirs(g_no_dir, exist_ok=True)

        all_no = pd.concat(global_no_rows, ignore_index=True)

        # Aggregate metrics: mean/std across seeds
        # First select only numeric columns (auto-excludes string columns like 'condition', 'kernel')
        # Then exclude 'seed' which we use for tracking but don't want to aggregate
        numeric_cols = all_no.select_dtypes(include=[np.number]).columns.tolist()
        metric_cols = [c for c in numeric_cols if c not in ["seed"]]
        agg_no = all_no.groupby("kernel", as_index=False).agg({
            col: ["mean", "std"] for col in metric_cols
        })
        agg_no.columns = ["_".join(col).strip("_") for col in agg_no.columns.values]
        agg_no.to_csv(os.path.join(g_no_dir, "metrics_over_seeds.csv"), index=False)

        # Timing summary
        timing_cols = ["train_time_sec", "infer_train_time_sec", "infer_val_time_sec", "infer_test_time_sec"]
        timing_no = all_no.groupby("kernel", as_index=False)[timing_cols].agg(["mean", "std", "min", "max"])
        timing_no.columns = ["_".join(col).strip("_") for col in timing_no.columns.values]
        timing_no.to_csv(os.path.join(g_no_dir, "timing_summary.csv"), index=False)

        # Global test ROC (concatenated test predictions across seeds)
        roc_test = {}
        for k in kernels:
            yt = np.array(global_test_no[k]["y_true"], dtype=int)
            yp = np.array(global_test_no[k]["y_proba"], dtype=float)
            fpr, tpr, _ = roc_curve(yt, yp)
            auc = roc_auc_score(yt, yp)
            roc_test[k] = (fpr, tpr, auc)

            # Global confusion matrix on test
            ypred = np.array(global_test_no[k]["y_pred"], dtype=int)
            cm = confusion_matrix(yt, ypred)
            plot_confusion_matrix(cm, global_class_names,
                                os.path.join(g_no_dir, f"confusion_matrix_global_test_{k}.png"),
                                f"GLOBAL - NO PCA - Test Set - {k}")
            pd.DataFrame(
                cm,
                index=[f"true_{c}" for c in global_class_names],
                columns=[f"pred_{c}" for c in global_class_names]
            ).to_csv(os.path.join(g_no_dir, f"confusion_matrix_global_test_{k}.csv"))

        plot_roc_curves(roc_test, os.path.join(g_no_dir, "roc_global_test.png"),
                       "GLOBAL - NO PCA - Test Set ROC (all seeds)")

    # ---- Global PCA ----
    if int(args.pca_components) > 0 and global_pca_rows:
        g_p_dir = os.path.join(global_root, f"pca_{args.pca_components}")
        os.makedirs(g_p_dir, exist_ok=True)

        all_p = pd.concat(global_pca_rows, ignore_index=True)

        # First select only numeric columns (auto-excludes string columns like 'condition', 'kernel')
        # Then exclude 'seed' which we use for tracking but don't want to aggregate
        numeric_cols = all_p.select_dtypes(include=[np.number]).columns.tolist()
        metric_cols = [c for c in numeric_cols if c not in ["seed"]]
        agg_p = all_p.groupby("kernel", as_index=False).agg({
            col: ["mean", "std"] for col in metric_cols
        })
        agg_p.columns = ["_".join(col).strip("_") for col in agg_p.columns.values]
        agg_p.to_csv(os.path.join(g_p_dir, "metrics_over_seeds.csv"), index=False)

        timing_cols = ["train_time_sec", "infer_train_time_sec", "infer_val_time_sec", "infer_test_time_sec"]
        timing_p = all_p.groupby("kernel", as_index=False)[timing_cols].agg(["mean", "std", "min", "max"])
        timing_p.columns = ["_".join(col).strip("_") for col in timing_p.columns.values]
        timing_p.to_csv(os.path.join(g_p_dir, "timing_summary.csv"), index=False)

        roc_test = {}
        for k in kernels:
            yt = np.array(global_test_pca[k]["y_true"], dtype=int)
            yp = np.array(global_test_pca[k]["y_proba"], dtype=float)
            fpr, tpr, _ = roc_curve(yt, yp)
            auc = roc_auc_score(yt, yp)
            roc_test[k] = (fpr, tpr, auc)

            ypred = np.array(global_test_pca[k]["y_pred"], dtype=int)
            cm = confusion_matrix(yt, ypred)
            plot_confusion_matrix(cm, global_class_names,
                                os.path.join(g_p_dir, f"confusion_matrix_global_test_{k}.png"),
                                f"GLOBAL - PCA({args.pca_components}) - Test Set - {k}")
            pd.DataFrame(
                cm,
                index=[f"true_{c}" for c in global_class_names],
                columns=[f"pred_{c}" for c in global_class_names]
            ).to_csv(os.path.join(g_p_dir, f"confusion_matrix_global_test_{k}.csv"))

        plot_roc_curves(roc_test, os.path.join(g_p_dir, "roc_global_test.png"),
                       f"GLOBAL - PCA({args.pca_components}) - Test Set ROC (all seeds)")

    print("\n" + "=" * 80)
    print("DONE")
    print(f"Outputs written to: {args.output_dir}")
    print(f"  - Per-seed results: {args.output_dir}/seed_*/")
    print(f"  - Global aggregation: {args.output_dir}/global/")
    print("=" * 80)


if __name__ == "__main__":
    main()
