"""
Projected Quantum Kernel SVM — Insurance Classification (Issue #13)
====================================================================

Implements the Projected Quantum Kernel from Huang et al. 2021:
    K_L(x,y) = exp(-gamma * sum_i (<ψ_x|Z_i|ψ_x> - <ψ_y|Z_i|ψ_y>)²)

This is O(N) quantum evaluations (one statevector per sample) instead of O(N²)
for the standard swap-test QSVM, making it tractable for larger datasets.

CPU-only: uses Qiskit Statevector simulation. No cuQuantum/cupy required.

Behavior:
- Reads all *.pkl / *.parquet files from --data_path (multi-seed directory)
- For each seed: 80% train, 10% val, 10% test stratified split
- StandardScaler -> PCA(n_qubits) -> MinMaxScaler[-1,1] fitted on train only
- Compute projected Pauli-Z feature vectors for all splits (O(N) evals)
- Grid search over gamma x C on val set; report test metrics for best gamma
- Save per-seed metrics_summary.csv and global summary across seeds

Usage:
  python scripts/qsvm_projected_insurance.py \
    --data_path /path/to/20-seeds \
    --data_type_filter data_type9 \
    --output_dir results/projected_kernel \
    --qubits 8 \
    --gamma_values 0.5,1.0,2.0,5.0,10.0 \
    --c_values 0.01,0.1,1,10,100 \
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

from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

from qve import make_bsp, compute_projected_features, projected_kernel_matrix


# -----------------------------------------------------------------------
# Helpers: discovery / loading  (mirrors svm_insurance-multi-seeds.py)
# -----------------------------------------------------------------------

def extract_seed_from_name(path: str) -> Optional[int]:
    """Extract seed integer from filename or parent directory name."""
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
        return (s if s is not None else 10 ** 9, os.path.basename(p))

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
    """Parse embedding string; for PKL/PARQUET typically already arrays."""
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


# -----------------------------------------------------------------------
# Preprocessing pipeline
# -----------------------------------------------------------------------

def preprocess_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    n_qubits: int,
    seed: int,
    normalize_method: str = "trace",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """StandardScaler -> PCA(n_qubits) -> MinMaxScaler[-1,1], fitted on train only."""
    # 1. Standard scaling
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 2. PCA to n_qubits dimensions
    pca = PCA(n_components=n_qubits, random_state=seed)
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p = pca.transform(X_val_s)
    X_test_p = pca.transform(X_test_s)

    # 3. MinMaxScaler to [-1, 1] (required for angle encoding)
    mms = MinMaxScaler(feature_range=(-1, 1))
    X_train_final = mms.fit_transform(X_train_p)
    X_val_final = mms.transform(X_val_p)
    X_test_final = mms.transform(X_test_p)

    return X_train_final, X_val_final, X_test_final


# -----------------------------------------------------------------------
# Plotting helpers
# -----------------------------------------------------------------------

def plot_roc_curves(
    fpr_tpr_auc: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    out_path: str,
    title: str,
):
    plt.figure(figsize=(8, 6))
    for label, (fpr, tpr, auc_val) in fpr_tpr_auc.items():
        plt.plot(fpr, tpr, label=f"{label} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    out_path: str,
    title: str,
):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=9)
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


# -----------------------------------------------------------------------
# Core: projected kernel SVM for one seed file
# -----------------------------------------------------------------------

def run_projected_svm_seed(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_qubits: int,
    gamma_values: List[float],
    c_values: List[float],
    normalize_method: str,
    output_dir: str,
    class_names: List[str],
) -> pd.DataFrame:
    """Run projected-kernel SVM for a single seed.

    Returns a DataFrame with one row per (gamma, C) combination + a 'best' summary row.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ---- 80/10/10 stratified split ----
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    print(f"  Split sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # ---- Preprocessing (fit on train only) ----
    X_train_sc, X_val_sc, X_test_sc = preprocess_splits(
        X_train, X_val, X_test, n_qubits=n_qubits, seed=seed,
        normalize_method=normalize_method,
    )

    # ---- Build BSP circuit & compute projected features (O(N) evals) ----
    print(f"  Building BSP circuit ({n_qubits} qubits)...")
    bsp_qc = make_bsp(n_qubits)

    print(f"  Computing projected features for {len(X_train_sc)} train samples...")
    t0 = time.time()
    feat_train = compute_projected_features(bsp_qc, X_train_sc, n_qubits)
    t_feat_train = time.time() - t0
    print(f"    Train features: {t_feat_train:.1f}s")

    print(f"  Computing projected features for {len(X_val_sc)} val samples...")
    t0 = time.time()
    feat_val = compute_projected_features(bsp_qc, X_val_sc, n_qubits)
    t_feat_val = time.time() - t0
    print(f"    Val features:   {t_feat_val:.1f}s")

    print(f"  Computing projected features for {len(X_test_sc)} test samples...")
    t0 = time.time()
    feat_test = compute_projected_features(bsp_qc, X_test_sc, n_qubits)
    t_feat_test = time.time() - t0
    print(f"    Test features:  {t_feat_test:.1f}s")

    # ---- Grid search over gamma x C ----
    rows = []
    best_val_acc = -1.0
    best_row = None
    best_gamma = gamma_values[0]
    best_c = c_values[0]

    for gamma in gamma_values:
        # Build kernel matrices for this gamma
        K_train = projected_kernel_matrix(feat_train, feat_train, gamma=gamma)
        K_val = projected_kernel_matrix(feat_val, feat_train, gamma=gamma)
        K_test = projected_kernel_matrix(feat_test, feat_train, gamma=gamma)

        for C in c_values:
            print(f"  gamma={gamma}, C={C} ...", end="", flush=True)
            t_train_start = time.time()
            clf = SVC(kernel="precomputed", C=C, probability=True, random_state=seed)
            clf.fit(K_train, y_train)
            t_train_elapsed = time.time() - t_train_start

            # Predictions
            y_train_pred = clf.predict(K_train)
            y_train_proba = clf.predict_proba(K_train)[:, 1]

            t_val_start = time.time()
            y_val_pred = clf.predict(K_val)
            y_val_proba = clf.predict_proba(K_val)[:, 1]
            t_val_elapsed = time.time() - t_val_start

            t_test_start = time.time()
            y_test_pred = clf.predict(K_test)
            y_test_proba = clf.predict_proba(K_test)[:, 1]
            t_test_elapsed = time.time() - t_test_start

            train_acc = float(accuracy_score(y_train, y_train_pred))
            val_acc = float(accuracy_score(y_val, y_val_pred))
            test_acc = float(accuracy_score(y_test, y_test_pred))

            try:
                test_auc = float(roc_auc_score(y_test, y_test_proba))
            except ValueError:
                test_auc = float("nan")

            test_f1 = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=1))

            print(f"  val_acc={val_acc:.4f}, test_acc={test_acc:.4f}, test_auc={test_auc:.4f}")

            row = {
                "kernel": "projected_rbf",
                "gamma": gamma,
                "best_c": C,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "test_accuracy": test_acc,
                "test_auc": test_auc,
                "test_f1": test_f1,
                "train_time_sec": t_train_elapsed,
                "feat_train_time_sec": t_feat_train,
                "feat_val_time_sec": t_feat_val,
                "feat_test_time_sec": t_feat_test,
                "infer_val_time_sec": t_val_elapsed,
                "infer_test_time_sec": t_test_elapsed,
            }
            rows.append(row)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_row = row.copy()
                best_row["kernel"] = "projected_rbf_best"
                best_gamma = gamma
                best_c = C
                # Save best-model confusion matrices and ROC
                _best_clf = clf
                _best_K_train = K_train
                _best_K_val = K_val
                _best_K_test = K_test
                _best_y = {
                    "train": (y_train, y_train_pred, y_train_proba),
                    "val": (y_val, y_val_pred, y_val_proba),
                    "test": (y_test, y_test_pred, y_test_proba),
                }

    # Append best row
    if best_row is not None:
        rows.append(best_row)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(output_dir, "metrics_summary.csv"), index=False)
    print(f"  Saved metrics_summary.csv  (best gamma={best_gamma}, C={best_c})")

    # ---- Save plots for the best gamma/C combo ----
    if best_row is not None:
        # ROC curves
        roc_data = {}
        for split_name, (yt, yp, yproba) in _best_y.items():
            try:
                fpr, tpr, _ = roc_curve(yt, yproba)
                auc_val = roc_auc_score(yt, yproba)
                roc_data[split_name] = (fpr, tpr, auc_val)
            except ValueError:
                pass

        if "val" in roc_data:
            plot_roc_curves(
                {"projected_rbf": roc_data["val"]},
                os.path.join(output_dir, "roc_curves_val.png"),
                f"Seed {seed} — Projected Kernel Val (γ={best_gamma}, C={best_c})",
            )
        if "test" in roc_data:
            plot_roc_curves(
                {"projected_rbf": roc_data["test"]},
                os.path.join(output_dir, "roc_curves_test.png"),
                f"Seed {seed} — Projected Kernel Test (γ={best_gamma}, C={best_c})",
            )

        # Confusion matrices
        for split_name, (yt, ypred, _) in _best_y.items():
            cm = confusion_matrix(yt, ypred)
            plot_confusion_matrix(
                cm,
                class_names,
                os.path.join(output_dir, f"confusion_matrix_{split_name}_projected_rbf.png"),
                f"Seed {seed} — {split_name.upper()} (γ={best_gamma}, C={best_c})",
            )
            pd.DataFrame(
                cm,
                index=[f"true_{c}" for c in class_names],
                columns=[f"pred_{c}" for c in class_names],
            ).to_csv(os.path.join(output_dir, f"confusion_matrix_{split_name}_projected_rbf.csv"))

    return metrics_df


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Projected Quantum Kernel SVM — Insurance (Issue #13, Huang et al. 2021)"
    )
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to 20-seeds directory or a single data file")
    parser.add_argument("--data_type_filter", type=str, default=None,
                        help="Select only files containing this string (e.g. 'data_type9')")
    parser.add_argument("--num_seeds", type=int, default=1,
                        help="Max number of seed files to process (0=all, default: 1)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")
    parser.add_argument("--qubits", type=int, default=8,
                        help="Number of qubits / PCA output dimension (default: 8)")
    parser.add_argument("--gamma_values", type=str, default="0.5,1.0,2.0,5.0,10.0",
                        help="Comma-separated gamma values for RBF kernel (default: 0.5,1.0,2.0,5.0,10.0)")
    parser.add_argument("--c_values", type=str, default="0.01,0.1,1,10,100",
                        help="Comma-separated C values for SVC (default: 0.01,0.1,1,10,100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed fallback if not in filename (default: 42)")
    parser.add_argument("--normalize_method", type=str, default="trace",
                        choices=["trace", "none"],
                        help="Kernel normalisation method — trace or none (default: trace)")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    gamma_values = [float(g) for g in args.gamma_values.split(",")]
    c_values = [float(c) for c in args.c_values.split(",")]
    n_qubits = args.qubits

    print("=" * 80)
    print("Projected Quantum Kernel SVM — Issue #13 (Huang et al. 2021)")
    print(f"  data_path:    {args.data_path}")
    print(f"  filter:       {args.data_type_filter}")
    print(f"  qubits:       {n_qubits}")
    print(f"  gamma_values: {gamma_values}")
    print(f"  c_values:     {c_values}")
    print(f"  normalize:    {args.normalize_method}")
    print("=" * 80)

    files = list_input_files(args.data_path, data_type_filter=args.data_type_filter)
    if not files:
        raise FileNotFoundError(f"No data files found in: {args.data_path}")
    if args.num_seeds > 0:
        files = files[: args.num_seeds]
    print(f"Found {len(files)} seed file(s) to process\n")

    global_rows = []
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

            if global_class_names is None:
                global_class_names = class_names
            elif class_names != global_class_names:
                raise ValueError(
                    f"Class mismatch. Expected: {global_class_names}, Got: {class_names}"
                )

            X = np.stack(df["emb_array"].values).reshape(len(df), -1).astype(np.float32)

            seed_out_dir = os.path.join(args.output_dir, f"seed_{seed}")

            metrics_df = run_projected_svm_seed(
                X=X,
                y=y,
                seed=seed,
                n_qubits=n_qubits,
                gamma_values=gamma_values,
                c_values=c_values,
                normalize_method=args.normalize_method,
                output_dir=seed_out_dir,
                class_names=class_names,
            )

            m = metrics_df.copy()
            m.insert(0, "seed", seed)
            global_rows.append(m)

            summary_rows.append({
                "file": fp,
                "seed_from_filename": seed_from_file,
                "seed_used": seed,
                "samples_total": len(df),
                "status": "OK",
            })

        except Exception as e:
            import traceback
            summary_rows.append({
                "file": fp,
                "seed_from_filename": seed_from_file,
                "seed_used": seed,
                "samples_total": None,
                "status": f"FAIL: {repr(e)}",
            })
            print(f"[ERROR] {repr(e)}")
            traceback.print_exc()

    # ---- Global aggregation ----
    print("\n" + "=" * 80)
    print("AGGREGATING GLOBAL RESULTS")
    print("=" * 80)

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(args.output_dir, "summary_runs.csv"), index=False
    )

    if global_rows:
        global_df = pd.concat(global_rows, ignore_index=True)
        global_df.to_csv(
            os.path.join(args.output_dir, "global_metrics.csv"), index=False
        )

        # Aggregate best rows across seeds
        best_df = global_df[global_df["kernel"] == "projected_rbf_best"].copy()
        if not best_df.empty:
            numeric_cols = best_df.select_dtypes(include=[np.number]).columns.tolist()
            agg_cols = [c for c in numeric_cols if c not in ["seed"]]
            agg = best_df.groupby("kernel", as_index=False)[agg_cols].agg(
                ["mean", "std"]
            )
            agg.columns = ["_".join(col).strip("_") for col in agg.columns.values]
            agg.to_csv(
                os.path.join(args.output_dir, "global_best_summary.csv"), index=False
            )
            print(f"  Best across seeds (mean ± std):")
            for col in ["test_accuracy_mean", "test_auc_mean", "test_f1_mean"]:
                if col in agg.columns:
                    std_col = col.replace("_mean", "_std")
                    std_val = agg[std_col].iloc[0] if std_col in agg.columns else float("nan")
                    print(f"    {col}: {agg[col].iloc[0]:.4f} ± {std_val:.4f}")

    print("\n" + "=" * 80)
    print("DONE")
    print(f"Outputs written to: {args.output_dir}")
    print(f"  Per-seed results: {args.output_dir}/seed_*/")
    print(f"  Global summary:   {args.output_dir}/global_metrics.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
