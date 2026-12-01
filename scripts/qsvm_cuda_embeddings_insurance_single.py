"""
QSVM Insurance Classification (80/10/10 train/val/test split, single seed)
============================================================================

Behavior:
- Reads a single .pkl file
- Performs 80% train, 10% val, 10% test split
- Trains QSVM with quantum kernel on train set
- Evaluates on validation set (for hyperparameter selection)
- Evaluates on test set (for final unbiased performance)
- Records training and inference times
- Uses MPI for distributed processing and CUDA for GPU acceleration

Outputs:
- metrics_summary.csv (train/val/test metrics + timing)
- confusion_matrix_<split>.png/csv
- qsvm_model_<qubits>qubits.pkl
- timing_breakdown.csv

Usage:
mpirun -np 4 python scripts/qsvm_cuda_embeddings_insurance_single.py \
  --data_path /path/to/data_type6_insurance_seed1.pkl \
  --output_dir Results/qsvm_insurance_seed1 \
  --qubits 2 \
  --seed 42
"""

import os
os.environ["CUQUANTUM_LOG_LEVEL"] = "OFF"

import sys
import time
import argparse
from typing import Tuple, List

import numpy as np
import pandas as pd
import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from mpi4py import MPI

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from cuquantum.cutensornet import Network, NetworkOptions, CircuitToEinsum
from cupy.cuda.runtime import getDeviceCount

from itertools import combinations, product

# Add parent directory to path for qve imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qve.core import clear_angle_caches

from qve import (
    set_seed,
    data_prepare_cv,
    make_bsp,
    build_qsvm_qc,
    data_partition,
    data_to_operand,
    operand_to_amp,
    get_kernel_matrix
)


# -----------------------------
# Helpers: loading
# -----------------------------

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


def rbf_kernel(x1, x2, gamma= 1.0):
    x1_sq = np.sum(x1**2, axis=1)[:, None]
    x2_sq = np.sum(x2**2, axis=1)[None, :]
    dist2 = x1_sq + x2_sq - 2 * x1 @x2.T
    return np.exp(-gamma*dist2)

# -----------------------------
# QSVM Training / Evaluation
# -----------------------------

def run_qsvm_splits(
    X: np.ndarray,
    y: np.ndarray,
    n_qubits: int,
    seed: int,
    device_id: int,
    comm_mpi,
    rank: int,
    size: int,
    class_names: List[str]
):
    """
    80/10/10 train/val/test split for QSVM.

    Returns metrics dict with train/val/test results + timing.
    """
    # Split: 80% train, 20% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    # Split temp: 50% val, 50% test (10% each of original)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    if rank == 0:
        print(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Apply PCA and scaling
    clear_angle_caches()   # angle caches of the previous seed or data set are not needed any more
    data_train, data_val = data_prepare_cv(n_qubits, X_train, X_val)
    data_train_full, data_test = data_prepare_cv(n_qubits, X_train, X_test)

    if rank == 0:
        print(f"After PCA ({n_qubits} components) + Scaling")

    start_time = time.time()

    # Build index lists for kernel computation
    list_train = list(combinations(range(1, len(data_train) + 1), 2))
    list_val = list(product(range(1, len(data_val) + 1), range(1, len(data_train) + 1)))
    list_test = list(product(range(1, len(data_test) + 1), range(1, len(data_train_full) + 1)))

    # Partition for distributed processing
    list_train_partition = data_partition(list_train, size, rank)
    list_val_partition = data_partition(list_val, size, rank)
    list_test_partition = data_partition(list_test, size, rank)

    if rank == 0:
        print(f"Building quantum circuit...")
    t0 = time.time()
    bsp_qc = make_bsp(n_qubits)
    circuit = build_qsvm_qc(bsp_qc, n_qubits, data_train[0], data_train[0])
    converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')
    a = str(0).zfill(n_qubits)
    exp, oper = converter.amplitude(a)
    circuit_time = time.time() - t0
    if rank == 0:
        print(f"  Circuit build time: {circuit_time:.2f}s")

    if rank == 0:
        print(f"Computing operands...")
    t0 = time.time()
    oper_train = data_to_operand(n_qubits, oper, data_train, data_train, list_train_partition)
    oper_val = data_to_operand(n_qubits, oper, data_val, data_train, list_val_partition)
    # For test, use full training data
    oper_train_full = data_to_operand(n_qubits, oper, data_train_full, data_train_full,
                                      data_partition(list(combinations(range(1, len(data_train_full) + 1), 2)), size, rank))
    oper_test = data_to_operand(n_qubits, oper, data_test, data_train_full, list_test_partition)
    operand_time = time.time() - t0
    if rank == 0:
        print(f"  Operand computation time: {operand_time:.2f}s")

    if rank == 0:
        print(f"Setting up tensor network...")
    t0 = time.time()
    options = NetworkOptions(blocking="auto", device_id=device_id)
    network = Network(exp, *oper, options=options)
    path, info = network.contract_path()
    network.autotune(iterations=20)
    path_time = time.time() - t0
    if rank == 0:
        print(f"  Path optimization time: {path_time:.2f}s")

    if rank == 0:
        print(f"Computing amplitudes...")
    t0 = time.time()
    # Train kernel
    amp_train = operand_to_amp(oper_train, network)
    amp_data_train = comm_mpi.gather(cp.array(amp_train), root=0)

    # Val kernel
    amp_val = operand_to_amp(oper_val, network)
    amp_data_val = comm_mpi.gather(cp.array(amp_val), root=0)

    # Test kernel (with full training data)
    amp_train_full = operand_to_amp(oper_train_full, network)
    amp_data_train_full = comm_mpi.gather(cp.array(amp_train_full), root=0)

    amp_test = operand_to_amp(oper_test, network)
    amp_data_test = comm_mpi.gather(cp.array(amp_test), root=0)

    amplitude_time = time.time() - t0
    if rank == 0:
        print(f"  Amplitude computation time: {amplitude_time:.2f}s")

    results = None
    if rank == 0:
        print("Building kernel matrices...")

        #kq_train = get_kernel_matrix(data_train, data_train, amp_data_train, list_train, mode='train')
        #kq_val = get_kernel_matrix(data_val, data_train, amp_data_val, list_val)
        #kq_train_full = get_kernel_matrix(data_train_full, data_train_full, amp_data_train_full,
        #                                     list(combinations(range(1, len(data_train_full) + 1), 2)), mode='train')
        #kq_test = get_kernel_matrix(data_test, data_train_full, amp_data_test, list_test)
        #gamma = 1
        #kr_train = rbf_kernel(data_train, data_train, gamma=gamma)
        #kr_val = rbf_kernel(data_val, data_train, gamma=gamma)
        #kr_train_full = rbf_kernel(data_train_full, data_train_full, gamma=gamma)
        #kr_test = rbf_kernel(data_test, data_train_full, gamma=gamma)

        #def normalize(k):
        #    d = np.sqrt(np.outer(np.diag(k), np.diag(k)))
        #    return k/(d+1e-12)

        #kq_train, kr_train = normalize(kq_train), normalize(kr_train)
        #kq_val, kr_val = normalize(kq_val), normalize(kr_val)
        #kq_train_full, kr_train_fill = normalize(kq_train_full), normalize(kr_train_full)
        #kq_test, kr_test = normalize(kq_test), normalize(kr_test)

        # now, we prepare the hybrid kernel
        #alpha = 0.5
        #def forming_hybrid_kernelmatrix(k1, k2, alpha):
        #    return alpha* k1 + (1-alpha) * k2

        #kernel_train = forming_hybrid_kernelmatrix(kq_train, kr_train, alpha=alpha)
        #kernel_val = forming_hybrid_kernelmatrix(kq_val, kr_val, alpha=alpha)
        #kernel_train_full = forming_hybrid_kernelmatrix(kq_train_full, kr_train_full, alpha=alpha)
        #kernel_test = forming_hybrid_kernelmatrix(kq_test, kr_test, alpha=alpha)




        kernel_train = get_kernel_matrix(data_train, data_train, amp_data_train, list_train, mode='train')
        kernel_val = get_kernel_matrix(data_val, data_train, amp_data_val, list_val)
        kernel_train_full = get_kernel_matrix(data_train_full, data_train_full, amp_data_train_full,
                                              list(combinations(range(1, len(data_train_full) + 1), 2)), mode='train')
        kernel_test = get_kernel_matrix(data_test, data_train_full, amp_data_test, list_test)

        # Training
        print("Training QSVM...")
        t_train_start = time.time()
        svc = SVC(kernel="precomputed", probability=True, random_state=seed)
        svc.fit(kernel_train, y_train)
        train_time = time.time() - t_train_start
        print(f"  Training time: {train_time:.2f}s")

        # Train set evaluation
        t_infer_train = time.time()
        y_train_pred = svc.predict(kernel_train)
        y_train_proba = svc.predict_proba(kernel_train)[:, 1]
        infer_train_time = time.time() - t_infer_train

        # Val set evaluation
        t_infer_val = time.time()
        y_val_pred = svc.predict(kernel_val)
        y_val_proba = svc.predict_proba(kernel_val)[:, 1]
        infer_val_time = time.time() - t_infer_val

        # Test set evaluation (retrain on full train for final test)
        print("Retraining on full train for test evaluation...")
        svc_full = SVC(kernel="precomputed", probability=True, random_state=seed)
        svc_full.fit(kernel_train_full, y_train)

        t_infer_test = time.time()
        y_test_pred = svc_full.predict(kernel_test)
        y_test_proba = svc_full.predict_proba(kernel_test)[:, 1]
        infer_test_time = time.time() - t_infer_test

        total_time = time.time() - start_time

        # Compute metrics
        def compute_metrics(y_true, y_pred, y_proba, prefix):
            return {
                f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
                f"{prefix}_precision": float(precision_score(y_true, y_pred)),
                f"{prefix}_recall": float(recall_score(y_true, y_pred)),
                f"{prefix}_f1": float(f1_score(y_true, y_pred)),
                f"{prefix}_auc": float(roc_auc_score(y_true, y_proba)),
            }

        results = {}
        results.update(compute_metrics(y_train, y_train_pred, y_train_proba, "train"))
        results.update(compute_metrics(y_val, y_val_pred, y_val_proba, "val"))
        results.update(compute_metrics(y_test, y_test_pred, y_test_proba, "test"))

        results["train_time_sec"] = train_time
        results["infer_train_time_sec"] = infer_train_time
        results["infer_val_time_sec"] = infer_val_time
        results["infer_test_time_sec"] = infer_test_time
        results["total_time_sec"] = total_time
        results["circuit_time_sec"] = circuit_time
        results["operand_time_sec"] = operand_time
        results["path_time_sec"] = path_time
        results["amplitude_time_sec"] = amplitude_time

        # Confusion matrices
        cm_train = confusion_matrix(y_train, y_train_pred)
        cm_val = confusion_matrix(y_val, y_val_pred)
        cm_test = confusion_matrix(y_test, y_test_pred)

        results["confusion_matrices"] = {
            "train": cm_train,
            "val": cm_val,
            "test": cm_test
        }
        results["model"] = svc_full

        # Print results
        print("\n" + "=" * 80)
        print("RESULTS")
        print("=" * 80)
        print(f"Train - Acc: {results['train_accuracy']:.4f}, AUC: {results['train_auc']:.4f}")
        print(f"Val   - Acc: {results['val_accuracy']:.4f}, AUC: {results['val_auc']:.4f}")
        print(f"Test  - Acc: {results['test_accuracy']:.4f}, AUC: {results['test_auc']:.4f}, F1: {results['test_f1']:.4f}")
        print(f"Total Time: {total_time:.2f}s")
        print("=" * 80)

    return results


def save_outputs(out_dir, results, n_qubits, class_names):
    """Save outputs."""
    os.makedirs(out_dir, exist_ok=True)

    # Metrics CSV
    metrics_dict = {k: v for k, v in results.items()
                   if k not in ["confusion_matrices", "model"]}
    pd.DataFrame([metrics_dict]).to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    print(f"Saved: {out_dir}/metrics_summary.csv")

    # Timing breakdown CSV
    timing_dict = {k: v for k, v in results.items() if "time" in k}
    pd.DataFrame([timing_dict]).to_csv(os.path.join(out_dir, "timing_breakdown.csv"), index=False)
    print(f"Saved: {out_dir}/timing_breakdown.csv")

    # Confusion matrices
    for split, cm in results["confusion_matrices"].items():
        cm_path = os.path.join(out_dir, f"confusion_matrix_{split}.png")
        plot_confusion_matrix(cm, class_names, cm_path, f"{split.upper()} - {n_qubits} Qubits")
        pd.DataFrame(cm,
                    index=[f"true_{c}" for c in class_names],
                    columns=[f"pred_{c}" for c in class_names]
        ).to_csv(os.path.join(out_dir, f"confusion_matrix_{split}.csv"))

    # Save model
    model_path = os.path.join(out_dir, f"qsvm_model_{n_qubits}qubits.pkl")
    joblib.dump(results["model"], model_path)
    print(f"Saved: {model_path}")


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="QSVM Insurance Classification (80/10/10 split, single seed)")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to a single .pkl file")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")
    parser.add_argument("--qubits", type=int, default=2,
                        help="Number of qubits (PCA components)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to use (default: all)")

    args = parser.parse_args()

    # MPI setup
    comm_mpi = MPI.COMM_WORLD
    rank = comm_mpi.Get_rank()
    size = comm_mpi.Get_size()
    device_id = rank % getDeviceCount()
    cp.cuda.Device(device_id).use()

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        print("=" * 80)
        print("QSVM INSURANCE CLASSIFICATION - SINGLE SEED")
        print("=" * 80)
        print(f"Data file: {args.data_path}")
        print(f"Output directory: {args.output_dir}")
        print(f"Random seed: {args.seed}")
        print(f"Qubits: {args.qubits}")
        print(f"MPI size: {size}")
        print(f"GPU count: {getDeviceCount()}")
        print("=" * 80)

        if not os.path.isfile(args.data_path):
            raise FileNotFoundError(f"Data file not found: {args.data_path}")

        print("\nLoading data...")
        df, fmt = load_data(args.data_path)
        print(f"Loaded {len(df)} samples ({fmt} format)")

        df = process_embeddings(df, fmt)
        insurance_col = get_insurance_column(df)
        df = df[[insurance_col, "emb_array"]].dropna(subset=[insurance_col, "emb_array"]).copy()
        print(f"After cleaning: {len(df)} samples")

        le = LabelEncoder()
        y = le.fit_transform(df[insurance_col].astype(str).values)
        class_names = le.classes_.tolist()

        if len(class_names) != 2:
            raise ValueError(f"Binary classification expected. Found {len(class_names)}: {class_names}")

        print(f"Classes: {class_names}")
        print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")

        X = np.stack(df["emb_array"].values).reshape(len(df), -1).astype(np.float32)
        print(f"Feature shape: {X.shape}")

        # Subsample if max_samples specified
        if args.max_samples is not None and args.max_samples < len(X):
            print(f"Subsampling from {len(X)} to {args.max_samples} samples")
            indices = np.random.RandomState(args.seed).permutation(len(X))[:args.max_samples]
            X = X[indices]
            y = y[indices]
    else:
        X, y, class_names = None, None, None

    # Broadcast
    X = comm_mpi.bcast(X, root=0)
    y = comm_mpi.bcast(y, root=0)
    class_names = comm_mpi.bcast(class_names, root=0)

    # Train
    if rank == 0:
        print("\n" + "=" * 80)
        print("TRAINING QSVM")
        print("=" * 80)

    results = run_qsvm_splits(X, y, args.qubits, args.seed, device_id, comm_mpi, rank, size, class_names)

    if rank == 0:
        print("\nSaving results...")
        save_outputs(args.output_dir, results, args.qubits, class_names)

        print("\n" + "=" * 80)
        print("DONE")
        print(f"Outputs saved to: {args.output_dir}")
        print("=" * 80)


if __name__ == "__main__":
    main()
