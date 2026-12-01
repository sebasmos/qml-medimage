"""
QSVM Gender Classification Pipeline
====================================
Simple 80/20 holdout split for gender prediction from chest X-ray embeddings.
Based on the QuantumVE paper methodology.

Usage:
    python scripts/qsvm_cuda_embeddings_gender.py --qubits 2 --data_path data-cleaned/data_type4.pkl
"""

import os
os.environ["CUQUANTUM_LOG_LEVEL"] = "OFF"

import sys
import time
import pickle
import argparse

import numpy as np
import pandas as pd
import cupy as cp
import matplotlib.pyplot as plt
import joblib
from tabulate import tabulate
from memory_profiler import memory_usage
from mpi4py import MPI

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from cuquantum.cutensornet import Network, NetworkOptions, CircuitToEinsum
from cupy.cuda.runtime import getDeviceCount

from itertools import combinations, product

# Add parent directory to path for qve imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


def parse_embedding(x):
    """
    Parse embedding - handles both string and array formats.
    Based on notebook SVM.ipynb logic for correct parsing.
    """
    # If already an array/list, convert directly
    if not isinstance(x, str):
        return np.array(x, dtype=np.float32)

    # x is a string like "[[[ -3.95e+00 -2.97e+00 ... ] ... ]]"
    s = x.replace('\n', ' ')           # remove newlines
    s = s.replace('[', ' ').replace(']', ' ')  # remove brackets

    tokens = s.split()                 # split by spaces

    nums = []
    for t in tokens:
        if t == '...':
            continue  # skip ellipsis if present
        try:
            nums.append(float(t))
        except ValueError:
            # ignore anything that's not a number
            pass

    return np.array(nums, dtype=np.float32)


def load_gender_data(data_path, test_size=0.2, random_state=42):
    """
    Load and preprocess gender classification data.
    Supports pickle and parquet formats.

    Returns:
        X_train, X_test: Feature arrays (flattened embeddings)
        y_train, y_test: Binary labels (0=F, 1=M)
    """
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    print(f"Loading data from: {data_path}")

    # Detect file format and load accordingly
    if data_path.endswith('.pkl') or data_path.endswith('.pickle'):
        df = pd.read_pickle(data_path)
        file_format = "PICKLE"
    elif data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
        file_format = "PARQUET"
    else:
        df = pd.read_csv(data_path)
        file_format = "CSV"

    print(f"[DEBUG] File format: {file_format}")
    print(f"[DEBUG] Initial DataFrame shape: {df.shape}")
    print(f"[DEBUG] Columns available: {list(df.columns)[:15]}...")
    print(f"[DEBUG] Total samples loaded: {len(df)}")

    # Check embedding column
    print("\n[DEBUG] Checking 'embedding' column...")
    first_emb = df['embedding'].iloc[0]
    print(f"[DEBUG] First embedding type: {type(first_emb)}")

    # Handle different formats
    if file_format in ("PICKLE", "PARQUET"):
        # Pickle/Parquet preserve numpy arrays directly
        print(f"[DEBUG] {file_format}: embedding is already numpy array")
        print(f"[DEBUG] First embedding shape: {first_emb.shape}")
        print(f"[DEBUG] First embedding dtype: {first_emb.dtype}")
        print(f"[DEBUG] First 5 values (flattened): {first_emb.flatten()[:5]}")

        # Flatten embeddings directly
        df["emb_array"] = df["embedding"].apply(lambda x: np.array(x, dtype=np.float32))
    else:
        print(f"[DEBUG] First embedding raw value (first 100 chars): {str(first_emb)[:100]}")

        df["emb_array"] = df["embedding"].apply(parse_embedding)

        print(f"\n[DEBUG] After parsing:")
        print(f"[DEBUG] First parsed embedding shape: {df['emb_array'].iloc[0].shape}")
        print(f"[DEBUG] First parsed embedding values (first 5): {df['emb_array'].iloc[0][:5]}")

    # Stack embeddings into feature matrix (flatten each embedding)
    print("\n[DEBUG] Stacking embeddings into feature matrix...")
    X = np.stack(df["emb_array"].apply(lambda a: a.ravel()).values)
    print(f"[DEBUG] Feature matrix X shape: {X.shape}")
    print(f"[DEBUG] Feature matrix dtype: {X.dtype}")
    print(f"[DEBUG] Sample feature values (first row, first 5 values): {X[0, :5]}")

    # Keep only relevant columns and drop NaN
    print("\n[DEBUG] Filtering for gender and embedding columns...")
    df_filtered = df[["gender", "emb_array"]].dropna(subset=["gender", "emb_array"])
    print(f"[DEBUG] After dropna: {len(df_filtered)} samples (dropped {len(df) - len(df_filtered)})")

    # Encode gender labels
    print("\n[DEBUG] Encoding gender labels...")
    le = LabelEncoder()
    y = le.fit_transform(df_filtered['gender'].astype(str).values)
    print(f"[DEBUG] Classes: {le.classes_} -> {list(range(len(le.classes_)))}")
    print(f"[DEBUG] Gender distribution: {dict(zip(le.classes_, np.bincount(y)))}")

    # Update X to match filtered df
    X = np.stack(df_filtered["emb_array"].apply(lambda a: a.ravel()).values)
    print(f"[DEBUG] Final feature matrix X shape: {X.shape}")

    # Train/test split (80/20)
    print("\n[DEBUG] Performing train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\n[DEBUG] Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"[DEBUG] X_train shape: {X_train.shape}")
    print(f"[DEBUG] X_test shape: {X_test.shape}")
    print(f"[DEBUG] y_train shape: {y_train.shape}")
    print(f"[DEBUG] y_test shape: {y_test.shape}")
    print(f"[DEBUG] Train distribution: {np.bincount(y_train)}")
    print(f"[DEBUG] Test distribution: {np.bincount(y_test)}")
    print("=" * 60)

    return X_train, X_test, y_train, y_test, le


def compute_kernel_block(dtest, dtrain, n_dim, device_id):
    """Compute the kernel matrix for test data against training data."""
    kernel_indices = list(product(range(1, len(dtest)+1), range(1, len(dtrain)+1)))

    bsp_qc = make_bsp(n_dim)
    circuit = build_qsvm_qc(bsp_qc, n_dim, dtrain[0], dtrain[0])
    converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')

    a = str(0).zfill(n_dim)
    exp, oper = converter.amplitude(a)

    oper_test = data_to_operand(n_dim, oper, dtest, dtrain, kernel_indices)

    network = Network(exp, *oper, options=NetworkOptions(blocking="auto", device_id=device_id))
    network.contract_path()

    amp_test = operand_to_amp(oper_test, network)
    amp_test = cp.asnumpy(cp.array(amp_test))

    kernel = get_kernel_matrix(dtest, dtrain, [amp_test], kernel_indices)
    return kernel


def run_qsvm_gender(data_train, data_test, y_train, y_test, n_dim, device_id,
                    comm_mpi, rank, size, config):
    """
    Run QSVM for binary gender classification with simple holdout split.
    """
    start_time = time.time()

    # Build index lists for kernel computation
    list_train = list(combinations(range(1, len(data_train) + 1), 2))
    list_test = list(product(range(1, len(data_test) + 1), range(1, len(data_train) + 1)))

    # Partition for distributed processing
    list_train_partition = data_partition(list_train, size, rank)
    list_test_partition = data_partition(list_test, size, rank)

    print(f"[Rank {rank}] Building quantum circuit...")
    t0 = time.time()
    bsp_qc = make_bsp(n_dim)
    circuit = build_qsvm_qc(bsp_qc, n_dim, data_train[0], data_train[0])
    converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')
    a = str(0).zfill(n_dim)
    exp, oper = converter.amplitude(a)
    circuit_time = round(time.time() - t0, 3)
    print(f"[Rank {rank}] Circuit build time: {circuit_time}s")

    print(f"[Rank {rank}] Computing operands...")
    t0 = time.time()
    oper_train = data_to_operand(n_dim, oper, data_train, data_train, list_train_partition)
    oper_test = data_to_operand(n_dim, oper, data_test, data_train, list_test_partition)
    operand_time = round(time.time() - t0, 3)
    print(f"[Rank {rank}] Operand computation time: {operand_time}s")

    print(f"[Rank {rank}] Setting up tensor network...")
    t0 = time.time()
    options = NetworkOptions(blocking="auto", device_id=device_id)
    network = Network(exp, *oper, options=options)
    path, info = network.contract_path()
    network.autotune(iterations=20)
    path_time = round(time.time() - t0, 3)
    print(f"[Rank {rank}] Path optimization time: {path_time}s")

    print(f"[Rank {rank}] Computing amplitudes...")
    t0 = time.time()
    oper_data = oper_train + oper_test
    amp_list = operand_to_amp(oper_data, network)
    amp_train = cp.array(amp_list[:len(oper_train)])
    amp_test_arr = cp.array(amp_list[len(oper_train):])

    # Gather results from all ranks
    amp_data_train = comm_mpi.gather(amp_train, root=0)
    amp_data_test = comm_mpi.gather(amp_test_arr, root=0)
    amplitude_time = round(time.time() - t0, 3)
    print(f"[Rank {rank}] Amplitude computation time: {amplitude_time}s")

    if rank == 0:
        print("\n" + "="*60)
        print("BUILDING KERNEL MATRICES AND TRAINING SVM")
        print("="*60)

        # Build kernel matrices
        kernel_train = get_kernel_matrix(data_train, data_train, amp_data_train, list_train, mode='train')
        kernel_test = get_kernel_matrix(data_test, data_train, amp_data_test, list_test)

        print(f"Kernel train shape: {kernel_train.shape}")
        print(f"Kernel test shape: {kernel_test.shape}")

        # Train SVM
        def train_model():
            svc = SVC(kernel="precomputed", probability=True)
            svc.fit(kernel_train, y_train)
            return svc

        mem_usage, trained_svc = memory_usage((train_model, ()), interval=0.1, retval=True)

        end_time = time.time()
        total_time = end_time - start_time
        peak_memory = max(mem_usage)

        # Evaluate
        y_pred = trained_svc.predict(kernel_test)
        y_probs = trained_svc.predict_proba(kernel_test)

        acc_train = trained_svc.score(kernel_train, y_train)
        acc_test = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='binary')
        f1 = f1_score(y_test, y_pred, average='binary')
        auc = roc_auc_score(y_test, y_probs[:, 1])

        # Results
        results = {
            "n_qubits": n_dim,
            "train_size": len(data_train),
            "test_size": len(data_test),
            "train_acc": round(acc_train, 4),
            "test_acc": round(acc_test, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "auc": round(auc, 4),
            "total_time_s": round(total_time, 2),
            "peak_memory_mb": round(peak_memory, 2)
        }

        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        print(tabulate([results], headers="keys", tablefmt="grid"))

        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Female', 'Male']))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Female', 'Male'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f"Gender Classification - {n_dim} Qubits")

        cm_path = os.path.join(config["output_dir"], f"confusion_matrix_{n_dim}qubits.png")
        plt.savefig(cm_path)
        print(f"\nConfusion matrix saved to: {cm_path}")
        plt.close()

        # Save model
        model_path = os.path.join(config["output_dir"], f"qsvm_gender_{n_dim}qubits.pkl")
        joblib.dump(trained_svc, model_path)
        print(f"Model saved to: {model_path}")

        # Save results CSV
        results_df = pd.DataFrame([results])
        results_path = os.path.join(config["output_dir"], "results.csv")
        results_df.to_csv(results_path, mode='a', header=not os.path.exists(results_path), index=False)
        print(f"Results saved to: {results_path}")

        # Save processed data for reproducibility
        np.savez(
            os.path.join(config["output_dir"], f"processed_data_{n_dim}qubits.npz"),
            train_data=data_train,
            test_data=data_test,
            train_labels=y_train,
            test_labels=y_test
        )

        return results

    return None


def main():
    parser = argparse.ArgumentParser(description="QSVM Gender Classification from CXR Embeddings")
    parser.add_argument("--data_path", type=str, default="data-cleaned/data_type4.pkl",
                        help="Path to data file (pickle or parquet format)")
    parser.add_argument("--output_dir", type=str, default="experiments/gender_qsvm",
                        help="Directory to save results")
    parser.add_argument("--qubits", type=int, default=2,
                        help="Number of qubits (PCA components)")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Test set proportion (default: 0.2 for 80/20 split)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    config = vars(args)

    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    config["output_dir"] = args.output_dir

    # Set seed for reproducibility
    set_seed(args.seed)

    # MPI setup
    comm_mpi = MPI.COMM_WORLD
    rank = comm_mpi.Get_rank()
    size = comm_mpi.Get_size()
    device_id = rank % getDeviceCount()
    cp.cuda.Device(device_id).use()

    if rank == 0:
        print("="*60)
        print("QSVM GENDER CLASSIFICATION PIPELINE")
        print("="*60)
        print(f"Data path: {args.data_path}")
        print(f"Output dir: {args.output_dir}")
        print(f"Qubits: {args.qubits}")
        print(f"Test size: {args.test_size}")
        print(f"Seed: {args.seed}")
        print(f"MPI size: {size}")
        print(f"GPU count: {getDeviceCount()}")
        print("="*60)

    # Load data
    if rank == 0:
        X_train, X_test, y_train, y_test, label_encoder = load_gender_data(
            args.data_path,
            test_size=args.test_size,
            random_state=args.seed
        )
    else:
        X_train, X_test, y_train, y_test = None, None, None, None

    # Broadcast data to all ranks
    X_train = comm_mpi.bcast(X_train, root=0)
    X_test = comm_mpi.bcast(X_test, root=0)
    y_train = comm_mpi.bcast(y_train, root=0)
    y_test = comm_mpi.bcast(y_test, root=0)

    # Apply PCA and scaling (reduce to n_qubits dimensions)
    if rank == 0:
        print("\n" + "=" * 60)
        print("APPLYING PCA AND SCALING")
        print("=" * 60)
        print(f"[DEBUG] Input X_train shape before PCA: {X_train.shape}")
        print(f"[DEBUG] Input X_test shape before PCA: {X_test.shape}")
        print(f"[DEBUG] Reducing {X_train.shape[1]} features -> {args.qubits} qubits (PCA components)")

    data_train, data_test = data_prepare_cv(args.qubits, X_train, X_test)

    if rank == 0:
        print(f"\n[DEBUG] After PCA + Scaling:")
        print(f"[DEBUG] data_train shape: {data_train.shape}")
        print(f"[DEBUG] data_test shape: {data_test.shape}")
        print(f"[DEBUG] data_train dtype: {data_train.dtype}")
        print(f"[DEBUG] data_train sample values (first row): {data_train[0]}")
        print(f"[DEBUG] data_train value range: [{data_train.min():.4f}, {data_train.max():.4f}]")
        print("=" * 60)

    # Run QSVM
    results = run_qsvm_gender(
        data_train, data_test, y_train, y_test,
        args.qubits, device_id, comm_mpi, rank, size, config
    )

    if rank == 0:
        print("\n" + "="*60)
        print("PIPELINE COMPLETE")
        print("="*60)


if __name__ == "__main__":
    main()
