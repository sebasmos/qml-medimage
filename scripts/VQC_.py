"""
VQC Insurance Classification (80/10/10 train/val/test split, multi-seed)
=========================================================================

Variational Quantum Classifier using amplitude encoding + configurable ansatz (RealAmplitudes/EfficientSU2).
Uses StatevectorEstimator (CPU) for simulation, COBYLA optimizer for training.

Behavior:
- Reads all *.pkl files from --data_path directory (multi-seed)
- For each seed: 80% train, 10% val, 10% test split
- Trains VQC with COBYLA optimizer on train set
- Evaluates on train/val/test sets
- Records training and inference times
- Aggregates results across all seeds

Per-seed outputs:
- metrics_summary.csv (train/val/test metrics + timing)
- confusion_matrix_<split>.png / .csv
- convergence_plot.png (training loss curve)
- vqc_weights.npy (optimized ansatz parameters)
- samples_<split>.pkl
- dataset_info.json

Global outputs:
- metrics_over_seeds.csv (mean/std across seeds)
- timing_summary.csv
- confusion_matrix_global_test.png / .csv
- summary_runs.csv

Usage:
python scripts/VQC_.py \
  --data_path /path/to/data_type6 \
  --output_dir Results/vqc_80_10_10 \
  --pca_features 8 \
  --seed 42

Single file mode:
python scripts/VQC_.py \
  --data_path /path/to/data.pkl \
  --output_dir Results/vqc_single \
  --pca_features 8 \
  --single_mode
"""

import os
import sys
import time
import re
import json
import argparse
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score, recall_score,
    roc_auc_score, confusion_matrix
)

from qiskit import QuantumCircuit
from qiskit.circuit.library import EfficientSU2, RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator as Estimator

# Add parent directory to path for qve imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qve import set_seed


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
# Amplitude encoding helpers
# -----------------------------

def amplitude_normalization(data: np.ndarray, target_dim: int) -> np.ndarray:
    """Normalize dataset rows for amplitude encoding and pad with zeros if necessary."""
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized_dataset = data / norms

    padded = np.zeros((len(normalized_dataset), target_dim))
    padded[:, :normalized_dataset.shape[1]] = normalized_dataset

    return padded


# -----------------------------
# VQC Forward Pass & Training
# -----------------------------

def forward(
    input_data: np.ndarray,
    weight_params: np.ndarray,
    estimator: Estimator,
    observable: SparsePauliOp,
    ansatz: QuantumCircuit,
    n_qubits: int,
) -> np.ndarray:
    """
    Forward pass for amplitude encoding using initialize.
    Each sample is loaded as a quantum state, followed by the trainable ansatz.
    Returns expectation values of the observable.
    """
    pubs = []
    for sample in input_data:
        amplitudes = sample / np.linalg.norm(sample)
        qc = QuantumCircuit(n_qubits)
        qc.initialize(amplitudes, range(n_qubits))
        qc.compose(ansatz, inplace=True)
        pubs.append((qc, observable, weight_params))

    job = estimator.run(pubs)
    result = job.result()
    predictions = [res.data.evs for res in result]

    return np.array(predictions).reshape(-1)


# -----------------------------
# VQC Training / Evaluation
# -----------------------------

def run_vqc(
    X: np.ndarray,
    y: np.ndarray,
    pca_features: int,
    seed: int,
    class_names: List[str],
    maxiter: int,
    num_epochs: int,
    num_batch: int,
    reps: int,
    ansatz_name: str = "RealAmplitudes",
    entanglement: str = "circular",
):
    """
    80/10/10 train/val/test split for VQC.
    Returns metrics dict with train/val/test results + timing.
    """
    from scipy.optimize import minimize

    set_seed(seed)
    indices = np.arange(len(X))

    # Split: 80% train, 20% temp
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, indices, test_size=0.2, stratify=y, random_state=seed
    )

    # Split temp: 50% val, 50% test (10% each of original)
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    print(f"  Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # PCA and scaling
    if pca_features > 0:
        print(f"  Applying StandardScaler + PCA({pca_features})...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        pca = PCA(n_components=pca_features)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_val_pca = pca.transform(X_val_scaled)
        X_test_pca = pca.transform(X_test_scaled)
    else:
        X_train_pca = X_train.copy()
        X_val_pca = X_val.copy()
        X_test_pca = X_test.copy()

    # Amplitude encoding preparation
    num_features = X_train_pca.shape[1]
    n_qubits = int(np.ceil(np.log2(num_features)))
    if n_qubits < 1:
        n_qubits = 1
    dim_target = 2 ** n_qubits

    print(f"  Features: {num_features} -> Qubits: {n_qubits} (dim_target={dim_target})")

    X_train_enc = amplitude_normalization(X_train_pca, dim_target)
    X_val_enc = amplitude_normalization(X_val_pca, dim_target)
    X_test_enc = amplitude_normalization(X_test_pca, dim_target)

    # Map labels to {-1, +1} for VQC
    y_train_vqc = y_train.copy().astype(np.float64)
    y_train_vqc[y_train_vqc == 0] = -1.0
    y_val_vqc = y_val.copy().astype(np.float64)
    y_val_vqc[y_val_vqc == 0] = -1.0
    y_test_vqc = y_test.copy().astype(np.float64)
    y_test_vqc[y_test_vqc == 0] = -1.0

    # Build quantum circuit
    AnsatzClass = RealAmplitudes if ansatz_name == "RealAmplitudes" else EfficientSU2
    ansatz = AnsatzClass(num_qubits=n_qubits, reps=reps, entanglement=entanglement)
    observable = SparsePauliOp.from_list([("Z" * n_qubits, 1)])
    estimator = Estimator()

    # Training
    start_time = time.time()
    objective_func_vals = []
    weight_params = np.random.uniform(-0.15, 0.15, len(ansatz.parameters))
    batch_size = int(len(X_train_enc) / num_batch) if num_batch > 0 else len(X_train_enc)
    num_samples = len(X_train_enc)

    print(f"  Training: {num_samples} samples, {num_batch} batch(es), {num_epochs} epoch(s), maxiter={maxiter}")

    for epoch in range(num_epochs):
        for batch_idx in range((num_samples - 1) // batch_size + 1):
            start_i = batch_idx * batch_size
            end_i = min(start_i + batch_size, num_samples)

            X_batch = X_train_enc[start_i:end_i]
            y_batch = y_train_vqc[start_i:end_i]

            batch_iter = [0]

            def mse_loss(w):
                preds = forward(X_batch, w, estimator, observable, ansatz, n_qubits)
                loss = float(np.mean((preds - y_batch) ** 2))
                objective_func_vals.append(loss)
                if batch_iter[0] % 25 == 0:
                    print(f"    Epoch {epoch}, Batch {batch_idx}, Iter {batch_iter[0]} | Loss = {loss:.6f}")
                batch_iter[0] += 1
                return loss

            print(f"  Epoch {epoch}, Batch {batch_idx} ({end_i - start_i} samples)")
            res = minimize(mse_loss, weight_params, method="COBYLA",
                           options={"maxiter": maxiter})
            weight_params = res["x"]

    train_time = time.time() - start_time
    print(f"  Training completed in {train_time:.1f}s")

    # Evaluation helper
    def predict_and_metrics(X_data, y_true_01, split_name, w_params):
        t0 = time.time()
        raw_preds = forward(X_data, w_params, estimator, observable, ansatz, n_qubits)
        infer_time = time.time() - t0

        # Threshold at 0: >=0 -> class 1, <0 -> class 0
        y_pred_01 = (raw_preds >= 0).astype(int)

        # Use raw prediction as probability-like score for AUC
        # Shift from [-1,1] to [0,1] range
        y_proba = (raw_preds + 1.0) / 2.0
        y_proba = np.clip(y_proba, 0.0, 1.0)

        metrics = {
            f"{split_name}_accuracy": float(accuracy_score(y_true_01, y_pred_01)),
            f"{split_name}_precision": float(precision_score(y_true_01, y_pred_01, zero_division=0)),
            f"{split_name}_recall": float(recall_score(y_true_01, y_pred_01, zero_division=0)),
            f"{split_name}_f1": float(f1_score(y_true_01, y_pred_01, zero_division=0)),
        }

        try:
            metrics[f"{split_name}_auc"] = float(roc_auc_score(y_true_01, y_proba))
        except ValueError:
            metrics[f"{split_name}_auc"] = float("nan")

        cm = confusion_matrix(y_true_01, y_pred_01)

        return metrics, cm, y_pred_01, y_proba, infer_time

    # --- Evaluate train and val with train-only weights ---
    print("  Evaluating train/val...")
    train_metrics, cm_train, _, _, infer_train_time = predict_and_metrics(
        X_train_enc, y_train, "train", weight_params)
    val_metrics, cm_val, _, _, infer_val_time = predict_and_metrics(
        X_val_enc, y_val, "val", weight_params)

    # --- Retrain on train+val combined for final test (matching hybrid QSVM pattern) ---
    print("  Retraining on train+val for test evaluation...")

    # Combine train+val raw data, refit PCA/scaler on combined set
    X_full = np.concatenate([X_train, X_val], axis=0)
    y_full = np.concatenate([y_train, y_val], axis=0)

    if pca_features > 0:
        scaler_full = StandardScaler()
        X_full_scaled = scaler_full.fit_transform(X_full)
        X_test_scaled_full = scaler_full.transform(X_test)

        pca_full = PCA(n_components=pca_features)
        X_full_pca = pca_full.fit_transform(X_full_scaled)
        X_test_pca_full = pca_full.transform(X_test_scaled_full)
    else:
        X_full_pca = X_full.copy()
        X_test_pca_full = X_test.copy()

    X_full_enc = amplitude_normalization(X_full_pca, dim_target)
    X_test_enc_full = amplitude_normalization(X_test_pca_full, dim_target)

    y_full_vqc = y_full.copy().astype(np.float64)
    y_full_vqc[y_full_vqc == 0] = -1.0

    # Warm-start COBYLA from train-only weights
    retrain_loss_vals = []
    t_retrain_start = time.time()

    num_full = len(X_full_enc)
    batch_size_full = int(num_full / num_batch) if num_batch > 0 else num_full
    weight_params_full = weight_params.copy()

    for epoch in range(num_epochs):
        for batch_idx in range((num_full - 1) // batch_size_full + 1):
            start_i = batch_idx * batch_size_full
            end_i = min(start_i + batch_size_full, num_full)

            X_batch_full = X_full_enc[start_i:end_i]
            y_batch_full = y_full_vqc[start_i:end_i]

            retrain_iter = [0]

            def mse_loss_full(w):
                preds = forward(X_batch_full, w, estimator, observable, ansatz, n_qubits)
                loss = float(np.mean((preds - y_batch_full) ** 2))
                retrain_loss_vals.append(loss)
                if retrain_iter[0] % 25 == 0:
                    print(f"    Retrain Epoch {epoch}, Batch {batch_idx}, Iter {retrain_iter[0]} | Loss = {loss:.6f}")
                retrain_iter[0] += 1
                return loss

            print(f"  Retrain Epoch {epoch}, Batch {batch_idx} ({end_i - start_i} samples)")
            res_full = minimize(mse_loss_full, weight_params_full, method="COBYLA",
                                options={"maxiter": maxiter})
            weight_params_full = res_full["x"]

    retrain_time = time.time() - t_retrain_start
    print(f"  Retrain completed in {retrain_time:.1f}s")

    # --- Evaluate test with retrained weights ---
    test_metrics, cm_test, y_test_pred, y_test_proba, infer_test_time = predict_and_metrics(
        X_test_enc_full, y_test, "test", weight_params_full)

    total_time = time.time() - start_time

    # Assemble results
    results = {}
    results.update(train_metrics)
    results.update(val_metrics)
    results.update(test_metrics)

    results["train_time_sec"] = train_time
    results["retrain_time_sec"] = retrain_time
    results["infer_train_time_sec"] = infer_train_time
    results["infer_val_time_sec"] = infer_val_time
    results["infer_test_time_sec"] = infer_test_time
    results["total_time_sec"] = total_time

    # VQC-specific metrics
    results["pca_features"] = pca_features
    results["n_qubits"] = n_qubits
    results["reps"] = reps
    results["maxiter"] = maxiter
    results["num_epochs"] = num_epochs
    results["num_batch"] = num_batch
    results["final_loss"] = objective_func_vals[-1] if objective_func_vals else float("nan")
    results["final_retrain_loss"] = retrain_loss_vals[-1] if retrain_loss_vals else float("nan")

    results["confusion_matrices"] = {
        "train": cm_train,
        "val": cm_val,
        "test": cm_test
    }
    results["weight_params"] = weight_params_full  # Save the retrained (best) weights
    results["objective_func_vals"] = objective_func_vals
    results["retrain_loss_vals"] = retrain_loss_vals
    results["predictions"] = {
        "test": {"y_true": y_test, "y_pred": y_test_pred, "y_proba": y_test_proba}
    }
    results["split_data"] = {
        "train": {"X": X_train, "y": y_train, "indices": idx_train},
        "val": {"X": X_val, "y": y_val, "indices": idx_val},
        "test": {"X": X_test, "y": y_test, "indices": idx_test}
    }

    return results


def save_seed_outputs(out_dir, results, seed, pca_features, class_names,
                      reps, maxiter, original_shape=None, data_path=None,
                      ansatz_name="RealAmplitudes", entanglement="circular"):
    """Save per-seed outputs."""
    os.makedirs(out_dir, exist_ok=True)

    n_qubits = results.get("n_qubits", 0)

    # Metrics CSV
    metrics_dict = {k: v for k, v in results.items()
                   if k not in ["confusion_matrices", "weight_params", "objective_func_vals",
                                "retrain_loss_vals", "predictions", "split_data"]}
    pd.DataFrame([metrics_dict]).to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    # Confusion matrices
    for split, cm in results["confusion_matrices"].items():
        cm_path = os.path.join(out_dir, f"confusion_matrix_{split}.png")
        plot_confusion_matrix(cm, class_names, cm_path,
                              f"Seed {seed} - {split.upper()} - {n_qubits} Qubits (VQC)")
        pd.DataFrame(cm,
                    index=[f"true_{c}" for c in class_names],
                    columns=[f"pred_{c}" for c in class_names]
        ).to_csv(os.path.join(out_dir, f"confusion_matrix_{split}.csv"))

    # Save optimized weights
    np.save(os.path.join(out_dir, "vqc_weights.npy"), results["weight_params"])

    # Save raw loss curves
    np.save(os.path.join(out_dir, "loss_train.npy"), np.array(results["objective_func_vals"]))
    retrain_vals = results.get("retrain_loss_vals", [])
    if retrain_vals:
        np.save(os.path.join(out_dir, "loss_retrain.npy"), np.array(retrain_vals))

    # Save convergence plot (train + retrain curves)
    if results["objective_func_vals"]:
        plt.figure(figsize=(12, 6))
        plt.plot(results["objective_func_vals"], label="Train (80%)", color="tab:blue")
        retrain_vals = results.get("retrain_loss_vals", [])
        if retrain_vals:
            offset = len(results["objective_func_vals"])
            plt.plot(range(offset, offset + len(retrain_vals)), retrain_vals,
                     label="Retrain (90%)", color="tab:orange")
            plt.axvline(x=offset, color="gray", linestyle="--", alpha=0.5, label="Retrain start")
        plt.xlabel("Iteration")
        plt.ylabel("MSE Loss")
        plt.title(f"Training Convergence (Seed {seed}, {n_qubits} Qubits, reps={reps})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "convergence_plot.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Save split data
    if "split_data" in results:
        split_data = results["split_data"]

        for split_name, split_info in split_data.items():
            split_file = os.path.join(out_dir, f"samples_{split_name}.pkl")
            joblib.dump({
                "X": split_info["X"],
                "y": split_info["y"],
                "indices": split_info["indices"]
            }, split_file)

        # Dataset info JSON
        n_train = len(split_data["train"]["y"])
        n_val = len(split_data["val"]["y"])
        n_test = len(split_data["test"]["y"])
        n_total = n_train + n_val + n_test
        n_features_original = original_shape[1] if original_shape else split_data["train"]["X"].shape[1]

        from datetime import datetime

        dataset_info = {
            "experiment": {
                "type": "VQC (Variational Quantum Classifier)",
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "pca_features": pca_features,
                "n_qubits": n_qubits,
                "reps": reps,
                "maxiter": maxiter
            },
            "data": {
                "source_path": os.path.abspath(data_path) if data_path else None,
                "source_filename": os.path.basename(data_path) if data_path else None
            },
            "output": {
                "path": os.path.abspath(out_dir)
            },
            "seed": seed,
            "samples": {
                "total": n_total,
                "train": n_train,
                "val": n_val,
                "test": n_test,
                "split_ratio": "80/10/10"
            },
            "features": {
                "original": n_features_original,
                "after_pca": pca_features if pca_features > 0 else n_features_original
            },
            "quantum": {
                "n_qubits": n_qubits,
                "dim_target": 2 ** n_qubits,
                "encoding": "amplitude",
                "ansatz": f"{ansatz_name}(reps={reps}, entanglement='{entanglement}')",
                "optimizer": f"COBYLA(maxiter={maxiter})",
                "loss": "MSE"
            },
            "classes": class_names,
            "class_distribution": {
                "train": {
                    class_names[0]: int(np.sum(split_data["train"]["y"] == 0)),
                    class_names[1]: int(np.sum(split_data["train"]["y"] == 1))
                },
                "val": {
                    class_names[0]: int(np.sum(split_data["val"]["y"] == 0)),
                    class_names[1]: int(np.sum(split_data["val"]["y"] == 1))
                },
                "test": {
                    class_names[0]: int(np.sum(split_data["test"]["y"] == 0)),
                    class_names[1]: int(np.sum(split_data["test"]["y"] == 1))
                }
            }
        }

        with open(os.path.join(out_dir, "dataset_info.json"), "w") as f:
            json.dump(dataset_info, f, indent=2)


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="VQC Insurance Classification (80/10/10 split, multi-seed)")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to 20-seeds directory or a single data file")
    parser.add_argument("--data_type_filter", type=str, default=None,
                        help="Select only files containing this string (e.g. 'data_type5')")
    parser.add_argument("--num_seeds", type=int, default=10,
                        help="Max number of seed files to process (default: 10, 0=all)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save results")
    parser.add_argument("--pca_features", type=int, default=0,
                        help="PCA components (0=skip PCA, use all features). Qubits = ceil(log2(n_features))")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (fallback if not in filename)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to use (default: all)")
    parser.add_argument("--single_mode", action="store_true",
                        help="Single file mode: save outputs directly in output_dir (no seed/global subdirs)")
    parser.add_argument("--maxiter", type=int, default=300,
                        help="COBYLA max iterations per batch")
    parser.add_argument("--num_epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--num_batch", type=int, default=1,
                        help="Number of batches per epoch (1=full-batch)")
    parser.add_argument("--reps", type=int, default=1,
                        help="Ansatz repetitions (circuit depth)")
    parser.add_argument("--ansatz", type=str, default="RealAmplitudes",
                        choices=["RealAmplitudes", "EfficientSU2"],
                        help="Variational ansatz (default: RealAmplitudes)")
    parser.add_argument("--entanglement", type=str, default="circular",
                        help="Entanglement strategy (default: circular)")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = list_input_files(args.data_path, data_type_filter=args.data_type_filter)
    if not files:
        raise FileNotFoundError(f"No data files found in: {args.data_path}")
    if args.num_seeds > 0:
        files = files[:args.num_seeds]
    print(f"Found {len(files)} seed file(s)")
    print(f"VQC config: pca_features={args.pca_features}, reps={args.reps}, "
          f"maxiter={args.maxiter}, epochs={args.num_epochs}, batches={args.num_batch}, "
          f"ansatz={args.ansatz}, entanglement={args.entanglement}")

    global_rows = []
    global_test_preds = {"y_true": [], "y_pred": [], "y_proba": []}
    summary_rows = []
    global_class_names = None

    for fp in files:
        seed_from_file = extract_seed_from_name(fp)
        seed = seed_from_file if seed_from_file is not None else args.seed

        print("\n" + "=" * 80)
        print(f"[FILE] {fp}")
        print(f"[SEED] {seed}")
        print(f"[PCA] {args.pca_features}")
        print(f"[VQC] reps={args.reps}, maxiter={args.maxiter}")
        print("=" * 80)

        try:
            df, fmt = load_data(fp)
            df = process_embeddings(df, fmt)
            insurance_col = get_insurance_column(df)
            df = df[[insurance_col, "emb_array"]].dropna(subset=[insurance_col, "emb_array"]).copy()

            le = LabelEncoder()
            y = le.fit_transform(df[insurance_col].astype(str).values)
            class_names = le.classes_.tolist()

            if len(class_names) != 2:
                raise ValueError(f"Binary classification expected. Found {len(class_names)}: {class_names}")

            if global_class_names is None:
                global_class_names = class_names
            elif class_names != global_class_names:
                raise ValueError(f"Class mismatch. Expected: {global_class_names}, Found: {class_names}")

            X = np.stack(df["emb_array"].values).reshape(len(df), -1).astype(np.float32)
            original_shape = X.shape
            print(f"  Feature shape: {X.shape}")

            # Subsample only if explicitly requested
            if args.max_samples is not None and args.max_samples < len(X):
                print(f"  Subsampling from {len(X)} to {args.max_samples} samples")
                sub_indices = np.random.RandomState(seed).permutation(len(X))[:args.max_samples]
                X = X[sub_indices]
                y = y[sub_indices]

            # Train
            results = run_vqc(
                X, y, args.pca_features, seed, class_names,
                args.maxiter, args.num_epochs, args.num_batch, args.reps,
                args.ansatz, args.entanglement
            )

            if args.single_mode:
                save_seed_outputs(args.output_dir, results, seed, args.pca_features, class_names,
                                 args.reps, args.maxiter, original_shape, data_path=fp,
                                 ansatz_name=args.ansatz, entanglement=args.entanglement)
            else:
                seed_dir = os.path.join(args.output_dir, f"seed_{seed}")
                save_seed_outputs(seed_dir, results, seed, args.pca_features, class_names,
                                 args.reps, args.maxiter, original_shape, data_path=fp,
                                 ansatz_name=args.ansatz, entanglement=args.entanglement)

                # Collect for global aggregation
                metrics_row = {k: v for k, v in results.items()
                              if k not in ["confusion_matrices", "weight_params",
                                           "objective_func_vals", "retrain_loss_vals",
                                           "predictions", "split_data"]}
                metrics_row["seed"] = seed
                global_rows.append(metrics_row)

                # Collect test predictions
                global_test_preds["y_true"].extend(results["predictions"]["test"]["y_true"].tolist())
                global_test_preds["y_pred"].extend(results["predictions"]["test"]["y_pred"].tolist())
                global_test_preds["y_proba"].extend(results["predictions"]["test"]["y_proba"].tolist())

                summary_rows.append({
                    "file": fp,
                    "seed_from_filename": seed_from_file,
                    "seed_used": seed,
                    "samples_total": len(X),
                    "pca_features": args.pca_features,
                    "reps": args.reps,
                    "status": "OK"
                })

        except Exception as e:
            print(f"[ERROR] {repr(e)}")
            import traceback
            traceback.print_exc()
            if not args.single_mode:
                summary_rows.append({
                    "file": fp,
                    "seed_from_filename": seed_from_file,
                    "seed_used": seed,
                    "samples_total": None,
                    "pca_features": args.pca_features,
                    "reps": args.reps,
                    "status": f"FAIL: {repr(e)}"
                })

    # Global aggregation (skip in single mode)
    if args.single_mode:
        print("\n" + "=" * 80)
        print("DONE (single mode)")
        print(f"Outputs written to: {args.output_dir}")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("AGGREGATING GLOBAL RESULTS")
        print("=" * 80)

        global_root = os.path.join(args.output_dir, "global")
        os.makedirs(global_root, exist_ok=True)

        pd.DataFrame(summary_rows).to_csv(
            os.path.join(args.output_dir, "summary_runs.csv"), index=False)

        if global_rows:
            all_metrics = pd.DataFrame(global_rows)
            numeric_cols = all_metrics.select_dtypes(include=[np.number]).columns.tolist()
            metric_cols = [c for c in numeric_cols if c != "seed"]
            agg = all_metrics[metric_cols].agg(["mean", "std"]).T
            agg.to_csv(os.path.join(global_root, "metrics_over_seeds.csv"))

            # Timing summary
            timing_cols = [c for c in metric_cols if "time" in c]
            timing = all_metrics[["seed"] + timing_cols].copy()
            timing.to_csv(os.path.join(global_root, "timing_summary.csv"), index=False)

            # Global test confusion matrix
            yt = np.array(global_test_preds["y_true"], dtype=int)
            yp = np.array(global_test_preds["y_pred"], dtype=int)
            cm_global = confusion_matrix(yt, yp)

            n_qubits_label = int(np.ceil(np.log2(max(args.pca_features, 2))))
            plot_confusion_matrix(cm_global, global_class_names,
                                os.path.join(global_root, "confusion_matrix_global_test.png"),
                                f"GLOBAL - Test Set - {n_qubits_label} Qubits (VQC)")
            pd.DataFrame(cm_global,
                        index=[f"true_{c}" for c in global_class_names],
                        columns=[f"pred_{c}" for c in global_class_names]
            ).to_csv(os.path.join(global_root, "confusion_matrix_global_test.csv"))

        print("\n" + "=" * 80)
        print("DONE")
        print(f"Outputs written to: {args.output_dir}")
        print("=" * 80)


if __name__ == "__main__":
    main()
