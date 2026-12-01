"""
Classical SVM Gender Classification Pipeline
=============================================
Baseline SVM classifier for gender prediction from chest X-ray embeddings.
Compares performance with and without PCA dimensionality reduction.

Usage:
    python scripts/svm_gender.py --data_path data-cleaned/data_type4.pkl
    python scripts/svm_gender.py --data_path data-cleaned/data_type4.pkl --pca_components 32
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)
from sklearn.decomposition import PCA


def parse_embedding(x):
    """
    Parse embedding - handles both string and array formats.
    For pickle/parquet files, embeddings are already numpy arrays.
    """
    if not isinstance(x, str):
        return np.array(x, dtype=np.float32)

    s = x.replace('\n', ' ')
    s = s.replace('[', ' ').replace(']', ' ')
    tokens = s.split()

    nums = []
    for t in tokens:
        if t == '...':
            continue
        try:
            nums.append(float(t))
        except ValueError:
            pass

    return np.array(nums, dtype=np.float32)


def load_data(data_path):
    """Load data from pickle or parquet format."""
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    if data_path.endswith('.pkl') or data_path.endswith('.pickle'):
        df = pd.read_pickle(data_path)
        file_format = "PICKLE"
    elif data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
        file_format = "PARQUET"
    else:
        df = pd.read_csv(data_path)
        file_format = "CSV"

    print(f"File format: {file_format}")
    print(f"DataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)[:15]}...")

    return df, file_format


def process_embeddings(df, file_format):
    """Process embeddings and prepare feature matrix."""
    print("=" * 60)
    print("PROCESSING EMBEDDINGS")
    print("=" * 60)

    col_emb = "embedding"
    first_emb = df[col_emb].iloc[0]
    print(f"First embedding type: {type(first_emb)}")

    if file_format in ("PICKLE", "PARQUET"):
        print(f"First embedding shape: {first_emb.shape}")
        print(f"First embedding dtype: {first_emb.dtype}")
        df["emb_array"] = df[col_emb].apply(lambda x: np.array(x, dtype=np.float32))
    else:
        print(f"First embedding (first 100 chars): {str(first_emb)[:100]}...")
        df["emb_array"] = df[col_emb].apply(parse_embedding)

    print(f"\nShape of one embedding: {df['emb_array'].iloc[0].shape}")

    X_emb = np.stack(df["emb_array"].apply(lambda a: a.ravel()).values)
    print(f"Shape of X_emb: {X_emb.shape}")

    if file_format in ("PICKLE", "PARQUET"):
        print(f"\n✓ Full embeddings preserved: {X_emb.shape[1]:,} features")

    return df


def train_svm(X, y, kernels, n_splits, random_state, use_pca=False, pca_components=None):
    """Train SVM with cross-validation."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {}

    for k in kernels:
        accs, f1s, recs, aucs = [], [], [], []
        y_true_all, y_pred_all, y_proba_all = [], [], []

        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if use_pca and pca_components:
                pca = PCA(n_components=pca_components, random_state=random_state)
                X_train = pca.fit_transform(X_train)
                X_test = pca.transform(X_test)

            clf = SVC(kernel=k, probability=True)
            clf.fit(X_train, y_train)

            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1]

            accs.append(accuracy_score(y_test, y_pred))
            f1s.append(f1_score(y_test, y_pred))
            recs.append(recall_score(y_test, y_pred))
            aucs.append(roc_auc_score(y_test, y_proba))

            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)
            y_proba_all.extend(y_proba)

        y_true_all = np.array(y_true_all)
        y_pred_all = np.array(y_pred_all)
        y_proba_all = np.array(y_proba_all)

        fpr, tpr, _ = roc_curve(y_true_all, y_proba_all)

        results[k] = {
            "acc_mean": np.mean(accs), "acc_std": np.std(accs),
            "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
            "rec_mean": np.mean(recs), "rec_std": np.std(recs),
            "auc_mean": np.mean(aucs), "auc_std": np.std(aucs),
            "cm": confusion_matrix(y_true_all, y_pred_all),
            "fpr": fpr,
            "tpr": tpr
        }

    return results


def print_results(results, n_splits, pca_components=None):
    """Print results for all kernels."""
    pca_str = f", PCA={pca_components}" if pca_components else ""
    for k, m in results.items():
        print(f"\n=== Kernel: {k} (CV={n_splits}{pca_str}) ===")
        print(f"Accuracy: {m['acc_mean']:.4f} ± {m['acc_std']:.4f}")
        print(f"F1-score: {m['f1_mean']:.4f} ± {m['f1_std']:.4f}")
        print(f"Recall:   {m['rec_mean']:.4f} ± {m['rec_std']:.4f}")
        print(f"AUC:      {m['auc_mean']:.4f} ± {m['auc_std']:.4f}")
        print("Confusion matrix (all folds):")
        print(m["cm"])


def plot_roc_curves(results, output_path, title):
    """Plot and save ROC curves."""
    plt.figure(figsize=(10, 8))
    for k, m in results.items():
        plt.plot(m["fpr"], m["tpr"], label=f"{k} (AUC={m['auc_mean']:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nROC plot saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Classical SVM Gender Classification")
    parser.add_argument("--data_path", type=str, default="/home/sebasmos/Documents/DATASET/qml/data_type4.pkl",
                        help="Path to data file (pickle recommended)")
    parser.add_argument("--output_dir", type=str, default="experiments/svm_results",
                        help="Directory to save results")
    parser.add_argument("--n_splits", type=int, default=3,
                        help="Number of cross-validation folds")
    parser.add_argument("--pca_components", type=int, default=16,
                        help="Number of PCA components (0 to disable PCA)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("CLASSICAL SVM GENDER CLASSIFICATION PIPELINE")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"CV folds: {args.n_splits}")
    print(f"PCA components: {args.pca_components}")
    print(f"Seed: {args.seed}")
    print("=" * 60)

    # Load and process data
    df, file_format = load_data(args.data_path)
    df = process_embeddings(df, file_format)

    # Filter and encode labels
    df = df[["gender", "emb_array"]].dropna(subset=["gender", "emb_array"])
    print(f"Samples after filtering: {len(df)}")

    print("=" * 60)
    print("LABEL ENCODING")
    print("=" * 60)

    le_gender = LabelEncoder()
    df["gender"] = le_gender.fit_transform(df["gender"].astype(str))

    print(f"Classes: {le_gender.classes_} -> {list(range(len(le_gender.classes_)))}")
    print(f"Gender distribution:")
    for cls, count in df['gender'].value_counts().items():
        print(f"  {le_gender.classes_[cls]}: {count} ({count/len(df)*100:.1f}%)")

    # Prepare feature matrix
    X = np.stack(df["emb_array"].values).reshape(len(df), -1)
    y = df["gender"].values

    print(f"\nX shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Features per sample: {X.shape[1]:,}")

    kernels = ["linear", "poly", "rbf", "sigmoid"]

    # Train without PCA
    print("\n" + "=" * 60)
    print("TRAINING SVM WITHOUT PCA")
    print("=" * 60)

    results_no_pca = train_svm(X, y, kernels, args.n_splits, args.seed, use_pca=False)
    print_results(results_no_pca, args.n_splits)

    roc_path = os.path.join(args.output_dir, 'roc_curves_no_pca.png')
    plot_roc_curves(
        results_no_pca, roc_path,
        f"ROC Curves - SVM without PCA (CV={args.n_splits}, Features={X.shape[1]:,})"
    )

    # Train with PCA
    if args.pca_components > 0:
        print("\n" + "=" * 60)
        print(f"TRAINING SVM WITH PCA (n_components={args.pca_components})")
        print("=" * 60)

        results_pca = train_svm(
            X, y, kernels, args.n_splits, args.seed,
            use_pca=True, pca_components=args.pca_components
        )
        print_results(results_pca, args.n_splits, args.pca_components)

        roc_pca_path = os.path.join(args.output_dir, f'roc_curves_pca{args.pca_components}.png')
        plot_roc_curves(
            results_pca, roc_pca_path,
            f"ROC Curves - SVM with PCA({args.pca_components}) (CV={args.n_splits})"
        )

    # Save results summary
    print("\n" + "=" * 60)
    print("SAVING RESULTS SUMMARY")
    print("=" * 60)

    all_results = []
    for k, m in results_no_pca.items():
        all_results.append({
            'kernel': k, 'pca': 'None', 'features': X.shape[1],
            'accuracy': f"{m['acc_mean']:.4f} ± {m['acc_std']:.4f}",
            'f1_score': f"{m['f1_mean']:.4f} ± {m['f1_std']:.4f}",
            'recall': f"{m['rec_mean']:.4f} ± {m['rec_std']:.4f}",
            'auc': f"{m['auc_mean']:.4f} ± {m['auc_std']:.4f}"
        })

    if args.pca_components > 0:
        for k, m in results_pca.items():
            all_results.append({
                'kernel': k, 'pca': args.pca_components, 'features': args.pca_components,
                'accuracy': f"{m['acc_mean']:.4f} ± {m['acc_std']:.4f}",
                'f1_score': f"{m['f1_mean']:.4f} ± {m['f1_std']:.4f}",
                'recall': f"{m['rec_mean']:.4f} ± {m['rec_std']:.4f}",
                'auc': f"{m['auc_mean']:.4f} ± {m['auc_std']:.4f}"
            })

    results_df = pd.DataFrame(all_results)
    results_path = os.path.join(args.output_dir, 'svm_results_summary.csv')
    results_df.to_csv(results_path, index=False)
    print(f"Results saved to: {results_path}")
    print(results_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
