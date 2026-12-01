#!/usr/bin/env python3
"""
Generate metadata JSON for each SVM model folder and collect results into overall CSV.

Usage:
    python scripts/generate_svm_metadata.py --models_dir svm-models-all-100 --slurm_script slurm/1-svm_multinode_classical.sh
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd


def extract_slurm_config(slurm_script_path: str) -> dict:
    """Extract configuration from SLURM script."""
    config = {}

    if not os.path.exists(slurm_script_path):
        return config

    with open(slurm_script_path, 'r') as f:
        content = f.read()

    # Extract SBATCH directives
    sbatch_patterns = {
        'partition': r'#SBATCH --partition=(\S+)',
        'nodes': r'#SBATCH --nodes=(\d+)',
        'ntasks': r'#SBATCH --ntasks=(\d+)',
        'cpus_per_task': r'#SBATCH --cpus-per-task=(\d+)',
        'gres': r'#SBATCH --gres=(\S+)',
        'mem': r'#SBATCH --mem=(\S+)',
        'time': r'#SBATCH --time=(\S+)',
        'job_name': r'#SBATCH --job-name=(\S+)',
    }

    for key, pattern in sbatch_patterns.items():
        match = re.search(pattern, content)
        if match:
            config[key] = match.group(1)

    # Extract experiment variables
    var_patterns = {
        'pca_components': r'PCA_COMPONENTS=(\d+)',
        'size': r'SIZE=(\d+)',
        'data_dir': r'DATA_DIR="([^"]+)"',
    }

    for key, pattern in var_patterns.items():
        match = re.search(pattern, content)
        if match:
            config[key] = match.group(1)

    return config


def parse_folder_name(folder_name: str) -> dict:
    """Parse folder name like 'svm_pca2_data_type2' into components."""
    info = {'folder_name': folder_name}

    # Extract PCA components
    pca_match = re.search(r'pca(\d+)', folder_name)
    if pca_match:
        info['pca_components'] = int(pca_match.group(1))

    # Extract data type
    dt_match = re.search(r'data_type(\d+)', folder_name)
    if dt_match:
        info['data_type'] = int(dt_match.group(1))
        info['data_type_str'] = f'data_type{dt_match.group(1)}'

    return info


def get_best_metrics(metrics_path: str) -> dict:
    """Get best metrics from a metrics_summary.csv file."""
    if not os.path.exists(metrics_path):
        return {}

    df = pd.read_csv(metrics_path)
    if df.empty:
        return {}

    # Get best by test_auc
    best_row = df.loc[df['test_auc'].idxmax()]

    return {
        'best_kernel': best_row['kernel'],
        'test_accuracy': float(best_row['test_accuracy']),
        'test_f1': float(best_row['test_f1']),
        'test_recall': float(best_row['test_recall']),
        'test_precision': float(best_row['test_precision']),
        'test_auc': float(best_row['test_auc']),
        'val_accuracy': float(best_row['val_accuracy']),
        'val_f1': float(best_row['val_f1']),
        'val_auc': float(best_row['val_auc']),
        'train_accuracy': float(best_row['train_accuracy']),
        'train_auc': float(best_row['train_auc']),
        'train_time_sec': float(best_row['train_time_sec']),
    }


def create_model_metadata(model_dir: str, slurm_config: dict) -> dict:
    """Create complete metadata for a single model folder."""
    folder_name = os.path.basename(model_dir)
    folder_info = parse_folder_name(folder_name)

    pca_components = folder_info.get('pca_components', 0)
    pca_subdir = f"pca_{pca_components}" if pca_components > 0 else "no_pca"
    metrics_path = os.path.join(model_dir, pca_subdir, "metrics_summary.csv")

    # Get directory stats
    dir_stat = os.stat(model_dir)
    creation_time = datetime.fromtimestamp(dir_stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    # Infer source data path from slurm config
    data_dir = slurm_config.get('data_dir', '/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999/')
    data_type = folder_info.get('data_type', 1)
    source_file = f"data_type{data_type}_insurance.pkl"
    source_path = os.path.join(data_dir, source_file)

    # Get sample counts from split data if available
    samples = {}
    for split in ['train', 'val', 'test']:
        split_file = os.path.join(model_dir, f'{split}_data.csv')
        if os.path.exists(split_file):
            df = pd.read_csv(split_file)
            samples[split] = len(df)
    samples['total'] = sum(samples.values()) if samples else 0

    metadata = {
        "experiment": {
            "type": "Classical SVM",
            "model": "sklearn.svm.SVC",
            "created_at": creation_time,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "source": {
            "slurm_script": slurm_config.get('_script_path', ''),
            "data_dir": data_dir,
            "data_file": source_file,
            "data_path_absolute": source_path,
        },
        "output": {
            "folder": folder_name,
            "absolute_path": os.path.abspath(model_dir),
            "pca_subdir": pca_subdir,
        },
        "configuration": {
            "pca_components": pca_components,
            "data_type": data_type,
            "seed": 42,
            "split_ratio": "80/10/10",
            "kernels": ["linear", "rbf", "poly", "sigmoid"],
        },
        "slurm": {
            k: v for k, v in slurm_config.items() if not k.startswith('_')
        },
        "samples": samples,
        "results": get_best_metrics(metrics_path),
    }

    return metadata


def collect_all_results(models_dir: str) -> pd.DataFrame:
    """Collect results from all model folders into a single DataFrame."""
    all_results = []

    for folder in sorted(os.listdir(models_dir)):
        folder_path = os.path.join(models_dir, folder)
        if not os.path.isdir(folder_path) or not folder.startswith('svm_'):
            continue

        folder_info = parse_folder_name(folder)
        pca_components = folder_info.get('pca_components', 0)
        data_type = folder_info.get('data_type', 0)

        # Check PCA subfolder
        pca_subdir = f"pca_{pca_components}" if pca_components > 0 else "no_pca"
        metrics_path = os.path.join(folder_path, pca_subdir, "metrics_summary.csv")

        if not os.path.exists(metrics_path):
            print(f"  Warning: No metrics found for {folder}")
            continue

        df = pd.read_csv(metrics_path)

        for _, row in df.iterrows():
            result = {
                'folder': folder,
                'pca_components': pca_components,
                'data_type': data_type,
                'kernel': row['kernel'],
                'train_accuracy': row['train_accuracy'],
                'train_f1': row['train_f1'],
                'train_auc': row['train_auc'],
                'val_accuracy': row['val_accuracy'],
                'val_f1': row['val_f1'],
                'val_auc': row['val_auc'],
                'test_accuracy': row['test_accuracy'],
                'test_f1': row['test_f1'],
                'test_recall': row['test_recall'],
                'test_precision': row['test_precision'],
                'test_auc': row['test_auc'],
                'train_time_sec': row['train_time_sec'],
            }
            all_results.append(result)

    return pd.DataFrame(all_results)


def main():
    parser = argparse.ArgumentParser(description="Generate SVM metadata and aggregate results")
    parser.add_argument("--models_dir", type=str, required=True,
                        help="Path to the SVM models directory")
    parser.add_argument("--slurm_script", type=str, default="",
                        help="Path to the SLURM script that created these models")
    args = parser.parse_args()

    models_dir = args.models_dir
    if not os.path.isabs(models_dir):
        models_dir = os.path.join(os.getcwd(), models_dir)

    print("=" * 80)
    print("SVM METADATA GENERATOR")
    print("=" * 80)
    print(f"Models directory: {models_dir}")
    print(f"SLURM script: {args.slurm_script}")
    print("=" * 80)

    # Extract SLURM config
    slurm_config = {}
    if args.slurm_script and os.path.exists(args.slurm_script):
        slurm_config = extract_slurm_config(args.slurm_script)
        slurm_config['_script_path'] = os.path.abspath(args.slurm_script)
        print(f"\nExtracted SLURM config: {len(slurm_config)} settings")

    # Process each model folder
    print("\n--- Generating metadata for each model folder ---")
    model_count = 0

    for folder in sorted(os.listdir(models_dir)):
        folder_path = os.path.join(models_dir, folder)
        if not os.path.isdir(folder_path) or not folder.startswith('svm_'):
            continue

        metadata = create_model_metadata(folder_path, slurm_config)

        # Save metadata JSON
        metadata_path = os.path.join(folder_path, "experiment_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"  Created: {folder}/experiment_metadata.json")
        model_count += 1

    print(f"\nGenerated metadata for {model_count} model folders")

    # Collect all results into overall CSV
    print("\n--- Collecting all results into overall CSV ---")
    results_df = collect_all_results(models_dir)

    if not results_df.empty:
        # Sort by data_type, pca_components, then test_auc descending
        results_df = results_df.sort_values(
            ['data_type', 'pca_components', 'test_auc'],
            ascending=[True, True, False]
        )

        # Save overall results
        results_path = os.path.join(models_dir, "results_summary.csv")
        results_df.to_csv(results_path, index=False)
        print(f"Saved: {results_path}")
        print(f"Total entries: {len(results_df)}")

        # Also create a best-per-config summary
        best_df = results_df.loc[
            results_df.groupby(['pca_components', 'data_type'])['test_auc'].idxmax()
        ].sort_values(['data_type', 'pca_components'])

        best_path = os.path.join(models_dir, "best_results_summary.csv")
        best_df.to_csv(best_path, index=False)
        print(f"Saved: {best_path}")
        print(f"Best configurations: {len(best_df)}")

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
