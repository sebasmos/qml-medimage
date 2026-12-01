#!/usr/bin/env python3
"""
processing_results.py -- Generalizable result collection for QML-MedImage experiments.

Recursively discovers metrics_summary.csv files under one or more root directories,
extracts all metrics, preserves the directory hierarchy as columns, and optionally
enriches with metadata from dataset_info.json. Outputs a single consolidated CSV.

Usage:
    python processing_results.py results/medsiglip-448 -o medsiglip_results.csv
    python processing_results.py results/ -o all_results.csv --depth-labels model method qubits data_type seed --enrich -s
    python processing_results.py results/ Results-temp/ -o combined.csv -s
"""

import sys
import json
import argparse
import textwrap
from pathlib import Path
from typing import Optional

import pandas as pd


def discover_metrics_files(root_dir: Path, include_global: bool = False) -> list:
    """Recursively find all metrics_summary.csv files under root_dir.

    By default, skips files inside directories named 'global' (aggregated results).
    """
    results = []
    for csv_path in root_dir.rglob("metrics_summary.csv"):
        if not include_global and "global" in csv_path.parts:
            continue
        results.append(csv_path)
    return sorted(results)


def extract_metrics(
    csv_path: Path,
    root_dir: Path,
    depth_labels: Optional[list] = None,
) -> list:
    """Read one metrics_summary.csv and return a list of row dicts.

    Each dict includes path-derived hierarchy columns, all CSV metric columns,
    and provenance info (source_dir, source_root, relative_path).

    Returns a list because some CSVs (e.g. SVM) contain multiple rows.
    """
    rel_path = csv_path.parent.relative_to(root_dir)
    parts = list(rel_path.parts)

    # Build path-derived columns
    path_info = {}
    if depth_labels:
        for i, part in enumerate(parts):
            label = depth_labels[i] if i < len(depth_labels) else f"level_{i}"
            path_info[label] = part
    else:
        for i, part in enumerate(parts):
            path_info[f"level_{i}"] = part

    df = pd.read_csv(csv_path)

    rows = []
    for _, csv_row in df.iterrows():
        row = {}
        row["source_dir"] = str(csv_path.parent)
        row["source_root"] = str(root_dir)
        row["relative_path"] = str(rel_path)
        row.update(path_info)
        row.update(csv_row.to_dict())
        rows.append(row)

    return rows


def find_dataset_info(csv_dir: Path) -> Optional[Path]:
    """Look for dataset_info.json in csv_dir, then up to 2 parent levels."""
    for ancestor in [csv_dir] + list(csv_dir.parents)[:2]:
        candidate = ancestor / "dataset_info.json"
        if candidate.is_file():
            return candidate
    return None


def enrich_with_metadata(row: dict, csv_path: Path) -> dict:
    """Read dataset_info.json and merge selected fields into the row dict.

    All JSON-derived columns are prefixed with 'meta_' to avoid name collisions.
    """
    json_path = find_dataset_info(csv_path.parent)
    if json_path is None:
        return row

    try:
        with open(json_path, "r") as f:
            info = json.load(f)
    except (json.JSONDecodeError, IOError):
        return row

    enriched = dict(row)

    exp = info.get("experiment", {})
    enriched["meta_experiment_type"] = exp.get("type", "")
    enriched["meta_date"] = exp.get("date", "")
    enriched["meta_qubits"] = exp.get("qubits", info.get("qubits", ""))
    enriched["meta_pca_components"] = exp.get("pca_components", info.get("pca_components", ""))
    enriched["meta_alpha"] = exp.get("alpha", "")
    enriched["meta_classical_kernel"] = exp.get("classical_kernel", "")
    enriched["meta_seed"] = info.get("seed", "")

    samples = info.get("samples", {})
    enriched["meta_samples_total"] = samples.get("total", "")
    enriched["meta_samples_train"] = samples.get("train", "")
    enriched["meta_samples_val"] = samples.get("val", "")
    enriched["meta_samples_test"] = samples.get("test", "")
    enriched["meta_split_ratio"] = samples.get("split_ratio", "")

    features = info.get("features", {})
    enriched["meta_features_original"] = features.get("original", "")
    enriched["meta_features_after_pca"] = features.get("after_pca", "")

    enriched["meta_classes"] = ",".join(info.get("classes", []))

    return enriched


def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder columns into logical groups: provenance, levels, metrics, meta."""
    provenance_cols = [c for c in ["source_dir", "source_root", "relative_path"] if c in df.columns]

    meta_cols = sorted([c for c in df.columns if c.startswith("meta_")])

    level_cols = sorted(
        [c for c in df.columns if c.startswith("level_")],
        key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 0,
    )

    known_metrics = {
        "kernel", "train_accuracy", "train_precision", "train_recall", "train_f1",
        "train_auc", "val_accuracy", "val_precision", "val_recall", "val_f1",
        "val_auc", "test_accuracy", "test_precision", "test_recall", "test_f1",
        "test_auc", "train_time_sec", "infer_train_time_sec", "infer_val_time_sec",
        "infer_test_time_sec", "total_time_sec", "circuit_time_sec",
        "operand_time_sec", "path_time_sec", "amplitude_time_sec",
        "alpha", "classical_kernel",
    }

    known_so_far = set(provenance_cols + meta_cols + level_cols) | known_metrics

    # Columns that are not in any known group → likely user-provided depth labels
    custom_level_cols = [c for c in df.columns if c not in known_so_far]

    metric_cols = [c for c in df.columns if c in known_metrics]

    # If no level_* columns exist, user-provided labels are the hierarchy
    if not level_cols:
        level_cols = custom_level_cols
        custom_level_cols = []

    ordered = provenance_cols + level_cols + custom_level_cols + metric_cols + meta_cols

    # Any truly unknown columns at the end
    all_ordered = set(ordered)
    extras = [c for c in df.columns if c not in all_ordered]
    ordered += extras

    ordered = [c for c in ordered if c in df.columns]
    return df[ordered]


def print_summary(df: pd.DataFrame) -> None:
    """Print high-level summary statistics."""
    print(f"\n{'=' * 70}")
    print("CONSOLIDATED RESULTS SUMMARY")
    print(f"{'=' * 70}")
    print(f"Total experiment rows collected: {len(df)}")
    print(f"Unique directories scanned: {df['source_dir'].nunique()}")

    # Show unique values per level column
    level_cols = [c for c in df.columns if c.startswith("level_")]
    if not level_cols:
        # Check for common custom labels
        candidates = ["model", "method", "qubits", "data_type", "seed"]
        level_cols = [c for c in candidates if c in df.columns]
    for col in level_cols:
        unique_vals = df[col].dropna().unique()
        print(f"  {col}: {len(unique_vals)} unique — {sorted(unique_vals)}")

    for metric_name in ["test_accuracy", "test_auc", "test_f1"]:
        if metric_name in df.columns:
            numeric = pd.to_numeric(df[metric_name], errors="coerce")
            if numeric.notna().any():
                best_idx = numeric.idxmax()
                best_val = numeric.loc[best_idx]
                best_path = df.loc[best_idx, "relative_path"]
                print(f"\n  Best {metric_name}: {best_val:.4f}")
                print(f"    Path: {best_path}")

    print(f"{'=' * 70}\n")


def collect_all_results(
    root_dirs: list,
    depth_labels: Optional[list],
    enrich: bool,
    include_global: bool,
    verbose: bool,
) -> pd.DataFrame:
    """Orchestrate discovery, extraction, and optional enrichment."""
    all_rows = []
    for root_dir in root_dirs:
        root_dir = root_dir.resolve()
        csv_files = discover_metrics_files(root_dir, include_global=include_global)
        if verbose:
            print(f"Found {len(csv_files)} metrics files in {root_dir}")

        for csv_path in csv_files:
            if verbose:
                print(f"  Processing: {csv_path}")
            try:
                rows = extract_metrics(csv_path, root_dir, depth_labels)
                if enrich:
                    rows = [enrich_with_metadata(r, csv_path) for r in rows]
                all_rows.extend(rows)
            except pd.errors.EmptyDataError:
                print(f"WARNING: Empty CSV: {csv_path}", file=sys.stderr)
            except Exception as exc:
                print(f"WARNING: Failed to process {csv_path}: {exc}", file=sys.stderr)

    if not all_rows:
        print("No results found.", file=sys.stderr)
        return pd.DataFrame()

    return pd.DataFrame(all_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Recursively collect metrics_summary.csv files into a single consolidated CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python processing_results.py results/medsiglip-448 -o medsiglip_results.csv
              python processing_results.py results/ -o all_results.csv --depth-labels model method qubits data_type seed
              python processing_results.py results/ Results-temp/ --enrich --summary -o combined.csv
        """),
    )
    parser.add_argument(
        "root_dirs", nargs="+", type=Path,
        help="One or more root directories to scan for metrics_summary.csv files",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("consolidated_results.csv"),
        help="Output CSV file path (default: consolidated_results.csv)",
    )
    parser.add_argument(
        "-e", "--enrich", action="store_true",
        help="Also read dataset_info.json for metadata (columns prefixed with meta_)",
    )
    parser.add_argument(
        "-s", "--summary", action="store_true",
        help="Print summary statistics to stdout",
    )
    parser.add_argument(
        "--depth-labels", nargs="*", default=None,
        help="Custom column names for path hierarchy levels (e.g., model method qubits data_type seed)",
    )
    parser.add_argument(
        "--include-global", action="store_true",
        help="Include metrics from global/ subdirectories (skipped by default)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Print each file as it is discovered and processed",
    )

    args = parser.parse_args()

    # Validate root directories
    for rd in args.root_dirs:
        if not rd.exists() or not rd.is_dir():
            parser.error(f"Directory does not exist: {rd}")

    df = collect_all_results(
        root_dirs=args.root_dirs,
        depth_labels=args.depth_labels,
        enrich=args.enrich,
        include_global=args.include_global,
        verbose=args.verbose,
    )

    if df.empty:
        sys.exit(1)

    df = reorder_columns(df)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")

    if args.summary:
        print_summary(df)


if __name__ == "__main__":
    main()
