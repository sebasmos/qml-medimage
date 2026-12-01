#!/usr/bin/env python3
"""patch_insurance_labels.py — Fix missing insurance labels in 20-seeds parquets.

Seeds 1-19 for medsiglip-448, vit-base-patch32-224, vit-base-patch16-224 were
generated without the insurance label join.  This script:

1. Builds a global dicom_id → (insurance, new_insurance_type) mapping from
   rad-dino 20-seeds (all seeds have labels) + seed_0 of each affected embedding.
2. Patches every affected seed_1–19 parquet in-place by merging the mapping.
3. Rows not in any reference (< 0.1%) are dropped and counted.

Usage:
    python scripts/patch_insurance_labels.py [--dry-run] [--base-dir DIR]

Idempotent: skips files that already have insurance columns.
"""

import argparse
import glob
import os
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"

AFFECTED = [
    "medsiglip-448-embeddings",
    "vit-base-patch32-224-embeddings",
    "vit-base-patch16-224-embeddings",
]

INSURANCE_COLS = ["insurance", "new_insurance_type"]


def build_mapping(base: str) -> dict:
    """Build global dicom_id → (insurance, new_insurance_type) from rad-dino all seeds
    plus seed_0 of each affected embedding."""
    mapping = {}

    # Primary source: rad-dino (all 20 seeds have labels)
    rad_dir = os.path.join(base, "rad-dino-embeddings", "20-seeds")
    files = sorted(glob.glob(os.path.join(rad_dir, "seed_*", "*.parquet")))
    print(f"Building mapping from {len(files)} rad-dino parquet files...", flush=True)
    for f in files:
        try:
            df = pq.read_table(f, columns=["dicom_id"] + INSURANCE_COLS).to_pandas()
            for row in df.itertuples(index=False):
                if row.dicom_id not in mapping:
                    mapping[row.dicom_id] = {
                        "insurance": row.insurance,
                        "new_insurance_type": row.new_insurance_type,
                    }
        except Exception as e:
            print(f"  WARNING: could not read {f}: {e}", flush=True)

    # Supplement: seed_0 of each affected embedding (also has labels)
    for emb in AFFECTED:
        seed0_dir = os.path.join(base, emb, "20-seeds", "seed_0")
        for f in sorted(glob.glob(os.path.join(seed0_dir, "*.parquet"))):
            try:
                schema = pq.read_schema(f)
                if not all(c in schema.names for c in INSURANCE_COLS):
                    continue
                df = pq.read_table(f, columns=["dicom_id"] + INSURANCE_COLS).to_pandas()
                for row in df.itertuples(index=False):
                    if row.dicom_id not in mapping:
                        mapping[row.dicom_id] = {
                            "insurance": row.insurance,
                            "new_insurance_type": row.new_insurance_type,
                        }
            except Exception as e:
                print(f"  WARNING: {f}: {e}", flush=True)

    print(f"Global mapping: {len(mapping):,} unique dicom_ids", flush=True)
    return mapping


def patch_file(path: str, mapping: dict, dry_run: bool) -> dict:
    """Patch a single parquet file. Returns stats dict."""
    stats = {"path": path, "status": None, "n_before": 0, "n_after": 0, "n_dropped": 0}

    # Check if already has labels
    schema = pq.read_schema(path)
    if all(c in schema.names for c in INSURANCE_COLS):
        stats["status"] = "SKIP (already has labels)"
        return stats

    df = pq.read_table(path).to_pandas()
    stats["n_before"] = len(df)

    # Map insurance labels
    insurance_vals = []
    new_insurance_vals = []
    keep_mask = []
    for did in df["dicom_id"]:
        entry = mapping.get(did)
        if entry is not None:
            insurance_vals.append(entry["insurance"])
            new_insurance_vals.append(entry["new_insurance_type"])
            keep_mask.append(True)
        else:
            insurance_vals.append(None)
            new_insurance_vals.append(None)
            keep_mask.append(False)

    df["insurance"] = insurance_vals
    df["new_insurance_type"] = new_insurance_vals

    n_dropped = keep_mask.count(False)
    if n_dropped > 0:
        df = df[keep_mask].reset_index(drop=True)

    stats["n_after"] = len(df)
    stats["n_dropped"] = n_dropped

    if dry_run:
        stats["status"] = f"DRY-RUN (+{len(INSURANCE_COLS)} cols, -{n_dropped} rows)"
        return stats

    # Write back in-place (same path)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")
    stats["status"] = f"PATCHED (+{len(INSURANCE_COLS)} cols, -{n_dropped} rows)"
    return stats


def main():
    parser = argparse.ArgumentParser(description="Patch missing insurance labels in parquets")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    parser.add_argument("--base-dir", default=BASE, help="Base embeddings directory")
    args = parser.parse_args()

    base = args.base_dir
    mapping = build_mapping(base)

    total_patched = 0
    total_skipped = 0
    total_dropped = 0
    errors = []

    for emb in AFFECTED:
        emb_dir = os.path.join(base, emb, "20-seeds")
        # Patch seeds 1-19 (seed_0 already has labels)
        for seed in range(1, 20):
            seed_dir = os.path.join(emb_dir, f"seed_{seed}")
            if not os.path.isdir(seed_dir):
                continue
            for f in sorted(glob.glob(os.path.join(seed_dir, "*.parquet"))):
                try:
                    stats = patch_file(f, mapping, dry_run=args.dry_run)
                    short = f.replace(base + "/", "")
                    if stats["status"].startswith("SKIP"):
                        total_skipped += 1
                        print(f"  SKIP  {short}", flush=True)
                    else:
                        total_patched += 1
                        total_dropped += stats["n_dropped"]
                        print(f"  {stats['status']:50s}  {short}", flush=True)
                except Exception as e:
                    errors.append((f, str(e)))
                    print(f"  ERROR {f}: {e}", flush=True)

    print()
    print("=" * 60)
    print(f"Patched:  {total_patched} files")
    print(f"Skipped:  {total_skipped} files (already had labels)")
    print(f"Dropped:  {total_dropped} rows total (unmappable dicom_ids)")
    print(f"Errors:   {len(errors)}")
    if errors:
        for path, msg in errors:
            print(f"  {path}: {msg}")
    if args.dry_run:
        print()
        print("DRY-RUN — no files were modified. Re-run without --dry-run to apply.")


if __name__ == "__main__":
    main()
