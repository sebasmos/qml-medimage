"""
compare_preprocessing_summary.py
Reads metrics_summary.csv from each (model, variant) and prints a comparison table.

Usage:
    python tests/compare_preprocessing_summary.py [--base tests/preproc_comparison]
"""
import argparse
import os
import pandas as pd
from pathlib import Path


MODELS = ["medsiglip-448", "rad-dino", "vit-patch32-cls"]
VARIANTS = ["legacy", "fix_leakage", "pi_angles", "both"]
METRICS = ["test_accuracy", "test_auc", "test_f1"]


def load_result(base: Path, model: str, variant: str) -> dict | None:
    # seed_0 subdir (multi-seed mode with num_seeds=1)
    csv = base / model / variant / "seed_0" / "metrics_summary.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    row = df[df["split"] == "test"].iloc[0] if "split" in df.columns else df.iloc[0]
    result = {"model": model, "variant": variant}
    for m in METRICS:
        candidates = [c for c in df.columns if m in c.lower()]
        if candidates:
            result[m] = float(df[candidates[0]].iloc[0])
        else:
            result[m] = None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="tests/preproc_comparison")
    args = parser.parse_args()

    base = Path(args.base)
    rows = []
    missing = []

    for model in MODELS:
        for variant in VARIANTS:
            r = load_result(base, model, variant)
            if r:
                rows.append(r)
            else:
                missing.append(f"{model}/{variant}")

    if not rows:
        print("No results found yet. Run: bash tests/compare_preprocessing.sh")
        return

    df = pd.DataFrame(rows)

    print("\n=== Preprocessing Comparison (Hybrid QSVM trace q8, data_type5, seed_0) ===\n")
    for model in MODELS:
        sub = df[df["model"] == model]
        if sub.empty:
            continue
        print(f"  {model}")
        print(f"  {'Variant':<15} {'Acc':>7} {'AUC':>7} {'F1':>7}")
        print(f"  {'-'*40}")
        # Show legacy first as baseline
        for variant in VARIANTS:
            r = sub[sub["variant"] == variant]
            if r.empty:
                print(f"  {variant:<15} {'—':>7} {'—':>7} {'—':>7}")
                continue
            acc = r["test_accuracy"].values[0]
            auc = r["test_auc"].values[0]
            f1  = r["test_f1"].values[0]

            # Delta vs legacy
            leg = sub[sub["variant"] == "legacy"]
            if not leg.empty and variant != "legacy":
                da = acc - leg["test_accuracy"].values[0]
                du = auc - leg["test_auc"].values[0]
                df_ = f1  - leg["test_f1"].values[0]
                tag = f"  Δ {da:+.4f}  {du:+.4f}  {df_:+.4f}"
            else:
                tag = "  (baseline)"

            print(f"  {variant:<15} {acc:>7.4f} {auc:>7.4f} {f1:>7.4f}{tag}")
        print()

    if missing:
        print(f"Missing results ({len(missing)}):")
        for m in missing:
            print(f"  {m}")


if __name__ == "__main__":
    main()
