"""
balanced_comparison_summary.py
Reads seed_0/metrics_summary.csv from each (model, variant) and prints
a delta table showing effect of class_weight='balanced'.

Usage:
    python tests/balanced_comparison_summary.py [--base tests/balanced_comparison]
"""
import argparse
import pandas as pd
from pathlib import Path

MODELS = ["medsiglip-448", "rad-dino", "vit-patch32-cls"]
VARIANTS = ["unbalanced", "balanced"]
METRICS = ["test_accuracy", "test_auc", "test_f1", "test_recall", "test_precision"]


def load_result(base: Path, model: str, variant: str) -> dict | None:
    csv = base / model / variant / "seed_0" / "metrics_summary.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    result = {"model": model, "variant": variant}
    for m in METRICS:
        cols = [c for c in df.columns if m in c.lower()]
        result[m] = float(df[cols[0]].iloc[0]) if cols else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="tests/balanced_comparison")
    args = parser.parse_args()

    base = Path(args.base)
    rows, missing = [], []

    for model in MODELS:
        for variant in VARIANTS:
            r = load_result(base, model, variant)
            if r:
                rows.append(r)
            else:
                missing.append(f"{model}/{variant}")

    if not rows:
        print("No results yet. Run: bash tests/balanced_comparison.sh")
        return

    df = pd.DataFrame(rows)

    print("\n=== Class-balance comparison (Hybrid QSVM trace q8, data_type5, seed_0) ===\n")
    print(f"  {'Model':<20} {'Variant':<12} {'Acc':>7} {'AUC':>7} {'F1':>7} {'Rec':>7} {'Pre':>7}  Delta vs unbalanced")
    print(f"  {'-'*85}")

    for model in MODELS:
        sub = df[df["model"] == model]
        for variant in VARIANTS:
            r = sub[sub["variant"] == variant]
            if r.empty:
                print(f"  {model:<20} {variant:<12} {'—':>7} {'—':>7} {'—':>7} {'—':>7} {'—':>7}")
                continue
            acc = r["test_accuracy"].values[0]
            auc = r["test_auc"].values[0]
            f1  = r["test_f1"].values[0]
            rec = r["test_recall"].values[0]
            pre = r["test_precision"].values[0]

            base_r = sub[sub["variant"] == "unbalanced"]
            if not base_r.empty and variant == "balanced":
                da = acc - base_r["test_accuracy"].values[0]
                du = auc - base_r["test_auc"].values[0]
                df_ = f1  - base_r["test_f1"].values[0]
                tag = f"  Δacc={da:+.4f}  Δauc={du:+.4f}  Δf1={df_:+.4f}"
            elif variant == "unbalanced":
                tag = "  (baseline)"
            else:
                tag = ""

            print(f"  {model:<20} {variant:<12} {acc:>7.4f} {auc:>7.4f} {f1:>7.4f} {rec:>7.4f} {pre:>7.4f}{tag}")
        print()

    if missing:
        print(f"Missing ({len(missing)}): {', '.join(missing)}")


if __name__ == "__main__":
    main()
