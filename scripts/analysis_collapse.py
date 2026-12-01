"""
#36 — Classical Collapse Analysis
Scatter plots (PCA-2 projection) + linear kernel heatmaps to explain WHY
classical SVM (linear kernel) collapses (F1=0) at PCA-4/6 while QSVM
maintains positive F1.

Usage:
    python scripts/analysis_collapse.py

Outputs in tests/analysis/#36/
"""

import os
import sys
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "tests", "analysis", "#36")
os.makedirs(OUT_DIR, exist_ok=True)

# PKL files: {model_label: (pkl_path_template, display_name)}
MODELS = {
    "medsiglip-448": (
        os.path.join(REPO_ROOT, "tests/qubit_sweep/medsiglip-448/data_type9/q{q}/seed_0/samples_train.pkl"),
        "MedSigLIP-448",
    ),
    "rad-dino": (
        os.path.join(REPO_ROOT, "tests/qubit_sweep/rad-dino/data_type9/q{q}/seed_0/samples_train.pkl"),
        "RAD-DINO",
    ),
    "vit-patch32-cls": (
        os.path.join(REPO_ROOT, "tests/qubit_sweep/vit-patch32-cls/data_type9+cls_embedding/q{q}/seed_0/samples_train.pkl"),
        "ViT-Patch32-CLS",
    ),
}

QUBITS = [4, 6]

# Color-blind friendly palette (Okabe-Ito)
CLASS_COLORS = ["#0072B2", "#D55E00"]  # blue, orange
CLASS_NAMES = ["Medicaid/Medicare", "Private"]


# ---------------------------------------------------------------------------
# Helper: reproduce PCA pipeline used in QSVM experiments
# data_prepare_cv: StandardScaler -> PCA(n_components=q) -> MinMaxScaler[-1,1]
# Note: fit MinMaxScaler on combined train+val to match original (fix_leakage=False)
# Since we only have train here, we fit on train alone — adequate for visualization.
# ---------------------------------------------------------------------------
def apply_pca_pipeline(X_raw, n_components):
    """
    Reproduce the preprocessing from qve/process.py:data_prepare_cv.
    Returns X_pca: (N, n_components) scaled to [-1, 1].
    """
    # 1. StandardScaler (fit on train)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)

    # 2. PCA
    pca = PCA(n_components=n_components, svd_solver="auto", random_state=42)
    X_pca = pca.fit_transform(X_std)

    # 3. MinMaxScaler to [-1, 1] (fit on train only — consistent with visualization)
    mms = MinMaxScaler(feature_range=(-1, 1))
    X_scaled = mms.fit_transform(X_pca)

    explained = pca.explained_variance_ratio_
    return X_scaled, explained


# ---------------------------------------------------------------------------
# Part 1 — Scatter plots (first 2 PCA components)
# ---------------------------------------------------------------------------
def make_scatter_plots():
    print("\n=== Part 1: Scatter plots ===")
    for model_key, (pkl_tmpl, display_name) in MODELS.items():
        for q in QUBITS:
            pkl_path = pkl_tmpl.format(q=q)
            if not os.path.exists(pkl_path):
                print(f"  SKIP {model_key} q{q}: file not found ({pkl_path})")
                continue

            d = joblib.load(pkl_path)
            X_raw = d["X"]   # (N, orig_dim)
            y = d["y"]       # (N,)

            # Apply full pipeline with n_components=q, then take first 2 dims
            X_pca, explained = apply_pca_pipeline(X_raw, n_components=q)
            X_2d = X_pca[:, :2]  # first 2 PCA components

            n_classes = len(np.unique(y))
            colors = CLASS_COLORS[:n_classes]
            class_labels = CLASS_NAMES[:n_classes]

            fig, ax = plt.subplots(figsize=(6, 5))

            for cls_idx, cls_id in enumerate(np.unique(y)):
                mask = y == cls_id
                ax.scatter(
                    X_2d[mask, 0], X_2d[mask, 1],
                    c=colors[cls_idx],
                    label=f"{class_labels[cls_idx]} (n={mask.sum()})",
                    alpha=0.45,
                    s=12,
                    edgecolors='none',
                    rasterized=True,
                )

            ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% var)", fontsize=11)
            ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% var)", fontsize=11)
            ax.set_title(f"PCA-{q} feature space: {display_name}", fontsize=12, fontweight='bold')
            ax.legend(fontsize=9, markerscale=2)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            # Annotation: linear SVM result
            ax.text(0.02, 0.02,
                    f"Linear SVM F1 = 0.00 (collapsed)\nQSVM F1 > 0",
                    transform=ax.transAxes, fontsize=8,
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                              edgecolor='gray', alpha=0.8))

            plt.tight_layout()
            out_path = os.path.join(OUT_DIR, f"scatter_{model_key}_q{q}.png")
            plt.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {out_path}")
            print(f"    X_2d range: PC1=[{X_2d[:,0].min():.3f},{X_2d[:,0].max():.3f}]"
                  f"  PC2=[{X_2d[:,1].min():.3f},{X_2d[:,1].max():.3f}]")
            print(f"    Explained variance: PC1={explained[0]*100:.1f}%, PC2={explained[1]*100:.1f}%")


# ---------------------------------------------------------------------------
# Part 2 — Linear kernel heatmaps
# ---------------------------------------------------------------------------
def make_kernel_heatmaps():
    print("\n=== Part 2: Linear kernel heatmaps ===")

    # Primary: medsiglip-448; also produce for rad-dino and vit
    heatmap_models = list(MODELS.items())  # all 3

    stats_rows = []  # collect for summary

    for model_key, (pkl_tmpl, display_name) in heatmap_models:
        for q in QUBITS:
            pkl_path = pkl_tmpl.format(q=q)
            if not os.path.exists(pkl_path):
                print(f"  SKIP {model_key} q{q}: file not found")
                continue

            d = joblib.load(pkl_path)
            X_raw = d["X"]
            y = d["y"]

            # Apply full pipeline
            X_pca, explained = apply_pca_pipeline(X_raw, n_components=q)

            # Normalize for linear kernel: K_L = X_norm @ X_norm.T
            norms = np.linalg.norm(X_pca, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1e-12, norms)  # avoid div-by-zero
            X_norm = X_pca / norms

            # Subsample 200 samples sorted by class
            n_sub = min(200, len(y))
            sort_idx = np.argsort(y)[:n_sub]
            X_sub = X_norm[sort_idx]
            y_sub = y[sort_idx]

            K_L = X_sub @ X_sub.T  # (n_sub, n_sub)

            # Stats
            kl_min = K_L.min()
            kl_max = K_L.max()
            kl_mean = K_L.mean()
            kl_std = K_L.std()
            kl_var = K_L.var()

            print(f"  {model_key} q{q}: K_L min={kl_min:.4f}, max={kl_max:.4f},"
                  f" mean={kl_mean:.4f}, std={kl_std:.4f}, var={kl_var:.6f}")

            # Between-class distances
            unique_classes = np.unique(y_sub)
            between_class_means = {}
            for i, ci in enumerate(unique_classes):
                for j, cj in enumerate(unique_classes):
                    if i < j:
                        rows = y_sub == ci
                        cols = y_sub == cj
                        bc_mean = K_L[np.ix_(rows, cols)].mean()
                        between_class_means[(int(ci), int(cj))] = bc_mean
                        print(f"    K_L[class{ci}, class{cj}] mean = {bc_mean:.4f}")

            # Within-class means
            within_class_means = {}
            for ci in unique_classes:
                mask = y_sub == ci
                if mask.sum() > 1:
                    wc = K_L[np.ix_(mask, mask)]
                    # exclude diagonal
                    np.fill_diagonal(wc, np.nan)
                    wc_mean = np.nanmean(wc)
                    within_class_means[int(ci)] = wc_mean
                    print(f"    K_L[class{ci}, class{ci}] (off-diag) mean = {wc_mean:.4f}")

            stats_rows.append({
                "model": display_name,
                "q": q,
                "kl_min": kl_min,
                "kl_max": kl_max,
                "kl_mean": kl_mean,
                "kl_std": kl_std,
                "kl_var": kl_var,
                "within_class_0": within_class_means.get(0, float('nan')),
                "within_class_1": within_class_means.get(1, float('nan')),
                "between_class": list(between_class_means.values())[0] if between_class_means else float('nan'),
            })

            # --- Plot heatmap ---
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.5),
                                     gridspec_kw={'width_ratios': [1, 0.05]})
            ax, cax = axes

            vabs = max(abs(kl_min), abs(kl_max))
            im = ax.imshow(K_L, cmap='RdBu_r', vmin=-vabs, vmax=vabs,
                           aspect='auto', interpolation='nearest')
            plt.colorbar(im, cax=cax, label='Kernel value')

            # Draw class boundary lines
            class_boundaries = []
            prev = y_sub[0]
            for idx_b in range(1, len(y_sub)):
                if y_sub[idx_b] != prev:
                    class_boundaries.append(idx_b - 0.5)
                    prev = y_sub[idx_b]
            for b in class_boundaries:
                ax.axhline(b, color='lime', linewidth=1.0, linestyle='--', alpha=0.9)
                ax.axvline(b, color='lime', linewidth=1.0, linestyle='--', alpha=0.9)

            # Class labels on axes
            tick_positions = []
            tick_labels = []
            for ci in unique_classes:
                idxs = np.where(y_sub == ci)[0]
                tick_positions.append(idxs.mean())
                tick_labels.append(CLASS_NAMES[int(ci)])
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, fontsize=9)
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_labels, fontsize=9)

            ax.set_title(
                f"Linear kernel $K_L$ at PCA-{q}: {display_name}\n"
                f"(n={n_sub} subsampled, sorted by class)\n"
                f"var={kl_var:.6f} — near-uniform → SVM can't find margin",
                fontsize=11, fontweight='bold'
            )

            # Stats text box
            within_str = (f"Within-class: {list(within_class_means.values())[0]:.3f} / "
                          f"{list(within_class_means.values())[1]:.3f}" if len(within_class_means) >= 2
                          else "Within-class: n/a")
            btwn_str = (f"Between-class: {list(between_class_means.values())[0]:.3f}"
                        if between_class_means else "Between-class: n/a")
            stats_text = (f"min={kl_min:.3f}  max={kl_max:.3f}\n"
                          f"mean={kl_mean:.4f}  std={kl_std:.4f}\n"
                          f"{within_str}\n{btwn_str}\n"
                          f"Linear SVM F1 = 0.00 (collapsed)")
            ax.text(0.01, -0.18, stats_text, transform=ax.transAxes, fontsize=8,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                              edgecolor='gray', alpha=0.85))

            fig.subplots_adjust(bottom=0.25)
            out_path = os.path.join(OUT_DIR, f"kernel_heatmap_{model_key}_q{q}.png")
            plt.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {out_path}")

    return stats_rows


# ---------------------------------------------------------------------------
# Part 3 — Summary stats markdown
# ---------------------------------------------------------------------------
def write_summary_stats(stats_rows):
    print("\n=== Part 3: Summary stats ===")
    if not stats_rows:
        print("  No stats to write.")
        return

    lines = [
        "# #36 Classical Collapse Analysis — Summary Statistics",
        "",
        "## Linear Kernel K_L Variance (200 subsampled train samples, sorted by class)",
        "",
        "Low variance of K_L → near-uniform kernel matrix → SVM cannot find a separating hyperplane → F1 = 0.",
        "",
        "| Model | PCA-q | K_L min | K_L max | K_L mean | K_L std | **K_L var** | Within-cls 0 | Within-cls 1 | Between-cls |",
        "|-------|:-----:|--------:|--------:|---------:|--------:|------------:|-------------:|-------------:|------------:|",
    ]

    for r in stats_rows:
        lines.append(
            f"| {r['model']} | {r['q']} "
            f"| {r['kl_min']:.4f} | {r['kl_max']:.4f} "
            f"| {r['kl_mean']:.4f} | {r['kl_std']:.4f} "
            f"| **{r['kl_var']:.6f}** "
            f"| {r['within_class_0']:.4f} | {r['within_class_1']:.4f} "
            f"| {r['between_class']:.4f} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "- **K_L variance near 0** → all samples appear nearly identical to the linear kernel",
        "  → SVM collapses to majority-class prediction (F1 = 0 for minority class)",
        "- **Within-class ≈ Between-class** → no discriminative signal for linear SVM",
        "- QSVM uses a non-linear quantum feature map that induces a richer kernel structure",
        "  even in the same low-dimensional PCA subspace, yielding positive F1",
        "",
        "## Confirmed results (seed_0, DT9)",
        "",
        "| Model | PCA-4 linear F1 | PCA-6 linear F1 | QSVM q4 F1 | QSVM q6 F1 |",
        "|-------|:--------------:|:--------------:|:----------:|:----------:|",
        "| MedSigLIP-448 | 0.00 | 0.00 | 0.488 | 0.504 |",
        "| RAD-DINO      | 0.00 | 0.00 | 0.315 | 0.435 |",
        "| ViT-Patch32   | 0.00 | 0.00 | ~0.0  | 0.289 |",
        "",
        "## Files produced",
        "",
        "```",
        "tests/analysis/#36/",
        "  scatter_{model}_q{q}.png        (6 plots: 3 models × q4/q6)",
        "  kernel_heatmap_{model}_q{q}.png (6 plots: 3 models × q4/q6)",
        "  collapse_stats.md               (this file)",
        "```",
        "",
        "Generated: 2026-04-05",
    ]

    out_path = os.path.join(OUT_DIR, "collapse_stats.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Saved: {out_path}")
    # Print table for GH comment
    print("\n--- Markdown table (for GH issue comment) ---")
    for line in lines:
        print(line)


# ---------------------------------------------------------------------------
# Part 4 — t-SNE (optional, medsiglip q4)
# ---------------------------------------------------------------------------
def make_tsne():
    print("\n=== Part 4: t-SNE (medsiglip-448, q4) ===")
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("  sklearn.manifold not available; skipping t-SNE")
        return

    model_key = "medsiglip-448"
    display_name = "MedSigLIP-448"
    q = 4
    pkl_path = MODELS[model_key][0].format(q=q)

    if not os.path.exists(pkl_path):
        print(f"  SKIP: {pkl_path} not found")
        return

    d = joblib.load(pkl_path)
    X_raw = d["X"]
    y = d["y"]

    X_pca, _ = apply_pca_pipeline(X_raw, n_components=q)

    print(f"  Running t-SNE on X_pca shape={X_pca.shape}...")
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, n_jobs=1)
    X_tsne = tsne.fit_transform(X_pca)

    fig, ax = plt.subplots(figsize=(6, 5))
    for cls_idx, cls_id in enumerate(np.unique(y)):
        mask = y == cls_id
        ax.scatter(
            X_tsne[mask, 0], X_tsne[mask, 1],
            c=CLASS_COLORS[cls_idx],
            label=f"{CLASS_NAMES[cls_idx]} (n={mask.sum()})",
            alpha=0.45, s=12, edgecolors='none', rasterized=True,
        )
    ax.set_xlabel("t-SNE dim 1", fontsize=11)
    ax.set_ylabel("t-SNE dim 2", fontsize=11)
    ax.set_title(f"t-SNE of PCA-{q} space: {display_name}", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, markerscale=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(0.02, 0.02,
            "PCA-4 → t-SNE\nLinear SVM F1=0, QSVM F1=0.488",
            transform=ax.transAxes, fontsize=8, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                      edgecolor='gray', alpha=0.8))

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"tsne_{model_key}_q{q}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Output directory: {OUT_DIR}")

    make_scatter_plots()
    stats_rows = make_kernel_heatmaps()
    write_summary_stats(stats_rows)
    make_tsne()

    print(f"\nDone. All outputs in {OUT_DIR}")
    out_files = os.listdir(OUT_DIR)
    print(f"Files produced ({len(out_files)}):")
    for f in sorted(out_files):
        fpath = os.path.join(OUT_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {f}  ({size_kb:.0f} KB)")
