# Kernel Eigenvalue Spectrum: Effective Rank Summary (Experiment #35)

## What is Effective Rank?

Effective rank = exp(H), where H is the Shannon entropy of the normalized eigenvalue distribution of the kernel matrix K. A higher effective rank means eigenvalues are more uniformly distributed — the kernel explores a richer, more distributed feature space. A low effective rank (close to the PCA dimension d) means a few eigenvalues dominate: the kernel essentially collapses the input into a very low-dimensional space.

**Formula**: `eff_rank = exp(-Σ p_i · log(p_i))` where `p_i = λ_i / Σλ`

**Key insight**: The linear kernel K_L = X_norm @ X_norm.T (after PCA-q reduction) has at most q non-zero eigenvalues out of N=1896 training samples. With q=4 or q=6, the effective rank is bounded by q — meaning 99.7%+ of the kernel matrix eigenspace is zero. Classical SVM cannot distinguish minority-class samples in this collapsed space, causing F1 → 0. The quantum feature map implicitly operates in a 2^q-dimensional Hilbert space (16 or 64 dims for q=4/6), potentially enabling higher effective rank.

## Linear Kernel (K_L) Effective Rank Results

| Model           |   q | Kernel             |   N samples |   PCA dim |   PCA var % |   N pos. eigvals |   Effective Rank |   Max eigenvalue |   Min pos. eigenvalue |
|:----------------|----:|:-------------------|------------:|----------:|------------:|-----------------:|-----------------:|-----------------:|----------------------:|
| medsiglip-448   |   4 | K_L (linear norm.) |        1896 |         4 |        32.6 |                4 |             3.77 |          770.62  |                 342.4 |
| medsiglip-448   |   6 | K_L (linear norm.) |        1896 |         6 |        41.1 |                6 |             5.53 |          614.839 |                 205.8 |
| rad-dino        |   4 | K_L (linear norm.) |        1896 |         4 |         5.6 |                4 |             3.89 |          666.127 |                 378.7 |
| rad-dino        |   6 | K_L (linear norm.) |        1896 |         6 |         7.7 |                6 |             5.85 |          475.498 |                 256.2 |
| vit-patch32-cls |   4 | K_L (linear norm.) |        1896 |         4 |        28.4 |                4 |             3.86 |          627.526 |                 314.7 |
| vit-patch32-cls |   6 | K_L (linear norm.) |        1896 |         6 |        34.7 |                6 |             5.59 |          502.317 |                 183   |

## Quantum Kernel Spectrum: MedSigLIP-448 q=4 & q=6 (save_kernels jobs 11435934/35)

Kernel matrices saved via `--save_kernels` flag. Both K_quantum_train.npy files are 1896×1896.

| Model         |   q | Kernel   | N pos. eigvals | Eff Rank (Shannon) | Top-1 energy | Top-10 energy | vs Linear ratio |
|:--------------|----:|:---------|---------------:|-------------------:|-------------:|--------------:|----------------:|
| medsiglip-448 |   4 | Quantum  |           1133 |               6.86 |        46.0% |         94.1% |         **1.82×** |
| medsiglip-448 |   4 | Linear   |              4 |               3.77 |           —  |            —  |               — |
| medsiglip-448 |   6 | Quantum  |           1586 |              13.94 |        36.6% |         81.9% |         **2.52×** |
| medsiglip-448 |   6 | Linear   |              6 |               5.53 |           —  |            —  |               — |

**Key finding**: Quantum/linear effective rank ratio *increases* with qubit count (1.82× at q=4 → 2.52× at q=6), consistent with the quantum feature map exploiting a larger Hilbert space (2^q dims). The energy distribution also becomes more spread at q=6 (top-10 captures 81.9% vs 94.1% at q=4), indicating richer kernel geometry.

Combined comparison plot: `tests/analysis/#35/quantum_vs_linear_eigenspectrum_medsiglip_448_q4q6.png`

## Interpretation

The linear kernel K_L has exactly q non-zero eigenvalues (equal to the PCA dimension). This extreme low-rank structure (eff_rank ≈ q out of N=1896) means the kernel sees all samples projected onto a q-dimensional hyperplane — many samples become indistinguishable, forcing the linear/rbf SVM to predict the majority class. The quantum angle-encoding feature map creates interference patterns that (in principle) distribute information across the 2^q-dimensional Hilbert space, yielding higher effective rank and better minority-class separation.

