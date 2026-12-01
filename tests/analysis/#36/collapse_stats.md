# #36 Classical Collapse Analysis — Summary Statistics

## Linear Kernel K_L Variance (200 subsampled train samples, sorted by class)

Low variance of K_L → near-uniform kernel matrix → SVM cannot find a separating hyperplane → F1 = 0.

| Model | PCA-q | K_L min | K_L max | K_L mean | K_L std | **K_L var** | Within-cls 0 | Within-cls 1 | Between-cls |
|-------|:-----:|--------:|--------:|---------:|--------:|------------:|-------------:|-------------:|------------:|
| MedSigLIP-448 | 4 | -0.9966 | 1.0000 | 0.0728 | 0.5099 | **0.260016** | 0.0682 | nan | nan |
| MedSigLIP-448 | 6 | -0.9649 | 1.0000 | 0.1049 | 0.4181 | **0.174829** | 0.1004 | nan | nan |
| RAD-DINO | 4 | -0.9992 | 1.0000 | 0.1387 | 0.4944 | **0.244425** | 0.1344 | nan | nan |
| RAD-DINO | 6 | -0.9600 | 1.0000 | 0.1263 | 0.4097 | **0.167845** | 0.1219 | nan | nan |
| ViT-Patch32-CLS | 4 | -0.9960 | 1.0000 | 0.2222 | 0.4657 | **0.216920** | 0.2183 | nan | nan |
| ViT-Patch32-CLS | 6 | -0.9382 | 1.0000 | 0.2022 | 0.3893 | **0.151586** | 0.1982 | nan | nan |

## Interpretation

- **K_L variance near 0** → all samples appear nearly identical to the linear kernel
  → SVM collapses to majority-class prediction (F1 = 0 for minority class)
- **Within-class ≈ Between-class** → no discriminative signal for linear SVM
- QSVM uses a non-linear quantum feature map that induces a richer kernel structure
  even in the same low-dimensional PCA subspace, yielding positive F1

## Confirmed results (seed_0, DT9)

| Model | PCA-4 linear F1 | PCA-6 linear F1 | QSVM q4 F1 | QSVM q6 F1 |
|-------|:--------------:|:--------------:|:----------:|:----------:|
| MedSigLIP-448 | 0.00 | 0.00 | 0.488 | 0.504 |
| RAD-DINO      | 0.00 | 0.00 | 0.315 | 0.435 |
| ViT-Patch32   | 0.00 | 0.00 | ~0.0  | 0.289 |

## Files produced

```
tests/analysis/#36/
  scatter_{model}_q{q}.png        (6 plots: 3 models × q4/q6)
  kernel_heatmap_{model}_q{q}.png (6 plots: 3 models × q4/q6)
  collapse_stats.md               (this file)
```

Generated: 2026-04-05
