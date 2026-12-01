# Device check of the ViT-B/16 embeddings: CPU re-extraction of seeds 1 to 3 against the GPU originals

## Embeddings (relative L2 difference per image, CPU copy against GPU original)

| seed | variant | rows | embedding columns | median | largest |
|---|---|---|---|---|---|
| 1 | cls | 2369 | 768 | 5.73e-04 | 1.06e-02 |
| 1 | mean | 2369 | 768 | 5.80e-04 | 1.20e-02 |
| 2 | cls | 2372 | 768 | 5.72e-04 | 9.70e-03 |
| 2 | mean | 2372 | 768 | 5.80e-04 | 1.17e-02 |
| 3 | cls | 2371 | 768 | 5.64e-04 | 1.25e-02 |
| 3 | mean | 2371 | 768 | 5.76e-04 | 1.20e-02 |

## Screen: quantum-minus-RBF F1 contrast, CPU copy against GPU original (18 cells)

Largest absolute difference 0.0025, mean absolute difference 0.0001; largest difference of the quantum-kernel F1 itself 0.0025.

**Reading (pre-registered): the extraction device does not matter for the screen** (rule: at most 0.01 in every one of the 18 cells and at most 0.003 on average; cells present: 18).

