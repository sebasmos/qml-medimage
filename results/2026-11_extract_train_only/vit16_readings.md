## Results of the pooling and patch-size screen (train-only MinMax, post hoc)

Cells: 44 (four sets, q = 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16), ten seeds each.

**Reading 1: "No encoder variant gives the QSVM a significant advantage over the balanced RBF" holds.** Cells with Holm p below 0.05 in favour of the QSVM: 0. Cells with the RBF significantly ahead: 0.

- **Reading 2 (vit32): pooling does not matter** (mean over seeds -0.0010, 95 percent bootstrap interval [-0.0089, +0.0066], margin +-0.02).
- **Reading 2 (vit16): pooling does not matter** (mean over seeds +0.0027, 95 percent bootstrap interval [+0.0004, +0.0051], margin +-0.02).
- **Reading 3 (cls): patch size does not matter** (mean over seeds -0.0002, 95 percent bootstrap interval [-0.0067, +0.0083], margin +-0.02).
- **Reading 3 (mean): patch size does not matter** (mean over seeds -0.0040, 95 percent bootstrap interval [-0.0112, +0.0035], margin +-0.02).

| set | q = 2 | q = 3 | q = 4 | q = 5 | q = 6 | q = 8 | q = 9 | q = 10 | q = 11 | q = 12 | q = 16 | mean over q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit32-in21k-cls | -0.004 | +0.000 | +0.010 | +0.007 | +0.005 | +0.004 | -0.003 | +0.002 | +0.000 | +0.001 | +0.000 | +0.002 |
| vit32-in21k-mean | +0.003 | +0.006 | +0.002 | +0.011 | +0.003 | +0.006 | +0.006 | -0.005 | +0.005 | +0.004 | -0.007 | +0.003 |
| vit16-in21k-cls | -0.013 | -0.004 | +0.009 | +0.018 | +0.013 | +0.006 | +0.004 | -0.003 | -0.002 | -0.004 | -0.004 | +0.002 |
| vit16-in21k-mean | -0.004 | -0.001 | -0.000 | +0.003 | -0.006 | -0.004 | -0.001 | +0.007 | +0.003 | -0.002 | -0.006 | -0.001 |
