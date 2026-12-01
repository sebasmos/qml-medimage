## Results of the pooling and patch-size screen (pre-registered readings applied mechanically)

Cells: 44 (four sets, q = 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16), ten seeds each unless marked; merged rows that disagree: 0.

**Reading 1: "No encoder variant gives the QSVM a significant advantage over the balanced RBF" holds.** Cells with Holm p below 0.05 in favour of the QSVM (F1, exact sign-flip over the seeds, Holm over 44 cells): 0. Cells with the RBF significantly ahead: 0.

- **Reading 2 (vit32): pooling does not matter** (CLS minus mean patch, QSVM-minus-RBF F1 contrast averaged over q, mean over seeds +0.0005, 95 percent bootstrap interval [-0.0074, +0.0087], margin +-0.02).
- **Reading 2 (vit16): pooling does not matter** (CLS minus mean patch, QSVM-minus-RBF F1 contrast averaged over q, mean over seeds +0.0039, 95 percent bootstrap interval [+0.0008, +0.0070], margin +-0.02).
- **Reading 3 (cls): patch size does not matter** (ViT-B/16 minus ViT-B/32, same contrast, mean over seeds -0.0021, 95 percent bootstrap interval [-0.0075, +0.0039], margin +-0.02).
- **Reading 3 (mean): patch size does not matter** (ViT-B/16 minus ViT-B/32, same contrast, mean over seeds -0.0056, 95 percent bootstrap interval [-0.0127, +0.0017], margin +-0.02).

QSVM minus balanced RBF, test F1, mean over seeds (a star marks Holm p below 0.05 in favour of the QSVM, a dagger in favour of the RBF):

| set | q = 2 | q = 3 | q = 4 | q = 5 | q = 6 | q = 8 | q = 9 | q = 10 | q = 11 | q = 12 | q = 16 | mean over q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit32-in21k-cls | -0.001 | +0.000 | +0.013 | +0.010 | +0.008 | +0.004 | -0.001 | +0.005 | +0.003 | +0.009 | +0.001 | +0.005 |
| vit32-in21k-mean | +0.005 | +0.008 | +0.002 | +0.007 | +0.004 | +0.010 | +0.006 | -0.002 | +0.006 | +0.005 | -0.004 | +0.004 |
| vit16-in21k-cls | -0.010 | -0.003 | +0.010 | +0.020 | +0.015 | +0.003 | +0.003 | +0.001 | +0.002 | -0.004 | -0.007 | +0.003 |
| vit16-in21k-mean | -0.004 | +0.000 | -0.002 | +0.002 | -0.006 | -0.002 | -0.002 | +0.007 | +0.000 | -0.001 | -0.007 | -0.001 |

Mean test F1 over seeds and q (QSVM, linear, RBF):

| set | QSVM | linear | RBF |
|---|---|---|---|
| vit32-in21k-cls | 0.500 | 0.507 | 0.495 |
| vit32-in21k-mean | 0.491 | 0.494 | 0.487 |
| vit16-in21k-cls | 0.483 | 0.496 | 0.481 |
| vit16-in21k-mean | 0.488 | 0.502 | 0.489 |
