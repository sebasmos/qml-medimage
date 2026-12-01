# X4 equivalence summary (train-only per-seed inputs, post hoc)

Tie counts (s20 TO): 0.01=3/11, 0.02=7/11, 0.03=7/11, 0.05 (post hoc)=10/11.
Tie counts (s20 stored T): 0.01=3/11, 0.02=7/11, 0.03=7/11, 0.05=10/11.

| row | cells | mean diff | 90% interval | bound | tie 0.01/0.02/0.03/0.05 | Holm TOST p (0.01/0.02/0.03/0.05) | cells Holm 0.02 |
|---|---|---|---|---|---|---|---|
| Band B: QSVM against class-weighted RBF | 33 | -0.0001 | [-0.0022, +0.0019] | 0.0022 | yes/yes/yes/yes | 0.000146/4.22e-07/1.18e-08/1.22e-10 | 7/33 |
| Band B: QSVM against class-weighted linear | 33 | -0.0040 | [-0.0078, +0.0000] | 0.0078 | no/yes/yes/yes | 0.139/0.000443/9.16e-06/6.74e-08 | 2/33 |
| Band B: QSVM against tuned RBF | 33 | -0.0063 | [-0.0096, -0.0031] | 0.0096 | no/yes/yes/yes | 0.339/0.00044/5.26e-06/2.59e-08 | 0/33 |
| Best tuned classical model on the same reduced features | 6 | -0.0035 | [-0.0099, +0.0025] | 0.0099 | no/yes/yes/yes | 0.339/0.00439/0.000151/1.5e-06 | 2/6 |
| Ten public datasets: QSVM against class-balanced RBF | 16 | -0.0013 | [-0.0061, +0.0036] | 0.0061 | no/yes/yes/yes | 0.0816/0.000578/2.01e-05/2.23e-07 | 8/16 |
| MNIST and Fashion-MNIST: QSVM (tuned C) against tuned RBF, unweighted | 48 | -0.0012 | [-0.0020, -0.0004] | 0.0020 | yes/yes/yes/yes | 1.76e-07/2.13e-10/4.67e-12/4.1e-14 | 46/48 |
| MNIST and Fashion-MNIST: QSVM (tuned C) against tuned RBF, class-weighted | 48 | -0.0014 | [-0.0021, -0.0006] | 0.0021 | yes/yes/yes/yes | 1.41e-07/1.49e-10/3.14e-12/2.68e-14 | 45/48 |
| Ten public datasets: QSVM against class-balanced linear | 16 | +0.0184 | [+0.0065, +0.0319] | 0.0319 | no/no/no/yes | 1/0.945/0.0116/8.6e-06 | 2/16 |
| Second chest set: QSVM against class-weighted linear | 16 | -0.0123 | [-0.0270, +0.0024] | 0.0270 | no/no/no/yes | 1/0.83/0.122/0.0036 | 0/16 |
| Band A: QSVM against unweighted linear | 33 | +0.1808 | [+0.1449, +0.2159] | 0.2159 | no/no/no/no | 1/1/1/1 | 4/33 |
| QSVM against random forest (reduced features) | 6 | +0.0325 | [+0.0208, +0.0438] | 0.0438 | no/no/no/yes | 1/1/1/0.0425 | 0/6 |
