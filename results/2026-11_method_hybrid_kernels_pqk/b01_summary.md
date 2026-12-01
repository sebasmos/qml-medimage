# B01 summary: the tuned, bandwidth-matched and hybrid comparisons on public non-medical data (readings of RUNBOOK row B01 applied mechanically)

Cells: 80 unplanted (dataset, q, contrast) cells with a classical counterpart (reading 1 family); seeds per cell: dyrk1a q=4: 100, dyrk1a q=8: 100, dyrk1a q=12: 100, dyrk1a q=64: 100, fmnist_coat_pullover q=4: 100, fmnist_coat_pullover q=8: 100, fmnist_coat_pullover q=12: 100, fmnist_coat_pullover q=64: 100.

**Reading 1: some quantum or hybrid methods are ahead.** Ahead = mean test-AUC difference above 0.002 and Holm-corrected one-sided sign-flip p below 0.05 over all 80 cells: 2 cells: fmnist_coat_pullover q = 64: HB_avg minus C7t_avg +0.0064 (Holm p 0.000); fmnist_coat_pullover q = 64: HB_cka_select minus C7t_cka_select +0.0039 (Holm p 0.027). The classical counterpart is significantly ahead (mean below -0.002, Holm p below 0.05) in 42 cells.

**Reading 2: the three headline contrasts** (test AUC, mean difference over seeds, 90 percent interval, wins/ties/losses, bound = smallest margin that contains the interval; tie at 0.01 if the bound is at most 0.01):

| dataset | q | contrast | seeds | mean | 90% interval | W/T/L | bound | tie at 0.01 |
|---|---|---|---|---|---|---|---|---|
| dyrk1a | 4 | fid_cv minus rbf_cv | 100 | -0.0386 | [-0.0446, -0.0327] | 13/1/86 | 0.0446 | no |
| dyrk1a | 4 | pqk_cv minus rbf_cv | 100 | -0.0020 | [-0.0061, +0.0022] | 45/1/54 | 0.0061 | yes |
| dyrk1a | 4 | HB_alignf minus C7t_alignf | 100 | +0.0034 | [-0.0003, +0.0070] | 51/0/49 | 0.0070 | yes |
| dyrk1a | 8 | fid_cv minus rbf_cv | 100 | -0.0266 | [-0.0325, -0.0206] | 20/1/79 | 0.0325 | no |
| dyrk1a | 8 | pqk_cv minus rbf_cv | 100 | +0.0018 | [-0.0033, +0.0069] | 55/0/45 | 0.0069 | yes |
| dyrk1a | 8 | HB_alignf minus C7t_alignf | 100 | -0.0055 | [-0.0085, -0.0025] | 41/0/59 | 0.0085 | yes |
| dyrk1a | 12 | fid_cv minus rbf_cv | 100 | -0.0028 | [-0.0085, +0.0031] | 37/2/61 | 0.0085 | yes |
| dyrk1a | 12 | pqk_cv minus rbf_cv | 100 | +0.0028 | [-0.0016, +0.0072] | 45/1/54 | 0.0072 | yes |
| dyrk1a | 12 | HB_alignf minus C7t_alignf | 100 | -0.0047 | [-0.0071, -0.0021] | 38/1/61 | 0.0071 | yes |
| dyrk1a | 64 | fid_cv minus rbf_cv | 100 | -0.0038 | [-0.0055, -0.0021] | 27/1/72 | 0.0055 | yes |
| dyrk1a | 64 | pqk_cv minus rbf_cv | 100 | -0.0037 | [-0.0062, -0.0012] | 40/1/59 | 0.0062 | yes |
| dyrk1a | 64 | HB_alignf minus C7t_alignf | 100 | -0.0001 | [-0.0022, +0.0021] | 53/0/47 | 0.0022 | yes |
| fmnist_coat_pullover | 4 | fid_cv minus rbf_cv | 100 | -0.0134 | [-0.0159, -0.0110] | 15/0/85 | 0.0159 | no |
| fmnist_coat_pullover | 4 | pqk_cv minus rbf_cv | 100 | -0.0025 | [-0.0040, -0.0011] | 37/0/63 | 0.0040 | yes |
| fmnist_coat_pullover | 4 | HB_alignf minus C7t_alignf | 100 | -0.0043 | [-0.0065, -0.0020] | 39/0/61 | 0.0065 | yes |
| fmnist_coat_pullover | 8 | fid_cv minus rbf_cv | 100 | -0.0171 | [-0.0195, -0.0147] | 13/0/87 | 0.0195 | no |
| fmnist_coat_pullover | 8 | pqk_cv minus rbf_cv | 100 | -0.0011 | [-0.0028, +0.0005] | 46/0/54 | 0.0028 | yes |
| fmnist_coat_pullover | 8 | HB_alignf minus C7t_alignf | 100 | -0.0146 | [-0.0171, -0.0122] | 11/1/88 | 0.0171 | no |
| fmnist_coat_pullover | 12 | fid_cv minus rbf_cv | 100 | -0.0072 | [-0.0088, -0.0057] | 15/1/84 | 0.0088 | yes |
| fmnist_coat_pullover | 12 | pqk_cv minus rbf_cv | 100 | -0.0029 | [-0.0042, -0.0016] | 29/1/70 | 0.0042 | yes |
| fmnist_coat_pullover | 12 | HB_alignf minus C7t_alignf | 100 | -0.0106 | [-0.0124, -0.0088] | 15/0/85 | 0.0124 | no |
| fmnist_coat_pullover | 64 | fid_cv minus rbf_cv | 100 | -0.0019 | [-0.0027, -0.0011] | 28/3/69 | 0.0027 | yes |
| fmnist_coat_pullover | 64 | pqk_cv minus rbf_cv | 100 | -0.0014 | [-0.0028, +0.0002] | 33/1/66 | 0.0028 | yes |
| fmnist_coat_pullover | 64 | HB_alignf minus C7t_alignf | 100 | +0.0029 | [+0.0013, +0.0047] | 61/1/38 | 0.0047 | yes |

**Reported separately (quantum against quantum, not part of reading 1; Holm over its own 16 cells):** projected minus fidelity kernel, test AUC.

| dataset | q | contrast | seeds | mean | 90% interval | W/T/L | Holm p (projected ahead) |
|---|---|---|---|---|---|---|---|
| dyrk1a | 4 | pqk_cv minus fid_cv | 100 | +0.0366 | [+0.0299, +0.0433] | 81/0/19 | 0.000 |
| dyrk1a | 4 | pqk_rule minus fid_rule | 100 | +0.0026 | [-0.0035, +0.0085] | 53/0/47 | 1.000 |
| dyrk1a | 8 | pqk_cv minus fid_cv | 100 | +0.0284 | [+0.0234, +0.0333] | 78/0/22 | 0.000 |
| dyrk1a | 8 | pqk_rule minus fid_rule | 100 | +0.0008 | [-0.0032, +0.0048] | 56/1/43 | 1.000 |
| dyrk1a | 12 | pqk_cv minus fid_cv | 100 | +0.0056 | [+0.0016, +0.0094] | 58/1/41 | 0.090 |
| dyrk1a | 12 | pqk_rule minus fid_rule | 100 | -0.0221 | [-0.0259, -0.0183] | 16/1/83 | 1.000 |
| dyrk1a | 64 | pqk_cv minus fid_cv | 100 | +0.0001 | [-0.0027, +0.0029] | 49/0/51 | 1.000 |
| dyrk1a | 64 | pqk_rule minus fid_rule | 100 | +0.0017 | [+0.0002, +0.0033] | 54/2/44 | 0.223 |
| fmnist_coat_pullover | 4 | pqk_cv minus fid_cv | 100 | +0.0109 | [+0.0083, +0.0135] | 76/0/24 | 0.000 |
| fmnist_coat_pullover | 4 | pqk_rule minus fid_rule | 100 | -0.0232 | [-0.0269, -0.0194] | 18/1/81 | 1.000 |
| fmnist_coat_pullover | 8 | pqk_cv minus fid_cv | 100 | +0.0160 | [+0.0133, +0.0187] | 85/0/15 | 0.000 |
| fmnist_coat_pullover | 8 | pqk_rule minus fid_rule | 100 | +0.0089 | [+0.0067, +0.0111] | 77/1/22 | 0.000 |
| fmnist_coat_pullover | 12 | pqk_cv minus fid_cv | 100 | +0.0043 | [+0.0027, +0.0060] | 66/3/31 | 0.000 |
| fmnist_coat_pullover | 12 | pqk_rule minus fid_rule | 100 | +0.0028 | [+0.0015, +0.0040] | 63/1/36 | 0.003 |
| fmnist_coat_pullover | 64 | pqk_cv minus fid_cv | 100 | +0.0005 | [-0.0008, +0.0018] | 44/2/54 | 1.000 |
| fmnist_coat_pullover | 64 | pqk_rule minus fid_rule | 100 | +0.0110 | [+0.0090, +0.0133] | 88/0/12 | 0.000 |

**Reading 3 (positive control, labels planted from the projected kernel, 10 percent flipped): dyrk1a q = 8: pqk_cv minus rbf_cv +0.0091 [+0.0067, +0.0115] over 100 seeds, detected; dyrk1a q = 64: pqk_cv minus rbf_cv +0.0110 [+0.0085, +0.0134] over 100 seeds, detected; fmnist_coat_pullover q = 8: pqk_cv minus rbf_cv +0.0012 [-0.0007, +0.0031] over 100 seeds, NOT detected; fmnist_coat_pullover q = 64: pqk_cv minus rbf_cv +0.0069 [+0.0050, +0.0086] over 100 seeds, detected.** A planted advantage that is detected means a null result on the same data is informative; one that is not detected means the exclusion statements for that data set have no calibration.

**Reading 4 (concentration at q = 64):** dyrk1a q = 64: share of near-zero off-diagonal training entries 0.131 at angle scale 1, 0.000 at the bandwidth rule (not as stated); fmnist_coat_pullover q = 64: share of near-zero off-diagonal training entries 0.041 at angle scale 1, 0.000 at the bandwidth rule (not as stated).

## Added after the independent review of 4 Nov (not part of any pre-registered reading)

**Reading 1 under the family as registered.** The registered family had 88 cells (it included `pqk_cv` minus `fid_cv`): 7 cells are ahead by the rule (the five projected-over-fidelity cells and the two hybrid cells below); after the clarification the family has 80 cells and 2 ahead. The clarification was written after a test run of the aggregator on about 40 percent of the runs had shown `pqk_cv` minus `fid_cv` positive; the second quantum-against-quantum contrast, `pqk_rule` minus `fid_rule`, was added to the separate table and was never registered.

**The two hybrid cells against the tuned RBF itself** (Fashion-MNIST, 64 qubits; contrasts added after the review): the hybrid sets are ahead of their matched classical sets because those sets sit below the tuned RBF.

| contrast | mean | 90% interval | wins |
|---|---|---|---|
| HB_avg minus rbf_cv | -0.0034 | [-0.0044, -0.0024] | 23/100 |
| HB_cka_select minus rbf_cv | +0.0009 | [-0.0005, +0.0024] | 19/100 |
| HB_alignf minus rbf_cv | +0.0007 | [-0.0005, +0.0020] | 30/100 |
| HB_cv_select minus rbf_cv | +0.0013 | [+0.0002, +0.0026] | 19/100 |
| C7t_avg minus rbf_cv | -0.0098 | [-0.0122, -0.0077] | 18/100 |
| C7t_cka_select minus rbf_cv | -0.0030 | [-0.0047, -0.0014] | 31/100 |

Mean test AUC at 64 qubits on Fashion-MNIST: tuned RBF 0.9379, cross-validated classical bar 0.9405, hybrid sets 0.9345 (average), 0.9388 (CKA selection), 0.9386 (alignment weights), 0.9393 (cross-validated selection); the bar is above every hybrid set.

**Sensitivity to the overlap of the splits (Nadeau-Bengio).** The 100 seeds of DYRK1A are re-splits of one fixed set of 1,036 molecules (828 training, 104 test molecules), so the variance of the mean difference is (1/100 + 104/828) s^2, 13.6 times the naive s^2/100 (the standard error is 3.7 times larger). Corrected 90 percent intervals of the headline contrasts on DYRK1A (the Fashion-MNIST draws overlap by about 11 percent, so their naive intervals are close to valid):

| q | contrast | mean | corrected 90% interval | z | tie at 0.01 |
|---|---|---|---|---|---|
| 4 | fid_cv minus rbf_cv | -0.0386 | [-0.0610, -0.0162] | -2.9 | no |
| 4 | pqk_cv minus rbf_cv | -0.0020 | [-0.0175, +0.0136] | -0.2 | no |
| 8 | fid_cv minus rbf_cv | -0.0266 | [-0.0489, -0.0044] | -2.0 | no |
| 8 | pqk_cv minus rbf_cv | +0.0018 | [-0.0174, +0.0209] | +0.2 | no |
| 12 | fid_cv minus rbf_cv | -0.0028 | [-0.0242, +0.0186] | -0.2 | no |
| 12 | pqk_cv minus rbf_cv | +0.0028 | [-0.0135, +0.0190] | +0.3 | no |
| 64 | fid_cv minus rbf_cv | -0.0038 | [-0.0100, +0.0024] | -1.0 | no |
| 64 | pqk_cv minus rbf_cv | -0.0037 | [-0.0133, +0.0059] | -0.6 | no |

