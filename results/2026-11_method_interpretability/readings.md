# S8 readings (fixed in RUNBOOK_S8.md)

Per reading and encoder: supported = holds in all 6 (q, N) cells, mixed = some, not supported = none.

## R1
* rad-dino: supported (6 of 6 cells)
* medsiglip: supported (6 of 6 cells)
  - rad-dino q=8 N=2000: YES; Spearman PI quantum vs RBF 0.976; vs LR 0.976; control quantum vs component rank 0.738
  - rad-dino q=8 N=8000: YES; Spearman PI quantum vs RBF 1.000; vs LR 0.905; control quantum vs component rank 0.762
  - rad-dino q=12 N=2000: YES; Spearman PI quantum vs RBF 0.993; vs LR 0.986; control quantum vs component rank 0.545
  - rad-dino q=12 N=8000: YES; Spearman PI quantum vs RBF 0.993; vs LR 0.860; control quantum vs component rank 0.636
  - rad-dino q=16 N=2000: YES; Spearman PI quantum vs RBF 0.997; vs LR 0.959; control quantum vs component rank 0.550
  - rad-dino q=16 N=8000: YES; Spearman PI quantum vs RBF 0.997; vs LR 0.874; control quantum vs component rank 0.609
  - medsiglip q=8 N=2000: YES; Spearman PI quantum vs RBF 1.000; vs LR 0.976; control quantum vs component rank 0.452
  - medsiglip q=8 N=8000: YES; Spearman PI quantum vs RBF 1.000; vs LR 1.000; control quantum vs component rank 0.476
  - medsiglip q=12 N=2000: YES; Spearman PI quantum vs RBF 1.000; vs LR 1.000; control quantum vs component rank 0.531
  - medsiglip q=12 N=8000: YES; Spearman PI quantum vs RBF 1.000; vs LR 0.979; control quantum vs component rank 0.580
  - medsiglip q=16 N=2000: YES; Spearman PI quantum vs RBF 0.997; vs LR 0.991; control quantum vs component rank 0.650
  - medsiglip q=16 N=8000: YES; Spearman PI quantum vs RBF 0.991; vs LR 0.953; control quantum vs component rank 0.744

## R2
* rad-dino: does not hold (0 of 1 cells)
* medsiglip: does not hold (0 of 1 cells)
  - rad-dino q=8 N=2000: no; max relative violation entangled 9.991e-01; noCX 4.311e-15
  - medsiglip q=8 N=2000: no; max relative violation entangled 9.998e-01; noCX 5.357e-15

## R3
* rad-dino: supported (6 of 6 cells)
* medsiglip: supported (6 of 6 cells)
  - rad-dino q=8 N=2000: YES; top-component |rho_age| 0.365; AUC quantum 0.7151 age-only 0.7743 diff -0.0592
  - rad-dino q=8 N=8000: YES; top-component |rho_age| 0.367; AUC quantum 0.7215 age-only 0.7743 diff -0.0527
  - rad-dino q=12 N=2000: YES; top-component |rho_age| 0.365; AUC quantum 0.7285 age-only 0.7743 diff -0.0457
  - rad-dino q=12 N=8000: YES; top-component |rho_age| 0.367; AUC quantum 0.7340 age-only 0.7743 diff -0.0402
  - rad-dino q=16 N=2000: YES; top-component |rho_age| 0.365; AUC quantum 0.7341 age-only 0.7743 diff -0.0402
  - rad-dino q=16 N=8000: YES; top-component |rho_age| 0.367; AUC quantum 0.7420 age-only 0.7743 diff -0.0322
  - medsiglip q=8 N=2000: YES; top-component |rho_age| 0.408; AUC quantum 0.7305 age-only 0.7743 diff -0.0438
  - medsiglip q=8 N=8000: YES; top-component |rho_age| 0.408; AUC quantum 0.7346 age-only 0.7743 diff -0.0396
  - medsiglip q=12 N=2000: YES; top-component |rho_age| 0.408; AUC quantum 0.7530 age-only 0.7743 diff -0.0212
  - medsiglip q=12 N=8000: YES; top-component |rho_age| 0.408; AUC quantum 0.7586 age-only 0.7743 diff -0.0157
  - medsiglip q=16 N=2000: YES; top-component |rho_age| 0.408; AUC quantum 0.7554 age-only 0.7743 diff -0.0189
  - medsiglip q=16 N=8000: YES; top-component |rho_age| 0.408; AUC quantum 0.7614 age-only 0.7743 diff -0.0128

## R4
* rad-dino: supported (6 of 6 cells)
* medsiglip: supported (6 of 6 cells)
  - rad-dino q=8 N=2000: YES; top-3 SHAP share 0.762 (uniform 0.375)
  - rad-dino q=8 N=8000: YES; top-3 SHAP share 0.759 (uniform 0.375)
  - rad-dino q=12 N=2000: YES; top-3 SHAP share 0.674 (uniform 0.250)
  - rad-dino q=12 N=8000: YES; top-3 SHAP share 0.668 (uniform 0.250)
  - rad-dino q=16 N=2000: YES; top-3 SHAP share 0.686 (uniform 0.188)
  - rad-dino q=16 N=8000: YES; top-3 SHAP share 0.633 (uniform 0.188)
  - medsiglip q=8 N=2000: YES; top-3 SHAP share 0.722 (uniform 0.375)
  - medsiglip q=8 N=8000: YES; top-3 SHAP share 0.726 (uniform 0.375)
  - medsiglip q=12 N=2000: YES; top-3 SHAP share 0.596 (uniform 0.250)
  - medsiglip q=12 N=8000: YES; top-3 SHAP share 0.593 (uniform 0.250)
  - medsiglip q=16 N=2000: YES; top-3 SHAP share 0.580 (uniform 0.188)
  - medsiglip q=16 N=8000: YES; top-3 SHAP share 0.589 (uniform 0.188)

## R5
* rad-dino: mixed (5 of 6 cells)
* medsiglip: supported (6 of 6 cells)
  - rad-dino q=8 N=2000: YES; age SMD -0.121 [-0.190, -0.060]; share gaps >= 5 points: sex_f; set size 0.024
  - rad-dino q=8 N=8000: YES; age SMD -0.078 [-0.160, -0.008]; share gaps >= 5 points: ap,portable; set size 0.021
  - rad-dino q=12 N=2000: no; age SMD -0.054 [-0.121, +0.015]; share gaps >= 5 points: none; set size 0.029
  - rad-dino q=12 N=8000: YES; age SMD -0.092 [-0.170, -0.015]; share gaps >= 5 points: ap,portable; set size 0.014
  - rad-dino q=16 N=2000: YES; age SMD -0.117 [-0.195, -0.045]; share gaps >= 5 points: sex_f,portable; set size 0.020
  - rad-dino q=16 N=8000: YES; age SMD -0.049 [-0.121, +0.033]; share gaps >= 5 points: portable; set size 0.021
  - medsiglip q=8 N=2000: YES; age SMD -0.230 [-0.314, -0.142]; share gaps >= 5 points: sex_f,ap,portable; set size 0.019
  - medsiglip q=8 N=8000: YES; age SMD +0.022 [-0.060, +0.103]; share gaps >= 5 points: sex_f,ap,portable; set size 0.017
  - medsiglip q=12 N=2000: YES; age SMD -0.136 [-0.194, -0.073]; share gaps >= 5 points: sex_f; set size 0.026
  - medsiglip q=12 N=8000: YES; age SMD -0.033 [-0.122, +0.055]; share gaps >= 5 points: sex_f,ap,portable; set size 0.013
  - medsiglip q=16 N=2000: YES; age SMD -0.135 [-0.212, -0.060]; share gaps >= 5 points: sex_f; set size 0.015
  - medsiglip q=16 N=8000: YES; age SMD -0.100 [-0.164, -0.037]; share gaps >= 5 points: ap,portable; set size 0.023

## R6
* rad-dino: not supported (0 of 6 cells)
* medsiglip: not supported (0 of 6 cells)
  - rad-dino q=8 N=2000: no; Spearman(entropy, |decision|) +0.037 [+0.027, +0.049]
  - rad-dino q=8 N=8000: no; Spearman(entropy, |decision|) +0.062 [+0.043, +0.081]
  - rad-dino q=12 N=2000: no; Spearman(entropy, |decision|) -0.004 [-0.015, +0.006]
  - rad-dino q=12 N=8000: no; Spearman(entropy, |decision|) +0.008 [-0.006, +0.020]
  - rad-dino q=16 N=2000: no; Spearman(entropy, |decision|) +0.074 [+0.064, +0.084]
  - rad-dino q=16 N=8000: no; Spearman(entropy, |decision|) +0.032 [+0.020, +0.044]
  - medsiglip q=8 N=2000: no; Spearman(entropy, |decision|) -0.068 [-0.084, -0.051]
  - medsiglip q=8 N=8000: no; Spearman(entropy, |decision|) -0.038 [-0.056, -0.018]
  - medsiglip q=12 N=2000: no; Spearman(entropy, |decision|) -0.008 [-0.024, +0.007]
  - medsiglip q=12 N=8000: no; Spearman(entropy, |decision|) +0.020 [-0.002, +0.039]
  - medsiglip q=16 N=2000: no; Spearman(entropy, |decision|) -0.026 [-0.042, -0.011]
  - medsiglip q=16 N=8000: no; Spearman(entropy, |decision|) -0.028 [-0.047, -0.007]

## R7
* rad-dino: not supported (0 of 6 cells)
* medsiglip: not supported (0 of 6 cells)
  - rad-dino q=8 N=2000: no; LR_ALL minus LR_SINGLE +0.0004 [-0.0008, +0.0017]
  - rad-dino q=8 N=8000: no; LR_ALL minus LR_SINGLE +0.0007 [-0.0002, +0.0015]
  - rad-dino q=12 N=2000: no; LR_ALL minus LR_SINGLE +0.0002 [-0.0011, +0.0013]
  - rad-dino q=12 N=8000: no; LR_ALL minus LR_SINGLE +0.0008 [-0.0002, +0.0018]
  - rad-dino q=16 N=2000: no; LR_ALL minus LR_SINGLE -0.0005 [-0.0018, +0.0007]
  - rad-dino q=16 N=8000: no; LR_ALL minus LR_SINGLE +0.0012 [-0.0000, +0.0023]
  - medsiglip q=8 N=2000: no; LR_ALL minus LR_SINGLE +0.0025 [+0.0014, +0.0035]
  - medsiglip q=8 N=8000: no; LR_ALL minus LR_SINGLE +0.0011 [-0.0003, +0.0024]
  - medsiglip q=12 N=2000: no; LR_ALL minus LR_SINGLE +0.0034 [+0.0019, +0.0049]
  - medsiglip q=12 N=8000: no; LR_ALL minus LR_SINGLE +0.0011 [-0.0001, +0.0021]
  - medsiglip q=16 N=2000: no; LR_ALL minus LR_SINGLE +0.0024 [+0.0010, +0.0039]
  - medsiglip q=16 N=8000: no; LR_ALL minus LR_SINGLE +0.0008 [-0.0004, +0.0019]

## R8
* rad-dino: not supported (0 of 6 cells)
* medsiglip: not supported (0 of 6 cells)
  - rad-dino q=8 N=2000: no; entangled minus noCX -0.0004 [-0.0010, +0.0001]
  - rad-dino q=8 N=8000: no; entangled minus noCX -0.0005 [-0.0010, +0.0000]
  - rad-dino q=12 N=2000: no; entangled minus noCX +0.0003 [-0.0004, +0.0011]
  - rad-dino q=12 N=8000: no; entangled minus noCX +0.0001 [-0.0005, +0.0007]
  - rad-dino q=16 N=2000: no; entangled minus noCX +0.0005 [-0.0005, +0.0014]
  - rad-dino q=16 N=8000: no; entangled minus noCX +0.0013 [+0.0007, +0.0018]
  - medsiglip q=8 N=2000: no; entangled minus noCX +0.0013 [+0.0007, +0.0020]
  - medsiglip q=8 N=8000: no; entangled minus noCX +0.0000 [-0.0003, +0.0004]
  - medsiglip q=12 N=2000: no; entangled minus noCX -0.0003 [-0.0008, +0.0002]
  - medsiglip q=12 N=8000: no; entangled minus noCX +0.0000 [-0.0004, +0.0005]
  - medsiglip q=16 N=2000: no; entangled minus noCX +0.0003 [-0.0003, +0.0008]
  - medsiglip q=16 N=8000: no; entangled minus noCX -0.0005 [-0.0010, -0.0000]
