# F2b: do the disagreement verdicts change with complex128 (fixed in RUNBOOK_F2.md)

## Reproduction gate (new code on the stored complex64 scores against the stored tables)

* S8 `disagreement.csv`: largest absolute difference over all numeric columns 0.00e+00 (column ); gate 1e-9: met.
* S9b `disagree_cells.csv`: largest absolute difference 0.00e+00 (column ); gate 1e-9: met.

## (i) S8 R5: disagreement set differs (|age SMD| >= 0.2 or a share gap >= 5 points with interval excluding 0)

### Version: all shares (S8 rule)
* rad-dino: complex64 mixed (5 of 6), complex128 mixed (5 of 6); S8 stored: mixed (5 of 6); verdict unchanged
* medsiglip: complex64 supported (6 of 6), complex128 mixed (5 of 6); S8 stored: supported (6 of 6); verdict CHANGES
  - rad-dino q=8 N=2000: c64 YES (age SMD -0.121; sex_f; size 0.0241); c128 YES (age SMD -0.122; sex_f; size 0.0240)
  - rad-dino q=8 N=8000: c64 YES (age SMD -0.078; ap,portable; size 0.0210); c128 YES (age SMD -0.075; ap,portable; size 0.0210)
  - rad-dino q=12 N=2000: c64 no (age SMD -0.054; none; size 0.0285); c128 no (age SMD -0.050; none; size 0.0285)
  - rad-dino q=12 N=8000: c64 YES (age SMD -0.092; ap,portable; size 0.0139); c128 YES (age SMD -0.107; ap,portable; size 0.0137)
  - rad-dino q=16 N=2000: c64 YES (age SMD -0.117; sex_f,portable; size 0.0200); c128 YES (age SMD -0.114; sex_f,portable; size 0.0201)
  - rad-dino q=16 N=8000: c64 YES (age SMD -0.049; portable; size 0.0209); c128 YES (age SMD -0.059; portable; size 0.0206)
  - medsiglip q=8 N=2000: c64 YES (age SMD -0.230; sex_f,ap,portable; size 0.0189); c128 YES (age SMD -0.230; sex_f,ap,portable; size 0.0189)
  - medsiglip q=8 N=8000: c64 YES (age SMD +0.022; sex_f,ap,portable; size 0.0169); c128 YES (age SMD +0.017; sex_f,ap,portable; size 0.0170)
  - medsiglip q=12 N=2000: c64 YES (age SMD -0.136; sex_f; size 0.0261); c128 YES (age SMD -0.132; sex_f; size 0.0261)
  - medsiglip q=12 N=8000: c64 YES (age SMD -0.033; sex_f,ap,portable; size 0.0126); c128 YES (age SMD -0.038; sex_f,ap,portable; size 0.0126)
  - medsiglip q=16 N=2000: c64 YES (age SMD -0.135; sex_f; size 0.0147); c128 no (age SMD -0.130; none; size 0.0148)  <-- cell flips
  - medsiglip q=16 N=8000: c64 YES (age SMD -0.100; ap,portable; size 0.0226); c128 YES (age SMD -0.097; ap,portable; size 0.0224)

### Version: age, sex, race only (sensitivity, view and portable removed)
* rad-dino: complex64 mixed (2 of 6), complex128 mixed (2 of 6); verdict unchanged
* medsiglip: complex64 mixed (5 of 6), complex128 mixed (4 of 6); verdict unchanged
  - rad-dino q=8 N=2000: c64 YES (age SMD -0.121; sex_f; size 0.0241); c128 YES (age SMD -0.122; sex_f; size 0.0240)
  - rad-dino q=8 N=8000: c64 no (age SMD -0.078; none; size 0.0210); c128 no (age SMD -0.075; none; size 0.0210)
  - rad-dino q=12 N=2000: c64 no (age SMD -0.054; none; size 0.0285); c128 no (age SMD -0.050; none; size 0.0285)
  - rad-dino q=12 N=8000: c64 no (age SMD -0.092; none; size 0.0139); c128 no (age SMD -0.107; none; size 0.0137)
  - rad-dino q=16 N=2000: c64 YES (age SMD -0.117; sex_f; size 0.0200); c128 YES (age SMD -0.114; sex_f; size 0.0201)
  - rad-dino q=16 N=8000: c64 no (age SMD -0.049; none; size 0.0209); c128 no (age SMD -0.059; none; size 0.0206)
  - medsiglip q=8 N=2000: c64 YES (age SMD -0.230; sex_f; size 0.0189); c128 YES (age SMD -0.230; sex_f; size 0.0189)
  - medsiglip q=8 N=8000: c64 YES (age SMD +0.022; sex_f; size 0.0169); c128 YES (age SMD +0.017; sex_f; size 0.0170)
  - medsiglip q=12 N=2000: c64 YES (age SMD -0.136; sex_f; size 0.0261); c128 YES (age SMD -0.132; sex_f; size 0.0261)
  - medsiglip q=12 N=8000: c64 YES (age SMD -0.033; sex_f; size 0.0126); c128 YES (age SMD -0.038; sex_f; size 0.0126)
  - medsiglip q=16 N=2000: c64 YES (age SMD -0.135; sex_f; size 0.0147); c128 no (age SMD -0.130; none; size 0.0148)  <-- cell flips
  - medsiglip q=16 N=8000: c64 no (age SMD -0.100; none; size 0.0226); c128 no (age SMD -0.097; none; size 0.0224)

## (ii) S9b R-D1 stricter age test, pooled over 5 draws (size >= 300, |SMD| >= 0.2 with interval excluding 0, KS above its permutation-null 95th percentile)

* rad-dino: complex64 not supported (0 of 6), complex128 not supported (0 of 6); S9b stored: not supported (0 of 6); verdict unchanged
* medsiglip: complex64 mixed (1 of 6), complex128 mixed (1 of 6); S9b stored: mixed (1 of 6); verdict unchanged
  - rad-dino q=8 N=2000: c64 no (pooled size 723, age SMD -0.146 [-0.208, -0.084], KS 0.089 vs null 0.050); c128 no (pooled size 721, age SMD -0.147 [-0.211, -0.085], KS 0.088 vs null 0.051)
  - rad-dino q=8 N=8000: c64 no (pooled size 630, age SMD -0.078 [-0.151, -0.001], KS 0.075 vs null 0.059); c128 no (pooled size 631, age SMD -0.074 [-0.147, +0.002], KS 0.073 vs null 0.058)
  - rad-dino q=12 N=2000: c64 no (pooled size 855, age SMD -0.067 [-0.122, -0.007], KS 0.084 vs null 0.048); c128 no (pooled size 856, age SMD -0.068 [-0.124, -0.008], KS 0.085 vs null 0.048)
  - rad-dino q=12 N=8000: c64 no (pooled size 417, age SMD -0.078 [-0.157, -0.001], KS 0.106 vs null 0.069); c128 no (pooled size 412, age SMD -0.090 [-0.168, -0.014], KS 0.111 vs null 0.069)
  - rad-dino q=16 N=2000: c64 no (pooled size 599, age SMD -0.117 [-0.183, -0.049], KS 0.123 vs null 0.054); c128 no (pooled size 602, age SMD -0.115 [-0.181, -0.047], KS 0.123 vs null 0.054)
  - rad-dino q=16 N=8000: c64 no (pooled size 627, age SMD -0.033 [-0.094, +0.027], KS 0.129 vs null 0.056); c128 no (pooled size 618, age SMD -0.039 [-0.100, +0.022], KS 0.133 vs null 0.057)
  - medsiglip q=8 N=2000: c64 YES (pooled size 568, age SMD -0.232 [-0.304, -0.160], KS 0.132 vs null 0.059); c128 YES (pooled size 567, age SMD -0.232 [-0.304, -0.159], KS 0.132 vs null 0.059)
  - medsiglip q=8 N=8000: c64 no (pooled size 507, age SMD -0.000 [-0.079, +0.082], KS 0.088 vs null 0.066); c128 no (pooled size 509, age SMD -0.004 [-0.083, +0.081], KS 0.089 vs null 0.067)
  - medsiglip q=12 N=2000: c64 no (pooled size 782, age SMD -0.138 [-0.196, -0.079], KS 0.158 vs null 0.049); c128 no (pooled size 783, age SMD -0.135 [-0.193, -0.077], KS 0.156 vs null 0.049)
  - medsiglip q=12 N=8000: c64 no (pooled size 378, age SMD -0.038 [-0.114, +0.042], KS 0.121 vs null 0.076); c128 no (pooled size 378, age SMD -0.044 [-0.121, +0.039], KS 0.129 vs null 0.074)
  - medsiglip q=16 N=2000: c64 no (pooled size 441, age SMD -0.156 [-0.226, -0.086], KS 0.168 vs null 0.064); c128 no (pooled size 444, age SMD -0.152 [-0.222, -0.083], KS 0.166 vs null 0.064)
  - medsiglip q=16 N=8000: c64 no (pooled size 677, age SMD -0.098 [-0.162, -0.030], KS 0.152 vs null 0.059); c128 no (pooled size 673, age SMD -0.094 [-0.160, -0.028], KS 0.150 vs null 0.060)

## Summary

* Encoder-level verdict changes or cell flips: 3; R5 R5 medsiglip; R5 R5 cell medsiglip q=16 N=2000; R5 R5_age_sex_race cell medsiglip q=16 N=2000
