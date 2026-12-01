# N1: negative control (labels permuted)

240 runs (model x q x seed), 35 methods, mean share of positives in the test sets 0.304.

## Mean test AUC of every method over the runs (clusters: encoder x seed); chance is 0.5

35 methods; mean of the method means 0.4994; range 0.4966 to 0.5037; largest z 1.08 (gb); methods with z above 4: 0; with z above 3: 0.

        method  n_clusters  mean_auc     se       z
            gb          40    0.5037 0.0034  1.0797
    C7t_alignf          40    0.5030 0.0036  0.8279
C7t_cka_select          40    0.5016 0.0039  0.4200
 C7_cka_select          40    0.5015 0.0042  0.3598
     C7_alignf          40    0.5014 0.0042  0.3432
 HB_cka_select          40    0.5009 0.0036  0.2482
 H7_cka_select          40    0.5002 0.0037  0.0652
     HB_alignf          40    0.5002 0.0039  0.0394
        fid_cv          40    0.5001 0.0041  0.0312
     rbf_scale          40    0.5001 0.0045  0.0192
     C7_cvgrid          40    0.5000 0.0039  0.0069
       fid_exp          40    0.5000 0.0038 -0.0096

## Selection optimism: cross-validated AUC of the selected candidate on the training rows against its test AUC (labels carry no signal; test AUC must be at chance)

               cv_auc  test_auc  optimism
method                                   
C7_cv_select   0.5112    0.4984    0.0128
C7t_cv_select  0.5146    0.4991    0.0155
H7_cv_select   0.5122    0.4984    0.0139
HB_alignf      0.5020    0.5002    0.0018
HB_cka_select  0.5005    0.5009   -0.0004
HB_cv_select   0.5168    0.4989    0.0179
fid_cv         0.5094    0.5001    0.0093
fid_rule       0.4988    0.4999   -0.0011
pqk_cv         0.5153    0.4987    0.0166
pqk_rule       0.4985    0.4980    0.0005
rbf_cv         0.5132    0.4989    0.0143
rbf_scale      0.4987    0.5001   -0.0014

## Null calibration of the AUC contrasts of the B table (labels permuted)

148 contrasts (40 pairs x 2 regimes x 2 encoders, those with at least 10 seeds); unadjusted p below 0.05: 3 (2.0 percent; nominal 5); below 0.01: 0; Holm below 0.05: 0; 90 percent intervals containing 0: 92.6 percent.

Deciles of the unadjusted p (uniform under the null): 0.14, 0.25, 0.35, 0.46, 0.54, 0.61, 0.70, 0.76, 0.85

## Tuned minus untuned counterpart (Holm over these contrasts)

            a            b   regime            model  n_seeds  mean_delta    lo90   hi90  wins      p  p_holm
       fid_cv     fid_rule   q 4-12 medsiglip-448-v2       20      0.0004 -0.0048 0.0057     9 0.9114     1.0
       fid_cv     fid_rule   q 4-12         rad-dino       20     -0.0015 -0.0089 0.0055    10 0.7287     1.0
       fid_cv     fid_rule q 64-256 medsiglip-448-v2       20     -0.0038 -0.0093 0.0018     7 0.2907     1.0
       fid_cv     fid_rule q 64-256         rad-dino       20      0.0059 -0.0013 0.0132    11 0.2226     1.0
       pqk_cv     pqk_rule   q 4-12 medsiglip-448-v2       20      0.0054 -0.0016 0.0125    11 0.2322     1.0
       pqk_cv     pqk_rule   q 4-12         rad-dino       20     -0.0071 -0.0146 0.0008     6 0.1655     1.0
       pqk_cv     pqk_rule q 64-256 medsiglip-448-v2       20      0.0011 -0.0045 0.0068    10 0.7639     1.0
       pqk_cv     pqk_rule q 64-256         rad-dino       20      0.0036 -0.0094 0.0154    13 0.6505     1.0
       rbf_cv    rbf_scale   q 4-12 medsiglip-448-v2       20     -0.0028 -0.0101 0.0042     7 0.5362     1.0
       rbf_cv    rbf_scale   q 4-12         rad-dino       20     -0.0033 -0.0121 0.0055    10 0.5655     1.0
       rbf_cv    rbf_scale q 64-256 medsiglip-448-v2       20     -0.0029 -0.0103 0.0055     8 0.5703     1.0
       rbf_cv    rbf_scale q 64-256         rad-dino       20      0.0044 -0.0094 0.0169    12 0.6166     1.0
 HB_cv_select H7_cv_select   q 4-12 medsiglip-448-v2       20      0.0006 -0.0031 0.0041    12 0.7936     1.0
 HB_cv_select H7_cv_select   q 4-12         rad-dino       20      0.0035 -0.0024 0.0092    11 0.3592     1.0
 HB_cv_select H7_cv_select q 64-256 medsiglip-448-v2       20      0.0028 -0.0008 0.0063     9 0.2215     1.0
 HB_cv_select H7_cv_select q 64-256         rad-dino       20     -0.0048 -0.0107 0.0007    10 0.2269     1.0
C7t_cv_select C7_cv_select   q 4-12 medsiglip-448-v2       20     -0.0032 -0.0066 0.0002     6 0.1542     1.0
C7t_cv_select C7_cv_select   q 4-12         rad-dino       20      0.0027 -0.0012 0.0070     9 0.3333     1.0
C7t_cv_select C7_cv_select q 64-256 medsiglip-448-v2       20      0.0017 -0.0026 0.0064     9 0.5471     1.0
C7t_cv_select C7_cv_select q 64-256         rad-dino       20      0.0014 -0.0100 0.0111     6 0.8594     1.0

## Decision rule of RUNBOOK.md row N1, applied mechanically

Verdict: **no leakage detected and the p-values are calibrated at this resolution (no method above 4 clustered standard errors, no tuned method significantly above its untuned counterpart, at most 12 percent of contrasts at p < 0.05 and none with Holm below 0.05)**.

# P1: planted-signal control at 64 to 256 qubits (pooled over q = 64, 128, 256; 10 seeds)

Tuned RBF test AUC (ceiling) by planted kernel, flip and encoder:

planted  flip  model           
pqk      0.0   medsiglip-448-v2    0.9966
               rad-dino            0.9938
         0.1   medsiglip-448-v2    0.8974
               rad-dino            0.8933
rbf      0.0   medsiglip-448-v2    0.9967
               rad-dino            0.9942
         0.1   medsiglip-448-v2    0.8943
               rad-dino            0.8762

planted  flip            a             b            model  n_seeds  mean_delta    lo90    hi90  wins      p
    pqk   0.0       pqk_cv        rbf_cv medsiglip-448-v2       10      0.0026  0.0020  0.0034    10 0.0020
    pqk   0.0       fid_cv        rbf_cv medsiglip-448-v2       10      0.0014  0.0009  0.0020    10 0.0020
    pqk   0.0     pqk_rule     rbf_scale medsiglip-448-v2       10      0.0039  0.0032  0.0047    10 0.0020
    pqk   0.0     fid_rule     rbf_scale medsiglip-448-v2       10      0.0016  0.0013  0.0019    10 0.0020
    pqk   0.0 HB_cv_select C7t_cv_select medsiglip-448-v2       10      0.0020  0.0016  0.0026    10 0.0020
    pqk   0.0    HB_alignf    C7t_alignf medsiglip-448-v2       10      0.0045  0.0036  0.0054    10 0.0020
    pqk   0.0       pqk_cv        rbf_cv         rad-dino       10      0.0044  0.0037  0.0051    10 0.0020
    pqk   0.0       fid_cv        rbf_cv         rad-dino       10      0.0034  0.0026  0.0042    10 0.0020
    pqk   0.0     pqk_rule     rbf_scale         rad-dino       10      0.0056  0.0049  0.0063    10 0.0020
    pqk   0.0     fid_rule     rbf_scale         rad-dino       10      0.0025  0.0022  0.0029    10 0.0020
    pqk   0.0 HB_cv_select C7t_cv_select         rad-dino       10      0.0017  0.0011  0.0023    10 0.0020
    pqk   0.0    HB_alignf    C7t_alignf         rad-dino       10      0.0058  0.0051  0.0065    10 0.0020
    pqk   0.1       pqk_cv        rbf_cv medsiglip-448-v2       10      0.0024  0.0000  0.0046     7 0.1348
    pqk   0.1       fid_cv        rbf_cv medsiglip-448-v2       10      0.0016  0.0009  0.0023     9 0.0059
    pqk   0.1     pqk_rule     rbf_scale medsiglip-448-v2       10      0.0033  0.0018  0.0047     9 0.0078
    pqk   0.1     fid_rule     rbf_scale medsiglip-448-v2       10      0.0008  0.0004  0.0011     8 0.0176
    pqk   0.1 HB_cv_select C7t_cv_select medsiglip-448-v2       10      0.0010 -0.0007  0.0026     7 0.3301
    pqk   0.1    HB_alignf    C7t_alignf medsiglip-448-v2       10      0.0050  0.0030  0.0068     8 0.0098
    pqk   0.1       pqk_cv        rbf_cv         rad-dino       10      0.0040  0.0023  0.0059    10 0.0020
    pqk   0.1       fid_cv        rbf_cv         rad-dino       10      0.0039  0.0032  0.0045    10 0.0020
    pqk   0.1     pqk_rule     rbf_scale         rad-dino       10      0.0047  0.0037  0.0058    10 0.0020
    pqk   0.1     fid_rule     rbf_scale         rad-dino       10      0.0017  0.0011  0.0022    10 0.0020
    pqk   0.1 HB_cv_select C7t_cv_select         rad-dino       10      0.0017 -0.0001  0.0035     6 0.1660
    pqk   0.1    HB_alignf    C7t_alignf         rad-dino       10      0.0058  0.0044  0.0074    10 0.0020
    rbf   0.0       pqk_cv        rbf_cv medsiglip-448-v2       10      0.0009  0.0004  0.0013     8 0.0195
    rbf   0.0       fid_cv        rbf_cv medsiglip-448-v2       10      0.0005 -0.0001  0.0009     9 0.1738
    rbf   0.0     pqk_rule     rbf_scale medsiglip-448-v2       10     -0.0020 -0.0028 -0.0013     0 0.0020
    rbf   0.0     fid_rule     rbf_scale medsiglip-448-v2       10      0.0001 -0.0000  0.0003     6 0.2910
    rbf   0.0 HB_cv_select C7t_cv_select medsiglip-448-v2       10      0.0013  0.0008  0.0017    10 0.0020
    rbf   0.0    HB_alignf    C7t_alignf medsiglip-448-v2       10     -0.0020 -0.0027 -0.0012     0 0.0020
    rbf   0.0       pqk_cv        rbf_cv         rad-dino       10     -0.0009 -0.0017 -0.0002     4 0.0918
    rbf   0.0       fid_cv        rbf_cv         rad-dino       10      0.0004  0.0000  0.0008     7 0.1191
    rbf   0.0     pqk_rule     rbf_scale         rad-dino       10     -0.0036 -0.0045 -0.0027     0 0.0020
    rbf   0.0     fid_rule     rbf_scale         rad-dino       10      0.0001 -0.0002  0.0004     6 0.5156
    rbf   0.0 HB_cv_select C7t_cv_select         rad-dino       10      0.0004 -0.0000  0.0008     7 0.1348
    rbf   0.0    HB_alignf    C7t_alignf         rad-dino       10     -0.0017 -0.0023 -0.0011     0 0.0020
    rbf   0.1       pqk_cv        rbf_cv medsiglip-448-v2       10      0.0032  0.0010  0.0060     8 0.0215
    rbf   0.1       fid_cv        rbf_cv medsiglip-448-v2       10      0.0006 -0.0015  0.0029     5 0.6777
    rbf   0.1     pqk_rule     rbf_scale medsiglip-448-v2       10     -0.0013 -0.0023 -0.0002     2 0.0918
    rbf   0.1     fid_rule     rbf_scale medsiglip-448-v2       10     -0.0002 -0.0005  0.0001     5 0.3711
    rbf   0.1 HB_cv_select C7t_cv_select medsiglip-448-v2       10      0.0023  0.0009  0.0039     9 0.0410
    rbf   0.1    HB_alignf    C7t_alignf medsiglip-448-v2       10     -0.0013 -0.0023 -0.0002     2 0.0918
    rbf   0.1       pqk_cv        rbf_cv         rad-dino       10      0.0014 -0.0003  0.0032     7 0.2168
    rbf   0.1       fid_cv        rbf_cv         rad-dino       10      0.0005 -0.0011  0.0020     7 0.6465
    rbf   0.1     pqk_rule     rbf_scale         rad-dino       10     -0.0016 -0.0029 -0.0002     3 0.1113
    rbf   0.1     fid_rule     rbf_scale         rad-dino       10     -0.0002 -0.0004  0.0001     5 0.3398
    rbf   0.1 HB_cv_select C7t_cv_select         rad-dino       10      0.0009 -0.0007  0.0027     5 0.4062
    rbf   0.1    HB_alignf    C7t_alignf         rad-dino       10     -0.0004 -0.0015  0.0008     5 0.5938

## Reading of RUNBOOK.md row P1, applied mechanically

Verdict: **the pipeline detects the planted advantage at 64 to 256 qubits**. Projected-kernel labels, 0 percent noise, `pqk_cv` minus `rbf_cv` (MedSigLIP, RAD-DINO): [0.0026, 0.0044], lower limits [0.002, 0.0037]; detected: True. RBF-planted control `pqk_cv` minus `rbf_cv`: [0.0009, -0.0009]; within +-0.002: True. Planted advantage against the real-data upper ends at 64 to 256 qubits (up to +0.0034): the planted advantage is larger than +0.0034, so the exclusion statement is restated.

# E2: wider angle-scale grid for the projected kernels of the entangling circuits (pooled over q = 64, 128, 256; seeds as available)

a = extended grid (`ext`), `orig` = original grid (stored), `rbf` = tuned RBF, `fid` = tuned fidelity kernel of the same circuit. Share of (q, seed) cells whose pick changed:

                          runs  changed
circuit model                          
hwe2    medsiglip-448-v2    60     0.30
        rad-dino            60     0.17
hwe3    medsiglip-448-v2    60     0.33
        rad-dino            60     0.10
zz2     medsiglip-448-v2    60     0.47
        rad-dino            60     0.67

circuit            model    a    b  n_seeds  mean_delta    lo90    hi90  wins      p
    zz2 medsiglip-448-v2  ext  rbf       20     -0.0167 -0.0243 -0.0088     3 0.0025
    zz2 medsiglip-448-v2 orig  rbf       20     -0.0167 -0.0244 -0.0089     2 0.0023
    zz2 medsiglip-448-v2  ext orig       20      0.0001 -0.0000  0.0002     6 0.2344
    zz2 medsiglip-448-v2  ext  fid       20     -0.0113 -0.0147 -0.0081     1 0.0000
    zz2         rad-dino  ext  rbf       20     -0.0242 -0.0316 -0.0176     1 0.0000
    zz2         rad-dino orig  rbf       20     -0.0242 -0.0314 -0.0173     1 0.0000
    zz2         rad-dino  ext orig       20     -0.0000 -0.0002  0.0001     8 0.8893
    zz2         rad-dino  ext  fid       20     -0.0112 -0.0150 -0.0079     1 0.0000
   hwe2 medsiglip-448-v2  ext  rbf       20     -0.0002 -0.0013  0.0008    10 0.7422
   hwe2 medsiglip-448-v2 orig  rbf       20     -0.0002 -0.0012  0.0008    10 0.7490
   hwe2 medsiglip-448-v2  ext orig       20     -0.0000 -0.0000  0.0000     3 0.1953
   hwe2 medsiglip-448-v2  ext  fid       20     -0.0009 -0.0017 -0.0001     8 0.0781
   hwe2         rad-dino  ext  rbf       20     -0.0006 -0.0014  0.0003     8 0.2864
   hwe2         rad-dino orig  rbf       20     -0.0005 -0.0014  0.0003     8 0.2915
   hwe2         rad-dino  ext orig       20     -0.0000 -0.0000  0.0000     2 0.2188
   hwe2         rad-dino  ext  fid       20      0.0005 -0.0006  0.0017    10 0.4719
   hwe3 medsiglip-448-v2  ext  rbf       20     -0.0001 -0.0011  0.0010    10 0.9365
   hwe3 medsiglip-448-v2 orig  rbf       20     -0.0000 -0.0010  0.0009    10 0.9416
   hwe3 medsiglip-448-v2  ext orig       20     -0.0000 -0.0000  0.0000     4 0.7500
   hwe3 medsiglip-448-v2  ext  fid       20      0.0002 -0.0009  0.0014    11 0.7610
   hwe3         rad-dino  ext  rbf       20     -0.0003 -0.0013  0.0006    10 0.5926
   hwe3         rad-dino orig  rbf       20     -0.0003 -0.0013  0.0006    10 0.5891
   hwe3         rad-dino  ext orig       20      0.0000  0.0000  0.0000     1 1.0000
   hwe3         rad-dino  ext  fid       20      0.0003 -0.0008  0.0014    12 0.6397

## Decision rule of RUNBOOK.md row E2, applied mechanically

Improvement of the extended grid over the original, `ext` minus `rbf` against `orig` minus `rbf`, by circuit and encoder: {('zz2', 'medsiglip-448-v2'): 0.0001, ('zz2', 'rad-dino'): -0.0, ('hwe2', 'medsiglip-448-v2'): -0.0, ('hwe2', 'rad-dino'): -0.0, ('hwe3', 'medsiglip-448-v2'): -0.0, ('hwe3', 'rad-dino'): 0.0}. Verdict: **the lower-bound caveat is replaced by the measured extension (no circuit improved by more than 0.005 AUC and the ZZ-type projected kernel stays more than 0.005 below the tuned RBF)**.

# L1: MinMax step fitted on the training rows only (instead of train plus test features)

40 runs in common with parts_b; largest change in the mean test AUC of a main method in a cell 0.0023; largest change in a contrast 0.0025.

           model  q         method  seeds  mean_change  abs_change
medsiglip-448-v2  8     C7t_alignf     10       0.0000      0.0000
medsiglip-448-v2  8 C7t_cka_select     10      -0.0001      0.0001
medsiglip-448-v2  8      HB_alignf     10      -0.0005      0.0005
medsiglip-448-v2  8  HB_cka_select     10      -0.0002      0.0002
medsiglip-448-v2  8      bar_cvsel     10      -0.0002      0.0002
medsiglip-448-v2  8         fid_cv     10      -0.0002      0.0002
medsiglip-448-v2  8         pqk_cv     10      -0.0003      0.0003
medsiglip-448-v2  8         rbf_cv     10      -0.0001      0.0001
medsiglip-448-v2 64     C7t_alignf     10       0.0003      0.0003
medsiglip-448-v2 64 C7t_cka_select     10       0.0005      0.0005
medsiglip-448-v2 64      HB_alignf     10      -0.0002      0.0002
medsiglip-448-v2 64  HB_cka_select     10      -0.0001      0.0001
medsiglip-448-v2 64      bar_cvsel     10       0.0004      0.0004
medsiglip-448-v2 64         fid_cv     10      -0.0023      0.0023
medsiglip-448-v2 64         pqk_cv     10      -0.0005      0.0005
medsiglip-448-v2 64         rbf_cv     10       0.0002      0.0002
        rad-dino  8     C7t_alignf     10       0.0002      0.0002
        rad-dino  8 C7t_cka_select     10      -0.0012      0.0012
        rad-dino  8      HB_alignf     10       0.0002      0.0002
        rad-dino  8  HB_cka_select     10       0.0000      0.0000
        rad-dino  8      bar_cvsel     10       0.0000      0.0000
        rad-dino  8         fid_cv     10       0.0000      0.0000
        rad-dino  8         pqk_cv     10      -0.0001      0.0001
        rad-dino  8         rbf_cv     10       0.0001      0.0001
        rad-dino 64     C7t_alignf     10       0.0001      0.0001
        rad-dino 64 C7t_cka_select     10      -0.0001      0.0001
        rad-dino 64      HB_alignf     10       0.0002      0.0002
        rad-dino 64  HB_cka_select     10      -0.0000      0.0000
        rad-dino 64      bar_cvsel     10      -0.0002      0.0002
        rad-dino 64         fid_cv     10      -0.0001      0.0001
        rad-dino 64         pqk_cv     10      -0.0001      0.0001
        rad-dino 64         rbf_cv     10      -0.0000      0.0000

                  contrast            model  q  seeds  stored  train_only_minmax  change  abs_change
       pqk_cv minus rbf_cv medsiglip-448-v2  8     10 -0.0007            -0.0009 -0.0002      0.0002
       pqk_cv minus rbf_cv medsiglip-448-v2 64     10  0.0001            -0.0006 -0.0007      0.0007
       pqk_cv minus rbf_cv         rad-dino  8     10 -0.0040            -0.0042 -0.0002      0.0002
       pqk_cv minus rbf_cv         rad-dino 64     10 -0.0021            -0.0022 -0.0001      0.0001
       fid_cv minus rbf_cv medsiglip-448-v2  8     10  0.0001            -0.0000 -0.0001      0.0001
       fid_cv minus rbf_cv medsiglip-448-v2 64     10  0.0010            -0.0016 -0.0025      0.0025
       fid_cv minus rbf_cv         rad-dino  8     10 -0.0014            -0.0015 -0.0001      0.0001
       fid_cv minus rbf_cv         rad-dino 64     10 -0.0026            -0.0027 -0.0000      0.0000
HB_alignf minus C7t_alignf medsiglip-448-v2  8     10  0.0029             0.0024 -0.0005      0.0005
HB_alignf minus C7t_alignf medsiglip-448-v2 64     10  0.0025             0.0020 -0.0005      0.0005
HB_alignf minus C7t_alignf         rad-dino  8     10  0.0051             0.0050 -0.0000      0.0000
HB_alignf minus C7t_alignf         rad-dino 64     10 -0.0021            -0.0020  0.0001      0.0001

## Rule of RUNBOOK.md row L1, applied mechanically

Verdict: **the transductive MinMax step is not immaterial** (each method changes by at most 0.003 AUC: True; each contrast by at most 0.002: False).
