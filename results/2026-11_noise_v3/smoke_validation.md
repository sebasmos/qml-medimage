# Smoke validation of the shot model and timing (14 Nov 2026, before production)

Aggregate lines printed by `nz_run.py --validate --q Q` (jobs 29079327, 29079328, 29079329; MedSigLIP, seed 0,
2,000 random pairs for the exact distribution and the timing, the first 300 of them for the comparison with
Aer sampling at 200,000 shots under the full noise model, readout error inside Aer) and by the smoke task
(job 29079330). Read with RUNBOOK.md, amendment 1. No per-pair value is printed.

```
q=4 threads=8 noiseless: max|P_aer(0..0) - statevector| = 2.331e-15; max|sum p - 1| = 3.00e-15
q=4 level=half (p1=0.0005, p2=0.005, ro=0.01): 2000 pairs exact distribution in 0.6s (0.31 s/1000 pairs); mean|p_ro - exact| = 0.0264; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00361, mean z = +0.056, sd z = 1.009, max|z| = 3.33; asymmetry K(x,y)-K(y,x): mean 5.87e-04 max 4.11e-03
q=4 level=base (p1=0.001, p2=0.01, ro=0.02): 2000 pairs exact distribution in 0.5s (0.25 s/1000 pairs); mean|p_ro - exact| = 0.0511; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00339, mean z = +0.044, sd z = 1.045, max|z| = 3.33; asymmetry K(x,y)-K(y,x): mean 1.09e-03 max 7.60e-03
q=4 level=double (p1=0.002, p2=0.02, ro=0.04): 2000 pairs exact distribution in 0.5s (0.27 s/1000 pairs); mean|p_ro - exact| = 0.0958; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00349, mean z = +0.055, sd z = 1.056, max|z| = 3.64; asymmetry K(x,y)-K(y,x): mean 1.87e-03 max 1.30e-02
q=6 threads=8 noiseless: max|P_aer(0..0) - statevector| = 2.776e-15; max|sum p - 1| = 3.44e-15
q=6 level=half (p1=0.0005, p2=0.005, ro=0.01): 2000 pairs exact distribution in 1.7s (0.83 s/1000 pairs); mean|p_ro - exact| = 0.0322; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00306, mean z = +0.039, sd z = 0.989, max|z| = 2.93; asymmetry K(x,y)-K(y,x): mean 4.77e-04 max 3.34e-03
q=6 level=base (p1=0.001, p2=0.01, ro=0.02): 2000 pairs exact distribution in 1.8s (0.91 s/1000 pairs); mean|p_ro - exact| = 0.0612; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00264, mean z = +0.057, sd z = 0.972, max|z| = 2.58; asymmetry K(x,y)-K(y,x): mean 8.55e-04 max 5.95e-03
q=6 level=double (p1=0.002, p2=0.02, ro=0.04): 2000 pairs exact distribution in 1.8s (0.91 s/1000 pairs); mean|p_ro - exact| = 0.1112; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00276, mean z = +0.013, sd z = 1.000, max|z| = 2.62; asymmetry K(x,y)-K(y,x): mean 1.37e-03 max 9.40e-03
q=8 threads=8 noiseless: max|P_aer(0..0) - statevector| = 4.219e-15; max|sum p - 1| = 3.55e-15
q=8 level=half (p1=0.0005, p2=0.005, ro=0.01): 2000 pairs exact distribution in 7.6s (3.82 s/1000 pairs); mean|p_ro - exact| = 0.0343; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00319, mean z = +0.079, sd z = 1.004, max|z| = 2.89; asymmetry K(x,y)-K(y,x): mean 4.13e-04 max 3.11e-03
q=8 level=base (p1=0.001, p2=0.01, ro=0.02): 2000 pairs exact distribution in 7.4s (3.69 s/1000 pairs); mean|p_ro - exact| = 0.0642; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00347, mean z = +0.051, sd z = 0.990, max|z| = 3.21; asymmetry K(x,y)-K(y,x): mean 7.15e-04 max 5.32e-03
q=8 level=double (p1=0.002, p2=0.02, ro=0.04): 2000 pairs exact distribution in 7.3s (3.65 s/1000 pairs); mean|p_ro - exact| = 0.1131; closed form vs Aer sampling at 200000 shots on 300 pairs: max|diff| = 0.00295, mean z = +0.091, sd z = 0.992, max|z| = 3.05; asymmetry K(x,y)-K(y,x): mean 1.07e-03 max 7.78e-03
```

Smoke task (2 replicates):

```
medsiglip-448_q4_s0 half: exp F1 0.5490 | shots psd F1 0.5490 AUC 0.6963 | mean|dK| 0.0265 slope 0.923 r2 1.0000 min eig -3.01e-02
medsiglip-448_q4_s0 base: exp F1 0.5490 | shots psd F1 0.5503 AUC 0.6946 | mean|dK| 0.0513 slope 0.851 r2 0.9999 min eig -5.74e-02
medsiglip-448_q4_s0 double: exp F1 0.5584 | shots psd F1 0.5588 AUC 0.6924 | mean|dK| 0.0962 slope 0.722 r2 0.9995 min eig -1.02e-01
medsiglip-448_q4_s0: noiseless F1 0.5548 AUC 0.7020 | rbf_cv F1 0.5357 | total 138s
wrote M_medsiglip-448_q4_s0.csv (29 rows)
```
