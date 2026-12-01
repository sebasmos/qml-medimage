# F2a: is complex64 adequate (fixed in RUNBOOK_F2.md)

Tasks completed: 60 of 60.

* All three conditions: 59 of 60 tasks pass.
* |AUC(c128) - AUC(c64)| <= 5e-4: 60 of 60 (largest 1.18e-04).
* Decision-sign flips <= 0.5 percent: 59 of 60 (largest 0.867 percent).
* Jaccard of the disagreement sets >= 0.8: 59 of 60 (smallest 0.500; both sets empty in 0 tasks).
* Gate |AUC(c128) - S5 AUC| <= 5e-4: 60 of 60 (largest 4.10e-06).
* Verdict: complex64 is NOT adequate overall (not all 60 tasks pass).

## By encoder

* rad-dino: 29 of 30 pass (AUC 30, flips 29, Jaccard 29)
* medsiglip: 30 of 30 pass (AUC 30, flips 30, Jaccard 30)

## By (encoder, q, N) cell, passing tasks of 5 draws

* rad-dino q=8 N=2000: 5 of 5; max |AUC diff| 9.2e-06, max flips 0.100 percent, min Jaccard 0.941, set sizes c64 97 to 248
* rad-dino q=8 N=8000: 5 of 5; max |AUC diff| 1.0e-05, max flips 0.017 percent, min Jaccard 0.991, set sizes c64 79 to 246
* rad-dino q=12 N=2000: 5 of 5; max |AUC diff| 6.0e-06, max flips 0.083 percent, min Jaccard 0.981, set sizes c64 53 to 324
* rad-dino q=12 N=8000: 5 of 5; max |AUC diff| 2.9e-05, max flips 0.100 percent, min Jaccard 0.927, set sizes c64 44 to 110
* rad-dino q=16 N=2000: 5 of 5; max |AUC diff| 1.3e-05, max flips 0.017 percent, min Jaccard 0.986, set sizes c64 72 to 197
* rad-dino q=16 N=8000: 4 of 5; max |AUC diff| 1.2e-04, max flips 0.867 percent, min Jaccard 0.500, set sizes c64 62 to 202
* medsiglip q=8 N=2000: 5 of 5; max |AUC diff| 7.7e-06, max flips 0.017 percent, min Jaccard 0.996, set sizes c64 32 to 278
* medsiglip q=8 N=8000: 5 of 5; max |AUC diff| 8.2e-06, max flips 0.033 percent, min Jaccard 0.977, set sizes c64 55 to 230
* medsiglip q=12 N=2000: 5 of 5; max |AUC diff| 1.0e-05, max flips 0.050 percent, min Jaccard 0.976, set sizes c64 104 to 307
* medsiglip q=12 N=8000: 5 of 5; max |AUC diff| 3.7e-05, max flips 0.117 percent, min Jaccard 0.916, set sizes c64 67 to 88
* medsiglip q=16 N=2000: 5 of 5; max |AUC diff| 1.4e-05, max flips 0.033 percent, min Jaccard 0.969, set sizes c64 62 to 123
* medsiglip q=16 N=8000: 5 of 5; max |AUC diff| 7.6e-05, max flips 0.267 percent, min Jaccard 0.878, set sizes c64 97 to 209

## Failing tasks (1)

* rad-dino q=16 N=8000 draw 0: fails flips, Jaccard; AUC diff +1.18e-04, flips 0.867 percent, Jaccard 0.500 (sets 83 and 73, overlap 52)
