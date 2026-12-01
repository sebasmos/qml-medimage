# P23 summary: precision of the 128 and 256 qubit kernels (reading of RUNBOOK row P23)

Runs: 5 seeds per cell, cells 8 of 8.

**Reading: float64 is adequate** (median relative error of float64 at most 1e-9 in every cell: True; largest AUC difference float64 against long double at most 1e-4: True).

| encoder | q | beta | seeds | smallest entry | median rel. err. f64 | max rel. err. f64 | median rel. err. long double | max rel. err. long double | median rel. err. log-domain | max AUC diff |
|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 128 | 0.25 | 5 | 2.67e-02 | 4.5e-14 | 6.1e-14 | 2.6e-17 | 3.2e-17 | 4.5e-14 | 0.0e+00 |
| medsiglip-448-v2 | 128 | 1.0 | 5 | 4.38e-25 | 4.6e-14 | 2.5e-13 | 2.5e-17 | 9.1e-17 | 4.6e-14 | 0.0e+00 |
| medsiglip-448-v2 | 256 | 0.25 | 5 | 3.79e-03 | 9.2e-14 | 1.1e-13 | 5.1e-17 | 6.1e-17 | 9.2e-14 | 0.0e+00 |
| medsiglip-448-v2 | 256 | 1.0 | 5 | 1.33e-39 | 9.1e-14 | 1.2e-13 | 5.1e-17 | 6.2e-17 | 9.2e-14 | 0.0e+00 |
| rad-dino | 128 | 0.25 | 5 | 1.87e-02 | 4.6e-14 | 5.9e-14 | 2.6e-17 | 3.3e-17 | 4.6e-14 | 0.0e+00 |
| rad-dino | 128 | 1.0 | 5 | 3.64e-28 | 4.5e-14 | 8.5e-14 | 2.6e-17 | 3.7e-17 | 4.6e-14 | 0.0e+00 |
| rad-dino | 256 | 0.25 | 5 | 3.83e-03 | 9.2e-14 | 1.1e-13 | 5.1e-17 | 6.1e-17 | 9.2e-14 | 0.0e+00 |
| rad-dino | 256 | 1.0 | 5 | 1.72e-40 | 9.0e-14 | 1.3e-13 | 5.2e-17 | 6.5e-17 | 9.2e-14 | 0.0e+00 |
