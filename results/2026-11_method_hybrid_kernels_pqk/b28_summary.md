# B28a summary: t-intervals of the real and planted advantage at 64 to 256 qubits (reading of RUNBOOK row B28a applied mechanically)

| encoder | contrast | real mean | real 90% t-interval | planted mean | planted 90% t-interval | margin (planted mean minus real upper end) | one-sided p | reading |
|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | pqk_cv-rbf_cv | +0.0007 | [-0.0010, +0.0024] | +0.0026 | [+0.0018, +0.0034] | +0.0002 | 0.2998 | not supported |
| medsiglip-448-v2 | fid_cv-rbf_cv | +0.0010 | [-0.0001, +0.0021] | +0.0014 | [+0.0008, +0.0021] | -0.0007 | 0.9617 | not supported |
| rad-dino | pqk_cv-rbf_cv | +0.0011 | [-0.0013, +0.0035] | +0.0044 | [+0.0036, +0.0052] | +0.0009 | 0.0387 | narrow |
| rad-dino | fid_cv-rbf_cv | +0.0005 | [-0.0007, +0.0016] | +0.0034 | [+0.0025, +0.0044] | +0.0018 | 0.0033 | excluded-real-above-it |
