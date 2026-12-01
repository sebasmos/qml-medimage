# B27a summary: tuned projected kernel against the tuned RBF (readings of RUNBOOK row B27a applied mechanically)

Cells: 12 of 12 (runs: 240 of 240).

Classes: near-equivalent 0, intermediate 10, distinct 2.
CV picks at the narrow end (share of seeds at angle scale 0.25 or smaller at least 0.5): `pqk_cv` in 10 of 12 cells, `fid_cv` in 8 of 12.

| encoder | q | seeds | alignment | Spearman | class | pqk_cv share <= 0.25 | fid_cv share <= 0.25 |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 20 | 0.855 | 0.968 | intermediate | 0.60 | 0.45 |
| medsiglip-448-v2 | 8 | 20 | 0.828 | 0.991 | intermediate | 0.85 | 0.55 |
| medsiglip-448-v2 | 12 | 20 | 0.809 | 0.986 | intermediate | 0.80 | 0.50 |
| medsiglip-448-v2 | 64 | 20 | 0.811 | 0.989 | intermediate | 0.90 | 0.95 |
| medsiglip-448-v2 | 128 | 20 | 0.838 | 0.984 | intermediate | 0.75 | 0.70 |
| medsiglip-448-v2 | 256 | 20 | 0.880 | 0.981 | intermediate | 0.95 | 1.00 |
| rad-dino | 4 | 20 | 0.844 | 0.984 | intermediate | 0.45 | 0.10 |
| rad-dino | 8 | 20 | 0.793 | 0.983 | distinct | 0.45 | 0.30 |
| rad-dino | 12 | 20 | 0.784 | 0.983 | distinct | 0.55 | 0.25 |
| rad-dino | 64 | 20 | 0.840 | 0.987 | intermediate | 0.80 | 0.70 |
| rad-dino | 128 | 20 | 0.892 | 0.989 | intermediate | 0.60 | 0.60 |
| rad-dino | 256 | 20 | 0.923 | 0.986 | intermediate | 0.85 | 1.00 |
