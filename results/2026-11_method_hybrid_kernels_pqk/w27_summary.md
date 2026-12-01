# W27 summary: widened angle-scale grid (reading of RUNBOOK row W27)

Runs: 240 of 240. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: the near-classical statement stands.** Cells by class: near-equivalent 0, intermediate 10, distinct 2 (B27a had 0 near-equivalent, 10 intermediate, 2 distinct).

| encoder | q | seeds | alignment | Spearman | class | pqk_cv share at an end | fid_cv share at an end |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 20 | 0.859 | 0.972 | intermediate | 0.35 | 0.00 |
| medsiglip-448-v2 | 8 | 20 | 0.827 | 0.991 | intermediate | 0.25 | 0.00 |
| medsiglip-448-v2 | 12 | 20 | 0.809 | 0.986 | intermediate | 0.30 | 0.00 |
| medsiglip-448-v2 | 64 | 20 | 0.811 | 0.989 | intermediate | 0.25 | 0.00 |
| medsiglip-448-v2 | 128 | 20 | 0.838 | 0.984 | intermediate | 0.30 | 0.00 |
| medsiglip-448-v2 | 256 | 20 | 0.880 | 0.981 | intermediate | 0.30 | 0.00 |
| rad-dino | 4 | 20 | 0.844 | 0.984 | intermediate | 0.15 | 0.00 |
| rad-dino | 8 | 20 | 0.793 | 0.983 | distinct | 0.15 | 0.00 |
| rad-dino | 12 | 20 | 0.785 | 0.984 | distinct | 0.15 | 0.00 |
| rad-dino | 64 | 20 | 0.840 | 0.987 | intermediate | 0.30 | 0.00 |
| rad-dino | 128 | 20 | 0.892 | 0.989 | intermediate | 0.10 | 0.00 |
| rad-dino | 256 | 20 | 0.923 | 0.986 | intermediate | 0.10 | 0.00 |

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| pqk_cv(wide) minus rbf_cv | medsiglip-448-v2 | q4 | 20 | -0.0051 | [-0.0109, +0.0006] | tied |
| pqk_cv(wide) minus rbf_cv | medsiglip-448-v2 | q8 | 20 | -0.0014 | [-0.0044, +0.0015] | tied |
| pqk_cv(wide) minus rbf_cv | medsiglip-448-v2 | q12 | 20 | -0.0025 | [-0.0054, +0.0003] | tied |
| pqk_cv(wide) minus rbf_cv | medsiglip-448-v2 | q64 | 20 | -0.0001 | [-0.0024, +0.0022] | tied |
| pqk_cv(wide) minus rbf_cv | medsiglip-448-v2 | q128 | 20 | -0.0004 | [-0.0041, +0.0034] | tied |
| pqk_cv(wide) minus rbf_cv | medsiglip-448-v2 | q256 | 20 | +0.0025 | [-0.0009, +0.0060] | tied |
| pqk_cv(wide) minus rbf_cv | rad-dino | q4 | 20 | -0.0020 | [-0.0060, +0.0021] | tied |
| pqk_cv(wide) minus rbf_cv | rad-dino | q8 | 20 | -0.0015 | [-0.0051, +0.0020] | tied |
| pqk_cv(wide) minus rbf_cv | rad-dino | q12 | 20 | -0.0014 | [-0.0049, +0.0020] | tied |
| pqk_cv(wide) minus rbf_cv | rad-dino | q64 | 20 | +0.0000 | [-0.0038, +0.0039] | tied |
| pqk_cv(wide) minus rbf_cv | rad-dino | q128 | 20 | +0.0009 | [-0.0022, +0.0040] | tied |
| pqk_cv(wide) minus rbf_cv | rad-dino | q256 | 20 | +0.0025 | [-0.0010, +0.0059] | tied |
| fid_cv(wide) minus rbf_cv | medsiglip-448-v2 | q4 | 20 | +0.0006 | [-0.0019, +0.0031] | tied |
| fid_cv(wide) minus rbf_cv | medsiglip-448-v2 | q8 | 20 | -0.0002 | [-0.0018, +0.0014] | tied |
| fid_cv(wide) minus rbf_cv | medsiglip-448-v2 | q12 | 20 | +0.0000 | [-0.0012, +0.0012] | tied |
| fid_cv(wide) minus rbf_cv | medsiglip-448-v2 | q64 | 20 | +0.0003 | [-0.0018, +0.0023] | tied |
| fid_cv(wide) minus rbf_cv | medsiglip-448-v2 | q128 | 20 | -0.0000 | [-0.0021, +0.0020] | tied |
| fid_cv(wide) minus rbf_cv | medsiglip-448-v2 | q256 | 20 | +0.0029 | [+0.0001, +0.0056] | tied |
| fid_cv(wide) minus rbf_cv | rad-dino | q4 | 20 | +0.0006 | [-0.0023, +0.0034] | tied |
| fid_cv(wide) minus rbf_cv | rad-dino | q8 | 20 | -0.0002 | [-0.0024, +0.0020] | tied |
| fid_cv(wide) minus rbf_cv | rad-dino | q12 | 20 | +0.0012 | [-0.0009, +0.0033] | tied |
| fid_cv(wide) minus rbf_cv | rad-dino | q64 | 20 | -0.0009 | [-0.0030, +0.0011] | tied |
| fid_cv(wide) minus rbf_cv | rad-dino | q128 | 20 | +0.0008 | [-0.0006, +0.0022] | tied |
| fid_cv(wide) minus rbf_cv | rad-dino | q256 | 20 | +0.0016 | [-0.0011, +0.0043] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | medsiglip-448-v2 | q4 | 20 | +0.0016 | [-0.0019, +0.0051] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | medsiglip-448-v2 | q8 | 20 | -0.0000 | [-0.0004, +0.0003] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | medsiglip-448-v2 | q12 | 20 | -0.0003 | [-0.0008, +0.0003] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | medsiglip-448-v2 | q64 | 20 | -0.0000 | [-0.0001, +0.0000] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | medsiglip-448-v2 | q128 | 20 | -0.0000 | [-0.0001, +0.0001] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | medsiglip-448-v2 | q256 | 20 | +0.0000 | [-0.0000, +0.0000] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | rad-dino | q4 | 20 | +0.0003 | [-0.0001, +0.0007] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | rad-dino | q8 | 20 | -0.0000 | [-0.0002, +0.0002] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | rad-dino | q12 | 20 | +0.0005 | [-0.0004, +0.0013] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | rad-dino | q64 | 20 | -0.0000 | [-0.0001, +0.0001] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | rad-dino | q128 | 20 | +0.0001 | [-0.0000, +0.0002] | tied |
| pqk_cv(wide) minus pqk_cv(parts_b) | rad-dino | q256 | 20 | +0.0000 | [-0.0000, +0.0001] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | medsiglip-448-v2 | q4 | 20 | +0.0000 | [-0.0000, +0.0001] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | medsiglip-448-v2 | q8 | 20 | -0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | medsiglip-448-v2 | q12 | 20 | +0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | medsiglip-448-v2 | q64 | 20 | -0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | medsiglip-448-v2 | q128 | 20 | -0.0000 | [-0.0001, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | medsiglip-448-v2 | q256 | 20 | +0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | rad-dino | q4 | 20 | -0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | rad-dino | q8 | 20 | +0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | rad-dino | q12 | 20 | +0.0000 | [+0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | rad-dino | q64 | 20 | -0.0000 | [-0.0001, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | rad-dino | q128 | 20 | +0.0000 | [-0.0000, +0.0000] | tied |
| fid_cv(wide) minus fid_cv(parts_b) | rad-dino | q256 | 20 | -0.0000 | [-0.0000, +0.0000] | tied |
