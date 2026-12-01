# R7b: the authors' single-GPU, single-pair benchmark (script unchanged) on the GPU types of the cluster

One data pair; times in seconds as printed by their script. "total" = circuit/expression + operand + path search with autotune (20 iterations) + contraction. Exponent = slope of log(time) against log(q) over q = 64 to 784.

| gpu       | device                |   max_q |   total_q16 |   total_q128 |   total_q256 |   total_q784 |   contract_q128 |   contract_q784 |   exponent_total |   exponent_contraction |   exponent_path |
|:----------|:----------------------|--------:|------------:|-------------:|-------------:|-------------:|----------------:|----------------:|-----------------:|-----------------------:|----------------:|
| a100      | NVIDIA A100 80GB PCIe |    4096 |       0.212 |        1.812 |        3.6   |       16.149 |           0.033 |           0.158 |             1.19 |                   0.76 |            1.21 |
| h100      | NVIDIA H100 80GB HBM3 |    4096 |       0.196 |        1.619 |        3.314 |       14.828 |           0.025 |           0.123 |             1.19 |                   0.77 |            1.2  |
| h200      | NVIDIA H200           |    4096 |       0.136 |        1.119 |        2.406 |       10.971 |           0.014 |           0.081 |             1.2  |                   0.81 |            1.21 |
| l40s      | NVIDIA L40S           |    4096 |       0.139 |        1.178 |        2.403 |       10.823 |           0.027 |           0.169 |             1.2  |                   0.9  |            1.21 |
| rtx_a6000 | NVIDIA RTX A6000      |    4096 |       0.231 |        1.891 |        3.946 |       17.558 |           0.037 |           0.227 |             1.19 |                   0.9  |            1.2  |

Reading 1 (pre-registered): "near-quadratic, not exponential" holds on a GPU type if the exponent of the total time over q = 64 to 784 is below 2.

- a100: exponent 1.19 (total), 0.76 (contraction only), 1.21 (path search and autotune): holds
- h100: exponent 1.19 (total), 0.77 (contraction only), 1.2 (path search and autotune): holds
- h200: exponent 1.2 (total), 0.81 (contraction only), 1.21 (path search and autotune): holds
- l40s: exponent 1.2 (total), 0.9 (contraction only), 1.21 (path search and autotune): holds
- rtx_a6000: exponent 1.19 (total), 0.9 (contraction only), 1.2 (path search and autotune): holds
