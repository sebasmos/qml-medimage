# B01b summary: matched classical controls C12 and C7m on the Fashion-MNIST 64-qubit cell (readings of RUNBOOK row B01b applied mechanically)

Seeds: C12 100, C7m 100 of 100 (complete).

**Reading 0 (validity):** recomputed `C7t_<rule>` and `rbf_cv` against the stored B01 values: largest absolute AUC difference 0.00e+00 over 10 checks (tolerance 1e-06): valid.

**Readings 1 and 2: mixed: 2 of 4 contrasts survive (see the table).** A lead survives a control if the mean is above +0.002 and the Holm p (over the four) is below 0.05.

| contrast | seeds | mean | 90% interval | wins | p | Holm p | survives |
|---|---|---|---|---|---|---|---|
| HB_avg minus C12_avg | 100 | +0.0142 | [+0.0112, +0.0177] | 95/100 | 0.0000 | 0.0000 | yes |
| HB_cka_select minus C12_cka_select | 100 | +0.0039 | [+0.0021, +0.0060] | 57/100 | 0.0003 | 0.0009 | yes |
| HB_avg minus C7m_avg | 100 | -0.0046 | [-0.0062, -0.0033] | 19/100 | 1.0000 | 1.0000 | no |
| HB_cka_select minus C7m_cka_select | 100 | +0.0015 | [-0.0006, +0.0035] | 64/100 | 0.1255 | 0.2510 | no |

**Reading 3 (beside, outside the readings):**

| contrast | seeds | mean | 90% interval | wins |
|---|---|---|---|---|
| HB_cv_select minus C12_cv_select | 100 | +0.0016 | [+0.0003, +0.0029] | 32/100 |
| HB_alignf minus C12_alignf | 100 | +0.0033 | [+0.0017, +0.0051] | 64/100 |
| C12_avg minus rbf_cv | 100 | -0.0176 | [-0.0209, -0.0147] | 7/100 |
| C12_cka_select minus rbf_cv | 100 | -0.0031 | [-0.0047, -0.0014] | 31/100 |
| C12_cv_select minus rbf_cv | 100 | -0.0002 | [-0.0009, +0.0005] | 9/100 |
| C12_alignf minus rbf_cv | 100 | -0.0026 | [-0.0041, -0.0010] | 38/100 |
| HB_cv_select minus C7m_cv_select | 100 | -0.0019 | [-0.0034, -0.0005] | 26/100 |
| HB_alignf minus C7m_alignf | 100 | -0.0005 | [-0.0022, +0.0012] | 56/100 |
| C7m_avg minus rbf_cv | 100 | +0.0012 | [-0.0005, +0.0032] | 45/100 |
| C7m_cka_select minus rbf_cv | 100 | -0.0006 | [-0.0032, +0.0022] | 34/100 |
| C7m_cv_select minus rbf_cv | 100 | +0.0032 | [+0.0011, +0.0055] | 23/100 |
| C7m_alignf minus rbf_cv | 100 | +0.0012 | [-0.0013, +0.0038] | 37/100 |

