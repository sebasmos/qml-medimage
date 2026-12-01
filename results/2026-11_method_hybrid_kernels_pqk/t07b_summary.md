# T07b summary: trainable circuit at q = 64 (reduced design) with logged parameter movement (reading of RUNBOOK row T07b)

Runs: 40 of 40 (10 at q = 64, 30 at q = 4, 8, 12). Intervals: patient-clustered 90 percent (test subjects resampled across the 5 seeds of an encoder, 2000 resamples).

**Reading: no effect (stated as: not trained enough to say, the movement reading fails)** (primary: q = 64, kernel types with both encoders above 0.002 and a clustered 90 percent interval above 0: none). **Movement: the training did not move the circuit at q = 64** by the fixed reading (median norm at least 0.5 and median alignment gain at least 0.01).

| group | kernel | encoder | seeds | mean trained minus untrained | clustered 90% | counts |
|---|---|---|---|---|---|---|
| q64 | fidelity | medsiglip-448-v2 | 5 | +0.0001 | [+0.0000, +0.0002] | no |
| q64 | fidelity | rad-dino | 5 | +0.0000 | [-0.0001, +0.0001] | no |
| q64 | projected | medsiglip-448-v2 | 5 | +0.0001 | [-0.0003, +0.0004] | no |
| q64 | projected | rad-dino | 5 | +0.0000 | [-0.0004, +0.0005] | no |
| q4_8_12 | fidelity | medsiglip-448-v2 | 5 | +0.0001 | [-0.0003, +0.0005] | no |
| q4_8_12 | fidelity | rad-dino | 5 | -0.0003 | [-0.0006, +0.0000] | no |
| q4_8_12 | projected | medsiglip-448-v2 | 5 | +0.0000 | [-0.0003, +0.0004] | no |
| q4_8_12 | projected | rad-dino | 5 | -0.0003 | [-0.0011, +0.0004] | no |

| kernel | group | runs | median norm of trained minus initial | scale part | offset part | median largest entry | median alignment gain | moved |
|---|---|---|---|---|---|---|---|---|
| fid | q64 | 10 | 0.000 | 0.000 | 0.000 | 0.000 | +0.0000 | no |
| fid | q4_8_12 | 30 | 0.049 | 0.046 | 0.020 | 0.032 | +0.0010 | no |
| pqk | q64 | 10 | 0.055 | 0.038 | 0.040 | 0.016 | +0.0003 | no |
| pqk | q4_8_12 | 30 | 0.064 | 0.043 | 0.039 | 0.037 | +0.0015 | no |

Agreement with T07 at q = 4, 8, 12 (same seeds): mean absolute AUC difference 3.3e-05, largest 0.0002 over 120 entries (valid).
