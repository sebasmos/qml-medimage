# Checks of the noise simulation (written by p6_validate.py; synthetic angles, no data set read)

## Self-test of p6_lib.py

| check | value | passed |
|---|---|---|
| rotation maps against generic construction, max abs diff | 1.388e-16 | yes |
| q=3 noisy inversion-test probability against dense simulation, max abs diff | 3.886e-16 | yes |
| q=3 noisy one-qubit expectations against dense simulation, max abs diff | 9.992e-16 | yes |
| q=3 noisy neighbour correlators against dense simulation, max abs diff | 5.551e-16 | yes |
| q=5 noisy inversion-test probability against dense simulation, max abs diff | 1.943e-16 | yes |
| q=5 noisy one-qubit expectations against dense simulation, max abs diff | 2.776e-15 | yes |
| q=5 noisy neighbour correlators against dense simulation, max abs diff | 2.109e-15 | yes |
| sampler z scores (n=1320): mean +0.023, sd 0.985, max abs | 3.300e+00 | yes |
| q=4 noiseless inversion-test probability against the exact kernel, max abs diff | 3.886e-16 | yes |
| q=4 noiseless one-qubit expectations against the statevector, max abs diff | 7.772e-16 | yes |
| q=4 noiseless ZZ neighbour correlators against the statevector, max abs diff | 7.216e-16 | yes |
| q=12 noiseless inversion-test probability against the exact kernel, max abs diff | 2.359e-16 | yes |
| q=12 noiseless one-qubit expectations against the statevector, max abs diff | 3.331e-15 | yes |
| q=12 noiseless ZZ neighbour correlators against the statevector, max abs diff | 1.277e-15 | yes |
| q=16 noiseless inversion-test probability against the exact kernel, max abs diff | 4.163e-17 | yes |
| q=20 noiseless inversion-test probability against the exact kernel, max abs diff | 2.429e-17 | yes |
| product circuit: connected correlators, max abs | 2.220e-16 | yes |
| product circuit: diagonal of the kernel minus 1, max abs | 1.998e-15 | yes |

## Against Qiskit Aer (explicit noise instructions, calibration line, tolerance 1e-9)

Qiskit 1.2.4, Qiskit Aer 0.15.1, method density_matrix.

| q | error scale | pairs | inversion test, max abs diff | one-qubit expectations, max abs diff | neighbour correlators, max abs diff |
|---|---|---|---|---|---|
| 4 | 1 | 20 | 4.16e-16 | 6.66e-16 | 7.77e-16 |
| 4 | 3 | 20 | 2.11e-15 | 2.00e-15 | 1.39e-15 |
| 6 | 1 | 20 | 1.28e-15 | 1.89e-15 | 1.78e-15 |
| 6 | 3 | 20 | 9.99e-16 | 1.78e-15 | 1.33e-15 |
| 8 | 1 | 20 | 8.33e-16 | 1.44e-15 | 1.67e-15 |
| 8 | 3 | 20 | 1.94e-16 | 1.78e-15 | 1.78e-15 |

## Timing on this node (48 cores visible, threads as set by the job)

| q | inversion test, microseconds per pair | sampler, seconds per 256 data points (3 bases, 1,024 shots) |
|---|---|---|
| 12 | 10.5 | 0.7 |
| 16 | 12.4 | 0.9 |
| 20 | 15.7 | 1.2 |

Result: self-test passed; Aer comparison passed.
