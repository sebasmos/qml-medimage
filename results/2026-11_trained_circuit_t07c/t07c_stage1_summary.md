# T07c stage 1: gain sweep on seeds 0 and 1 (training-subsample alignment only; no test value is computed in this stage)

Runs: 96 of 96. Movement threshold (unchanged from T07b): median norm of trained minus initial parameters at least 0.5 and median alignment gain on the subsample at least 0.01, over the 4 runs of the selected gain.

**Stage 1 result: 8 of 8 cells (kernel type x q) pass and go to stage 2: fid_q4, fid_q8, fid_q12, fid_q64, pqk_q4, pqk_q8, pqk_q12, pqk_q64.** Not moved (bounded wording kept, no stage 2): none.

| kernel | q | gain | runs | mean alignment gain | median alignment gain | median norm | scale part | offset part | median kept iterate | clipped share | moved | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fidelity | 4 | 0.05 | 4 | +0.0203 | +0.0205 | 0.608 | 0.599 | 0.125 | 200 | 0.29 | yes |  |
| fidelity | 4 | 0.2 | 4 | +0.0368 | +0.0376 | 1.489 | 1.238 | 0.643 | 200 | 0.10 | yes |  |
| fidelity | 4 | 0.8 | 4 | +0.0569 | +0.0600 | 3.299 | 1.468 | 2.731 | 200 | 0.18 | yes | yes |
| fidelity | 8 | 0.05 | 4 | +0.0119 | +0.0110 | 0.555 | 0.530 | 0.186 | 200 | 0.26 | yes |  |
| fidelity | 8 | 0.2 | 4 | +0.0391 | +0.0377 | 2.089 | 1.618 | 0.960 | 200 | 0.24 | yes |  |
| fidelity | 8 | 0.8 | 4 | +0.0624 | +0.0531 | 4.002 | 2.737 | 2.944 | 200 | 0.20 | yes | yes |
| fidelity | 12 | 0.05 | 4 | +0.0103 | +0.0084 | 0.750 | 0.660 | 0.349 | 200 | 0.40 | no |  |
| fidelity | 12 | 0.2 | 4 | +0.0326 | +0.0207 | 2.211 | 1.602 | 1.425 | 200 | 0.29 | yes |  |
| fidelity | 12 | 0.8 | 4 | +0.0446 | +0.0320 | 6.494 | 3.392 | 4.874 | 200 | 0.26 | yes | yes |
| fidelity | 64 | 0.05 | 4 | +0.0000 | +0.0000 | 1.125 | 0.916 | 0.668 | 200 | 0.71 | no |  |
| fidelity | 64 | 0.2 | 4 | +0.0008 | +0.0006 | 4.910 | 3.404 | 3.573 | 200 | 0.95 | no |  |
| fidelity | 64 | 0.8 | 4 | +0.0162 | +0.0137 | 15.908 | 9.459 | 12.408 | 200 | 0.99 | yes | yes |
| projected | 4 | 0.05 | 4 | +0.0184 | +0.0169 | 0.697 | 0.504 | 0.513 | 200 | 0.38 | yes |  |
| projected | 4 | 0.2 | 4 | +0.0305 | +0.0314 | 1.363 | 0.865 | 0.903 | 200 | 0.09 | yes |  |
| projected | 4 | 0.8 | 4 | +0.0364 | +0.0351 | 3.637 | 1.585 | 3.320 | 195 | 0.29 | yes | yes |
| projected | 8 | 0.05 | 4 | +0.0165 | +0.0163 | 0.667 | 0.454 | 0.499 | 200 | 0.39 | yes |  |
| projected | 8 | 0.2 | 4 | +0.0392 | +0.0347 | 1.836 | 1.160 | 1.416 | 200 | 0.24 | yes |  |
| projected | 8 | 0.8 | 4 | +0.0530 | +0.0492 | 4.329 | 3.164 | 3.425 | 200 | 0.27 | yes | yes |
| projected | 12 | 0.05 | 4 | +0.0134 | +0.0126 | 0.752 | 0.477 | 0.572 | 200 | 0.22 | yes |  |
| projected | 12 | 0.2 | 4 | +0.0394 | +0.0352 | 2.361 | 1.658 | 1.627 | 200 | 0.18 | yes |  |
| projected | 12 | 0.8 | 4 | +0.0519 | +0.0435 | 5.838 | 4.679 | 4.047 | 200 | 0.23 | yes | yes |
| projected | 64 | 0.05 | 4 | +0.0061 | +0.0061 | 0.932 | 0.573 | 0.751 | 200 | 0.29 | no |  |
| projected | 64 | 0.2 | 4 | +0.0212 | +0.0205 | 3.822 | 2.339 | 3.022 | 200 | 0.33 | yes |  |
| projected | 64 | 0.8 | 4 | +0.0437 | +0.0433 | 13.409 | 9.028 | 9.911 | 200 | 0.47 | yes | yes |
