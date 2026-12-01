# T07c stage 1: gain sweep on seeds 0 and 1 (training-subsample alignment only; no test value is computed in this stage)

Runs: 96 of 96. Movement threshold (unchanged from T07b): median norm of trained minus initial parameters at least 0.5 and median alignment gain on the subsample at least 0.01, over the 4 runs of the selected gain.

**Stage 1 result: 7 of 8 cells (kernel type x q) pass and go to stage 2: fid_q4, fid_q8, fid_q12, pqk_q4, pqk_q8, pqk_q12, pqk_q64.** Not moved (bounded wording kept, no stage 2): fid_q64.

| kernel | q | gain | runs | mean alignment gain | median alignment gain | median norm | scale part | offset part | median kept iterate | clipped share | moved | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fidelity | 4 | 0.05 | 4 | +0.0207 | +0.0210 | 0.614 | 0.605 | 0.126 | 200 | 0.32 | yes |  |
| fidelity | 4 | 0.2 | 4 | +0.0371 | +0.0376 | 1.495 | 1.248 | 0.649 | 200 | 0.10 | yes |  |
| fidelity | 4 | 0.8 | 4 | +0.0575 | +0.0602 | 3.250 | 1.438 | 2.650 | 190 | 0.18 | yes | yes |
| fidelity | 8 | 0.05 | 4 | +0.0120 | +0.0112 | 0.555 | 0.529 | 0.190 | 200 | 0.26 | yes |  |
| fidelity | 8 | 0.2 | 4 | +0.0393 | +0.0379 | 2.076 | 1.608 | 0.975 | 200 | 0.24 | yes |  |
| fidelity | 8 | 0.8 | 4 | +0.0535 | +0.0374 | 4.654 | 3.123 | 3.191 | 200 | 0.12 | yes | yes |
| fidelity | 12 | 0.05 | 4 | +0.0103 | +0.0084 | 0.753 | 0.664 | 0.353 | 200 | 0.40 | no |  |
| fidelity | 12 | 0.2 | 4 | +0.0330 | +0.0216 | 2.172 | 1.578 | 1.431 | 200 | 0.30 | yes |  |
| fidelity | 12 | 0.8 | 4 | +0.0457 | +0.0344 | 6.249 | 3.521 | 5.136 | 200 | 0.30 | yes | yes |
| fidelity | 64 | 0.05 | 4 | +0.0000 | +0.0000 | 1.137 | 0.922 | 0.678 | 200 | 0.72 | no |  |
| fidelity | 64 | 0.2 | 4 | +0.0008 | +0.0006 | 4.927 | 3.426 | 3.581 | 200 | 0.94 | no |  |
| fidelity | 64 | 0.8 | 4 | +0.0142 | +0.0074 | 15.603 | 9.694 | 12.591 | 200 | 0.99 | no | yes |
| projected | 4 | 0.05 | 4 | +0.0186 | +0.0172 | 0.697 | 0.504 | 0.504 | 200 | 0.38 | yes |  |
| projected | 4 | 0.2 | 4 | +0.0310 | +0.0323 | 1.376 | 0.870 | 0.908 | 200 | 0.10 | yes |  |
| projected | 4 | 0.8 | 4 | +0.0359 | +0.0338 | 3.333 | 1.895 | 2.722 | 170 | 0.24 | yes | yes |
| projected | 8 | 0.05 | 4 | +0.0169 | +0.0166 | 0.673 | 0.472 | 0.505 | 200 | 0.41 | yes |  |
| projected | 8 | 0.2 | 4 | +0.0397 | +0.0353 | 1.866 | 1.187 | 1.413 | 200 | 0.25 | yes |  |
| projected | 8 | 0.8 | 4 | +0.0499 | +0.0434 | 4.168 | 2.238 | 3.237 | 200 | 0.28 | yes | yes |
| projected | 12 | 0.05 | 4 | +0.0137 | +0.0129 | 0.766 | 0.491 | 0.573 | 200 | 0.25 | yes |  |
| projected | 12 | 0.2 | 4 | +0.0399 | +0.0361 | 2.372 | 1.669 | 1.636 | 200 | 0.19 | yes |  |
| projected | 12 | 0.8 | 4 | +0.0497 | +0.0438 | 5.850 | 4.078 | 4.203 | 200 | 0.24 | yes | yes |
| projected | 64 | 0.05 | 4 | +0.0062 | +0.0061 | 0.942 | 0.602 | 0.741 | 200 | 0.30 | no |  |
| projected | 64 | 0.2 | 4 | +0.0213 | +0.0207 | 3.727 | 2.321 | 2.882 | 200 | 0.33 | yes |  |
| projected | 64 | 0.8 | 4 | +0.0413 | +0.0420 | 14.144 | 10.089 | 9.426 | 200 | 0.47 | yes | yes |
