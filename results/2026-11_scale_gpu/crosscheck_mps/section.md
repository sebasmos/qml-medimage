Compared 60 finished tasks (60 computed entirely with the post-fix PCA, 0 partly, 0 entirely before the fix; see below).
Script `crosscheck_mps/crosscheck_mps.py`, outputs `crosscheck_mps/crosscheck.csv`, `crosscheck_mps/timing.csv`.

### Headline

* All 60 tasks were computed entirely after the PCA fix of 2026-10-31 06:58 (deterministic PCA, every block by a job started after the fix): the two kernels agree to **2.9e-05 max abs** (4.6e-06 median over tasks), the balanced SVC predicts identical test labels in 60 of 60 tasks and the F1 differs by at most 0.0000; the spread is the size of the float32-vs-float64 embedding effect (below), not a kernel error. Rounding to 8 decimals alone is <= 5.0e-9.
* Earlier comparison runs on this folder (kept as `prev28tasks_*` and `prev52clean_*`) found tasks computed or resumed with the pre-fix unseeded PCA; those differed by up to 6.2e-02 (q = 256, beta = 1/4), a feature difference, not a contraction difference. The 16 tasks computed entirely before the fix and the 380 pre-fix blocks of 8 further tasks were recomputed on 2 Nov 2026 (old data kept in `kernels_preseed/` and, per task, `blocks_preseed/` and `preseed_assembled/`; nothing deleted), so no pre-fix block remains.
* The cuTensorNet contraction is exact to the precision of the inputs: the first 32 pairs of every task also match an independent recurrence to <= 1e-15.

### Per (encoder, q, beta), over seeds 0-2

| encoder | q | beta | tasks | train max abs | train mean abs | test max abs | test mean abs | max abs, blocks with identical features | max abs F1 diff | min identical-label fraction |
|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448 | 16 | 1 | 3 | 1.5e-05 | 2.2e-07 | 1.0e-05 | 2.2e-07 | 1.5e-05 | 0.0000 | 1.0000 |
| medsiglip-448 | 16 | 1/4 | 3 | 2.5e-06 | 1.0e-07 | 2.5e-06 | 1.0e-07 | 2.5e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 32 | 1 | 3 | 4.6e-06 | 1.1e-07 | 4.0e-06 | 1.1e-07 | 4.6e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 32 | 1/4 | 3 | 2.1e-06 | 1.7e-07 | 2.1e-06 | 1.7e-07 | 2.1e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 64 | 1 | 3 | 5.8e-06 | 4.2e-08 | 4.1e-06 | 4.2e-08 | 5.8e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 64 | 1/4 | 3 | 4.8e-06 | 4.1e-07 | 5.8e-06 | 4.1e-07 | 5.8e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 128 | 1 | 3 | 1.8e-06 | 4.2e-09 | 1.7e-06 | 4.3e-09 | 1.8e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 128 | 1/4 | 3 | 9.6e-06 | 7.3e-07 | 8.7e-06 | 7.2e-07 | 9.6e-06 | 0.0000 | 1.0000 |
| medsiglip-448 | 256 | 1 | 3 | 1.0e-07 | 3.5e-11 | 7.0e-08 | 3.1e-11 | 1.0e-07 | 0.0000 | 1.0000 |
| medsiglip-448 | 256 | 1/4 | 3 | 1.2e-05 | 9.8e-07 | 1.2e-05 | 1.0e-06 | 1.2e-05 | 0.0000 | 1.0000 |
| rad-dino | 16 | 1 | 3 | 2.8e-05 | 1.7e-06 | 2.9e-05 | 1.8e-06 | 2.9e-05 | 0.0000 | 1.0000 |
| rad-dino | 16 | 1/4 | 3 | 1.0e-05 | 7.0e-07 | 9.7e-06 | 6.6e-07 | 1.0e-05 | 0.0000 | 1.0000 |
| rad-dino | 32 | 1 | 3 | 2.4e-05 | 6.4e-07 | 2.1e-05 | 7.3e-07 | 2.4e-05 | 0.0000 | 1.0000 |
| rad-dino | 32 | 1/4 | 3 | 2.2e-05 | 1.0e-06 | 2.1e-05 | 9.6e-07 | 2.2e-05 | 0.0000 | 1.0000 |
| rad-dino | 64 | 1 | 3 | 5.1e-06 | 4.6e-08 | 4.5e-06 | 6.9e-08 | 5.1e-06 | 0.0000 | 1.0000 |
| rad-dino | 64 | 1/4 | 3 | 1.4e-05 | 1.2e-06 | 1.1e-05 | 1.1e-06 | 1.4e-05 | 0.0000 | 1.0000 |
| rad-dino | 128 | 1 | 3 | 1.7e-06 | 3.2e-10 | 1.5e-06 | 6.4e-10 | 1.7e-06 | 0.0000 | 1.0000 |
| rad-dino | 128 | 1/4 | 3 | 1.2e-05 | 1.3e-06 | 1.0e-05 | 1.3e-06 | 1.2e-05 | 0.0000 | 1.0000 |
| rad-dino | 256 | 1 | 3 | 9.3e-07 | 2.7e-12 | 1.0e-06 | 6.3e-12 | 1.0e-06 | 0.0000 | 1.0000 |
| rad-dino | 256 | 1/4 | 3 | 1.8e-05 | 1.1e-06 | 2.2e-05 | 1.2e-06 | 2.2e-05 | 0.0000 | 1.0000 |

(Mean abs columns are means over seeds; max columns are maxima. "blocks with identical features" = blocks of 2,500 pairs run by jobs that started after the PCA fix; n/a if none.)

### History: why earlier comparisons differed (PCA draw, not the kernel; resolved 2 Nov 2026)

`qve/process.py::data_prepare_cv` was changed on 2026-10-31 06:58 (commit 8abf66b4) from `PCA(svd_solver='auto')` (randomized, unseeded) to `svd_solver='full', random_state=0`. The GPU array started on 2026-10-30 22:13; every block written by a job that started before the change used a randomized PCA draw that cannot be reproduced. Jobs started after 09:30 on 2026-10-31 (including requeued tails of old tasks) use the deterministic PCA that this cross-check rebuilds. Mixed tasks (e.g. medsiglip seed 0, q = 128: 46 train blocks old, 4 train + all 48 test blocks new) show it directly: test block agrees to 2.2e-7, train max abs 3.9e-3 only in the old blocks.

| quantity (tasks with blocks after the PCA fix, n = 60) | median | max |
|---|---|---|
| GPU vs MPS on those blocks, max abs | 4.8e-06 | 2.9e-05 |
| MPS float32-embedding features vs float64-embedding features, train max abs | 3.2e-06 | 2.3e-05 |
| the features themselves, float32 vs float64 pipeline, max abs | 8.0e-05 | 8.6e-04 |

### Per task

| encoder | seed | q | beta | train max abs | train mean abs | test max abs | train rel. Frobenius | off-diag mean diff | eff. rank diff | F1 gpu | F1 mps | F1 diff | identical labels | blocks after PCA fix |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448 | 0 | 16 | 1 | 1.5e-05 | 4.3e-07 | 1.0e-05 | 5.0e-06 | +1.4e-08 | -4.8e-06 | 0.5466 | 0.5466 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 16 | 1 | 1.1e-06 | 8.7e-08 | 1.1e-06 | 5.6e-07 | -2.6e-08 | +1.8e-05 | 0.4420 | 0.4420 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 16 | 1 | 1.2e-06 | 1.4e-07 | 1.3e-06 | 8.6e-07 | -3.1e-08 | +1.7e-05 | 0.4561 | 0.4561 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 16 | 1/4 | 2.5e-06 | 2.2e-07 | 2.5e-06 | 3.8e-07 | +8.9e-09 | -1.0e-07 | 0.6026 | 0.6026 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 16 | 1/4 | 4.4e-07 | 3.4e-08 | 4.9e-07 | 5.3e-08 | -7.3e-09 | +8.3e-08 | 0.4751 | 0.4751 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 16 | 1/4 | 4.7e-07 | 5.7e-08 | 4.7e-07 | 8.5e-08 | -1.5e-08 | +1.4e-07 | 0.4359 | 0.4359 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 32 | 1 | 2.2e-06 | 6.2e-08 | 1.7e-06 | 2.0e-06 | +1.1e-08 | -4.5e-05 | 0.4915 | 0.4915 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 32 | 1 | 2.2e-06 | 9.6e-08 | 2.7e-06 | 1.7e-06 | -3.6e-08 | +1.1e-04 | 0.4397 | 0.4397 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 32 | 1 | 4.6e-06 | 1.7e-07 | 4.0e-06 | 3.2e-06 | -6.7e-09 | +3.8e-06 | 0.4143 | 0.4143 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 32 | 1/4 | 1.5e-06 | 1.6e-07 | 1.5e-06 | 2.8e-07 | +4.4e-08 | -1.3e-06 | 0.5882 | 0.5882 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 32 | 1/4 | 1.6e-06 | 1.6e-07 | 1.6e-06 | 2.8e-07 | +1.3e-08 | -2.3e-07 | 0.4778 | 0.4778 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 32 | 1/4 | 2.1e-06 | 1.9e-07 | 2.1e-06 | 3.2e-07 | -1.4e-08 | +1.5e-07 | 0.4471 | 0.4471 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 64 | 1 | 1.1e-06 | 1.1e-08 | 1.1e-06 | 6.7e-07 | +3.4e-09 | -5.5e-06 | 0.2558 | 0.2558 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 64 | 1 | 5.8e-06 | 6.7e-08 | 4.1e-06 | 3.4e-06 | +5.2e-08 | -1.8e-04 | 0.1798 | 0.1798 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 64 | 1 | 3.0e-06 | 4.7e-08 | 3.0e-06 | 2.3e-06 | +1.7e-08 | -5.7e-05 | 0.1818 | 0.1818 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 64 | 1/4 | 2.9e-06 | 3.4e-07 | 3.3e-06 | 7.2e-07 | +2.5e-07 | -1.9e-05 | 0.5833 | 0.5833 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 64 | 1/4 | 4.6e-06 | 5.1e-07 | 5.8e-06 | 9.9e-07 | +4.3e-07 | -2.0e-05 | 0.5204 | 0.5204 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 64 | 1/4 | 4.8e-06 | 3.6e-07 | 5.0e-06 | 7.3e-07 | +1.2e-07 | -5.8e-06 | 0.4327 | 0.4327 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 128 | 1 | 2.0e-07 | 4.4e-10 | 1.8e-07 | 6.5e-08 | +9.1e-11 | -7.0e-09 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 128 | 1 | 1.6e-06 | 7.3e-09 | 1.7e-06 | 6.8e-07 | +4.9e-09 | -6.4e-06 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 128 | 1 | 1.8e-06 | 4.7e-09 | 1.3e-06 | 4.8e-07 | +3.7e-09 | -3.4e-06 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 128 | 1/4 | 4.0e-06 | 5.4e-07 | 3.7e-06 | 1.5e-06 | +3.4e-07 | -8.9e-05 | 0.5616 | 0.5616 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 128 | 1/4 | 5.0e-06 | 7.4e-07 | 5.1e-06 | 1.8e-06 | +5.0e-07 | -7.5e-05 | 0.5269 | 0.5269 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 128 | 1/4 | 9.6e-06 | 8.9e-07 | 8.7e-06 | 2.4e-06 | +7.5e-07 | -1.3e-04 | 0.4103 | 0.4103 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 256 | 1 | 1.0e-08 | 4.8e-13 | 1.0e-08 | 1.5e-09 | +3.2e-13 | -1.6e-11 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 256 | 1 | 1.0e-07 | 8.7e-11 | 7.0e-08 | 2.7e-08 | -8.0e-11 | +4.2e-09 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 256 | 1 | 2.0e-08 | 1.7e-11 | 2.0e-08 | 9.4e-09 | -8.8e-13 | +2.0e-11 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 0 | 256 | 1/4 | 6.5e-06 | 5.2e-07 | 6.0e-06 | 3.3e-06 | +2.9e-07 | -3.0e-04 | 0.5255 | 0.5255 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 1 | 256 | 1/4 | 1.1e-05 | 1.3e-06 | 1.2e-05 | 5.4e-06 | -1.2e-06 | +7.7e-04 | 0.4557 | 0.4557 | +0.0000 | 1.0000 | 98/98 |
| medsiglip-448 | 2 | 256 | 1/4 | 1.2e-05 | 1.1e-06 | 1.2e-05 | 5.1e-06 | +5.4e-07 | -4.2e-04 | 0.4082 | 0.4082 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 16 | 1 | 8.7e-06 | 6.9e-07 | 8.7e-06 | 5.1e-06 | -4.3e-07 | +4.1e-04 | 0.5867 | 0.5867 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 16 | 1 | 2.1e-05 | 2.4e-06 | 1.8e-05 | 1.5e-05 | +2.4e-06 | -1.9e-03 | 0.5714 | 0.5714 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 16 | 1 | 2.8e-05 | 2.0e-06 | 2.9e-05 | 1.2e-05 | +4.1e-07 | -1.4e-04 | 0.5833 | 0.5833 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 16 | 1/4 | 2.7e-06 | 3.0e-07 | 2.8e-06 | 4.6e-07 | -1.9e-07 | +2.3e-06 | 0.5000 | 0.5000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 16 | 1/4 | 6.6e-06 | 1.1e-06 | 6.6e-06 | 1.5e-06 | +1.1e-06 | -1.3e-05 | 0.5111 | 0.5111 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 16 | 1/4 | 1.0e-05 | 7.0e-07 | 9.7e-06 | 1.2e-06 | +1.8e-07 | -1.7e-06 | 0.5576 | 0.5576 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 32 | 1 | 2.4e-05 | 7.0e-07 | 2.1e-05 | 2.0e-05 | -2.3e-07 | +7.4e-04 | 0.5469 | 0.5469 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 32 | 1 | 1.1e-05 | 7.2e-07 | 1.5e-05 | 1.2e-05 | +4.0e-07 | -8.5e-04 | 0.5033 | 0.5033 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 32 | 1 | 9.9e-06 | 5.0e-07 | 1.1e-05 | 1.2e-05 | +3.7e-07 | -1.1e-03 | 0.5658 | 0.5658 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 32 | 1/4 | 2.2e-05 | 1.3e-06 | 2.1e-05 | 2.4e-06 | -4.2e-07 | +9.6e-06 | 0.5556 | 0.5556 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 32 | 1/4 | 5.2e-06 | 8.5e-07 | 5.5e-06 | 1.3e-06 | +5.9e-07 | -1.0e-05 | 0.5699 | 0.5699 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 32 | 1/4 | 8.9e-06 | 9.4e-07 | 9.9e-06 | 1.6e-06 | +7.2e-07 | -1.5e-05 | 0.5355 | 0.5355 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 64 | 1 | 2.9e-06 | 4.1e-08 | 4.5e-06 | 2.1e-06 | -8.8e-09 | +1.3e-05 | 0.1500 | 0.1500 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 64 | 1 | 5.1e-06 | 6.8e-08 | 4.4e-06 | 3.4e-06 | +3.0e-08 | -5.5e-05 | 0.0789 | 0.0789 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 64 | 1 | 3.2e-06 | 3.0e-08 | 4.4e-06 | 1.7e-06 | -1.4e-08 | +2.2e-05 | 0.1026 | 0.1026 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 64 | 1/4 | 9.6e-06 | 1.1e-06 | 9.8e-06 | 2.3e-06 | -2.6e-07 | +1.5e-05 | 0.5419 | 0.5419 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 64 | 1/4 | 1.4e-05 | 1.5e-06 | 1.1e-05 | 3.0e-06 | +7.5e-07 | -4.9e-05 | 0.5392 | 0.5392 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 64 | 1/4 | 7.0e-06 | 8.5e-07 | 7.2e-06 | 1.8e-06 | -4.0e-07 | +3.0e-05 | 0.5445 | 0.5445 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 128 | 1 | 2.5e-07 | 3.6e-10 | 4.3e-07 | 6.3e-08 | -9.3e-11 | +1.2e-09 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 128 | 1 | 1.7e-06 | 3.6e-10 | 1.5e-06 | 1.4e-07 | -1.1e-10 | +1.5e-06 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 128 | 1 | 5.6e-07 | 2.4e-10 | 2.6e-07 | 6.2e-08 | -1.2e-10 | +2.6e-08 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 128 | 1/4 | 1.2e-05 | 1.5e-06 | 1.0e-05 | 4.7e-06 | -6.2e-07 | +1.9e-04 | 0.6144 | 0.6144 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 128 | 1/4 | 1.1e-05 | 1.3e-06 | 8.1e-06 | 4.0e-06 | -3.7e-07 | +1.1e-04 | 0.5140 | 0.5140 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 128 | 1/4 | 6.6e-06 | 1.1e-06 | 6.2e-06 | 3.2e-06 | -5.9e-07 | +1.9e-04 | 0.5238 | 0.5238 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 256 | 1 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | +0.0e+00 | +0.0e+00 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 256 | 1 | 9.3e-07 | 7.9e-12 | 1.0e-06 | 5.9e-08 | +7.3e-12 | -3.6e-08 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 256 | 1 | 1.0e-08 | 8.0e-14 | 1.0e-08 | 6.3e-10 | +8.0e-14 | +4.0e-13 | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 0 | 256 | 1/4 | 7.9e-06 | 8.3e-07 | 8.3e-06 | 5.7e-06 | -1.4e-07 | +1.5e-04 | 0.5224 | 0.5224 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 1 | 256 | 1/4 | 1.8e-05 | 1.4e-06 | 2.2e-05 | 9.9e-06 | +6.4e-07 | -7.7e-04 | 0.4580 | 0.4580 | +0.0000 | 1.0000 | 98/98 |
| rad-dino | 2 | 256 | 1/4 | 9.8e-06 | 1.2e-06 | 1.0e-05 | 7.9e-06 | +3.7e-07 | -4.4e-04 | 0.5578 | 0.5578 | +0.0000 | 1.0000 | 98/98 |

### Timing (seconds per pair)

cuTensorNet: `timing_blocks.csv` of each task (wall seconds of the contraction loop / pairs; includes `renew_operand` in Python; mixed GPU types, see `timing.csv`; setup of path and autotune excluded). MPS: `qml_exact.kernels.mps_kernel`, `workers=8` processes on one CPU node, 500 x 500 train block plus the test block timed together, divided by the 124,750 + 500 x n_test pairs the GPU run needs (the MPS code computes the full square, 1.51x more pairs, shown in the next column). Features, PCA and SVC not timed.

| q | tasks | cuTensorNet ms/pair (mean; min-max over GPUs) | MPS ms/pair (8 procs, per pair needed) | MPS ms/pair (per pair computed) | speed-up (mean; min-max) |
|---|---|---|---|---|---|
| 16 | 12 | 3.28 (2.05-3.74) | 9.45e-04 | 6.24e-04 | 3.48e+03 (2.2e+03-4.1e+03) |
| 32 | 12 | 7.25 (5.68-7.50) | 9.87e-04 | 6.52e-04 | 7.38e+03 (5.8e+03-8.6e+03) |
| 64 | 12 | 14.32 (11.23-15.15) | 1.15e-03 | 7.58e-04 | 1.25e+04 (9.7e+03-1.4e+04) |
| 128 | 12 | 25.68 (21.79-31.39) | 1.53e-03 | 1.01e-03 | 1.68e+04 (1.4e+04-2.1e+04) |
| 256 | 12 | 55.50 (37.82-69.14) | 2.19e-03 | 1.44e-03 | 2.53e+04 (1.7e+04-3.1e+04) |

### Reference timing (the numbers used in the paper table)

The timings above come from the comparison job on a shared node and include the start-up of the 8 worker processes; they changed by up to 1.6x between runs (worst at small q). The reference timing is `timing_reference.csv`, made by `time_mps.py` on an exclusive node (`time_mps.sbatch`): same protocol, one warm-up and 3 timed repeats per task, median reported (node node2419).

| q | tasks | cuTensorNet ms/pair (median) | MPS ms/pair (median) | speed-up (median; min-max) |
|---|---|---|---|---|
| 16 | 12 | 3.70 | 4.00e-04 | 8.82e+03 (5.1e+03-9.5e+03) |
| 32 | 12 | 7.38 | 4.67e-04 | 1.59e+04 (1.2e+04-1.6e+04) |
| 64 | 12 | 14.92 | 5.69e-04 | 2.58e+04 (2.0e+04-2.8e+04) |
| 128 | 12 | 24.72 | 7.13e-04 | 3.41e+04 (3.0e+04-4.6e+04) |
| 256 | 12 | 60.29 | 1.08e-03 | 5.58e+04 (3.5e+04-6.6e+04) |

### Rounding note

* The GPU pipeline rounds each amplitude to 8 decimals (as `qve.core.get_kernel_matrix`), and so does `mps_kernel(round8=True)`; the maximum rounding disagreement is 5e-9 per entry (a pair can land on different sides of a rounding boundary), invisible at the levels above.
* The embeddings are float32 (parquet) and are scaled and PCA-projected in float32; the encoded angles then carry ~1e-4 absolute noise (1.0000001 appears as a feature maximum). Re-running the same deterministic pipeline with float64 embeddings moves the MPS kernel by the amounts in the second table above (median 3.2e-06, max 2.3e-05), the same size as the GPU-vs-MPS differences on identical-feature blocks (2.9e-05 max). So the residual differences on identical features are consistent with float32 feature rounding and BLAS/threading differences in the float32 SVD between nodes, not with contraction error (the MPS kernel is validated to 4e-15 against the statevector).
* The GPU-vs-MPS differences stay below 2.9e-05 at every q (largest at rad-dino q = 16, beta = 1: 2.8e-05; largest at q = 256: 1.8e-05), the size of the float32 embedding effect above, and they do not grow with q.

Generated 2026-11-02 17:24 by `make_readme.py`.
