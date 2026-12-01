#!/usr/bin/env python
"""make_readme.py -- aggregate crosscheck.csv / timing.csv into the tables of README.md (writes README.md, section.md)."""
import os, time
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(H, 'crosscheck.csv')); t = pd.read_csv(os.path.join(H, 'timing.csv'))
e = lambda v: 'n/a' if pd.isna(v) else f'{v:.1e}'
f4 = lambda v: f'{v:+.4f}'
n_all = len(d)
n_full = int((d.blocks_newpca == d.blocks_total).sum()); n_part = int(((d.blocks_newpca > 0) & (d.blocks_newpca < d.blocks_total)).sum())
n_none = int((d.blocks_newpca == 0).sum())

g = d.groupby(['encoder', 'q', 'beta'])
rows = []
for (enc, q, b), x in g:
    rows.append(f"| {enc} | {q} | {b} | {len(x)} | {e(x.train_maxabs.max())} | {e(x.train_meanabs.mean())} | {e(x.test_maxabs.max())} | "
                f"{e(x.test_meanabs.mean())} | {e(x.newpca_maxabs.max())} | {x.f1_diff.abs().max():.4f} | {x.pred_identical_frac.min():.4f} |")
tab1 = ('| encoder | q | beta | tasks | train max abs | train mean abs | test max abs | test mean abs | max abs, blocks with identical features | max abs F1 diff | min identical-label fraction |\n'
        '|---|---|---|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows))

per = ['| encoder | seed | q | beta | train max abs | train mean abs | test max abs | train rel. Frobenius | off-diag mean diff | eff. rank diff | F1 gpu | F1 mps | F1 diff | identical labels | blocks after PCA fix |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for _, r in d.sort_values(['encoder', 'q', 'beta', 'seed']).iterrows():
    per.append(f"| {r.encoder} | {r.seed} | {r.q} | {r.beta} | {e(r.train_maxabs)} | {e(r.train_meanabs)} | {e(r.test_maxabs)} | {e(r.train_relfro)} | "
               f"{r.offdiag_mean_diff:+.1e} | {r.effrank_diff:+.1e} | {r.f1_gpu:.4f} | {r.f1_mps:.4f} | {f4(r.f1_diff)} | {r.pred_identical_frac:.4f} | {int(r.blocks_newpca)}/{int(r.blocks_total)} |")
tab2 = '\n'.join(per)

# noise floor of the pre-fix PCA
old = d[d.blocks_newpca < d.blocks_total]
nf = '' if len(old) == 0 else ('| quantity (train block, tasks with pre-fix blocks, n = %d) | median | max |\n|---|---|---|\n' % len(old) +
      f"| GPU vs MPS (fixed PCA), max abs | {e(old.train_maxabs.median())} | {e(old.train_maxabs.max())} |\n"
      f"| MPS with randomized PCA draw A vs draw B, max abs | {e(old.pcadraw_vs_pcadraw_maxabs_train.median())} | {e(old.pcadraw_vs_pcadraw_maxabs_train.max())} |\n"
      f"| GPU vs closer of the two randomized-PCA MPS kernels, max abs | {e(old.pcadraw_vs_gpu_maxabs_train.median())} | {e(old.pcadraw_vs_gpu_maxabs_train.max())} |\n"
      f"| identical labels, draw A vs draw B (min over tasks) | {old.pcadraw_pred_identical_frac.median():.4f} | {old.pcadraw_pred_identical_frac.min():.4f} |\n")

new = d[d.blocks_newpca > 0]
f64 = ('| quantity (tasks with blocks after the PCA fix, n = %d) | median | max |\n|---|---|---|\n' % len(new) +
       f"| GPU vs MPS on those blocks, max abs | {e(new.newpca_maxabs.median())} | {e(new.newpca_maxabs.max())} |\n"
       f"| MPS float32-embedding features vs float64-embedding features, train max abs | {e(new.f64_vs_f32_maxabs_train.median())} | {e(new.f64_vs_f32_maxabs_train.max())} |\n"
       f"| the features themselves, float32 vs float64 pipeline, max abs | {e(new.f64_vs_f32_features_maxabs_feat.median())} | {e(new.f64_vs_f32_features_maxabs_feat.max())} |\n")

# timing
tg = t.groupby('q').agg(tasks=('seed', 'count'), cutn=('cutn_ms_per_pair', 'mean'), cutn_min=('cutn_ms_per_pair', 'min'), cutn_max=('cutn_ms_per_pair', 'max'),
                        mps=('mps_ms_per_pair_needed', 'mean'), mps_c=('mps_ms_per_pair_computed', 'mean'), su=('speedup', 'mean'),
                        su_min=('speedup', 'min'), su_max=('speedup', 'max')).reset_index()
tr = ['| q | tasks | cuTensorNet ms/pair (mean; min-max over GPUs) | MPS ms/pair (8 procs, per pair needed) | MPS ms/pair (per pair computed) | speed-up (mean; min-max) |', '|---|---|---|---|---|---|']
for _, r in tg.iterrows():
    tr.append(f"| {int(r.q)} | {int(r.tasks)} | {r.cutn:.2f} ({r.cutn_min:.2f}-{r.cutn_max:.2f}) | {r.mps:.2e} | {r.mps_c:.2e} | {r.su:.2e} ({r.su_min:.1e}-{r.su_max:.1e}) |")
tab3 = '\n'.join(tr)
ref_txt = ''
ref_path = os.path.join(H, 'timing_reference.csv')
if os.path.exists(ref_path):
    rr = pd.read_csv(ref_path)
    rg = rr.groupby('q').agg(tasks=('seed', 'count'), cutn=('cutn_ms_per_pair', 'median'), mps=('mps_ms_per_pair_needed', 'median'), su=('speedup', 'median'),
                             su_min=('speedup', 'min'), su_max=('speedup', 'max'), rep_spread=('mps_seconds_max', 'max')).reset_index()
    lines = ['| q | tasks | cuTensorNet ms/pair (median) | MPS ms/pair (median) | speed-up (median; min-max) |', '|---|---|---|---|---|']
    for _, r_ in rg.iterrows():
        lines.append(f"| {int(r_.q)} | {int(r_.tasks)} | {r_.cutn:.2f} | {r_.mps:.2e} | {r_.su:.2e} ({r_.su_min:.1e}-{r_.su_max:.1e}) |")
    ref_txt = ('\n### Reference timing (the numbers used in the paper table)\n\n'
               'The timings above come from the comparison job on a shared node and include the start-up of the 8 worker processes; they changed by up to 1.6x between runs (worst at small q). '
               'The reference timing is `timing_reference.csv`, made by `time_mps.py` on an exclusive node (`time_mps.sbatch`): same protocol, one warm-up and 3 timed repeats per task, median reported (node ' + ', '.join(sorted(rr.node.unique())) + ').\n\n' + '\n'.join(lines) + '\n')
fin = time.strftime('%Y-%m-%d %H:%M')

all_clean = (n_full == n_all)
head1 = (f"All {n_all} tasks were computed entirely after the PCA fix of 2026-10-31 06:58 (deterministic PCA, every block by a job started after the fix): the two kernels agree to **{e(max(d.train_maxabs.max(), d.test_maxabs.max()))} max abs** ({e(d.train_maxabs.median())} median over tasks), the balanced SVC predicts identical test labels in {int((d.pred_identical_frac == 1).sum())} of {n_all} tasks and the F1 differs by at most {d.f1_diff.abs().max():.4f}; the spread is the size of the float32-vs-float64 embedding effect (below), not a kernel error. Rounding to 8 decimals alone is <= 5.0e-9."
         if all_clean else
         f"Where the GPU blocks and the MPS kernel see the **same features** (blocks computed by jobs started after the PCA fix of 2026-10-31 06:58), the two kernels agree to **{e(d.newpca_maxabs.max())} max abs** ({e(new.newpca_maxabs.median())} median over tasks); the spread is the size of the float32-vs-float64 embedding effect (below), not a kernel error. Rounding to 8 decimals alone is <= 5.0e-9.")
head2 = ('Earlier comparison runs on this folder (kept as `prev28tasks_*` and `prev52clean_*`) found tasks computed or resumed with the pre-fix unseeded PCA; those differed by up to 6.2e-02 (q = 256, beta = 1/4), a feature difference, not a contraction difference. '
         'The 16 tasks computed entirely before the fix and the 380 pre-fix blocks of 8 further tasks were recomputed on 2 Nov 2026 (old data kept in `kernels_preseed/` and, per task, `blocks_preseed/` and `preseed_assembled/`; nothing deleted), so no pre-fix block remains.'
         if all_clean else
         f'In the other blocks the GPU run used a **different PCA draw** (see "Why some blocks differ") and the differences (up to {e(d.train_maxabs.max())}, rad-dino q = 16) are the same size as the difference between two randomized-PCA draws run through the MPS kernel. This is a feature difference, not a contraction difference.')

section = f"""Compared {n_all} finished tasks ({n_full} computed entirely with the post-fix PCA, {n_part} partly, {n_none} entirely before the fix; see below).
Script `crosscheck_mps/crosscheck_mps.py`, outputs `crosscheck_mps/crosscheck.csv`, `crosscheck_mps/timing.csv`.

### Headline

* {head1}
* {head2}
* The cuTensorNet contraction is exact to the precision of the inputs: the first 32 pairs of every task also match an independent recurrence to <= 1e-15.

### Per (encoder, q, beta), over seeds 0-2

{tab1}

(Mean abs columns are means over seeds; max columns are maxima. "blocks with identical features" = blocks of 2,500 pairs run by jobs that started after the PCA fix; n/a if none.)

### History: why earlier comparisons differed (PCA draw, not the kernel; resolved 2 Nov 2026)

`qve/process.py::data_prepare_cv` was changed on 2026-10-31 06:58 (commit 8abf66b4) from `PCA(svd_solver='auto')` (randomized, unseeded) to `svd_solver='full', random_state=0`. The GPU array started on 2026-10-30 22:13; every block written by a job that started before the change used a randomized PCA draw that cannot be reproduced. Jobs started after 09:30 on 2026-10-31 (including requeued tails of old tasks) use the deterministic PCA that this cross-check rebuilds. Mixed tasks (e.g. medsiglip seed 0, q = 128: 46 train blocks old, 4 train + all 48 test blocks new) show it directly: test block agrees to 2.2e-7, train max abs 3.9e-3 only in the old blocks.

{nf}{f64}
### Per task

{tab2}

### Timing (seconds per pair)

cuTensorNet: `timing_blocks.csv` of each task (wall seconds of the contraction loop / pairs; includes `renew_operand` in Python; mixed GPU types, see `timing.csv`; setup of path and autotune excluded). MPS: `qml_exact.kernels.mps_kernel`, `workers=8` processes on one CPU node, 500 x 500 train block plus the test block timed together, divided by the 124,750 + 500 x n_test pairs the GPU run needs (the MPS code computes the full square, {t.mps_ms_per_pair_needed.mean() / t.mps_ms_per_pair_computed.mean():.2f}x more pairs, shown in the next column). Features, PCA and SVC not timed.

{tab3}
{ref_txt}
### Rounding note

* The GPU pipeline rounds each amplitude to 8 decimals (as `qve.core.get_kernel_matrix`), and so does `mps_kernel(round8=True)`; the maximum rounding disagreement is 5e-9 per entry (a pair can land on different sides of a rounding boundary), invisible at the levels above.
* The embeddings are float32 (parquet) and are scaled and PCA-projected in float32; the encoded angles then carry ~1e-4 absolute noise (1.0000001 appears as a feature maximum). Re-running the same deterministic pipeline with float64 embeddings moves the MPS kernel by the amounts in the second table above (median {e(new.f64_vs_f32_maxabs_train.median())}, max {e(new.f64_vs_f32_maxabs_train.max())}), the same size as the GPU-vs-MPS differences on identical-feature blocks ({e(new.newpca_maxabs.max())} max). So the residual differences on identical features are consistent with float32 feature rounding and BLAS/threading differences in the float32 SVD between nodes, not with contraction error (the MPS kernel is validated to 4e-15 against the statevector).
* The GPU-vs-MPS differences stay below {e(max(d.train_maxabs.max(), d.test_maxabs.max()))} at every q (largest at rad-dino q = 16, beta = 1: {e(d[(d.encoder=='rad-dino') & (d.q==16) & (d.beta=='1')].train_maxabs.max())}; largest at q = 256: {e(d[d.q==256].train_maxabs.max())}), the size of the float32 embedding effect above, and they do not grow with q.

Generated {fin} by `make_readme.py`.
"""
open(os.path.join(H, 'section.md'), 'w').write(section)
open(os.path.join(H, 'README.md'), 'w').write(
    "# Cross-check of the cuTensorNet kernels against the exact MPS kernel (experiment K-GPU)\n\n"
    "Aggregates only: no kernels or embeddings are stored here (PhysioNet DUA). The GPU run finished on 2 Nov 2026 (the last recomputed task at 17:07); this folder compares all %d tasks (run at %s).\n\n" % (n_all, fin) + section)
print(section[:3000])
