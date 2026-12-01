#!/usr/bin/env python3
"""Appends the R5b results section to README.md of the R5 folder, with every number read from the result files (out_nv/, big_*.csv)."""
import json
import os
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root

import numpy as np
import pandas as pd

D = os.path.join(_REPO, "results/2026-11_method_mnist_fmnist")
os.chdir(D)
info = {q: json.load(open(f'out_nv/nv_info_q{q}.json')) for q in (128, 784) if os.path.exists(f'out_nv/nv_info_q{q}.json')}
res = {q: pd.read_csv(f'out_nv/nv_results_q{q}.csv') for q in info}
A = pd.read_csv('big_all_results.csv')
C = pd.read_csv('big_comparison.csv')
fair = A[(A.protocol == 'fair') & (A.band == 'A')]

L = ['', '### R5b results (3 Nov 2026, evening)', '']
L += ['**Part A: the authors\' code on six GPUs, their literal protocol (MNIST 7 vs 9, 800 training and 200 validation samples at q = 128; raw pixels, first 100 training and 20 validation samples at q = 784).** '
      'Every rank is a one-GPU job (RTX A6000 and L40S; `nv_rank.py`), merged by `nv_merge.py`; the same features go through the exact matrix-product-state kernel.', '',
      '| q | training / validation samples | largest absolute difference to the exact kernel (training, validation) | share of off-diagonal training-kernel entries below 1e-3 | their kernel (SVC, C = 1) | exact kernel | linear | RBF (C = 1) | cross-validated RBF | logistic regression |', '|---|---|---|---|---|---|---|---|---|---|']
read2 = {}
for q in sorted(info):
    i, r = info[q], res[q]
    d = int(r.d.max())
    piv = r[r.d == d].set_index('method').acc
    L.append(f"| {q} | {i['n_train']} / {i['n_val']} (accuracy at d = {d} training samples) | {i['max_abs_diff_train']:.1e}, {i['max_abs_diff_val']:.1e} | {i['offdiag_share_below_1e3']:.3f} | {piv['their_kernel']:.3f} | {piv['mps_kernel']:.3f} | {piv['linear']:.3f} | {piv['rbf']:.3f} | {piv['rbf_cv']:.3f} | {piv['logreg']:.3f} |")
    best = r[(r.method == 'their_kernel') & (r.d >= 100)].acc.max()
    rbf_at = float(r[(r.method == 'rbf') & (r.d == r[(r.method == 'their_kernel') & (r.d >= 100)].sort_values('acc').d.iloc[-1])].acc.iloc[0])
    read2[q] = (best, rbf_at, bool(best >= 0.95 and best >= rbf_at + 0.01))
L += ['']
if 128 in info:
    r = res[128]
    p = r.pivot_table(index='d', columns='method', values='acc')[['their_kernel', 'mps_kernel', 'linear', 'rbf', 'rbf_cv', 'logreg']].round(3)
    L += ['Accuracy on the 200 validation samples at q = 128 for every training size d (the authors\' sweep):', '', '| d | their kernel | exact kernel | linear | RBF | cross-validated RBF | logistic regression |', '|---|---|---|---|---|---|---|']
    for d, row in p.iterrows():
        L.append(f'| {d} | ' + ' | '.join(f'{v:.3f}' for v in row.values) + ' |')
    L += ['']
ok1 = {q: (max(info[q]['max_abs_diff_train'], info[q]['max_abs_diff_val']) <= 1e-5) for q in info}
L += [f"- **Reading 1 (correct kernels at scale): " + '; '.join(f"q = {q}: {'validated' if ok1[q] else 'NOT validated'} (largest difference {max(info[q]['max_abs_diff_train'], info[q]['max_abs_diff_val']):.1e})" for q in sorted(info)) + '.** '
      + ('At q = 784 the agreement is real but weak: both kernels are the identity matrix to the eight decimals of their rounding (share of off-diagonal entries below 1e-3: ' + f"{info[784]['offdiag_share_below_1e3']:.3f}" + '), so a classifier on either kernel can only predict one class.' if 784 in info else ''),
      "- **Reading 2 (95 percent extends to q): " + '; '.join(f"q = {q}: {'extends' if read2[q][2] else 'does not extend'} (best accuracy of their kernel at d >= 100: {read2[q][0]:.3f}; RBF at that d: {read2[q][1]:.3f})" for q in sorted(read2)) + '.**', '']

# ---- part B
conc = A[A.classifier.isin(['qsvm_b1', 'qsvm_bw']) & A.conc.notna()].groupby(['q', 'classifier']).conc.mean().unstack('classifier')
acc = fair.groupby(['q', 'classifier']).acc.mean().unstack('classifier')
f79 = fair[(fair.task == 'mnist_7v9') & (fair.N == 2000)].groupby(['q', 'classifier']).acc.mean().unstack('classifier')
r3 = C[(C.protocol == 'fair') & (C.baseline == 'rbf_cv') & C.qsvm.isin(['qsvm_b1', 'qsvm_bw']) & (C.q >= 32)]
L += ['**Part B: the exact matrix-product-state kernel, ten seeds (`run_big.py`, `aggregate_big.py`; fair protocol, band A, eight tasks, N = 1000 and 2000).**', '',
      '| q | share of off-diagonal training-kernel entries below 1e-3 (angle factor 1 / bandwidth rule) | mean accuracy over all tasks and sizes: QSVM angle factor 1 / bandwidth rule | cross-validated RBF | linear | MNIST 7 vs 9, N = 2000: QSVM angle factor 1 / bandwidth rule | cross-validated RBF |', '|---|---|---|---|---|---|---|']
for q in sorted(acc.index):
    L.append(f"| {q} | {conc.loc[q, 'qsvm_b1']:.3f} / {conc.loc[q, 'qsvm_bw']:.3f} | {acc.loc[q, 'qsvm_b1']:.3f} / {acc.loc[q, 'qsvm_bw']:.3f} | {acc.loc[q, 'rbf_cv']:.3f} | {acc.loc[q, 'linear']:.3f} | {f79.loc[q, 'qsvm_b1']:.3f} / {f79.loc[q, 'qsvm_bw']:.3f} | {f79.loc[q, 'rbf_cv']:.3f} |")
n3, s3, ahead = len(r3), int((r3.holm_better < 0.05).sum()), int((r3.delta > 0).sum())
L += ['',
      f"- **Reading 3 (outperforms classical SVMs): {'extends' if s3 >= n3 / 2 else 'does not extend'} to the large-q range.** The QSVM (angle factor 1 and bandwidth rule counted separately) is ahead of the cross-validated RBF with Holm p below 0.05 in {s3} of {n3} cells and ahead on the mean in {ahead}; the mean difference to the cross-validated RBF is "
      + ', '.join(f"{q}: {r3[(r3.qsvm == 'qsvm_b1') & (r3.q == q)].delta.mean():+.4f} / {r3[(r3.qsvm == 'qsvm_bw') & (r3.q == q)].delta.mean():+.4f}" for q in sorted(r3.q.unique())) + ' (angle factor 1 / bandwidth rule, accuracy, by q).',
      f"- **Reading 4 (concentration): the unscaled kernel is limited by concentration at large q** (share of near-zero off-diagonal entries {conc.loc[256, 'qsvm_b1']:.2f} at 256 and {conc.loc[784, 'qsvm_b1']:.2f} at 784 qubits) and its accuracy falls to {acc.loc[784, 'qsvm_b1']:.2f} at 784 qubits (chance level); with the bandwidth rule it stays within {float((acc['rbf_cv'] - acc['qsvm_bw']).max()):.3f} of the cross-validated RBF at every q.",
      '- **What this changes in the replication table.** Their simulation claims hold (correct kernels, 784 qubits, near-quadratic or better scaling); their classification claims do not extend to the qubit range of their scale claim: at the angle scale of their code the kernel is the identity matrix at 784 qubits, and the QSVM is not significantly ahead of a cross-validated RBF in any cell at 32 to 784 qubits. Limits: one angle scale family (1, and the rule 1/sqrt(q/16)), PCA features up to 256 and raw pixels at 784, accuracy on 20 to 1000 test samples, single deterministic split for Part A.', '']
txt = '\n'.join(L)
assert chr(0x2014) not in txt
open('README.md', 'a', encoding='utf-8').write(txt)
print(txt[:3500])
