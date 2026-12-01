#!/usr/bin/env python3
"""Two small summaries of this folder that the paper tables read (added 12 Nov 2026, infrastructure:
no result file of the folder is changed, the two outputs are new files).

  r5b_by_q.csv   one row per number of qubits, from big_all_results.csv and big_comparison.csv
  r5b_partA.csv  one row per replay of the reference kernel code, from out_nv/

Definitions (each column was first computed by hand on 3 Nov 2026; this script states them):
  conc_b1, conc_bw      mean share of near-zero off-diagonal kernel entries of the quantum kernel at
                        beta = 1 and with the bandwidth rule, over every stored fit with that q
                        (both protocols, both bands, both training sizes, all tasks and seeds)
  acc_b1, acc_bw,
  acc_rbf_cv, acc_linear  mean test accuracy, protocol fair, band A, over tasks, sizes and seeds
  acc79_b1, acc79_bw,
  acc79_rbf_cv          the same for the task mnist_7v9 with 2,000 training images
  cells, ahead,
  sig_ahead             contrasts of big_comparison.csv with protocol fair, metric acc, quantum model
                        qsvm_b1 or qsvm_bw, baseline rbf_cv: number of contrasts, number with a
                        positive mean difference, number with a Holm-adjusted one-sided p below 0.05
  r5b_partA.csv         the row of the largest d in out_nv/nv_results_q<q>.csv, with the kernel
                        agreement and the share of near-zero entries from out_nv/nv_info_q<q>.json

Means are computed in exact decimal arithmetic and rounded to four decimals with halves rounded up.
Usage: python r5b_summaries.py [--out DIR]      (standard library only; DIR defaults to this folder)
"""
import argparse, csv, json, os
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=HERE)
a = ap.parse_args()


def rd(name):
    with open(os.path.join(HERE, name), newline='') as f:
        return list(csv.DictReader(f))


def mean(xs):
    xs = [Decimal(str(x)) for x in xs]          # exact decimal arithmetic on the stored values
    return sum(xs) / len(xs)


def r4(x):
    """Four decimals, halves rounded up (as in the hand computation), without trailing zeros."""
    s = format(Decimal(str(x)).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP), 'f').rstrip('0')
    return s + '0' if s.endswith('.') else s


A, C = rd('big_all_results.csv'), rd('big_comparison.csv')
rows = []
for q in sorted({int(r['q']) for r in A}):
    S = [r for r in A if int(r['q']) == q]
    F = [r for r in S if r['protocol'] == 'fair' and r['band'] == 'A']
    F79 = [r for r in F if r['task'] == 'mnist_7v9' and r['N'] == '2000']
    K = [r for r in C if int(r['q']) == q and r['protocol'] == 'fair' and r['metric'] == 'acc'
         and r['qsvm'] in ('qsvm_b1', 'qsvm_bw') and r['baseline'] == 'rbf_cv']
    o = {'q': q}
    o['conc_b1'] = r4(mean(r['conc'] for r in S if r['classifier'] == 'qsvm_b1' and r['conc'] != ''))
    o['conc_bw'] = r4(mean(r['conc'] for r in S if r['classifier'] == 'qsvm_bw' and r['conc'] != ''))
    for col, c in (('acc_b1', 'qsvm_b1'), ('acc_bw', 'qsvm_bw'), ('acc_rbf_cv', 'rbf_cv'), ('acc_linear', 'linear')):
        o[col] = r4(mean(r['acc'] for r in F if r['classifier'] == c))
    for col, c in (('acc79_b1', 'qsvm_b1'), ('acc79_bw', 'qsvm_bw'), ('acc79_rbf_cv', 'rbf_cv')):
        o[col] = r4(mean(r['acc'] for r in F79 if r['classifier'] == c))
    o['cells'] = len(K)
    o['ahead'] = sum(float(r['delta']) > 0 for r in K)
    o['sig_ahead'] = sum(float(r['holm_better']) < 0.05 for r in K)
    rows.append(o)
with open(os.path.join(a.out, 'r5b_by_q.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)

rows = []
for q in (128, 784):
    info = json.load(open(os.path.join(HERE, 'out_nv', f'nv_info_q{q}.json')))
    R = rd(os.path.join('out_nv', f'nv_results_q{q}.csv'))
    d = max(int(r['d']) for r in R)
    acc = {r['method']: float(r['acc']) for r in R if int(r['d']) == d}
    rows.append({'q': q, 'n_train': info['n_train'], 'n_val': info['n_val'], 'd': d,
                 'max_abs_diff': repr(max(info['max_abs_diff_train'], info['max_abs_diff_val']) + 0.0),
                 'share_near_zero': r4(info['offdiag_share_below_1e3']),
                 'acc_their': repr(acc['their_kernel']), 'acc_exact': repr(acc['mps_kernel']), 'acc_linear': repr(acc['linear']),
                 'acc_rbf': repr(acc['rbf']), 'acc_rbf_cv': repr(acc['rbf_cv']), 'acc_logreg': repr(acc['logreg'])})
with open(os.path.join(a.out, 'r5b_partA.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print('written', os.path.join(a.out, 'r5b_by_q.csv'), os.path.join(a.out, 'r5b_partA.csv'))
