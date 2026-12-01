#!/usr/bin/env python
"""
recount.py: results/2026-11_scale_v3_seeds10to19, independent recount (RUNBOOK.md, Outputs).

Written from scratch.  It imports nothing from aggregate.py or aggregate_ext.py and reads the part files
directly.  For the primary contrast (quantum kernel SVM with the bandwidth rule, C by inner CV, minus the
tuned RBF SVM) it recomputes, on test F1 and on test AUC, on both preprocessing arms, the verdict of every
cell for three sets of seeds:

  A  seeds 0 to 9     control: the stored counts on the primary arm, F1, must be 12, 4, 0, 17
  B  seeds 10 to 19
  C  seeds 0 to 19

Rule: paired differences by seed; two one-sided t tests at margin 0.03 (equivalence) and a two-sided
paired t test, each Holm-adjusted over the 11 q of an encoder; PARITY if the adjusted equivalence p is
below 0.05, otherwise QUANTUM LOWER or QUANTUM HIGHER if the adjusted two-sided p is below 0.05 (by
sign), otherwise NOT SHOWN.  The t tests are taken from scipy.stats.ttest_1samp, the Holm step is written
here.  The result is compared cell by cell with the paired_tests tables (the stored one for A).

  python recount.py [--stored-parts DIR] [--new-parts DIR] [--out recount.txt]

Reads per-seed aggregate rows only.  Exit code 0 if every verdict agrees and the control holds.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_scale_v3')
STORED_PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3/parts'
NEW_PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/parts'
RULE_BETA = '1/sqrt(q/16)'
MARGIN, ALPHA = 0.03, 0.05
ARMS = ['train_only', 'transductive']
ENCODERS = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
QS = ['20', '24', '28', '32', '48', '64', '96', '128', '256', '512', 'full']
CONTRAST = 'C2_primary_Qcv_rule_minus_RBFcv'
COLS = {'f1': ('qcv_test_f1', 'rbfcv_test_f1'), 'auc': ('qcv_test_auc', 'rbfcv_test_auc')}
SETS = [('A', 'seeds 0 to 9', range(0, 10)), ('B', 'seeds 10 to 19', range(10, 20)), ('C', 'seeds 0 to 19', range(0, 20))]
STORED_COUNTS_A = (12, 4, 0, 17)


def read_parts(folders):
    """(arm, encoder, q, seed) -> {metric: quantum minus classical} from the rows at the rule beta."""
    diff, n_files = {}, 0
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, '*.csv'))):
            n_files += 1
            with open(path, newline='') as fh:
                for row in csv.DictReader(fh):
                    if row['beta_name'] != RULE_BETA:
                        continue
                    key = (row['prep'], row['model'], row['q_label'], int(row['seed']))
                    if key in diff:
                        sys.exit(f'cell and seed found twice: {key}')
                    diff[key] = {m: float(row[a]) - float(row[b]) for m, (a, b) in COLS.items()}
    return diff, n_files


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adjusted, running = [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted


def tests(d):
    n = len(d)
    mean = sum(d) / n
    if max(d) == min(d):                       # no spread: the conventions of the stored rule
        return mean, mean, mean, (1.0 if mean == 0 else 0.0), (0.0 if abs(mean) < MARGIN else 1.0)
    two_sided = float(stats.ttest_1samp(d, 0.0).pvalue)
    above = float(stats.ttest_1samp(d, -MARGIN, alternative='greater').pvalue)
    below = float(stats.ttest_1samp(d, MARGIN, alternative='less').pvalue)
    lo, hi = stats.t.interval(0.90, n - 1, loc=mean, scale=stats.sem(d))
    return mean, float(lo), float(hi), two_sided, max(above, below)


def recount(diff, seeds, metric):
    """{(arm, encoder, q): (verdict, mean, lo90, hi90, n)} for one set of seeds and one metric."""
    out = {}
    for arm in ARMS:
        for enc in ENCODERS:
            rows = []
            for q in QS:
                d = [diff[(arm, enc, q, s)][metric] for s in seeds if (arm, enc, q, s) in diff]
                rows.append((q, len(d)) + tests(d))
            adj_two = holm([r[5] for r in rows])
            adj_eq = holm([r[6] for r in rows])
            for (q, n, mean, lo, hi, _, _), p2, pe in zip(rows, adj_two, adj_eq):
                if pe < ALPHA:
                    v = 'PARITY'
                elif p2 < ALPHA:
                    v = 'QUANTUM LOWER' if mean < 0 else 'QUANTUM HIGHER'
                else:
                    v = 'NOT SHOWN'
                out[(arm, enc, q)] = (v, mean, lo, hi, n)
    return out


def read_table(path, metric):
    """{(arm, encoder, q): (verdict, mean, lo90, hi90, n)} of the primary contrast from a paired_tests table."""
    out = {}
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            if row['contrast'] != CONTRAST or row['metric'] != metric:
                continue
            v = 'PARITY' if row['verdict'].startswith('PARITY') else row['verdict']
            out[(row['prep'], row['model'], row['q_label'])] = (v, float(row['mean_diff']), float(row['ci90_lo']),
                                                                 float(row['ci90_hi']), int(row['n_seeds']))
    return out


def counts(res, arm, enc=None):
    c = defaultdict(int)
    for (a, e, _), r in res.items():
        if a == arm and (enc is None or e == enc):
            c[r[0]] += 1
    return (c['PARITY'], c['QUANTUM LOWER'], c['QUANTUM HIGHER'], c['NOT SHOWN'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stored-parts', default=STORED_PARTS)
    ap.add_argument('--new-parts', default=NEW_PARTS)
    ap.add_argument('--tables', default=HERE, help='folder with paired_tests_s10to19.csv and paired_tests_s0to19.csv')
    ap.add_argument('--out', default=os.path.join(HERE, 'recount.txt'))
    a = ap.parse_args()
    diff, n_files = read_parts([a.stored_parts, a.new_parts])
    table = {'A': os.path.join(STORED, 'paired_tests.csv'), 'B': os.path.join(a.tables, 'paired_tests_s10to19.csv'),
             'C': os.path.join(a.tables, 'paired_tests_s0to19.csv')}
    L = ['Independent recount of the primary contrast (written by recount.py from the part files)', '',
         f'Part files read: {n_files}; cell-seed rows at the rule beta: {len(diff)} (264 files and 1,320 rows expected).',
         'Counts are tie / quantum lower / quantum higher / not settled.', '']
    ok = n_files == 264 and len(diff) == 1320
    total = mismatches = 0
    for key, label, seeds in SETS:
        for metric in ('f1', 'auc'):
            mine = recount(diff, list(seeds), metric)
            theirs = read_table(table[key], metric)
            bad, dmean, dci = [], 0.0, 0.0
            for cell, r in mine.items():
                t = theirs.get(cell)
                total += 1
                if t is None or t[0] != r[0] or t[4] != r[4]:
                    bad.append((cell, r[0], None if t is None else t[0]))
                    continue
                dmean = max(dmean, abs(t[1] - r[1]))
                dci = max(dci, abs(t[2] - r[2]), abs(t[3] - r[3]))
            mismatches += len(bad)
            n_seeds = sorted({r[4] for r in mine.values()})
            L.append(f'{key} ({label}), test {metric.upper() if metric == "auc" else "F1"}: {len(mine)} verdicts recomputed, seeds per cell {n_seeds}, '
                     f'{len(bad)} differ from {os.path.basename(table[key])}; largest difference of the mean {dmean:.1e}, of the 90 percent interval ends {dci:.1e}')
            for arm in ARMS:
                L.append(f'    {arm}: all 33 cells {counts(mine, arm)}; ' + '; '.join(f'{e} {counts(mine, arm, e)}' for e in ENCODERS))
            for cell, mv, tv in bad:
                L.append(f'    DIFF {cell}: recount {mv}, table {tv}')
            if key == 'A' and metric == 'f1':
                got = counts(mine, 'train_only')
                good = got == STORED_COUNTS_A
                ok = ok and good
                L.append(f'    control: stored counts of the primary arm are {STORED_COUNTS_A}, recount gives {got}: {"ok" if good else "DIFF"}')
            if dmean > 1e-9 or dci > 1e-9:
                ok = False
        L.append('')
    L.append(f'Result: {total} verdicts recomputed, {mismatches} differ from the tables; the controls (row counts, stored counts '
             f'of reading A, means and interval ends within 1e-9) {"hold" if ok else "do NOT all hold"}. '
             f'{"ALL AGREE" if ok and mismatches == 0 else "NOT ALL AGREE"}')
    ok = ok and mismatches == 0
    text = '\n'.join(L) + '\n'
    open(a.out, 'w').write(text)
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
