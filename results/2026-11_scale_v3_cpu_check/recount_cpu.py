#!/usr/bin/env python
"""
recount_cpu.py: results/2026-11_scale_v3_cpu_check, independent recount (RUNBOOK.md, Outputs).

Written from scratch.  It imports nothing from aggregate_cpu.py or from the stored aggregate.py and reads
the part files of each side directly (csv module).  For the primary contrast (quantum kernel SVM with
the bandwidth rule, C by inner CV, minus the tuned RBF SVM) it recomputes, per side, the verdict of every
cell on test F1 and test AUC, on both preprocessing arms, for seeds 0 to 9, 10 to 19 and 0 to 19; and per
pair of sides the number of verdicts that differ and the number of seed-level differences that are not
exactly equal.  The result is compared with paired_tests_<side>_<reading>.csv and cpu_summary.csv.

Rule: paired differences by seed; two one-sided t tests at margin 0.03 and a two-sided paired t test
(scipy.stats.ttest_1samp), each Holm-adjusted over the 11 q of an encoder (Holm step written here).

  python recount_cpu.py [--tables DIR] [--out recount_cpu.txt]
Reads per-seed aggregate rows only.  Exit code 0 if everything agrees.
"""
import argparse
import csv
import glob
import itertools
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = '/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid'
FOLDERS = {'haswell': [BASE + '/cpu/haswell/parts', BASE + '/parts/stored_format'], 'cooperlake': [BASE + '/cpu/cooperlake/parts'],
           'skylakex': [BASE + '/cpu/skylakex/parts']}
RULE_BETA = '1/sqrt(q/16)'
CONTRAST = 'C2_primary_Qcv_rule_minus_RBFcv'
MARGIN, ALPHA = 0.03, 0.05
ARMS = ['train_only', 'transductive']
ENCODERS = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
QS = ['20', '24', '28', '32', '48', '64', '96', '128', '256', '512', 'full']
SETS = [('A', range(0, 10)), ('B', range(10, 20)), ('C', range(0, 20))]
COLS = {'f1': ('qcv_test_f1', 'rbfcv_test_f1'), 'auc': ('qcv_test_auc', 'rbfcv_test_auc')}


def read_side(folders):
    diff, n = {}, 0
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, '*.csv'))):
            n += 1
            with open(path, newline='') as fh:
                for r in csv.DictReader(fh):
                    if r['beta_name'] != RULE_BETA:
                        continue
                    key = (r['prep'], r['model'], r['q_label'], int(r['seed']))
                    if key in diff:
                        sys.exit(f'cell and seed found twice: {key}')
                    diff[key] = {m: float(r[a]) - float(r[b]) for m, (a, b) in COLS.items()}
    return diff, n


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adjusted, running = [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted


def verdicts(diff, arm, metric, seeds):
    out = {}
    for e in ENCODERS:
        rows = []
        for q in QS:
            d = [diff[(arm, e, q, s)][metric] for s in seeds]
            m = sum(d) / len(d)
            if max(d) == min(d):
                p2, pe = (1.0 if m == 0 else 0.0), (0.0 if abs(m) < MARGIN else 1.0)
            else:
                p2 = float(stats.ttest_1samp(d, 0.0).pvalue)
                pe = max(float(stats.ttest_1samp(d, -MARGIN, alternative='greater').pvalue),
                         float(stats.ttest_1samp(d, MARGIN, alternative='less').pvalue))
            rows.append((q, m, p2, pe))
        a2, ae = holm([r[2] for r in rows]), holm([r[3] for r in rows])
        for (q, m, _, _), x2, xe in zip(rows, a2, ae):
            out[(e, q)] = ('PARITY' if xe < ALPHA else ('QUANTUM LOWER' if m < 0 else 'QUANTUM HIGHER') if x2 < ALPHA else 'NOT SHOWN', m)
    return out


def counts(v):
    c = [x[0] for x in v.values()]
    return (c.count('PARITY'), c.count('QUANTUM LOWER'), c.count('QUANTUM HIGHER'), c.count('NOT SHOWN'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', default=HERE)
    ap.add_argument('--out', default=os.path.join(HERE, 'recount_cpu.txt'))
    ap.add_argument('--dry-run-on-stored-parts', action='store_true',
                    help='test of the code only: both main sides are pointed at the stored part files; never used for a result')
    a = ap.parse_args()
    if a.dry_run_on_stored_parts:
        stored = ['/orcd/pool/005/sebasmos/qsc3_scale_v3/parts', '/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/parts']
        FOLDERS['haswell'] = FOLDERS['cooperlake'] = stored
    L = ['Independent recount of the CPU-type check (written by recount_cpu.py from the part files)', '',
         'Primary contrast; counts are tie / quantum lower / quantum higher / not settled.', '']
    data, sides = {}, []
    for side, folders in FOLDERS.items():
        d, n = read_side(folders)
        L.append(f'side {side}: {n} part files, {len(d)} cell-seed rows at the rule beta (264 and 1,320 for a complete side)')
        if n == 264 and len(d) == 1320:
            data[side] = d
            sides.append(side)
    ok = len(sides) >= 2
    total = differ = 0
    worst = 0.0
    V = {}
    L.append('')
    for side in sides:
        for key, seeds in SETS:
            ref = {}
            with open(os.path.join(a.tables, f'paired_tests_{side}_{key}.csv'), newline='') as fh:
                for r in csv.DictReader(fh):
                    if r['contrast'] == CONTRAST:
                        ref[(r['metric'], r['prep'], r['model'], r['q_label'])] = ('PARITY' if r['verdict'].startswith('PARITY') else r['verdict'], float(r['mean_diff']))
            for metric in ('f1', 'auc'):
                line = []
                for arm in ARMS:
                    v = verdicts(data[side], arm, metric, list(seeds))
                    V[(side, key, metric, arm)] = v
                    line.append(f'{arm} {counts(v)}')
                    for (e, q), (verdict, m) in v.items():
                        total += 1
                        r = ref.get((metric, arm, e, q))
                        if r is None or r[0] != verdict:
                            differ += 1
                            L.append(f'    DIFF {side} {key} {metric} {arm} {e} q={q}: recount {verdict}, table {None if r is None else r[0]}')
                        else:
                            worst = max(worst, abs(r[1] - m))
                L.append(f'{side}, {key}, test {"F1" if metric == "f1" else "AUC"}: ' + '; '.join(line))
    summ = {}
    with open(os.path.join(a.tables, 'cpu_summary.csv'), newline='') as fh:
        for r in csv.DictReader(fh):
            if r['contrast'] == CONTRAST:
                summ[(r['side_a'], r['side_b'], r['reading'], r['metric'], r['prep'])] = (int(r['verdicts_that_differ']), int(r['seed_values_moved']),
                                                                                          int(r['seed_values_moved_by_more_than_1e-9']), int(r['seed_values']))
    L += ['', 'Pairs of sides: verdicts that differ and seed-level differences that are not exactly equal (recount, then the table):']
    bad_pairs = n_pairs = 0
    for sa, sb in itertools.combinations(sides, 2):
        for key, seeds in SETS:
            for metric in ('f1', 'auc'):
                for arm in ARMS:
                    va, vb = V[(sa, key, metric, arm)], V[(sb, key, metric, arm)]
                    nd = sum(va[c][0] != vb[c][0] for c in va)
                    gaps = [abs(data[sa][(arm, e, q, s)][metric] - data[sb][(arm, e, q, s)][metric]) for e in ENCODERS for q in QS for s in seeds]
                    moved, clear = sum(g > 0 for g in gaps), sum(g > 1e-9 for g in gaps)
                    n_val = len(gaps)
                    ref = summ.get((sa, sb, key, metric, arm))
                    n_pairs += 1
                    good = ref == (nd, moved, clear, n_val)
                    bad_pairs += not good
                    L.append(f'  {sa} against {sb}, {key}, {metric}, {arm}: {nd} verdicts differ, {moved} of {n_val} seed values not exactly equal, {clear} by more than 1e-9; '
                             f'table {ref} {"ok" if good else "DIFF"}')
    ok = ok and differ == 0 and worst < 1e-9 and bad_pairs == 0
    L += ['', f'Result: {total} verdicts recomputed, {differ} differ from the tables (largest difference of a mean {worst:.1e}); {n_pairs} pair summaries compared, '
          f'{bad_pairs} differ. {"ALL AGREE" if ok else "NOT ALL AGREE"}']
    text = '\n'.join(L) + '\n'
    open(a.out, 'w').write(text)
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
