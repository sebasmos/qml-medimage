#!/usr/bin/env python
"""
nza_recount.py -- results/2026-11_noise_v3_all_rows: independent recount of the headline numbers.
Written from scratch: it reads the part files with the csv module and imports nothing from nza_aggregate.py,
from the stored nz_aggregate.py or from qml_exact.  Per encoder and noise level it recomputes the change of
test F1 against the noiseless exact kernel in the device arm (4,096 shots, psd; per seed the mean over the 20
replicates), its Student t 90 percent interval, the exact sign-flip p, Holm over the two cells and the N1
label; the same for quantum minus tuned RBF (N2 label).  It compares them with contrasts.csv and summary.json.

  python nza_recount.py [--parts DIR] [--tables DIR]      exit 0 only if everything agrees
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import sys

from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ENCODERS = ['rad-dino', 'medsiglip-448']
NAME = {'rad-dino': 'RAD-DINO q 8', 'medsiglip-448': 'MedSigLIP q 8'}
MARGIN, ALPHA = 0.02, 0.05
TQ = float(student_t.ppf(0.95, 9))


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def signflip_two_sided(d):
    obs = abs(mean(d))
    hits = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(d)):
        if abs(sum(s * x for s, x in zip(signs, d)) / len(d)) >= obs - 1e-12:
            hits += 1
    return hits / 2 ** len(d)


def holm_adjust(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def stats(d):
    mu, half = mean(d), TQ * sd(d) / math.sqrt(len(d))
    return mu, mu - half, mu + half, signflip_two_sided(d)


def main(parts, tables):
    val = {}                       # (model, seed) -> {'ref': f1, 'rbf': f1, level: [replicate f1 of the device arm]}
    n_train, n_files = set(), 0
    for fn in sorted(glob.glob(os.path.join(parts, 'M_*.csv'))):
        n_files += 1
        with open(fn, newline='') as f:
            for r in csv.DictReader(f):
                d = val.setdefault((r['model'], int(r['seed'])), {})
                n_train.add(int(r['n_train']))
                if r['arm'] == 'q' and r['level'] == 'noiseless' and r['mode'] == 'exp':
                    d['ref'] = float(r['test_f1'])
                elif r['arm'] == 'rbf_cv':
                    d['rbf'] = float(r['test_f1'])
                elif r['arm'] == 'q' and r['mode'] == 'shots' and r['proj'] == 'psd' and r['level'] != 'noiseless':
                    d.setdefault(r['level'], []).append(float(r['test_f1']))
    levels = sorted({k for d in val.values() for k in d if k not in ('ref', 'rbf')})
    S = json.load(open(os.path.join(tables, 'summary.json')))
    with open(os.path.join(tables, 'contrasts.csv'), newline='') as f:
        con = [r for r in csv.DictReader(f) if r['metric'] == 'test_f1']
    bad, worst = [], 0.0

    def table_row(contrast, model, level, mode, proj):
        x = [r for r in con if r['contrast'] == contrast and r['model'] == model and r['level'] == level and r['mode'] == mode and r['proj'] == proj]
        assert len(x) == 1, (contrast, model, level, mode, proj, len(x))
        return x[0]

    def check(tag, row, mu, lo, hi, p, padj, label):
        nonlocal worst
        for col, v in (('delta_mean', mu), ('t90_low', lo), ('t90_high', hi), ('p_signflip', p), ('p_holm', padj)):
            dd = abs(float(row[col]) - v)
            worst = max(worst, dd)
            if dd > 5e-8:
                bad.append(f'{tag} {col}: table {row[col]} recount {v:.10f}')
        if row['reading'] != label:
            bad.append(f'{tag} reading: table {row["reading"]} recount {label}')

    print(f'recount from {n_files} part files; training rows per unit {min(n_train)} to {max(n_train)}; levels {levels}')
    if (min(n_train), max(n_train)) != (S['n_train_min'], S['n_train_max']):
        bad.append('training row counts differ from summary.json')
    for lv in levels:
        res = {}
        for m in ENCODERS:
            seeds = sorted(s for (mm, s) in val if mm == m)
            assert len(seeds) == 10 and all(len(val[(m, s)][lv]) == 20 for s in seeds), (m, lv)
            res[m] = (stats([mean(val[(m, s)][lv]) - val[(m, s)]['ref'] for s in seeds]),
                      stats([mean(val[(m, s)][lv]) - val[(m, s)]['rbf'] for s in seeds]))
        a1, a2 = holm_adjust([res[m][0][3] for m in ENCODERS]), holm_adjust([res[m][1][3] for m in ENCODERS])
        for i, m in enumerate(ENCODERS):
            mu, lo, hi, p = res[m][0]
            lab = ('degraded' if a1[i] < ALPHA and mu <= -MARGIN else 'improved' if a1[i] < ALPHA and mu >= MARGIN else
                   'unchanged within 0.02' if lo >= -MARGIN and hi <= MARGIN else 'not resolved')
            check(f'N1 {lv} {m}', table_row('q_minus_noiseless', m, lv, 'shots', 'psd'), mu, lo, hi, p, a1[i], lab)
            js = S[lv]['n1_cells'][NAME[m]]
            if abs(js['delta'] - mu) > 1e-9 or js['reading'] != lab:
                bad.append(f'summary.json N1 {lv} {m}')
            print(f'N1 {lv} {NAME[m]}: change of F1 against the noiseless kernel {mu:+.6f} [{lo:+.6f}, {hi:+.6f}], p {p:.4f}, Holm p {a1[i]:.4f}: {lab}')
            mu, lo, hi, p = res[m][1]
            lab = 'behind' if a2[i] < ALPHA and mu < 0 else 'ahead' if a2[i] < ALPHA and mu > 0 else 'no detectable difference'
            check(f'N2 {lv} {m}', table_row('q_minus_rbfcv', m, lv, 'shots', 'psd'), mu, lo, hi, p, a2[i], lab)
            print(f'N2 {lv} {NAME[m]}: quantum minus tuned RBF {mu:+.6f} [{lo:+.6f}, {hi:+.6f}], p {p:.4f}, Holm p {a2[i]:.4f}: {lab}')
    res0 = {}
    for m in ENCODERS:
        seeds = sorted(s for (mm, s) in val if mm == m)
        res0[m] = stats([val[(m, s)]['ref'] - val[(m, s)]['rbf'] for s in seeds])
    a0 = holm_adjust([res0[m][3] for m in ENCODERS])
    for i, m in enumerate(ENCODERS):
        mu, lo, hi, p = res0[m]
        lab = 'behind' if a0[i] < ALPHA and mu < 0 else 'ahead' if a0[i] < ALPHA and mu > 0 else 'no detectable difference'
        check(f'N2 noiseless {m}', table_row('q_minus_rbfcv', m, 'noiseless', 'exp', 'raw'), mu, lo, hi, p, a0[i], lab)
        print(f'N2 noiseless {NAME[m]}: quantum minus tuned RBF {mu:+.6f} [{lo:+.6f}, {hi:+.6f}], p {p:.4f}, Holm p {a0[i]:.4f}: {lab}')
    print(f'largest absolute difference to contrasts.csv: {worst:.3e}')
    if bad:
        print('DISAGREE:')
        for b in bad:
            print('  ', b)
        return 1
    print('RECOUNT AGREES with contrasts.csv and summary.json')
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/work/parts')
    ap.add_argument('--tables', default=HERE)
    a = ap.parse_args()
    sys.exit(main(a.parts, a.tables))
