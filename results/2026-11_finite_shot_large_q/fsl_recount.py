#!/usr/bin/env python
"""
fsl_recount.py -- results/2026-11_finite_shot_large_q: independent recount of the headline numbers.
Written from scratch: it reads the part files with the csv module and imports nothing from fsl_aggregate.py,
from the stored fs_aggregate.py or from qml_exact.  It recomputes, per encoder and size, the mean over seeds
of (mean over the 20 replicates of the sampled F1) minus the exact F1, its Student t 90 percent interval, the
shot tolerance S_tol, and the counts of cells behind or ahead of the tuned RBF (exact sign-flip test, Holm
inside a level), and compares them with reading_R1_shot_tolerance.csv, reading_R2_parity.csv and summary.json.

  python fsl_recount.py [--parts DIR] [--tables DIR]      exit 0 only if everything agrees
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
SHOTS = [64, 256, 1024, 4096, 16384]
SIZES = ['96', '128', '256', '512', 'full']
ENCODERS = ['rad-dino', 'medsiglip-v2']
MARGIN = 0.02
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


def main(parts, tables):
    f1 = {}                                   # (model, size, seed) -> {'exact': x, 'rbf': x, S: [replicates]}
    n_files = 0
    for fn in sorted(glob.glob(os.path.join(parts, 'S_*.csv'))):
        n_files += 1
        with open(fn, newline='') as f:
            for r in csv.DictReader(f):
                key = (r['model'], r['q'], int(r['seed']))
                d = f1.setdefault(key, {})
                if r['arm'] == 'q_exact':
                    d['exact'] = float(r['test_f1'])
                elif r['arm'] == 'rbf_cv':
                    d['rbf'] = float(r['test_f1'])
                elif r['arm'] == 'q_shots_psd':
                    d.setdefault(int(r['shots']), []).append(float(r['test_f1']))
    cells = [(m, q) for m in ENCODERS for q in SIZES]
    rec, worst = {}, 0.0
    for (m, q) in cells:
        seeds = sorted(s for (mm, qq, s) in f1 if mm == m and qq == q)
        assert len(seeds) == 10, (m, q, seeds)
        for S in SHOTS:
            assert all(len(f1[(m, q, s)][S]) == 20 for s in seeds), (m, q, S)
            d = [mean(f1[(m, q, s)][S]) - f1[(m, q, s)]['exact'] for s in seeds]
            mu, half = mean(d), TQ * sd(d) / math.sqrt(len(d))
            rec[(m, q, S)] = (mu, mu - half, mu + half, (mu - half >= -MARGIN) and (mu + half <= MARGIN))
    stol = {}
    for (m, q) in cells:
        ok = [rec[(m, q, S)][3] for S in SHOTS]
        stol[(m, q)] = next((S for i, S in enumerate(SHOTS) if all(ok[i:])), None)
    quoted = {}
    for q in SIZES:
        v = [stol[(m, q)] for m in ENCODERS]
        quoted[q] = '>16384' if None in v else str(max(v))
    # ---- compare with reading_R1_shot_tolerance.csv
    bad = []
    with open(os.path.join(tables, 'reading_R1_shot_tolerance.csv'), newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['metric'] == 'test_f1' and r['mode'] == 'psd']
    assert len(rows) == len(cells), len(rows)
    for r in rows:
        m, q = r['model'], r['q']
        mine = '>16384' if stol[(m, q)] is None else str(stol[(m, q)])
        if r['S_tol'] != mine:
            bad.append(f'S_tol {m} {q}: table {r["S_tol"]} recount {mine}')
        for S in SHOTS:
            for col, k in ((f'delta_{S}', 0), (f't90_low_{S}', 1), (f't90_high_{S}', 2)):
                dd = abs(float(r[col]) - rec[(m, q, S)][k])
                worst = max(worst, dd)
                if dd > 5e-6:                  # the table is written with 6 significant digits
                    bad.append(f'{col} {m} {q}: table {r[col]} recount {rec[(m, q, S)][k]:.8f}')
            if (r[f'within_{S}'] == 'True') != rec[(m, q, S)][3]:
                bad.append(f'within_{S} {m} {q}')
    # ---- R2: cells behind or ahead of the tuned RBF per level
    counts = {}
    for lev in ['exact'] + SHOTS:
        p, sign = [], []
        for (m, q) in cells:
            seeds = sorted(s for (mm, qq, s) in f1 if mm == m and qq == q)
            d = [(f1[(m, q, s)]['exact'] if lev == 'exact' else mean(f1[(m, q, s)][lev])) - f1[(m, q, s)]['rbf'] for s in seeds]
            p.append(signflip_two_sided(d)); sign.append(mean(d))
        adj = holm_adjust(p)
        counts[lev] = (sum(1 for a, s in zip(adj, sign) if a < 0.05 and s < 0), sum(1 for a, s in zip(adj, sign) if a < 0.05 and s > 0))
    with open(os.path.join(tables, 'reading_R2_parity.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['metric'] != 'test_f1' or r['level'].startswith('raw_'):
                continue
            lev = 'exact' if r['level'] == 'exact' else int(r['level'].split('_')[1])
            if (int(r['behind_holm']), int(r['ahead_holm'])) != counts[lev]:
                bad.append(f'R2 {r["level"]}: table behind {r["behind_holm"]} ahead {r["ahead_holm"]} recount {counts[lev]}')
    # ---- summary.json
    S = json.load(open(os.path.join(tables, 'summary.json')))
    d4 = [rec[(m, q, 4096)] for (m, q) in cells]
    mine = {'delta_4096_min': min(x[0] for x in d4), 'delta_4096_max': max(x[0] for x in d4), 't90_4096_lowest': min(x[1] for x in d4),
            't90_4096_highest': max(x[2] for x in d4), 'n_cells_within_4096': sum(1 for x in d4 if x[3]),
            'n_cells_mean_within_4096': sum(1 for x in d4 if abs(x[0]) <= MARGIN), 'largest_abs_mean_4096': max(abs(x[0]) for x in d4),
            'n_cells_within_1024': sum(1 for (m, q) in cells if rec[(m, q, 1024)][3]),
            'delta_1024_min': min(rec[(m, q, 1024)][0] for (m, q) in cells), 'delta_1024_max': max(rec[(m, q, 1024)][0] for (m, q) in cells)}
    for k, v in mine.items():
        dd = abs(float(S[k]) - v)
        worst = max(worst, dd)
        if dd > 1e-9:
            bad.append(f'summary.json {k}: {S[k]} recount {v}')
    if S['quoted_S_tol'] != quoted:
        bad.append(f'quoted tolerance: summary {S["quoted_S_tol"]} recount {quoted}')
    print(f'recount from {n_files} part files, {len(cells)} cells, 10 seeds each')
    print('quoted shot tolerance per size (larger of the two encoders):', quoted)
    print('S_tol per encoder and size:', {f'{m} {q}': stol[(m, q)] for (m, q) in cells})
    print('cells with the 90 percent interval inside 0.02 at 4,096 shots:', mine['n_cells_within_4096'], 'of', len(cells),
          '; at 1,024 shots:', mine['n_cells_within_1024'])
    print(f'mean of sampled minus exact F1 at 4,096 shots: {mine["delta_4096_min"]:+.6f} to {mine["delta_4096_max"]:+.6f}; '
          f'intervals inside [{mine["t90_4096_lowest"]:+.6f}, {mine["t90_4096_highest"]:+.6f}]')
    print('cells (behind, ahead) of the tuned RBF per level:', counts)
    print(f'largest absolute difference to the tables: {worst:.3e}')
    if bad:
        print('DISAGREE:')
        for b in bad:
            print('  ', b)
        return 1
    print('RECOUNT AGREES with reading_R1_shot_tolerance.csv, reading_R2_parity.csv and summary.json')
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/parts')
    ap.add_argument('--tables', default=HERE)
    a = ap.parse_args()
    sys.exit(main(a.parts, a.tables))
