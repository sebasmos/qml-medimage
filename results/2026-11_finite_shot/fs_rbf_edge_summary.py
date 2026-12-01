#!/usr/bin/env python3
"""Grid position of the tuned RBF SVM in the finite-shot experiment (infrastructure amendment, 14 Nov 2026).

Reads the tracked aggregate file all_replicates.csv (arm rbf_cv) and writes rbf_edge_summary.csv: the number of
distinct tuned RBF fits, and how many of them chose a point on an edge of the grid (C in 0.01, 0.1, 1, 10, 100;
gamma in scale, 0.01, 0.1, 1). A distinct fit is one (encoder, q, seed): the RBF SVM does not depend on the
bandwidth of the quantum kernel or on the number of shots, so the rows of the two cells at 64 qubits and of all
shot counts repeat the same fit. The counts were stated in the README only; no result file is changed.

    /home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_finite_shot/fs_rbf_edge_summary.py

Standard library only. Reads no per-row data: all_replicates.csv holds one row per fit.
"""
import collections, csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
G_NUM = (0.01, 0.1, 1.0)            # numeric bandwidths; 'scale' is the data-dependent default and has no position

picks = collections.defaultdict(set)
with open(os.path.join(HERE, 'all_replicates.csv'), newline='') as f:
    for r in csv.DictReader(f):
        if r['arm'] == 'rbf_cv':
            picks[(r['model'], r['q'], r['seed'])].add(r['hyperparams'])
multi = sum(len(v) > 1 for v in picks.values())
assert multi == 0, f'{multi} (encoder, q, seed) units have more than one tuned RBF pick'


def parse(h):
    d = dict(x.split('=') for x in h.split(';'))
    return float(d['C']), d['gamma']


P = [parse(next(iter(v))) for v in picks.values()]
n = len(P)
is_g_lo = lambda g: g != 'scale' and float(g) == min(G_NUM)
is_g_hi = lambda g: g != 'scale' and float(g) == max(G_NUM)
rows = [
    ('distinct_fits', n, 'one tuned RBF fit per encoder, q and seed'),
    ('any_edge', sum(c in (min(C_GRID), max(C_GRID)) or is_g_lo(g) or is_g_hi(g) for c, g in P), 'C at 0.01 or 100, or gamma at 0.01 or 1'),
    ('C_upper_edge', sum(c == max(C_GRID) for c, g in P), 'C = 100'),
    ('C_lower_edge', sum(c == min(C_GRID) for c, g in P), 'C = 0.01'),
    ('gamma_lower_edge', sum(is_g_lo(g) for c, g in P), 'gamma = 0.01'),
    ('gamma_upper_edge', sum(is_g_hi(g) for c, g in P), 'gamma = 1'),
    ('gamma_scale', sum(g == 'scale' for c, g in P), 'gamma = scale (default bandwidth)'),
]
with open(os.path.join(HERE, 'rbf_edge_summary.csv'), 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['quantity', 'count', 'of', 'share', 'definition'])
    for k, c, d in rows:
        w.writerow([k, c, n, f'{c / n:.4f}', d])
for k, c, d in rows:
    print(f'{k:18s} {c:4d} of {n}')
