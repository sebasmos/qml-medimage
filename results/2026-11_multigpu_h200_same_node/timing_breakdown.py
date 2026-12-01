#!/usr/bin/env python3
"""Stage breakdown of a same-node multi-GPU series (descriptive; no decision rule is attached to it).

    python timing_breakdown.py --root out --label h200 --logs 'logs/QMG_h200x4_*.log'
    python timing_breakdown.py --root out --label l40s --logs 'logs/QE8_l40sx4_*.log'

Reads <root>/<node>/results.jsonl of the series that the aggregator reads for the verdict (the earliest complete
node) and the worker log, and writes timing_breakdown.csv and timing_breakdown.md. Nothing else is written.

What the records hold: for every run the largest value over the MPI ranks of each timed phase of bench_mpi.py
(exp: circuit expression; operand: operands of every pair; path: contraction path and autotune; contract:
contraction of every pair; gather: MPI gather) and of the total between the first and the last barrier.
What they do not hold: the time of each rank, the start-up of the processes and libraries, the assembly and the
writing of the kernel matrix. The last three are bounded from the worker log: the wall time of a run is the
difference between its start line and the next start line (resolution 1 s), and the part outside the timed
region is that wall time minus the total.

For g GPUs the speed-up of a phase is the median of the three 1-GPU values over the median of the three g-GPU
values. speedup_low and speedup_high are the smallest and the largest ratio that any pairing of one 1-GPU repeat
with one g-GPU repeat gives (smallest 1-GPU value over largest g-GPU value, and the reverse): the range that the
timing noise of three repeats allows. Synthetic data only. Only the standard library.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--root', default='out')
ap.add_argument('--label', required=True)
ap.add_argument('--logs', required=True, help='glob of the worker logs of the production job')
ap.add_argument('--configs', default='64:400,128:200')
ap.add_argument('--reps', type=int, default=3)
a = ap.parse_args()
CONFIGS = [tuple(int(x) for x in c.split(':')) for c in a.configs.split(',')]
GS = (1, 2, 4)
NEED = len(CONFIGS) * len(GS) * a.reps
PHASES = ['total', 'operand', 'contract', 'path', 'exp', 'gather']

# ---- the series read for the verdict: earliest node with all runs (as in the aggregator)
series = []
for d in sorted(x for x in glob.glob(os.path.join(a.root, '*')) if os.path.isdir(x)):
    recs = {}
    f = os.path.join(d, 'results.jsonl')
    if os.path.isfile(f):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                recs[r['tag']] = r
    n = sum(1 for r in recs.values() if (r['q'], r['n']) in CONFIGS and r['ranks'] in GS)
    comp = os.path.join(d, 'COMPLETE')
    series.append((os.path.getmtime(comp) if os.path.isfile(comp) else float('inf'), os.path.basename(d), recs, n))
full = sorted(s for s in series if s[3] >= NEED)
if not full:
    raise SystemExit('no complete same-node series under %s/: nothing written' % a.root)
_, NODE, RECS, _ = full[0]

# ---- wall time of every run from the worker log (start line to the next start line or to the closing line)
MARK = re.compile(r'^== (\S+) on (\S+) GPUs \S+ attempt (\d+) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)$')
END = re.compile(r'^finished (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)$')
ts = lambda s: datetime.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')
wall, attempts = {}, {}
for lf in sorted(glob.glob(a.logs)):
    prev = None
    for line in open(lf, errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('job '):
            prev = None                                   # a restart after a preemption: the open run has no end
            continue
        m, e = MARK.match(line), END.match(line)
        if m or e:
            t = ts(m.group(4) if m else e.group(1))
            if prev is not None:
                wall[prev[0]] = (t - prev[1]).total_seconds()
            prev = None
            if m and m.group(2) == NODE:
                attempts[m.group(1)] = attempts.get(m.group(1), 0) + 1
                prev = (m.group(1), t)
wall = {k: v for k, v in wall.items() if attempts.get(k) == 1 and k in RECS}


def runs(q, n, g):
    return sorted([r for r in RECS.values() if (r['q'], r['n'], r['ranks']) == (q, n, g)], key=lambda r: r['tag'])


def values(rs, phase):
    if phase == 'operand_plus_contract':
        return [r['operand_s'] + r['contract_s'] for r in rs]
    if phase == 'run_wall_from_log':
        return [wall[r['tag']] for r in rs if r['tag'] in wall]
    if phase == 'outside_timed_region':
        return [wall[r['tag']] - r['total_s'] for r in rs if r['tag'] in wall]
    return [r[phase + '_s'] for r in rs]


rows, md = [], []
md += ['# Stage breakdown of the same-node series on %s, node %s' % (a.label.upper(), NODE), '',
       'Descriptive. Written by `timing_breakdown.py` from `%s/%s/results.jsonl` and the worker log; the docstring of the script says what each column is. The decision rule of the series reads the row `total` only.' % (a.root, NODE), '']
notes = []
for (q, n) in CONFIGS:
    base = {}
    md += ['## q = %d, N = %d' % (q, n), '',
           '| GPUs | phase | runs | median s | smallest s | largest s | share of the median total | ms per pair | speed-up | range over pairings of repeats | efficiency |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for g in GS:
        rs = runs(q, n, g)
        ppr = max(max(r['per_rank_pairs']) for r in rs)
        medtot = statistics.median(values(rs, 'total'))
        for ph in PHASES + ['operand_plus_contract', 'run_wall_from_log', 'outside_timed_region']:
            v = values(rs, ph)
            if not v:
                continue
            med, lo, hi = statistics.median(v), min(v), max(v)
            if g == 1:
                base[ph] = (med, lo, hi)
            b = base.get(ph)
            # no ratio for the phases of a few milliseconds (exp, gather) and for the part outside the timed region
            ratio = ph not in ('outside_timed_region', 'exp', 'gather') and b is not None and med > 0 and lo > 0
            sp = b[0] / med if ratio else None
            slo = b[1] / hi if ratio else None
            shi = b[2] / lo if ratio else None
            perpair = 1000.0 * med / ppr if ph in ('operand', 'contract', 'operand_plus_contract') else None
            fmt = lambda x, k='%.3f': '' if x is None else k % x
            rows.append(dict(gpu_type=a.label, node=NODE, q=q, n=n, gpus=g, phase=ph, n_runs=len(v), median_s='%.3f' % med, min_s='%.3f' % lo, max_s='%.3f' % hi,
                             share_of_median_total='%.4f' % (med / medtot) if ph in PHASES + ['operand_plus_contract'] else '',
                             pairs_per_rank=ppr, ms_per_pair=fmt(perpair), speedup_median=fmt(sp), speedup_low=fmt(slo), speedup_high=fmt(shi),
                             efficiency=fmt(None if sp is None else sp / g), repeat_spread_max_over_min=fmt(hi / lo if lo > 0 else None)))
            md.append('| %d | %s | %d | %.3f | %.3f | %.3f | %s | %s | %s | %s | %s |' % (
                g, ph, len(v), med, lo, hi, rows[-1]['share_of_median_total'] or '-', fmt(perpair) or '-', fmt(sp, '%.2f') or '-',
                ('%.2f to %.2f' % (slo, shi)) if ratio else '-', fmt(None if sp is None else sp / g) or '-'))
            if ph == 'total' and g > 1:
                inside = slo <= g <= shi
                notes.append('q = %d, %d GPUs: speed-up of the total %.3f, that is %+.1f percent against %d; the three %d-GPU totals differ by %.1f percent and the three 1-GPU totals by %.1f percent (largest over smallest); pairings of single repeats give %.2f to %.2f, a range that %s %d.'
                             % (q, g, sp, 100 * (sp / g - 1), g, g, 100 * (hi / lo - 1), 100 * (b[2] / b[1] - 1), slo, shi, 'contains' if inside else 'does not contain', g))
    md.append('')
md += ['## Speed-up of the total against the number of GPUs, beside the timing noise', ''] + ['- ' + s for s in notes] + ['']
md += ['Runs with a wall time from the log: %d of %d (a run that was retried or cut by a preemption has none).' % (len(wall), len(RECS)), '']
text = '\n'.join(md)
assert chr(8212) not in text
open('timing_breakdown.md', 'w').write(text)
with open('timing_breakdown.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print(text)
