#!/usr/bin/env python3
"""Same-node multi-GPU series on L40S (aggregate_x14.py of 2026-11_multigpu_h200_same_node with the label changed): aggregates <root>/<node>/results.jsonl and applies the reading fixed in RUNBOOK.md.

    python aggregate_l40s.py --root out --label l40s                      # production: summary.md, summary.csv, runs.csv
    python aggregate_l40s.py --root smoke --label smoke --configs 8:12    # smoke test: smoke_summary.md, smoke_summary.csv, smoke_runs.csv

Logic of aggregate_r7h.py (2026-11_method_mpi_scaling), plus: one series per node, the verdict is read from the node
whose 18 runs are complete (the earliest COMPLETE file if there are several); a node with fewer runs is listed as incomplete.
Synthetic data only. Only numpy and the standard library.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--root', default='out')
ap.add_argument('--label', default='l40s')
ap.add_argument('--configs', default='64:400,128:200', help='q:n pairs')
ap.add_argument('--reps', type=int, default=3)
a = ap.parse_args()
CONFIGS = [tuple(int(x) for x in c.split(':')) for c in a.configs.split(',')]
GS = (1, 2, 4)
PRE = '' if a.root == 'out' else a.root + '_'
NEED = len(CONFIGS) * len(GS) * a.reps


def load(node_dir):
    recs = {}
    f = os.path.join(node_dir, 'results.jsonl')
    if os.path.isfile(f):
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line)
                recs[r['tag']] = r                      # the last record of a tag wins
    return recs


def sel(recs, q, n, g):
    return sorted([r for r in recs.values() if (r['q'], r['n'], r['ranks']) == (q, n, g)], key=lambda r: r['tag'])


def kdiff(node_dir, tag1, tag):
    fa, fb = os.path.join(node_dir, 'K_%s.npy' % tag1), os.path.join(node_dir, 'K_%s.npy' % tag)
    if os.path.isfile(fa) and os.path.isfile(fb):
        return '%.1e' % float(np.abs(np.load(fa) - np.load(fb)).max())
    return 'n/a'


nodes = sorted(d for d in glob.glob(os.path.join(a.root, '*')) if os.path.isdir(d))
series = []
for d in nodes:
    recs = load(d)
    wanted = [r for (q, n) in CONFIGS for g in GS for r in sel(recs, q, n, g)]
    comp = os.path.join(d, 'COMPLETE')
    series.append(dict(dir=d, node=os.path.basename(d), recs=recs, n=len(wanted),
                       complete=len(wanted) >= NEED, t=os.path.getmtime(comp) if os.path.isfile(comp) else float('inf')))
full = sorted([s for s in series if s['complete']], key=lambda s: (s['t'], s['node']))
primary = full[0] if full else None

run_rows, sum_rows, md = [], [], []
md += ['# Same-node multi-GPU series on %s (their MPI scheme, synthetic data)' % a.label.upper(), '']
if not series:
    md += ['No record exists under `%s/`. The series was not run.' % a.root, '']
for s in series:
    role = 'series read for the verdict' if s is primary else ('complete, not read for the verdict (a later series)' if s['complete'] else 'incomplete (%d of %d runs), not read for the verdict' % (s['n'], NEED))
    md += ['## Node %s: %s' % (s['node'], role), '',
           '| q | N | GPUs | rep | node (GPU) | total s | contraction s | speed-up vs same-node 1-GPU median | efficiency | largest difference to the 1-GPU kernel | note |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    lines = []
    for (q, n) in CONFIGS:
        one = sel(s['recs'], q, n, 1)
        med1 = float(np.median([r['total_s'] for r in one])) if one else float('nan')
        spread = (max(r['total_s'] for r in one) / min(r['total_s'] for r in one)) if one else float('nan')
        tag1 = one[0]['tag'] if one else None
        meds = {}
        for g in GS:
            rs = sel(s['recs'], q, n, g)
            if rs:
                meds[g] = float(np.median([r['total_s'] for r in rs]))
            for r in rs:
                sp = med1 / r['total_s']
                ef = sp / g
                note = 'efficiency above 1.05, unexplained by the scheme' if (ef > 1.05 and g > 1) else ('efficiency above 1' if (ef > 1.0005 and g > 1) else '')
                rep = r['tag'].rsplit('rep', 1)[1]
                kd = kdiff(s['dir'], tag1, r['tag']) if (tag1 and r['tag'] != tag1) else '-'
                md.append('| %d | %d | %d | %s | %s (%s) | %.1f | %.1f | %.2f | %.3f | %s | %s |' % (q, n, g, rep, r['host'], r['gpu'], r['total_s'], r['contract_s'], sp, ef, kd, note))
                run_rows.append(dict(gpu_type=a.label, node=r['host'], gpu_name=r['gpu'], q=q, n=n, pairs=r['pairs'], gpus=g, rep=rep, total_s=r['total_s'],
                                     contract_s=r['contract_s'], operand_s=r['operand_s'], speedup_vs_same_node_1gpu_median='%.4f' % sp, efficiency='%.4f' % ef,
                                     kernel_max_abs_diff_to_1gpu=kd, offdiag_share_ge_1e3=r.get('offdiag_share_ge_1e3', ''), read_for_verdict=int(s is primary)))
        stable = spread <= 1.15
        for g in GS:
            if g in meds and one:
                sp = med1 / meds[g]
                rs = sel(s['recs'], q, n, g)
                thr = {1: None, 2: 1.8, 4: 3.6}[g]
                if thr is None:
                    v = '-'
                elif len(rs) < a.reps or len(one) < a.reps:
                    v = 'not decided (runs missing)'
                elif not stable:
                    v = 'not decided (1-GPU repeats differ by more than 15 percent)'
                else:
                    v = 'holds' if sp >= thr else 'fails'
                sum_rows.append(dict(gpu_type=a.label, node=s['node'], q=q, n=n, gpus=g, n_runs=len(rs), median_total_s='%.1f' % meds[g],
                                     min_total_s='%.1f' % min(r['total_s'] for r in rs), max_total_s='%.1f' % max(r['total_s'] for r in rs),
                                     speedup_vs_same_node_1gpu_median='%.2f' % sp, efficiency='%.3f' % (sp / g), spread_1gpu_max_over_min='%.3f' % spread,
                                     threshold='' if thr is None else thr, rule=v, read_for_verdict=int(s is primary)))
        if one and 4 in meds:
            lines.append('q = %d, N = %d: 1-GPU median %.1f s (n = %d, largest/smallest %.3f), 2-GPU median %s s, 4-GPU median %.1f s; same-node 4-GPU speed-up %.2f (efficiency %.3f), 2-GPU speed-up %s.'
                         % (q, n, med1, len(one), spread, ('%.1f' % meds[2]) if 2 in meds else 'missing', meds[4], med1 / meds[4], med1 / meds[4] / 4, ('%.2f' % (med1 / meds[2])) if 2 in meds else 'missing'))
        else:
            lines.append('q = %d, N = %d: runs missing.' % (q, n))
    md += ['', *lines, '']


def overall(g):
    if primary is None:
        return 'not decided (no complete same-node series)'
    vs = [r['rule'] for r in sum_rows if r['read_for_verdict'] and r['gpus'] == g]
    if len(vs) == len(CONFIGS) and all(v == 'holds' for v in vs):
        return 'holds'
    if any(v == 'fails' for v in vs):
        return 'does not hold (fails in at least one configuration)'
    return 'not decided'


v4, v2 = overall(4), overall(2)
flag = sorted({'%s q = %s %s GPUs rep %s (%s)' % (r['node'], r['q'], r['gpus'], r['rep'], r['efficiency']) for r in run_rows if r['read_for_verdict'] and r['gpus'] > 1 and float(r['efficiency']) > 1.05})
md += ['## Reading by the rule fixed in RUNBOOK.md', '',
       '**Primary rule (4-GPU speed-up of at least 3.6 in both configurations, 1-GPU repeats within 15 percent): %s on %s%s.**' % (v4, a.label.upper(), (', node ' + primary['node']) if primary else ''),
       '', 'Second rule (2-GPU speed-up of at least 1.8 in both configurations): %s.' % v2,
       '', 'Runs with an efficiency above 1.05 against the same-node median: %s.' % ('; '.join(flag) if flag else 'none'),
       '', 'Complete series: %s. Incomplete series: %s.' % (', '.join(s['node'] for s in full) or 'none', ', '.join('%s (%d of %d)' % (s['node'], s['n'], NEED) for s in series if not s['complete']) or 'none')]
for r in sum_rows:
    r['overall_4gpu_rule'], r['overall_2gpu_rule'] = v4, v2


def dump(name, rows):
    if not rows:
        return
    with open(name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


text = '\n'.join(md) + '\n'
assert chr(8212) not in text
open(PRE + 'summary.md', 'w').write(text)
dump(PRE + 'summary.csv', sum_rows)
dump(PRE + 'runs.csv', run_rows)
print(text)
