#!/usr/bin/env python3
"""Writes the result section of README.md from summary.csv and timing_breakdown.csv and updates the entry of this folder in
results/tools/make_index.py. Called by finish_l40s.sh after aggregate_l40s.py and timing_breakdown.py.
Mechanical: the verdict words come from summary.csv (rule of RUNBOOK.md)."""
import csv
import datetime
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
rows = [r for r in csv.DictReader(open('summary.csv')) if r['read_for_verdict'] == '1']
if not rows:
    sys.exit('no complete same-node series in summary.csv; nothing written')
node = rows[0]['node']
v4, v2 = rows[0]['overall_4gpu_rule'], rows[0]['overall_2gpu_rule']
get = lambda q, g: next(r for r in rows if (r['q'], r['gpus']) == (str(q), str(g)))
today = datetime.date.today().strftime('%d %b %Y').lstrip('0')
sent = ('Same-node result on L40S (%s): the 4-GPU speed-up is %s at 64 qubits and %s at 128 qubits (2 GPUs: %s and %s); the 3.6 rule at 4 GPUs: %s.'
        % (node, get(64, 4)['speedup_vs_same_node_1gpu_median'], get(128, 4)['speedup_vs_same_node_1gpu_median'],
           get(64, 2)['speedup_vs_same_node_1gpu_median'], get(128, 2)['speedup_vs_same_node_1gpu_median'], v4))
tab = ['| config | GPUs | runs | median total, s | smallest, s | largest, s | speed-up vs same-node 1-GPU median | efficiency | rule |', '|---|---|---|---|---|---|---|---|---|']
for r in rows:
    tab.append('| q = %s, N = %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (r['q'], r['n'], r['gpus'], r['n_runs'], r['median_total_s'], r['min_total_s'], r['max_total_s'],
                                                                         r['speedup_vs_same_node_1gpu_median'], r['efficiency'], r['rule']))
spreads = ', '.join('%s at q = %s' % (get(q, 1)['spread_1gpu_max_over_min'], q) for q in (64, 128))
direction = {'holds': 'Against the fixed rule the scaling claim holds on L40S.',
             'does not hold (fails in at least one configuration)': 'Against the fixed rule the scaling claim fails on L40S.'}.get(v4, 'Against the fixed rule the result is not decided on L40S.')
tb = [r for r in csv.DictReader(open('timing_breakdown.csv')) if r['phase'] == 'total' and r['gpus'] != '1']
noise = ['- q = %s, %s GPUs: speed-up of the total %s, range over pairings of single repeats %s to %s (%s).'
         % (r['q'], r['gpus'], r['speedup_median'], r['speedup_low'], r['speedup_high'],
            'contains the number of GPUs' if float(r['speedup_low']) <= int(r['gpus']) <= float(r['speedup_high']) else
            ('entirely above the number of GPUs' if float(r['speedup_low']) > int(r['gpus']) else 'entirely below the number of GPUs')) for r in tb]
sec = ['## Result (%s)' % today, '',
       sent, '', *tab, '',
       '%s Second rule (2-GPU speed-up of at least 1.8 in both configurations): %s. Largest over smallest of the three 1-GPU totals: %s (limit 1.15).' % (direction, v2, spreads),
       'Every run of the series is on %s (see `runs.csv`, which also lists each run, the kernel difference to the 1-GPU kernel and the runs with an efficiency above 1.05; `summary.md` is the full table).' % node,
       'The speed-ups are ratios of the time of the kernel computation (`total_s`), which excludes the start-up of the processes, the loading of the libraries and the assembly and writing of the kernel matrix; they are not ratios of the job time.',
       'This is a compute-scaling check of a simulator claim: it is neither a gain nor a loss of a quantum kernel against a classical model.',
       'All numbers above are read from `summary.csv`.', '',
       '### Stage breakdown (descriptive, `timing_breakdown.md`, numbers from `timing_breakdown.csv`)', '', *noise, '']
s = open('README.md').read()
i = s.index('## Result')
s = s[:i] + '\n'.join(sec)
s = s.replace('submitted, not run, no result', 'submitted (state at that time; the result is in the last section)')
assert chr(8212) not in s
open('README.md', 'w').write(s)
p = os.path.join(HERE, '..', 'tools', 'make_index.py')
m = open(p, encoding='utf-8').read()
pat = re.compile(r" \(P \+ 'multigpu_l40s_same_node',.*?\]\),\n", re.S)
assert len(pat.findall(m)) == 1
new = (" (P + 'multigpu_l40s_same_node', 'Same-node multi-GPU scaling of the cuTensorNet kernel on L40S (1, 2 and 4 GPUs of one node)', 'final', 'n.a. (compute scaling)', 'see also ' + M + 'mpi_scaling, ' + P + 'multigpu_h200_same_node',\n"
       "  'README.md', [%r]),\n" % sent)
open(p, 'w', encoding='utf-8').write(pat.sub(lambda _: new, m))
print(sent)
