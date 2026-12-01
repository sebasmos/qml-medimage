#!/usr/bin/env python3
"""lca_repeat_equal_scores.py: the pairs of equal rows whose stored pick differs while every stored test score of every fit is equal.

Decision of the owner of 21 Nov 2026 on stage 3b: by the repeat rule of amendment 9 another stored pick is another fit, so
these rows are counted; a table beside the headline gives the counts without them (lca_sensitivity_equal_scores.csv,
written by lca_census.py from the list this script writes). No rule and no count of the census changes.

Standard library only. Run from the clone root after `lca_advantages.py --check --pairs` has written _repeat_pairs.csv:

    python3 -B results/2026-11_lead_census_all_runs/lca_repeat_equal_scores.py

It runs lca_repeat_facts_B.py (the only script whose readers have such pairs: it compares, fit by fit, every stored test
metric of both sides) and writes lca_repeat_equal_scores_pairs.csv: the pairs with another pick in some seed for which
the quantum side and the classical side have every stored test metric equal in every fit. No difference, sign or p value
is read into the output.
"""
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
PAIRS = os.path.join(HERE, '_repeat_pairs.csv')
TMP = os.path.join(HERE, '_repeat_facts_B_notes.csv')
KEY = ['reader', 'source_file', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric', 'protocol_of_the_earlier_row',
       'quantum_arm_of_the_earlier_row', 'comparator_of_the_earlier_row']
PAT = re.compile(r'every stored test metric of the fit \(([^)]*)\) equal: quantum side (\d+) of (\d+), classical side (\d+) of (\d+)')

r = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'lca_repeat_facts_B.py'), TREE, PAIRS, TMP])
if r.returncode != 0:
    sys.exit(f'lca_repeat_facts_B.py stopped with exit code {r.returncode}')
with open(TMP, newline='', encoding='utf-8') as fh:
    rows = list(csv.DictReader(fh))
os.remove(TMP)
other = [x for x in rows if x['same_seed_set'] == '1' and x['same_picks_in_every_seed'] == 'no']
out, unread = [], 0
for x in other:
    m = PAT.search(x['note'])
    if not m:
        unread += 1
        continue
    metrics, qa, qn, ca, cn = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
    if qa == qn and ca == cn:
        out.append(dict({k: x[k] for k in KEY}, n_seeds=x['n_seeds'], seeds_with_another_pick=x['seeds_with_another_pick'], side_that_differs=x['side_that_differs'],
                        test_metrics_compared=metrics, fits_with_every_metric_equal_quantum_side=f'{qa} of {qn}', fits_with_every_metric_equal_classical_side=f'{ca} of {cn}'))
assert unread == 0, f'{unread} pairs with another pick have no count of equal test metrics in their note'
with open(os.path.join(HERE, 'lca_repeat_equal_scores_pairs.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys()) if out else KEY, lineterminator='\n')
    w.writeheader()
    w.writerows(out)
print(f'pairs with another stored pick: {len(other)}; of these with every stored test metric equal in every fit on both sides: {len(out)} '
      f'({len({tuple(o[k] for k in KEY[:9]) for o in out})} distinct later rows)')
