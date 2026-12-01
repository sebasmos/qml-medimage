#!/usr/bin/env python3
"""lca_repeat_facts.py: evidence of identical fits for every pair of equal rows inside a reader (RUNBOOK.md, amendment 9, point 6).

Standard library only. Run from the clone root, after `lca_advantages.py --check --pairs` has written the list of pairs
(_repeat_pairs.csv: a row and an earlier row of the same reader with the same cell key, number of seeds, fits group and
difference; the difference itself is not in the list):

    python3 -B results/2026-11_lead_census_all_runs/lca_repeat_facts.py

It runs lca_repeat_facts_A.py (band and finding-label lines) and lca_repeat_facts_B.py (the other readers), which read
the stored picks from the tracked per-fit tables, and writes lca_repeat_facts.csv: one line per pair on the same seed
set, with the column `evidence`:
  same fits: ...        the same picks in every seed on both sides, or one model or kernel under two names
  other fits: ...       another stored pick in at least one seed (the seeds and the side are named)
  no pick stored: ...   nothing to compare; equal numbers decide (the limit of the rule)
  not examined: ...     a pair of a reader that neither script covers; equal numbers decide
Pairs on two seed sets are not written: other seeds cannot be the same fits, and the census decides them by that alone.
No difference, sign or p value is read into the output.
"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))                    # the folder that holds results/
PAIRS = os.path.join(HERE, '_repeat_pairs.csv')
KEY = ['reader', 'source_file', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric', 'protocol_of_the_earlier_row',
       'quantum_arm_of_the_earlier_row', 'comparator_of_the_earlier_row']
OUT_COLS = KEY + ['n_seeds', 'seed_set', 'evidence', 'picks_stored', 'same_picks_in_every_seed', 'seeds_with_another_pick', 'side_that_differs', 'what_the_pair_is', 'stored_in',
                  'read_by']


def run(script, out):
    r = subprocess.run([sys.executable, '-I', os.path.join(HERE, script), TREE, PAIRS, out])
    if r.returncode != 0:
        sys.exit(f'{script} stopped with exit code {r.returncode}')
    with open(out, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    os.remove(out)
    return rows


def evidence(r):
    if r['picks_stored'] == 'yes' and r['same_picks_in_every_seed'] == 'yes':
        return 'same fits: the same picks in every seed'
    if r['picks_stored'] == 'yes' and r['same_picks_in_every_seed'] == 'no':
        side = r.get('side_that_differs') or 'a'
        return f"other fits: another pick on the {side} side in seed(s) {r['seeds_with_another_pick']}"
    what = (r.get('what_the_pair_is') or '').strip()
    if what.startswith(('one classifier', 'one RBF SVM formula')):     # one kernel computed by two codes; one model fitted by two code paths (scores equal split by split)
        return 'same fits: ' + what
    return 'no pick stored: ' + (what or 'equal numbers decide')


facts = {}
for script, tag in [('lca_repeat_facts_A.py', 'A'), ('lca_repeat_facts_B.py', 'B')]:
    for r in run(script, os.path.join(HERE, f'_repeat_facts_{tag}.csv')):
        if r['same_seed_set'] != '1':
            continue
        k = tuple(r[c] for c in KEY)
        assert k not in facts, k
        facts[k] = dict(r, read_by='lca_repeat_facts_' + tag + '.py')
n_out, n_not = 0, 0
with open(PAIRS, newline='', encoding='utf-8') as fh, open(os.path.join(HERE, 'lca_repeat_facts.csv'), 'w', newline='', encoding='utf-8') as out:
    w = csv.DictWriter(out, fieldnames=OUT_COLS, extrasaction='ignore', lineterminator='\n')
    w.writeheader()
    for p in csv.DictReader(fh):
        if p['same_seed_set'] != '1':
            continue
        k = tuple(p[c] for c in KEY)
        f = facts.pop(k, None)
        if f is None:
            n_not += 1
            row = dict(p, evidence='not examined: equal numbers decide', picks_stored='', same_picks_in_every_seed='', seeds_with_another_pick='', side_that_differs='',
                       what_the_pair_is='', stored_in='', read_by='')
        else:
            row = dict(f, evidence=evidence(f))
            row.setdefault('what_the_pair_is', '')
        w.writerow(row)
        n_out += 1
assert not facts, f'{len(facts)} lines of the two scripts are not pairs of the list'
print(f'lca_repeat_facts.csv: {n_out} pairs on the same seed set, {n_not} of them not examined by either script')
