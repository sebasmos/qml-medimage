#!/usr/bin/env python
"""make_readme_r4.py -- assembles README_R4.md, the RUNBOOK outcome block and the blindspots.csv statuses of round 4 from the *_summary.md files (readings as written by the aggregators; nothing is edited by hand)."""
import os
import re
import sys
import datetime
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
DATE = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat()
ROWS = [('L55', 'l55', 'B10', '#55 learned multiple-kernel weights'), ('L56', 'l56', 'B12', '#56 supervised projection, richer inputs'), ('L57', 'l57', None, '#57 per-feature bandwidth'),
        ('K09', 'k09', 'B09', 'more learners'), ('T07', 't07', 'B07', 'trainable circuit'), ('O08', 'o08', 'B08', 'richer observables'), ('W27', 'w27', 'B27', 'widened angle-scale grid'),
        ('S18', 's18', 'B18', 'Brier, calibration, subgroup AUC'), ('C13', 'c13', 'B13', 'patient-clustered intervals'), ('E17', 'e17', 'B17', 'equivalence tests'), ('D20', 'd20', 'B20', 'tie-break'),
        ('P23', 'p23', 'B23', 'precision at 128 and 256 qubits'), ('M22b', 'm22b', 'B22', 'MinMax fitted on training rows, full rerun'), ('X03', 'x03', 'B03', 'temporal shift')]


def reading(f):
    if not os.path.exists(f):
        return 'no summary'
    t = open(f, encoding='utf-8').read()
    runs = re.search(r'(Runs|Store): [^\n]*?(PARTIAL, not final)?\.', t)
    lines = re.findall(r'^\*\*Reading[^\n]*|^## variant[^\n]*', t, flags=re.M)
    partial = 'PARTIAL' in t.split('\n\n')[2] if len(t.split('\n\n')) > 2 else False
    return ' '.join(l.strip() for l in lines) + ('  [PARTIAL]' if partial else '')


out = {}
for rid, fn, bid, what in ROWS:
    out[rid] = reading(f'{fn}_summary.md')
L = [f'# Round 4 ({DATE}): all remaining experiments of issue #60 run on the cluster', '',
     'Designs and readings were written in RUNBOOK.md before any run (commit 89ce3e0c); each row below is the outcome by its pre-written reading, produced by `aggregate_r4.py` (the full tables are in `<row>_summary.md`). Seeds 0 to 19 (the existing seeds; no fresh seeds exist, the test rows are shared across the seeds). Round-4 code: `run_r4.py`, `run_b_tb.py`, `aggregate_r4.py`.', '',
     '| row | question | outcome by the pre-written reading | files |', '|---|---|---|---|']
for rid, fn, bid, what in ROWS:
    L.append(f'| {rid} | {what} | {out[rid]} | `{fn}_summary.md` |')
t = '\n'.join(L) + '\n'
assert chr(0x2014) not in t
open('README_R4.md', 'w', encoding='utf-8').write(t)
rb = open('RUNBOOK.md', encoding='utf-8').read()
blk = [f'\n## Round 4 outcomes ({DATE})', '', 'Each outcome is the reading fixed in the row above, applied by `aggregate_r4.py`; details in `<row>_summary.md` and `README_R4.md`.', '']
for rid, fn, bid, what in ROWS:
    blk.append(f'- **{rid}** ({what}): {out[rid]}')
if '## Round 4 outcomes' in rb:
    rb = rb[:rb.index('\n## Round 4 outcomes')]
open('RUNBOOK.md', 'w', encoding='utf-8').write(rb.rstrip('\n') + '\n' + '\n'.join(blk) + '\n')
d = pd.read_csv('blindspots.csv')
for rid, fn, bid, what in ROWS:
    if bid and bid in set(d.id):
        short = out[rid].replace('**', '')
        old = str(d.loc[d.id == bid, 'status'].iloc[0])
        old = old.split(' | earlier: ')[-1] if ' | earlier: ' in old else old
        d.loc[d.id == bid, 'status'] = f'Done ({DATE}, row {rid}): {short[:260]} | earlier: {old}'
d.to_csv('blindspots.csv', index=False)
print('written README_R4.md, RUNBOOK outcomes, blindspots statuses')
