#!/usr/bin/env python
"""Progress of the bandwidth / controls array: expected result files from tasks_b.tsv (columns: model q seeds label planted ntrain draw [flip]) against the files present in parts_b."""
import collections
import os

HERE = os.path.dirname(os.path.abspath(__file__))
exp, have = collections.Counter(), collections.Counter()
for ln in open(os.path.join(HERE, 'tasks_b.tsv')):
    f = ln.rstrip('\n').split('\t')
    if len(f) < 7:
        continue
    model, q, seeds, label, planted, ntrain, draw = f[:7]
    flip = float(f[7]) if len(f) > 7 and f[7] else 0.10
    suffix = '' if planted == 'none' or abs(flip - 0.10) < 1e-9 else '-f%d' % int(round(100 * flip))
    kind = ('planted, flip %.2f' % flip) if planted != 'none' else ('smalln' if ntrain != '0' else ('label' if label != 'insurance' else 'main'))
    a, b = seeds.split('-') if '-' in seeds else (seeds, seeds)
    for s in range(int(a), int(b) + 1):
        fn = os.path.join(HERE, 'parts_b', f'res_{model}_q{q}_{label}_{planted}{suffix}_n{ntrain}_d{draw}_s{s}.csv')
        exp[kind] += 1
        have[kind] += os.path.exists(fn)
for k in exp:
    print(f'{k:20s} {have[k]:4d} / {exp[k]:4d}')
print(f'{"total":20s} {sum(have.values()):4d} / {sum(exp.values()):4d}')
