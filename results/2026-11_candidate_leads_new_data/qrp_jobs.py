#!/usr/bin/env python
"""
qrp_jobs.py -- results/2026-11_candidate_leads_new_data: the unit lists.

  python qrp_jobs.py check   -> work/qrp_candidates/units_check.tsv, jobs_check.txt   (stored units, before any new data)
  python qrp_jobs.py prod    -> work/qrp_candidates/units_prod.tsv, jobs_prod.txt     (new patients and new public splits)

Line of a units file: job family mode scaling dset model q label ntrain sub d (tab separated; see qrp_run.py).
The production units are derived from the 16 cells of qrp_common.py, so that no unit of a cell is left out.
"""
import os
import sys

import numpy as np

import qrp_common as Q

# stored units of the pipeline check: (family, model, q, label, ntrain, sub, seed), every kind of cell once
CHECK = {
    'small': [('b', 'rad-dino', 4, 'insurance', 100, 0, 0), ('b', 'medsiglip-448-v2', 8, 'insurance', 100, 2, 3), ('b', 'rad-dino', 8, 'insurance', 200, 0, 5),
              ('b', 'rad-dino', 8, 'Lung Opacity', 0, 0, 0), ('b', 'rad-dino', 12, 'Support Devices', 0, 0, 1)],
    'q64': [('b', 'rad-dino', 64, 'Cardiomegaly', 0, 0, 0), ('b', 'medsiglip-448-v2', 64, 'No Finding', 0, 0, 2)],
    'q128': [('b', 'medsiglip-448-v2', 128, 'No Finding', 0, 0, 4)],
    'q256': [('b', 'rad-dino', 256, 'Lung Opacity', 0, 0, 0)],
    'fs': [('fs', 'rad-dino', 128, 'insurance', 0, 0, 0)],
    'pub': [('pub', 'dyrk1a', 64, 'public', 0, 0, 0)],
}


def line(job, fam, mode, scaling, dset, model, q, label, ntrain, sub, d):
    return '\t'.join(str(x) for x in (job, fam, mode, scaling, dset, model, q, label.replace(' ', '_'), ntrain, sub, d))


def check():
    lines, jobs = [], []
    for mode in ('stored', 'stored_as_draw'):
        for name, units in CHECK.items():
            if mode == 'stored_as_draw' and name == 'pub':
                continue                                   # the public cells use no data replacement
            job = f"chk_{'s' if mode == 'stored' else 'd'}_{name}"
            jobs.append(job)
            lines += [line(job, u[0], mode, 'source', '-', *u[1:]) for u in units]
    return lines, jobs


def prod():
    z = np.load(os.path.join(Q.WORK, 'draws.npz'))
    lines, jobs = [], []

    def add(groups):
        for job, ls in groups.items():
            jobs.append(job)
            lines.extend(ls)

    def stored_size(dset, scaling, sc, fams):
        """jobs of the stored-size draws (1,896 training rows): per draw one job of the units up to 12 qubits, three of the units at 64 to 256 qubits, one of the finite-shot worker"""
        for d in range(int(z[f'{dset}_train'].shape[0])):
            groups = {}
            for u in Q.unit_groups(fams):
                if u['family'] == 'fs':
                    job = f'F_{dset}_{sc}_d{d}'
                elif u['q'] >= 64:
                    job = f"L_{dset}_{sc}_d{d}_{u['model'][:2]}_{u['label'].replace(' ', '')}"
                else:
                    job = f'S_{dset}_{sc}_d{d}'
                groups.setdefault(job, []).append(line(job, u['family'], 'draw', scaling, dset, u['model'], u['q'], u['label'], u['ntrain'], u['sub'], d))
            add(groups)

    for scaling in Q.SCALINGS:
        sc = 'S' if scaling == 'source' else 'T'
        # B7: family B (primary and training-rows-only reading) and the stored-size sensitivity of family A
        stored_size('B7', scaling, sc, ('A', 'B'))
        # A20: family A, 20 draws, four draws per job
        n_a = int(z['A20_train'].shape[0])
        groups = {}
        for d in range(n_a):
            job = f'A_A20_{sc}_{d // 4}'
            for u in Q.unit_groups(('A',)):
                groups.setdefault(job, []).append(line(job, u['family'], 'draw', scaling, 'A20', u['model'], u['q'], u['label'], u['ntrain'], u['sub'], d))
        add(groups)
        # public cells: 100 new split seeds, ten per job
        for j in range(0, len(Q.PUBLIC_SEEDS), 10):
            job = f'P_{sc}_{j // 10}'
            jobs.append(job)
            lines.extend(line(job, 'pub', 'public', scaling, '-', 'dyrk1a', 64, 'public', 0, 0, s) for s in Q.PUBLIC_SEEDS[j:j + 10])
    # C20: family B, approximate secondary reading, preprocessing as stored only
    stored_size('C20', 'source', 'S', ('B',))
    return lines, jobs


if __name__ == '__main__':
    what = sys.argv[1]
    lines, jobs = {'check': check, 'prod': prod}[what]()
    assert len(set(jobs)) == len(jobs)
    os.makedirs(Q.WORK, exist_ok=True)
    open(os.path.join(Q.WORK, f'units_{what}.tsv'), 'w').write('\n'.join(lines) + '\n')
    open(os.path.join(Q.WORK, f'jobs_{what}.txt'), 'w').write('\n'.join(jobs) + '\n')
    print(f'{what}: {len(jobs)} jobs, {len(lines)} units')
    for i, j in enumerate(jobs):
        print(i, j, sum(1 for x in lines if x.split('\t')[0] == j))
