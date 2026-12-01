#!/usr/bin/env python3
"""R7e aggregator: out_l40s_scaled/{results.jsonl,K_*.npy,amp_*.npy} -> r7e_summary.md; applies the pre-registered reading of README.md section R7e mechanically."""
import json
import os
import sys

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)
OUT, LAB = 'out_l40s_scaled', 'l40sscaled_q128_n60_g'
recs = {}
for line in open(f'{OUT}/results.jsonl'):
    r = json.loads(line)
    if r['tag'].startswith(LAB):
        recs[r['ranks']] = r
L = ['# R7e summary: partitioning of their MPI scheme with non-trivial kernel entries (q = 128, N = 60, angles in [-0.05, 0.05], L40S)', '',
     '| GPUs | host | total s | share of off-diagonal entries >= 1e-3 | largest difference of the rounded kernel to 1 GPU | largest difference of the unrounded amplitudes to 1 GPU |', '|---|---|---|---|---|---|']
K1 = np.load(f'{OUT}/K_{LAB}1.npy') if 1 in recs else None
A1 = np.load(f'{OUT}/amp_{LAB}1.npy') if 1 in recs else None
ok_a = K1 is not None and recs[1]['offdiag_share_ge_1e3'] >= 0.5
ok_b = ok_c = K1 is not None
for g in (1, 2, 4):
    r = recs.get(g)
    if r is None:
        L.append(f'| {g} | not run | | | | |')
        if g > 1:
            ok_b = ok_c = False
        continue
    dk = da = '-'
    if g > 1 and K1 is not None:
        dk = float(np.abs(np.load(f'{OUT}/K_{LAB}{g}.npy') - K1).max())
        da = float(np.abs(np.load(f'{OUT}/amp_{LAB}{g}.npy') - A1).max())
        ok_b &= dk == 0.0
        ok_c &= da <= 1e-13
    L.append(f"| {g} | {r['host']} ({r['gpu']}) | {r['total_s']:.1f} | {r['offdiag_share_ge_1e3']:.3f} | {dk if isinstance(dk, str) else f'{dk:.1e}'} | {da if isinstance(da, str) else f'{da:.1e}'} |")
missing = [g for g in (1, 2, 4) if g not in recs]
verdict = 'uninformative (fewer than 50 percent of the off-diagonal entries are at least 1e-3)' if not ok_a else ('not decided (a required run is missing: ' + ', '.join(f'{g} GPUs' for g in missing) + ')' if missing else ('VERIFIED' if (ok_b and ok_c) else 'NOT verified (see the differences above)'))
L += ['', f'**Reading: the partitioning with non-trivial entries is {verdict}.** Rule: (a) at least 50 percent of the off-diagonal entries of the 1-GPU kernel at least 1e-3, (b) rounded kernels on 2 and 4 GPUs equal to the 1-GPU kernel exactly, (c) unrounded amplitudes within 1e-13.']
txt = '\n'.join(L) + '\n'
assert chr(0x2014) not in txt
open('r7e_summary.md', 'w').write(txt)
print(txt)
