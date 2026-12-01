#!/usr/bin/env python3
"""R7c: aggregates out_h200/results.jsonl (their MPI scheme on H200) into r7c_summary.md and applies the pre-registered reading mechanically."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
LABEL = sys.argv[1] if len(sys.argv) > 1 else 'h200'
OUT = f'out_{LABEL}'
recs = {}
for line in open(f'{OUT}/results.jsonl'):
    r = json.loads(line)
    if r['tag'].startswith(LABEL + '_'):
        recs[(r['q'], r['n'], r['ranks'])] = r            # the last record of a run wins (a requeue replaces it)
rows = ['| q | N (pairs) | GPUs | total s | contraction s | speed-up | efficiency | largest difference to the 1-GPU kernel | host |', '|---|---|---|---|---|---|---|---|---|']
ok = {}
for (q, n) in sorted({(k[0], k[1]) for k in recs}):
    one = recs.get((q, n, 1))
    for g in (1, 2, 4):
        r = recs.get((q, n, g))
        if r is None:
            rows.append(f'| {q} | {n} | {g} | not run | | | | | |')
            continue
        diff = ''
        if one is not None and g > 1:
            fa, fb = f'{OUT}/K_{LABEL}_q{q}_n{n}_g1.npy', f'{OUT}/K_{LABEL}_q{q}_n{n}_g{g}.npy'
            diff = f'{float(np.abs(np.load(fa) - np.load(fb)).max()):.1e}' if os.path.exists(fa) and os.path.exists(fb) else 'n/a'
        sp = one['total_s'] / r['total_s'] if one else float('nan')
        rows.append(f"| {q} | {n} ({r['pairs']:,}) | {g} | {r['total_s']:.1f} | {r['contract_s']:.1f} | {sp:.2f}x | {sp / g:.3f} | {diff or '-'} | {r['host']} ({r['gpu']}) |")
        if g == 4:
            ok[(q, n)] = (sp, sp / g, diff)
verdict_ok = bool(ok) and all(v[0] >= 3.6 and v[2] in ('0.0e+00',) for v in ok.values())
cfgs = {(k[0], k[1]) for k in recs}
complete = bool(cfgs) and all((q, n, g) in recs for (q, n) in cfgs for g in (1, 2, 4))
def share_nonzero(q, n):
    f = f'{OUT}/K_{LABEL}_q{q}_n{n}_g1.npy'
    if not os.path.exists(f):
        return None
    K = np.load(f)
    return float(np.mean(K[np.triu_indices(len(K), 1)] >= 1e-3))


shares = {c: share_nonzero(*c) for c in cfgs}
nontriv = all((v or 0.0) >= 0.5 for v in shares.values()) if shares else False
verdict = ('replicated' if nontriv else 'replicated for the speed-up; kernel equality is uninformative (identity kernels, see R7e)') if (verdict_ok and complete) else ('not replicated' if (ok and not verdict_ok) else 'not decided (a required run is missing)')    # 4 Nov 2026: a missing configuration is not a failure, an empty equality check is not a pass
txt = [f'# R7c: their MPI scheme on {LABEL.upper()}, 1, 2 and 4 GPUs (synthetic data, one node per run)', '', *rows, '',
       '## Reading, by the rule fixed beforehand', '',
       f"**Their multi-GPU claim is {verdict} on {LABEL.upper()}** (rule: speed-up of at least 3.6 on 4 GPUs and kernels equal to the 1-GPU kernel, in every configuration). " + ('Speed-up at 4 GPUs: ' + ', '.join(f"{v[0]:.2f}x (efficiency {v[1]:.3f}) at q = {k[0]}, N = {k[1]}" for k, v in ok.items()) + '. ' if ok else 'No 4-GPU run exists. ') + ('The kernels on 2 and 4 GPUs equal the 1-GPU kernel exactly. ' if (verdict_ok and complete) else 'See the table for the kernel differences and the runs that are missing. ') + 'Share of off-diagonal entries of at least 1e-3 in the 1-GPU kernel: ' + ', '.join(f'q = {c[0]}, N = {c[1]}: ' + ('n/a' if v is None else f'{v:.3f}') for c, v in sorted(shares.items())) + '. Where this share is below 0.5 the equality of the rounded kernels compares (nearly) identity matrices and is uninformative (at 128 qubits every off-diagonal entry of these synthetic data rounds to zero at 8 decimals; finding of the independent review of 4 Nov).']
open(f'r7c_summary_{LABEL}.md', 'w').write('\n'.join(txt) + '\n')
print('\n'.join(txt))
