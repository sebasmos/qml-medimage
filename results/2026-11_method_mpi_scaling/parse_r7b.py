#!/usr/bin/env python3
"""R7b: parses the printed phase timings of the authors' unchanged single-GPU benchmark (logs/r7b_sgpu_<gpu>_<job>.log) into r7b_timings.csv and r7b_summary.md.
Each printed line: qubits, n_train, n_pairs, pairs_this_rank, n_gpu, circuit/expression s, operand s, path+autotune s, contraction s, total s (one data pair).
The first occurrence of a qubit count (section A of their script) is used; counts above 784 come from section B. Exponent = slope of log(time) against log(q) over q = 64 to 784."""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
pat = re.compile(r'^\s*(\d+), (\d+), (\d+), (\d+), (\d+),\s+([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)\s*$')
rows = []
for f in sorted(glob.glob(os.path.join(HERE, 'logs', 'r7b_sgpu_*_*.log'))):
    gpu = re.match(r'r7b_sgpu_(.+)_\d+\.log', os.path.basename(f)).group(1)
    name = None
    text = open(f, errors='replace').read().split('\n')
    for l in text:
        m = re.search(r'NVIDIA [^,]+', l)
        if m and name is None and ('MiB' in l):
            name = m.group(0).strip()
    seen = set()
    for l in text:
        m = pat.match(l)
        if not m:
            continue
        q = int(m.group(1))
        if q in seen:
            continue
        seen.add(q)
        v = [float(x) for x in m.groups()[5:]]
        rows.append(dict(gpu=gpu, device=name, q=q, exp_s=v[0], operand_s=v[1], path_autotune_s=v[2], contract_s=v[3], total_s=v[4]))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(HERE, 'r7b_timings.csv'), index=False)
out = ['# R7b: the authors\' single-GPU, single-pair benchmark (script unchanged) on the GPU types of the cluster', '',
       'One data pair; times in seconds as printed by their script. "total" = circuit/expression + operand + path search with autotune (20 iterations) + contraction. Exponent = slope of log(time) against log(q) over q = 64 to 784.', '']
tab = []
for gpu, g in D.groupby('gpu'):
    g = g.sort_values('q')
    h = g[(g.q >= 64) & (g.q <= 784) & (g.contract_s > 0)]
    e_tot = float(np.polyfit(np.log(h.q), np.log(h.total_s), 1)[0]) if len(h) > 3 else float('nan')
    e_con = float(np.polyfit(np.log(h.q), np.log(h.contract_s), 1)[0]) if len(h) > 3 else float('nan')
    e_path = float(np.polyfit(np.log(h.q), np.log(h.path_autotune_s), 1)[0]) if len(h) > 3 else float('nan')
    def at(q, col='total_s'):
        r = g[g.q == q]
        return float(r[col].iloc[0]) if len(r) else float('nan')
    tab.append(dict(gpu=gpu, device=g.device.iloc[0], max_q=int(g.q.max()), total_q16=at(16), total_q128=at(128), total_q256=at(256), total_q784=at(784), contract_q128=at(128, 'contract_s'), contract_q784=at(784, 'contract_s'),
                    exponent_total=round(e_tot, 2), exponent_contraction=round(e_con, 2), exponent_path=round(e_path, 2)))
T = pd.DataFrame(tab)
T.to_csv(os.path.join(HERE, 'r7b_summary.csv'), index=False)
out.append(T.to_markdown(index=False) if hasattr(T, 'to_markdown') else T.to_string(index=False))
out += ['', 'Reading 1 (pre-registered): "near-quadratic, not exponential" holds on a GPU type if the exponent of the total time over q = 64 to 784 is below 2.', '']
for _, r in T.iterrows():
    out.append(f"- {r.gpu}: exponent {r.exponent_total} (total), {r.exponent_contraction} (contraction only), {r.exponent_path} (path search and autotune): {'holds' if r.exponent_total < 2 else 'does not hold'}")
open(os.path.join(HERE, 'r7b_summary.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
