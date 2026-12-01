#!/usr/bin/env python
"""
p6_calibration.py -- results/2026-11_pos_p6_noise_model: device calibration table for the noise model.

Reads the calibration snapshot of one IBM device that ships inside the public package qiskit-ibm-runtime
(fake_provider/backends/<name>/props_<name>.json and conf_<name>.json; the wheel is unpacked, not installed)
and writes, for a line of 20 connected qubits chosen by the fixed procedure of RUNBOOK.md:

  calibration_line.csv      one row per position on the line (public device data, no patient data)
  calibration_summary.csv   medians over the whole device and over the line

Line: depth-first search with backtracking over the coupling map, start qubits and neighbours in ascending
order, the first simple path of 20 qubits that uses no flagged qubit or edge.  Flagged: sx error >= 0.01,
readout error >= 0.2, two-qubit gate error >= 0.05, or a missing value.

usage: python p6_calibration.py /path/to/qiskit_ibm_runtime-0.30.0-py3-none-any.whl [torino]
"""
import csv
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = 20
FLAG_SX, FLAG_RO, FLAG_2Q = 0.01, 0.2, 0.05


def main(wheel, name='torino'):
    z = zipfile.ZipFile(wheel)
    base = f'qiskit_ibm_runtime/fake_provider/backends/{name}/'
    props = json.loads(z.read(base + f'props_{name}.json'))
    conf = json.loads(z.read(base + f'conf_{name}.json'))
    nq = len(props['qubits'])
    qp = [{d['name']: d['value'] for d in ql} for ql in props['qubits']]
    sx = np.full(nq, np.nan)
    two = {}
    two_name = None
    for g in props['gates']:
        par = {d['name']: d['value'] for d in g['parameters']}
        if g['gate'] == 'sx' and len(g['qubits']) == 1:
            sx[g['qubits'][0]] = par.get('gate_error', np.nan)
        elif len(g['qubits']) == 2 and g['gate'] in ('cz', 'ecr', 'cx'):
            two_name = g['gate']
            a, b = g['qubits']
            two[(min(a, b), max(a, b))] = par.get('gate_error', np.nan)
    ro = np.array([q.get('readout_error', np.nan) for q in qp])
    m1p0 = np.array([q.get('prob_meas1_prep0', np.nan) for q in qp])
    m0p1 = np.array([q.get('prob_meas0_prep1', np.nan) for q in qp])
    t1 = np.array([q.get('T1', np.nan) for q in qp])
    t2 = np.array([q.get('T2', np.nan) for q in qp])
    okq = np.isfinite(sx) & np.isfinite(ro) & np.isfinite(m1p0) & np.isfinite(m0p1) & (sx < FLAG_SX) & (ro < FLAG_RO)
    adj = {k: [] for k in range(nq)}
    for (a, b), e in two.items():
        if np.isfinite(e) and e < FLAG_2Q and okq[a] and okq[b]:
            adj[a].append(b)
            adj[b].append(a)
    for k in adj:
        adj[k] = sorted(set(adj[k]))

    sys.setrecursionlimit(10000)
    budget = [2_000_000]

    def dfs(path, seen):
        if len(path) == LINE:
            return path
        budget[0] -= 1
        if budget[0] < 0:
            return None
        for nb in adj[path[-1]]:
            if nb not in seen:
                seen.add(nb)
                r = dfs(path + [nb], seen)
                if r:
                    return r
                seen.discard(nb)
        return None

    line = None
    for start in range(nq):
        if okq[start]:
            line = dfs([start], {start})
            if line:
                break
    if not line:
        sys.exit('no line found')
    rows = []
    for i, qb in enumerate(line):
        nxt = two[(min(qb, line[i + 1]), max(qb, line[i + 1]))] if i + 1 < LINE else ''
        rows.append({'position': i, 'device_qubit': qb, 'sx_error': sx[qb], 'p_meas1_prep0': m1p0[qb],
                     'p_meas0_prep1': m0p1[qb], 'readout_error': ro[qb], 'cz_error': nxt,
                     'T1': t1[qb], 'T2': t2[qb]})
    with open(os.path.join(HERE, 'calibration_line.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    e2 = np.array([v for v in two.values() if np.isfinite(v)])
    l2 = np.array([r['cz_error'] for r in rows[:-1]], float)
    summ = [('backend_name', conf.get('backend_name', name)), ('n_qubits', nq),
            ('two_qubit_gate', two_name), ('snapshot_last_update', props.get('last_update_date', '')),
            ('source', os.path.basename(wheel) + ':' + base + f'props_{name}.json'),
            ('qubits_flagged', int((~okq).sum())), ('edges_total', len(two)),
            ('edges_flagged', int(sum(1 for v in two.values() if not (np.isfinite(v) and v < FLAG_2Q)))),
            ('device_median_sx_error', float(np.nanmedian(sx))), ('device_median_readout_error', float(np.nanmedian(ro))),
            ('device_median_two_qubit_error', float(np.median(e2))),
            ('device_median_T1', float(np.nanmedian(t1))), ('device_median_T2', float(np.nanmedian(t2))),
            ('line_qubits', ' '.join(str(x) for x in line)),
            ('line_median_sx_error', float(np.median(sx[line]))), ('line_max_sx_error', float(sx[line].max())),
            ('line_median_readout_error', float(np.median(ro[line]))), ('line_max_readout_error', float(ro[line].max())),
            ('line_median_two_qubit_error', float(np.median(l2))), ('line_max_two_qubit_error', float(l2.max())),
            ('line_mean_two_qubit_error', float(l2.mean()))]
    with open(os.path.join(HERE, 'calibration_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['quantity', 'value'])
        w.writerows(summ)
    for k, v in summ:
        print(f'{k}: {v}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'torino')
