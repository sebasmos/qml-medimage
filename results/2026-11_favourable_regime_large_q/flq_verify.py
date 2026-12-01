#!/usr/bin/env python
"""
flq_verify.py -- results/2026-11_favourable_regime_large_q: integrity check of every output file of this run, written
after the storage outages of 20 Nov 2026 (the pool refused writes with "Disk quota exceeded", twice).

  python flq_verify.py [--since "2026-11-20 14:45"] [--until "2026-11-20 15:20"] [--out outage_check.csv]

Every file under /orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q (prod, smoke, gate) is opened and checked, whenever it was
written; the files modified inside the window are marked.  Checks: JSON part files load and carry their last field
(the provenance block is written last); CSV tables parse with the same number of fields on every line, end with a
newline and have unique keys; kernels load, are square with the row count of their unit, finite, symmetric, in [0, 1]
with a unit diagonal; feature files load with the shapes their info block states.  A file that fails is a failed
task: it is listed, and the task is run again.  Writes one row per file (name, kind, size, time, in window, status);
no content of a file is copied.  No git.
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'work', 'qtn_large_q')     # working folder of this run, inside the clone, not tracked


def check_json(p):
    with open(p) as f:
        d = json.load(f)
    if not isinstance(d, dict) or not d:
        return 'empty'
    base = os.path.basename(p)
    if '/parts/' in p or '/gate/' in p:
        if 'finished' not in d or 'sec' not in d:
            return 'last field missing'
    if '/parts/build/' in p and 'kernel_checks_within_tolerance' not in d:
        return 'build fields missing'
    if base.endswith('__mlpcheck.json') or base.endswith('__mlpcheck_full.json'):
        if 'n_points_equal_in_all_five_folds' not in d:
            return 'check fields missing'
    return 'ok'


def check_csv(p):
    with open(p, 'rb') as f:
        raw = f.read()
    if not raw:
        return 'empty'
    if not raw.endswith(b'\n'):
        return 'no final newline (cut short)'
    rows = list(csv.reader(raw.decode().splitlines()))
    n = len(rows[0])
    bad = [i for i, r in enumerate(rows) if len(r) != n]
    if bad:
        return f'{len(bad)} lines with another number of fields'
    head = rows[0]
    if 'key' in head:                                        # table of perceptron fits
        k = head.index('key')
        keys = [r[k] for r in rows[1:]]
        if len(set(keys)) != len(keys):
            return 'duplicate keys'
        for c in ['f0', 'f1', 'f2', 'f3', 'f4', 'cv']:
            j = head.index(c)
            for r in rows[1:]:
                float(r[j])
    if head[:4] == ['arm', 'pass', 'ci', 'C']:               # table of SVM fits
        seen = set()
        for r in rows[1:]:
            t = (r[0], r[1], r[2], r[head.index('fold')])
            if t in seen:
                return 'duplicate fits'
            seen.add(t)
            if r[head.index('status')] not in ('ok', 'not_converged'):
                return 'a fit with another status'
    return 'ok'


def check_kernel(p, root):
    K = np.load(p)
    name = os.path.basename(p)[:-len('_Kq.npy')]
    w = os.path.join(root, 'work', name + '.npz')
    if not os.path.exists(w):
        return 'no feature file beside the kernel'
    z = np.load(w, allow_pickle=False)
    n = len(z['y_tr']) + len(z['y_te'])
    if K.shape != (n, n):
        return f'shape {K.shape}, expected {(n, n)}'
    if not np.isfinite(K).all():
        return 'not finite'
    if np.abs(K - K.T).max() != 0.0 or np.abs(np.diag(K) - 1.0).max() != 0.0 or K.min() < 0.0 or K.max() > 1.0:
        return 'not a rounded fidelity kernel (symmetry, diagonal or range)'
    return 'ok'


def check_npz(p):
    z = np.load(p, allow_pickle=False)
    info = json.loads(str(z['info']))
    F_tr, F_te, y_tr, y_te = z['F_tr'], z['F_te'], z['y_tr'], z['y_te']
    if F_tr.shape != (info['n_train'], info['q']) or F_te.shape != (info['n_test'], info['q']) or len(y_tr) != info['n_train'] or len(y_te) != info['n_test']:
        return 'shapes differ from the info block'
    if not (np.isfinite(F_tr).all() and np.isfinite(F_te).all()):
        return 'features not finite'
    if not set(np.unique(np.concatenate([y_tr, y_te]))) <= {0, 1}:
        return 'labels not 0/1'
    if abs(float(y_tr.mean()) - info['pos_frac_train']) > 1e-12:
        return 'class share differs from the info block'
    return 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', default='2026-11-20 14:45')
    ap.add_argument('--until', default='2026-11-20 15:20')
    ap.add_argument('--out', default=os.path.join(HERE, 'outage_check.csv'))
    a = ap.parse_args()
    t0, t1 = (time.mktime(time.strptime(x.replace('T', ' '), '%Y-%m-%d %H:%M')) for x in (a.since, a.until))     # 2026-11-20T18:15 is accepted
    rows = []
    for root_name in ['prod', 'smoke', 'gate']:
        root = os.path.join(SCR, root_name)
        for p in sorted(glob.glob(os.path.join(root, '**', '*'), recursive=True)):
            if os.path.isdir(p):
                continue
            st = os.stat(p)
            rel = os.path.relpath(p, SCR)
            kind, status = 'other', 'ok'
            try:
                if '.tmp' in os.path.basename(p) or os.path.basename(p).startswith('.probe'):
                    kind, status = 'temporary file of an interrupted write', 'leftover (not read by anything)'
                elif p.endswith('.json'):
                    kind, status = 'part file (JSON)', check_json(p)
                elif p.endswith('.csv'):
                    kind, status = 'table of fits (CSV)', check_csv(p)
                elif p.endswith('_Kq.npy'):
                    kind, status = 'kernel', check_kernel(p, root)
                elif p.endswith('.npz'):
                    kind, status = 'features and labels', check_npz(p)
                elif p.endswith('.log') or p.endswith('.out'):
                    kind, status = 'log', 'ok' if st.st_size > 0 else 'empty'
                elif st.st_size == 0 and not p.endswith('.degenerate'):
                    status = 'empty'
            except Exception as e:
                status = f'unreadable: {type(e).__name__}: {str(e)[:80]}'
            rows.append({'file': rel, 'kind': kind, 'bytes': st.st_size, 'modified': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime)),
                         'in_window': int(t0 <= st.st_mtime <= t1), 'status': status})
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'kind', 'bytes', 'modified', 'in_window', 'status'])
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r['status'] not in ('ok',) and not r['status'].startswith('leftover')]
    left = [r for r in rows if r['status'].startswith('leftover')]
    inw = [r for r in rows if r['in_window']]
    print(f'{len(rows)} files checked; {len(inw)} modified between {a.since} and {a.until}; {len(bad)} failed; {len(left)} temporary leftovers')
    kinds = {}
    for r in inw:
        kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
    print('modified in the window, by kind:', kinds)
    for r in bad:
        print('FAILED:', r['file'], '|', r['status'], '|', r['modified'], r['bytes'])
    for r in left:
        print('leftover:', r['file'], r['modified'], r['bytes'])


if __name__ == '__main__':
    main()
