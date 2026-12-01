#!/usr/bin/env python
"""
diag_pair.py: results/2026-11_scale_v3_seeds10to19, diagnosis of the reproduction gate (RUNBOOK.md, amendment 1).

Compares two part files of the same cell on the seeds they share, with the column classes and the
tolerances of check_repro.py.  Used on stored files only (a stored part against the stored smoke file of
the same cell, both written on 11 Nov 2026 on different machines).  Reads per-seed aggregate rows only.

  python diag_pair.py --a <part file> --b <part file> --tmp <scratch dir>
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_repro as cr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    A, B = pd.read_csv(a.a), pd.read_csv(a.b)
    common = sorted(set(A.seed) & set(B.seed))
    pa, pb = os.path.join(a.tmp, 'pair_a.csv'), os.path.join(a.tmp, 'pair_b.csv')
    A[A.seed.isin(common)].to_csv(pa, index=False)
    B[B.seed.isin(common)].to_csv(pb, index=False)
    t = pd.DataFrame(cr.compare(pa, pb))
    print(f'a = {a.a}\nb = {a.b}\nshared seeds: {common}; gate of check_repro.py: {"PASS" if t["pass"].all() else "FAIL"}')
    for k in ['exact', 'metric', 'other', 'timing']:
        tk = t[t['class'] == k]
        num = tk.dropna(subset=['max_abs_diff'])
        worst = num.loc[num.max_abs_diff.idxmax()] if len(num) else None
        print(f'  {k:7s} {len(tk):3d} columns, {int((tk.n_rows_differ > 0).sum()):3d} with any difference, {int((~tk["pass"]).sum())} outside the gate'
              + (f'; largest absolute difference {worst.max_abs_diff:.3e} ({worst.column}), largest relative {num.max_rel_diff.max():.3e}' if worst is not None else ''))
    for c in ['gamma_scale', 'test_abs_angle_max', 'offdiag_mean', 'qcv_test_f1', 'rbfcv_test_f1', 'qcv_test_auc', 'rbfcv_test_auc', 'rbfcv_gamma', 'qcv_C', 'rbfcv_C']:
        r = t[t.column == c]
        if len(r):
            r = r.iloc[0]
            print(f'    {c}: rows that differ {r.n_rows_differ} of {r.n_rows}, max abs {r.max_abs_diff}, max rel {r.max_rel_diff}')


if __name__ == '__main__':
    main()
