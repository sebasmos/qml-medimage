#!/usr/bin/env python
"""
check_repro.py: results/2026-11_scale_v3_seeds10to19, check before production (RUNBOOK.md, point 2).

Compares part files written again today (stored tasks of seeds 0 to 4, scratch folder) with the stored
part files of results/2026-11_scale_v3.  Gate fixed in the runbook before the run:
  exact   strings, integer columns, selected hyperparameters: identical
  metric  every F1, AUC and accuracy column: within 1e-9
  other   every other column except the two timing columns: within 1e-6 (absolute or relative)

  python check_repro.py --stored <stored parts dir> --rerun <scratch dir> --out repro_check.csv

Reads per-seed aggregate rows only and writes differences between them, one line per file and column.
Exit code 0 if the gate passes for every file found in the scratch folder, 1 otherwise.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

TIMING = ['t_kernel_s', 't_total_s']
KEY = ['prep', 'model', 'q_label', 'seed', 'beta_name']
TOL_METRIC = 1e-9
TOL_OTHER = 1e-6
EXACT_NAMES = ('rbfwide_gamma_mult', 'rbfcv_gamma', 'beta', 'lambda')


def is_text(a):
    """Strings and booleans are compared as text (pandas 3 reads strings as 'str', not 'object')."""
    return (not pd.api.types.is_numeric_dtype(a)) or pd.api.types.is_bool_dtype(a)


def col_class(c, a, b):
    if c in TIMING:
        return 'timing'
    if is_text(a) or is_text(b):
        return 'exact'
    if pd.api.types.is_integer_dtype(a) and pd.api.types.is_integer_dtype(b):
        return 'exact'
    name = c.lower()
    if name.endswith('_c') or name in EXACT_NAMES:
        return 'exact'
    if any(k in name for k in ('f1', 'auc', 'acc')):
        return 'metric'
    return 'other'


def compare(stored_path, rerun_path):
    s, r = pd.read_csv(stored_path), pd.read_csv(rerun_path)
    rows = []
    if list(s.columns) != list(r.columns):
        rows.append({'column': '(column list)', 'class': 'exact', 'n_rows': len(s), 'n_rows_differ': 1,
                     'max_abs_diff': np.nan, 'max_rel_diff': np.nan, 'pass': False})
    s = s.sort_values(['seed', 'beta_name']).reset_index(drop=True)
    r = r.sort_values(['seed', 'beta_name']).reset_index(drop=True)
    same_keys = len(s) == len(r) and all((s[k].astype(str) == r[k].astype(str)).all() for k in KEY)
    rows.append({'column': '(rows and keys)', 'class': 'exact', 'n_rows': len(s), 'n_rows_differ': 0 if same_keys else 1,
                 'max_abs_diff': np.nan, 'max_rel_diff': np.nan, 'pass': bool(same_keys)})
    if not same_keys:
        return rows
    for c in s.columns:
        if c not in r.columns:
            continue
        a, b = s[c], r[c]
        k = col_class(c, a, b)
        if is_text(a) or is_text(b):
            neq = a.astype(str) != b.astype(str)
            rows.append({'column': c, 'class': k, 'n_rows': len(a), 'n_rows_differ': int(neq.sum()),
                         'max_abs_diff': np.nan, 'max_rel_diff': np.nan, 'pass': bool(not neq.any())})
            continue
        x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        both_nan = np.isnan(x) & np.isnan(y)
        one_nan = np.isnan(x) ^ np.isnan(y)
        d = np.where(both_nan, 0.0, np.abs(x - y))
        d = np.where(one_nan, np.inf, d)
        scale = np.maximum(np.abs(x), np.abs(y))
        rel = np.where(d == 0, 0.0, d / np.where(scale > 0, scale, 1.0))
        if k == 'timing':
            ok = True
        elif k == 'exact':
            ok = bool((d == 0).all())
        elif k == 'metric':
            ok = bool((d <= TOL_METRIC).all())
        else:
            ok = bool(((d <= TOL_OTHER) | (rel <= TOL_OTHER)).all())
        rows.append({'column': c, 'class': k, 'n_rows': len(a), 'n_rows_differ': int((d != 0).sum()),
                     'max_abs_diff': float(d.max()), 'max_rel_diff': float(rel.max()), 'pass': ok})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stored', required=True)
    ap.add_argument('--rerun', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.rerun, '*.csv')))
    if not files:
        sys.exit('no rerun part file found')
    out, gate = [], True
    for p in files:
        name = os.path.basename(p)
        sp = os.path.join(a.stored, name)
        if not os.path.exists(sp):
            print(f'{name}: no stored part of that name')
            gate = False
            continue
        rows = compare(sp, p)
        for r in rows:
            r['part'] = name
        t = pd.DataFrame(rows)
        out.append(t)
        ok = bool(t['pass'].all())
        gate = gate and ok
        print(f'{name}: {"PASS" if ok else "FAIL"}')
        for k in ['exact', 'metric', 'other', 'timing']:
            tk = t[t['class'] == k]
            if not len(tk):
                continue
            num = tk.dropna(subset=['max_abs_diff'])
            worst = num.loc[num.max_abs_diff.idxmax()] if len(num) else None
            print(f'  {k:7s} {len(tk):3d} columns, {int((tk.n_rows_differ > 0).sum()):3d} with any difference, '
                  f'{int((~tk["pass"]).sum())} outside the gate'
                  + (f'; largest absolute difference {worst.max_abs_diff:.3e} ({worst.column}), '
                     f'largest relative {num.max_rel_diff.max():.3e}' if worst is not None else ''))
        bad = t[~t['pass']]
        for _, r in bad.iterrows():
            print(f'    outside the gate: {r.column} ({r["class"]}), rows that differ {r.n_rows_differ}, '
                  f'max abs {r.max_abs_diff}, max rel {r.max_rel_diff}')
    res = pd.concat(out, ignore_index=True)[['part', 'column', 'class', 'n_rows', 'n_rows_differ', 'max_abs_diff', 'max_rel_diff', 'pass']]
    res.to_csv(a.out, index=False)
    print(f'GATE {"PASS" if gate else "FAIL"}: {len(files)} part files compared, tolerances metric {TOL_METRIC}, other {TOL_OTHER}')
    sys.exit(0 if gate else 1)


if __name__ == '__main__':
    main()
