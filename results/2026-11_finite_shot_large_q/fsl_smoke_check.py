#!/usr/bin/env python
"""
fsl_smoke_check.py -- results/2026-11_finite_shot_large_q: smoke reproduction of stored numbers.
The stored cell q 64 with the bandwidth rule (cell 5), seed 0, both encoders, is run again through
fsl_run.py (all five shot counts, 20 replicates) and its part files are compared here with the stored part
files of results/2026-11_finite_shot/parts.  Prints and writes aggregates only (largest differences).

  python fsl_smoke_check.py --new <dir with the new parts> [--out smoke_repro_check.csv]

Verdict per file, fixed before the comparison was run:
  IDENTICAL            every compared number equal to 1e-9
  WITHIN_STORED_NOISE  not identical, but inside the run-to-run differences that
                       results/2026-11_finite_shot/REPRODUCE.md reports for a rerun on other nodes:
                       exact quantum arm F1 0.0028 and AUC 0.00025, tuned RBF F1 0.0203 and AUC 0.0088,
                       C = 1 RBF F1 0 and AUC 0.00017; the sampled arms are held to the exact-arm bounds
                       on their mean over the 20 replicates of a shot count
  FAIL                 anything else (the run stops and is reported)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_finite_shot', 'parts')
TAGS = ['rad-dino_q64_brule_s0', 'medsiglip-v2_q64_brule_s0']
KEYS = ['arm', 'shots', 'rep']
NOISE = {'q_exact': (0.0028, 0.00025), 'rbf_cv': (0.0203, 0.0088), 'rbf_bal': (0.0, 0.00017),
         'q_shots_psd': (0.0028, 0.00025), 'q_shots_raw': (0.0028, 0.00025)}


def main(new_dir, out, stored=STORED):
    rows, worst = [], 'IDENTICAL'
    print(f'reference parts: {stored}; new parts: {new_dir}', flush=True)
    for tag in TAGS:
        for kind in ['S', 'K']:
            fn = f'{kind}_{tag}.csv'
            a = pd.read_csv(os.path.join(stored, fn), dtype={'beta_name': str})
            b = pd.read_csv(os.path.join(new_dir, fn), dtype={'beta_name': str})
            if kind == 'S':
                m = a.merge(b, on=KEYS, suffixes=('_stored', '_new'), how='outer', indicator=True)
                n_unmatched = int((m['_merge'] != 'both').sum())
                num = [c for c in a.columns if c not in KEYS and pd.api.types.is_numeric_dtype(a[c])]
                dmax = {c: float(np.nanmax(np.abs(m[c + '_stored'].to_numpy(float) - m[c + '_new'].to_numpy(float))))
                        for c in num}
                hyp_diff = int((m['hyperparams_stored'].fillna('') != m['hyperparams_new'].fillna('')).sum())
                ident = n_unmatched == 0 and hyp_diff == 0 and max(dmax.values()) <= 1e-9
                within = n_unmatched == 0
                detail = []
                for arm, (tf1, tauc) in NOISE.items():
                    x = m[m.arm == arm]
                    g = x.groupby('shots')[['test_f1_stored', 'test_f1_new', 'test_auc_stored', 'test_auc_new']].mean()
                    df1 = float((g.test_f1_stored - g.test_f1_new).abs().max())
                    dauc = float((g.test_auc_stored - g.test_auc_new).abs().max())
                    n_rows_diff = int(((x.test_f1_stored - x.test_f1_new).abs() > 1e-9).sum())
                    within = within and df1 <= tf1 + 1e-12 and dauc <= tauc + 1e-12
                    detail.append((arm, len(x), n_rows_diff, df1, dauc))
                    rows.append({'file': fn, 'arm': arm, 'rows': len(x), 'rows_with_other_f1': n_rows_diff,
                                 'max_abs_diff_f1_mean_per_shot_count': df1, 'max_abs_diff_auc_mean_per_shot_count': dauc,
                                 'bound_f1': tf1, 'bound_auc': tauc})
                verdict = 'IDENTICAL' if ident else ('WITHIN_STORED_NOISE' if within else 'FAIL')
                print(f'{fn}: rows stored {len(a)} new {len(b)} unmatched {n_unmatched}; hyperparameter strings that differ '
                      f'{hyp_diff}; largest absolute difference over all numeric columns {max(dmax.values()):.3e} '
                      f'(column {max(dmax, key=dmax.get)}) -> {verdict}', flush=True)
                for arm, n, nd, df1, dauc in detail:
                    print(f'   {arm}: {n} rows, {nd} with another F1; largest difference of the per-shot-count mean: '
                          f'F1 {df1:.3e}, AUC {dauc:.3e}', flush=True)
            else:
                num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and c != 't_kernel_s']
                d = {c: abs(float(a[c].iloc[0]) - float(b[c].iloc[0])) for c in num}
                rel = {c: d[c] / max(abs(float(a[c].iloc[0])), 1e-300) for c in num}
                ident = max(d.values()) <= 1e-9
                within = max(rel.values()) <= 1e-6
                verdict = 'IDENTICAL' if ident else ('WITHIN_STORED_NOISE' if within else 'FAIL')
                print(f'{fn}: {len(num)} kernel summaries, largest absolute difference {max(d.values()):.3e} '
                      f'(column {max(d, key=d.get)}), largest relative difference {max(rel.values()):.3e} -> {verdict}',
                      flush=True)
                rows.append({'file': fn, 'arm': 'kernel summaries', 'rows': 1, 'rows_with_other_f1': np.nan,
                             'max_abs_diff_f1_mean_per_shot_count': max(d.values()),
                             'max_abs_diff_auc_mean_per_shot_count': max(rel.values()), 'bound_f1': 1e-9, 'bound_auc': 1e-6})
            rows[-1]['verdict_file'] = verdict
            order = ['IDENTICAL', 'WITHIN_STORED_NOISE', 'FAIL']
            worst = order[max(order.index(worst), order.index(verdict))]
    print(f'SMOKE REPRODUCTION VERDICT: {worst}', flush=True)
    if out:
        pd.DataFrame(rows).to_csv(out, index=False, float_format='%.6g')
    return 0 if worst != 'FAIL' else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--stored', default=STORED,
                    help='reference parts; default: the stored parts of results/2026-11_finite_shot. For the same-node check: '
                         'the output of the untouched stored worker run in the same job (fsl_ab_stored.py)')
    ap.add_argument('--strict', action='store_true', help='exit 0 only for IDENTICAL (the same-node check)')
    a = ap.parse_args()
    rc = main(a.new, a.out, a.stored)
    if a.strict and rc == 0:
        import csv
        with open(a.out, newline='') as f:
            rc = 0 if all(r['verdict_file'] in ('IDENTICAL', '') for r in csv.DictReader(f)) else 1
    sys.exit(rc)
