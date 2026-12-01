#!/usr/bin/env python
"""
nza_smoke_check.py -- results/2026-11_noise_v3_all_rows: smoke reproduction of stored numbers.
Stored 400-row cells at 8 qubits (seed 0, both encoders) are run again through nza_run.py with --rows 400 and
the base level only; their part files are compared here with the stored part files of
results/2026-11_noise_v3 (work directory /orcd/pool/005/sebasmos/qnz_noise_v3_work/parts, checksums in the
tracked parts_checksums.md5).  Prints and writes aggregates only (largest differences).

  python nza_smoke_check.py --new <dir with the new parts> --tags rad-dino_q8_s0,medsiglip-448_q8_s0 [--out file.csv]

Verdict per file, fixed before the comparison was run:
  IDENTICAL            every compared number equal to 1e-9
  WITHIN_STORED_NOISE  not identical, but inside the run-to-run differences already reported for a rerun of this
                       code family on other nodes (results/2026-11_finite_shot/REPRODUCE.md; the noise_v3
                       REPRODUCE.md names the same cause and gives no number): quantum arms F1 0.0028 and AUC
                       0.00025 on the mean over the replicates of an arm, tuned RBF F1 0.0203 and AUC 0.0088,
                       C = 1 classical arms F1 0 and AUC 0.00017; kernel summaries to a relative 1e-6
  FAIL                 anything else (the run stops and is reported)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

STORED = '/orcd/pool/005/sebasmos/qnz_noise_v3_work/parts'
KEYS = ['arm', 'level', 'mode', 'proj', 'rep']
ORDER = ['IDENTICAL', 'WITHIN_STORED_NOISE', 'FAIL']


def bound(arm):
    if arm == 'q':
        return 0.0028, 0.00025
    if arm == 'rbf_cv':
        return 0.0203, 0.0088
    return 0.0, 0.00017


def main(new_dir, tags, out, STORED=STORED):
    rows, worst = [], 'IDENTICAL'
    print(f'reference parts: {STORED}; new parts: {new_dir}', flush=True)
    for tag in tags:
        a = pd.read_csv(os.path.join(STORED, f'M_{tag}.csv'))
        b = pd.read_csv(os.path.join(new_dir, f'M_{tag}.csv'))
        levels = sorted(set(b.level))
        a = a[a.level.isin(levels)]
        m = a.merge(b, on=KEYS, suffixes=('_stored', '_new'), how='outer', indicator=True)
        n_unmatched = int((m['_merge'] != 'both').sum())
        num = [c for c in a.columns if c not in KEYS and pd.api.types.is_numeric_dtype(a[c])]
        dmax = {}
        for c in num:
            d = np.abs(m[c + '_stored'].to_numpy(float) - m[c + '_new'].to_numpy(float))
            dmax[c] = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
        hyp = int((m['hyperparams_stored'].fillna('') != m['hyperparams_new'].fillna('')).sum())
        ident = n_unmatched == 0 and hyp == 0 and max(dmax.values()) <= 1e-9
        within = n_unmatched == 0
        print(f'M_{tag}.csv: levels compared {levels}; rows stored {len(a)} new {len(b)} unmatched {n_unmatched}; '
              f'hyperparameter strings that differ {hyp}; largest absolute difference over all numeric columns '
              f'{max(dmax.values()):.3e} (column {max(dmax, key=dmax.get)})', flush=True)
        for (arm, level, mode, proj), x in m.groupby(['arm', 'level', 'mode', 'proj'], sort=False):
            tf1, tauc = bound(arm)
            df1 = abs(float(x.test_f1_stored.mean() - x.test_f1_new.mean()))
            dauc = abs(float(x.test_auc_stored.mean() - x.test_auc_new.mean()))
            nd = int(((x.test_f1_stored - x.test_f1_new).abs() > 1e-9).sum())
            within = within and df1 <= tf1 + 1e-12 and dauc <= tauc + 1e-12
            rows.append({'file': f'M_{tag}.csv', 'arm': arm, 'level': level, 'mode': mode, 'proj': proj, 'rows': len(x),
                         'rows_with_other_f1': nd, 'abs_diff_f1_mean': df1, 'abs_diff_auc_mean': dauc,
                         'bound_f1': tf1, 'bound_auc': tauc})
            print(f'   {arm} {level} {mode} {proj}: {len(x)} rows, {nd} with another F1; difference of the mean F1 '
                  f'{df1:.3e}, AUC {dauc:.3e}', flush=True)
        v_m = 'IDENTICAL' if ident else ('WITHIN_STORED_NOISE' if within else 'FAIL')
        print(f'   -> {v_m}', flush=True)
        ka = pd.read_csv(os.path.join(STORED, f'K_{tag}.csv'))
        kb = pd.read_csv(os.path.join(new_dir, f'K_{tag}.csv'))
        ka = ka[ka.level.isin(set(kb.level))]
        km = ka.merge(kb, on='level', suffixes=('_stored', '_new'))
        knum = [c for c in ka.columns if pd.api.types.is_numeric_dtype(ka[c]) and c not in ('sim_sec_per_1000_pairs', 'threads')]
        kd, kr = {}, {}
        for c in knum:
            s, n = km[c + '_stored'].to_numpy(float), km[c + '_new'].to_numpy(float)
            d = np.abs(s - n)
            kd[c] = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
            r = d / np.maximum(np.abs(s), 1e-12)
            kr[c] = float(np.nanmax(r)) if np.isfinite(r).any() else 0.0
        v_k = 'IDENTICAL' if (len(km) == len(kb) and max(kd.values()) <= 1e-9) else (
            'WITHIN_STORED_NOISE' if (len(km) == len(kb) and min(max(kd.values()), max(kr.values())) <= 1e-6) else 'FAIL')
        print(f'K_{tag}.csv: {len(km)} levels, {len(knum)} kernel summaries each; largest absolute difference '
              f'{max(kd.values()):.3e} (column {max(kd, key=kd.get)}), largest relative difference {max(kr.values()):.3e} '
              f'-> {v_k}', flush=True)
        rows.append({'file': f'K_{tag}.csv', 'arm': 'kernel summaries', 'level': '+'.join(km.level), 'mode': '', 'proj': '',
                     'rows': len(km), 'rows_with_other_f1': np.nan, 'abs_diff_f1_mean': max(kd.values()),
                     'abs_diff_auc_mean': max(kr.values()), 'bound_f1': 1e-9, 'bound_auc': 1e-6})
        for v in (v_m, v_k):
            worst = ORDER[max(ORDER.index(worst), ORDER.index(v))]
    print(f'SMOKE REPRODUCTION VERDICT: {worst}', flush=True)
    if out:
        pd.DataFrame(rows).to_csv(out, index=False, float_format='%.6g')
    return worst


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', required=True)
    ap.add_argument('--tags', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--stored', default=STORED,
                    help='reference parts; default: the stored parts of results/2026-11_noise_v3. For the same-node check: '
                         'the parts written by the untouched stored nz_run.py in the same job')
    ap.add_argument('--strict', action='store_true', help='exit 0 only for IDENTICAL (the same-node check)')
    a = ap.parse_args()
    v = main(a.new, a.tags.split(','), a.out, a.stored)
    sys.exit(0 if (v == 'IDENTICAL' or (v == 'WITHIN_STORED_NOISE' and not a.strict)) else 1)
