#!/usr/bin/env python
"""
qrp_check_stored.py -- results/2026-11_candidate_leads_new_data: the pipeline check, before any new data is used.

Reads the output files of the check jobs (qrp_jobs.py check: modes stored and stored_as_draw, stored seeds only) and
compares every arm of every unit with the stored part file of the source run:
  run_b.py         results/2026-11_method_hybrid_kernels_pqk/parts_b, parts_b02 (tables c2, c2c, c3, h2, b02)
  run_c7m.py       .../parts_c7m (control H2)
  run_b_public.py  .../parts_b01 (table b01)
  fs_run.py        results/2026-11_finite_shot_large_q/per_seed.csv (tracked, 8 significant digits)
mode stored: the unmodified source functions, called by qrp_run.py.  mode stored_as_draw: the same stored split handed to
the data replacement of this folder (loader and split replaced), which must change nothing.

  python qrp_check_stored.py --parts work/qrp_candidates/parts --out qrp_pipeline_check.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import qrp_common as Q

NUM = ['f1', 'auc', 'acc', 'npp', 'cv_f1', 'cv_auc', 'f1_cvthr', 'f1_Ccv', 'auc_Ccv', 'C_chosen']


def stored_rows(u, src):
    lab = u['label'].replace(' ', '_')
    if u['family'] == 'fs':
        p = os.path.join(Q.FSL, 'per_seed.csv')
        s = pd.read_csv(p)
        s = s[(s.model == u['model']) & (s.q.astype(str) == str(u['q'])) & (s.seed == u['d']) & (s.shots == 0)]
        return p, s.rename(columns={'arm': 'method', 'test_f1': 'f1', 'test_auc': 'auc'})[['method', 'f1', 'auc']], 5e-9
    if src == 'run_c7m':
        p = os.path.join(Q.SRC, 'parts_c7m', f"res_{u['model']}_q{u['q']}_{lab}_n{u['ntrain_arg']}_d{u['sub']}_s{u['d']}.csv")
    elif u['family'] == 'pub':
        p = os.path.join(Q.SRC, 'parts_b01', f"res_{u['model']}_q{u['q']}_{lab}_none_n0_d0_s{u['d']}.csv")
    else:
        folder = 'parts_b02' if (u['q'] >= 64 and u['label'] != 'insurance') else 'parts_b'
        p = os.path.join(Q.SRC, folder, f"res_{u['model']}_q{u['q']}_{lab}_none_n{u['ntrain_arg']}_d{u['sub']}_s{u['d']}.csv")
    if not os.path.exists(p):
        return p, None, 0.0
    return p, pd.read_csv(p), 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(Q.WORK, 'parts'))
    ap.add_argument('--out', default=os.path.join(Q.HERE, 'qrp_pipeline_check.csv'))
    a = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(a.parts, 'chk_*.csv')))
    new = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    rows = []
    for key, g in new.groupby(['mode', 'family', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd', 'src'], sort=False):
        u = dict(zip(['mode', 'family', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd', 'src'], key))
        p, st, tol = stored_rows(u, u['src'])
        r = {'mode': u['mode'], 'source_script': {'run_b': 'run_b.py' if u['family'] == 'b' else 'run_b_public.py', 'run_c7m': 'run_c7m.py', 'fs_run': 'fs_run.py (through fsl_run.py)'}[u['src']],
             'encoder_or_data': u['model'], 'q': u['q'], 'label': u['label'], 'training_rows_argument': u['ntrain_arg'], 'training_subsample': u['sub'], 'stored_seed': u['d'],
             'stored_file': os.path.relpath(p, Q.RES), 'arms_here': int(g.method.nunique())}
        if st is None:
            r.update({'arms_stored': 0, 'note': 'no stored part file'})
            rows.append(r)
            continue
        m = g.merge(st, on='method', how='outer', suffixes=('', '_stored'), indicator=True)
        both = m[m._merge == 'both']
        r.update({'arms_stored': int(st.method.nunique()), 'arms_compared': int(len(both)), 'arms_only_here': int((m._merge == 'left_only').sum()), 'arms_only_stored': int((m._merge == 'right_only').sum())})
        dmax, one_side = {}, 0
        for c in NUM:
            if c in g.columns and f'{c}_stored' in both.columns:
                x, y = pd.to_numeric(both[c], errors='coerce'), pd.to_numeric(both[f'{c}_stored'], errors='coerce')
                ok = x.notna() & y.notna()
                one_side += int((x.isna() != y.isna()).sum())
                dmax[c] = float(np.abs(x[ok] - y[ok]).max()) if ok.any() else 0.0
        eq = (np.abs(both['f1'] - both['f1_stored']) <= tol) & (np.abs(both['auc'] - both['auc_stored']) <= tol)
        r.update({'tolerance': tol, 'arms_with_f1_and_auc_equal_to_stored': int(eq.sum()), 'largest_abs_difference_f1': dmax.get('f1', np.nan), 'largest_abs_difference_auc': dmax.get('auc', np.nan),
                  'largest_abs_difference_other_columns': float(max([v for k, v in dmax.items() if k not in ('f1', 'auc')], default=0.0)),
                  'values_present_on_one_side_only': one_side, 'arms_not_equal': '; '.join(sorted(both.method[~eq])), 'wall_seconds': float(g.wall_s.iloc[0]), 'node': str(g.host.iloc[0])})
        if 'detail_stored' in both.columns:
            r['arms_with_the_same_detail_column'] = int((both['detail'].fillna('').astype(str) == both['detail_stored'].fillna('').astype(str)).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(a.out, index=False)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 60)
    print(t.drop(columns=['stored_file']).to_string(index=False))


if __name__ == '__main__':
    main()
