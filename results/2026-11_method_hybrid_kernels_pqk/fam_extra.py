#!/usr/bin/env python
"""fam_extra.py -- two small tables for the README section F1 (run after `python run_entangling_tfi.py aggregate`):
  fam_geo.csv   mean concentration and geometry of the training Gram per encoder, q and kernel (from parts_fam/geo_*.csv)
  fam_misc.csv  the largest discarded weight of the matrix-product-state simulation over all runs, and the largest difference of the classical baselines (rbf_scale, linear, rbf_cv) to those of C4 (parts_ent/) on the same cells.
Aggregates only (PhysioNet DUA)."""
import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_fam', 'geo_*.csv')))], ignore_index=True)
gcols = [c for c in ['off_mean', 'off_std', 'frac_below_1e-3', 'log10_median_raw', 'frac_raw_below_1e-16', 'frac_raw_below_1e-30', 'eff_rank', 'cka', 'g_rbf_to_k', 'g_k_to_rbf'] if c in geo.columns]
geo.groupby(['model', 'q', 'kernel'])[gcols].mean().reset_index().to_csv(os.path.join(HERE, 'fam_geo.csv'), index=False)
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_fam', 'res_*.csv')))], ignore_index=True)
disc = max(float(json.loads(s).get('discarded_weight', 0.0)) for s in res.detail.dropna() if 'discarded_weight' in s)
diffs = []
for f in sorted(glob.glob(os.path.join(HERE, 'parts_fam', 'res_*.csv'))):
    g = os.path.join(HERE, 'parts_ent', os.path.basename(f))
    if not os.path.exists(g):
        continue
    a, b = pd.read_csv(f), pd.read_csv(g)
    for m in ('rbf_scale', 'linear', 'rbf_cv'):
        diffs.append(abs(float(a[a.method == m].auc.iloc[0]) - float(b[b.method == m].auc.iloc[0])))
pd.DataFrame([dict(max_discarded_weight=disc, max_baseline_diff_c4=max(diffs), n_baseline_comparisons=len(diffs), n_runs=res.groupby(['model', 'q', 'seed']).ngroups)]).to_csv(os.path.join(HERE, 'fam_misc.csv'), index=False)
print('wrote fam_geo.csv and fam_misc.csv; max discarded weight', disc, '; max baseline difference to C4', max(diffs), 'over', len(diffs), 'comparisons')
