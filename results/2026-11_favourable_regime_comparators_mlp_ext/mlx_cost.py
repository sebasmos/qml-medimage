#!/usr/bin/env python
"""
mlx_cost.py -- results/2026-11_favourable_regime_comparators_mlp_ext: what a stage 4 of the perceptron ladder
would cost, computed BEFORE the runbook of this folder is fixed (RUNBOOK.md, sections 3 and 5).

  python mlx_cost.py --profile DIR --out .

Inputs: the stored part files of results/2026-11_favourable_regime_comparators_mlp (per unit, the seconds and the
epochs of every stored fit; read only), the grid of stage 4 by the rule (mlx_grid.py) and the timings of
mlx_profile.py (seconds and epochs only).  No accuracy is read from the profile; the stored CV tables are read
for their timing columns only.  Writes cost_stage4.csv, profile_summary.csv and cost_stage4.json.

How the cost is estimated.  Every fit of the stage 4 grid has to be run from its start to a patience of 800
epochs, because a stored fit cannot be continued (no weights are stored).
  - A fit that exists in the stored run (carried to patience 400 at stage 3) took `fit_sec` seconds and `ep`
    epochs.  To patience 800 it needs at least ep + 400 epochs (lower bound: no further improvement of the
    validation accuracy after the stored stop).  The profile gives the measured number of further epochs.
  - A fit of the two new networks is taken as the fit of the largest stored network of the same shape (wide or
    deep) at the same alpha and learning rate, times the measured ratio of the seconds per epoch.
  - CPU hours = fit seconds / 3600 / (share of the allocated CPU time that stage 3 spent inside fits), so the
    number is comparable with the 16-CPU allocation of the stored stage 3.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx_grid as X  # noqa: E402  (extends the ladders of the stored qcp_grid)

G = X.G
CEILING_CPU_HOURS = 3000.0
TWIN = {'1280-640': '1024-512', '640-320-160': '512-256-128'}        # new network -> largest stored network of the same shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    s4 = X.stage4()
    lists4 = s4['lists_stage4']
    traj4 = G.trajectories(lists4)
    stored = json.load(open(os.path.join(X.MLP, 'stage_grids.json')))
    traj3 = G.trajectories(stored['stages']['3']['pca'])

    # ---- profile: seconds per epoch of new against stored networks, epochs to patience 800 against 400
    pf = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.profile, 'stage4_*.csv')))], ignore_index=True)
    pf['sec_per_epoch'] = pf.sec / pf.epochs_pat800
    pf['extra_epochs'] = pf.epochs_pat800 - pf.epochs_pat400
    keys = ['unit', 'alpha', 'lr', 'fold']
    rho, summ = {}, []
    for new, old in TWIN.items():
        m = pf[pf.net == new].merge(pf[pf.net == old], on=keys, suffixes=('_new', '_old'))
        r = (m.sec_per_epoch_new / m.sec_per_epoch_old)
        rho[new] = float(r.median())
        summ.append({'quantity': f'seconds per epoch, {new} over {old}, same unit, setting, fold and node', 'n_fits': int(len(m)),
                     'median': float(r.median()), 'min': float(r.min()), 'max': float(r.max())})
    for net, g in pf.groupby('net', sort=False):
        summ.append({'quantity': f'seconds of one fit to patience 800, {net}', 'n_fits': int(len(g)), 'median': float(g.sec.median()),
                     'min': float(g.sec.min()), 'max': float(g.sec.max())})
        summ.append({'quantity': f'epochs to patience 800, {net}', 'n_fits': int(len(g)), 'median': float(g.epochs_pat800.median()),
                     'min': float(g.epochs_pat800.min()), 'max': float(g.epochs_pat800.max())})
        summ.append({'quantity': f'further epochs from patience 400 to 800, {net}', 'n_fits': int(len(g)), 'median': float(g.extra_epochs.median()),
                     'min': float(g.extra_epochs.min()), 'max': float(g.extra_epochs.max())})
        summ.append({'quantity': f'fits at the epoch limit of 20,000 at patience 800, {net}', 'n_fits': int(len(g)),
                     'median': float(g.at_epoch_limit_pat800.sum()), 'min': np.nan, 'max': np.nan})
    old = pf[pf.net.isin(list(TWIN.values()))]
    extra_mean = float(old.extra_epochs.mean())
    lg = sorted(glob.glob(os.path.join(a.profile, 'largest_*.csv')))
    if lg:
        pl = pd.concat([pd.read_csv(f) for f in lg], ignore_index=True)
        for net, g in pl.groupby('net', sort=False):
            summ.append({'quantity': f'seconds of one fit to patience 3200, {net} (largest network of the extended ladder)', 'n_fits': int(len(g)),
                         'median': float(g.sec.median()), 'min': float(g.sec.min()), 'max': float(g.sec.max())})
            summ.append({'quantity': f'epochs to patience 3200, {net}', 'n_fits': int(len(g)), 'median': float(g.epochs_pat3200.median()),
                         'min': float(g.epochs_pat3200.min()), 'max': float(g.epochs_pat3200.max())})
            summ.append({'quantity': f'fits at the epoch limit of 20,000 at patience 3200, {net}', 'n_fits': int(len(g)),
                         'median': float(g.at_epoch_limit_pat3200.sum()), 'min': np.nan, 'max': np.nan})
    summ.append({'quantity': 'units and nodes of the profile', 'n_fits': int(len(pf)), 'median': float(pf.unit.nunique()), 'min': float(pf.host.nunique()), 'max': np.nan})
    pd.DataFrame(summ).to_csv(os.path.join(a.out, 'profile_summary.csv'), index=False)

    # ---- stored run: seconds and epochs of every stage 3 fit, per unit
    tot = {'s3_fit_sec': 0.0, 's4_old_low': 0.0, 's4_old_prof': 0.0, 's4_new_low': 0.0, 's4_new_prof': 0.0}
    alloc_sec, fit_sec_onego, n_onego, n_units = 0.0, 0.0, 0, 0
    stage3_alloc_all = 0.0
    for f in sorted(glob.glob(os.path.join(X.STORED_PARTS, 'cv', '*_pca.csv'))):
        name = os.path.basename(f)[:-len('_pca.csv')]
        cv = pd.read_csv(f, dtype={'net': str, 'key': str}, usecols=['key', 'stage', 'alpha', 'net', 'lr', 'pat', 'ep_mean', 'fit_sec'])
        p400 = cv[cv.pat == 400].set_index('key')
        k3 = pd.read_csv(os.path.join(X.STORED_PARTS, 'unit', f'{name}_k3.csv'), usecols=['sec_stage', 'pca_n_new_fits_per_fold']).iloc[0]
        s3 = sum(float(p400.loc[G.key(*t, 400), 'fit_sec']) for t in traj3)
        tot['s3_fit_sec'] += s3
        stage3_alloc_all += 16.0 * float(k3.sec_stage)
        if int(k3.pca_n_new_fits_per_fold) == len(traj3):          # stage 3 of this unit ran in one job: its wall time covers all its fits
            alloc_sec += 16.0 * float(k3.sec_stage)
            fit_sec_onego += s3
            n_onego += 1
        for t in traj4:
            net = G.net_str(t[1])
            src = G.key(t[0], G.net_tuple(TWIN[net]), t[2], 400) if net in TWIN else G.key(*t, 400)
            r = p400.loc[src]
            sec, ep = float(r.fit_sec), float(r.ep_mean)
            low, prof = sec * (ep + 400.0) / ep, sec * (ep + extra_mean) / ep
            if net in TWIN:
                tot['s4_new_low'] += low * rho[net]
                tot['s4_new_prof'] += prof * rho[net]
            else:
                tot['s4_old_low'] += low
                tot['s4_old_prof'] += prof
        n_units += 1
    assert n_units == X.N_UNITS
    u = fit_sec_onego / alloc_sec                                   # share of the allocated CPU time spent inside fits at stage 3
    h = lambda s: s / 3600.0 / u
    rows = [
        {'item': 'stored stage 3, as stored (16 CPUs x the stored wall time of the stage; for a unit that was run in two parts this is the last part only)',
         'fits_per_fold': len(traj3), 'cpu_hours_lower_bound': stage3_alloc_all / 3600.0, 'cpu_hours_with_profile_epochs': stage3_alloc_all / 3600.0},
        {'item': 'stored stage 3, from the stored seconds of all its fits (same method as the rows below)', 'fits_per_fold': len(traj3),
         'cpu_hours_lower_bound': h(tot['s3_fit_sec']), 'cpu_hours_with_profile_epochs': h(tot['s3_fit_sec'])},
        {'item': 'stage 4, fits that exist in the stored run, run again to patience 800', 'fits_per_fold': len(traj4) - s4['n_fits_per_fold_new_networks'],
         'cpu_hours_lower_bound': h(tot['s4_old_low']), 'cpu_hours_with_profile_epochs': h(tot['s4_old_prof'])},
        {'item': 'stage 4, fits of the two new networks (1280, 640) and (640, 320, 160)', 'fits_per_fold': s4['n_fits_per_fold_new_networks'],
         'cpu_hours_lower_bound': h(tot['s4_new_low']), 'cpu_hours_with_profile_epochs': h(tot['s4_new_prof'])},
        {'item': 'stage 4, total', 'fits_per_fold': len(traj4), 'cpu_hours_lower_bound': h(tot['s4_old_low'] + tot['s4_new_low']),
         'cpu_hours_with_profile_epochs': h(tot['s4_old_prof'] + tot['s4_new_prof'])},
    ]
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'cost_stage4.csv'), index=False)
    total_low = rows[-1]['cpu_hours_lower_bound']
    res = {'stage4': s4, 'ceiling_cpu_hours': CEILING_CPU_HOURS, 'stage4_cpu_hours_lower_bound': total_low,
           'stage4_cpu_hours_with_profile_epochs': rows[-1]['cpu_hours_with_profile_epochs'],
           'stage4_over_the_ceiling': bool(total_low > CEILING_CPU_HOURS), 'ratio_lower_bound_to_ceiling': total_low / CEILING_CPU_HOURS,
           'share_of_allocated_cpu_time_inside_fits_at_stage3': u, 'units_whose_stage3_ran_in_one_job': n_onego,
           'stored_stage3_cpu_hours_as_stored': stage3_alloc_all / 3600.0, 'stored_stage3_cpu_hours_from_the_seconds_of_all_its_fits': h(tot['s3_fit_sec']),
           'seconds_per_epoch_ratio_new_over_stored': rho, 'mean_further_epochs_400_to_800_in_the_profile': extra_mean,
           'profile_fits': int(len(pf)), 'profile_units': sorted(pf.unit.unique().tolist()), 'profile_hosts': int(pf.host.nunique())}
    with open(os.path.join(a.out, 'cost_stage4.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == '__main__':
    main()
