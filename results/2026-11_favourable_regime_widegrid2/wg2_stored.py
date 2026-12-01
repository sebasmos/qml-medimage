#!/usr/bin/env python
"""
wg2_stored.py -- results/2026-11_favourable_regime_widegrid2, part A: a second reading of the stored
aggregates of results/2026-11_favourable_regime_widegrid (per_seed.csv, the 1,000 part files
concatenated; read only).  No model is fitted.  No per-row data is read or written.  No git.

  python wg2_stored.py [--src ../2026-11_favourable_regime_widegrid/per_seed.csv] [--out .]

Writes
  stored_cv_by_C.csv       mean 5-fold CV accuracy at each C (RBF SVM: best over the twelve gamma), per map and encoder
  stored_plateau.csv       how flat the CV accuracy is at the upper end of the C grid, per map and encoder
  stored_lead_subsets.csv  lead of the quantum kernel at stage 4 in all units, and in the units whose tuned RBF SVM
                           pick is interior, at an edge, not stopped by the iteration cap, stopped by it
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WG = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime_widegrid')
_spec = importlib.util.spec_from_file_location('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))
wga = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wga)

MODELS = ['medsiglip-448-v2', 'rad-dino']
K = 4


def parse(s):
    return {float(a.split('=')[0]): float(a.split('=')[1]) for a in str(s).split(';')}


def by_C_tables(df, k=K, arms=('rbf', 'q')):
    """Long table: one row per unit, arm and C with the CV accuracy, the capped CV fits and whether C is the pick."""
    rows = []
    for _, r in df.iterrows():
        for arm in arms:
            cv = parse(r[f'{arm}_cv_by_C'])
            cap = [int(x) for x in str(r[f'{arm}_cv_capped_by_C']).split(';')]
            for (C, v), nc in zip(sorted(cv.items()), cap):
                rows.append({'model': r.model, 'variant': r.variant, 'q': r.q, 'seed': r.seed, 'arm': arm, 'C': C, 'cv_acc': v,
                             'n_capped': nc, 'is_pick': int(np.isclose(np.log10(C), np.log10(r[f'k{k}_{arm}_C'])))})
    return pd.DataFrame(rows)


def cv_by_C(long, fits_per_C):
    out = []
    for v in sorted(long.variant.unique()):
        for m in ['both encoders'] + MODELS:
            g = long[(long.variant == v)] if m == 'both encoders' else long[(long.variant == v) & (long.model == m)]
            for (arm, C), h in g.groupby(['arm', 'C']):
                out.append({'variant': v, 'model': m, 'arm': arm, 'C': C, 'n_units': int(len(h)),
                            'mean_cv_acc': float(h.cv_acc.mean()), 'sd_cv_acc': float(h.cv_acc.std(ddof=1)),
                            'share_units_pick_at_this_C': float(h.is_pick.mean()),
                            'share_cv_fits_capped': float(h.n_capped.sum() / (len(h) * fits_per_C[arm])),
                            'share_units_with_a_capped_cv_fit': float((h.n_capped > 0).mean())})
    return pd.DataFrame(out)


def plateau(long, top_Cs, wide_Cs, k=K):
    """Flatness of the RBF CV accuracy at the upper end of the C grid."""
    out = []
    g0 = long[long.arm == 'rbf']
    for v in sorted(g0.variant.unique()):
        for m in ['both encoders'] + MODELS:
            g = g0[g0.variant == v] if m == 'both encoders' else g0[(g0.variant == v) & (g0.model == m)]
            if not len(g):
                continue
            w = g.pivot_table(index=['model', 'q', 'seed'], columns='C', values='cv_acc')
            mean_C = w.mean(axis=0)
            top = mean_C[top_Cs]
            wide = mean_C[wide_Cs]
            Cmax = max(w.columns)
            interior = [c for c in w.columns if c not in (min(w.columns), Cmax)]
            gain = w[Cmax] - w[interior].max(axis=1)          # unit level: top C against the best interior C
            pick = g[g.is_pick == 1].set_index(['model', 'q', 'seed']).C
            at_top = pick.reindex(w.index) == Cmax
            r = {'variant': v, 'model': m, 'n_units': int(len(w)), 'top_three_C': ';'.join(f'{c:g}' for c in top_Cs)}
            for c in top_Cs:
                r[f'mean_cv_acc_C_{c:g}'] = float(top[c])
            r.update({'range_mean_cv_acc_top_three_C': float(top.max() - top.min()),
                      'C_of_highest_mean_cv_acc': float(mean_C.idxmax()), 'highest_mean_cv_acc': float(mean_C.max()),
                      'wide_range_C': f'{min(wide_Cs):g} to {max(wide_Cs):g}', 'range_mean_cv_acc_wide_range': float(wide.max() - wide.min()),
                      'share_units_pick_at_top_C': float(at_top.mean()),
                      'mean_cv_gain_top_C_over_best_interior_C_all_units': float(gain.mean()),
                      'mean_cv_gain_top_C_over_best_interior_C_units_picking_top_C': float(gain[at_top].mean()) if at_top.any() else np.nan,
                      'max_cv_gain_top_C_over_best_interior_C': float(gain.max())})
            out.append(r)
    return pd.DataFrame(out)


def subsets(df, k, comparators, edge_cols, cap_col):
    """Lead (test accuracy, quantum minus comparator, both at stage k) in subsets of units defined by the RBF pick."""
    d = df.copy()
    d['edge'] = (d[edge_cols].sum(axis=1) > 0).astype(int)
    d['capped'] = (d[cap_col] > 0).astype(int)
    defs = {'all units': np.ones(len(d), bool),
            'RBF pick interior': (d.edge == 0).to_numpy(), 'RBF pick at an edge': (d.edge == 1).to_numpy(),
            'scored RBF fit not capped': (d.capped == 0).to_numpy(), 'scored RBF fit capped': (d.capped == 1).to_numpy(),
            'interior and not capped': ((d.edge == 0) & (d.capped == 0)).to_numpy(),
            'at an edge or capped': ((d.edge == 1) | (d.capped == 1)).to_numpy()}
    out = []
    for v in sorted(d.variant.unique()):
        for m in MODELS:
            for cname, cpre in comparators.items():
                base = None
                for sname, mask in defs.items():
                    g = d[mask & (d.variant == v).to_numpy() & (d.model == m).to_numpy()]
                    r = {'stage': k, 'variant': v, 'model': m, 'comparator': cname, 'subset': sname, 'n_units': int(len(g)),
                         'n_seeds_with_a_unit': int(g.seed.nunique())}
                    if len(g):
                        lead = g[f'k{k}_q_acc'] - g[f'k{k}_{cpre}_acc']
                        ps = lead.groupby(g.seed).mean()
                        r.update({'quantum_acc': float(g[f'k{k}_q_acc'].mean()), 'comparator_acc': float(g[f'k{k}_{cpre}_acc'].mean()),
                                  'lead_mean_over_units': float(lead.mean()), 'lead_sd_over_units': float(lead.std(ddof=1)) if len(g) > 1 else np.nan,
                                  'share_units_quantum_ahead': float((lead > 0).mean()), 'share_units_quantum_behind': float((lead < 0).mean()),
                                  'lead_mean_over_seed_means': float(ps.mean()),
                                  'p_signflip_seed_means_unadjusted': wga.signflip_two_sided(ps.to_numpy()) if len(ps) >= 6 else np.nan})
                        if sname == 'all units':
                            base = r['lead_mean_over_units']
                        r['lead_minus_lead_all_units'] = r['lead_mean_over_units'] - base
                    out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(WG, 'per_seed.csv'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    df = pd.read_csv(a.src)
    assert len(df) == 1000 and (df.degenerate == 0).all()
    long = by_C_tables(df)
    Cs = sorted(long.C.unique())
    n_gamma = 4 + 2 * K
    cv = cv_by_C(long, {'rbf': 5 * n_gamma, 'q': 5})
    cv.to_csv(os.path.join(a.out, 'stored_cv_by_C.csv'), index=False)
    pl = plateau(long, Cs[-3:], [c for c in Cs if c >= 100.0])
    pl.to_csv(os.path.join(a.out, 'stored_plateau.csv'), index=False)
    sub = subsets(df, K, {'rbf_tuned': 'rbf', 'bestpooled': 'bestpooled'},
                  [f'k{K}_rbf_C_lo', f'k{K}_rbf_C_hi', f'k{K}_rbf_gamma_lo', f'k{K}_rbf_gamma_hi'], f'k{K}_rbf_pick_capped')
    sub.to_csv(os.path.join(a.out, 'stored_lead_subsets.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(cv[(cv.variant == 'bsp_r2') & (cv.model == 'both encoders') & (cv.arm == 'rbf')][['C', 'mean_cv_acc', 'share_units_pick_at_this_C', 'share_cv_fits_capped']].to_string(index=False))
    print(pl[pl.variant == 'bsp_r2'].T.to_string())
    print(sub[(sub.variant == 'bsp_r2')][['model', 'comparator', 'subset', 'n_units', 'quantum_acc', 'comparator_acc', 'lead_mean_over_units', 'share_units_quantum_ahead', 'lead_minus_lead_all_units', 'p_signflip_seed_means_unadjusted']].to_string(index=False))
    print('wrote stored_cv_by_C.csv stored_plateau.csv stored_lead_subsets.csv')


if __name__ == '__main__':
    main()
