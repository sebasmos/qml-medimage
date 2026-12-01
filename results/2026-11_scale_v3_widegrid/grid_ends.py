#!/usr/bin/env python
"""
grid_ends.py: results/2026-11_scale_v3_widegrid, check made before the runbook was written.

Counts, from the stored per-seed tables of scale v3 (seeds 0 to 9: ../2026-11_scale_v3/scale_all.csv,
seeds 10 to 19: ../2026-11_scale_v3_seeds10to19/scale_all_s10to19.csv), how often each tuned model
selects a value at an end of its grid.  The selections are those of the stored code (per_seed_table of the
stored aggregate.py, imported from its file, no bytecode written).

For every tuned hyperparameter and grid end: share of the seed fits at that end, number of cells where
the end is the most frequent selection (ties count), number of cells where it is selected in more than
10 percent and in more than 50 percent of the seed fits; per reading (A seeds 0 to 9, B seeds 10 to 19,
C seeds 0 to 19), per preprocessing arm, over the 33 cells and per encoder.

  python grid_ends.py --out grid_ends.csv
Reads per-seed aggregate rows only.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED = os.path.join(RES, '2026-11_scale_v3')
EXT = os.path.join(RES, '2026-11_scale_v3_seeds10to19')
spec = importlib.util.spec_from_file_location('stored_aggregate', os.path.join(STORED, 'aggregate.py'))
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)
BETA = {'1': 1.0, '1/2': 0.5, '1/4': 0.25}


def beta_val(name, q):
    return BETA[name] if name in BETA else 1.0 / np.sqrt(q / 16.0)


def flags(df):
    """One row per (arm, encoder, q, seed) with a 0/1 column per grid end."""
    ps = agg.per_seed_table(df)
    gs = df.groupby(['prep', 'model', 'q_label', 'seed'], sort=False)['gamma_scale'].first().reset_index()
    ps = ps.merge(gs, on=['prep', 'model', 'q_label', 'seed'])
    f = ps[['prep', 'model', 'q_label', 'q', 'seed']].copy()
    bsel = np.array([beta_val(b, q) for b, q in zip(ps.q_sel_beta, ps.q)])
    bmin = np.array([min(0.25, 1.0 / np.sqrt(q / 16.0)) for q in ps.q])
    f['Q_sel beta at the smallest value of its grid'] = np.isclose(bsel, bmin).astype(int)
    f['Q_sel beta named 1/4'] = (ps.q_sel_beta.astype(str) == '1/4').astype(int)
    f['Q_sel beta named 1/sqrt(q/16)'] = (ps.q_sel_beta.astype(str) == '1/sqrt(q/16)').astype(int)
    f['Q_sel beta at the largest value (1)'] = np.isclose(bsel, 1.0).astype(int)
    g = pd.to_numeric(ps.rbfcv_gamma, errors='coerce')
    is_scale = ps.rbfcv_gamma.astype(str) == 'scale'
    gval = np.where(is_scale, ps.gamma_scale, g)
    gmin = np.minimum(ps.gamma_scale, 0.01)
    gmax = np.maximum(ps.gamma_scale, 1.0)
    f['RBF_cv gamma at the smallest value of its grid'] = np.isclose(gval, gmin).astype(int)
    f['RBF_cv gamma equal to 0.01'] = (g == 0.01).astype(int)
    f['RBF_cv gamma equal to scale'] = is_scale.astype(int)
    f['RBF_cv gamma at the largest value of its grid'] = np.isclose(gval, gmax).astype(int)
    for name, col in [('Q_sel C', 'q_sel_C'), ('Q_cv (rule) C', 'q_cv_rule_C'), ('Q_cv (beta = 1) C', 'q_cv_beta1_C'),
                      ('RBF_cv C', 'rbfcv_C'), ('RBF_wide C', 'rbfwide_C'), ('LIN_cv C', 'lincv_C')]:
        v = ps[col].astype(float)
        f[f'{name} at 0.01'] = (v == 0.01).astype(int)
        f[f'{name} at 100'] = (v == 100).astype(int)
    m = ps.rbfwide_gamma_mult.astype(float)
    f['RBF_wide gamma multiplier at 0.01 (smallest)'] = (m == 0.01).astype(int)
    f['RBF_wide gamma multiplier at 10 (largest)'] = (m == 10).astype(int)
    f['scale below 0.01'] = (ps.gamma_scale < 0.01).astype(int)
    return f, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dfa = pd.read_csv(os.path.join(STORED, 'scale_all.csv'), dtype={'q_label': str})
    dfb = pd.read_csv(os.path.join(EXT, 'scale_all_s10to19.csv'), dtype={'q_label': str})
    sets = {'A (seeds 0 to 9)': dfa, 'B (seeds 10 to 19)': dfb, 'C (seeds 0 to 19)': pd.concat([dfa, dfb], ignore_index=True)}
    rows = []
    for reading, df in sets.items():
        f, ps = flags(df)
        cols = [c for c in f.columns if c not in ('prep', 'model', 'q_label', 'q', 'seed')]
        for prep in agg.PREPS:
            fp = f[f.prep == prep]
            for c in cols:
                cell = fp.groupby(['model', 'q_label'], sort=False)[c].mean()
                row = {'reading': reading, 'arm': prep, 'selection': c, 'seed_fits': len(fp), 'share_of_seed_fits': float(fp[c].mean()),
                       'cells_above_10_percent': int((cell > 0.10).sum()), 'cells_above_50_percent': int((cell > 0.50).sum()),
                       'cells_modal': int(sum(s[c].sum() > 0 and s[c].sum() >= _max_other(ps, s, c)
                                              for _, s in fp.groupby(['model', 'q_label'], sort=False))),
                       'cells': int(cell.shape[0])}
                for m in agg.MODELS:
                    row[f'share_{m}'] = float(fp.loc[fp.model == m, c].mean())
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    pd.set_option('display.width', 250)
    for reading in sets:
        for prep in agg.PREPS:
            t = out[(out.reading == reading) & (out.arm == prep)]
            print(f'\n== {reading}, arm {prep}: {int(t.seed_fits.iloc[0])} seed fits, {int(t.cells.iloc[0])} cells')
            print(f'{"selection":52s} {"share":>6s} {"modal":>6s} {">10%":>5s} {">50%":>5s}   ' + '  '.join(f'{m[:9]:>9s}' for m in agg.MODELS))
            for _, r in t.iterrows():
                print(f'{r.selection:52s} {r.share_of_seed_fits:6.3f} {r.cells_modal:6d} {r.cells_above_10_percent:5d} {r.cells_above_50_percent:5d}   '
                      + '  '.join(f'{r[f"share_{m}"]:9.3f}' for m in agg.MODELS))


SELCOL = {'Q_sel beta': 'q_sel_beta', 'Q_sel C': 'q_sel_C', 'Q_cv (rule) C': 'q_cv_rule_C', 'Q_cv (beta = 1) C': 'q_cv_beta1_C',
          'RBF_cv gamma': 'rbfcv_gamma', 'RBF_cv C': 'rbfcv_C', 'RBF_wide C': 'rbfwide_C', 'RBF_wide gamma multiplier': 'rbfwide_gamma_mult',
          'LIN_cv C': 'lincv_C'}


def _max_other(ps, s, c):
    """Largest count, in the cell of the flag rows s, of any single selected value that is not flagged by column c."""
    key = next((v for k, v in SELCOL.items() if c.startswith(k)), None)
    if key is None:
        return 10 ** 9
    cell = ps.loc[s.index]
    other = cell.loc[(s[c] == 0).values, key].astype(str)
    return int(other.value_counts().max()) if len(other) else 0


if __name__ == '__main__':
    main()
