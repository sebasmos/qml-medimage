#!/usr/bin/env python3
"""fslq_aggregate.py -- results/2026-11_finite_shot_large_q_train_only:
Aggregates parts/*.csv (never smoke/) using results/2026-11_finite_shot_large_q/fsl_aggregate.py
unchanged, then writes units.csv, variant_comparison.csv, decision.json, summary.md, and README.md.
Strict DUA: aggregates only, zero em/en dashes.
"""

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
FSL_DIR = os.path.join(RES, '2026-11_finite_shot_large_q')

_spec = importlib.util.spec_from_file_location('fsl_aggregate_stored', os.path.join(FSL_DIR, 'fsl_aggregate.py'))
fsl_agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fsl_agg)
fa = fsl_agg.fa

N_UNITS = 100
TOL = 1e-12
KEY_PS = ['model', 'q', 'seed', 'arm', 'shots']
CELL = ['model', 'q']
GROUPS = {'exact': ['q_exact'], 'psd': ['q_shots_psd'], 'raw': ['q_shots_raw'], 'rbf_cv': ['rbf_cv']}


def read_csv(path):
    return pd.read_csv(path, dtype={'beta_name': str, 'q': str})


def level_name(arm, shots):
    if arm == 'q_exact':
        return 'exact'
    if arm.startswith('q_shots_'):
        return f'{arm.replace("q_shots_", "")}_{int(shots)}'
    return arm


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def check_clean(text, label):
    assert '\u2014' not in text and '\u2013' not in text, f'Dash check failed in {label}'


def main(parts_dir, out_dir):
    s_files = sorted(glob.glob(os.path.join(parts_dir, 'S_*.csv')))
    k_files = sorted(glob.glob(os.path.join(parts_dir, 'K_*.csv')))
    r_files = sorted(glob.glob(os.path.join(parts_dir, 'R_*.csv')))
    if len(s_files) != N_UNITS or len(k_files) != N_UNITS or len(r_files) != N_UNITS:
        sys.exit(f'incomplete parts in {parts_dir}: S={len(s_files)} K={len(k_files)} R={len(r_files)} (expected {N_UNITS})')

    fsl_agg.main(parts_dir, out_dir, 'training-only MinMax rescaling')

    new = read_csv(os.path.join(out_dir, 'per_seed.csv'))
    old = read_csv(os.path.join(FSL_DIR, 'per_seed.csv'))
    m = new.merge(old[KEY_PS + ['test_f1', 'test_auc']], on=KEY_PS, how='left', suffixes=('', '_stored'))
    m['level'] = [level_name(a, s) for a, s in zip(m.arm, m.shots)]
    n_unmatched = int(m.test_f1_stored.isna().sum())
    m['same'] = ((m.test_f1 - m.test_f1_stored).abs() <= TOL) & ((m.test_auc - m.test_auc_stored).abs() <= TOL)

    # 1. units.csv
    units = pd.concat([read_csv(f) for f in r_files], ignore_index=True).sort_values(CELL + ['seed']).reset_index(drop=True)
    units['features_equal'] = ((units.features_equal_train == 1) & (units.features_equal_test == 1)).astype(int)
    for g, arms in GROUPS.items():
        s = m[m.arm.isin(arms)].groupby(CELL + ['seed'])['same'].all().astype(int).rename(f'reproduces_stored_{g}').reset_index()
        units = units.merge(s, on=CELL + ['seed'], how='left')
    units.to_csv(os.path.join(out_dir, 'units.csv'), index=False, float_format='%.8g')

    # 2. variant_comparison.csv (train_only minus transductive)
    vc = []
    for metric in ['test_f1', 'test_auc']:
        for (model, q, lev), g in m.groupby(CELL + ['level'], sort=False):
            g = g.sort_values('seed')
            a, s = g[metric].to_numpy(float), g[metric + '_stored'].to_numpy(float)
            d = a - s
            vc.append({
                'metric': metric, 'model': model, 'q': q, 'level': lev,
                **fsl_agg.paired_row(a, s),
                'n_seeds_changed': int((np.abs(d) > TOL).sum()),
                'max_abs_diff': float(np.abs(d).max()),
            })
    vc = pd.DataFrame(vc)
    vc.to_csv(os.path.join(out_dir, 'variant_comparison.csv'), index=False, float_format='%.8g')

    # 3. Readings T1, T2, T3
    con = read_csv(os.path.join(out_dir, 'contrasts.csv'))
    con_old = read_csv(os.path.join(FSL_DIR, 'contrasts.csv'))
    r1 = read_csv(os.path.join(out_dir, 'reading_R1_shot_tolerance.csv'))
    r1_old = read_csv(os.path.join(FSL_DIR, 'reading_R1_shot_tolerance.csv'))
    r2 = read_csv(os.path.join(out_dir, 'reading_R2_parity.csv'))
    r2_old = read_csv(os.path.join(FSL_DIR, 'reading_R2_parity.csv'))

    x = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con['mode'] == 'psd') & (con.shots == 4096)]
    xo = con_old[(con_old.contrast == 'shots_minus_exact') & (con_old.metric == 'test_f1') & (con_old['mode'] == 'psd') & (con_old.shots == 4096)]
    t1 = {
        'cells': int(len(x)),
        'within_margin': int(x.within_margin_t90.sum()),
        'stored_within_margin': int(xo.within_margin_t90.sum()),
        'largest_abs_mean': float(x.delta_mean.abs().max()),
        'largest_abs_interval_bound': float(np.maximum(x.t90_low.abs(), x.t90_high.abs()).max()),
        'cells_outside': [
            f'{r.model} q={r.q}: {r.delta_mean:+.4f} [{r.t90_low:+.4f}, {r.t90_high:+.4f}]'
            for r in x[~x.within_margin_t90].itertuples()
        ],
    }

    t2 = {}
    for mode in ['psd', 'raw']:
        a = r1[(r1.metric == 'test_f1') & (r1['mode'] == mode)][['model', 'q', 'S_tol']].copy()
        b = r1_old[(r1_old.metric == 'test_f1') & (r1_old['mode'] == mode)][['model', 'q', 'S_tol']].rename(columns={'S_tol': 'S_tol_stored'})
        j = a.merge(b, on=['model', 'q'])
        j['S_tol'] = j['S_tol'].astype(str)
        j['S_tol_stored'] = j['S_tol_stored'].astype(str)
        moved = [f'{r.model} q={r.q}: {r.S_tol_stored} -> {r.S_tol}' for r in j[j.S_tol != j.S_tol_stored].itertuples()]
        t2[mode] = {'cells': int(len(j)), 'same_as_stored': int((j.S_tol == j.S_tol_stored).sum()), 'moved': moved}

    r2f = r2[r2.metric == 'test_f1'].set_index('level')
    r2f_old = r2_old[r2_old.metric == 'test_f1'].set_index('level')
    psd_levels = ['exact'] + [f'psd_{s}' for s in fsl_agg.SHOTS]
    t3 = {
        'ahead_psd_total': int(r2f.loc[psd_levels, 'ahead_holm'].sum()),
        'behind_psd_by_level': {lev: int(r2f.loc[lev, 'behind_holm']) for lev in psd_levels},
        'stored_behind_psd_by_level': {lev: int(r2f_old.loc[lev, 'behind_holm']) for lev in psd_levels},
    }

    eq_n = int((units.features_equal == 1).sum())
    decision = {
        'experiment': '2026-11_finite_shot_large_q_train_only',
        'status': 'post_hoc',
        'n_units': len(units),
        'n_unmatched_stored': n_unmatched,
        'features_equal_units': eq_n,
        'T1_4096_shots': t1,
        'T2_S_tol': t2,
        'T3_parity': t3,
    }
    dec_txt = json.dumps(decision, indent=2, default=jsonable) + '\n'
    check_clean(dec_txt, 'decision.json')
    with open(os.path.join(out_dir, 'decision.json'), 'w', encoding='utf-8') as f:
        f.write(dec_txt)

    # Write clean summary.md and README.md without em/en dashes
    lines = [
        '# Finite-shot sweep above 64 qubits with training-only scaling (post hoc)',
        '',
        f"- Units completed: **{len(units)} / {N_UNITS}** (10 cells: `q` in `{{96, 128, 256, 512, full}}` for `rad-dino` and `medsiglip-v2`, `beta = 1/sqrt(q/16)`, seeds `0..9`).",
        f"- Units with training-only features identical to transductive: **{eq_n} / {len(units)}**.",
        f"- **T1 (4,096 shots, PSD, `[-0.02, +0.02]` F1)**: **{t1['within_margin']} / {t1['cells']}** cells inside margin (stored transductive: **{t1['stored_within_margin']} / {t1['cells']}**). Cells outside: {t1['cells_outside'] or ['none']}.",
        f"- **T2 (`S_tol` vs stored)**: PSD unchanged in **{t2['psd']['same_as_stored']} / {t2['psd']['cells']}** (moved: {t2['psd']['moved'] or ['none']}); raw unchanged in **{t2['raw']['same_as_stored']} / {t2['raw']['cells']}** (moved: {t2['raw']['moved'] or ['none']}).",
        f"- **T3 (parity vs tuned RBF, PSD, Holm F1)**: **{t3['ahead_psd_total']}** `(cell, level)` pairs ahead; behind by level: `{t3['behind_psd_by_level']}` (stored: `{t3['stored_behind_psd_by_level']}`).",
        '',
        '## Per-cell T1 and T2 (PSD arm, test F1)',
        '',
        '| Model | q | S_tol (`train_only`) | S_tol (stored) | 4,096 shots delta [90% CI] |',
        '|---|---|---|---|---|',
    ]
    r1_psd = r1[(r1.metric == 'test_f1') & (r1['mode'] == 'psd')].merge(
        r1_old[(r1_old.metric == 'test_f1') & (r1_old['mode'] == 'psd')][['model', 'q', 'S_tol']].rename(columns={'S_tol': 'S_tol_stored'}),
        on=['model', 'q'],
    )
    for r in r1_psd.itertuples():
        lines.append(
            f"| `{r.model}` | `{r.q}` | `{r.S_tol}` | `{r.S_tol_stored}` | "
            f"`{r.delta_4096:+.4f} [{r.t90_low_4096:+.4f}, {r.t90_high_4096:+.4f}]` |"
        )
    lines += [
        '',
        '## Limits',
        '',
        '- Post hoc sensitivity analysis on the stored 10 GradMatch seeds (`0..9`) of `results/2026-11_finite_shot_large_q`.',
        '- Ideal-device binomial shot noise only; quantum SVM fixed at `C = 1` balanced; tuned RBF comparator on its original 20-point grid.',
        '- Aggregates only; zero patient IDs, embeddings, or per-row scores.',
        '',
    ]
    md_txt = '\n'.join(lines)
    check_clean(md_txt, 'summary.md / README.md')
    with open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(md_txt)
    with open(os.path.join(out_dir, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(md_txt)
    print(f'[fslq_aggregate] DONE: T1={t1["within_margin"]}/{t1["cells"]} T3_ahead={t3["ahead_psd_total"]}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    main(a.parts, a.out)
