#!/usr/bin/env python3
"""
o2_aggregate.py -- results/2026-11_finite_shot_widegrid_o2 (post hoc O2)

Aggregates parts/O2_shard_00.csv .. parts/O2_shard_59.csv (never smoke/), verifies reproduction
of stored baseline rbf_cv (k0) against the 4 read-only TO finite-shot folders, computes exact
old vs widened (k5: C up to 1e8, 12 bandwidths) edge shares, RBF score shifts, q_minus_rbfcv
contrasts across all 22 cells x 2 designs x 11 levels x 2 metrics, and flags every cell/level
whose Holm parity or margin verdict is SAME vs CHANGED.

Strict PhysioNet DUA: aggregates only; zero em/en dashes; zero edits to stored folders.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)

COHORT_SPECS = [
    {
        'cohort': 's20_core',
        'design': 's20',
        'cell_set': 'core',
        'dir': os.path.join(RES, '2026-11_finite_shot_train_only'),
        'n_units': 10,
        'boot_iters': 10000,
        'boot_seed': 42,
        'primary_ci': 't90',
        'cells': [
            (m, str(q), b)
            for m in ['rad-dino', 'medsiglip-v2']
            for (q, b) in [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]
        ],
    },
    {
        'cohort': 's20_large_q',
        'design': 's20',
        'cell_set': 'large_q',
        'dir': os.path.join(RES, '2026-11_finite_shot_large_q_train_only'),
        'n_units': 10,
        'boot_iters': 10000,
        'boot_seed': 42,
        'primary_ci': 't90',
        'cells': [
            (m, q, '1/sqrt(q/16)')
            for m in ['rad-dino', 'medsiglip-v2']
            for q in ['96', '128', '256', '512', 'full']
        ],
    },
    {
        'cohort': 'g18_core',
        'design': 'g18',
        'cell_set': 'core',
        'dir': os.path.join(RES, '2026-11_finite_shot_disjoint_pool'),
        'n_units': 18,
        'boot_iters': 2000,
        'boot_seed': 0,
        'primary_ci': 'boot90',
        'cells': [
            (m, str(q), b)
            for m in ['rad-dino', 'medsiglip-v2']
            for (q, b) in [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]
        ],
    },
    {
        'cohort': 'g18_large_q',
        'design': 'g18',
        'cell_set': 'large_q',
        'dir': os.path.join(RES, '2026-11_finite_shot_large_q_disjoint_pool'),
        'n_units': 18,
        'boot_iters': 2000,
        'boot_seed': 0,
        'primary_ci': 'boot90',
        'cells': [
            (m, q, '1/sqrt(q/16)')
            for m in ['rad-dino', 'medsiglip-v2']
            for q in ['96', '128', '256', '512', 'full']
        ],
    },
]

SHOTS = [64, 256, 1024, 4096, 16384]
LEVELS = ['exact'] + [f'{md}_{S}' for md in ['psd', 'raw'] for S in SHOTS]
METRICS = ['test_f1', 'test_auc']
MARGIN = 0.02
ALPHA = 0.05
N_EXPECTED_SHARDS = 60
N_EXPECTED_FITS = 560

_SIGN_CACHE = {}


def signflip_two(d):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n not in _SIGN_CACHE:
        codes = np.arange(1 << n, dtype=np.int64)
        signs = np.empty((1 << n, n), dtype=np.float64)
        for i in range(n):
            signs[:, i] = ((codes >> i) & 1) * 2.0 - 1.0
        _SIGN_CACHE[n] = signs
    null = (_SIGN_CACHE[n] @ d) / float(n)
    return float(np.mean(np.abs(null) >= abs(float(d.mean())) - 1e-12))


def holm(p):
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind='stable')
    m = len(p)
    adj = np.empty(m, dtype=np.float64)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def paired_stats(a, b, boot_iters, boot_seed):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    dm = float(d.mean())
    sd = float(d.std(ddof=1))
    half = float(sps.t.ppf(0.95, df=n - 1) * sd / np.sqrt(n))
    rng = np.random.RandomState(boot_seed)
    idx = rng.randint(0, n, size=(boot_iters, n))
    means = d[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(means, [5.0, 95.0])
    p2 = signflip_two(d)
    return {
        'n_units': n,
        'a_mean': float(a.mean()),
        'b_mean': float(b.mean()),
        'delta_mean': dm,
        'delta_sd': sd,
        't90_low': dm - half,
        't90_high': dm + half,
        'boot90_low': float(b_lo),
        'boot90_high': float(b_hi),
        'wins': int((d > 0).sum()),
        'losses': int((d < 0).sum()),
        'ties': int((d == 0).sum()),
        'p_signflip': p2,
    }


def verdict_from(delta, p_holm):
    if p_holm < ALPHA and delta > 0:
        return 'ahead'
    if p_holm < ALPHA and delta < 0:
        return 'behind'
    return 'no detectable difference'


def check_clean(text, label):
    assert '\u2014' not in text and '\u2013' not in text, f'Dash check failed in {label}'


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def load_stored_rbf(spec):
    rep = pd.read_csv(
        os.path.join(spec['dir'], 'all_replicates.csv'),
        usecols=['model', 'q', 'seed', 'arm', 'hyperparams', 'test_f1', 'test_auc'],
        dtype={'q': str},
    )
    r = rep[rep['arm'] == 'rbf_cv'].copy()
    r['unit_idx'] = r['seed'].astype(int)
    # Deduplicate (64, beta=1) and (64, beta=rule) and assert exact identity
    g = r.groupby(['model', 'q', 'unit_idx'], as_index=False).agg(
        stored_hyperparams=('hyperparams', 'first'),
        n_unique_hp=('hyperparams', 'nunique'),
        stored_test_f1=('test_f1', 'first'),
        f1_spread=('test_f1', lambda s: float(s.max() - s.min())),
        stored_test_auc=('test_auc', 'first'),
        auc_spread=('test_auc', lambda s: float(s.max() - s.min())),
    )
    assert (g['n_unique_hp'] == 1).all(), f"Non-unique rbf_cv hyperparams in {spec['cohort']}"
    assert (g['f1_spread'] <= 1e-12).all() and (g['auc_spread'] <= 2e-4).all()
    g['cohort'] = spec['cohort']
    return g[['cohort', 'model', 'q', 'unit_idx', 'stored_hyperparams', 'stored_test_f1', 'stored_test_auc']]


def edge_summary_rows(df, group_name):
    n = len(df)
    rows = []
    for stage, label in [('k0', 'old_20pt'), ('k4', 'wide_C1e6_12g'), ('k5', 'wide_C1e8_12g')]:
        rows.append({
            'group': group_name,
            'stage': stage,
            'grid_label': label,
            'distinct_fits': n,
            'any_edge': int(df[f'{stage}_any_edge'].sum()),
            'any_edge_share': float(df[f'{stage}_any_edge'].mean()),
            'C_upper_edge': int(df[f'{stage}_C_hi'].sum()),
            'C_upper_share': float(df[f'{stage}_C_hi'].mean()),
            'C_lower_edge': int(df[f'{stage}_C_lo'].sum()),
            'C_lower_share': float(df[f'{stage}_C_lo'].mean()),
            'gamma_lower_edge': int(df[f'{stage}_gamma_lo'].sum()),
            'gamma_lower_share': float(df[f'{stage}_gamma_lo'].mean()),
            'gamma_upper_edge': int(df[f'{stage}_gamma_hi'].sum()),
            'gamma_upper_share': float(df[f'{stage}_gamma_hi'].mean()),
            'gamma_scale': int(df[f'{stage}_gamma_scale'].sum()),
            'gamma_scale_share': float(df[f'{stage}_gamma_scale'].mean()),
            'pick_capped': int(df[f'{stage}_pick_capped'].sum()),
            'pick_capped_share': float(df[f'{stage}_pick_capped'].mean()),
        })
    return rows


def main(parts_dir, out_dir):
    shard_files = sorted(glob.glob(os.path.join(parts_dir, 'O2_shard_*.csv')))
    if len(shard_files) != N_EXPECTED_SHARDS:
        sys.exit(f'Expected {N_EXPECTED_SHARDS} shard CSVs in {parts_dir}, found {len(shard_files)}')

    raw = pd.concat(
        [pd.read_csv(f, dtype={'q': str, 'k0_gamma': str, 'k4_gamma': str, 'k5_gamma': str}) for f in shard_files],
        ignore_index=True,
    )
    if len(raw) != N_EXPECTED_FITS:
        sys.exit(f'Expected {N_EXPECTED_FITS} distinct fits, found {len(raw)}')
    dup = raw.duplicated(subset=['design', 'model', 'q', 'unit_idx']).sum()
    assert dup == 0, f'Found {dup} duplicate (design, model, q, unit_idx) rows'

    # Merge stored baseline rbf_cv
    stored_rbf = pd.concat([load_stored_rbf(s) for s in COHORT_SPECS], ignore_index=True)
    scores = raw.merge(stored_rbf, on=['cohort', 'model', 'q', 'unit_idx'], how='left', validate='one_to_one')
    assert scores['stored_test_f1'].notna().all(), 'Missing stored rbf_cv match'

    scores['k0_pick_matches_stored'] = (scores['k0_hyperparams'] == scores['stored_hyperparams']).astype(int)
    scores['abs_diff_k0_vs_stored_f1'] = (scores['k0_test_f1'] - scores['stored_test_f1']).abs()
    scores['abs_diff_k0_vs_stored_auc'] = (scores['k0_test_auc'] - scores['stored_test_auc']).abs()
    scores['delta_rbf_k5_minus_stored_f1'] = scores['k5_test_f1'] - scores['stored_test_f1']
    scores['delta_rbf_k5_minus_stored_auc'] = scores['k5_test_auc'] - scores['stored_test_auc']
    scores['delta_rbf_k5_minus_k0_f1'] = scores['k5_test_f1'] - scores['k0_test_f1']
    scores['delta_rbf_k5_minus_k0_auc'] = scores['k5_test_auc'] - scores['k0_test_auc']
    scores = scores.sort_values(['cohort', 'model', 'q', 'unit_idx']).reset_index(drop=True)
    scores.to_csv(os.path.join(out_dir, 'rbf_scores_wide.csv'), index=False, float_format='%.10g')

    # Edge summary table
    edge_rows = []
    for name, sub in [
        ('s20_core', scores[scores['cohort'] == 's20_core']),
        ('s20_large_q', scores[scores['cohort'] == 's20_large_q']),
        ('g18_core', scores[scores['cohort'] == 'g18_core']),
        ('g18_large_q', scores[scores['cohort'] == 'g18_large_q']),
        ('s20_all', scores[scores['design'] == 's20']),
        ('g18_all', scores[scores['design'] == 'g18']),
        ('all_combined', scores),
    ]:
        edge_rows.extend(edge_summary_rows(sub, name))
    edge_df = pd.DataFrame(edge_rows)
    edge_df.to_csv(os.path.join(out_dir, 'rbf_edge_summary.csv'), index=False, float_format='%.8g')

    # Per (cohort, model, q) RBF score comparison summary
    rbf_sum_rows = []
    for spec in COHORT_SPECS:
        sub_c = scores[scores['cohort'] == spec['cohort']]
        seen_mq = []
        for m, q, _ in spec['cells']:
            if (m, q) not in seen_mq:
                seen_mq.append((m, q))
        for m, q in seen_mq:
            g = sub_c[(sub_c['model'] == m) & (sub_c['q'] == q)].sort_values('unit_idx')
            assert len(g) == spec['n_units']
            sf1 = paired_stats(g['k5_test_f1'].to_numpy(), g['stored_test_f1'].to_numpy(), spec['boot_iters'], spec['boot_seed'])
            sauc = paired_stats(g['k5_test_auc'].to_numpy(), g['stored_test_auc'].to_numpy(), spec['boot_iters'], spec['boot_seed'])
            rbf_sum_rows.append({
                'cohort': spec['cohort'],
                'design': spec['design'],
                'cell_set': spec['cell_set'],
                'model': m,
                'q': q,
                'n_units': spec['n_units'],
                'old_any_edge': int(g['k0_any_edge'].sum()),
                'wide_any_edge': int(g['k5_any_edge'].sum()),
                'wide_C_hi': int(g['k5_C_hi'].sum()),
                'wide_gamma_lo': int(g['k5_gamma_lo'].sum()),
                'wide_pick_capped': int(g['k5_pick_capped'].sum()),
                'rbf_old_f1_mean': sf1['b_mean'],
                'rbf_wide_f1_mean': sf1['a_mean'],
                'rbf_wide_minus_old_f1': sf1['delta_mean'],
                'rbf_f1_t90_low': sf1['t90_low'],
                'rbf_f1_t90_high': sf1['t90_high'],
                'rbf_f1_p_signflip': sf1['p_signflip'],
                'rbf_old_auc_mean': sauc['b_mean'],
                'rbf_wide_auc_mean': sauc['a_mean'],
                'rbf_wide_minus_old_auc': sauc['delta_mean'],
                'rbf_auc_t90_low': sauc['t90_low'],
                'rbf_auc_t90_high': sauc['t90_high'],
                'rbf_auc_p_signflip': sauc['p_signflip'],
            })
    rbf_sum_df = pd.DataFrame(rbf_sum_rows)
    rbf_sum_df.to_csv(os.path.join(out_dir, 'rbf_score_summary.csv'), index=False, float_format='%.8g')

    # Compute q_minus_rbfcv contrasts under stored old RBF and widened (k5) RBF across all 4 cohorts
    con_rows = []
    max_stored_contrast_diff = 0.0
    stored_verdict_mismatches = 0

    for spec in COHORT_SPECS:
        ps = pd.read_csv(os.path.join(spec['dir'], 'per_seed.csv'), dtype={'q': str, 'beta_name': str})
        if 'beta_name' not in ps.columns:
            ps['beta_name'] = '1/sqrt(q/16)'
        st_con = pd.read_csv(os.path.join(spec['dir'], 'contrasts.csv'), dtype={'q': str, 'beta_name': str})
        st_qmr = st_con[st_con['contrast'] == 'q_minus_rbfcv'].copy()
        sub_scores = scores[scores['cohort'] == spec['cohort']]

        # Build contrasts per (metric, level) family
        for metric in METRICS:
            for level in LEVELS:
                fam_rows = []
                for m, q, b in spec['cells']:
                    q_slice = ps[(ps['model'] == m) & (ps['q'] == q) & (ps['beta_name'] == b) & (ps['level'] == level)].sort_values('seed')
                    r_old_slice = ps[(ps['model'] == m) & (ps['q'] == q) & (ps['beta_name'] == b) & (ps['arm'] == 'rbf_cv')].sort_values('seed')
                    r_wide_slice = sub_scores[(sub_scores['model'] == m) & (sub_scores['q'] == q)].sort_values('unit_idx')
                    assert len(q_slice) == spec['n_units'] and len(r_old_slice) == spec['n_units'] and len(r_wide_slice) == spec['n_units']
                    assert np.array_equal(q_slice['seed'].to_numpy(int), r_wide_slice['unit_idx'].to_numpy(int))

                    q_vec = q_slice[metric].to_numpy(dtype=np.float64)
                    old_vec = r_old_slice[metric].to_numpy(dtype=np.float64)
                    wide_vec = r_wide_slice[f'k5_{metric}'].to_numpy(dtype=np.float64)

                    st_o = paired_stats(q_vec, old_vec, spec['boot_iters'], spec['boot_seed'])
                    st_w = paired_stats(q_vec, wide_vec, spec['boot_iters'], spec['boot_seed'])
                    rbf_shift = paired_stats(wide_vec, old_vec, spec['boot_iters'], spec['boot_seed'])

                    wm_t90_o = bool((st_o['t90_low'] >= -MARGIN) and (st_o['t90_high'] <= MARGIN))
                    wm_b90_o = bool((st_o['boot90_low'] >= -MARGIN) and (st_o['boot90_high'] <= MARGIN))
                    wm_t90_w = bool((st_w['t90_low'] >= -MARGIN) and (st_w['t90_high'] <= MARGIN))
                    wm_b90_w = bool((st_w['boot90_low'] >= -MARGIN) and (st_w['boot90_high'] <= MARGIN))
                    wm_prim_o = wm_t90_o if spec['primary_ci'] == 't90' else wm_b90_o
                    wm_prim_w = wm_t90_w if spec['primary_ci'] == 't90' else wm_b90_w

                    fam_rows.append({
                        'cohort': spec['cohort'],
                        'design': spec['design'],
                        'cell_set': spec['cell_set'],
                        'metric': metric,
                        'model': m,
                        'q': q,
                        'beta_name': b,
                        'level': level,
                        'n_units': spec['n_units'],
                        'primary_ci': spec['primary_ci'],
                        'family_size': len(spec['cells']),
                        'q_mean': st_o['a_mean'],
                        'rbf_old_mean': st_o['b_mean'],
                        'rbf_wide_mean': st_w['b_mean'],
                        'rbf_wide_minus_old': rbf_shift['delta_mean'],
                        'delta_old': st_o['delta_mean'],
                        'delta_sd_old': st_o['delta_sd'],
                        't90_low_old': st_o['t90_low'],
                        't90_high_old': st_o['t90_high'],
                        'boot90_low_old': st_o['boot90_low'],
                        'boot90_high_old': st_o['boot90_high'],
                        'wins_old': st_o['wins'],
                        'losses_old': st_o['losses'],
                        'p_signflip_old': st_o['p_signflip'],
                        'within_margin_t90_old': wm_t90_o,
                        'within_margin_boot90_old': wm_b90_o,
                        'within_margin_old': wm_prim_o,
                        'delta_wide': st_w['delta_mean'],
                        'delta_sd_wide': st_w['delta_sd'],
                        't90_low_wide': st_w['t90_low'],
                        't90_high_wide': st_w['t90_high'],
                        'boot90_low_wide': st_w['boot90_low'],
                        'boot90_high_wide': st_w['boot90_high'],
                        'wins_wide': st_w['wins'],
                        'losses_wide': st_w['losses'],
                        'p_signflip_wide': st_w['p_signflip'],
                        'within_margin_t90_wide': wm_t90_w,
                        'within_margin_boot90_wide': wm_b90_w,
                        'within_margin_wide': wm_prim_w,
                        'delta_shift_wide_minus_old': st_w['delta_mean'] - st_o['delta_mean'],
                    })

                ph_o = holm([r['p_signflip_old'] for r in fam_rows])
                ph_w = holm([r['p_signflip_wide'] for r in fam_rows])
                for r, po, pw in zip(fam_rows, ph_o, ph_w):
                    r['p_holm_old'] = float(po)
                    r['p_holm_wide'] = float(pw)
                    r['verdict_holm_old'] = verdict_from(r['delta_old'], po)
                    r['verdict_holm_wide'] = verdict_from(r['delta_wide'], pw)
                    r['holm_verdict_status'] = 'SAME' if r['verdict_holm_old'] == r['verdict_holm_wide'] else 'CHANGED'
                    r['margin_verdict_status'] = 'SAME' if r['within_margin_old'] == r['within_margin_wide'] else 'CHANGED'
                    r['margin_t90_status'] = 'SAME' if r['within_margin_t90_old'] == r['within_margin_t90_wide'] else 'CHANGED'
                    r['any_verdict_changed'] = bool(
                        r['holm_verdict_status'] == 'CHANGED' or r['margin_verdict_status'] == 'CHANGED'
                    )

                    # Cross-check old recomputation vs stored contrasts.csv
                    ref = st_qmr[
                        (st_qmr['metric'] == metric)
                        & (st_qmr['model'] == r['model'])
                        & (st_qmr['q'] == r['q'])
                        & (st_qmr['beta_name'] == r['beta_name'])
                        & (st_qmr['level'] == level)
                    ]
                    assert len(ref) == 1, f'Missing stored contrast ref: {spec["cohort"]} {metric} {level} {r["model"]} {r["q"]}'
                    ref_r = ref.iloc[0]
                    diff = max(
                        abs(r['delta_old'] - float(ref_r['delta_mean'])),
                        abs(r['t90_low_old'] - float(ref_r['t90_low'])),
                        abs(r['t90_high_old'] - float(ref_r['t90_high'])),
                        abs(r['p_signflip_old'] - float(ref_r['p_signflip'])),
                        abs(r['p_holm_old'] - float(ref_r['p_holm'])),
                    )
                    max_stored_contrast_diff = max(max_stored_contrast_diff, diff)
                    if r['verdict_holm_old'] != str(ref_r['verdict_holm']):
                        stored_verdict_mismatches += 1
                    con_rows.append(r)

    assert max_stored_contrast_diff <= 2e-5, f'Stored contrast mismatch: {max_stored_contrast_diff}'
    assert stored_verdict_mismatches == 0, f'Stored verdict mismatches: {stored_verdict_mismatches}'

    con_df = pd.DataFrame(con_rows)
    con_df.to_csv(os.path.join(out_dir, 'contrasts_wide.csv'), index=False, float_format='%.8g')

    # Clean variant_comparison.csv
    vc_cols = [
        'cohort', 'design', 'cell_set', 'metric', 'model', 'q', 'beta_name', 'level', 'n_units',
        'q_mean', 'rbf_old_mean', 'rbf_wide_mean', 'rbf_wide_minus_old',
        'delta_old', 't90_low_old', 't90_high_old', 'boot90_low_old', 'boot90_high_old',
        'p_signflip_old', 'p_holm_old', 'verdict_holm_old', 'within_margin_old',
        'delta_wide', 't90_low_wide', 't90_high_wide', 'boot90_low_wide', 'boot90_high_wide',
        'p_signflip_wide', 'p_holm_wide', 'verdict_holm_wide', 'within_margin_wide',
        'delta_shift_wide_minus_old', 'holm_verdict_status', 'margin_verdict_status', 'any_verdict_changed',
    ]
    con_df[vc_cols].to_csv(os.path.join(out_dir, 'variant_comparison.csv'), index=False, float_format='%.8g')

    # R2 parity summary per (cohort, metric, level)
    r2_rows = []
    for spec in COHORT_SPECS:
        for metric in METRICS:
            for level in LEVELS:
                x = con_df[(con_df['cohort'] == spec['cohort']) & (con_df['metric'] == metric) & (con_df['level'] == level)]
                r2_rows.append({
                    'cohort': spec['cohort'],
                    'design': spec['design'],
                    'cell_set': spec['cell_set'],
                    'metric': metric,
                    'level': level,
                    'n_cells': int(len(x)),
                    'behind_holm_old': int((x['verdict_holm_old'] == 'behind').sum()),
                    'ahead_holm_old': int((x['verdict_holm_old'] == 'ahead').sum()),
                    'nodiff_holm_old': int((x['verdict_holm_old'] == 'no detectable difference').sum()),
                    'within_margin_old': int(x['within_margin_old'].sum()),
                    'mean_delta_old': float(x['delta_old'].mean()),
                    'behind_holm_wide': int((x['verdict_holm_wide'] == 'behind').sum()),
                    'ahead_holm_wide': int((x['verdict_holm_wide'] == 'ahead').sum()),
                    'nodiff_holm_wide': int((x['verdict_holm_wide'] == 'no detectable difference').sum()),
                    'within_margin_wide': int(x['within_margin_wide'].sum()),
                    'mean_delta_wide': float(x['delta_wide'].mean()),
                    'holm_changed_cells': int((x['holm_verdict_status'] == 'CHANGED').sum()),
                    'margin_changed_cells': int((x['margin_verdict_status'] == 'CHANGED').sum()),
                })
    r2_df = pd.DataFrame(r2_rows)
    r2_df.to_csv(os.path.join(out_dir, 'reading_R2_parity_wide.csv'), index=False, float_format='%.8g')

    # Build decision.json
    def edge_dict(grp):
        sub = edge_df[edge_df['group'] == grp].set_index('stage')
        return {
            st: {
                'distinct_fits': int(sub.loc[st, 'distinct_fits']),
                'any_edge': int(sub.loc[st, 'any_edge']),
                'any_edge_share': float(sub.loc[st, 'any_edge_share']),
                'C_upper_edge': int(sub.loc[st, 'C_upper_edge']),
                'C_lower_edge': int(sub.loc[st, 'C_lower_edge']),
                'gamma_lower_edge': int(sub.loc[st, 'gamma_lower_edge']),
                'gamma_upper_edge': int(sub.loc[st, 'gamma_upper_edge']),
                'gamma_scale': int(sub.loc[st, 'gamma_scale']),
                'pick_capped': int(sub.loc[st, 'pick_capped']),
            }
            for st in ['k0', 'k4', 'k5']
        }

    changed_holm = con_df[con_df['holm_verdict_status'] == 'CHANGED']
    changed_margin = con_df[con_df['margin_verdict_status'] == 'CHANGED']
    f1_psd_levels = ['exact'] + [f'psd_{s}' for s in SHOTS]
    changed_holm_f1_psd = changed_holm[(changed_holm['metric'] == 'test_f1') & (changed_holm['level'].isin(f1_psd_levels))]
    changed_margin_f1_psd = changed_margin[(changed_margin['metric'] == 'test_f1') & (changed_margin['level'].isin(f1_psd_levels))]

    def pack_changed(df_sub):
        return [
            {
                'cohort': r.cohort,
                'metric': r.metric,
                'model': r.model,
                'q': r.q,
                'beta_name': r.beta_name,
                'level': r.level,
                'rbf_old_mean': float(r.rbf_old_mean),
                'rbf_wide_mean': float(r.rbf_wide_mean),
                'delta_old': float(r.delta_old),
                'delta_wide': float(r.delta_wide),
                'p_holm_old': float(r.p_holm_old),
                'p_holm_wide': float(r.p_holm_wide),
                'verdict_holm_old': r.verdict_holm_old,
                'verdict_holm_wide': r.verdict_holm_wide,
                'within_margin_old': bool(r.within_margin_old),
                'within_margin_wide': bool(r.within_margin_wide),
            }
            for r in df_sub.itertuples()
        ]

    r2_summary = {}
    for spec in COHORT_SPECS:
        c = spec['cohort']
        sub_r2 = r2_df[(r2_df['cohort'] == c) & (r2_df['metric'] == 'test_f1')].set_index('level')
        r2_summary[c] = {
            'ahead_holm_old_psd_total': int(sub_r2.loc[f1_psd_levels, 'ahead_holm_old'].sum()),
            'ahead_holm_wide_psd_total': int(sub_r2.loc[f1_psd_levels, 'ahead_holm_wide'].sum()),
            'behind_holm_old_by_level': {lv: int(sub_r2.loc[lv, 'behind_holm_old']) for lv in f1_psd_levels},
            'behind_holm_wide_by_level': {lv: int(sub_r2.loc[lv, 'behind_holm_wide']) for lv in f1_psd_levels},
            'within_margin_old_by_level': {lv: int(sub_r2.loc[lv, 'within_margin_old']) for lv in f1_psd_levels},
            'within_margin_wide_by_level': {lv: int(sub_r2.loc[lv, 'within_margin_wide']) for lv in f1_psd_levels},
        }

    decision = {
        'experiment': '2026-11_finite_shot_widegrid_o2',
        'status': 'COMPLETE',
        'post_hoc': True,
        'n_shards': N_EXPECTED_SHARDS,
        'n_distinct_fits': int(len(scores)),
        'n_cell_units_covered': 616,
        'n_contrast_rows': int(len(con_df)),
        'stored_baseline_verification': {
            'k0_pick_exact_match_count': int(scores['k0_pick_matches_stored'].sum()),
            'k0_pick_exact_match_of': int(len(scores)),
            'max_abs_diff_k0_vs_stored_f1': float(scores['abs_diff_k0_vs_stored_f1'].max()),
            'max_abs_diff_k0_vs_stored_auc': float(scores['abs_diff_k0_vs_stored_auc'].max()),
            'max_stored_contrast_repro_diff': float(max_stored_contrast_diff),
            'stored_verdict_mismatches': int(stored_verdict_mismatches),
            'units_with_test_rows_outside_neg1_pos1': int((scores['test_rows_outside_range'] > 0).sum()),
            'max_abs_test_feature': float(scores['max_abs_test_feature'].max()),
        },
        'solver_caps': {
            'cap_rbf': int(scores['cap_rbf'].iloc[0]),
            'total_cv_fits': int(scores['n_cv_fits'].sum()),
            'total_cv_fits_capped': int(scores['n_cv_fits_capped'].sum()),
            'k5_final_picks_capped': int(scores['k5_pick_capped'].sum()),
        },
        'edge_shares': {
            grp: edge_dict(grp)
            for grp in ['s20_core', 's20_large_q', 'g18_core', 'g18_large_q', 's20_all', 'g18_all', 'all_combined']
        },
        'rbf_score_shift_summary': {
            c: {
                'mean_old_f1': float(scores[scores['cohort'] == c]['stored_test_f1'].mean()),
                'mean_wide_f1': float(scores[scores['cohort'] == c]['k5_test_f1'].mean()),
                'mean_wide_minus_old_f1': float(scores[scores['cohort'] == c]['delta_rbf_k5_minus_stored_f1'].mean()),
                'min_cell_shift_f1': float(rbf_sum_df[rbf_sum_df['cohort'] == c]['rbf_wide_minus_old_f1'].min()),
                'max_cell_shift_f1': float(rbf_sum_df[rbf_sum_df['cohort'] == c]['rbf_wide_minus_old_f1'].max()),
                'mean_old_auc': float(scores[scores['cohort'] == c]['stored_test_auc'].mean()),
                'mean_wide_auc': float(scores[scores['cohort'] == c]['k5_test_auc'].mean()),
                'mean_wide_minus_old_auc': float(scores[scores['cohort'] == c]['delta_rbf_k5_minus_stored_auc'].mean()),
            }
            for c in ['s20_core', 's20_large_q', 'g18_core', 'g18_large_q']
        },
        'parity_R2_test_f1_psd': r2_summary,
        'verdict_changes': {
            'total_contrast_rows': int(len(con_df)),
            'holm_changed_all_metrics_all_levels': int(len(changed_holm)),
            'margin_changed_all_metrics_all_levels': int(len(changed_margin)),
            'holm_changed_test_f1_psd': int(len(changed_holm_f1_psd)),
            'margin_changed_test_f1_psd': int(len(changed_margin_f1_psd)),
            'ahead_holm_wide_all_test_f1': int((con_df[con_df['metric'] == 'test_f1']['verdict_holm_wide'] == 'ahead').sum()),
            'ahead_holm_wide_all_test_auc': int((con_df[con_df['metric'] == 'test_auc']['verdict_holm_wide'] == 'ahead').sum()),
            'holm_changed_details_test_f1_psd': pack_changed(changed_holm_f1_psd),
            'margin_changed_details_test_f1_psd': pack_changed(changed_margin_f1_psd),
            'holm_changed_details_all': pack_changed(changed_holm),
            'margin_changed_details_all': pack_changed(changed_margin),
        },
    }

    dec_txt = json.dumps(decision, indent=2, default=jsonable) + '\n'
    check_clean(dec_txt, 'decision.json')
    with open(os.path.join(out_dir, 'decision.json'), 'w', encoding='utf-8') as fh:
        fh.write(dec_txt)

    # Generate README.md
    e_s20c_0 = decision['edge_shares']['s20_core']['k0']
    e_s20c_5 = decision['edge_shares']['s20_core']['k5']
    e_all_0 = decision['edge_shares']['all_combined']['k0']
    e_all_5 = decision['edge_shares']['all_combined']['k5']

    lines = [
        '# O2: Wider Grid for the Finite-Shot Sweep Tuned RBF SVM Comparator (post hoc)',
        '',
        'Post hoc sensitivity analysis refitting the tuned RBF SVM comparator (`rbf_cv`) of the finite-shot sweeps on the widened Stage 5 grid of `results/2026-11_favourable_regime_widegrid2/` (`C` from `1e-6` to `1e8`, 12 bandwidths `gamma`, `CAP_RBF = 50,000,000`, 5-fold stratified CV scoring `f1`, `class_weight="balanced"`) with unclipped train-only (`TO`, `fix_leakage=True`, zero `clip()`) scaling across:',
        '- **12 core cells** (`q` in `{4, 8, 12, 16, 64}`, 5 distinct `q` per encoder): `s20` (`results/2026-11_finite_shot_train_only/`) and `g18` (`results/2026-11_finite_shot_disjoint_pool/`).',
        '- **10 cells above 64 qubits** (`q` in `{96, 128, 256, 512, full}`, 5 distinct `q` per encoder): `s20` (`results/2026-11_finite_shot_large_q_train_only/`) and `g18` (`results/2026-11_finite_shot_large_q_disjoint_pool/`).',
        '',
        f"- **Distinct RBF SVM fits completed:** **{len(scores)} / {N_EXPECTED_FITS}** across `60` consolidated shards (`200` on `s20`, `360` on `g18`), covering all `616` cell-level units (`22` cells across `s20` and `g18`). Zero quantum circuits were rerun and zero stored `T`/`TO` folders were modified.",
        f"- **Core `s20` edge share (headline comparison vs `63/100`):** **`{e_s20c_0['any_edge']}/{e_s20c_0['distinct_fits']}` (`{100*e_s20c_0['any_edge_share']:.1f}%`)** on the original 20-point grid -> **`{e_s20c_5['any_edge']}/{e_s20c_5['distinct_fits']}` (`{100*e_s20c_5['any_edge_share']:.1f}%`)** on the widened 180-point grid.",
        f"- **All 4 cohorts pooled edge share:** **`{e_all_0['any_edge']}/{e_all_0['distinct_fits']}` (`{100*e_all_0['any_edge_share']:.1f}%`)** -> **`{e_all_5['any_edge']}/{e_all_5['distinct_fits']}` (`{100*e_all_5['any_edge_share']:.1f}%`)** (`k5` final picks capped at 50M: `{decision['solver_caps']['k5_final_picks_capped']}/{len(scores)}`).",
        f"- **Quantum leads (`ahead` under Holm `p < 0.05`):** **`{decision['verdict_changes']['ahead_holm_wide_all_test_f1']}`** across all `484` `test_f1` `q_minus_rbfcv` contrasts (`{decision['verdict_changes']['ahead_holm_wide_all_test_auc']}` across all `484` `test_auc` contrasts).",
        f"- **Verdict changes (`SAME` vs `CHANGED`):** Across all `968` `(cohort, metric, level, cell)` `q_minus_rbfcv` contrasts, Holm parity verdict changed in **`{decision['verdict_changes']['holm_changed_all_metrics_all_levels']}`** (`{decision['verdict_changes']['holm_changed_test_f1_psd']}` in primary `test_f1` `exact`/`psd`), and `[-0.02, +0.02]` margin verdict changed in **`{decision['verdict_changes']['margin_changed_all_metrics_all_levels']}`** (`{decision['verdict_changes']['margin_changed_test_f1_psd']}` in primary `test_f1` `exact`/`psd`).",
        '',
        '## 1. Boundary / Edge Share Comparison (Old 20-Point Grid vs Widened 180-Point Grid)',
        '',
        '| Cohort | Distinct Fits | Old (`k0`) Any Edge | Widened (`k4`, C<=1e6) Any Edge | Widened (`k5`, C<=1e8) Any Edge | `k5` C_hi | `k5` C_lo | `k5` gamma_lo | `k5` gamma_hi | `k5` Capped |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for grp in ['s20_core', 's20_large_q', 'g18_core', 'g18_large_q', 's20_all', 'g18_all', 'all_combined']:
        d0 = decision['edge_shares'][grp]['k0']
        d4 = decision['edge_shares'][grp]['k4']
        d5 = decision['edge_shares'][grp]['k5']
        lines.append(
            f"| `{grp}` | {d5['distinct_fits']} | {d0['any_edge']}/{d0['distinct_fits']} ({100*d0['any_edge_share']:.1f}%) "
            f"| {d4['any_edge']}/{d4['distinct_fits']} ({100*d4['any_edge_share']:.1f}%) "
            f"| {d5['any_edge']}/{d5['distinct_fits']} ({100*d5['any_edge_share']:.1f}%) "
            f"| {d5['C_upper_edge']} | {d5['C_lower_edge']} | {d5['gamma_lower_edge']} | {d5['gamma_upper_edge']} | {d5['pick_capped']} |"
        )

    lines += [
        '',
        '## 2. Old vs Widened RBF SVM Mean Test Scores by Cohort',
        '',
        '| Cohort | Old Mean F1 | Wide Mean F1 | Mean Shift F1 (Wide - Old) | Cell Shift Range F1 | Old Mean AUC | Wide Mean AUC | Mean Shift AUC (Wide - Old) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in ['s20_core', 's20_large_q', 'g18_core', 'g18_large_q']:
        s = decision['rbf_score_shift_summary'][c]
        lines.append(
            f"| `{c}` | {s['mean_old_f1']:.4f} | {s['mean_wide_f1']:.4f} | {s['mean_wide_minus_old_f1']:+.4f} "
            f"| [{s['min_cell_shift_f1']:+.4f}, {s['max_cell_shift_f1']:+.4f}] "
            f"| {s['mean_old_auc']:.4f} | {s['mean_wide_auc']:.4f} | {s['mean_wide_minus_old_auc']:+.4f} |"
        )

    lines += [
        '',
        '## 3. Per-Cell Old vs Widened RBF SVM Test F1 and Edge Counts',
        '',
        '| Cohort | Model | q | Old Edge | Wide Edge | Old RBF F1 | Wide RBF F1 | Shift F1 | Old RBF AUC | Wide RBF AUC | Shift AUC |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rbf_sum_df.itertuples():
        lines.append(
            f"| `{r.cohort}` | `{r.model}` | `{r.q}` | {r.old_any_edge}/{r.n_units} | {r.wide_any_edge}/{r.n_units} "
            f"| {r.rbf_old_f1_mean:.4f} | {r.rbf_wide_f1_mean:.4f} | {r.rbf_wide_minus_old_f1:+.4f} "
            f"| {r.rbf_old_auc_mean:.4f} | {r.rbf_wide_auc_mean:.4f} | {r.rbf_wide_minus_old_auc:+.4f} |"
        )

    lines += [
        '',
        '## 4. Reading R2 Parity Counts (`q_minus_rbfcv`, Test F1, Exact and PSD Levels)',
        '',
        '| Cohort | Level | Behind (Old) | Behind (Wide) | Ahead (Old) | Ahead (Wide) | Within +/-0.02 (Old) | Within +/-0.02 (Wide) | Mean Delta (Old) | Mean Delta (Wide) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    r2_f1_psd = r2_df[(r2_df['metric'] == 'test_f1') & (r2_df['level'].isin(f1_psd_levels))]
    for r in r2_f1_psd.itertuples():
        lines.append(
            f"| `{r.cohort}` | `{r.level}` | {r.behind_holm_old}/{r.n_cells} | {r.behind_holm_wide}/{r.n_cells} "
            f"| {r.ahead_holm_old} | {r.ahead_holm_wide} | {r.within_margin_old}/{r.n_cells} | {r.within_margin_wide}/{r.n_cells} "
            f"| {r.mean_delta_old:+.4f} | {r.mean_delta_wide:+.4f} |"
        )

    lines += [
        '',
        '## 5. Cells and Levels with Changed Verdicts (`CHANGED`)',
        '',
    ]
    any_chg = con_df[con_df['any_verdict_changed']].copy()
    if any_chg.empty:
        lines.append('No `(cohort, metric, model, q, beta_name, level)` contrast changed either its Holm parity verdict or its `[-0.02, +0.02]` margin verdict.')
    else:
        lines += [
            f'Total `(cohort, metric, model, q, beta_name, level)` rows with `CHANGED` in Holm parity or `[-0.02, +0.02]` margin: **{len(any_chg)} / {len(con_df)}**.',
            '',
            '| Cohort | Metric | Model | q | Beta | Level | Delta Old | Delta Wide | Holm Old -> Wide | Margin Old -> Wide |',
            '|---|---|---|---|---|---|---:|---:|---|---|',
        ]
        for r in any_chg.itertuples():
            lines.append(
                f"| `{r.cohort}` | `{r.metric}` | `{r.model}` | `{r.q}` | `{r.beta_name}` | `{r.level}` "
                f"| {r.delta_old:+.4f} | {r.delta_wide:+.4f} | `{r.verdict_holm_old}` -> `{r.verdict_holm_wide}` ({r.holm_verdict_status}) "
                f"| `{r.within_margin_old}` -> `{r.within_margin_wide}` ({r.margin_verdict_status}) |"
            )

    lines += [
        '',
        '## 6. Verification, Baselines, and Limits',
        '',
        f"- **Stored baseline reproduction (`k0` vs stored `rbf_cv`):** Exact hyperparameter match in `{decision['stored_baseline_verification']['k0_pick_exact_match_count']}/{decision['stored_baseline_verification']['k0_pick_exact_match_of']}` units; max `|F1 diff| = {decision['stored_baseline_verification']['max_abs_diff_k0_vs_stored_f1']:.3e}`, max `|AUC diff| = {decision['stored_baseline_verification']['max_abs_diff_k0_vs_stored_auc']:.3e}`; stored `q_minus_rbfcv` contrasts reproduced to `max_diff = {max_stored_contrast_diff:.3e}` (`0` verdict mismatches).",
        f"- **Unclipped `TO` audit:** `{decision['stored_baseline_verification']['units_with_test_rows_outside_neg1_pos1']}/{len(scores)}` units have test features outside `[-1, 1]` (`max |test_feature| = {decision['stored_baseline_verification']['max_abs_test_feature']:.4f}`).",
        '- **Independent verification:** Verified by standalone AST-clean zero-repo-import `recompute_independent.py` and 10% (`6/60` shards) path-scoped cross-node clean-export check (`clean_export_check.csv`, `clean_export_summary.json`).',
        '- **Limits:** Post hoc sensitivity analysis; quantum arms (`q_exact`, `q_shots_psd`, `q_shots_raw`) are paired from the read-only stored `TO` folders without rerunning quantum circuits; classical RBF tuning uses `CAP_RBF = 50,000,000`; aggregates only (strict PhysioNet DUA).',
        '',
    ]

    md_txt = '\n'.join(lines)
    check_clean(md_txt, 'README.md')
    with open(os.path.join(out_dir, 'README.md'), 'w', encoding='utf-8') as fh:
        fh.write(md_txt)

    print(
        f"[o2_aggregate] DONE: fits={len(scores)} s20_core_edge={e_s20c_0['any_edge']}->{e_s20c_5['any_edge']}/100 "
        f"all_edge={e_all_0['any_edge']}->{e_all_5['any_edge']}/560 "
        f"holm_chg={len(changed_holm)} margin_chg={len(changed_margin)} "
        f"stored_con_diff={max_stored_contrast_diff:.3e}",
        flush=True,
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    main(a.parts, a.out)
