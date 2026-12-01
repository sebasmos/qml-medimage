#!/usr/bin/env python3
"""
recompute_independent.py -- standalone zero-repo-import verification of
results/2026-11_finite_shot_widegrid_o2 directly from raw parts/O2_shard_*.csv
and the 4 stored TO finite-shot per_seed.csv / all_replicates.csv files.
"""
import ast
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
MARGIN = 0.02
ALPHA = 0.05
TOL = 1e-6  # matches %.8g CSV formatting

COHORT_SPECS = [
    (
        's20_core', 's20', os.path.join(RES, '2026-11_finite_shot_train_only'),
        10, 10000, 42, 't90',
        [(m, str(q), b) for m in ['rad-dino', 'medsiglip-v2']
         for (q, b) in [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]],
    ),
    (
        's20_large_q', 's20', os.path.join(RES, '2026-11_finite_shot_large_q_train_only'),
        10, 10000, 42, 't90',
        [(m, q, '1/sqrt(q/16)') for m in ['rad-dino', 'medsiglip-v2']
         for q in ['96', '128', '256', '512', 'full']],
    ),
    (
        'g18_core', 'g18', os.path.join(RES, '2026-11_finite_shot_disjoint_pool'),
        18, 2000, 0, 'boot90',
        [(m, str(q), b) for m in ['rad-dino', 'medsiglip-v2']
         for (q, b) in [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]],
    ),
    (
        'g18_large_q', 'g18', os.path.join(RES, '2026-11_finite_shot_large_q_disjoint_pool'),
        18, 2000, 0, 'boot90',
        [(m, q, '1/sqrt(q/16)') for m in ['rad-dino', 'medsiglip-v2']
         for q in ['96', '128', '256', '512', 'full']],
    ),
]
SHOTS = [64, 256, 1024, 4096, 16384]
LEVELS = ['exact'] + [f'{md}_{s}' for md in ['psd', 'raw'] for s in SHOTS]
METRICS = ['test_f1', 'test_auc']


def assert_zero_repo_imports():
    src = open(__file__, encoding='utf-8').read()
    tree = ast.parse(src)
    allowed = {'ast', 'glob', 'json', 'math', 'os', 'sys', 'numpy', 'pandas', 'scipy'}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split('.')[0]
                assert top in allowed, f'Disallowed import: {alias.name}'
                found.add(top)
        elif isinstance(node, ast.ImportFrom):
            top = node.module.split('.')[0]
            assert top in allowed, f'Disallowed from-import: {node.module}'
            found.add(top)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {'__import__', 'exec', 'eval'}, f'Disallowed call: {node.func.id}'
    return sorted(found)


def signflip_two(d, cache):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n not in cache:
        codes = np.arange(1 << n, dtype=np.int64)
        signs = np.empty((1 << n, n), dtype=np.float64)
        for i in range(n):
            signs[:, i] = ((codes >> i) & 1) * 2.0 - 1.0
        cache[n] = signs
    null = (cache[n] @ d) / float(n)
    return float(np.mean(np.abs(null) >= abs(float(d.mean())) - 1e-12))


def holm(p):
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind='stable')
    m = len(p)
    adj = np.empty(m, dtype=np.float64)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def verdict(delta, p_holm):
    if p_holm < ALPHA and delta > 0:
        return 'ahead'
    if p_holm < ALPHA and delta < 0:
        return 'behind'
    return 'no detectable difference'


def main():
    imports = assert_zero_repo_imports()

    part_files = sorted(glob.glob(os.path.join(HERE, 'parts', 'O2_shard_*.csv')))
    assert len(part_files) == 60, f'Expected 60 part shards, got {len(part_files)}'
    raw = pd.concat(
        [pd.read_csv(f, dtype={'q': str, 'k0_gamma': str, 'k4_gamma': str, 'k5_gamma': str}) for f in part_files],
        ignore_index=True,
    )
    assert len(raw) == 560, f'Expected 560 distinct fits, got {len(raw)}'
    assert raw.duplicated(subset=['design', 'model', 'q', 'unit_idx']).sum() == 0

    # 1. Verify edge_summary.csv directly from raw parts
    edge_df = pd.read_csv(os.path.join(HERE, 'rbf_edge_summary.csv'))
    groups = {
        's20_core': raw[raw['cohort'] == 's20_core'],
        's20_large_q': raw[raw['cohort'] == 's20_large_q'],
        'g18_core': raw[raw['cohort'] == 'g18_core'],
        'g18_large_q': raw[raw['cohort'] == 'g18_large_q'],
        's20_all': raw[raw['design'] == 's20'],
        'g18_all': raw[raw['design'] == 'g18'],
        'all_combined': raw,
    }
    max_diff = 0.0
    mismatches = 0
    for r in edge_df.itertuples():
        sub = groups[r.group]
        st = r.stage
        assert len(sub) == int(r.distinct_fits)
        for col_csv, col_raw in [
            ('any_edge', f'{st}_any_edge'),
            ('C_upper_edge', f'{st}_C_hi'),
            ('C_lower_edge', f'{st}_C_lo'),
            ('gamma_lower_edge', f'{st}_gamma_lo'),
            ('gamma_upper_edge', f'{st}_gamma_hi'),
            ('gamma_scale', f'{st}_gamma_scale'),
            ('pick_capped', f'{st}_pick_capped'),
        ]:
            if int(sub[col_raw].sum()) != int(getattr(r, col_csv)):
                mismatches += 1
        max_diff = max(max_diff, abs(float(sub[f'{st}_any_edge'].mean()) - float(r.any_edge_share)))

    # 2. Independently recompute all 968 q_minus_rbfcv contrasts and check contrasts_wide.csv + variant_comparison.csv
    con_csv = pd.read_csv(os.path.join(HERE, 'contrasts_wide.csv'), dtype={'q': str, 'beta_name': str})
    vc_csv = pd.read_csv(os.path.join(HERE, 'variant_comparison.csv'), dtype={'q': str, 'beta_name': str})
    assert len(con_csv) == 968 and len(vc_csv) == 968

    sign_cache = {}
    checked_rows = 0
    holm_chg_cnt = 0
    margin_chg_cnt = 0

    for cohort, design, cdir, n_u, b_it, b_seed, prim_ci, cells in COHORT_SPECS:
        ps = pd.read_csv(os.path.join(cdir, 'per_seed.csv'), dtype={'q': str, 'beta_name': str})
        if 'beta_name' not in ps.columns:
            ps['beta_name'] = '1/sqrt(q/16)'
        sub_raw = raw[raw['cohort'] == cohort]

        for metric in METRICS:
            for level in LEVELS:
                recs = []
                for m, q, b in cells:
                    q_vec = ps[(ps['model'] == m) & (ps['q'] == q) & (ps['beta_name'] == b) & (ps['level'] == level)].sort_values('seed')[metric].to_numpy(dtype=np.float64)
                    o_vec = ps[(ps['model'] == m) & (ps['q'] == q) & (ps['beta_name'] == b) & (ps['arm'] == 'rbf_cv')].sort_values('seed')[metric].to_numpy(dtype=np.float64)
                    w_vec = sub_raw[(sub_raw['model'] == m) & (sub_raw['q'] == q)].sort_values('unit_idx')[f'k5_{metric}'].to_numpy(dtype=np.float64)
                    assert len(q_vec) == n_u and len(o_vec) == n_u and len(w_vec) == n_u

                    out = {'model': m, 'q': q, 'beta_name': b}
                    for tag, ref in [('old', o_vec), ('wide', w_vec)]:
                        d = q_vec - ref
                        dm = float(d.mean())
                        sd = float(d.std(ddof=1))
                        half = float(sps.t.ppf(0.95, df=n_u - 1) * sd / math.sqrt(n_u))
                        rng = np.random.RandomState(b_seed)
                        idx = rng.randint(0, n_u, size=(b_it, n_u))
                        blo, bhi = np.percentile(d[idx].mean(axis=1), [5.0, 95.0])
                        p2 = signflip_two(d, sign_cache)
                        tlo, thi = dm - half, dm + half
                        wm = (tlo >= -MARGIN and thi <= MARGIN) if prim_ci == 't90' else (float(blo) >= -MARGIN and float(bhi) <= MARGIN)
                        out[f'delta_{tag}'] = dm
                        out[f't90_low_{tag}'] = tlo
                        out[f't90_high_{tag}'] = thi
                        out[f'boot90_low_{tag}'] = float(blo)
                        out[f'boot90_high_{tag}'] = float(bhi)
                        out[f'p_{tag}'] = p2
                        out[f'wm_{tag}'] = bool(wm)
                    recs.append(out)

                pho = holm([r['p_old'] for r in recs])
                phw = holm([r['p_wide'] for r in recs])
                for r, po, pw in zip(recs, pho, phw):
                    vo = verdict(r['delta_old'], po)
                    vw = verdict(r['delta_wide'], pw)
                    hs = 'SAME' if vo == vw else 'CHANGED'
                    ms = 'SAME' if r['wm_old'] == r['wm_wide'] else 'CHANGED'
                    if hs == 'CHANGED':
                        holm_chg_cnt += 1
                    if ms == 'CHANGED':
                        margin_chg_cnt += 1

                    row_c = con_csv[
                        (con_csv['cohort'] == cohort) & (con_csv['metric'] == metric)
                        & (con_csv['model'] == r['model']) & (con_csv['q'] == r['q'])
                        & (con_csv['beta_name'] == r['beta_name']) & (con_csv['level'] == level)
                    ]
                    assert len(row_c) == 1
                    rc = row_c.iloc[0]
                    for val, col in [
                        (r['delta_old'], 'delta_old'), (r['delta_wide'], 'delta_wide'),
                        (r['t90_low_old'], 't90_low_old'), (r['t90_high_old'], 't90_high_old'),
                        (r['t90_low_wide'], 't90_low_wide'), (r['t90_high_wide'], 't90_high_wide'),
                        (r['boot90_low_old'], 'boot90_low_old'), (r['boot90_high_old'], 'boot90_high_old'),
                        (r['boot90_low_wide'], 'boot90_low_wide'), (r['boot90_high_wide'], 'boot90_high_wide'),
                        (r['p_old'], 'p_signflip_old'), (r['p_wide'], 'p_signflip_wide'),
                        (float(po), 'p_holm_old'), (float(pw), 'p_holm_wide'),
                    ]:
                        max_diff = max(max_diff, abs(val - float(rc[col])))
                    if str(rc['verdict_holm_old']) != vo or str(rc['verdict_holm_wide']) != vw:
                        mismatches += 1
                    if str(rc['holm_verdict_status']) != hs or str(rc['margin_verdict_status']) != ms:
                        mismatches += 1
                    checked_rows += 1

    # 3. Verify decision.json matches independently computed counts
    dec = json.load(open(os.path.join(HERE, 'decision.json'), encoding='utf-8'))
    assert int(dec['n_distinct_fits']) == 560
    assert int(dec['verdict_changes']['holm_changed_all_metrics_all_levels']) == holm_chg_cnt
    assert int(dec['verdict_changes']['margin_changed_all_metrics_all_levels']) == margin_chg_cnt

    print(
        f'RECOMPUTE_INDEPENDENT PASS: imports={imports} checked_contrasts={checked_rows}/968 '
        f'holm_chg={holm_chg_cnt} margin_chg={margin_chg_cnt} max_diff={max_diff:.3e} mismatches={mismatches}',
        flush=True,
    )
    if mismatches > 0 or max_diff > TOL:
        sys.exit(1)


if __name__ == '__main__':
    main()
