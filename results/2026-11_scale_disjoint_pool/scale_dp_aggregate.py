#!/usr/bin/env python
"""scale_dp_aggregate.py: aggregate production part files of results/2026-11_scale_disjoint_pool/.

Reads parts/ ONLY (never smoke/). Verifies 100 percent unit completeness (1,188 units for 3 encoders,
or 792 units if --allow-2enc is explicitly passed when ViT-B/32 is blocked), verifies
step0_partition_check.json (0 pairwise patient overlap across 18 subsets, matching
bands_disjoint_pool), and imports results/2026-11_scale_v3/aggregate.py directly without modifying it.

Computes:
  - C1 concentration brackets at beta = 1 (full_18, half_a, half_b)
  - C2, C3, and S1..S5 paired tests (F1 and AUC, train_only and transductive) using BOTH:
      (a) exact stored scale_v3 verdict rule (paired-t TOST + paired-t + Holm over 11 q, margin 0.03)
      (b) subset-level percentile bootstrap 90/95 percent CIs (R_BOOT = 2000, RandomState(0)) +
          exact 2^18 sign-flip two-sided & TOST + Holm over 11 q
  - Pre-registered 9-vs-9 split-half replication (half_a k=0..8 vs half_b k=9..17) and comparison
    against stored scale_v3 (seeds 0 to 9) and scale_v3_seeds10to19 (seeds 0 to 19)
  - Pooled-over-q descriptive summaries, tuning edge checks, preprocessing arm shift, decision.json,
    summary.md, and README.md.

Aggregates only. Zero per-row data, zero em dashes.
"""
import argparse
import glob
import importlib.util
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter('ignore', pd.errors.PerformanceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
PARTS = os.path.join(HERE, 'parts')
PART_CHECK_JSON = os.path.join(HERE, 'step0_partition_check.json')
REF_STORED_S0_9 = os.path.join(RESULTS, '2026-11_scale_v3', 'paired_tests.csv')
REF_STORED_S0_9_THR = os.path.join(RESULTS, '2026-11_scale_v3', 'threshold.csv')
REF_STORED_S0_19 = os.path.join(RESULTS, '2026-11_scale_v3_seeds10to19', 'paired_tests_s0to19.csv')


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SV3_AGG = load_script('scale_v3_agg', '2026-11_scale_v3/aggregate.py')

PREPS = list(SV3_AGG.PREPS)            # ['train_only', 'transductive']
PRIMARY_PREP = SV3_AGG.PRIMARY_PREP    # 'train_only'
ALL_MODELS = list(SV3_AGG.MODELS)      # ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
TWO_MODELS = ['medsiglip-448', 'rad-dino']
Q_ORDER = list(SV3_AGG.Q_ORDER)
BETAS = list(SV3_AGG.BETAS)
RULE = SV3_AGG.RULE
C_GRID = list(SV3_AGG.C_GRID)
CONTRASTS = list(SV3_AGG.CONTRASTS)
MARGIN = float(SV3_AGG.MARGIN)         # 0.03
ALPHA = float(SV3_AGG.ALPHA)           # 0.05
K_SUBSETS = 18
SUBSETS = list(range(K_SUBSETS))
HALF_A = list(range(0, 9))
HALF_B = list(range(9, 18))
R_BOOT = 2000

ENC_LABEL = {
    'medsiglip-448': 'MedSigLIP v2 (448)',
    'rad-dino': 'RAD-DINO',
    'vit-patch32-cls': 'ViT-B/32 CLS',
}
STORED_BRACKETS = {
    'medsiglip-448': ('48', '64'),
    'rad-dino': ('48', '64'),
    'vit-patch32-cls': ('64', '96'),
}


def _half_sums(x):
    m = len(x)
    codes = np.arange(1 << m, dtype=np.int64)
    out = np.zeros(1 << m, dtype=np.float64)
    for i in range(m):
        out += (((codes >> i) & 1) * 2.0 - 1.0) * x[i]
    return out


def signflip_two_exact(d):
    """Exact two-sided paired sign-flip p-value of the mean over all 2^n assignments."""
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0 or n > 24:
        return np.nan
    if n <= 16:
        return float(SV3_AGG.signflip_p(d))
    s1 = _half_sums(d[:n // 2])
    s2 = _half_sums(d[n // 2:])
    means = np.abs(np.add.outer(s1, s2)) / n
    return float((means >= abs(float(d.mean())) - 1e-12).mean())


def signflip_one_sided_gt(x):
    """Exact one-sided sign-flip p-value testing H0: E[x] <= 0 vs H1: E[x] > 0."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0 or n > 24:
        return np.nan
    obs = float(x.mean())
    s1 = _half_sums(x[:n // 2])
    s2 = _half_sums(x[n // 2:])
    means = np.add.outer(s1, s2) / n
    return float((means >= obs - 1e-12).mean())


def signflip_tost_exact(d, margin=MARGIN):
    """Exact two one-sided sign-flip equivalence test at +/-margin."""
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    p_lo = signflip_one_sided_gt(d + margin)
    p_hi = signflip_one_sided_gt(margin - d)
    return float(max(p_lo, p_hi))


def selfcheck_signflip():
    rs = np.random.RandomState(0)
    worst = 0.0
    for n in (5, 9, 10, 12, 16):
        x = rs.normal(0.01, 0.03, size=n)
        s1 = _half_sums(x[:n // 2])
        s2 = _half_sums(x[n // 2:])
        p_split = float((np.abs(np.add.outer(s1, s2)) / n >= abs(float(x.mean())) - 1e-12).mean())
        p_ref = float(SV3_AGG.signflip_p(x))
        worst = max(worst, abs(p_split - p_ref))
    assert worst == 0.0, f'signflip selfcheck mismatch: {worst}'


def boot_cis(d, G):
    d = np.asarray(d, dtype=np.float64)
    boot = d[G].mean(axis=1)
    q025, q05, q95, q975 = np.percentile(boot, [2.5, 5.0, 95.0, 97.5])
    return float(q05), float(q95), float(q025), float(q975)


def base_verdict(v):
    if pd.isna(v):
        return 'NO DATA'
    v = str(v)
    if v.startswith('PARITY'):
        return 'PARITY'
    return v


def verdict_signflip(row):
    if np.isnan(row['p_tost_signflip_holm']):
        return 'NO DATA'
    sig = row['p_signflip_holm'] < ALPHA
    if row['p_tost_signflip_holm'] < ALPHA:
        return 'PARITY' + (' (small difference, quantum %s)' % ('lower' if row['mean_diff'] < 0 else 'higher') if sig else '')
    if sig:
        return 'QUANTUM LOWER' if row['mean_diff'] < 0 else 'QUANTUM HIGHER'
    return 'NOT SHOWN'


def compare_verdicts(v1, v2):
    b1, b2 = base_verdict(v1), base_verdict(v2)
    if b1 == 'NO DATA' or b2 == 'NO DATA':
        return 'no data'
    if b1 == b2:
        return 'repeated'
    if 'NOT SHOWN' in (b1, b2):
        return 'not repeated'
    return 'contradicted'


def verify_partition_json(models):
    assert os.path.exists(PART_CHECK_JSON), f'missing {PART_CHECK_JSON}'
    with open(PART_CHECK_JSON, 'r', encoding='utf-8') as f:
        pc = json.load(f)
    assert pc['shuffle_seed'] == 20261125, pc
    assert pc['pool_rows'] == 42837 and pc['pool_unique_patients'] == 42837, pc
    assert pc['n_subsets'] == K_SUBSETS and pc['subset_size'] == 2370, pc
    assert pc['assigned_patients'] == 42660 and pc['unused_patients'] == 177, pc
    assert pc['max_pairwise_patient_overlap'] == 0 and pc['total_pairwise_patient_overlap'] == 0, pc
    assert pc.get('matches_bands_disjoint_pool_step0') is True, pc
    for m in models:
        assert m in pc.get('encoders_checked', []), f'encoder {m} not verified in {PART_CHECK_JSON}'
    return pc


def load_parts(parts_dir, models):
    files = sorted(glob.glob(os.path.join(parts_dir, 'unit_*.csv')))
    expected_units = len(PREPS) * len(models) * len(Q_ORDER) * K_SUBSETS
    expected_rows = expected_units * len(BETAS)
    assert len(files) == expected_units, f'expected {expected_units} unit files in {parts_dir}, found {len(files)}'
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df['q_label'] = df['q_label'].astype(str)
    df['rbfcv_gamma'] = df['rbfcv_gamma'].astype(str)
    assert set(df['model'].unique()) == set(models), f'unexpected models in parts: {sorted(df["model"].unique())}'
    assert set(df['prep'].unique()) == set(PREPS), f'unexpected preps: {sorted(df["prep"].unique())}'
    assert set(df['seed'].unique()) == set(SUBSETS), f'unexpected subsets: {sorted(df["seed"].unique())}'
    assert len(df) == expected_rows, f'expected {expected_rows} rows, got {len(df)}'
    assert not df.duplicated(['prep', 'model', 'q_label', 'seed', 'beta_name']).any(), 'duplicate rows in parts'
    assert np.allclose(df['qsvm_bal_testf1_C1'], df['qsvm_bal_test_f1'], atol=1e-12), 'C=1 sweep mismatch'

    df['_p'] = df['prep'].map({p: i for i, p in enumerate(PREPS)})
    df['_m'] = df['model'].map({m: i for i, m in enumerate(ALL_MODELS)})
    df['_q'] = df['q_label'].map({q: i for i, q in enumerate(Q_ORDER)})
    df['_b'] = df['beta_name'].map({b: i for i, b in enumerate(BETAS)})
    df = df.sort_values(['_p', '_m', '_q', 'seed', '_b']).drop(columns=['_p', '_m', '_q', '_b']).reset_index(drop=True)
    return df, len(files), expected_units


def compute_threshold(df, models, reading_name):
    b1 = df[df.beta_name == '1']
    rows = []
    for prep in PREPS:
        for model in models:
            s = b1[(b1.prep == prep) & (b1.model == model)]
            if not len(s):
                continue
            mean_share = s.groupby('q_label')['frac_below_1e-3'].mean().reindex(Q_ORDER)
            nq = s.groupby('q_label')['q'].first().reindex(Q_ORDER)

            def bracket(series):
                series = series.dropna()
                above = [q for q in Q_ORDER if q in series.index and series[q] > 0.5]
                if not above:
                    return (series.index[-1] if len(series) else 'none', 'none')
                hi = above[0]
                i = Q_ORDER.index(hi)
                lo = next((q for q in reversed(Q_ORDER[:i]) if q in series.index), 'below grid')
                return (lo, hi)

            lo, hi = bracket(mean_share)
            per_sub = {}
            for sub_id, ss in s.groupby('seed'):
                k = '%s-%s' % bracket(ss.set_index('q_label')['frac_below_1e-3'].reindex(Q_ORDER))
                per_sub[k] = per_sub.get(k, 0) + 1
            row = {
                'reading': reading_name, 'prep': prep, 'model': model,
                'criterion': 'mean over subsets of share(off-diagonal K < 1e-3) > 0.5 at beta = 1',
                'q_lo_last_share_le_0.5': lo, 'q_hi_first_share_gt_0.5': hi,
                'n_subsets_min': int(s.groupby('q_label').size().min()),
                'subsets_per_bracket': '; '.join(f'{k}: {v}' for k, v in sorted(per_sub.items())),
            }
            for q in Q_ORDER:
                row[f'share_q{q}'] = float(mean_share.get(q, np.nan))
            row['qubits_full'] = int(nq.get('full'))
            rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_tests(ps, models, G_boot, reading_name):
    rows = []
    for cname, qa, cb, label in CONTRASTS:
        for metric in ['f1', 'auc']:
            for prep in PREPS:
                for model in models:
                    block = []
                    for q in Q_ORDER:
                        s = ps[(ps.prep == prep) & (ps.model == model) & (ps.q_label == q)].sort_values('seed')
                        if not len(s):
                            continue
                        d = (s[f'{qa}_{metric}'] - s[f'{cb}_{metric}']).to_numpy(dtype=np.float64)
                        st = SV3_AGG.paired_stats(d)
                        p_sf = signflip_two_exact(d)
                        p_tost_sf = signflip_tost_exact(d, MARGIN)
                        b90_lo, b90_hi, b95_lo, b95_hi = boot_cis(d, G_boot)
                        r = {
                            'reading': reading_name, 'contrast': cname, 'role': label,
                            'metric': metric, 'prep': prep, 'model': model,
                            'q_label': q, 'q': int(s.q.iloc[0]),
                            'mean_quantum': float(s[f'{qa}_{metric}'].mean()),
                            'mean_classical': float(s[f'{cb}_{metric}'].mean()),
                            'n_collapse_quantum': int(s[f'{qa}_collapse'].sum()),
                            'n_collapse_classical': int(s[f'{cb}_collapse'].sum()),
                            'n_degenerate_quantum': int(s[f'{qa}_degenerate'].sum()),
                            'n_degenerate_classical': int(s[f'{cb}_degenerate'].sum()),
                            'mean_auc_quantum': float(s[f'{qa}_auc'].mean()),
                            'mean_auc_classical': float(s[f'{cb}_auc'].mean()),
                            'n_neg': int((d < 0).sum()),
                            'n_pos': int((d > 0).sum()),
                        }
                        r.update(st)
                        r['p_signflip'] = p_sf
                        r['p_tost_signflip'] = p_tost_sf
                        r['boot_ci90_lo'] = b90_lo
                        r['boot_ci90_hi'] = b90_hi
                        r['boot_ci95_lo'] = b95_lo
                        r['boot_ci95_hi'] = b95_hi
                        r['boot_ci90_inside_margin'] = bool(b90_lo > -MARGIN and b90_hi < MARGIN)
                        block.append(r)
                    if not block:
                        continue
                    hb_tost = SV3_AGG.holm([r['p_tost'] for r in block])
                    hb_t = SV3_AGG.holm([r['p_ttest'] for r in block])
                    hb_sf = SV3_AGG.holm([r['p_signflip'] for r in block])
                    hb_tost_sf = SV3_AGG.holm([r['p_tost_signflip'] for r in block])
                    for r, a1, a2, a3, a4 in zip(block, hb_tost, hb_t, hb_sf, hb_tost_sf):
                        r['p_tost_holm'] = float(a1)
                        r['p_ttest_holm'] = float(a2)
                        r['p_signflip_holm'] = float(a3)
                        r['p_tost_signflip_holm'] = float(a4)
                        r['ci90_inside_margin_unadjusted'] = bool(r['ci90_lo'] > -MARGIN and r['ci90_hi'] < MARGIN)
                        r['verdict'] = SV3_AGG.verdict(r)
                        r['verdict_signflip'] = verdict_signflip(r)
                        r['one_class_failed'] = bool(r['n_degenerate_quantum'] > r['n_seeds'] / 2.0)
                        r['margin'] = MARGIN
                        rows.append(r)
    return pd.DataFrame(rows)


def compute_pooled_tests(ps, models, G_boot, reading_name):
    rows = []
    for cname, qa, cb, label in CONTRASTS:
        for metric in ['f1', 'auc']:
            for prep in PREPS:
                for model in models:
                    s = ps[(ps.prep == prep) & (ps.model == model)]
                    if not len(s):
                        continue
                    piv = (s[f'{qa}_{metric}'] - s[f'{cb}_{metric}']).groupby(s.seed).mean().sort_index()
                    nq = s.groupby('seed').size().reindex(piv.index)
                    piv = piv[nq == len(Q_ORDER)]
                    d = piv.to_numpy(dtype=np.float64)
                    st = SV3_AGG.paired_stats(d)
                    b90_lo, b90_hi, b95_lo, b95_hi = boot_cis(d, G_boot)
                    r = {
                        'reading': reading_name, 'contrast': cname, 'role': label,
                        'metric': metric, 'prep': prep, 'model': model,
                        'n_q_per_subset': len(Q_ORDER),
                    }
                    r.update(st)
                    r['p_signflip'] = signflip_two_exact(d)
                    r['p_tost_signflip'] = signflip_tost_exact(d, MARGIN)
                    r['boot_ci90_lo'] = b90_lo
                    r['boot_ci90_hi'] = b90_hi
                    r['boot_ci95_lo'] = b95_lo
                    r['boot_ci95_hi'] = b95_hi
                    rows.append(r)
    return pd.DataFrame(rows)


def compute_tuning(ps):
    rows = []
    for (prep, model, q), s in ps.groupby(['prep', 'model', 'q_label'], sort=False):
        def mode(x):
            return str(pd.Series(x).astype(str).mode().iloc[0])

        smallest_beta = '1/4' if q not in ('512', 'full') else RULE
        rows.append({
            'prep': prep, 'model': model, 'q_label': q, 'n_subsets': int(len(s)),
            'rbfcv_C_mode': mode(s.rbfcv_C), 'rbfcv_gamma_mode': mode(s.rbfcv_gamma),
            'rbfcv_C_at_edge_share': float(s.rbfcv_C.isin([C_GRID[0], C_GRID[-1]]).mean()),
            'rbfcv_gamma_0.01_share': float((s.rbfcv_gamma.astype(str) == '0.01').mean()),
            'rbfcv_edge_flag': bool(s.rbfcv_C.isin([C_GRID[0], C_GRID[-1]]).mean() > 0.5),
            'rbfwide_C_mode': mode(s.rbfwide_C), 'rbfwide_gamma_mult_mode': mode(s.rbfwide_gamma_mult),
            'rbfwide_C_at_edge_share': float(s.rbfwide_C.isin([C_GRID[0], C_GRID[-1]]).mean()),
            'rbfwide_gamma_min_share': float((s.rbfwide_gamma_mult == 0.01).mean()),
            'rbfwide_gamma_at_edge_share': float(s.rbfwide_gamma_mult.isin([0.01, 10]).mean()),
            'qcv_rule_C_mode': mode(s.q_cv_rule_C),
            'qcv_rule_C_at_edge_share': float(s.q_cv_rule_C.isin([C_GRID[0], C_GRID[-1]]).mean()),
            'qcv_beta1_C_mode': mode(s.q_cv_beta1_C),
            'qsel_beta_mode': mode(s.q_sel_beta),
            'qsel_smallest_beta_share': float((s.q_sel_beta.astype(str) == smallest_beta).mean()),
            'qsel_C_mode': mode(s.q_sel_C),
            'lincv_C_mode': mode(s.lincv_C),
        })
    return pd.DataFrame(rows)


def compute_prep_shift(df, ps, models):
    b1 = df[df.beta_name == '1']
    cols = [
        ('frac_below_1e-3 at beta=1', None),
        ('q_cv_rule_f1', 'q_cv_rule_f1'),
        ('rbfcv_f1', 'rbfcv_f1'),
        ('q_cv_beta1_f1', 'q_cv_beta1_f1'),
    ]
    rows = []
    for model in models:
        for q in Q_ORDER:
            r = {'model': model, 'q_label': q}
            for name, col in cols:
                if col is None:
                    t = b1[(b1.model == model) & (b1.q_label == q)].pivot(index='seed', columns='prep', values='frac_below_1e-3')
                else:
                    t = ps[(ps.model == model) & (ps.q_label == q)].pivot(index='seed', columns='prep', values=col)
                if not set(PREPS) <= set(t.columns):
                    continue
                d = (t['train_only'] - t['transductive']).dropna()
                r[f'{name}__train_only_mean'] = float(t['train_only'].mean())
                r[f'{name}__transductive_mean'] = float(t['transductive'].mean())
                r[f'{name}__diff_mean'] = float(d.mean()) if len(d) else np.nan
                r[f'{name}__diff_max_abs'] = float(d.abs().max()) if len(d) else np.nan
            t = df[(df.model == model) & (df.q_label == q) & (df.prep == 'train_only') & (df.beta_name == '1')]
            if len(t):
                r['test_frac_outside_unit_mean'] = float(t['test_frac_outside_unit'].mean())
                r['test_abs_angle_max_mean'] = float(t['test_abs_angle_max'].mean())
                r['test_abs_angle_max'] = float(t['test_abs_angle_max'].max())
            rows.append(r)
    return pd.DataFrame(rows)


def summarize_counts(tdf, vcol='verdict'):
    v = tdf[vcol].astype(str)
    par = int(v.str.startswith('PARITY').sum())
    low = int((v == 'QUANTUM LOWER').sum())
    high = int((v == 'QUANTUM HIGHER').sum())
    ns = int((v == 'NOT SHOWN').sum())
    oc_fail = int(tdf['one_class_failed'].sum()) if 'one_class_failed' in tdf.columns else 0
    low_or_fail = int(((v == 'QUANTUM LOWER') | (tdf['one_class_failed'] if 'one_class_failed' in tdf.columns else False)).sum())
    n_neg = int((tdf['mean_diff'] < 0).sum())
    return {
        'n_cells': int(len(tdf)), 'parity': par, 'quantum_lower': low,
        'quantum_higher': high, 'not_shown': ns,
        'one_class_failed': oc_fail, 'lower_or_failed': low_or_fail,
        'n_mean_diff_neg': n_neg,
    }


def build_counts_table(tests_full, tests_ha, tests_hb, stored_s0_9, models):
    rows = []
    slices = [('all_completed', models)]
    if len(models) == 3:
        slices.append(('two_enc_ms_rd', TWO_MODELS))
    for m in models:
        slices.append((m, [m]))

    for reading_name, tdf, vcol in [
        ('full_18_stored_rule', tests_full, 'verdict'),
        ('full_18_signflip_rule', tests_full, 'verdict_signflip'),
        ('half_a_stored_rule', tests_ha, 'verdict'),
        ('half_a_signflip_rule', tests_ha, 'verdict_signflip'),
        ('half_b_stored_rule', tests_hb, 'verdict'),
        ('half_b_signflip_rule', tests_hb, 'verdict_signflip'),
    ]:
        for cname, _, _, role in CONTRASTS:
            for metric in ['f1', 'auc']:
                for prep in PREPS:
                    for sname, slist in slices:
                        sub = tdf[(tdf.contrast == cname) & (tdf.metric == metric) & (tdf.prep == prep) & (tdf.model.isin(slist))]
                        if not len(sub):
                            continue
                        c = summarize_counts(sub, vcol)
                        lo = sub.loc[sub.mean_diff.idxmin()]
                        hi = sub.loc[sub.mean_diff.idxmax()]
                        rows.append({
                            'reading': reading_name, 'contrast': cname, 'role': role,
                            'metric': metric, 'prep': prep, 'slice': sname, **c,
                            'min_mean_diff': float(lo.mean_diff), 'min_cell': f'{lo.model}:{lo.q_label}',
                            'max_mean_diff': float(hi.mean_diff), 'max_cell': f'{hi.model}:{hi.q_label}',
                        })
    if stored_s0_9 is not None and len(stored_s0_9):
        for cname, _, _, role in CONTRASTS:
            for metric in ['f1', 'auc']:
                for prep in PREPS:
                    for sname, slist in slices:
                        sub = stored_s0_9[(stored_s0_9.contrast == cname) & (stored_s0_9.metric == metric) & (stored_s0_9.prep == prep) & (stored_s0_9.model.isin(slist))].copy()
                        if not len(sub):
                            continue
                        sub['one_class_failed'] = sub['n_degenerate_quantum'] > (sub['n_seeds'] / 2.0)
                        c = summarize_counts(sub, 'verdict')
                        lo = sub.loc[sub.mean_diff.idxmin()]
                        hi = sub.loc[sub.mean_diff.idxmax()]
                        rows.append({
                            'reading': 'stored_s0_9', 'contrast': cname, 'role': role,
                            'metric': metric, 'prep': prep, 'slice': sname, **c,
                            'min_mean_diff': float(lo.mean_diff), 'min_cell': f'{lo.model}:{lo.q_label}',
                            'max_mean_diff': float(hi.mean_diff), 'max_cell': f'{hi.model}:{hi.q_label}',
                        })
    return pd.DataFrame(rows)


def build_comparison(tests_full, tests_ha, tests_hb, stored_s0_9, stored_s0_19):
    key = ['contrast', 'metric', 'prep', 'model', 'q_label']
    cols_keep = key + ['mean_diff', 'ci90_lo', 'ci90_hi', 'boot_ci90_lo', 'boot_ci90_hi', 'p_tost_holm', 'p_ttest_holm', 'p_signflip_holm', 'verdict', 'verdict_signflip']
    m = tests_full[cols_keep].merge(
        tests_ha[key + ['mean_diff', 'verdict', 'verdict_signflip']],
        on=key, suffixes=('', '_half_a'),
    ).merge(
        tests_hb[key + ['mean_diff', 'verdict', 'verdict_signflip']],
        on=key, suffixes=('', '_half_b'),
    )
    m['half_a_vs_half_b'] = [compare_verdicts(a, b) for a, b in zip(m['verdict_half_a'], m['verdict_half_b'])]
    m['half_a_vs_half_b_signflip'] = [compare_verdicts(a, b) for a, b in zip(m['verdict_signflip_half_a'], m['verdict_signflip_half_b'])]
    m['full18_stored_vs_signflip'] = [compare_verdicts(a, b) for a, b in zip(m['verdict'], m['verdict_signflip'])]

    if stored_s0_9 is not None and len(stored_s0_9):
        s9 = stored_s0_9[key + ['mean_diff', 'verdict']].rename(columns={'mean_diff': 'mean_diff_stored_s0_9', 'verdict': 'verdict_stored_s0_9'})
        m = m.merge(s9, on=key, how='left')
        m['full18_vs_stored_s0_9'] = [compare_verdicts(a, b) for a, b in zip(m['verdict'], m['verdict_stored_s0_9'])]
    if stored_s0_19 is not None and len(stored_s0_19):
        s19 = stored_s0_19[key + ['mean_diff', 'verdict']].rename(columns={'mean_diff': 'mean_diff_stored_s0_19', 'verdict': 'verdict_stored_s0_19'})
        m = m.merge(s19, on=key, how='left')
        m['full18_vs_stored_s0_19'] = [compare_verdicts(a, b) for a, b in zip(m['verdict'], m['verdict_stored_s0_19'])]
    return m


def evaluate_decision(df, thr_full, tests_full, comp, models, n_units, expected_units):
    tr_thr = thr_full[(thr_full.reading == 'full_18') & (thr_full.prep == PRIMARY_PREP)]
    brackets = {}
    bracket_matches = True
    for _, r in tr_thr.iterrows():
        br = (str(r['q_lo_last_share_le_0.5']), str(r['q_hi_first_share_gt_0.5']))
        brackets[r['model']] = f'({br[0]}, {br[1]}]'
        if STORED_BRACKETS.get(r['model']) != br:
            bracket_matches = False

    c2_f1 = tests_full[(tests_full.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests_full.metric == 'f1') & (tests_full.prep == PRIMARY_PREP)]
    c2_f1_tr = tests_full[(tests_full.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests_full.metric == 'f1') & (tests_full.prep == 'transductive')]
    c2_auc = tests_full[(tests_full.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests_full.metric == 'auc') & (tests_full.prep == PRIMARY_PREP)]
    s3_f1 = tests_full[(tests_full.contrast == 'S3_Qsel_minus_RBFwide') & (tests_full.metric == 'f1') & (tests_full.prep == PRIMARY_PREP)]
    c3_f1 = tests_full[(tests_full.contrast == 'C3_Qcv_beta1_minus_RBFcv') & (tests_full.metric == 'f1') & (tests_full.prep == PRIMARY_PREP)]

    # Prep verdict differences (train_only vs transductive) on C2 F1
    a_v = c2_f1.set_index(['model', 'q_label'])['verdict']
    b_v = c2_f1_tr.set_index(['model', 'q_label'])['verdict'].reindex(a_v.index)
    prep_diff_cells = [f'{m}:{q}' for (m, q) in a_v.index if a_v[(m, q)] != b_v[(m, q)]]

    # gamma_gaussian / gamma_scale under the bandwidth rule (train_only)
    df_rule = df[(df.prep == PRIMARY_PREP) & (df.beta_name == RULE)]
    if 'gamma_gaussian_over_gamma_scale' in df_rule.columns:
        g_cell = df_rule.groupby(['model', 'q_label'])['gamma_gaussian_over_gamma_scale'].mean()
        g_ratio_cell_min = round(float(g_cell.min()), 4)
        g_ratio_cell_max = round(float(g_cell.max()), 4)
    else:
        g_ratio_cell_min, g_ratio_cell_max = None, None

    any_higher = False
    for sub in (c2_f1, c2_auc, s3_f1):
        if int((sub['verdict'] == 'QUANTUM HIGHER').sum()) > 0 or int((sub['verdict_signflip'] == 'QUANTUM HIGHER').sum()) > 0:
            any_higher = True

    c3_counts = summarize_counts(c3_f1, 'verdict')
    c3_full = c3_f1[c3_f1.q_label == 'full']
    c3_auc_full_max = float(c3_full['mean_auc_quantum'].max()) if len(c3_full) else np.nan
    unscaled_fails = (c3_counts['lower_or_failed'] > len(c3_f1) / 2.0) and (c3_auc_full_max <= 0.55)

    comp_c2_f1 = comp[(comp.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (comp.metric == 'f1') & (comp.prep == PRIMARY_PREP)]
    comp_c2_auc = comp[(comp.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (comp.metric == 'auc') & (comp.prep == PRIMARY_PREP)]

    n_contra_s0_9_f1 = int((comp_c2_f1.get('full18_vs_stored_s0_9', pd.Series(dtype=str)) == 'contradicted').sum())
    n_contra_s0_9_auc = int((comp_c2_auc.get('full18_vs_stored_s0_9', pd.Series(dtype=str)) == 'contradicted').sum())
    n_contra_half_f1 = int((comp_c2_f1['half_a_vs_half_b'] == 'contradicted').sum())
    n_contra_half_auc = int((comp_c2_auc['half_a_vs_half_b'] == 'contradicted').sum())

    if any_higher or not unscaled_fails:
        outcome = 'CONTRADICTED'
    elif bracket_matches and n_contra_s0_9_f1 == 0 and n_contra_s0_9_auc == 0 and n_contra_half_f1 == 0 and n_contra_half_auc == 0:
        outcome = 'HOLDS'
    else:
        outcome = 'PARTLY'

    dec = {
        'status': 'COMPLETE' if n_units == expected_units else 'INCOMPLETE',
        'post_hoc': True,
        'outcome': outcome,
        'n_encoders': len(models),
        'encoders': models,
        'n_subsets': K_SUBSETS,
        'n_units': int(n_units),
        'expected_units': int(expected_units),
        'primary_prep': PRIMARY_PREP,
        'margin': MARGIN,
        'alpha': ALPHA,
        'r_boot': R_BOOT,
        'c1_brackets_train_only': brackets,
        'c1_all_brackets_match_stored': bool(bracket_matches),
        'any_quantum_higher_c2_or_s3': bool(any_higher),
        'c3_unscaled_fails_majority_and_auc_collapses': bool(unscaled_fails),
        'c3_full_auc_max': round(c3_auc_full_max, 6) if not np.isnan(c3_auc_full_max) else None,
        'c2_f1_stored_rule': summarize_counts(c2_f1, 'verdict'),
        'c2_f1_signflip_rule': summarize_counts(c2_f1, 'verdict_signflip'),
        'c2_auc_stored_rule': summarize_counts(c2_auc, 'verdict'),
        'c2_auc_signflip_rule': summarize_counts(c2_auc, 'verdict_signflip'),
        's3_joint_f1_stored_rule': summarize_counts(s3_f1, 'verdict'),
        's3_joint_f1_signflip_rule': summarize_counts(s3_f1, 'verdict_signflip'),
        'c3_beta1_f1_stored_rule': c3_counts,
        'contradictions_vs_stored_s0_9': {'c2_f1': n_contra_s0_9_f1, 'c2_auc': n_contra_s0_9_auc},
        'contradictions_half_a_vs_half_b': {'c2_f1': n_contra_half_f1, 'c2_auc': n_contra_half_auc},
        'prep_c2_f1_verdict_diff_count': len(prep_diff_cells),
        'prep_c2_f1_verdict_diff_cells': prep_diff_cells,
        'gamma_gaussian_over_gamma_scale_rule_cell_mean_range': [g_ratio_cell_min, g_ratio_cell_max],
    }
    if len(models) == 3:
        dec['two_encoder_slice_c2_f1_stored_rule'] = summarize_counts(c2_f1[c2_f1.model.isin(TWO_MODELS)], 'verdict')
        dec['two_encoder_slice_c2_auc_stored_rule'] = summarize_counts(c2_auc[c2_auc.model.isin(TWO_MODELS)], 'verdict')
        dec['two_encoder_slice_s3_f1_stored_rule'] = summarize_counts(s3_f1[s3_f1.model.isin(TWO_MODELS)], 'verdict')
        dec['two_encoder_slice_c3_f1_stored_rule'] = summarize_counts(c3_f1[c3_f1.model.isin(TWO_MODELS)], 'verdict')
    return dec


def fmt(x, nd=3):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


def write_markdown(out, dec, thr, tests, pooled, tun, shift, comp, counts_df, models, pc):
    def check_no_dashes(txt, fname):
        assert '\u2014' not in txt and '\u2013' not in txt, f'em/en dash found in {fname}'

    c2_f1 = tests[(tests.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests.metric == 'f1') & (tests.prep == PRIMARY_PREP)]
    c2_auc = tests[(tests.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests.metric == 'auc') & (tests.prep == PRIMARY_PREP)]
    s3_f1 = tests[(tests.contrast == 'S3_Qsel_minus_RBFwide') & (tests.metric == 'f1') & (tests.prep == PRIMARY_PREP)]
    c3_f1 = tests[(tests.contrast == 'C3_Qcv_beta1_minus_RBFcv') & (tests.metric == 'f1') & (tests.prep == PRIMARY_PREP)]
    c2_tr = tests[(tests.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests.metric == 'f1') & (tests.prep == 'transductive')]
    c2_auc_tr = tests[(tests.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (tests.metric == 'auc') & (tests.prep == 'transductive')]

    n_cells = len(c2_f1)
    d2 = dec['c2_f1_stored_rule']
    d2s = dec['c2_f1_signflip_rule']
    da = dec['c2_auc_stored_rule']
    das = dec['c2_auc_signflip_rule']
    ds3 = dec['s3_joint_f1_stored_rule']
    dc3 = dec['c3_beta1_f1_stored_rule']

    # ---- README.md
    R = [
        '# Scale concentration and bandwidth rule on 18 patient-disjoint pool subsets (post hoc)',
        '',
        f'Status of the aggregate: **{dec["status"]}** ({dec["n_units"]} of {dec["expected_units"]} unit CSVs in `parts/`, {dec["n_encoders"]} encoders, {K_SUBSETS} strictly patient-disjoint subsets of 2,370 patients, 0 pairwise patient overlap across all 153 subset pairs). This experiment is **post hoc** (specified and run after `results/2026-11_scale_v3` and `results/2026-11_scale_v3_seeds10to19` were completed).',
        '',
        f'Pre-registered overall outcome vs stored `results/2026-11_scale_v3`: **{dec["outcome"]}**.',
        '',
        '## Verdict in plain words (primary arm `train_only`, post hoc)',
        '',
        f'- **Concentration threshold at `beta = 1` (criterion C1):** '
        + '; '.join(f'{ENC_LABEL[m]} {dec["c1_brackets_train_only"][m]}' for m in models)
        + f' (all match stored `scale_v3`: {dec["c1_all_brackets_match_stored"]}).',
        f'- **With the bandwidth rule (`beta = 1/sqrt(q/16)`), test F1 (`C2_primary_Qcv_rule_minus_RBFcv`, {n_cells} cells):** '
        + ('the quantum kernel **does not gain in any cell**' if d2['quantum_higher'] == 0 else f'QUANTUM HIGHER in {d2["quantum_higher"]} cells')
        + f'. Under the stored paired-t TOST/Holm rule (margin 0.03): **{d2["parity"]} PARITY, {d2["quantum_lower"]} QUANTUM LOWER, {d2["quantum_higher"]} QUANTUM HIGHER, {d2["not_shown"]} NOT SHOWN** ({d2["n_mean_diff_neg"]} of {n_cells} mean differences negative). '
        + f'Under the exact `2^18` sign-flip TOST/Holm rule: **{d2s["parity"]} PARITY, {d2s["quantum_lower"]} QUANTUM LOWER, {d2s["quantum_higher"]} QUANTUM HIGHER, {d2s["not_shown"]} NOT SHOWN**.',
        f'- **Same contrast, test AUC (`train_only`):** stored rule **{da["parity"]} PARITY, {da["quantum_lower"]} QUANTUM LOWER, {da["quantum_higher"]} QUANTUM HIGHER, {da["not_shown"]} NOT SHOWN** '
        + f'(exact `2^18` sign-flip rule: **{das["parity"]} PARITY, {das["quantum_lower"]} QUANTUM LOWER, {das["quantum_higher"]} QUANTUM HIGHER, {das["not_shown"]} NOT SHOWN**). '
        + f'On `transductive`: {summarize_counts(c2_auc_tr, "verdict")["parity"]} of {len(c2_auc_tr)} PARITY.',
        f'- **Jointly tuned bandwidth and C vs wide RBF (`S3_Qsel_minus_RBFwide`, test F1, `train_only`):** stored rule **{ds3["parity"]} PARITY, {ds3["quantum_lower"]} QUANTUM LOWER, {ds3["quantum_higher"]} QUANTUM HIGHER, {ds3["not_shown"]} NOT SHOWN**.',
        f'- **Without the rule (`beta = 1`, `C3_Qcv_beta1_minus_RBFcv`, test F1, `train_only`):** **{dc3["lower_or_failed"]} of {n_cells}** cells are QUANTUM LOWER ({dc3["quantum_lower"]}) or failed by the one-class clause ({dc3["one_class_failed"]} total one-class in `>= 10` of 18 subsets); PARITY {dc3["parity"]}, QUANTUM HIGHER {dc3["quantum_higher"]}, NOT SHOWN {dc3["not_shown"]}. Max test AUC at `q = full` is `{fmt(dec["c3_full_auc_max"])}`.',
        f'- **9-vs-9 split-half replication (`k = 0..8` vs `k = 9..17`, strictly patient-disjoint halves, `train_only` C2):** '
        + f'contradictions between halves = {dec["contradictions_half_a_vs_half_b"]["c2_f1"]} (F1) and {dec["contradictions_half_a_vs_half_b"]["c2_auc"]} (AUC); '
        + f'contradictions vs stored `scale_v3` seeds 0 to 9 = {dec["contradictions_vs_stored_s0_9"]["c2_f1"]} (F1) and {dec["contradictions_vs_stored_s0_9"]["c2_auc"]} (AUC).',
    ]
    if len(models) == 3:
        s2f = dec['two_encoder_slice_c2_f1_stored_rule']
        s2a = dec['two_encoder_slice_c2_auc_stored_rule']
        s2j = dec['two_encoder_slice_s3_f1_stored_rule']
        s2c3 = dec['two_encoder_slice_c3_f1_stored_rule']
        R.append(
            f'- **2-encoder slice (MedSigLIP v2 + RAD-DINO, 22 cells, `train_only`, stored rule):** '
            f'C2 F1 = {s2f["parity"]}/{s2f["quantum_lower"]}/{s2f["quantum_higher"]}/{s2f["not_shown"]}, '
            f'C2 AUC = {s2a["parity"]}/{s2a["quantum_lower"]}/{s2a["quantum_higher"]}/{s2a["not_shown"]}, '
            f'S3 joint F1 = {s2j["parity"]}/{s2j["quantum_lower"]}/{s2j["quantum_higher"]}/{s2j["not_shown"]}, '
            f'C3 beta=1 lower/failed = {s2c3["lower_or_failed"]} of 22.'
        )

    R += [
        '',
        '## Result 1 (criterion C1): concentration threshold at `beta = 1`',
        '',
        '| encoder | arm | bracket `(q_lo, q_hi]` | share at `q_lo` | share at `q_hi` | subsets per bracket |',
        '|---|---|---|---|---|---|',
    ]
    for _, r in thr[thr.reading == 'full_18'].iterrows():
        lo, hi = r['q_lo_last_share_le_0.5'], r['q_hi_first_share_gt_0.5']
        R.append(f'| {ENC_LABEL[r.model]} | {r.prep} | ({lo}, {hi}] | {fmt(r.get(f"share_q{lo}", np.nan))} | {fmt(r.get(f"share_q{hi}", np.nan))} | {r.subsets_per_bracket} |')

    R += [
        '',
        '## Result 2 (criterion C2): with the bandwidth rule (`train_only`, test F1, 18 disjoint subsets)',
        '',
        '| encoder | q | Q_cv F1 | RBF_cv F1 | mean diff | paired-t 90% CI | boot 90% CI | TOST p (Holm) | t p (Holm) | sf2^18 p (Holm) | stored verdict | signflip verdict | AUC diff | AUC verdict | S3 joint verdict |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    auc_idx = c2_auc.set_index(['model', 'q_label'])
    s3_idx = s3_f1.set_index(['model', 'q_label'])
    for _, r in c2_f1.iterrows():
        ra = auc_idx.loc[(r.model, r.q_label)]
        rj = s3_idx.loc[(r.model, r.q_label)]
        R.append(
            f'| {ENC_LABEL[r.model]} | {r.q_label} | {r.mean_quantum:.3f} | {r.mean_classical:.3f} | '
            f'{r.mean_diff:+.3f} | [{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}] | [{r.boot_ci90_lo:+.3f}, {r.boot_ci90_hi:+.3f}] | '
            f'{r.p_tost_holm:.3g} | {r.p_ttest_holm:.3g} | {r.p_signflip_holm:.3g} | '
            f'{r.verdict} | {r.verdict_signflip} | {ra.mean_diff:+.3f} | {ra.verdict} | {rj.verdict} |'
        )

    R += [
        '',
        '## Pooled over q (descriptive, `C2_primary_Qcv_rule_minus_RBFcv`, 18 disjoint subsets)',
        '',
        '| encoder | metric | arm | mean diff | paired-t 90% CI | boot 90% CI | exact 2^18 signflip p |',
        '|---|---|---|---|---|---|---|',
    ]
    for _, r in pooled[pooled.contrast == 'C2_primary_Qcv_rule_minus_RBFcv'].iterrows():
        R.append(
            f'| {ENC_LABEL[r.model]} | {r.metric} | {r.prep} | {r.mean_diff:+.4f} | '
            f'[{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | [{r.boot_ci90_lo:+.4f}, {r.boot_ci90_hi:+.4f}] | {r.p_signflip:.4g} |'
        )

    R += [
        '',
        '## Result 3 (criterion C3): without the rule (`beta = 1`, `train_only`, 18 disjoint subsets)',
        '',
        '| encoder | Q_cv fails from q | Q_cv one-class >= 10/18 at q | lower or failed | F1 at full (Q_cv / Q_C1 / RBF_cv) | AUC at full (Q_cv / RBF_cv) |',
        '|---|---|---|---|---|---|',
    ]
    s5_f1 = tests[(tests.contrast == 'S5_QC1_beta1_minus_RBFcv') & (tests.metric == 'f1') & (tests.prep == PRIMARY_PREP)]
    for m in models:
        a = c3_f1[c3_f1.model == m]
        b = s5_f1[s5_f1.model == m]
        fa = a[(a.verdict == 'QUANTUM LOWER') & (a.mean_diff < -MARGIN)]
        oc = a[a.one_class_failed]
        c_m = summarize_counts(a, 'verdict')
        af = a[a.q_label == 'full'].iloc[0]
        bf = b[b.q_label == 'full'].iloc[0]
        R.append(
            f'| {ENC_LABEL[m]} | {fa.iloc[0].q_label if len(fa) else "none"} | '
            f'{", ".join(oc.q_label) if len(oc) else "none"} | {c_m["lower_or_failed"]}/{len(a)} | '
            f'{af.mean_quantum:.3f} / {bf.mean_quantum:.3f} / {af.mean_classical:.3f} | '
            f'{af.mean_auc_quantum:.3f} / {af.mean_auc_classical:.3f} |'
        )

    R += [
        '',
        '## 9-vs-9 split-half replication and comparison vs stored `scale_v3` (`train_only`, C2 primary)',
        '',
        '| metric | comparison | repeated | not repeated | contradicted | total cells |',
        '|---|---|---|---|---|---|',
    ]
    for met in ('f1', 'auc'):
        sub = comp[(comp.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (comp.metric == met) & (comp.prep == PRIMARY_PREP)]
        for col, lbl in [
            ('half_a_vs_half_b', 'half_a (k=0..8) vs half_b (k=9..17), stored rule'),
            ('half_a_vs_half_b_signflip', 'half_a (k=0..8) vs half_b (k=9..17), signflip rule'),
            ('full18_stored_vs_signflip', 'full_18 stored rule vs full_18 signflip rule'),
            ('full18_vs_stored_s0_9', 'full_18 vs stored scale_v3 (seeds 0 to 9)'),
            ('full18_vs_stored_s0_19', 'full_18 vs stored scale_v3_seeds10to19 (seeds 0 to 19)'),
        ]:
            if col not in sub.columns:
                continue
            vc = sub[col].value_counts()
            R.append(f'| {met} | {lbl} | {int(vc.get("repeated", 0))} | {int(vc.get("not repeated", 0))} | {int(vc.get("contradicted", 0))} | {len(sub)} |')

    R += [
        '',
        '## Secondary contrasts summary (`train_only`, test F1, 18 disjoint subsets, stored rule)',
        '',
        '| contrast | encoder | PARITY | QUANTUM LOWER | QUANTUM HIGHER | NOT SHOWN | min diff (q) | max diff (q) |',
        '|---|---|---|---|---|---|---|---|',
    ]
    cs = counts_df[(counts_df.reading == 'full_18_stored_rule') & (counts_df.metric == 'f1') & (counts_df.prep == PRIMARY_PREP) & (counts_df.slice.isin(models))]
    for _, r in cs.iterrows():
        R.append(f'| {r.contrast} | {ENC_LABEL[r.slice]} | {r.parity} | {r.quantum_lower} | {r.quantum_higher} | {r.not_shown} | {r.min_mean_diff:+.3f} ({r.min_cell.split(":")[1]}) | {r.max_mean_diff:+.3f} ({r.max_cell.split(":")[1]}) |')

    R += [
        '',
        '## Sensitivity arm (`transductive`, C2 test F1) and preprocessing shift',
        '',
        f'- `transductive` C2 F1 counts (stored rule): '
        + ', '.join(f'{k}={v}' for k, v in summarize_counts(c2_tr, 'verdict').items() if k in ('parity', 'quantum_lower', 'quantum_higher', 'not_shown')) + '.',
        f'- C2 F1 verdict changes between `train_only` and `transductive`: {dec["prep_c2_f1_verdict_diff_count"]} of {n_cells}'
        + (f' ({", ".join(dec["prep_c2_f1_verdict_diff_cells"])})' if dec['prep_c2_f1_verdict_diff_cells'] else '') + '.',
        f'- Under the bandwidth rule (`train_only`), cell-mean `0.75 * beta^2 / gamma_scale` ranges from `{dec["gamma_gaussian_over_gamma_scale_rule_cell_mean_range"][0]}` to `{dec["gamma_gaussian_over_gamma_scale_rule_cell_mean_range"][1]}`.',
        f'- Largest mean share of test angles outside `[-1, 1]` on `train_only`: `{shift["test_frac_outside_unit_mean"].max():.4f}` (max abs test angle across subsets: `{shift["test_abs_angle_max"].max():.3f}`).',
        '',
        '## Tuning checks (`tuning_summary.csv`)',
        '',
        f'- `RBF_cv` picks `C` at a grid edge in `> 50%` of subsets in {int(tun["rbfcv_edge_flag"].sum())} of {len(tun)} `(prep, encoder, q)` cells.',
        f'- `RBF_cv` picks `gamma = 0.01` in {tun["rbfcv_gamma_0.01_share"].mean() * 100:.1f} percent of all fits (`train_only`: {tun[tun.prep == PRIMARY_PREP]["rbfcv_gamma_0.01_share"].mean() * 100:.1f} percent).',
        f'- `Q_sel` picks the smallest `beta` of its grid in {tun[tun.prep == PRIMARY_PREP]["qsel_smallest_beta_share"].mean() * 100:.1f} percent of `train_only` fits.',
        '',
        '## Limits',
        '',
        '- Post hoc: designed and run after `results/2026-11_scale_v3` and `results/2026-11_scale_v3_seeds10to19` were completed.',
        '- Single dataset and label (MIMIC-CXR insurance type, `Private = 1`), `n_train = 1,896`, `n_test = 237` per subset, pool prevalence 31.81 percent.',
        '- Partition verified in `step0_partition_check.json`: 42,837 unique patients, 18 disjoint subsets of 2,370 (42,660 assigned, 177 unused, 0 pairwise patient overlap across all 153 pairs).',
        '- Exact MPS simulation: no shot noise and no device noise.',
        '- `NOT SHOWN` means 18 subsets do not settle the cell; it is neither evidence of parity nor evidence of a difference.',
        '',
        '## Files',
        '',
        '| file | content |',
        '|---|---|',
        '| `RUNBOOK.md` | pre-registered design, arms, criteria, readings, and dated amendments |',
        '| `scale_dp_run.py`, `scale_dp_aggregate.py` | runner (imports `scale_v3/run.py`) and aggregator (imports `scale_v3/aggregate.py`) |',
        '| `scale_dp_*.sbatch` | Slurm scripts (smoke, 2-enc array, ViT array, straggler unit, aggregate) |',
        '| `step0_partition_check.json` | aggregate partition verification (0 pairwise patient overlap, matches `bands_disjoint_pool`) |',
        '| `scale_all.csv`, `scale_summary.csv` | per-subset and across-subset aggregate metrics (zero per-row data) |',
        '| `threshold.csv` | C1 concentration shares and brackets for `full_18`, `half_a`, and `half_b` |',
        '| `paired_tests.csv`, `pooled_tests.csv` | all 7 contrasts (F1 and AUC, both preps) with paired-t, bootstrap 90/95% CIs, exact 2^18 sign-flip + Holm |',
        '| `split_half_tests.csv`, `split_half_comparison.csv` | 9-vs-9 disjoint split-half replication and cell-by-cell comparison vs stored `scale_v3` |',
        '| `counts_summary.csv`, `tuning_summary.csv`, `prep_shift.csv` | verdict count summaries, hyperparameter grid-edge checks, preprocessing shifts |',
        '| `decision.json`, `summary.md`, `README.md`, `REPRODUCE.md` | structured verdict, full summary tables, plain-words report, reproduction instructions |',
        '| `jobs_submitted.txt`, `parts_checksums.md5`, `checksums.md5` | Slurm job log and MD5 verification manifests |',
    ]
    readme_txt = '\n'.join(R) + '\n'
    check_no_dashes(readme_txt, 'README.md')
    with open(os.path.join(out, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(readme_txt)

    # ---- summary.md
    S = [
        f'# Scale on 18 patient-disjoint pool subsets: full summary ({dec["status"]}, {dec["outcome"]}, post hoc)',
        '',
        f'{dec["n_units"]} of {dec["expected_units"]} unit CSVs in `parts/`, {dec["n_encoders"]} encoders, {K_SUBSETS} disjoint subsets (`SHUFFLE_SEED = 20261125`, 0 pairwise patient overlap).',
        '',
        '## C1. Concentration shares at `beta = 1` (`full_18`, `half_a`, `half_b`)',
        '',
        '| reading | arm | encoder | ' + ' | '.join(f'q={q}' for q in Q_ORDER) + ' | bracket | subsets per bracket |',
        '|---|---|---|' + '---|' * (len(Q_ORDER) + 2),
    ]
    for _, r in thr.iterrows():
        S.append(
            f'| {r.reading} | {r.prep} | {r.model} | '
            + ' | '.join(fmt(r[f'share_q{q}']) for q in Q_ORDER)
            + f' | ({r["q_lo_last_share_le_0.5"]}, {r["q_hi_first_share_gt_0.5"]}] | {r.subsets_per_bracket} |'
        )
    S += [
        '',
        '## Verdict counts across readings (primary arm `train_only`)',
        '',
        '| reading | contrast | metric | slice | PARITY | LOWER | HIGHER | NOT SHOWN | lower_or_failed | neg_mean | min diff (cell) | max diff (cell) |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    key_c = ['C2_primary_Qcv_rule_minus_RBFcv', 'C3_Qcv_beta1_minus_RBFcv', 'S3_Qsel_minus_RBFwide']
    sub_c = counts_df[(counts_df.prep == PRIMARY_PREP) & (counts_df.contrast.isin(key_c)) & (counts_df.slice.isin(['all_completed', 'two_enc_ms_rd']))]
    for _, r in sub_c.iterrows():
        S.append(
            f'| {r.reading} | {r.contrast} | {r.metric} | {r.slice} | {r.parity} | {r.quantum_lower} | '
            f'{r.quantum_higher} | {r.not_shown} | {r.lower_or_failed} | {r.n_mean_diff_neg}/{r.n_cells} | '
            f'{r.min_mean_diff:+.3f} ({r.min_cell}) | {r.max_mean_diff:+.3f} ({r.max_cell}) |'
        )
    S += [
        '',
        '## Cell-by-cell comparison (`train_only`, C2 primary F1)',
        '',
        '| encoder | q | full_18 diff | full_18 stored | full_18 signflip | half_a (k=0..8) | half_b (k=9..17) | half_a vs half_b | stored s0-9 | full_18 vs s0-9 |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    c_f1 = comp[(comp.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & (comp.metric == 'f1') & (comp.prep == PRIMARY_PREP)]
    for _, r in c_f1.iterrows():
        S.append(
            f'| {r.model} | {r.q_label} | {r.mean_diff:+.3f} | {r.verdict} | {r.verdict_signflip} | '
            f'{r.verdict_half_a} ({r.mean_diff_half_a:+.3f}) | {r.verdict_half_b} ({r.mean_diff_half_b:+.3f}) | '
            f'{r.half_a_vs_half_b} | {r.get("verdict_stored_s0_9", "-")} | {r.get("full18_vs_stored_s0_9", "-")} |'
        )
    sum_txt = '\n'.join(S) + '\n'
    check_no_dashes(sum_txt, 'summary.md')
    with open(os.path.join(out, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(sum_txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--allow-2enc', action='store_true', help='explicitly aggregate 2-encoder slice (MedSigLIP + RAD-DINO) if ViT-B/32 is blocked')
    a = ap.parse_args()

    selfcheck_signflip()
    models = TWO_MODELS if a.allow_2enc else ALL_MODELS
    pc = verify_partition_json(models)
    df, n_units, expected_units = load_parts(a.parts, models)
    os.makedirs(a.out, exist_ok=True)

    df.to_csv(os.path.join(a.out, 'scale_all.csv'), index=False)

    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ('seed', 'subset', 'q')]
    g = df.groupby(['prep', 'model', 'q_label', 'q', 'beta_name'], sort=False)
    summ = g[num].agg(['mean', 'std']).reset_index()
    summ.columns = ['_'.join(c).rstrip('_') for c in summ.columns]
    summ.insert(5, 'n_subsets', g.size().values)
    summ.to_csv(os.path.join(a.out, 'scale_summary.csv'), index=False)

    df_ha = df[df.seed.isin(HALF_A)].copy()
    df_hb = df[df.seed.isin(HALF_B)].copy()

    thr = pd.concat([
        compute_threshold(df, models, 'full_18'),
        compute_threshold(df_ha, models, 'half_a'),
        compute_threshold(df_hb, models, 'half_b'),
    ], ignore_index=True)
    thr.to_csv(os.path.join(a.out, 'threshold.csv'), index=False)

    ps = SV3_AGG.per_seed_table(df)
    ps_ha = ps[ps.seed.isin(HALF_A)].copy()
    ps_hb = ps[ps.seed.isin(HALF_B)].copy()

    G_18 = np.random.RandomState(0).randint(0, K_SUBSETS, size=(R_BOOT, K_SUBSETS))
    G_9 = np.random.RandomState(0).randint(0, 9, size=(R_BOOT, 9))

    tests_full = compute_paired_tests(ps, models, G_18, 'full_18')
    tests_ha = compute_paired_tests(ps_ha, models, G_9, 'half_a')
    tests_hb = compute_paired_tests(ps_hb, models, G_9, 'half_b')

    tests_full.to_csv(os.path.join(a.out, 'paired_tests.csv'), index=False)
    pd.concat([tests_ha, tests_hb], ignore_index=True).to_csv(os.path.join(a.out, 'split_half_tests.csv'), index=False)

    pooled = compute_pooled_tests(ps, models, G_18, 'full_18')
    pooled.to_csv(os.path.join(a.out, 'pooled_tests.csv'), index=False)

    tun = compute_tuning(ps)
    tun.to_csv(os.path.join(a.out, 'tuning_summary.csv'), index=False)

    shift = compute_prep_shift(df, ps, models)
    shift.to_csv(os.path.join(a.out, 'prep_shift.csv'), index=False)

    stored_s0_9 = pd.read_csv(REF_STORED_S0_9) if os.path.exists(REF_STORED_S0_9) else None
    if stored_s0_9 is not None:
        stored_s0_9['q_label'] = stored_s0_9['q_label'].astype(str)
    stored_s0_19 = pd.read_csv(REF_STORED_S0_19) if os.path.exists(REF_STORED_S0_19) else None
    if stored_s0_19 is not None:
        stored_s0_19['q_label'] = stored_s0_19['q_label'].astype(str)

    comp = build_comparison(tests_full, tests_ha, tests_hb, stored_s0_9, stored_s0_19)
    comp.to_csv(os.path.join(a.out, 'split_half_comparison.csv'), index=False)

    counts_df = build_counts_table(tests_full, tests_ha, tests_hb, stored_s0_9, models)
    counts_df.to_csv(os.path.join(a.out, 'counts_summary.csv'), index=False)

    dec = evaluate_decision(df, thr, tests_full, comp, models, n_units, expected_units)
    with open(os.path.join(a.out, 'decision.json'), 'w', encoding='utf-8') as f:
        json.dump(dec, f, indent=2)

    write_markdown(a.out, dec, thr, tests_full, pooled, tun, shift, comp, counts_df, models, pc)
    print('aggregation complete:', json.dumps({
        'status': dec['status'], 'outcome': dec['outcome'],
        'n_units': dec['n_units'], 'n_encoders': dec['n_encoders'],
        'c2_f1_stored_rule': dec['c2_f1_stored_rule'],
        'c2_f1_signflip_rule': dec['c2_f1_signflip_rule'],
        'c2_auc_stored_rule': dec['c2_auc_stored_rule'],
        's3_joint_f1_stored_rule': dec['s3_joint_f1_stored_rule'],
        'c3_beta1_f1_stored_rule': dec['c3_beta1_f1_stored_rule'],
    }), flush=True)


if __name__ == '__main__':
    main()
