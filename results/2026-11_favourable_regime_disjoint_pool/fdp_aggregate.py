#!/usr/bin/env python
"""fdp_aggregate.py: aggregate Tier 2a and Tier 2b production part files of
results/2026-11_favourable_regime_disjoint_pool/.

Reads parts/ ONLY (never smoke/). Verifies 100 percent completeness (720 Tier 2a + 180 Tier 2b units),
verifies step0_partition_check.json matches results/2026-11_bands_disjoint_pool/step0_partition_check.json
with zero pairwise patient overlap, recomputes stored reference leads directly from stored part files,
computes exact 2^18 two-sided paired sign-flip tests, 90 percent subset-level bootstrap CIs, m=12 and
2-map Holm adjustments, pre-registered 9-vs-9 split-half checks, and Tier 2a + Tier 2b outcomes.

Imports statistical helpers from stored scripts without modifying them:
  - results/2026-11_favourable_regime/fv_aggregate.py (signflip_two_sided, holm)
  - results/2026-11_favourable_regime_comparators_mlp/qcp_grid.py (shares_of, edges, stage_grids.json)

Aggregates only are read, written, and printed. Zero per-row data or em dashes. No git commands.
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
RESULTS = os.path.dirname(HERE)
STORED_FTO = os.path.join(RESULTS, '2026-11_favourable_regime_train_only')
STORED_FV = os.path.join(RESULTS, '2026-11_favourable_regime')
STORED_DP = os.path.join(RESULTS, '2026-11_bands_disjoint_pool')
QCP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp')

MODELS = ['medsiglip-448-v2', 'rad-dino']
NAME = {'medsiglip-448-v2': 'MedSigLIP-448 v2', 'rad-dino': 'RAD-DINO'}
VARIANTS = ['bsp_r2', 'bsp_b1']
PREPS = ['train_only', 'transductive']
QS = [4, 6, 8, 11, 16]
K_SUBSETS = 18
SUBSETS = list(range(K_SUBSETS))
SPLIT_HALF_SEED = 2026112502
R_BOOT = 2000
ALPHA = 0.05
FAMILY_SCREEN = 12
FLOOR = 0.5

COMPARATORS = {
    'rbf_tuned': 'pca_svm_rbf',
    'lin_tuned': 'lin_tuned',
    'bestpooled': 'bestpooled',
    'bestpca': 'bestpca',
    'rbf_c1': 'rbf_c1',
    'lin_c1': 'lin_c1',
    'bestpooled_oracle': 'bestpooled_oracle',
}
DECISION_COMPARATORS = ['rbf_tuned', 'lin_tuned', 'bestpooled']
TOP1_COMPARATORS = ['rbf_tuned', 'lin_tuned', 'rbf_c1', 'lin_c1']
QARMS = ['q_tuned', 'q_c1']
METRICS = ['acc', 'bacc', 'f1', 'auc']
GEO = ['g_rbf_to_q', 'g_lin_to_q', 'g_q_to_rbf', 'g_centred_rbf_to_q_union',
       'offdiag_mean', 'offdiag_frac_lt_1e-3', 'eff_rank']

CONTROLS_NOT_RUN = [
    {'control': 'full_hgb_rt', 'description': 'Retuned gradient boosting on full embedding (72 pts)',
     'estimated_cpu_hours_180u': 604, 'note': 'not run, estimated 604 CPU hours (combined PCA+full 621 CPU hours; picked in 0 of 200 stored units)'},
    {'control': 'full_mlp_s1', 'description': 'Perceptron widening stage 1 on full embedding',
     'estimated_cpu_hours_180u': 649, 'note': 'not run, estimated 649 CPU hours (combined stage 1 PCA+full 765 CPU hours; picked in 0 of 200 stored units)'},
    {'control': 'pca_mlp_s2', 'description': 'Perceptron widening stage 2 on PCA',
     'estimated_cpu_hours_180u': 651, 'note': 'not run, estimated 651 CPU hours'},
    {'control': 'pca_mlp_s3', 'description': 'Perceptron widening stage 3 on PCA',
     'estimated_cpu_hours_180u': 3029, 'note': 'not run, estimated 3,029 CPU hours (3,809 CPU hours from per-fit sum)'},
    {'control': 'pca_mlp_s4', 'description': 'Perceptron widening stage 4 on PCA (comparators_mlp_ext)',
     'estimated_cpu_hours_180u': 13037, 'note': 'not run, estimated 13,037 to 14,174 CPU hours'},
]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FV_AGG = _load_module('fv_agg_ref', os.path.join(STORED_FV, 'fv_aggregate.py'))
G = _load_module('qcp_grid_ref', os.path.join(QCP_DIR, 'qcp_grid.py'))
signflip_two_sided = FV_AGG.signflip_two_sided
holm = FV_AGG.holm

with open(os.path.join(QCP_DIR, 'stage_grids.json')) as _f:
    STAGE_GRIDS = json.load(_f)['stages']


def boot_ci_90(d):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n == 0:
        return np.nan, np.nan
    rng = np.random.RandomState(0)
    idx = rng.randint(0, n, size=(R_BOOT, n))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def paired_stats(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    p = signflip_two_sided(d) if n else np.nan
    lo, hi = boot_ci_90(d)
    p12 = min(1.0, FAMILY_SCREEN * p) if not np.isnan(p) else np.nan
    return {
        'n_subsets': int(n),
        'mean_quantum': float(a.mean()) if n else np.nan,
        'mean_comparator': float(b.mean()) if n else np.nan,
        'delta_mean': float(d.mean()) if n else np.nan,
        'delta_sd': float(d.std(ddof=1)) if n > 1 else np.nan,
        'ci90_lo': lo,
        'ci90_hi': hi,
        'wins': int((d > 1e-12).sum()),
        'ties': int((np.abs(d) <= 1e-12).sum()),
        'losses': int((d < -1e-12).sum()),
        'p_two_sided': p,
        'p_adj_12': p12,
        'reading_adj_12': ('ahead' if d.mean() > 0 else 'behind') if (not np.isnan(p12) and p12 < ALPHA) else 'not separated',
    }


def classify_outcome(t1_cells, ratios):
    t1 = all(t1_cells.values())
    t2 = all(v >= FLOOR for v in ratios.values())
    if t1 and t2:
        return 'LEAD HOLDS'
    nonlinear_ahead = any(t1_cells.get(f'{m}/{c}', False) for m in MODELS for c in ('rbf_tuned', 'bestpooled'))
    return 'PARTLY' if nonlinear_ahead else 'NOT HELD'


def verify_partition():
    here_p = os.path.join(HERE, 'step0_partition_check.json')
    ref_p = os.path.join(STORED_DP, 'step0_partition_check.json')
    assert os.path.exists(here_p), f'missing {here_p}'
    with open(here_p) as f:
        cur = json.load(f)
    with open(ref_p) as f:
        ref = json.load(f)
    assert cur == ref, f'step0_partition_check.json differs from bands_disjoint_pool: {cur} != {ref}'
    assert cur['pool_unique_patients'] == 42837
    assert cur['n_subsets'] == K_SUBSETS and cur['subset_size'] == 2370
    assert cur['max_pairwise_patient_overlap'] == 0 and cur['total_pairwise_patient_overlap'] == 0
    return cur


def load_stored_refs():
    """Recompute stored reference leads from stored part files and check against stored summary tables."""
    # 1. Stored train_only (bsp_r2)
    fto_files = sorted(glob.glob(os.path.join(STORED_FTO, 'parts', '*_bsp_r2_q*_s*.csv')))
    fto_df = pd.concat([pd.read_csv(f) for f in fto_files], ignore_index=True)
    fto_csv = pd.read_csv(os.path.join(STORED_FTO, 'contrasts.csv'))
    fto_csv = fto_csv[fto_csv.prep == 'train_only']
    seedsets = {'s0-9': list(range(0, 10)), 's10-19': list(range(10, 20)), 's0-19': list(range(0, 20))}

    stored_rows = []
    worst_diff = 0.0
    for ss, seeds in seedsets.items():
        for m in MODELS:
            sub = fto_df[(fto_df.label == 'huang') & (fto_df.model == m) & (fto_df.degenerate == 0) & fto_df.seed.isin(seeds)]
            for cname in DECISION_COMPARATORS:
                cpre = COMPARATORS[cname]
                qa = sub.groupby('seed')['q_tuned_acc'].mean()
                ca = sub.groupby('seed')[f'{cpre}_acc'].mean()
                d = (qa - ca).to_numpy(float)
                p = signflip_two_sided(d)
                ref = fto_csv[(fto_csv.seedset == ss) & (fto_csv.model == m) & (fto_csv.comparator == cname)].iloc[0]
                worst_diff = max(worst_diff, abs(float(d.mean()) - float(ref.delta_mean)), abs(p - float(ref.p_two_sided)))
                stored_rows.append({
                    'source': 'stored_train_only', 'prep': 'train_only', 'seedset': ss,
                    'variant': 'bsp_r2', 'model': m, 'comparator': cname,
                    'n_seeds': len(d), 'delta_mean': float(d.mean()),
                    'wins': int((d > 1e-12).sum()), 'p_two_sided': p, 'p_adj_12': min(1.0, 12.0 * p),
                })

    # 2. Stored transductive (bsp_r2 and bsp_b1)
    fv_ml = pd.read_csv(os.path.join(STORED_FV, 'map_level.csv'))
    fv_ml = fv_ml[(fv_ml.label == 'huang') & (fv_ml.quantum_arm == 'q_tuned') & (fv_ml.metric == 'acc')]
    for v in VARIANTS:
        v_files = sorted(glob.glob(os.path.join(STORED_FV, 'parts', f'*_{v}_q*_s*.csv')))
        v_df = pd.concat([pd.read_csv(f) for f in v_files], ignore_index=True)
        for ss, seeds in seedsets.items():
            for m in MODELS:
                sub = v_df[(v_df.label == 'huang') & (v_df.model == m) & (v_df.degenerate == 0) & v_df.seed.isin(seeds)]
                for cname in DECISION_COMPARATORS:
                    cpre = COMPARATORS[cname]
                    qa = sub.groupby('seed')['q_tuned_acc'].mean()
                    ca = sub.groupby('seed')[f'{cpre}_acc'].mean()
                    d = (qa - ca).to_numpy(float)
                    p = signflip_two_sided(d)
                    ref = fv_ml[(fv_ml.variant == v) & (fv_ml.seedset == ss) & (fv_ml.model == m) & (fv_ml.comparator == cname)].iloc[0]
                    worst_diff = max(worst_diff, abs(float(d.mean()) - float(ref.delta_mean)), abs(p - float(ref.p_two_sided)))
                    stored_rows.append({
                        'source': 'stored_transductive', 'prep': 'transductive', 'seedset': ss,
                        'variant': v, 'model': m, 'comparator': cname,
                        'n_seeds': len(d), 'delta_mean': float(d.mean()),
                        'wins': int((d > 1e-12).sum()), 'p_two_sided': p, 'p_adj_12': float(ref.p_holm),
                    })
    assert worst_diff < 1e-12, f'stored recomputation mismatch: {worst_diff}'
    return pd.DataFrame(stored_rows), worst_diff


def select_best_candidate(row, cand_specs):
    """Select candidate with highest 5-fold CV accuracy; ties broken by listed order (exact fv_run convention)."""
    best_name, best_cv, best_pref = None, -np.inf, None
    for cname, cv_col, metric_prefix in cand_specs:
        cv_val = float(row[cv_col])
        if np.isnan(cv_val):
            continue
        if cv_val > best_cv:
            best_cv = cv_val
            best_name = cname
            best_pref = metric_prefix
    return best_name, best_cv, best_pref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--allow-incomplete-t2b', action='store_true',
                    help='Allow running Tier 2a aggregation before Tier 2b parts exist (not used for final gate)')
    ap.add_argument('--allow-incomplete-s20', action='store_true',
                    help='Allow running aggregation before 20-original-subset Tier 2b parts exist (not used for final gate)')
    a = ap.parse_args()

    # Strict smoke isolation check
    assert os.path.basename(os.path.normpath(a.parts)) != 'smoke', 'fdp_aggregate.py must never read smoke/'
    part_info = verify_partition()
    stored_df, stored_worst_diff = load_stored_refs()
    print(f'partition check verified (0 overlap); stored recomputation max_abs_diff={stored_worst_diff:.2e}', flush=True)

    # Load Tier 2a parts
    t2a_files = sorted(glob.glob(os.path.join(a.parts, 't2a_*.csv')))
    assert t2a_files, f'no t2a_*.csv parts in {a.parts}'
    df = pd.concat([pd.read_csv(f) for f in t2a_files], ignore_index=True)
    if 'subset' not in df.columns:
        df['subset'] = df['seed']
    df = df.sort_values(['prep', 'variant', 'model', 'q', 'subset', 'label']).reset_index(drop=True)
    assert not df.duplicated(['prep', 'variant', 'model', 'q', 'subset', 'label']).any(), 'duplicate Tier 2a rows'
    assert (df['n_train'] == 1896).all() and (df['n_test'] == 237).all(), 'unexpected split sizes in Tier 2a'

    have_t2a = set(map(tuple, df[df.label == 'huang'][['prep', 'variant', 'model', 'q', 'subset']].values.tolist()))
    expected_t2a = [(pr, v, m, q, k) for pr in PREPS for v in VARIANTS for m in MODELS for q in QS for k in SUBSETS]
    missing_t2a = [f'{pr}/{v}/{m}/q{q}/k{k:02d}' for (pr, v, m, q, k) in expected_t2a if (pr, v, m, q, k) not in have_t2a]
    t2a_complete = (len(missing_t2a) == 0)
    print(f'Tier 2a units: {len(have_t2a)} of {len(expected_t2a)}; missing {len(missing_t2a)}', flush=True)
    df.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)

    # Load Tier 2b parts
    t2b_files = sorted(glob.glob(os.path.join(a.parts, 't2b_*.csv')))
    if not t2b_files and not a.allow_incomplete_t2b:
        raise SystemExit(f'no t2b_*.csv parts in {a.parts}')
    ctrl_df = pd.concat([pd.read_csv(f) for f in t2b_files], ignore_index=True) if t2b_files else pd.DataFrame()
    if not ctrl_df.empty:
        ctrl_df = ctrl_df.sort_values(['model', 'q', 'subset']).reset_index(drop=True)
        assert not ctrl_df.duplicated(['model', 'q', 'subset']).any(), 'duplicate Tier 2b rows'
        assert (ctrl_df['n_train'] == 1896).all() and (ctrl_df['n_test'] == 237).all(), 'unexpected split sizes in Tier 2b'
        ctrl_df.to_csv(os.path.join(a.out, 'ctrl_per_seed.csv'), index=False)
    have_t2b = set(map(tuple, ctrl_df[['model', 'q', 'subset']].values.tolist())) if not ctrl_df.empty else set()
    expected_t2b = [(m, q, k) for m in MODELS for q in QS for k in SUBSETS]
    missing_t2b = [f'{m}/q{q}/k{k:02d}' for (m, q, k) in expected_t2b if (m, q, k) not in have_t2b]
    t2b_complete = (len(missing_t2b) == 0)
    print(f'Tier 2b units: {len(have_t2b)} of {len(expected_t2b)}; missing {len(missing_t2b)}', flush=True)

    # Cross-tier alignment check on overlapping (model, q, subset)
    cross_tier_max_diff = 0.0
    if not ctrl_df.empty:
        t2a_r2 = df[(df.prep == 'train_only') & (df.variant == 'bsp_r2') & (df.label == 'huang')]
        mg_ct = t2a_r2.merge(ctrl_df, on=['model', 'q', 'subset'], suffixes=('_t2a', '_t2b'))
        for col in ['pos_frac_train', 'pos_frac_test', 'rbf_gamma_scale', 'test_rows_outside_range', 'max_abs_test_angle']:
            cross_tier_max_diff = max(cross_tier_max_diff, float(np.max(np.abs(mg_ct[f'{col}_t2a'] - mg_ct[f'{col}_t2b']))))
        assert cross_tier_max_diff < 1e-12, f'Tier 2a vs Tier 2b data/label mismatch: {cross_tier_max_diff}'
        print(f'Tier 2a vs Tier 2b alignment check ({len(mg_ct)} units): max_abs_diff={cross_tier_max_diff:.2e} PASS', flush=True)

    # Pre-registered 9-vs-9 split-half
    perm_sh = np.random.RandomState(SPLIT_HALF_SEED).permutation(K_SUBSETS)
    half_A = sorted(int(x) for x in perm_sh[:9])
    half_B = sorted(int(x) for x in perm_sh[9:])

    # ------------------------------------------------------------------ 1. Tier 2a contrasts.csv
    con_rows = []
    for prep in PREPS:
        for lab in ['huang', 'top1']:
            comps = COMPARATORS if lab == 'huang' else {c: COMPARATORS[c] for c in TOP1_COMPARATORS}
            mets = METRICS if lab == 'huang' else ['acc']
            sub_pl = df[(df.prep == prep) & (df.label == lab) & (df.degenerate == 0)]
            for v in VARIANTS:
                for m in MODELS:
                    g = sub_pl[(sub_pl.variant == v) & (sub_pl.model == m)]
                    for qa in QARMS:
                        for cname, cpre in comps.items():
                            for met in mets:
                                ca, cb = f'{qa}_{met}', f'{cpre}_{met}'
                                if ca not in g or cb not in g:
                                    continue
                                gg = g[['subset', 'q', ca, cb]].dropna()
                                ps = gg.groupby('subset').agg(a=(ca, 'mean'), b=(cb, 'mean'))
                                st = paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                                per_q = gg.groupby('q')[ca].mean() - gg.groupby('q')[cb].mean()
                                con_rows.append({
                                    'prep': prep, 'label': lab, 'variant': v, 'model': m,
                                    'quantum_arm': qa, 'comparator': cname, 'metric': met,
                                    'n_cell_subset_units': int(len(gg)),
                                    'delta_min_over_q': float(per_q.min()) if len(per_q) else np.nan,
                                    'delta_max_over_q': float(per_q.max()) if len(per_q) else np.nan,
                                    **st,
                                })
    con = pd.DataFrame(con_rows)
    fam2 = ['prep', 'label', 'model', 'quantum_arm', 'comparator', 'metric']
    con['holm_family_2_size'] = con.groupby(fam2)['p_two_sided'].transform(lambda s: s.notna().sum())
    con['p_holm_2'] = con.groupby(fam2)['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
    con['reading_holm_2'] = np.where(
        con['p_holm_2'] < ALPHA,
        np.where(con['delta_mean'] > 0, 'ahead', 'behind'),
        'not separated',
    )
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)

    # ------------------------------------------------------------------ 2. Paired train_only vs transductive
    vc_rows = []
    for v in VARIANTS:
        for m in MODELS:
            s_to = df[(df.prep == 'train_only') & (df.label == 'huang') & (df.variant == v) & (df.model == m) & (df.degenerate == 0)]
            s_tr = df[(df.prep == 'transductive') & (df.label == 'huang') & (df.variant == v) & (df.model == m) & (df.degenerate == 0)]
            for cname in DECISION_COMPARATORS:
                cpre = COMPARATORS[cname]
                d_to = (s_to['q_tuned_acc'] - s_to[f'{cpre}_acc']).groupby(s_to.subset).mean()
                d_tr = (s_tr['q_tuned_acc'] - s_tr[f'{cpre}_acc']).groupby(s_tr.subset).mean()
                common = sorted(set(d_to.index) & set(d_tr.index))
                a_v = d_to.loc[common].to_numpy(float)
                b_v = d_tr.loc[common].to_numpy(float)
                diff = a_v - b_v
                lo, hi = boot_ci_90(diff)
                vc_rows.append({
                    'variant': v, 'model': m, 'comparator': cname, 'n_subsets': len(common),
                    'lead_train_only': float(a_v.mean()), 'lead_transductive': float(b_v.mean()),
                    'diff_train_only_minus_transductive': float(diff.mean()),
                    'diff_ci90_lo': lo, 'diff_ci90_hi': hi,
                    'diff_min': float(diff.min()), 'diff_max': float(diff.max()),
                    'p_two_sided_diff': signflip_two_sided(diff),
                })
    vc = pd.DataFrame(vc_rows)
    vc.to_csv(os.path.join(a.out, 'variant_comparison.csv'), index=False)

    # ------------------------------------------------------------------ 3. Stored comparison
    fto_s019 = {
        m: float(stored_df[(stored_df.source == 'stored_train_only') & (stored_df.seedset == 's0-19') &
                           (stored_df.variant == 'bsp_r2') & (stored_df.model == m) &
                           (stored_df.comparator == 'bestpooled')].delta_mean.iloc[0])
        for m in MODELS
    }
    fv_s019 = {
        m: float(stored_df[(stored_df.source == 'stored_transductive') & (stored_df.seedset == 's0-19') &
                           (stored_df.variant == 'bsp_r2') & (stored_df.model == m) &
                           (stored_df.comparator == 'bestpooled')].delta_mean.iloc[0])
        for m in MODELS
    }
    sc_rows = []
    for prep in PREPS:
        for v in VARIANTS:
            for m in MODELS:
                for cname in DECISION_COMPARATORS:
                    r_new = con[(con.prep == prep) & (con.label == 'huang') & (con.variant == v) &
                                (con.model == m) & (con.quantum_arm == 'q_tuned') &
                                (con.comparator == cname) & (con.metric == 'acc')].iloc[0]
                    fto_m = stored_df[(stored_df.source == 'stored_train_only') & (stored_df.seedset == 's0-19') &
                                      (stored_df.variant == v) & (stored_df.model == m) & (stored_df.comparator == cname)]
                    fv_m = stored_df[(stored_df.source == 'stored_transductive') & (stored_df.seedset == 's0-19') &
                                     (stored_df.variant == v) & (stored_df.model == m) & (stored_df.comparator == cname)]
                    s_fto_val = float(fto_m.delta_mean.iloc[0]) if len(fto_m) else np.nan
                    s_fv_val = float(fv_m.delta_mean.iloc[0]) if len(fv_m) else np.nan
                    sc_rows.append({
                        'prep': prep, 'variant': v, 'model': m, 'comparator': cname,
                        'disjoint_18_delta': float(r_new.delta_mean),
                        'disjoint_18_ci90_lo': float(r_new.ci90_lo),
                        'disjoint_18_ci90_hi': float(r_new.ci90_hi),
                        'disjoint_18_wins': int(r_new.wins),
                        'disjoint_18_p_adj_12': float(r_new.p_adj_12),
                        'disjoint_18_p_holm_2': float(r_new.p_holm_2),
                        'stored_fto_s0_19_delta': s_fto_val,
                        'stored_fv_s0_19_delta': s_fv_val,
                        'ratio_to_stored_fto_s0_19': float(r_new.delta_mean / s_fto_val) if (not np.isnan(s_fto_val) and abs(s_fto_val) > 1e-12) else np.nan,
                        'ratio_to_stored_fv_s0_19': float(r_new.delta_mean / s_fv_val) if (not np.isnan(s_fv_val) and abs(s_fv_val) > 1e-12) else np.nan,
                    })
    pd.DataFrame(sc_rows).to_csv(os.path.join(a.out, 'stored_comparison.csv'), index=False)

    # ------------------------------------------------------------------ 4. cells.csv and by_q.csv
    cell_rows = []
    byq_rows = []
    for prep in PREPS:
        sub_h = df[(df.prep == prep) & (df.label == 'huang') & (df.degenerate == 0)]
        for v in VARIANTS:
            for m in MODELS:
                for q in QS:
                    g = sub_h[(sub_h.variant == v) & (sub_h.model == m) & (sub_h.q == q)].sort_values('subset')
                    geo = {f'{c}_mean': float(g[c].mean()) for c in GEO}
                    brow = {'prep': prep, 'variant': v, 'model': m, 'q': int(q), 'n_subsets': int(len(g)),
                            'q_tuned_acc': float(g['q_tuned_acc'].mean())}
                    for cname in DECISION_COMPARATORS:
                        cpre = COMPARATORS[cname]
                        st = paired_stats(g['q_tuned_acc'].to_numpy(), g[f'{cpre}_acc'].to_numpy())
                        brow[f'lead_over_{cname}'] = st['delta_mean']
                        brow[f'lead_over_{cname}_ci90_lo'] = st['ci90_lo']
                        brow[f'lead_over_{cname}_ci90_hi'] = st['ci90_hi']
                        brow[f'lead_over_{cname}_p'] = st['p_two_sided']
                        cell_rows.append({
                            'prep': prep, 'variant': v, 'model': m, 'q': int(q),
                            'quantum_arm': 'q_tuned', 'comparator': cname, 'metric': 'acc',
                            **st, 'pos_frac_train_mean': float(g.pos_frac_train.mean()), **geo,
                        })
                    byq_rows.append(brow)
    cells = pd.DataFrame(cell_rows)
    cells['p_holm_5'] = cells.groupby(['prep', 'variant', 'model', 'quantum_arm', 'comparator', 'metric'])['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
    cells['p_holm_10'] = cells.groupby(['prep', 'model', 'quantum_arm', 'comparator', 'metric'])['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
    cells.to_csv(os.path.join(a.out, 'cells.csv'), index=False)
    pd.DataFrame(byq_rows).to_csv(os.path.join(a.out, 'by_q.csv'), index=False)

    # ------------------------------------------------------------------ 5. units.csv
    un_rows = []
    for prep in PREPS:
        for v in VARIANTS:
            for m in MODELS:
                g = df[(df.prep == prep) & (df.label == 'huang') & (df.variant == v) & (df.model == m)]
                gv = g[g.degenerate == 0]
                vc_pick = gv['bestpooled_pick'].value_counts()
                un_rows.append({
                    'prep': prep, 'variant': v, 'model': m,
                    'units': int(len(g)), 'degenerate': int(g.degenerate.sum()),
                    'pos_frac_train_mean': float(g.pos_frac_train.mean()),
                    'q_tuned_C_at_edge_share': float(gv['q_tuned_C_at_edge'].mean()),
                    'q_n_capped_total': int(gv['q_n_capped'].sum()),
                    'rbf_n_capped_total': int(gv['rbf_n_capped'].sum()),
                    'lin_n_capped_total': int(gv['lin_n_capped'].sum()),
                    'units_with_test_row_outside_range': int((g.test_rows_outside_range > 0).sum()),
                    'test_rows_outside_range_mean': float(g.test_rows_outside_range.mean()),
                    'test_rows_outside_range_max': int(g.test_rows_outside_range.max()),
                    'max_abs_test_angle_median': float(g.max_abs_test_angle.median()),
                    'max_abs_test_angle_max': float(g.max_abs_test_angle.max()),
                    'g_rbf_to_q_mean': float(g.g_rbf_to_q.mean()),
                    'eff_rank_mean': float(g.eff_rank.mean()),
                    'bestpooled_pick_most_frequent': str(vc_pick.index[0]) if len(vc_pick) else '',
                    'bestpooled_pick_most_frequent_units': int(vc_pick.iloc[0]) if len(vc_pick) else 0,
                })
    units_df = pd.DataFrame(un_rows)
    units_df.to_csv(os.path.join(a.out, 'units.csv'), index=False)

    # ------------------------------------------------------------------ 6. Tier 2a Decision (primary: train_only, bsp_r2)
    def get_con(prep, v, m, c):
        return con[(con.prep == prep) & (con.label == 'huang') & (con.variant == v) &
                   (con.model == m) & (con.quantum_arm == 'q_tuned') &
                   (con.comparator == c) & (con.metric == 'acc')].iloc[0]

    t1_adj12 = {
        f'{m}/{c}': bool(get_con('train_only', 'bsp_r2', m, c).delta_mean > 0 and
                         get_con('train_only', 'bsp_r2', m, c).p_adj_12 < ALPHA)
        for m in MODELS for c in DECISION_COMPARATORS
    }
    t1_holm2 = {
        f'{m}/{c}': bool(get_con('train_only', 'bsp_r2', m, c).delta_mean > 0 and
                         get_con('train_only', 'bsp_r2', m, c).p_holm_2 < ALPHA)
        for m in MODELS for c in DECISION_COMPARATORS
    }
    t2a_disjoint_lead = {m: float(get_con('train_only', 'bsp_r2', m, 'bestpooled').delta_mean) for m in MODELS}
    t2a_ratio_fto = {m: float(t2a_disjoint_lead[m] / fto_s019[m]) for m in MODELS}
    t2a_ratio_fv = {m: float(t2a_disjoint_lead[m] / fv_s019[m]) for m in MODELS}
    t2a_T1 = all(t1_adj12.values())
    t2a_T2 = all(v >= FLOOR for v in t2a_ratio_fto.values())
    t2a_outcome = classify_outcome(t1_adj12, t2a_ratio_fto) if t2a_complete else 'INCOMPLETE'

    bsp_b1_summary = {}
    for prep in PREPS:
        bsp_b1_summary[prep] = {}
        for m in MODELS:
            for c in DECISION_COMPARATORS:
                r = get_con(prep, 'bsp_b1', m, c)
                bsp_b1_summary[prep][f'{m}/{c}'] = {
                    'delta_mean': float(r.delta_mean),
                    'ci90': [float(r.ci90_lo), float(r.ci90_hi)],
                    'wins': int(r.wins),
                    'p_two_sided': float(r.p_two_sided),
                    'p_adj_12': float(r.p_adj_12),
                    'p_holm_2': float(r.p_holm_2),
                    'reading_adj_12': str(r.reading_adj_12),
                }

    # Split-half table (Tier 2a)
    sh_rows = []
    for prep in PREPS:
        for v in VARIANTS:
            for m in MODELS:
                sub = df[(df.prep == prep) & (df.label == 'huang') & (df.variant == v) & (df.model == m) & (df.degenerate == 0)]
                for cname in DECISION_COMPARATORS:
                    cpre = COMPARATORS[cname]
                    for hname, hset in [('full_18', SUBSETS), ('half_A_9', half_A), ('half_B_9', half_B)]:
                        sh = sub[sub.subset.isin(hset)]
                        ps = sh.groupby('subset').agg(a=('q_tuned_acc', 'mean'), b=(f'{cpre}_acc', 'mean'))
                        st = paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                        sh_rows.append({'tier': 'tier2a', 'prep': prep, 'stage': 'T2a_orig', 'variant': v,
                                        'quantum_arm': 'q_tuned', 'model': m, 'comparator': cname, 'split': hname, **st})

    # ------------------------------------------------------------------ 7. Tier 2b Comparator Stages
    stage_rows = []
    stage_byq_rows = []
    pick_rows = []
    edge_rows = []
    tier2b_stage_outcomes = {}
    krr_q_summary = {}
    nocap_summary = {}

    if not ctrl_df.empty:
        t2a_r2 = df[(df.prep == 'train_only') & (df.variant == 'bsp_r2') & (df.label == 'huang') & (df.degenerate == 0)].copy()
        mg = t2a_r2.merge(ctrl_df[ctrl_df.degenerate == 0], on=['model', 'q', 'subset'], suffixes=('', '_ctrl'))

        # Per-stage classical candidate pools (tie order: PCA before full, then logreg, rbf, rf, hgb, mlp, krr, retuned)
        STAGE_DEFS = [
            ('T2a_orig', 'q_tuned', 'pca_svm_rbf', 'lin_tuned', [
                ('pca:logreg', 'pca_logreg_cv_acc', 'pca_logreg'),
                ('pca:svm_rbf', 'pca_svm_rbf_cv_acc', 'pca_svm_rbf'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg', 'full_logreg_cv_acc', 'full_logreg'),
                ('full:svm_rbf', 'full_svm_rbf_cv_acc', 'full_svm_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
            ]),
            ('W4_widegrid', 'k4_q', 'k4_rbf', 'k4_lin', [
                ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
                ('pca:svm_rbf_w4', 'k4_rbf_cv_acc', 'k4_rbf'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg_w4', 'k4_full_logreg_cv_acc', 'k4_full_logreg'),
                ('full:svm_rbf_w4', 'k4_full_rbf_cv_acc', 'k4_full_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
            ]),
            ('W5_widegrid2', 'k5_q', 'k5_rbf', 'k4_lin', [
                ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
                ('pca:svm_rbf_w5', 'k5_rbf_cv_acc', 'k5_rbf'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg_w4', 'k4_full_logreg_cv_acc', 'k4_full_logreg'),
                ('full:svm_rbf_w4', 'k4_full_rbf_cv_acc', 'k4_full_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
            ]),
            ('W5_nocap', 'k5_q_nocap', 'k5_rbf_nocap', 'k4_lin', [
                ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
                ('pca:svm_rbf_w5_nocap', 'k5_rbf_nocap_cv_acc', 'k5_rbf_nocap'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg_w4', 'k4_full_logreg_cv_acc', 'k4_full_logreg'),
                ('full:svm_rbf_w4', 'k4_full_rbf_cv_acc', 'k4_full_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
            ]),
            ('C0_comparators', 'k5_q', 'k5_rbf', 'k4_lin', [
                ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
                ('pca:svm_rbf_w5', 'k5_rbf_cv_acc', 'k5_rbf'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg_w4', 'k4_full_logreg_cv_acc', 'k4_full_logreg'),
                ('full:svm_rbf_w4', 'k4_full_rbf_cv_acc', 'k4_full_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
                ('pca:krr_rbf', 'krr_rbf_cv_acc', 'krr_rbf'),
                ('pca:mlp_s0', 'pca_mlp_s0_cv_acc', 'pca_mlp_s0'),
                ('pca:hgb_rt', 'pca_hgb_rt_cv_acc', 'pca_hgb_rt'),
                ('full:mlp_s0', 'full_mlp_s0_cv_acc', 'full_mlp_s0'),
            ]),
            ('M1_mlp_stage1_pca', 'k5_q', 'k5_rbf', 'k4_lin', [
                ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
                ('pca:svm_rbf_w5', 'k5_rbf_cv_acc', 'k5_rbf'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg_w4', 'k4_full_logreg_cv_acc', 'k4_full_logreg'),
                ('full:svm_rbf_w4', 'k4_full_rbf_cv_acc', 'k4_full_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
                ('pca:krr_rbf', 'krr_rbf_cv_acc', 'krr_rbf'),
                ('pca:mlp_s0', 'pca_mlp_s0_cv_acc', 'pca_mlp_s0'),
                ('pca:hgb_rt', 'pca_hgb_rt_cv_acc', 'pca_hgb_rt'),
                ('full:mlp_s0', 'full_mlp_s0_cv_acc', 'full_mlp_s0'),
                ('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'),
            ]),
            ('M1_nocap', 'k5_q_nocap', 'k5_rbf_nocap', 'k4_lin', [
                ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
                ('pca:svm_rbf_w5_nocap', 'k5_rbf_nocap_cv_acc', 'k5_rbf_nocap'),
                ('pca:rf', 'pca_rf_cv_acc', 'pca_rf'),
                ('pca:hgb', 'pca_hgb_cv_acc', 'pca_hgb'),
                ('pca:mlp', 'pca_mlp_cv_acc', 'pca_mlp'),
                ('full:logreg_w4', 'k4_full_logreg_cv_acc', 'k4_full_logreg'),
                ('full:svm_rbf_w4', 'k4_full_rbf_cv_acc', 'k4_full_rbf'),
                ('full:rf', 'full_rf_cv_acc', 'full_rf'),
                ('full:hgb', 'full_hgb_cv_acc', 'full_hgb'),
                ('full:mlp', 'full_mlp_cv_acc', 'full_mlp'),
                ('pca:krr_rbf', 'krr_rbf_cv_acc', 'krr_rbf'),
                ('pca:mlp_s0', 'pca_mlp_s0_cv_acc', 'pca_mlp_s0'),
                ('pca:hgb_rt', 'pca_hgb_rt_cv_acc', 'pca_hgb_rt'),
                ('full:mlp_s0', 'full_mlp_s0_cv_acc', 'full_mlp_s0'),
                ('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'),
            ]),
        ]

        # Compute best classical column per stage & best MLP column (pca vs full)
        for st_name, q_pre, rbf_pre, lin_pre, cands in STAGE_DEFS:
            picks, best_acc = [], []
            for _, row in mg.iterrows():
                bn, _, bp = select_best_candidate(row, cands)
                picks.append(bn)
                best_acc.append(float(row[f'{bp}_acc']))
            mg[f'best_{st_name}_pick'] = picks
            mg[f'best_{st_name}_acc'] = best_acc

            # Pick counts
            for scope_name, sub_s in [('both encoders', mg), ('medsiglip-448-v2', mg[mg.model == 'medsiglip-448-v2']), ('rad-dino', mg[mg.model == 'rad-dino'])]:
                vc_p = sub_s[f'best_{st_name}_pick'].value_counts()
                for cname, _, _ in cands:
                    cnt = int(vc_p.get(cname, 0))
                    if cnt > 0:
                        pick_rows.append({'stage': st_name, 'scope': scope_name, 'candidate': cname,
                                          'n_picked': cnt, 'n_units': int(len(sub_s)), 'share': cnt / max(1, len(sub_s))})

            # Stage contrasts: q_svm (and krr_q for C0/M1) vs rbf, lin, best_classical, plus component arms
            q_arms_stage = [('q_svm', q_pre)] + ([('krr_q', 'krr_q')] if st_name in ('C0_comparators', 'M1_mlp_stage1_pca') else [])
            for qa_label, qa_pre in q_arms_stage:
                comp_map = {'rbf_tuned': rbf_pre, 'lin_tuned': lin_pre, 'bestpooled': f'best_{st_name}'}
                if st_name in ('C0_comparators', 'M1_mlp_stage1_pca', 'M1_nocap'):
                    comp_map['krr_rbf'] = 'krr_rbf'
                    comp_map['pca_hgb_rt'] = 'pca_hgb_rt'
                    comp_map['pca_mlp_s0'] = 'pca_mlp_s0'
                    comp_map['full_mlp_s0'] = 'full_mlp_s0'
                if st_name in ('M1_mlp_stage1_pca', 'M1_nocap'):
                    comp_map['pca_mlp_s1'] = 'pca_mlp_s1'

                st_t1 = {}
                st_rat = {}
                for m in MODELS:
                    gm = mg[mg.model == m]
                    for cname, cpre in comp_map.items():
                        ps = gm.groupby('subset').agg(a=(f'{qa_pre}_acc', 'mean'), b=(f'{cpre}_acc', 'mean'))
                        st = paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                        r_fto = float(st['delta_mean'] / fto_s019[m]) if cname == 'bestpooled' else np.nan
                        r_t2a = float(st['delta_mean'] / t2a_disjoint_lead[m]) if cname == 'bestpooled' else np.nan
                        stage_rows.append({
                            'stage': st_name, 'quantum_arm': qa_label, 'model': m, 'comparator': cname,
                            'n_candidates': len(cands) if cname == 'bestpooled' else 1,
                            **st, 'ratio_vs_stored_fto_s0_19': r_fto, 'ratio_vs_t2a_disjoint': r_t2a,
                        })
                        if cname in DECISION_COMPARATORS:
                            st_t1[f'{m}/{cname}'] = bool(st['delta_mean'] > 0 and st['p_adj_12'] < ALPHA)
                        if cname == 'bestpooled':
                            st_rat[m] = r_fto
                            # Split-half for bestpooled
                            for hname, hset in [('full_18', SUBSETS), ('half_A_9', half_A), ('half_B_9', half_B)]:
                                sh = gm[gm.subset.isin(hset)]
                                psh = sh.groupby('subset').agg(a=(f'{qa_pre}_acc', 'mean'), b=(f'{cpre}_acc', 'mean'))
                                sh_rows.append({'tier': 'tier2b', 'prep': 'train_only', 'stage': st_name, 'variant': 'bsp_r2',
                                                'quantum_arm': qa_label, 'model': m, 'comparator': 'bestpooled', 'split': hname,
                                                **paired_stats(psh.a.to_numpy(), psh.b.to_numpy())})
                    # Per-q breakdown vs bestpooled
                    for q in QS:
                        gmq = gm[gm.q == q].sort_values('subset')
                        stq = paired_stats(gmq[f'{qa_pre}_acc'].to_numpy(), gmq[f'best_{st_name}_acc'].to_numpy())
                        stage_byq_rows.append({
                            'stage': st_name, 'quantum_arm': qa_label, 'model': m, 'q': int(q),
                            'comparator': 'bestpooled', **stq,
                        })
                if qa_label == 'q_svm':
                    tier2b_stage_outcomes[st_name] = {
                        'outcome': classify_outcome(st_t1, st_rat) if t2b_complete else 'INCOMPLETE',
                        'T1_holds': all(st_t1.values()),
                        'T2_holds': all(v >= FLOOR for v in st_rat.values()),
                        'T1_cells': st_t1,
                        'lead_bestpooled': {m: float([r['delta_mean'] for r in stage_rows if r['stage'] == st_name and r['quantum_arm'] == 'q_svm' and r['model'] == m and r['comparator'] == 'bestpooled'][0]) for m in MODELS},
                        'ratio_vs_stored_fto_s0_19': st_rat,
                        'ratio_vs_t2a_disjoint': {m: float([r['ratio_vs_t2a_disjoint'] for r in stage_rows if r['stage'] == st_name and r['quantum_arm'] == 'q_svm' and r['model'] == m and r['comparator'] == 'bestpooled'][0]) for m in MODELS},
                    }
                elif qa_label == 'krr_q':
                    krr_q_summary[st_name] = {
                        m: {
                            'delta_mean': float([r['delta_mean'] for r in stage_rows if r['stage'] == st_name and r['quantum_arm'] == 'krr_q' and r['model'] == m and r['comparator'] == 'bestpooled'][0]),
                            'p_adj_12': float([r['p_adj_12'] for r in stage_rows if r['stage'] == st_name and r['quantum_arm'] == 'krr_q' and r['model'] == m and r['comparator'] == 'bestpooled'][0]),
                            'reading_adj_12': str([r['reading_adj_12'] for r in stage_rows if r['stage'] == st_name and r['quantum_arm'] == 'krr_q' and r['model'] == m and r['comparator'] == 'bestpooled'][0]),
                        }
                        for m in MODELS
                    }

        # Edge shares and cap shares (SVMs, KRR, HGB, MLP stage 0 & stage 1 via qcp_grid.edges)
        for scope_name, sub_s in [('both encoders', mg), ('medsiglip-448-v2', mg[mg.model == 'medsiglip-448-v2']), ('rad-dino', mg[mg.model == 'rad-dino'])]:
            n_u = len(sub_s)
            for k_st in (4, 5, 6):
                edge_rows.append({'scope': scope_name, 'arm': f'q_k{k_st}', 'axis': 'C', 'n_units': n_u,
                                  'lo_share': float(sub_s[f'k{k_st}_q_C_lo'].mean()),
                                  'hi_share': float(sub_s[f'k{k_st}_q_C_hi'].mean()),
                                  'any_edge_share': float(((sub_s[f'k{k_st}_q_C_lo'] == 1) | (sub_s[f'k{k_st}_q_C_hi'] == 1)).mean()),
                                  'pick_capped_share': float(sub_s[f'k{k_st}_q_pick_capped'].mean())})
                edge_rows.append({'scope': scope_name, 'arm': f'rbf_k{k_st}', 'axis': 'C_or_gamma', 'n_units': n_u,
                                  'lo_share': float(((sub_s[f'k{k_st}_rbf_C_lo'] == 1) | (sub_s[f'k{k_st}_rbf_gamma_lo'] == 1)).mean()),
                                  'hi_share': float(((sub_s[f'k{k_st}_rbf_C_hi'] == 1) | (sub_s[f'k{k_st}_rbf_gamma_hi'] == 1)).mean()),
                                  'any_edge_share': float(((sub_s[f'k{k_st}_rbf_C_lo'] == 1) | (sub_s[f'k{k_st}_rbf_C_hi'] == 1) |
                                                           (sub_s[f'k{k_st}_rbf_gamma_lo'] == 1) | (sub_s[f'k{k_st}_rbf_gamma_hi'] == 1)).mean()),
                                  'pick_capped_share': float(sub_s[f'k{k_st}_rbf_pick_capped'].mean())})
            edge_rows.append({'scope': scope_name, 'arm': 'krr_q', 'axis': 'ridge', 'n_units': n_u,
                              'lo_share': float(sub_s['krr_q_ridge_lo'].mean()), 'hi_share': float(sub_s['krr_q_ridge_hi'].mean()),
                              'any_edge_share': float(((sub_s['krr_q_ridge_lo'] == 1) | (sub_s['krr_q_ridge_hi'] == 1)).mean()),
                              'pick_capped_share': 0.0})
            edge_rows.append({'scope': scope_name, 'arm': 'krr_rbf', 'axis': 'ridge_or_gamma', 'n_units': n_u,
                              'lo_share': float(((sub_s['krr_rbf_ridge_lo'] == 1) | (sub_s['krr_rbf_gamma_lo'] == 1)).mean()),
                              'hi_share': float(((sub_s['krr_rbf_ridge_hi'] == 1) | (sub_s['krr_rbf_gamma_hi'] == 1)).mean()),
                              'any_edge_share': float(((sub_s['krr_rbf_ridge_lo'] == 1) | (sub_s['krr_rbf_ridge_hi'] == 1) |
                                                       (sub_s['krr_rbf_gamma_lo'] == 1) | (sub_s['krr_rbf_gamma_hi'] == 1)).mean()),
                              'pick_capped_share': 0.0})
            # MLP exact ladder edge shares via G.edges
            for fs_tag, st_k in [('pca_mlp_s0', 0), ('full_mlp_s0', 0), ('pca_mlp_s1', 1)]:
                fs = 'pca' if fs_tag.startswith('pca') else 'full'
                picks = [{ax: row[f'{fs_tag}_{ax}'] for ax in G.AXES} for _, row in sub_s.iterrows()]
                sh = G.shares_of(picks)
                ed = G.edges(STAGE_GRIDS[str(st_k)][fs], sh)
                by_ax = {}
                for e in ed:
                    by_ax.setdefault(e['axis'], {})[e['side']] = e
                for ax in G.AXES:
                    lo_e, hi_e = by_ax[ax]['lower'], by_ax[ax]['upper']
                    edge_rows.append({
                        'scope': scope_name, 'arm': fs_tag, 'axis': ax, 'n_units': n_u,
                        'lo_share': float(lo_e['share']), 'hi_share': float(hi_e['share']),
                        'any_edge_share': float(lo_e['share'] + hi_e['share']),
                        'pick_capped_share': float(sub_s[f'{fs_tag}_refit_at_limit'].mean()),
                        'lo_value': str(lo_e['value']), 'hi_value': str(hi_e['value']),
                    })

        nocap_summary = {
            'q_k5_cv_capped_50m_total': int(mg['q_k5_cv_capped_50m'].sum()),
            'q_k5_nocap_pick_changed_units': int(mg['k5_q_nocap_pick_changed'].sum()),
            'rbf_k5_cv_capped_50m_total': int(mg['rbf_k5_cv_capped_50m'].sum()),
            'rbf_k5_nocap_ended_total': int(mg['rbf_k5_nocap_ended'].sum()),
            'rbf_k5_nocap_timed_out_total': int(mg['rbf_k5_nocap_timed_out'].sum()),
            'rbf_k5_nocap_pick_changed_units': int(mg['k5_rbf_nocap_pick_changed'].sum()),
            'rbf_k5_nocap_max_iter': int(mg['rbf_k5_nocap_max_iter'].max()),
            'rbf_k5_nocap_max_sec': float(mg['rbf_k5_nocap_max_sec'].max()),
        }

    pd.DataFrame(stage_rows).to_csv(os.path.join(a.out, 'stage_contrasts.csv'), index=False)
    pd.DataFrame(stage_byq_rows).to_csv(os.path.join(a.out, 'stage_by_q.csv'), index=False)
    pd.DataFrame(pick_rows).to_csv(os.path.join(a.out, 'best_classical_picks.csv'), index=False)
    pd.DataFrame(edge_rows).to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)
    pd.DataFrame(sh_rows).to_csv(os.path.join(a.out, 'split_half.csv'), index=False)

    # ------------------------------------------------------------------ 7b. Item D: 20 original subsets (train_only Tier 2b)
    s20_files = sorted(glob.glob(os.path.join(a.parts, 's20_t2b_*.csv')))
    s20_df = pd.concat([pd.read_csv(f) for f in s20_files], ignore_index=True) if s20_files else pd.DataFrame()
    if not s20_df.empty:
        s20_df = s20_df.sort_values(['model', 'q', 'seed']).reset_index(drop=True)
        assert not s20_df.duplicated(['model', 'q', 'seed']).any(), 'duplicate s20_t2b rows'
        s20_df.to_csv(os.path.join(a.out, 's20_ctrl_per_seed.csv'), index=False)
    have_s20 = set(map(tuple, s20_df[['model', 'q', 'seed']].values.tolist())) if not s20_df.empty else set()
    expected_s20 = [(m, q, s) for m in MODELS for q in QS for s in range(20)]
    missing_s20 = [f'{m}/q{q}/s{s:02d}' for (m, q, s) in expected_s20 if (m, q, s) not in have_s20]
    s20_complete = (len(missing_s20) == 0)
    print(f'Item D (seeds20 train_only Tier 2b) units: {len(have_s20)} of {len(expected_s20)}; missing {len(missing_s20)}', flush=True)
    if not s20_complete and not a.allow_incomplete_s20:
        raise SystemExit(f'incomplete s20_t2b parts: {len(have_s20)}/{len(expected_s20)}')

    s20_stage_rows, s20_byq_rows, s20_pick_rows, s20_edge_rows, design_cmp_rows = [], [], [], [], []
    s20_stage_outcomes = {}
    s20_krr_q_summary = {}
    s20_nocap_summary = {}

    if not s20_df.empty and not ctrl_df.empty:
        fto_files = sorted(glob.glob(os.path.join(STORED_FTO, 'parts', '*_bsp_r2_q*_s*.csv')))
        fto_base = pd.concat([pd.read_csv(f) for f in fto_files], ignore_index=True)
        fto_h = fto_base[(fto_base.label == 'huang') & (fto_base.degenerate == 0)].copy()
        mg20 = fto_h.merge(s20_df[s20_df.degenerate == 0], on=['model', 'q', 'seed'], suffixes=('', '_ctrl'))
        s20_seedsets = {'s0-9': list(range(0, 10)), 's10-19': list(range(10, 20)), 's0-19': list(range(0, 20))}

        for st_name, q_pre, rbf_pre, lin_pre, cands in STAGE_DEFS:
            picks20, best20 = [], []
            for _, row in mg20.iterrows():
                bn, _, bp = select_best_candidate(row, cands)
                picks20.append(bn)
                best20.append(float(row[f'{bp}_acc']))
            mg20[f'best_{st_name}_pick'] = picks20
            mg20[f'best_{st_name}_acc'] = best20

            for scope_name, sub_s in [('both encoders', mg20), ('medsiglip-448-v2', mg20[mg20.model == 'medsiglip-448-v2']), ('rad-dino', mg20[mg20.model == 'rad-dino'])]:
                vc_p = sub_s[f'best_{st_name}_pick'].value_counts()
                for cname, _, _ in cands:
                    cnt = int(vc_p.get(cname, 0))
                    if cnt > 0:
                        s20_pick_rows.append({'stage': st_name, 'scope': scope_name, 'candidate': cname,
                                              'n_picked': cnt, 'n_units': int(len(sub_s)), 'share': cnt / max(1, len(sub_s))})

            q_arms_stage = [('q_svm', q_pre)] + ([('krr_q', 'krr_q')] if st_name in ('C0_comparators', 'M1_mlp_stage1_pca') else [])
            for qa_label, qa_pre in q_arms_stage:
                comp_map = {'rbf_tuned': rbf_pre, 'lin_tuned': lin_pre, 'bestpooled': f'best_{st_name}'}
                if st_name in ('C0_comparators', 'M1_mlp_stage1_pca', 'M1_nocap'):
                    comp_map.update({'krr_rbf': 'krr_rbf', 'pca_hgb_rt': 'pca_hgb_rt', 'pca_mlp_s0': 'pca_mlp_s0', 'full_mlp_s0': 'full_mlp_s0'})
                if st_name in ('M1_mlp_stage1_pca', 'M1_nocap'):
                    comp_map['pca_mlp_s1'] = 'pca_mlp_s1'

                t1_s09 = {}
                rat_s019 = {}
                lead_s019 = {}
                for ss_name, ss_list in s20_seedsets.items():
                    gm_ss = mg20[mg20.seed.isin(ss_list)]
                    for m in MODELS:
                        gm = gm_ss[gm_ss.model == m]
                        for cname, cpre in comp_map.items():
                            ps = gm.groupby('seed').agg(a=(f'{qa_pre}_acc', 'mean'), b=(f'{cpre}_acc', 'mean'))
                            st = paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                            r_fto = float(st['delta_mean'] / fto_s019[m]) if cname == 'bestpooled' else np.nan
                            s20_stage_rows.append({
                                'cohort': 'seeds20', 'seedset': ss_name, 'stage': st_name,
                                'quantum_arm': qa_label, 'model': m, 'comparator': cname,
                                'n_candidates': len(cands) if cname == 'bestpooled' else 1,
                                **st, 'ratio_vs_stored_fto_s0_19': r_fto,
                            })
                            if ss_name == 's0-9' and cname in DECISION_COMPARATORS:
                                t1_s09[f'{m}/{cname}'] = bool(st['delta_mean'] > 0 and st['p_adj_12'] < ALPHA)
                            if ss_name == 's0-19' and cname == 'bestpooled':
                                rat_s019[m] = r_fto
                                lead_s019[m] = float(st['delta_mean'])
                for m in MODELS:
                    gm = mg20[mg20.model == m]
                    for q in QS:
                        gmq = gm[gm.q == q].sort_values('seed')
                        stq = paired_stats(gmq[f'{qa_pre}_acc'].to_numpy(), gmq[f'best_{st_name}_acc'].to_numpy())
                        s20_byq_rows.append({'cohort': 'seeds20', 'stage': st_name, 'quantum_arm': qa_label,
                                             'model': m, 'q': int(q), 'comparator': 'bestpooled', **stq})
                if qa_label == 'q_svm':
                    s20_stage_outcomes[st_name] = {
                        'outcome': classify_outcome(t1_s09, rat_s019) if s20_complete else 'INCOMPLETE',
                        'T1_holds_s0_9': all(t1_s09.values()),
                        'T2_holds_s0_19': all(v >= FLOOR for v in rat_s019.values()),
                        'lead_bestpooled_s0_19': lead_s019,
                        'ratio_vs_stored_fto_s0_19': rat_s019,
                    }
                    # Side-by-side comparison (18 random groups vs 20 original subsets s0-19, train_only)
                    for m in MODELS:
                        v18 = tier2b_stage_outcomes[st_name]['lead_bestpooled'][m]
                        v20 = lead_s019[m]
                        design_cmp_rows.append({
                            'stage': st_name, 'quantum_arm': 'q_svm', 'model': m, 'comparator': 'bestpooled',
                            'value_20_original_train_only': v20,
                            'value_18_random_groups_train_only': v18,
                            'difference_18_minus_20': v18 - v20,
                            'ratio_20_vs_stored_fto': rat_s019[m],
                            'ratio_18_vs_stored_fto': tier2b_stage_outcomes[st_name]['ratio_vs_stored_fto_s0_19'][m],
                            'outcome_20': s20_stage_outcomes[st_name]['outcome'],
                            'outcome_18': tier2b_stage_outcomes[st_name]['outcome'],
                        })
                elif qa_label == 'krr_q':
                    s20_krr_q_summary[st_name] = {
                        m: {
                            'delta_mean_s0_19': lead_s019[m],
                            'p_adj_12_s0_19': float([r['p_adj_12'] for r in s20_stage_rows if r['seedset'] == 's0-19' and r['stage'] == st_name and r['quantum_arm'] == 'krr_q' and r['model'] == m and r['comparator'] == 'bestpooled'][0]),
                            'reading_adj_12_s0_19': str([r['reading_adj_12'] for r in s20_stage_rows if r['seedset'] == 's0-19' and r['stage'] == st_name and r['quantum_arm'] == 'krr_q' and r['model'] == m and r['comparator'] == 'bestpooled'][0]),
                        }
                        for m in MODELS
                    }

        for scope_name, sub_s in [('both encoders', mg20), ('medsiglip-448-v2', mg20[mg20.model == 'medsiglip-448-v2']), ('rad-dino', mg20[mg20.model == 'rad-dino'])]:
            n_u = len(sub_s)
            for fs_tag, st_k in [('pca_mlp_s0', 0), ('full_mlp_s0', 0), ('pca_mlp_s1', 1)]:
                fs = 'pca' if fs_tag.startswith('pca') else 'full'
                picks = [{ax: row[f'{fs_tag}_{ax}'] for ax in G.AXES} for _, row in sub_s.iterrows()]
                sh = G.shares_of(picks)
                ed = G.edges(STAGE_GRIDS[str(st_k)][fs], sh)
                by_ax = {}
                for e in ed:
                    by_ax.setdefault(e['axis'], {})[e['side']] = e
                for ax in G.AXES:
                    lo_e, hi_e = by_ax[ax]['lower'], by_ax[ax]['upper']
                    s20_edge_rows.append({
                        'scope': scope_name, 'arm': fs_tag, 'axis': ax, 'n_units': n_u,
                        'lo_share': float(lo_e['share']), 'hi_share': float(hi_e['share']),
                        'any_edge_share': float(lo_e['share'] + hi_e['share']),
                        'pick_capped_share': float(sub_s[f'{fs_tag}_refit_at_limit'].mean()),
                        'lo_value': str(lo_e['value']), 'hi_value': str(hi_e['value']),
                    })
        s20_nocap_summary = {
            'q_k5_cv_capped_50m_total': int(mg20['q_k5_cv_capped_50m'].sum()),
            'rbf_k5_cv_capped_50m_total': int(mg20['rbf_k5_cv_capped_50m'].sum()),
            'rbf_k5_nocap_ended_total': int(mg20['rbf_k5_nocap_ended'].sum()),
            'rbf_k5_nocap_timed_out_total': int(mg20['rbf_k5_nocap_timed_out'].sum()),
            'rbf_k5_nocap_pick_changed_units': int(mg20['k5_rbf_nocap_pick_changed'].sum()),
        }

    pd.DataFrame(s20_stage_rows).to_csv(os.path.join(a.out, 's20_stage_contrasts.csv'), index=False)
    pd.DataFrame(s20_byq_rows).to_csv(os.path.join(a.out, 's20_stage_by_q.csv'), index=False)
    pd.DataFrame(s20_pick_rows).to_csv(os.path.join(a.out, 's20_best_classical_picks.csv'), index=False)
    pd.DataFrame(s20_edge_rows).to_csv(os.path.join(a.out, 's20_edge_shares.csv'), index=False)
    pd.DataFrame(design_cmp_rows).to_csv(os.path.join(a.out, 'design_comparison.csv'), index=False)

    # ------------------------------------------------------------------ 8. decision.json
    dec = {
        'complete': bool(t2a_complete and t2b_complete and s20_complete),
        's20_complete': s20_complete,
        's20_units_present': len(have_s20),
        's20_units_expected': len(expected_s20),
        's20_missing': missing_s20[:20],
        'tier2a_complete': t2a_complete,
        'tier2a_units_present': len(have_t2a),
        'tier2a_units_expected': len(expected_t2a),
        'tier2a_missing': missing_t2a[:20],
        'tier2b_complete': t2b_complete,
        'tier2b_units_present': len(have_t2b),
        'tier2b_units_expected': len(expected_t2b),
        'tier2b_missing': missing_t2b[:20],
        'partition_verified': part_info,
        'split_half_seed': SPLIT_HALF_SEED,
        'half_A_subsets': half_A,
        'half_B_subsets': half_B,
        'stored_recomputation_max_abs_diff': stored_worst_diff,
        'cross_tier_alignment_max_abs_diff': cross_tier_max_diff,
        'stored_train_only_s0_19_lead': fto_s019,
        'stored_transductive_s0_19_lead': fv_s019,
        'floor': FLOOR,
        'family_size_primary': FAMILY_SCREEN,
        'tier2a_T1_lead_holds_adj_12': t2a_T1 if t2a_complete else None,
        'tier2a_T1_cells_adj_12': t1_adj12,
        'tier2a_T1_cells_holm_2': t1_holm2,
        'tier2a_T2_size_holds': t2a_T2 if t2a_complete else None,
        'tier2a_disjoint_pool_lead_bestpooled': t2a_disjoint_lead,
        'tier2a_ratio_to_stored_train_only_s0_19': t2a_ratio_fto,
        'tier2a_ratio_to_stored_transductive_s0_19': t2a_ratio_fv,
        'tier2a_outcome': t2a_outcome,
        'bsp_b1_control_summary': bsp_b1_summary,
        'tier2b_stage_outcomes': tier2b_stage_outcomes,
        'tier2b_krr_q_vs_best_classical': krr_q_summary,
        'tier2b_nocap_summary': nocap_summary,
        'tier2b_controls_not_run_ge_500_cpu_hours': CONTROLS_NOT_RUN,
        's20_stage_outcomes': s20_stage_outcomes,
        's20_krr_q_vs_best_classical': s20_krr_q_summary,
        's20_nocap_summary': s20_nocap_summary,
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(dec, f, indent=2)

    # ------------------------------------------------------------------ 9. summary.md (zero em dashes)
    def pts(x):
        return f'{100.0 * x:+.2f}' if not np.isnan(x) else 'NA'

    L = [
        '# Summary: engineered-label lead on 18 patient-disjoint pool subsets (post hoc)',
        '',
        f'- Tier 2a units: {len(have_t2a)} of {len(expected_t2a)} (`train_only` primary + `transductive` sensitivity, `bsp_r2` + `bsp_b1`).',
        f'- Tier 2b units: {len(have_t2b)} of {len(expected_t2b)} (`bsp_r2`, `train_only`, comparator controls `< 500` CPU hours).',
        f'- Partition verified identical to `results/2026-11_bands_disjoint_pool/step0_partition_check.json`: 42,837 unique patients, 18 disjoint subsets of 2,370, 0 pairwise overlap across 153 pairs.',
        f'- Stored recomputation max abs diff: {stored_worst_diff:.2e}; cross-tier alignment max abs diff: {cross_tier_max_diff:.2e}.',
        '',
        f'## Tier 2a Outcome (primary: `train_only`, `bsp_r2`, 18 disjoint subsets): **{t2a_outcome}**',
        '',
        f'- T1 (`p_adj_12 < 0.05` and `delta > 0`, 6 contrasts): {"holds" if t2a_T1 else "fails"} ({sum(t1_adj12.values())} of 6 ahead).',
        f'- T2 (ratio to stored `train_only` 20-seed `bestpooled` lead >= 0.50): {"holds" if t2a_T2 else "fails"} '
        f'(MedSigLIP-448 v2: {pts(t2a_disjoint_lead["medsiglip-448-v2"])} vs {pts(fto_s019["medsiglip-448-v2"])}, ratio {t2a_ratio_fto["medsiglip-448-v2"]:.2f}; '
        f'RAD-DINO: {pts(t2a_disjoint_lead["rad-dino"])} vs {pts(fto_s019["rad-dino"])}, ratio {t2a_ratio_fto["rad-dino"]:.2f}).',
        '',
        '### Tier 2a Contrasts (`train_only`, `q_tuned`, test accuracy, accuracy points)',
        '',
        '| map | encoder | comparator | delta [90% boot CI] | wins/18 | p_raw | p_adj_12 | p_holm_2 | reading (m=12) | transductive delta |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for v in VARIANTS:
        for m in MODELS:
            for c in DECISION_COMPARATORS:
                r = get_con('train_only', v, m, c)
                rt = get_con('transductive', v, m, c)
                L.append(f'| `{v}` | {NAME[m]} | `{c}` | {pts(r.delta_mean)} [{pts(r.ci90_lo)}, {pts(r.ci90_hi)}] | '
                         f'{int(r.wins)}/18 | {r.p_two_sided:.2e} | {r.p_adj_12:.4f} | {r.p_holm_2:.4f} | {r.reading_adj_12} | {pts(rt.delta_mean)} |')
    if tier2b_stage_outcomes:
        L += [
            '',
            '## Tier 2b Comparator Controls (`bsp_r2`, `train_only`, `< 500` CPU hours each)',
            '',
            '| stage | outcome | MedSigLIP lead vs best [ratio vs stored] | RAD-DINO lead vs best [ratio vs stored] | T1 (m=12) | T2 (>=0.5) |',
            '|---|---|---|---|---|---|',
        ]
        for st_name, info in tier2b_stage_outcomes.items():
            lm, lr = info['lead_bestpooled']['medsiglip-448-v2'], info['lead_bestpooled']['rad-dino']
            rm, rr = info['ratio_vs_stored_fto_s0_19']['medsiglip-448-v2'], info['ratio_vs_stored_fto_s0_19']['rad-dino']
            L.append(f'| `{st_name}` | **{info["outcome"]}** | {pts(lm)} [{rm:.2f}] | {pts(lr)} [{rr:.2f}] | '
                     f'{sum(info["T1_cells"].values())}/6 | {"holds" if info["T2_holds"] else "fails"} |')
        L += [
            '',
            '### Controls NOT run (`>= 500` CPU hours estimated from stored logs)',
            '',
        ]
        for item in CONTROLS_NOT_RUN:
            L.append(f'- `{item["control"]}` ({item["description"]}): {item["note"]}.')
    summary_text = '\n'.join(L) + '\n'
    assert '\u2014' not in summary_text, 'em dash detected in summary.md'
    with open(os.path.join(a.out, 'summary.md'), 'w') as f:
        f.write(summary_text)
    print(f'Tier 2a outcome: {t2a_outcome}', flush=True)
    if tier2b_stage_outcomes:
        for st_name, info in tier2b_stage_outcomes.items():
            print(f'Tier 2b {st_name}: {info["outcome"]}', flush=True)
    print('fdp_aggregate finished', flush=True)


if __name__ == '__main__':
    main()
