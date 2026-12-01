#!/usr/bin/env python3
"""ext_aggregate.py: stage-by-stage aggregator for results/2026-11_favourable_regime_controls_ext/.

Reads raw per-unit JSONs from parts/<stage>/*.json (never smoke/ or pilots/) and combines them
read-only with Phase 1 train_only baselines in:
  - results/2026-11_favourable_regime_disjoint_pool/ (per_seed.csv, ctrl_per_seed.csv, s20_ctrl_per_seed.csv)
  - results/2026-11_favourable_regime_train_only/parts/

Supports incremental stage-by-stage completion: aggregates every stage that is complete on
s20 (200/200) and/or g18 (180/180) and records completion status cleanly in decision.json.
Zero per-row identifiers, embeddings, labels, or predictions are read, written, or printed.
Zero em dashes. No git commands.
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
FDP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_disjoint_pool')
FTO_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_train_only')
FV_DIR = os.path.join(RESULTS, '2026-11_favourable_regime')
QCP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp')
MLX_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp_ext')

for _p in (HERE, MLX_DIR, QCP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlx_grid as MLX  # noqa: E402
G = MLX.G

MODELS = ['medsiglip-448-v2', 'rad-dino']
NAME = {'medsiglip-448-v2': 'MedSigLIP-448 v2', 'rad-dino': 'RAD-DINO'}
QS = [4, 6, 8, 11, 16]
STAGES = ['full_hgb_rt', 'full_mlp_s1', 'pca_mlp_s2', 'pca_mlp_s3', 'pca_mlp_s4']
SPLIT_HALF_SEED = 2026112502
R_BOOT = 2000
ALPHA = 0.05
FAMILY_SCREEN = 12
FLOOR = 0.5
DECISION_COMPARATORS = ['rbf_tuned', 'lin_tuned', 'bestpooled']


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FV_AGG = _load_mod('fv_agg_ext_ref', os.path.join(FV_DIR, 'fv_aggregate.py'))
signflip_two_sided = FV_AGG.signflip_two_sided

with open(os.path.join(QCP_DIR, 'stage_grids.json')) as _f:
    _RAW_GRIDS = json.load(_f)['stages']
try:
    _STAGE4_LISTS = MLX.stage4()['lists_stage4']
except AssertionError:
    with open(os.path.join(MLX_DIR, 'cost_stage4.json')) as _cf:
        _STAGE4_LISTS = json.load(_cf)['stage4']['lists_stage4']
STAGE_GRIDS = {
    '0': _RAW_GRIDS['0'],
    '1': _RAW_GRIDS['1'],
    '2': _RAW_GRIDS['2'],
    '3': _RAW_GRIDS['3'],
    '4': {'pca': _STAGE4_LISTS, 'full': None},
}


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
        'p_two_sided': float(p) if not np.isnan(p) else np.nan,
        'p_adj_12': float(p12) if not np.isnan(p12) else np.nan,
        'reading_adj_12': ('ahead' if d.mean() > 0 else 'behind') if (not np.isnan(p12) and p12 < ALPHA) else 'not separated',
    }


def classify_outcome(t1_cells, ratios):
    t1 = all(t1_cells.values())
    t2 = all(v >= FLOOR for v in ratios.values())
    if t1 and t2:
        return 'LEAD HOLDS'
    nonlinear_ahead = any(t1_cells.get(f'{m}/{c}', False) for m in MODELS for c in ('rbf_tuned', 'bestpooled'))
    return 'PARTLY' if nonlinear_ahead else 'NOT HELD'


def select_best_candidate(row, cand_specs):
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


def load_stage_parts(parts_dir, stage):
    files = sorted(glob.glob(os.path.join(parts_dir, stage, '*.json')))
    rows = []
    for f in files:
        with open(f, 'r', encoding='utf-8') as fh:
            d = json.load(fh)
        assert d['stage'] == stage, f'stage mismatch in {f}'
        hp = d.get('hyperparams', {})
        sc = d.get('scores', {})
        dg = d.get('diagnostics', {})
        ef = dg.get('edge_flags', {})
        row = {
            'stage': stage,
            'design': d['design'],
            'model': d['model'],
            'q': int(d['q']),
            'unit_index': int(d['unit_index']),
            'unit_id': d['unit_id'],
            'n_train': int(d['n_train']),
            'n_test': int(d['n_test']),
            'pos_frac_train': float(d['pos_frac_train']),
            'pos_frac_test': float(d['pos_frac_test']),
            'degenerate': int(d['degenerate']),
            'host': str(d['host']),
            'machine': str(d['machine']),
            'backend': str(d['backend']),
            'gpu_used': int(d['gpu_used']),
            'gpu_name': str(d.get('gpu_name', '')),
            'cpu_threads': int(d['cpu_threads']),
            'elapsed_s': float(d['elapsed_s']),
            'sec_prep': float(d.get('sec_prep', 0.0)),
            'sec_cv': float(d.get('sec_cv', 0.0)),
            'sec_refit': float(d.get('sec_refit', 0.0)),
            f'{stage}_cv_acc': float(sc['cv_acc']),
            f'{stage}_acc': float(sc['acc']),
            f'{stage}_bacc': float(sc['bacc']),
            f'{stage}_f1': float(sc['f1']),
            f'{stage}_auc': float(sc['auc']),
            f'{stage}_hp': json.dumps(hp, sort_keys=True),
        }
        if stage == 'full_hgb_rt':
            row[f'{stage}_learning_rate'] = hp.get('learning_rate')
            row[f'{stage}_max_depth'] = hp.get('max_depth')
            row[f'{stage}_max_iter'] = hp.get('max_iter')
            row[f'{stage}_min_samples_leaf'] = hp.get('min_samples_leaf')
            row[f'{stage}_pick_in_stored_grid'] = int(dg.get('pick_in_stored_grid', 0))
            row[f'{stage}_n_cv_fits_failed'] = int(dg.get('n_cv_fits_failed', 0))
            for k, v in ef.items():
                row[f'{stage}_{k}'] = int(v)
        else:
            row[f'{stage}_alpha'] = float(hp['alpha'])
            row[f'{stage}_net'] = str(hp['net'])
            row[f'{stage}_lr'] = float(hp['lr'])
            row[f'{stage}_pat'] = int(hp['pat'])
            row[f'{stage}_cap'] = int(hp['cap'])
            row[f'{stage}_pick_stage'] = int(dg.get('pick_stage', -1))
            row[f'{stage}_n_pool'] = int(dg.get('n_pool_points', 0))
            row[f'{stage}_refit_epochs'] = int(dg.get('refit_epochs', 0))
            row[f'{stage}_refit_at_limit'] = int(dg.get('refit_at_limit', 0))
            row[f'{stage}_cv_fits_at_limit'] = int(dg.get('cv_fits_at_limit', 0))
            row[f'{stage}_max_cv_epochs'] = int(dg.get('max_cv_epochs', 0))
            row[f'{stage}_n_cv_fits_failed'] = int(dg.get('n_cv_fits_failed', 0))
            for k, v in ef.items():
                row[f'{stage}_{k}'] = int(v)
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_phase1_tables():
    """Load Phase 1 train_only s20 (200 units) and g18 (180 units) base frames read-only."""
    # Stored train_only reference leads (s0-19 bestpooled), falling back to tracked per_seed.csv on fresh clones
    fto_files = sorted(glob.glob(os.path.join(FTO_DIR, 'parts', '*_bsp_r2_q*_s*.csv')))
    if fto_files:
        fto_df = pd.concat([pd.read_csv(f) for f in fto_files], ignore_index=True)
    else:
        fto_ps = pd.read_csv(os.path.join(FTO_DIR, 'per_seed.csv'))
        fto_df = fto_ps[fto_ps.variant == 'bsp_r2'].copy()
    fto_h = fto_df[(fto_df.label == 'huang') & (fto_df.degenerate == 0)].copy()
    fto_s019 = {}
    for m in MODELS:
        sub = fto_h[fto_h.model == m]
        d = (sub.groupby('seed')['q_tuned_acc'].mean() - sub.groupby('seed')['bestpooled_acc'].mean()).to_numpy(float)
        fto_s019[m] = float(d.mean())

    s20_ctrl = pd.read_csv(os.path.join(FDP_DIR, 's20_ctrl_per_seed.csv'))
    mg20 = fto_h.merge(s20_ctrl[s20_ctrl.degenerate == 0], on=['model', 'q', 'seed'], suffixes=('', '_ctrl'))
    mg20['unit_index'] = mg20['seed'].astype(int)

    t2a = pd.read_csv(os.path.join(FDP_DIR, 'per_seed.csv'))
    t2a_r2 = t2a[(t2a.prep == 'train_only') & (t2a.variant == 'bsp_r2') & (t2a.label == 'huang') & (t2a.degenerate == 0)].copy()
    g18_ctrl = pd.read_csv(os.path.join(FDP_DIR, 'ctrl_per_seed.csv'))
    mg18 = t2a_r2.merge(g18_ctrl[g18_ctrl.degenerate == 0], on=['model', 'q', 'subset'], suffixes=('', '_ctrl'))
    mg18['unit_index'] = mg18['subset'].astype(int)

    return mg20, mg18, fto_s019


def base_m1_cands(nocap=False):
    rbf_pair = ('pca:svm_rbf_w5_nocap', 'k5_rbf_nocap_cv_acc', 'k5_rbf_nocap') if nocap else ('pca:svm_rbf_w5', 'k5_rbf_cv_acc', 'k5_rbf')
    return [
        ('pca:logreg_w4', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg'),
        rbf_pair,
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
    ]


def build_cumulative_stage_defs(avail_stages):
    """Build exact cumulative candidate pools for all stages available on a design."""
    defs = []
    # C0_full_hgb (adds full:hgb_rt to C0_comparators -> full 15-candidate comparators pool)
    if 'full_hgb_rt' in avail_stages:
        c0_full = base_m1_cands(nocap=False) + [('full:hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt')]
        defs.append(('C0_full_hgb', 'k5_q', 'k5_rbf', 'k4_lin', c0_full, ['full_hgb_rt']))
        m1_hgb = c0_full + [('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1')]
        defs.append(('M1_with_full_hgb', 'k5_q', 'k5_rbf', 'k4_lin', m1_hgb, ['full_hgb_rt']))
        m1_hgb_nc = base_m1_cands(nocap=True) + [
            ('full:hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt'),
            ('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'),
        ]
        defs.append(('M1_with_full_hgb_nocap', 'k5_q_nocap', 'k5_rbf_nocap', 'k4_lin', m1_hgb_nc, ['full_hgb_rt']))

    # M1_full_mlp_s1 (adds full:mlp_s1; includes full:hgb_rt if available)
    if 'full_mlp_s1' in avail_stages:
        for suf, nc, qpre, rpre in [('', False, 'k5_q', 'k5_rbf'), ('_nocap', True, 'k5_q_nocap', 'k5_rbf_nocap')]:
            c = base_m1_cands(nocap=nc)
            if 'full_hgb_rt' in avail_stages:
                c.append(('full:hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt'))
            c += [('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'),
                  ('full:mlp_s1', 'full_mlp_s1_cv_acc', 'full_mlp_s1')]
            defs.append((f'M1_full{suf}', qpre, rpre, 'k4_lin', c, ['full_mlp_s1']))

    # M2_pca_mlp_s2
    if 'pca_mlp_s2' in avail_stages:
        for suf, nc, qpre, rpre in [('', False, 'k5_q', 'k5_rbf'), ('_nocap', True, 'k5_q_nocap', 'k5_rbf_nocap')]:
            c = base_m1_cands(nocap=nc)
            if 'full_hgb_rt' in avail_stages:
                c.append(('full:hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt'))
            c.append(('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'))
            if 'full_mlp_s1' in avail_stages:
                c.append(('full:mlp_s1', 'full_mlp_s1_cv_acc', 'full_mlp_s1'))
            c.append(('pca:mlp_s2', 'pca_mlp_s2_cv_acc', 'pca_mlp_s2'))
            defs.append((f'M2_pca_mlp_s2{suf}', qpre, rpre, 'k4_lin', c, ['pca_mlp_s2']))

    # M3_pca_mlp_s3 (full 19-candidate combined pool when all prior stages present)
    if 'pca_mlp_s3' in avail_stages:
        for suf, nc, qpre, rpre in [('', False, 'k5_q', 'k5_rbf'), ('_nocap', True, 'k5_q_nocap', 'k5_rbf_nocap')]:
            c = base_m1_cands(nocap=nc)
            if 'full_hgb_rt' in avail_stages:
                c.append(('full:hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt'))
            c.append(('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'))
            if 'full_mlp_s1' in avail_stages:
                c.append(('full:mlp_s1', 'full_mlp_s1_cv_acc', 'full_mlp_s1'))
            if 'pca_mlp_s2' in avail_stages:
                c.append(('pca:mlp_s2', 'pca_mlp_s2_cv_acc', 'pca_mlp_s2'))
            c.append(('pca:mlp_s3', 'pca_mlp_s3_cv_acc', 'pca_mlp_s3'))
            defs.append((f'M3_pca_mlp_s3{suf}', qpre, rpre, 'k4_lin', c, ['pca_mlp_s3']))

    # M4_pca_mlp_s4 (full 20-candidate combined pool when all prior stages present)
    if 'pca_mlp_s4' in avail_stages:
        for suf, nc, qpre, rpre in [('', False, 'k5_q', 'k5_rbf'), ('_nocap', True, 'k5_q_nocap', 'k5_rbf_nocap')]:
            c = base_m1_cands(nocap=nc)
            if 'full_hgb_rt' in avail_stages:
                c.append(('full:hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt'))
            c.append(('pca:mlp_s1', 'pca_mlp_s1_cv_acc', 'pca_mlp_s1'))
            if 'full_mlp_s1' in avail_stages:
                c.append(('full:mlp_s1', 'full_mlp_s1_cv_acc', 'full_mlp_s1'))
            if 'pca_mlp_s2' in avail_stages:
                c.append(('pca:mlp_s2', 'pca_mlp_s2_cv_acc', 'pca_mlp_s2'))
            if 'pca_mlp_s3' in avail_stages:
                c.append(('pca:mlp_s3', 'pca_mlp_s3_cv_acc', 'pca_mlp_s3'))
            c.append(('pca:mlp_s4', 'pca_mlp_s4_cv_acc', 'pca_mlp_s4'))
            defs.append((f'M4_pca_mlp_s4{suf}', qpre, rpre, 'k4_lin', c, ['pca_mlp_s4']))

    return defs


def evaluate_design(design, base_df, stage_dfs, fto_s019):
    expected_n = 200 if design == 's20' else 180
    avail_stages = []
    mg = base_df.copy()
    stage_status = {}
    cost_rows = []
    edge_rows = []

    for st in STAGES:
        sdf = stage_dfs[st]
        sub = sdf[sdf.design == design].copy() if not sdf.empty else pd.DataFrame()
        n_have = len(sub)
        complete = (n_have == expected_n)
        if complete:
            assert not sub.duplicated(['model', 'q', 'unit_index']).any(), f'duplicates in {design}/{st}'
            # Verify alignment with Phase 1 row counts & class shares
            chk = mg[['model', 'q', 'unit_index', 'n_train', 'n_test', 'pos_frac_train', 'pos_frac_test']].merge(
                sub[['model', 'q', 'unit_index', 'n_train', 'n_test', 'pos_frac_train', 'pos_frac_test']],
                on=['model', 'q', 'unit_index'], suffixes=('_p1', '_p2'), validate='one_to_one',
            )
            assert (chk.n_train_p1 == chk.n_train_p2).all() and (chk.n_test_p1 == chk.n_test_p2).all()
            max_pf = float(max(
                np.max(np.abs(chk.pos_frac_train_p1 - chk.pos_frac_train_p2)),
                np.max(np.abs(chk.pos_frac_test_p1 - chk.pos_frac_test_p2)),
            ))
            # Across heterogeneous Slurm CPU nodes (Intel vs AMD BLAS eigh), at most 1 median-boundary sample (1/n_test = 1/238 = 0.004202) may flip
            assert max_pf <= (1.0 / 238.0 + 1e-6), f'label mismatch in {design}/{st}: {max_pf}'

            keep_cols = ['model', 'q', 'unit_index'] + [c for c in sub.columns if c.startswith(st + '_')]
            mg = mg.merge(sub[keep_cols], on=['model', 'q', 'unit_index'], validate='one_to_one')
            avail_stages.append(st)

            # Edge shares for completed stage
            for scope_name, ss in [('both encoders', sub), ('medsiglip-448-v2', sub[sub.model == 'medsiglip-448-v2']), ('rad-dino', sub[sub.model == 'rad-dino'])]:
                n_u = len(ss)
                if st == 'full_hgb_rt':
                    for ax in ('learning_rate', 'max_depth', 'max_iter', 'min_samples_leaf'):
                        lo_s = float(ss[f'{st}_{ax}_lo'].mean())
                        hi_s = float(ss[f'{st}_{ax}_hi'].mean())
                        edge_rows.append({
                            'design': design, 'scope': scope_name, 'stage': st, 'axis': ax, 'n_units': n_u,
                            'lo_share': lo_s, 'hi_share': hi_s, 'any_edge_share': lo_s + hi_s,
                            'pick_capped_share': 0.0,
                        })
                else:
                    fs = 'full' if st == 'full_mlp_s1' else 'pca'
                    sk = {'full_mlp_s1': 1, 'pca_mlp_s2': 2, 'pca_mlp_s3': 3, 'pca_mlp_s4': 4}[st]
                    picks = [{ax: row[f'{st}_{ax}'] for ax in G.AXES} for _, row in ss.iterrows()]
                    sh = G.shares_of(picks)
                    ed = G.edges(STAGE_GRIDS[str(sk)][fs], sh)
                    by_ax = {}
                    for e in ed:
                        by_ax.setdefault(e['axis'], {})[e['side']] = e
                    for ax in G.AXES:
                        lo_e, hi_e = by_ax[ax]['lower'], by_ax[ax]['upper']
                        edge_rows.append({
                            'design': design, 'scope': scope_name, 'stage': st, 'axis': ax, 'n_units': n_u,
                            'lo_share': float(lo_e['share']), 'hi_share': float(hi_e['share']),
                            'any_edge_share': float(lo_e['share'] + hi_e['share']),
                            'pick_capped_share': float(ss[f'{st}_refit_at_limit'].mean()),
                            'lo_value': str(lo_e['value']), 'hi_value': str(hi_e['value']),
                        })

        if n_have > 0:
            for (mach, back), grp in sub.groupby(['machine', 'backend']):
                wall_h = float(grp['elapsed_s'].sum()) / 3600.0
                cpu_h = float((grp['elapsed_s'] * grp['cpu_threads']).sum()) / 3600.0
                gpu_h = float((grp['elapsed_s'] * grp['gpu_used']).sum()) / 3600.0
                cost_rows.append({
                    'design': design, 'stage': st, 'machine': mach, 'backend': back,
                    'n_units': int(len(grp)), 'n_hosts': int(grp['host'].nunique()),
                    'wall_hours': round(wall_h, 3), 'cpu_hours': round(cpu_h, 3), 'gpu_hours': round(gpu_h, 3),
                })

        stage_status[st] = {'present': int(n_have), 'expected': int(expected_n), 'complete': bool(complete)}

    # Split-half subsets for g18
    rng_sh = np.random.RandomState(SPLIT_HALF_SEED)
    perm_sh = rng_sh.permutation(18)
    half_A = sorted(int(x) for x in perm_sh[:9])
    half_B = sorted(int(x) for x in perm_sh[9:])

    stage_defs = build_cumulative_stage_defs(avail_stages)
    contrast_rows, byq_rows, pick_rows, split_rows = [], [], [], []
    outcomes = {}

    for st_name, q_pre, rbf_pre, lin_pre, cands, extra_arms in stage_defs:
        picks, best_acc = [], []
        for _, row in mg.iterrows():
            bn, _, bp = select_best_candidate(row, cands)
            picks.append(bn)
            best_acc.append(float(row[f'{bp}_acc']))
        mg[f'best_{st_name}_pick'] = picks
        mg[f'best_{st_name}_acc'] = best_acc

        for scope_name, sub_s in [('both encoders', mg), ('medsiglip-448-v2', mg[mg.model == 'medsiglip-448-v2']), ('rad-dino', mg[mg.model == 'rad-dino'])]:
            vc = sub_s[f'best_{st_name}_pick'].value_counts()
            for cname, _, _ in cands:
                cnt = int(vc.get(cname, 0))
                if cnt > 0:
                    pick_rows.append({
                        'design': design, 'stage': st_name, 'scope': scope_name,
                        'candidate': cname, 'n_picked': cnt, 'n_units': int(len(sub_s)),
                        'share': cnt / max(1, len(sub_s)),
                    })

        comp_map = {'rbf_tuned': rbf_pre, 'lin_tuned': lin_pre, 'bestpooled': f'best_{st_name}'}
        for ea in extra_arms:
            comp_map[ea] = ea

        if design == 's20':
            seedsets = [('s0-9', list(range(0, 10))), ('s10-19', list(range(10, 20))), ('s0-19', list(range(0, 20)))]
        else:
            seedsets = [('full_18', list(range(18)))]

        t1_cells = {}
        ratios = {}
        leads = {}
        for ss_name, ss_idx in seedsets:
            gm_ss = mg[mg.unit_index.isin(ss_idx)]
            for m in MODELS:
                gm = gm_ss[gm_ss.model == m]
                for cname, cpre in comp_map.items():
                    ps = gm.groupby('unit_index').agg(a=(f'{q_pre}_acc', 'mean'), b=(f'{cpre}_acc', 'mean'))
                    st_res = paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                    r_fto = float(st_res['delta_mean'] / fto_s019[m]) if cname == 'bestpooled' else np.nan
                    contrast_rows.append({
                        'design': design, 'seedset': ss_name, 'stage': st_name,
                        'quantum_arm': 'q_svm', 'model': m, 'comparator': cname,
                        'n_candidates': len(cands) if cname == 'bestpooled' else 1,
                        **st_res, 'ratio_vs_stored_fto_s0_19': r_fto,
                    })
                    is_t1_ss = (ss_name == 's0-9') if design == 's20' else (ss_name == 'full_18')
                    is_t2_ss = (ss_name == 's0-19') if design == 's20' else (ss_name == 'full_18')
                    if is_t1_ss and cname in DECISION_COMPARATORS:
                        t1_cells[f'{m}/{cname}'] = bool(st_res['delta_mean'] > 0 and st_res['p_adj_12'] < ALPHA)
                    if is_t2_ss and cname == 'bestpooled':
                        ratios[m] = r_fto
                        leads[m] = float(st_res['delta_mean'])
                    if design == 'g18' and cname == 'bestpooled':
                        for hname, hset in [('full_18', list(range(18))), ('half_A_9', half_A), ('half_B_9', half_B)]:
                            sh_sub = gm[gm.unit_index.isin(hset)]
                            psh = sh_sub.groupby('unit_index').agg(a=(f'{q_pre}_acc', 'mean'), b=(f'{cpre}_acc', 'mean'))
                            split_rows.append({
                                'design': design, 'stage': st_name, 'model': m, 'comparator': 'bestpooled',
                                'split': hname, **paired_stats(psh.a.to_numpy(), psh.b.to_numpy()),
                            })

        for m in MODELS:
            gm = mg[mg.model == m]
            for q in QS:
                gmq = gm[gm.q == q].sort_values('unit_index')
                stq = paired_stats(gmq[f'{q_pre}_acc'].to_numpy(), gmq[f'best_{st_name}_acc'].to_numpy())
                byq_rows.append({
                    'design': design, 'stage': st_name, 'quantum_arm': 'q_svm',
                    'model': m, 'q': int(q), 'comparator': 'bestpooled', **stq,
                })

        outcomes[st_name] = {
            'outcome': classify_outcome(t1_cells, ratios),
            'n_candidates': len(cands),
            'T1_holds': all(t1_cells.values()),
            'T2_holds': all(v >= FLOOR for v in ratios.values()),
            'T1_cells': t1_cells,
            'lead_bestpooled': leads,
            'ratio_vs_stored_fto_s0_19': ratios,
        }

    return {
        'stage_status': stage_status,
        'avail_stages': avail_stages,
        'merged': mg,
        'contrasts': contrast_rows,
        'by_q': byq_rows,
        'picks': pick_rows,
        'edges': edge_rows,
        'splits': split_rows,
        'costs': cost_rows,
        'outcomes': outcomes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()

    assert os.path.basename(os.path.normpath(a.parts)) not in ('smoke', 'pilots'), \
        'ext_aggregate.py must read production parts/ only'

    mg20, mg18, fto_s019 = load_phase1_tables()
    stage_dfs = {st: load_stage_parts(a.parts, st) for st in STAGES}

    # Save per-stage raw unit aggregate tables (zero per-row data)
    all_parts = [df for df in stage_dfs.values() if not df.empty]
    if all_parts:
        per_unit_frames = []
        for st, df in stage_dfs.items():
            if df.empty:
                continue
            df.sort_values(['design', 'model', 'q', 'unit_index']).to_csv(
                os.path.join(a.out, f'stage_{st}_units.csv'), index=False
            )
            base_cols = ['stage', 'design', 'model', 'q', 'unit_index', 'unit_id', 'host', 'machine',
                         'backend', 'gpu_used', 'cpu_threads', 'elapsed_s']
            tmp = df[base_cols].copy()
            tmp['cv_acc'] = df[f'{st}_cv_acc']
            tmp['acc'] = df[f'{st}_acc']
            tmp['bacc'] = df[f'{st}_bacc']
            tmp['f1'] = df[f'{st}_f1']
            tmp['auc'] = df[f'{st}_auc']
            tmp['hyperparams'] = df[f'{st}_hp']
            per_unit_frames.append(tmp)
        pd.concat(per_unit_frames, ignore_index=True).to_csv(
            os.path.join(a.out, 'per_unit_all_stages.csv'), index=False
        )

    res20 = evaluate_design('s20', mg20, stage_dfs, fto_s019)
    res18 = evaluate_design('g18', mg18, stage_dfs, fto_s019)

    pd.DataFrame(res20['contrasts'] + res18['contrasts']).to_csv(os.path.join(a.out, 'stage_contrasts.csv'), index=False)
    pd.DataFrame(res20['by_q'] + res18['by_q']).to_csv(os.path.join(a.out, 'stage_by_q.csv'), index=False)
    pd.DataFrame(res20['picks'] + res18['picks']).to_csv(os.path.join(a.out, 'best_classical_picks.csv'), index=False)
    pd.DataFrame(res20['edges'] + res18['edges']).to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)
    pd.DataFrame(res18['splits']).to_csv(os.path.join(a.out, 'split_half_g18.csv'), index=False)
    pd.DataFrame(res20['costs'] + res18['costs']).to_csv(os.path.join(a.out, 'compute_costs.csv'), index=False)

    # Side-by-side design comparison for every stage complete on BOTH designs
    cmp_rows = []
    common_stages = [k for k in res20['outcomes'] if k in res18['outcomes']]
    for st_name in common_stages:
        o20, o18 = res20['outcomes'][st_name], res18['outcomes'][st_name]
        for m in MODELS:
            v20, v18 = o20['lead_bestpooled'][m], o18['lead_bestpooled'][m]
            cmp_rows.append({
                'stage': st_name, 'quantum_arm': 'q_svm', 'model': m, 'comparator': 'bestpooled',
                'value_20_original_train_only': v20,
                'value_18_random_groups_train_only': v18,
                'difference_18_minus_20': v18 - v20,
                'ratio_20_vs_stored_fto': o20['ratio_vs_stored_fto_s0_19'][m],
                'ratio_18_vs_stored_fto': o18['ratio_vs_stored_fto_s0_19'][m],
                'outcome_20': o20['outcome'],
                'outcome_18': o18['outcome'],
            })
    pd.DataFrame(cmp_rows).to_csv(os.path.join(a.out, 'design_comparison.csv'), index=False)

    all_done = all(res20['stage_status'][st]['complete'] and res18['stage_status'][st]['complete'] for st in STAGES)
    dec = {
        'complete_all_5_stages_both_designs': bool(all_done),
        'stored_train_only_s0_19_lead': fto_s019,
        'floor': FLOOR,
        'family_size_primary': FAMILY_SCREEN,
        's20_stage_status': res20['stage_status'],
        'g18_stage_status': res18['stage_status'],
        's20_complete_stages': res20['avail_stages'],
        'g18_complete_stages': res18['avail_stages'],
        's20_outcomes': res20['outcomes'],
        'g18_outcomes': res18['outcomes'],
        'compute_costs': res20['costs'] + res18['costs'],
    }
    with open(os.path.join(a.out, 'decision.json'), 'w', encoding='utf-8') as f:
        json.dump(dec, f, indent=2)

    def pts(x):
        return f'{100.0 * x:+.2f}'

    lines = [
        '# Summary: extended comparator controls with training-only rescaling (post hoc)',
        '',
        f'- All 5 stages complete on both designs: **{all_done}**',
        f'- `s20` (20 original subsets, 200 units/stage) completed stages: `{res20["avail_stages"]}`',
        f'- `g18` (18 patient-disjoint groups, 180 units/stage) completed stages: `{res18["avail_stages"]}`',
        '',
        '## Unit Completion by Stage',
        '',
        '| stage | s20 (of 200) | g18 (of 180) |',
        '|---|---:|---:|',
    ]
    for st in STAGES:
        lines.append(f'| `{st}` | {res20["stage_status"][st]["present"]}/200 | {res18["stage_status"][st]["present"]}/180 |')

    if res20['outcomes']:
        lines += [
            '',
            '## 20 Original Subsets (`s20`, `train_only`, `bsp_r2`, seeds 0 to 19)',
            '',
            '| stage | n_cands | outcome | MedSigLIP lead [ratio] | RAD-DINO lead [ratio] | T1 (s0-9, m=12) | T2 (>=0.5) |',
            '|---|---:|---|---|---|---|---|',
        ]
        for st_name, o in res20['outcomes'].items():
            lm, lr = o['lead_bestpooled']['medsiglip-448-v2'], o['lead_bestpooled']['rad-dino']
            rm, rr = o['ratio_vs_stored_fto_s0_19']['medsiglip-448-v2'], o['ratio_vs_stored_fto_s0_19']['rad-dino']
            lines.append(f'| `{st_name}` | {o["n_candidates"]} | **{o["outcome"]}** | {pts(lm)} [{rm:.2f}] | {pts(lr)} [{rr:.2f}] | {sum(o["T1_cells"].values())}/6 | {"holds" if o["T2_holds"] else "fails"} |')

    if res18['outcomes']:
        lines += [
            '',
            '## 18 Random Patient-Disjoint Groups (`g18`, `train_only`, `bsp_r2`)',
            '',
            '| stage | n_cands | outcome | MedSigLIP lead [ratio] | RAD-DINO lead [ratio] | T1 (18 grp, m=12) | T2 (>=0.5) |',
            '|---|---:|---|---|---|---|---|',
        ]
        for st_name, o in res18['outcomes'].items():
            lm, lr = o['lead_bestpooled']['medsiglip-448-v2'], o['lead_bestpooled']['rad-dino']
            rm, rr = o['ratio_vs_stored_fto_s0_19']['medsiglip-448-v2'], o['ratio_vs_stored_fto_s0_19']['rad-dino']
            lines.append(f'| `{st_name}` | {o["n_candidates"]} | **{o["outcome"]}** | {pts(lm)} [{rm:.2f}] | {pts(lr)} [{rr:.2f}] | {sum(o["T1_cells"].values())}/6 | {"holds" if o["T2_holds"] else "fails"} |')

    text = '\n'.join(lines) + '\n'
    assert '\u2014' not in text, 'em dash found in summary.md'
    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'ext_aggregate finished | s20={res20["avail_stages"]} g18={res18["avail_stages"]}', flush=True)


if __name__ == '__main__':
    main()
