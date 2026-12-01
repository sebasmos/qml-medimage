#!/usr/bin/env python
"""
s4_aggregate.py -- results/2026-11_favourable_regime_comparators_mlp_stage4_subset: tables, escalation rule and
outcome of RUNBOOK.md for stage 4 of the perceptron ladder on the fixed subset of 40 units.

  python s4_aggregate.py [--parts /orcd/pool/005/sebasmos/qfx_controls/mlp_stage4/parts] [--out .]

Reads: the stage 4 parts of the units of this run and their stage 3 parts (copies of the stored ones), the tracked
per-unit aggregates of the comparators run, of the perceptron folder and of the SVM folder (read only).  Writes
per_unit.csv, perceptron_change.csv, edge_shares.csv, pick_shares.csv, lead.csv, smoke_stage3.csv, decision.json.
No per-row data.  No git.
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
sys.path.insert(0, os.path.join(RES, '2026-11_favourable_regime_comparators_mlp_ext'))
import mlx_grid as X  # noqa: E402  (stored qcp_grid with the extended ladders)

G = X.G
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
MLP = X.MLP
SVC = os.path.join(RES, '2026-11_favourable_regime_svm_converged')
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
OUT = '/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))     # exact sign-flip test of the earlier runs
agg = _load('svc_aggregate', os.path.join(SVC, 'svc_aggregate.py'))   # candidate pools of the combined table
MODELS = ['medsiglip-448-v2', 'rad-dino']
SEEDS = [0, 1, 10, 11]
QS = [4, 6, 8, 11, 16]
KEYS = ['model', 'variant', 'q', 'seed']
T3 = 3.182446305284263            # 97.5 percent point of Student t with 3 degrees of freedom
RATIO_MIN = 0.75


def stat(d):
    """Mean, 95 percent t interval and exact two-sided sign-flip p of four (or n) paired seed values."""
    d = np.asarray(d, float)
    n = len(d)
    assert n == 4, 'four seeds expected'
    half = T3 * d.std(ddof=1) / np.sqrt(n)
    return {'n_seeds': n, 'mean': float(d.mean()), 'ci95_low': float(d.mean() - half), 'ci95_high': float(d.mean() + half),
            'p_sign_flip_unadjusted': float(wga.signflip_two_sided(d)), 'smallest_attainable_p': 2.0 / 2 ** n,
            'seeds_above_zero': int((d > 1e-12).sum()), 'seeds_at_zero': int((np.abs(d) <= 1e-12).sum()), 'seeds_below_zero': int((d < -1e-12).sum())}


def seed_values(g, col, pooled):
    """One value per seed: the mean over the five q (and over both encoders when pooled)."""
    return g.groupby('seed')[col].mean().reindex(SEEDS).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(OUT, 'parts'))
    ap.add_argument('--smoke', default=os.path.join(OUT, 'smoke'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--partial', action='store_true', help='test of the script on the units finished so far; no result')
    a = ap.parse_args()
    rd = lambda f: pd.read_csv(f, dtype={'pca_net': str, 'full_net': str}, float_precision='round_trip')
    k4 = pd.concat([rd(f) for f in sorted(glob.glob(os.path.join(a.parts, 'unit', '*_k4.csv')))], ignore_index=True)
    assert a.partial or len(k4) == 40, f'{len(k4)} stage 4 parts; 40 expected'
    assert set(k4.seed) == set(SEEDS) and not k4.duplicated(KEYS).any()
    k3 = pd.concat([rd(os.path.join(a.parts, 'unit', f'{r.model}_{r.variant}_q{r.q}_s{r.seed}_k3.csv')) for _, r in k4.iterrows()], ignore_index=True)
    st = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    mp = pd.read_csv(os.path.join(MLP, 'per_seed.csv'), float_precision='round_trip')
    sv = pd.read_csv(os.path.join(SVC, 'per_seed.csv'), float_precision='round_trip')
    cols4 = ['pca_alpha', 'pca_net', 'pca_lr', 'pca_pat', 'pca_pick_stage', 'pca_cv_acc', 'pca_acc', 'pca_n_pool', 'pca_pick_changed', 'pca_n_new_fits_per_fold',
             'pca_n_new_points', 'pca_n_recomputed_points', 'pca_recomputed_max_abs_diff', 'pca_cv_fits_at_limit', 'pca_max_cv_epochs', 'pca_n_cv_fits_failed',
             'pca_refit_epochs', 'pca_refit_at_limit', 'sec_stage', 'host']
    df = k4[KEYS + cols4].rename(columns={c: 's4_' + c for c in cols4})
    c3 = ['pca_alpha', 'pca_net', 'pca_lr', 'pca_pat', 'pca_cv_acc', 'pca_acc', 'full_cv_acc', 'full_acc']
    df = df.merge(k3[KEYS + c3].rename(columns={c: 's3_' + c for c in c3}), on=KEYS, validate='one_to_one')
    # the copies of the stage 3 parts must be the stored stage 3 values
    chk = df.merge(mp[KEYS + ['s3_pca_cv_acc', 's3_pca_acc']], on=KEYS, suffixes=('', '_stored'), validate='one_to_one')
    assert np.allclose(chk.s3_pca_cv_acc, chk.s3_pca_cv_acc_stored, atol=1e-12, rtol=0) and np.allclose(chk.s3_pca_acc, chk.s3_pca_acc_stored, atol=1e-12, rtol=0)
    pool_cols = [p + s for _, p in agg.STORED_POOL + agg.NEW_POOL for s in ('_cv_acc', '_acc')]
    df = df.merge(st[KEYS + pool_cols], on=KEYS, validate='one_to_one') \
           .merge(sv[KEYS + ['q_A_acc', 'rbf_A_cv_acc', 'rbf_A_acc', 'lin_A_cv_acc', 'lin_A_acc']], on=KEYS, validate='one_to_one')
    assert a.partial or len(df) == 40
    df = df.sort_values(KEYS).reset_index(drop=True)
    df['s3_pca_changed_pick'] = [int(G.key(r.s3_pca_alpha, r.s3_pca_net, r.s3_pca_lr, r.s3_pca_pat) != G.key(r.s4_pca_alpha, r.s4_pca_net, r.s4_pca_lr, r.s4_pca_pat))
                                 for _, r in df.iterrows()]
    df['d_cv'] = df.s4_pca_cv_acc - df.s3_pca_cv_acc
    df['d_acc'] = df.s4_pca_acc - df.s3_pca_acc
    # ---- the two candidate sets: 19 as in the combined table, 20 with the stage-4 perceptron after the stage-3 perceptron
    p19 = agg.STORED_POOL + agg.NEW_POOL + [('pca:mlp_widest_stage', 's3_pca'), ('full:mlp_widest_stage', 's3_full')] + agg.conv_pool('A')
    p20 = agg.STORED_POOL + agg.NEW_POOL + [('pca:mlp_widest_stage', 's3_pca'), ('full:mlp_widest_stage', 's3_full'), ('pca:mlp_stage4', 's4_pca')] + agg.conv_pool('A')
    assert len(p19) == 19 and len(p20) == 20
    agg.pick_first_max(df, p19, 'best19')
    agg.pick_first_max(df, p20, 'best20')
    df['lead19'] = df.q_A_acc - df.best19_acc
    df['lead20'] = df.q_A_acc - df.best20_acc
    comb = pd.read_csv(os.path.join(SVC, 'combined_per_seed.csv'), float_precision='round_trip')
    c2 = df.merge(comb[KEYS + ['best_all_pick', 'best_all_acc']], on=KEYS, validate='one_to_one')
    assert (c2.best19_pick == c2.best_all_pick).all() and np.allclose(c2.best19_acc, c2.best_all_acc, atol=1e-12, rtol=0), 'the 19 candidates do not give the combined table'
    df.drop(columns=pool_cols).to_csv(os.path.join(a.out, 'per_unit.csv'), index=False)

    scopes = [(m, df[df.model == m]) for m in MODELS] + [('both encoders', df)]
    # ---- 1. the perceptron itself
    pc = []
    for scope, g in scopes:
        for col, name in [('d_cv', 'CV accuracy'), ('d_acc', 'test accuracy')]:
            r = stat(seed_values(g, col, scope == 'both encoders'))
            u = g[col].to_numpy()
            pc.append({'scope': scope, 'quantity': f'perceptron on the reduced features, {name}, stage 4 minus stage 3', 'n_units': len(g),
                       'stage3_mean': float(g['s3_pca_' + ('cv_acc' if col == 'd_cv' else 'acc')].mean()),
                       'stage4_mean': float(g['s4_pca_' + ('cv_acc' if col == 'd_cv' else 'acc')].mean()), **r,
                       'units_with_another_pick': int(g.s3_pca_changed_pick.sum()), 'units_higher': int((u > 1e-12).sum()), 'units_equal': int((np.abs(u) <= 1e-12).sum()),
                       'units_lower': int((u < -1e-12).sum()), 'largest_abs_change_in_a_unit': float(np.abs(u).max())})
    pc = pd.DataFrame(pc)
    pc.to_csv(os.path.join(a.out, 'perceptron_change.csv'), index=False)

    # ---- 2. edge shares and pick shares
    s4 = X.stage4()
    lists4 = s4['lists_stage4']
    lists3 = json.load(open(os.path.join(MLP, 'stage_grids.json')))['stages']['3']['pca']
    rows200, picks200 = X.stored_picks(3)
    es, ps = [], []
    sets = [(f'stage 4, {scope}', lists4, [{ax: r[f's4_pca_{ax}'] for ax in G.AXES} for _, r in g.iterrows()], len(g)) for scope, g in scopes] + \
           [(f'stage 3, same units, {scope}', lists3, [{ax: r[f's3_pca_{ax}'] for ax in G.AXES} for _, r in g.iterrows()], len(g)) for scope, g in scopes] + \
           [('stage 3, all 200 units (stored)', lists3, picks200, len(picks200))]
    for label, lists, picks, n in sets:
        sh = G.shares_of(picks)
        for e in G.edges(lists, sh):
            es.append({'set': label, 'hyperparameter': G.AXIS_NAME[e['axis']], 'side': e['side'], 'end_value_of_the_grid': e['value'],
                       'share_of_units_with_the_pick_there': e['share'], 'above_10_percent': int(e['share'] > G.POPULAR and not e['bound_of_the_hyperparameter']),
                       'bound_of_the_hyperparameter': int(e['bound_of_the_hyperparameter']), 'end_of_the_extended_ladder': int(e['end_of_the_ladder']), 'n_units': n})
        for ax in G.AXES:
            for i, s_ in sh[ax].items():
                ps.append({'set': label, 'hyperparameter': G.AXIS_NAME[ax], 'value': G.pos_str(ax, i), 'share_of_units_with_the_pick_there': s_, 'n_units': n})
    es, ps = pd.DataFrame(es), pd.DataFrame(ps)
    es.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)
    ps.to_csv(os.path.join(a.out, 'pick_shares.csv'), index=False)

    # ---- 3. the lead with 19 and with 20 candidates
    ld = []
    stored200 = json.load(open(os.path.join(SVC, 'combined.json')))['lead_20_seeds']
    for scope, g in scopes:
        r19, r20, rd_ = stat(seed_values(g, 'lead19', 0)), stat(seed_values(g, 'lead20', 0)), stat(seed_values(g, 'lead20', 0) - seed_values(g, 'lead19', 0))
        for name, r in [('19 candidates (stage-3 perceptron)', r19), ('20 candidates (stage-4 perceptron added)', r20), ('20 minus 19 candidates', rd_)]:
            ld.append({'scope': scope, 'lead_over_the_best_classical_model_of': name, 'n_units': len(g), **r})
        ld[-3]['lead_on_all_200_units_with_19_candidates'] = float(np.mean(list(stored200.values()))) if scope == 'both encoders' else float(stored200[scope])
    ld = pd.DataFrame(ld)
    ld.to_csv(os.path.join(a.out, 'lead.csv'), index=False)

    def L(scope, name):
        return float(ld[(ld.scope == scope) & (ld.lead_over_the_best_classical_model_of == name)]['mean'].iloc[0])
    ratio = {m: (L(m, '20 candidates (stage-4 perceptron added)') / L(m, '19 candidates (stage-3 perceptron)')) if L(m, '19 candidates (stage-3 perceptron)') > 0 else float('nan')
             for m in MODELS}
    escalate = bool(any((not (L(m, '19 candidates (stage-3 perceptron)') > 0)) or ratio[m] < RATIO_MIN for m in MODELS))

    # ---- smoke table
    sm = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.smoke, 'smoke_*.csv')))], ignore_index=True)
    sm.to_csv(os.path.join(a.out, 'smoke_stage3.csv'), index=False)
    e4 = es[es.set == 'stage 4, both encoders']
    upper_hit = e4[(e4.side == 'upper') & (e4.above_10_percent == 1)]
    lower_hit = e4[(e4.side == 'lower') & (e4.above_10_percent == 1)]
    decision = {
        'post_hoc': True, 'units': int(len(df)), 'complete': bool(len(df) == 40), 'seeds': SEEDS, 'stage4_grid': s4['describe_stage4'], 'stage4_points': s4['n_points'],
        'points_in_the_selection_at_stage_4': int(df.s4_pca_n_pool.max()),
        'escalation_rule': 'RUNBOOK section 5: stage 4 on all 200 units if for either encoder the lead with 20 candidates is below 0.75 of the lead with 19 candidates on its 20 units',
        'lead_19_candidates': {s: L(s, '19 candidates (stage-3 perceptron)') for s, _ in scopes},
        'lead_20_candidates': {s: L(s, '20 candidates (stage-4 perceptron added)') for s, _ in scopes},
        'ratio_20_over_19': ratio, 'ratio_floor': RATIO_MIN, 'escalate_to_all_200_units': escalate,
        'reported_result': 'stage 4 has to be run on all 200 units (RUNBOOK section 5)' if escalate else 'the subset of 40 units (RUNBOOK section 5)',
        'lead_on_all_200_units_with_19_candidates': stored200,
        'perceptron_change': {r.scope + ', ' + r.quantity.split(', ')[1]: {'mean': r['mean'], 'ci95': [r.ci95_low, r.ci95_high], 'p_sign_flip_unadjusted': r.p_sign_flip_unadjusted}
                              for _, r in pc.iterrows()},
        'units_with_another_pick_at_stage_4': int(df.s3_pca_changed_pick.sum()),
        'units_where_the_stage4_perceptron_is_the_best_classical_pick': int((df.best20_pick == 'pca:mlp_stage4').sum()),
        'best_classical_pick_counts_19': df.best19_pick.value_counts().to_dict(), 'best_classical_pick_counts_20': df.best20_pick.value_counts().to_dict(),
        'upper_ends_of_the_stage_4_grid_above_10_percent_of_the_40_units': [f"{r.hyperparameter}: {r.end_value_of_the_grid}, share {r.share_of_units_with_the_pick_there:.3f}"
                                                                           for _, r in upper_hit.iterrows()],
        'lower_ends_of_the_stage_4_grid_above_10_percent_of_the_40_units': [f"{r.hyperparameter}: {r.end_value_of_the_grid}, share {r.share_of_units_with_the_pick_there:.3f}"
                                                                           for _, r in lower_hit.iterrows()],
        'perceptron_claimed_at_its_optimum': False,
        'smallest_attainable_two_sided_p_with_four_seeds': 0.125,
        'fits': {'cv_fits_at_the_epoch_limit': int(df.s4_pca_cv_fits_at_limit.sum()), 'cv_fits_failed': int(df.s4_pca_n_cv_fits_failed.sum()),
                 'refits_at_the_epoch_limit': int(df.s4_pca_refit_at_limit.sum()), 'largest_number_of_epochs_of_a_cv_fit': int(df.s4_pca_max_cv_epochs.max()),
                 'stored_points_fitted_again': int(df.s4_pca_n_recomputed_points.sum()),
                 'largest_difference_of_a_fold_accuracy_of_a_stored_point_fitted_again': float(df.s4_pca_recomputed_max_abs_diff.max())},
        'hosts': int(df.s4_host.nunique()),
        'stage_hours_on_16_cpus_last_job_of_each_unit': float(df.s4_sec_stage.sum() / 3600.0),
        'smoke_stage3': {'units': int(len(sm)), 'picks_equal': int(sm.same_pick_as_stored.sum()), 'test_accuracy_equal_1e-12': int((sm.absdiff_test_acc_vs_stored < 1e-12).sum()),
                         'largest_abs_diff_test_accuracy': float(sm.absdiff_test_acc_vs_stored.max())},
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    print(json.dumps(decision, indent=1))
    print('wrote per_unit.csv perceptron_change.csv edge_shares.csv pick_shares.csv lead.csv smoke_stage3.csv decision.json')


if __name__ == '__main__':
    main()
