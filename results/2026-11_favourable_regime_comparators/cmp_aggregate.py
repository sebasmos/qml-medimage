#!/usr/bin/env python
"""
cmp_aggregate.py -- results/2026-11_favourable_regime_comparators: statistics, rule and outcome of
RUNBOOK.md for the comparators of the engineered-label lead of the feature map bsp_r2.

  python cmp_aggregate.py [--parts parts] [--out .]

parts/*.csv (aggregates of one unit each, written by cmp_run.py) + tracked aggregates, read only, of
../2026-11_favourable_regime_widegrid2 (per_seed.csv, map_level.csv, edge_shares.csv, decision.json)
-> per_seed.csv, reproduction.csv, arm_means.csv, contrasts.csv, descriptive_contrasts.csv,
edge_shares.csv, by_q.csv, best_classical_picks.csv, decision.json.
No per-row data is read or written.  No git.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))     # paired sign-flip test of the earlier runs
TIE_TOL = 1e-12                          # seeds ahead / tied / behind: two seed means closer than this count as tied (RUNBOOK amendment 3)


def paired(a, b):
    """wga.paired with the counts of seeds ahead, tied and behind taken with the tolerance TIE_TOL.  Mean, sd and p are
    those of wga.paired (a difference of 1e-17 between two equal means was counted as a seed behind before)."""
    r = wga.paired(a, b)
    d = np.asarray(a, float) - np.asarray(b, float)
    r.update({'wins': int((d > TIE_TOL).sum()), 'ties': int((np.abs(d) <= TIE_TOL).sum()), 'losses': int((d < -TIE_TOL).sum())})
    return r

MODELS = ['medsiglip-448-v2', 'rad-dino']
HEADLINE = 'bsp_r2'
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
K = 5                                    # stage used by the second widening
FAMILY, ALPHA, RATIO_MIN, EDGE_NOTE = 12, 0.05, 0.5, 0.10
KEYS = ['model', 'variant', 'q', 'seed']

# candidates of the best classical model: (name, column prefix); CV accuracy = prefix + '_cv_acc', test = prefix + '_acc'
STORED_POOL = [('pca:logreg', f'k{K}_pca_logreg'), ('pca:svm_rbf', f'k{K}_rbf'), ('pca:rf', 'stored_pca_rf'),
               ('pca:hgb', 'stored_pca_hgb'), ('pca:mlp', 'stored_pca_mlp'),
               ('full:logreg', f'k{K}_full_logreg'), ('full:svm_rbf', f'k{K}_full_rbf'), ('full:rf', 'stored_full_rf'),
               ('full:hgb', 'stored_full_hgb'), ('full:mlp', 'stored_full_mlp')]
NEW_POOL = [('pca:krr_rbf', 'krr_rbf'), ('pca:mlp_retuned', 'pca_mlp_rt'), ('pca:hgb_retuned', 'pca_hgb_rt'),
            ('full:mlp_retuned', 'full_mlp_rt'), ('full:hgb_retuned', 'full_hgb_rt')]

# arms of the tables: name -> test accuracy column (after the derived columns below exist)
QUANTUM = {'q_svm': f'k{K}_q', 'q_krr': 'krr_q'}
SVM_COMP = {'rbf_tuned': f'k{K}_rbf', 'lin_tuned': f'k{K}_lin'}
NEW_COMP = {'krr_rbf': 'krr_rbf', 'mlp_retuned': 'mlp_retuned', 'hgb_retuned': 'hgb_retuned', 'best_enlarged': 'best_enlarged'}
REF_COMP = {'best_stored': f'k{K}_bestpooled'}          # stored best classical model, reference only
STORED_NAME = {'rbf_tuned': 'rbf_tuned', 'lin_tuned': 'lin_tuned', 'best_stored': 'bestpooled'}   # names in the stored map_level.csv
ARMS = {**QUANTUM, **SVM_COMP, **REF_COMP, **NEW_COMP,
        'pca_mlp_retuned': 'pca_mlp_rt', 'full_mlp_retuned': 'full_mlp_rt', 'pca_hgb_retuned': 'pca_hgb_rt',
        'full_hgb_retuned': 'full_hgb_rt', 'pca_mlp_stored': 'stored_pca_mlp', 'full_mlp_stored': 'stored_full_mlp',
        'pca_hgb_stored': 'stored_pca_hgb', 'full_hgb_stored': 'stored_full_hgb'}
DESCRIPTIVE = [('krr_rbf', 'rbf_tuned'), ('q_krr', 'q_svm'), ('pca_mlp_retuned', 'pca_mlp_stored'),
               ('full_mlp_retuned', 'full_mlp_stored'), ('pca_hgb_retuned', 'pca_hgb_stored'),
               ('full_hgb_retuned', 'full_hgb_stored'), ('best_enlarged', 'best_stored')]


def pick_first_max(df, pool, name):
    cv = np.column_stack([df[p + '_cv_acc'].to_numpy(float) for _, p in pool])
    i = np.argmax(cv, axis=1)
    df[name + '_pick'] = [pool[j][0] for j in i]
    df[name + '_cv_acc'] = cv[np.arange(len(df)), i]
    acc = np.column_stack([df[p + '_acc'].to_numpy(float) for _, p in pool])
    df[name + '_acc'] = acc[np.arange(len(df)), i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.parts, '*_s*.csv')))
    if not files:
        raise SystemExit(f'no parts in {a.parts}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values(KEYS).reset_index(drop=True)
    assert set(df.variant) == {HEADLINE} and not df.duplicated(KEYS).any()
    wd = json.load(open(os.path.join(WG2, 'decision.json')))
    assert wd['stage_used'] == K and wd['complete'], 'stage of the second widening'

    # ---------------------------------------------------------------- stored references (second widening, stage K)
    st = pd.read_csv(os.path.join(WG2, 'per_seed.csv'))
    keep = KEYS + [c for c in st.columns if c.startswith(f'k{K}_') or c.startswith('stored_')]
    st = st[keep].rename(columns={'stored_pos_frac_train': 'orig_pos_frac_train', 'stored_pos_frac_test': 'orig_pos_frac_test'})
    n0 = len(df)
    df = df.merge(st, on=KEYS, how='left', validate='one_to_one')
    assert len(df) == n0 and df[f'k{K}_q_acc'].notna().all(), 'a unit has no stored counterpart'
    present = set(map(tuple, df[KEYS].values.tolist()))
    missing = [f'{m}/{HEADLINE}/q{q}/s{s}' for m in MODELS for q in QS for s in range(20) if (m, HEADLINE, q, s) not in present]
    expected = len(MODELS) * len(QS) * 20
    ok = df[df.degenerate == 0].copy()

    # ---------------------------------------------------------------- derived comparators
    pick_first_max(ok, STORED_POOL, 'best_stored_check')
    assert (ok.best_stored_check_pick == ok[f'k{K}_bestpooled_pick']).all(), 'stored best classical pick not reproduced'
    assert np.allclose(ok.best_stored_check_acc, ok[f'k{K}_bestpooled_acc'], atol=0, rtol=0), 'stored best classical score not reproduced'
    pick_first_max(ok, [('pca', 'pca_mlp_rt'), ('full', 'full_mlp_rt')], 'mlp_retuned')
    pick_first_max(ok, [('pca', 'pca_hgb_rt'), ('full', 'full_hgb_rt')], 'hgb_retuned')
    pick_first_max(ok, STORED_POOL + NEW_POOL, 'best_enlarged')
    ok = ok.drop(columns=[c for c in ok.columns if c.startswith('best_stored_check_')])
    ok.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)

    # ---------------------------------------------------------------- reproduction of the stored units
    rep = []

    def add_rep(name, d, note, signed=None):
        d = np.asarray(d, float)
        rep.append({'quantity': name, 'n_units': int(len(d)), 'n_equal_1e-12': int((d < 1e-12).sum()),
                    'max_abs_diff': float(d.max()), 'mean_abs_diff': float(d.mean()),
                    'mean_signed_diff_this_run_minus_stored': float(np.mean(signed)) if signed is not None else np.nan,
                    'n_units_this_run_higher': int((np.asarray(signed) > 1e-12).sum()) if signed is not None else -1,
                    'n_units_this_run_lower': int((np.asarray(signed) < -1e-12).sum()) if signed is not None else -1,
                    'note': note})
    add_rep('row counts (train, test) equal to the stored unit', 1.0 - ok.repro_same_rows, 'difference = 1 if a row count differs')
    add_rep('class share, training rows', ok.repro_absdiff_pos_frac_train, 'rebuilt engineered label against the stored second widening')
    add_rep('class share, test rows', ok.repro_absdiff_pos_frac_test, 'rebuilt engineered label against the stored second widening')
    add_rep('test accuracy, quantum SVM at the stored stage 5 pick', ok.repro_absdiff_q_svm_acc, 'refit in this run against the stored second widening',
            ok.repro_q_svm_acc - ok[f'k{K}_q_acc'])
    add_rep('test accuracy, RBF SVM at the stored stage 5 pick', ok.repro_absdiff_rbf_svm_acc, 'refit in this run against the stored second widening',
            ok.repro_rbf_svm_acc - ok[f'k{K}_rbf_acc'])
    for fs in ['pca', 'full']:
        for c, lab in [('mlp', 'perceptron'), ('hgb', 'gradient boosting')]:
            add_rep(f'CV accuracy, {lab} on the {fs} features, best of the original grid points',
                    (ok[f'{fs}_{c}_rt_cv_acc_stored_grid'] - ok[f'stored_{fs}_{c}_cv_acc']).abs(),
                    'recomputed in this run against the stored original run',
                    ok[f'{fs}_{c}_rt_cv_acc_stored_grid'] - ok[f'stored_{fs}_{c}_cv_acc'])
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(a.out, 'reproduction.csv'), index=False)
    one_row = float((1.0 / ok.n_test).max())
    repro_units_over_one_row = ok[(ok.repro_absdiff_q_svm_acc > one_row + 1e-12) | (ok.repro_absdiff_rbf_svm_acc > one_row + 1e-12)]

    # ---------------------------------------------------------------- per seed means over the five q
    def per_seed(g, arm):
        return g.groupby('seed')[ARMS[arm] + '_acc'].mean()

    # arm means (test accuracy and CV accuracy), per encoder and seed set
    am = []
    for ss, seeds in SEEDSETS.items():
        sub = ok[ok.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for arm, col in ARMS.items():
                ps = per_seed(g, arm)
                am.append({'seedset': ss, 'model': m, 'arm': arm, 'n_seeds': int(len(ps)), 'n_units': int(len(g)),
                           'test_acc_mean': float(ps.mean()), 'test_acc_sd_over_seeds': float(ps.std(ddof=1)) if len(ps) > 1 else np.nan,
                           'cv_acc_mean': float(g.groupby('seed')[col + '_cv_acc'].mean().mean()) if col + '_cv_acc' in g.columns else np.nan})
    am = pd.DataFrame(am)
    am.to_csv(os.path.join(a.out, 'arm_means.csv'), index=False)

    # by q (20 seeds), descriptive
    bq = []
    for (m, q), g in ok.groupby(['model', 'q']):
        r = {'model': m, 'q': q, 'n_units': int(len(g))}
        for arm, col in ARMS.items():
            r[arm + '_test_acc'] = float(g[col + '_acc'].mean())
        gs = g.sort_values('seed')                      # lead of each quantum arm over the best classical model at this q, paired over the seeds (amendment 3)
        for qa, col in QUANTUM.items():
            x = paired(gs[col + '_acc'].to_numpy(), gs['best_enlarged_acc'].to_numpy())
            r.update({qa + '_minus_best_enlarged': x['delta_mean'], qa + '_seeds_ahead': x['wins'], qa + '_seeds_tied': x['ties'],
                      qa + '_seeds_behind': x['losses'], qa + '_p_unadjusted': x['p_two_sided']})
        bq.append(r)
    pd.DataFrame(bq).to_csv(os.path.join(a.out, 'by_q.csv'), index=False)

    # ---------------------------------------------------------------- contrasts of the rule
    sm = pd.read_csv(os.path.join(WG2, 'map_level.csv'))
    sm = sm[(sm.stage == K) & (sm.metric == 'acc') & (sm.variant == HEADLINE)]
    rows = []
    for qa in QUANTUM:
        for ss, seeds in SEEDSETS.items():
            sub = ok[ok.seed.isin(list(seeds))]
            for m, g in sub.groupby('model'):
                for cname, kind in [(c, 'SVM comparator') for c in SVM_COMP] + [(c, 'stored reference') for c in REF_COMP] + \
                                   [(c, 'new comparator') for c in NEW_COMP]:
                    r = paired(per_seed(g, qa).to_numpy(), per_seed(g, cname).to_numpy())
                    row = {'quantum_arm': qa, 'seedset': ss, 'model': m, 'comparator': cname, 'comparator_kind': kind, **r}
                    if qa == 'q_svm' and cname in STORED_NAME:
                        s = sm[(sm.seedset == ss) & (sm.model == m) & (sm.comparator == STORED_NAME[cname])]
                        s = s.iloc[0] if len(s) else None
                        if s is not None and r['n_seeds'] == int(s.n_seeds):
                            assert abs(r['delta_mean'] - float(s.delta_mean)) < 1e-12 and abs(r['p_two_sided'] - float(s.p_two_sided)) < 1e-12, \
                                'stored contrast of the second widening not reproduced'
                            row['p_adjusted'], row['adjustment'] = float(s.p_holm), 'Holm p of the second widening (family of 12 maps), carried over'
                        else:
                            row['p_adjusted'], row['adjustment'] = np.nan, 'not available (units missing)'
                    else:
                        row['p_adjusted'] = float(min(1.0, FAMILY * r['p_two_sided']))
                        row['adjustment'] = f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'
                    rows.append(row)
    con = pd.DataFrame(rows)
    con['favourable'] = ((con.delta_mean > 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['unfavourable'] = ((con.delta_mean < 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['reading'] = np.where(con.favourable == 1, 'ahead', np.where(con.unfavourable == 1, 'behind', 'tie'))
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)

    # descriptive contrasts between two classical or two quantum arms (unadjusted, no rule)
    dr = []
    for x, y in DESCRIPTIVE:
        for ss, seeds in SEEDSETS.items():
            sub = ok[ok.seed.isin(list(seeds))]
            for m, g in sub.groupby('model'):
                r = paired(per_seed(g, x).to_numpy(), per_seed(g, y).to_numpy())
                r = {('mean_first' if k == 'mean_quantum' else 'mean_second' if k == 'mean_comparator' else k): v for k, v in r.items()}
                dr.append({'first_arm': x, 'second_arm': y, 'seedset': ss, 'model': m, **r, 'p_is': 'unadjusted, descriptive'})
    # AUC of the two quantum arms against the best classical model of the enlarged set (descriptive, unadjusted; amendment 3).
    # The AUC of the best classical model is the AUC of its pick; the column is not written to per_seed.csv.
    prefix = dict(STORED_POOL + NEW_POOL)
    auc_best = pd.Series([r[prefix[r['best_enlarged_pick']] + '_auc'] for _, r in ok.iterrows()], index=ok.index, dtype=float)
    for qa, col in QUANTUM.items():
        for ss, seeds in SEEDSETS.items():
            keep = ok.seed.isin(list(seeds))
            for m in MODELS:
                g = ok[keep & (ok.model == m)]
                r = paired(g.groupby('seed')[col + '_auc'].mean().to_numpy(), auc_best[g.index].groupby(g.seed).mean().to_numpy())
                r = {('mean_first' if k == 'mean_quantum' else 'mean_second' if k == 'mean_comparator' else k): v for k, v in r.items()}
                dr.append({'first_arm': qa + ' (AUC)', 'second_arm': 'best_enlarged (AUC)', 'seedset': ss, 'model': m, **r, 'p_is': 'unadjusted, descriptive'})
    pd.DataFrame(dr).to_csv(os.path.join(a.out, 'descriptive_contrasts.csv'), index=False)

    # ---------------------------------------------------------------- grid-edge shares of every tuned arm
    es = []

    def add_edge(arm, m, g, quantity, values):
        es.append({'arm': arm, 'model': m, 'quantity': quantity, 'share': float(np.mean(values)), 'n_units': int(len(g))})
    for m in ['both encoders'] + MODELS:
        g = ok if m == 'both encoders' else ok[ok.model == m]
        add_edge('krr_q', m, g, 'ridge at the smallest value (1e-10)', g.krr_q_ridge_lo)
        add_edge('krr_q', m, g, 'ridge at the largest value (1e2)', g.krr_q_ridge_hi)
        add_edge('krr_q', m, g, 'any edge', (g.krr_q_ridge_lo + g.krr_q_ridge_hi) > 0)
        add_edge('krr_rbf', m, g, 'ridge at the smallest value (1e-10)', g.krr_rbf_ridge_lo)
        add_edge('krr_rbf', m, g, 'ridge at the largest value (1e2)', g.krr_rbf_ridge_hi)
        add_edge('krr_rbf', m, g, 'bandwidth at the smallest value', g.krr_rbf_gamma_lo)
        add_edge('krr_rbf', m, g, 'bandwidth at the largest value', g.krr_rbf_gamma_hi)
        add_edge('krr_rbf', m, g, 'any edge', (g.krr_rbf_ridge_lo + g.krr_rbf_ridge_hi + g.krr_rbf_gamma_lo + g.krr_rbf_gamma_hi) > 0)
        for fs in ['pca', 'full']:
            t = f'{fs}_mlp_rt'
            add_edge(t, m, g, 'hidden layers at the smallest network (64)', g[f'{t}_hidden_layer_sizes_lo'])
            add_edge(t, m, g, 'hidden layers at the largest network (256, 128)', g[f'{t}_hidden_layer_sizes_hi'])
            add_edge(t, m, g, 'alpha at the smallest value (1e-6)', g[f'{t}_alpha_lo'])
            add_edge(t, m, g, 'alpha at the largest value (1)', g[f'{t}_alpha_hi'])
            add_edge(t, m, g, 'learning rate at the smallest value (3e-4)', g[f'{t}_learning_rate_init_lo'])
            add_edge(t, m, g, 'learning rate at the largest value (3e-3)', g[f'{t}_learning_rate_init_hi'])
            add_edge(t, m, g, 'patience at the larger of its two values (50)', g[f'{t}_n_iter_no_change_hi'])
            add_edge(t, m, g, 'any edge (network size, alpha, learning rate)',
                     (g[f'{t}_hidden_layer_sizes_lo'] + g[f'{t}_hidden_layer_sizes_hi'] + g[f'{t}_alpha_lo'] + g[f'{t}_alpha_hi'] +
                      g[f'{t}_learning_rate_init_lo'] + g[f'{t}_learning_rate_init_hi']) > 0)
            add_edge(t, m, g, 'refit reached the epoch limit (2,000)', g[f'{t}_refit_at_epoch_limit'])
            add_edge(t, m, g, 'pick is one of the points of the original grid', g[f'{t}_pick_in_stored_grid'])
            t = f'{fs}_hgb_rt'
            add_edge(t, m, g, 'learning rate at the smallest value (0.01)', g[f'{t}_learning_rate_lo'])
            add_edge(t, m, g, 'learning rate at the largest value (0.3)', g[f'{t}_learning_rate_hi'])
            add_edge(t, m, g, 'depth at the smallest value (3)', g[f'{t}_max_depth_lo'])
            add_edge(t, m, g, 'depth unlimited', g[f'{t}_max_depth_hi'])
            add_edge(t, m, g, 'iterations at the smallest value (100)', g[f'{t}_max_iter_lo'])
            add_edge(t, m, g, 'iterations at the largest value (1000)', g[f'{t}_max_iter_hi'])
            add_edge(t, m, g, 'minimum samples per leaf at the smaller of its two values (5)', g[f'{t}_min_samples_leaf_lo'])
            add_edge(t, m, g, 'any edge (learning rate, depth, iterations)',
                     (g[f'{t}_learning_rate_lo'] + g[f'{t}_learning_rate_hi'] + g[f'{t}_max_depth_lo'] + g[f'{t}_max_depth_hi'] +
                      g[f'{t}_max_iter_lo'] + g[f'{t}_max_iter_hi']) > 0)
            add_edge(t, m, g, 'pick is one of the points of the original grid', g[f'{t}_pick_in_stored_grid'])
        # stored references at stage K, recomputed from the stored per-unit flags
        add_edge('q_svm (stored)', m, g, 'C at an edge', (g[f'k{K}_q_C_lo'] + g[f'k{K}_q_C_hi']) > 0)
        add_edge('q_svm (stored)', m, g, 'scored fit stopped at the iteration cap', g[f'k{K}_q_pick_capped'])
        add_edge('rbf_tuned (stored)', m, g, 'C or bandwidth at an edge',
                 (g[f'k{K}_rbf_C_lo'] + g[f'k{K}_rbf_C_hi'] + g[f'k{K}_rbf_gamma_lo'] + g[f'k{K}_rbf_gamma_hi']) > 0)
        add_edge('rbf_tuned (stored)', m, g, 'scored fit stopped at the iteration cap', g[f'k{K}_rbf_pick_capped'])
    es = pd.DataFrame(es)
    es.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)

    def edge(arm, quantity, m='both encoders'):
        return float(es[(es.arm == arm) & (es.model == m) & (es.quantity == quantity)].share.iloc[0])

    # ---------------------------------------------------------------- picks of the best classical model
    pk = []
    for m in ['both encoders'] + MODELS:
        g = ok if m == 'both encoders' else ok[ok.model == m]
        for name in [p[0] for p in STORED_POOL + NEW_POOL]:
            pk.append({'model': m, 'candidate': name, 'n_units': int(len(g)),
                       'picked_stored_set': int((g[f'k{K}_bestpooled_pick'] == name).sum()),
                       'picked_enlarged_set': int((g.best_enlarged_pick == name).sum())})
    pk = pd.DataFrame(pk)
    pk.to_csv(os.path.join(a.out, 'best_classical_picks.csv'), index=False)

    # ---------------------------------------------------------------- outcome
    def c_(qa, ss, m, c):
        return con[(con.quantum_arm == qa) & (con.seedset == ss) & (con.model == m) & (con.comparator == c)].iloc[0]

    def fav(qa, ss, m, c):
        return bool(c_(qa, ss, m, c).favourable == 1)

    sw = pd.read_csv(os.path.join(WG2, 'map_level.csv'))
    sw = sw[(sw.stage == K) & (sw.metric == 'acc') & (sw.variant == HEADLINE) & (sw.seedset == 's0-19') & (sw.comparator == 'bestpooled')]
    complete = not missing and len(ok) == expected
    verdict = {}
    for qa in QUANTUM:
        v = {'ahead_of_svm_comparators': {}, 'ahead_of_new_comparators': {}, 'not_ahead': []}
        for ss in ['s0-9', 's10-19']:
            v['ahead_of_svm_comparators'][ss] = bool(all(fav(qa, ss, m, c) for m in MODELS for c in SVM_COMP))
            v['ahead_of_new_comparators'][ss] = bool(all(fav(qa, ss, m, c) for m in MODELS for c in NEW_COMP))
            for m in MODELS:
                for c in list(SVM_COMP) + list(NEW_COMP):
                    x = c_(qa, ss, m, c)
                    if x.favourable != 1:
                        v['not_ahead'].append({'comparator': c, 'model': m, 'seedset': ss, 'reading': x.reading,
                                               'delta_mean': float(x.delta_mean), 'p_adjusted': float(x.p_adjusted),
                                               'wins': int(x.wins), 'ties': int(x.ties), 'losses': int(x.losses)})
        v['lead_20_seeds'] = {m: {c: {'lead': float(c_(qa, 's0-19', m, c).delta_mean), 'p_adjusted': float(c_(qa, 's0-19', m, c).p_adjusted),
                                      'seeds_ahead': int(c_(qa, 's0-19', m, c).wins)}
                                  for c in list(SVM_COMP) + list(REF_COMP) + list(NEW_COMP)} for m in MODELS}
        ratios = None
        if qa == 'q_svm':
            ratios = {}
            for m in MODELS:
                o = sw[sw.model == m].iloc[0]
                lead_new = float(c_(qa, 's0-19', m, 'best_enlarged').delta_mean)
                ratios[m] = {'lead_over_best_enlarged': lead_new, 'lead_over_best_stored_second_widening': float(o.delta_mean),
                             'lead_original_run': float(o.orig_delta_mean), 'ratio_to_original': lead_new / float(o.orig_delta_mean),
                             'ratio_to_second_widening': lead_new / float(o.delta_mean)}
            v['lead_ratios'] = ratios
        svm_ok = all(v['ahead_of_svm_comparators'].values())
        new_ok = all(v['ahead_of_new_comparators'].values())
        ratio_ok = True if ratios is None else bool(min(x['ratio_to_original'] for x in ratios.values()) >= RATIO_MIN)
        if not complete:
            v['outcome'] = 'not available (units missing)'
        elif svm_ok and new_ok and ratio_ok:
            v['outcome'] = 'LEAD SURVIVES (gain kept)'
        elif svm_ok and new_ok:
            v['outcome'] = 'LEAD NARROWS (gain reduced): ahead of every comparator at less than half of the original lead'
        elif svm_ok:
            v['outcome'] = 'LEAD NARROWS TO THE SVM COMPARATORS (gain reduced)'
        else:
            v['outcome'] = 'LEAD DOES NOT SURVIVE (gain removed)'
        verdict[qa] = v

    decision = {
        'post_hoc': True, 'complete': bool(complete), 'units_present': int(len(df)), 'units_expected': expected,
        'n_missing_units': len(missing), 'missing_units': missing[:50], 'n_degenerate_units': int(df.degenerate.sum()),
        'headline_map': HEADLINE, 'stage_of_the_stored_references': K,
        'rule': 'section 6 of RUNBOOK.md: favourable = mean D above 0 and adjusted p below 0.05; both encoders; seeds 0 to 9 and 10 to 19',
        'outcome_quantum_svm': verdict['q_svm']['outcome'], 'outcome_quantum_kernel_ridge': verdict['q_krr']['outcome'],
        'verdict': verdict,
        'reproduction': {r.quantity: {'n_units': int(r.n_units), 'n_equal_1e-12': int(r['n_equal_1e-12']), 'max_abs_diff': float(r.max_abs_diff),
                                      'mean_signed_diff_this_run_minus_stored': None if pd.isna(r.mean_signed_diff_this_run_minus_stored)
                                      else float(r.mean_signed_diff_this_run_minus_stored)}
                         for _, r in rep.iterrows()},
        'one_test_row_in_accuracy': one_row,
        'units_with_a_refit_svm_accuracy_more_than_one_test_row_from_stored': [f'{r.model}/q{r.q}/s{r.seed}' for _, r in repro_units_over_one_row.iterrows()],
        'edge_share_any_edge_both_encoders': {
            'krr_q': edge('krr_q', 'any edge'), 'krr_rbf': edge('krr_rbf', 'any edge'),
            'pca_mlp_rt': edge('pca_mlp_rt', 'any edge (network size, alpha, learning rate)'),
            'full_mlp_rt': edge('full_mlp_rt', 'any edge (network size, alpha, learning rate)'),
            'pca_hgb_rt': edge('pca_hgb_rt', 'any edge (learning rate, depth, iterations)'),
            'full_hgb_rt': edge('full_hgb_rt', 'any edge (learning rate, depth, iterations)'),
            'q_svm_stored': edge('q_svm (stored)', 'C at an edge'), 'rbf_tuned_stored': edge('rbf_tuned (stored)', 'C or bandwidth at an edge')},
        'edge_share_threshold_for_the_note': EDGE_NOTE, 'tie_tolerance_of_the_seed_counts': TIE_TOL,
        'best_enlarged_pick_counts': ok.best_enlarged_pick.value_counts().to_dict(),
        'best_stored_pick_counts': ok[f'k{K}_bestpooled_pick'].value_counts().to_dict(),
        'grid_points': {'krr_q': int(ok.krr_q_n_grid.max()), 'krr_rbf': int(ok.krr_rbf_n_grid.max()),
                        'mlp_retuned_per_feature_set': int(ok.pca_mlp_rt_n_grid.max()), 'hgb_retuned_per_feature_set': int(ok.pca_hgb_rt_n_grid.max()),
                        'q_svm_stage5': 15, 'rbf_tuned_stage5': 180},
        'cv_fits_failed': {t: int(ok[f'{t}_n_cv_fits_failed'].sum()) for t in ['pca_mlp_rt', 'full_mlp_rt', 'pca_hgb_rt', 'full_hgb_rt']},
        'smallest_eigenvalue_of_a_training_gram': {'quantum': float(ok.krr_q_min_eig_train_gram.min()), 'rbf_at_the_pick': float(ok.krr_rbf_min_eig_train_gram.min())},
        'code_versions': int(ok.code_md5.nunique()), 'hosts': int(ok.host.nunique()),
        'unit_seconds': {'median': float(ok.sec_total.median()), 'max': float(ok.sec_total.max()), 'sum_hours': float(ok.sec_total.sum() / 3600.0)},
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    show = {k: v for k, v in decision.items() if k not in ('missing_units', 'verdict')}
    print(json.dumps(show, indent=1))
    print('wrote per_seed.csv reproduction.csv arm_means.csv by_q.csv contrasts.csv descriptive_contrasts.csv edge_shares.csv '
          'best_classical_picks.csv decision.json')


if __name__ == '__main__':
    main()
