#!/usr/bin/env python
"""
svc_aggregate.py -- results/2026-11_favourable_regime_svm_converged: statistics, rule and outcome of RUNBOOK.md
for the three tuned kernel SVMs fitted with no iteration cap.

  python svc_aggregate.py [--parts /orcd/pool/005/sebasmos/qfx_controls/svm_converged/parts] [--out .]

parts/unit/*.csv (one row of aggregates per unit, written by svc_run.py) and the tracked aggregates, read only,
of ../2026-11_favourable_regime_comparators (per_seed.csv, contrasts.csv, decision.json) -> per_seed.csv,
cap_counts.csv, reproduction.csv, arm_means.csv, moves.csv, contrasts.csv, by_q.csv, best_classical_picks.csv,
decision.json.  No per-row data is read or written.  No git.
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
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
PARTS = '/orcd/pool/005/sebasmos/qfx_controls/svm_converged/parts'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))     # paired sign-flip test of the earlier runs
TIE_TOL = 1e-12


def paired(a, b):
    """wga.paired with the counts of seeds ahead, tied and behind taken with the tolerance TIE_TOL, as in the
    comparators folder."""
    r = wga.paired(a, b)
    d = np.asarray(a, float) - np.asarray(b, float)
    r.update({'wins': int((d > TIE_TOL).sum()), 'ties': int((np.abs(d) <= TIE_TOL).sum()), 'losses': int((d < -TIE_TOL).sum())})
    return r


MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
K = 5
FAMILY, ALPHA, RATIO_MIN = 12, 0.05, 0.5
KEYS = ['model', 'variant', 'q', 'seed']
ARMS = ['q', 'rbf', 'lin']
ARM_NAME = {'q': 'quantum SVM', 'rbf': 'RBF SVM', 'lin': 'linear SVM'}
STORED_POOL = [('pca:logreg', f'k{K}_pca_logreg'), ('pca:svm_rbf', f'k{K}_rbf'), ('pca:rf', 'stored_pca_rf'),
               ('pca:hgb', 'stored_pca_hgb'), ('pca:mlp', 'stored_pca_mlp'),
               ('full:logreg', f'k{K}_full_logreg'), ('full:svm_rbf', f'k{K}_full_rbf'), ('full:rf', 'stored_full_rf'),
               ('full:hgb', 'stored_full_hgb'), ('full:mlp', 'stored_full_mlp')]
NEW_POOL = [('pca:krr_rbf', 'krr_rbf'), ('pca:mlp_retuned', 'pca_mlp_rt'), ('pca:hgb_retuned', 'pca_hgb_rt'),
            ('full:mlp_retuned', 'full_mlp_rt'), ('full:hgb_retuned', 'full_hgb_rt')]


def conv_pool(sel):
    return [('pca:svm_rbf_no_cap', f'rbf_{sel}'), ('pca:svm_linear_no_cap', f'lin_{sel}')]


def pick_first_max(df, pool, name):
    cv = np.column_stack([df[p + '_cv_acc'].to_numpy(float) for _, p in pool])
    i = np.argmax(cv, axis=1)
    df[name + '_pick'] = [pool[j][0] for j in i]
    df[name + '_cv_acc'] = cv[np.arange(len(df)), i]
    acc = np.column_stack([df[p + '_acc'].to_numpy(float) for _, p in pool])
    df[name + '_acc'] = acc[np.arange(len(df)), i]


def seed_mean(g, col):
    return g.groupby('seed')[col].mean().to_numpy()


def sum_by_C(series):
    tot = None
    for s in series:
        v = np.array([int(x) for x in str(s).split(';')])
        tot = v if tot is None else tot + v
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--partial', action='store_true', help='test of the script on a subset of units; no outcome')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.parts, 'unit', '*.csv')))
    if not files:
        raise SystemExit(f'no parts in {a.parts}')
    raw = pd.concat([pd.read_csv(f, float_precision='round_trip', dtype={f'{arm}_{t}_gamma': str for arm in ARMS for t in ['cap', 'A', 'B', 'stored']})
                     for f in files], ignore_index=True)
    assert not raw.duplicated(KEYS).any() and set(raw['mode']) == {'production'}
    st = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    cd = json.load(open(os.path.join(CMP, 'decision.json')))
    expected = len(MODELS) * len(QS) * 20
    complete = bool(len(raw) == expected and not a.partial)
    n0 = len(raw)
    df = raw.merge(st.drop(columns=[c for c in st.columns if c in raw.columns and c not in KEYS]), on=KEYS, how='left', validate='one_to_one')
    assert len(df) == n0 and df[f'k{K}_q_acc'].notna().all(), 'a unit has no stored counterpart'
    df = df.sort_values(KEYS).reset_index(drop=True)
    assert df.limit_sec.nunique() == 1, 'one wall-clock limit expected'
    limit = float(df.limit_sec.iloc[0])
    assert int(df.n_fits_failed.sum()) == 0, 'a fit failed'

    # ---------------------------------------------------------------- comparators
    pick_first_max(df, STORED_POOL + NEW_POOL, 'chk')
    assert (df.chk_pick == df.best_enlarged_pick).all() and np.array_equal(df.chk_acc.to_numpy(), df.best_enlarged_acc.to_numpy()), \
        'best classical model of the comparators run not reproduced'
    df = df.drop(columns=[c for c in df.columns if c.startswith('chk_')])
    for sel in ['A', 'B']:
        pick_first_max(df, STORED_POOL + NEW_POOL + conv_pool(sel), f'best_{sel}')
    # the stored values of the three arms as the stored run has them (second widening, stage 5)
    for arm in ARMS:
        assert np.allclose(df[f'{arm}_stored_acc'].to_numpy(), df[f'k{K}_{arm}_acc'].to_numpy(), atol=1e-12, rtol=0), 'stored reference differs between the two sources'
    front = KEYS + ['n_train', 'n_test', 'host', 'limit_sec']
    cols = [c for c in raw.columns if c not in front and c not in ('mode', 'code_md5', 'n_cpus', 'host_build', 'features_from_store')]
    extra = ['mlp_retuned_cv_acc', 'mlp_retuned_acc', 'hgb_retuned_cv_acc', 'hgb_retuned_acc', 'krr_rbf_cv_acc', 'krr_rbf_acc',
             'best_enlarged_pick', 'best_enlarged_cv_acc', 'best_enlarged_acc', 'best_A_pick', 'best_A_cv_acc', 'best_A_acc',
             'best_B_pick', 'best_B_cv_acc', 'best_B_acc']
    df[front + cols + extra].to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)

    scopes = [('both encoders', df)] + [(m, df[df.model == m]) for m in MODELS]

    # ---------------------------------------------------------------- cap counts
    cc = []
    for scope, g in scopes:
        for arm in ARMS:
            n_cv = int(g[f'{arm}_n_cv_fits'].sum())
            sC, tC, nC = sum_by_C(g[f'{arm}_stored_cv_hit_by_C']), sum_by_C(g[f'{arm}_cap_cv_hit_by_C']), sum_by_C(g[f'{arm}_nocap_cv_not_ended_by_C'])
            cc.append({
                'arm': ARM_NAME[arm], 'scope': scope, 'n_units': int(len(g)), 'grid_points': int(g[f'{arm}_n_cand'].max()), 'cv_fits': n_cv,
                'iteration_cap_of_the_stored_run': {'q': 50_000_000, 'rbf': 50_000_000, 'lin': 20000}[arm],
                'stored_cv_fits_at_the_cap': int(g[f'{arm}_stored_n_cv_hit'].sum()),
                'stored_units_with_a_cv_fit_at_the_cap': int((g[f'{arm}_stored_n_cv_hit'] > 0).sum()),
                'stored_scored_fits_at_the_cap': int(g[f'{arm}_stored_pick_hit_cap'].sum()),
                'stored_cv_fits_at_the_cap_by_C': ';'.join(str(int(x)) for x in sC),
                'this_run_cv_fits_at_the_cap': int(g[f'{arm}_cap_n_cv_hit'].sum()),
                'this_run_units_with_a_cv_fit_at_the_cap': int((g[f'{arm}_cap_n_cv_hit'] > 0).sum()),
                'this_run_scored_fits_at_the_cap': int(g[f'{arm}_cap_pick_hit_cap'].sum()),
                'this_run_cv_fits_at_the_cap_by_C': ';'.join(str(int(x)) for x in tC),
                'this_run_units_with_the_stored_counts_by_C': int(g[f'{arm}_cap_same_cv_hit_by_C_as_stored'].sum()),
                'no_cap_cv_fits_run': int(g[f'{arm}_nocap_n_cv_run'].sum()),
                'no_cap_cv_fits_ended_within_the_limit': int(g[f'{arm}_nocap_n_cv_ended'].sum()),
                'no_cap_cv_fits_not_ended_within_the_limit': int(g[f'{arm}_nocap_n_cv_not_ended'].sum()),
                'no_cap_cv_fits_not_ended_by_C': ';'.join(str(int(x)) for x in nC),
                'fits_at_the_cap_that_ended_with_no_cap': int(g[f'{arm}_hit_n_ended_without_cap'].sum()),
                'fits_at_the_cap_that_did_not_end_with_no_cap': int(g[f'{arm}_hit_n_not_ended_without_cap'].sum()),
                'no_cap_scored_fits_ended_within_the_limit': int(g[f'{arm}_A_refit_ended_without_cap'].sum()),
                'largest_iteration_count_of_a_fit_with_no_cap': int(g[f'{arm}_nocap_max_iter_ended'].max()),
                'longest_fit_with_no_cap_seconds': float(g[f'{arm}_nocap_max_sec_ended'].max()),
                'fits_below_the_cap': int(g[f'{arm}_nohit_n'].sum()),
                'units_with_a_fit_below_the_cap_whose_accuracy_differs_with_no_cap': int((g[f'{arm}_nohit_max_absdiff_acc'] > 0).sum()),
                'fits_below_the_cap_largest_accuracy_difference_with_no_cap': float(g[f'{arm}_nohit_max_absdiff_acc'].max()),
                'fits_below_the_cap_with_another_iteration_count_with_no_cap': int(g[f'{arm}_nohit_n_iterations_differ'].sum()),
                'units_whose_pick_changes_with_no_cap': int((g[f'{arm}_A_same_pick_as_cap'] == 0).sum()),
                'selection_B_grid_points_removed': int(g[f'{arm}_B_n_points_removed'].sum()),
                'selection_B_units_with_another_pick_than_A': int((g[f'{arm}_B_same_pick_as_A'] == 0).sum())})
    cc = pd.DataFrame(cc)
    cc.to_csv(os.path.join(a.out, 'cap_counts.csv'), index=False)

    # ---------------------------------------------------------------- reproduction of the stored fits (pass with the stored caps)
    rep = []

    def add_rep(name, scope, ad, signed=None, note=''):
        ad = np.asarray(ad, float)
        rep.append({'quantity': name, 'scope': scope, 'n_units': int(len(ad)), 'n_equal_1e-12': int((ad < 1e-12).sum()), 'max_abs_diff': float(ad.max()),
                    'mean_abs_diff': float(ad.mean()), 'mean_signed_diff_this_run_minus_stored': float(np.mean(signed)) if signed is not None else np.nan,
                    'n_units_this_run_higher': int((np.asarray(signed) > 1e-12).sum()) if signed is not None else -1,
                    'n_units_this_run_lower': int((np.asarray(signed) < -1e-12).sum()) if signed is not None else -1, 'note': note})
    add_rep('row counts (train, test) equal to the stored unit', 'both encoders', 1.0 - df.repro_same_rows, note='difference = 1 if a row count differs')
    add_rep('class share, training rows', 'both encoders', df.repro_absdiff_pos_frac_train, note='rebuilt engineered label against the stored second widening')
    add_rep('class share, test rows', 'both encoders', df.repro_absdiff_pos_frac_test, note='rebuilt engineered label against the stored second widening')
    for scope, g in scopes:
        for arm in ARMS:
            add_rep(f'{ARM_NAME[arm]} with the stored cap: pick differs from the stored pick', scope, 1.0 - g[f'{arm}_cap_same_pick_as_stored'],
                    note='difference = 1 if C (or the bandwidth) differs')
            add_rep(f'{ARM_NAME[arm]} with the stored cap: CV accuracy of the pick', scope, g[f'{arm}_cap_absdiff_cv_vs_stored'],
                    g[f'{arm}_cap_cv_acc'] - g[f'{arm}_stored_cv_acc'], 'this run against the stored second widening, stage 5')
            add_rep(f'{ARM_NAME[arm]} with the stored cap: test accuracy', scope, g[f'{arm}_cap_absdiff_acc_vs_stored'],
                    g[f'{arm}_cap_acc'] - g[f'{arm}_stored_acc'], 'this run against the stored second widening, stage 5')
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(a.out, 'reproduction.csv'), index=False)

    # ---------------------------------------------------------------- arm means
    VERS = {'stored': 'stored', 'cap': 'this run, stored cap', 'A': 'no cap (selection A, the rule)', 'B': 'no cap (selection B, ended fits only)'}
    am = []
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for arm in ARMS:
                for v, lab in VERS.items():
                    am.append({'seedset': ss, 'model': m, 'arm': ARM_NAME[arm], 'version': lab, 'n_seeds': g.seed.nunique(), 'n_units': len(g),
                               'test_acc_mean': float(seed_mean(g, f'{arm}_{v}_acc').mean()), 'cv_acc_mean': float(seed_mean(g, f'{arm}_{v}_cv_acc').mean())})
            for col, lab in [('best_enlarged', 'stored (comparators run)'), ('best_A', 'with the SVMs of selection A'), ('best_B', 'with the SVMs of selection B')]:
                am.append({'seedset': ss, 'model': m, 'arm': 'best classical model of the enlarged set', 'version': lab, 'n_seeds': g.seed.nunique(),
                           'n_units': len(g), 'test_acc_mean': float(seed_mean(g, col + '_acc').mean()), 'cv_acc_mean': float(seed_mean(g, col + '_cv_acc').mean())})
    am = pd.DataFrame(am)
    am.to_csv(os.path.join(a.out, 'arm_means.csv'), index=False)

    # ---------------------------------------------------------------- how picks and accuracies move (descriptive, unadjusted)
    mv = []
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for arm in ARMS:
                for later, earlier in [('A', 'cap'), ('A', 'stored'), ('B', 'cap'), ('cap', 'stored')]:
                    r = paired(seed_mean(g, f'{arm}_{later}_acc'), seed_mean(g, f'{arm}_{earlier}_acc'))
                    r = {('mean_later' if x == 'mean_quantum' else 'mean_earlier' if x == 'mean_comparator' else x): v for x, v in r.items()}
                    u = (g[f'{arm}_{later}_acc'] - g[f'{arm}_{earlier}_acc']).to_numpy()
                    if earlier == 'stored':
                        same = ((g[f'{arm}_{later}_C'] == g[f'{arm}_stored_C']) &
                                ((g[f'{arm}_{later}_gamma'].fillna('') == g[f'{arm}_stored_gamma'].fillna('')) if arm == 'rbf' else True))
                    else:
                        same = g[f'{arm}_{later}_ci'] == g[f'{arm}_{earlier}_ci']
                    mv.append({'arm': ARM_NAME[arm], 'later': VERS[later], 'earlier': VERS[earlier], 'seedset': ss, 'model': m, **r, 'p_is': 'unadjusted, descriptive',
                               'cv_acc_change_mean': float((g[f'{arm}_{later}_cv_acc'] - g[f'{arm}_{earlier}_cv_acc']).mean()),
                               'units_with_another_pick': int((~same).sum()), 'units_higher': int((u > 1e-12).sum()),
                               'units_equal': int((np.abs(u) <= 1e-12).sum()), 'units_lower': int((u < -1e-12).sum()),
                               'largest_abs_change_in_a_unit': float(np.abs(u).max()), 'n_units': int(len(g))})
    mv = pd.DataFrame(mv)
    mv.to_csv(os.path.join(a.out, 'moves.csv'), index=False)

    # ---------------------------------------------------------------- contrasts of the rule
    def comps(sel):
        return [(f'rbf_{sel}', 'RBF SVM, no cap', 'SVM comparator'), (f'lin_{sel}', 'linear SVM, no cap', 'SVM comparator'),
                ('krr_rbf', 'RBF kernel ridge (comparators run)', 'comparator of the comparators run'),
                ('mlp_retuned', 'retuned perceptron (comparators run)', 'comparator of the comparators run'),
                ('hgb_retuned', 'retuned gradient boosting (comparators run)', 'comparator of the comparators run'),
                (f'best_{sel}', 'best classical model of the enlarged set with the SVMs fitted with no cap', 'best classical model')]
    rows = []
    for sel, sel_name in [('A', 'A (the rule)'), ('B', 'B (ended fits only, sensitivity)')]:
        for ss, seeds in SEEDSETS.items():
            sub = df[df.seed.isin(list(seeds))]
            for m, g in sub.groupby('model'):
                for col, name, kind in comps(sel):
                    r = paired(seed_mean(g, f'q_{sel}_acc'), seed_mean(g, col + '_acc'))
                    rows.append({'selection': sel_name, 'quantum_arm': 'quantum SVM, no cap', 'seedset': ss, 'model': m, 'comparator': name, 'comparator_kind': kind,
                                 'comparator_column': col, **r, 'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])),
                                 'adjustment': f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'})
    # reference rows: the arms of this run with the stored caps, and the stored arms
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for v, sel_name, qn in [('cap', 'reference: this run with the stored caps', 'quantum SVM, stored cap, this run'),
                                    ('stored', 'reference: stored run', 'quantum SVM, stored')]:
                cl = [(f'rbf_{v}', 'RBF SVM', 'SVM comparator'), (f'lin_{v}', 'linear SVM', 'SVM comparator')]
                if v == 'stored':
                    cl.append(('best_enlarged', 'best classical model of the enlarged set (comparators run)', 'best classical model'))
                for col, name, kind in cl:
                    r = paired(seed_mean(g, f'q_{v}_acc'), seed_mean(g, col + '_acc'))
                    rows.append({'selection': sel_name, 'quantum_arm': qn, 'seedset': ss, 'model': m, 'comparator': name, 'comparator_kind': kind,
                                 'comparator_column': col, **r, 'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])),
                                 'adjustment': f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'})
    # reference rows added by amendment 1 (descriptive): the stored quantum SVM, whose fits never reached the cap either, against the
    # comparators of selection A; it shows what the run-to-run difference of the quantum arm between nodes does to the lead
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for col, name, kind in [x for x in comps('A') if x[0] in ('rbf_A', 'lin_A', 'best_A')]:
                r = paired(seed_mean(g, 'q_stored_acc'), seed_mean(g, col + '_acc'))
                rows.append({'selection': 'reference: stored quantum SVM against the comparators of selection A', 'quantum_arm': 'quantum SVM, stored', 'seedset': ss,
                             'model': m, 'comparator': name, 'comparator_kind': kind, 'comparator_column': col, **r,
                             'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])),
                             'adjustment': f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'})
    con = pd.DataFrame(rows)
    con['favourable'] = ((con.delta_mean > 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['unfavourable'] = ((con.delta_mean < 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['reading'] = np.where(con.favourable == 1, 'ahead', np.where(con.unfavourable == 1, 'behind', 'tie'))
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)
    if complete:                      # the stored contrasts of the comparators run must come out of the stored columns again
        sc = pd.read_csv(os.path.join(CMP, 'contrasts.csv'))
        for _, r in con[con.selection == 'reference: stored run'].iterrows():
            o = sc[(sc.quantum_arm == 'q_svm') & (sc.seedset == r.seedset) & (sc.model == r.model) &
                   (sc.comparator == {'rbf_stored': 'rbf_tuned', 'lin_stored': 'lin_tuned', 'best_enlarged': 'best_enlarged'}[r.comparator_column])].iloc[0]
            assert abs(o.delta_mean - r.delta_mean) < 1e-12 and abs(o.p_two_sided - r.p_two_sided) < 1e-12, 'stored contrast not reproduced'

    # ---------------------------------------------------------------- by qubit count (20 seeds, descriptive)
    bq = []
    for (m, q), g in df.groupby(['model', 'q']):
        gs = g.sort_values('seed')
        r = {'model': m, 'q': q, 'n_units': int(len(g)), 'quantum_svm_no_cap_test_acc': float(g.q_A_acc.mean())}
        for col, name in [('rbf_A', 'rbf_svm_no_cap'), ('lin_A', 'linear_svm_no_cap'), ('best_A', 'best_classical')]:
            x = paired(gs.q_A_acc.to_numpy(), gs[col + '_acc'].to_numpy())
            r.update({name + '_test_acc': float(g[col + '_acc'].mean()), 'lead_over_' + name: x['delta_mean'], name + '_seeds_ahead': x['wins'],
                      name + '_seeds_tied': x['ties'], name + '_seeds_behind': x['losses'], name + '_p_unadjusted': x['p_two_sided']})
        bq.append(r)
    pd.DataFrame(bq).to_csv(os.path.join(a.out, 'by_q.csv'), index=False)

    # ---------------------------------------------------------------- picks of the best classical model
    pk = []
    for scope, g in scopes:
        for name in [p[0] for p in STORED_POOL + NEW_POOL + conv_pool('A')]:
            pk.append({'scope': scope, 'candidate': name, 'n_units': int(len(g)), 'picked_comparators_run': int((g.best_enlarged_pick == name).sum()),
                       'picked_with_the_svms_of_selection_A': int((g.best_A_pick == name).sum()),
                       'picked_with_the_svms_of_selection_B': int((g.best_B_pick == name).sum())})
    pd.DataFrame(pk).to_csv(os.path.join(a.out, 'best_classical_picks.csv'), index=False)

    # ---------------------------------------------------------------- outcome
    orig = {m: float(cd['verdict']['q_svm']['lead_ratios'][m]['lead_original_run']) for m in MODELS}

    def verdict(sel, sel_name):
        cs = con[con.selection == sel_name]

        def c_(ss, m, col):
            return cs[(cs.seedset == ss) & (cs.model == m) & (cs.comparator_column == col)].iloc[0]
        svm = [f'rbf_{sel}', f'lin_{sel}']
        others = ['krr_rbf', 'mlp_retuned', 'hgb_retuned', f'best_{sel}']
        v = {'ahead_of_the_svm_comparators': {}, 'ahead_of_the_other_comparators': {}, 'not_ahead': [], 'cells': {}}
        for ss in ['s0-9', 's10-19']:
            v['ahead_of_the_svm_comparators'][ss] = bool(all(c_(ss, m, c).favourable == 1 for m in MODELS for c in svm))
            v['ahead_of_the_other_comparators'][ss] = bool(all(c_(ss, m, c).favourable == 1 for m in MODELS for c in others))
            for m in MODELS:
                for c in svm + others:
                    x = c_(ss, m, c)
                    v['cells'][f'{m} {ss} {x.comparator}'] = {'reading': x.reading, 'lead': float(x.delta_mean), 'p_adjusted': float(x.p_adjusted),
                                                              'seeds_ahead': int(x.wins), 'seeds_tied': int(x.ties), 'seeds_behind': int(x.losses)}
                    if x.favourable != 1:
                        v['not_ahead'].append({'comparator': x.comparator, 'model': m, 'seedset': ss, 'reading': x.reading, 'lead': float(x.delta_mean),
                                               'p_adjusted': float(x.p_adjusted), 'seeds_ahead': int(x.wins), 'seeds_tied': int(x.ties), 'seeds_behind': int(x.losses)})
        v['lead_20_seeds'] = {m: {c_('s0-19', m, c).comparator: {'lead': float(c_('s0-19', m, c).delta_mean), 'p_adjusted': float(c_('s0-19', m, c).p_adjusted),
                                                                 'seeds_ahead': int(c_('s0-19', m, c).wins)} for c in svm + others} for m in MODELS}
        v['lead_ratios'] = {m: {'lead_over_the_best_classical_model': float(c_('s0-19', m, f'best_{sel}').delta_mean), 'lead_original_run': orig[m],
                                'ratio_to_the_original_lead': float(c_('s0-19', m, f'best_{sel}').delta_mean) / orig[m]} for m in MODELS}
        svm_ok = all(v['ahead_of_the_svm_comparators'].values())
        other_ok = all(v['ahead_of_the_other_comparators'].values())
        ratio_ok = bool(min(x['ratio_to_the_original_lead'] for x in v['lead_ratios'].values()) >= RATIO_MIN)
        if not complete:
            v['outcome'] = 'not available (units missing)'
        elif svm_ok and other_ok and ratio_ok:
            v['outcome'] = 'LEAD SURVIVES (gain kept)'
        elif svm_ok and other_ok:
            v['outcome'] = 'LEAD NARROWS (gain reduced): ahead of every comparator at less than half of the original lead'
        elif svm_ok:
            v['outcome'] = 'LEAD NARROWS TO THE SVM COMPARATORS (gain reduced)'
        else:
            v['outcome'] = 'LEAD DOES NOT SURVIVE (gain removed)'
        return v
    vA, vB = verdict('A', 'A (the rule)'), verdict('B', 'B (ended fits only, sensitivity)')
    both = cc[cc.scope == 'both encoders'].set_index('arm')
    decision = {
        'post_hoc': True, 'complete': complete, 'units': int(len(df)), 'units_expected': expected,
        'wall_clock_limit_per_fit_seconds': limit,
        'rule': 'section 6 of RUNBOOK.md (the rule of the comparators runbook): favourable = mean D above 0 and adjusted p (12 x p) below 0.05; both '
                'encoders; seeds 0 to 9 and 10 to 19; lead ratio at least 0.5',
        'outcome': vA['outcome'], 'outcome_selection_B_sensitivity': vB['outcome'], 'verdict_selection_A': vA, 'verdict_selection_B': vB,
        'the_two_selections_are_the_same_in_every_unit': bool(all((df[f'{arm}_B_same_pick_as_A'] == 1).all() for arm in ARMS)),
        'cap_counts_both_encoders': {arm: {k: (v.item() if hasattr(v, 'item') else v) for k, v in both.loc[ARM_NAME[arm]].items()} for arm in ARMS},
        'every_fit_with_no_cap_ended_within_the_limit': bool(int(cc[cc.scope == 'both encoders'].no_cap_cv_fits_not_ended_within_the_limit.sum()) == 0 and
                                                           all(int(df[f'{arm}_A_refit_ended_without_cap'].sum()) == len(df) for arm in ARMS)),
        'quantum_svm_with_no_cap_equals_the_stored_quantum_svm_units': int(((df.q_A_acc - df.q_stored_acc).abs() < 1e-12).sum()),
        'linear_svm_with_no_cap_equals_the_stored_linear_svm_units': int(((df.lin_A_acc - df.lin_stored_acc).abs() < 1e-12).sum()),
        'rbf_svm_with_no_cap_equals_the_stored_rbf_svm_units': int(((df.rbf_A_acc - df.rbf_stored_acc).abs() < 1e-12).sum()),
        'lead_original_run': orig, 'lead_ratio_floor': RATIO_MIN, 'tie_tolerance_of_the_seed_counts': TIE_TOL,
        'best_classical_pick_counts_selection_A': df.best_A_pick.value_counts().to_dict(),
        'best_classical_pick_counts_comparators_run': df.best_enlarged_pick.value_counts().to_dict(),
        'code_versions': int(df.code_md5.nunique()), 'hosts': int(df.host.nunique()),
        'fit_step_seconds_per_unit': {'median': float(df.sec_total.median()), 'max': float(df.sec_total.max()), 'sum_hours': float(df.sec_total.sum() / 3600.0),
                                      'cpu_hours_allocated': float((df.sec_total * df.n_cpus).sum() / 3600.0)},
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    show = {k: v for k, v in decision.items() if k not in ('verdict_selection_A', 'verdict_selection_B', 'cap_counts_both_encoders')}
    print(json.dumps(show, indent=1))
    print(cc[cc.scope == 'both encoders'].T.to_string())
    print('wrote per_seed.csv cap_counts.csv reproduction.csv arm_means.csv moves.csv contrasts.csv by_q.csv best_classical_picks.csv decision.json')


if __name__ == '__main__':
    main()
