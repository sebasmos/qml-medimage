#!/usr/bin/env python
"""
qcp_aggregate.py -- results/2026-11_favourable_regime_comparators_mlp: statistics, rule and outcome of
RUNBOOK.md for the perceptron with a grid widened in stages.

  python qcp_aggregate.py [--parts parts] [--out .]

parts/unit/*_k<stage>.csv (aggregates of one unit and stage each, written by qcp_run.py), stage_grids.json and
the tracked aggregates, read only, of ../2026-11_favourable_regime_comparators (per_seed.csv, contrasts.csv,
decision.json) -> per_seed.csv, stage_means.csv, contrasts.csv, gains.csv, edge_shares.csv, pick_shares.csv,
profile.csv, best_classical_picks.csv, reproduction.csv, decision.json.
No per-row data is read or written.  No git.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import pandas as pd

import qcp_grid as G

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))     # paired sign-flip test of the earlier runs
TIE_TOL = 1e-12                          # seeds ahead / tied / behind: two seed means closer than this count as tied


def paired(a, b):
    """wga.paired with the counts of seeds ahead, tied and behind taken with the tolerance TIE_TOL (as in the comparators
    folder after its amendment 3).  Mean, sd and p are those of wga.paired."""
    r = wga.paired(a, b)
    d = np.asarray(a, float) - np.asarray(b, float)
    r.update({'wins': int((d > TIE_TOL).sum()), 'ties': int((np.abs(d) <= TIE_TOL).sum()), 'losses': int((d < -TIE_TOL).sum())})
    return r

MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
K5 = 5
FAMILY, ALPHA, RATIO_MIN = 12, 0.05, 0.5
KEYS = ['model', 'variant', 'q', 'seed']
FS_NAME = {'pca': 'reduced features', 'full': 'full embedding'}
STORED_POOL = [('pca:logreg', f'k{K5}_pca_logreg'), ('pca:svm_rbf', f'k{K5}_rbf'), ('pca:rf', 'stored_pca_rf'),
               ('pca:hgb', 'stored_pca_hgb'), ('pca:mlp', 'stored_pca_mlp'),
               ('full:logreg', f'k{K5}_full_logreg'), ('full:svm_rbf', f'k{K5}_full_rbf'), ('full:rf', 'stored_full_rf'),
               ('full:hgb', 'stored_full_hgb'), ('full:mlp', 'stored_full_mlp')]


def new_pool(pca_mlp, full_mlp, name='mlp_widened'):
    return [('pca:krr_rbf', 'krr_rbf'), (f'pca:{name}', pca_mlp), ('pca:hgb_retuned', 'pca_hgb_rt'),
            (f'full:{name}', full_mlp), ('full:hgb_retuned', 'full_hgb_rt')]


def pick_first_max(df, pool, name):
    cv = np.column_stack([df[p + '_cv_acc'].to_numpy(float) for _, p in pool])
    i = np.argmax(cv, axis=1)
    df[name + '_pick'] = [pool[j][0] for j in i]
    df[name + '_cv_acc'] = cv[np.arange(len(df)), i]
    acc = np.column_stack([df[p + '_acc'].to_numpy(float) for _, p in pool])
    df[name + '_acc'] = acc[np.arange(len(df)), i]


def seed_mean(g, col):
    return g.groupby('seed')[col].mean().to_numpy()


def prof(s):
    return {k: float(v) for k, v in (x.split('=') for x in str(s).split(';'))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--grids', default=G.GRIDS)
    ap.add_argument('--partial', action='store_true', help='test of the script on a subset of units (smoke test); no outcome')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.parts, 'unit', '*_k*.csv')))
    if not files:
        raise SystemExit(f'no parts in {a.parts}')
    raw = pd.concat([pd.read_csv(f, dtype={'pca_net': str, 'full_net': str}, float_precision='round_trip') for f in files], ignore_index=True)
    grids = json.load(open(a.grids))
    st = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    cd = json.load(open(os.path.join(CMP, 'decision.json')))
    if a.partial:
        st = st.merge(raw[raw.stage == 0][KEYS], on=KEYS)
    expected = len(MODELS) * len(QS) * 20
    n_by_stage = raw.groupby('stage').size().to_dict()
    stages = []
    for k in range(G.MAX_STAGE + 1):
        if n_by_stage.get(k, 0) == len(st) and (not stages or stages[-1] == k - 1):
            stages.append(k)
    if not stages:
        raise SystemExit(f'stage 0 is not complete: {n_by_stage}')
    K = stages[-1]
    planned = sorted(int(k) for k in grids['stages'])
    all_planned = bool(K == planned[-1])
    closed = json.load(open(os.path.join(a.out, 'run_closed.json'))) if os.path.exists(os.path.join(a.out, 'run_closed.json')) else None
    assert closed is None or (int(closed['widest_complete_stage']) == K and not all_planned), 'run_closed.json does not fit the parts'
    complete = bool(len(st) == expected and str(K) in grids.get('log', {}) and (all_planned or closed is not None))
    last_active = {fs: max(k for k in stages if grids['stages'][str(k)].get(fs)) for fs in G.FS}

    # ---------------------------------------------------------------- one row per unit
    df = st.copy()
    for k in stages:
        p = raw[raw.stage == k].drop(columns=['stage'])
        keep = KEYS + [c for c in p.columns if c not in KEYS]
        p = p[keep].rename(columns={c: f's{k}_{c}' for c in p.columns if c not in KEYS})
        n0 = len(df)
        df = df.merge(p, on=KEYS, how='left', validate='one_to_one')
        assert len(df) == n0 and df[f's{k}_pca_acc'].notna().all(), f'a unit has no stage {k}'
    df = df.sort_values(KEYS).reset_index(drop=True)
    # the stored best classical model of the comparators run must come out of the same code
    pick_first_max(df, STORED_POOL + new_pool('pca_mlp_rt', 'full_mlp_rt', 'mlp_retuned'), 'chk')
    assert (df.chk_pick == df.best_enlarged_pick).all() and np.array_equal(df.chk_acc.to_numpy(), df.best_enlarged_acc.to_numpy()), \
        'best classical model of the comparators run not reproduced'
    df = df.drop(columns=[c for c in df.columns if c.startswith('chk_')])
    for k in stages:
        pick_first_max(df, [('pca', f's{k}_pca'), ('full', f's{k}_full')], f's{k}_mlp')
        pick_first_max(df, STORED_POOL + new_pool(f's{k}_pca', f's{k}_full'), f's{k}_best')
    df['q_svm_acc'] = df[f'k{K5}_q_acc']
    front = KEYS + ['n_train', 'n_test', 'q_svm_acc', 'pca_mlp_rt_cv_acc', 'pca_mlp_rt_acc', 'pca_mlp_rt_hp', 'full_mlp_rt_cv_acc', 'full_mlp_rt_acc',
                    'full_mlp_rt_hp', 'mlp_retuned_pick', 'mlp_retuned_cv_acc', 'mlp_retuned_acc', 'best_enlarged_pick', 'best_enlarged_cv_acc',
                    'best_enlarged_acc']
    scols = [c for c in df.columns if c[0] == 's' and c[1:2].isdigit() and c[2] == '_' and '_prof_' not in c]
    df[front + scols].to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)

    # arms of the tables: name -> column prefix (test accuracy = prefix + '_acc', CV accuracy = prefix + '_cv_acc')
    def arms(k):
        if k == 'cmp':
            return {'pca_mlp': 'pca_mlp_rt', 'full_mlp': 'full_mlp_rt', 'mlp': 'mlp_retuned', 'best_classical': 'best_enlarged'}
        return {'pca_mlp': f's{k}_pca', 'full_mlp': f's{k}_full', 'mlp': f's{k}_mlp', 'best_classical': f's{k}_best'}
    labels = ['cmp'] + stages
    lab = lambda k: 'comparators run (stored)' if k == 'cmp' else f'stage {k}'

    # ---------------------------------------------------------------- means per encoder, seed set and stage
    sm = []
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            sm.append({'seedset': ss, 'model': m, 'stage': 'stored', 'arm': 'q_svm', 'n_seeds': g.seed.nunique(), 'n_units': len(g),
                       'test_acc_mean': float(seed_mean(g, 'q_svm_acc').mean()), 'cv_acc_mean': float(seed_mean(g, f'k{K5}_q_cv_acc').mean())})
            for k in labels:
                for arm, col in arms(k).items():
                    sm.append({'seedset': ss, 'model': m, 'stage': lab(k), 'arm': arm, 'n_seeds': g.seed.nunique(), 'n_units': len(g),
                               'test_acc_mean': float(seed_mean(g, col + '_acc').mean()), 'cv_acc_mean': float(seed_mean(g, col + '_cv_acc').mean())})
    sm = pd.DataFrame(sm)
    sm.to_csv(os.path.join(a.out, 'stage_means.csv'), index=False)

    # ---------------------------------------------------------------- contrasts of the rule (quantum SVM minus X)
    rows = []
    for k in labels:
        for ss, seeds in SEEDSETS.items():
            sub = df[df.seed.isin(list(seeds))]
            for m, g in sub.groupby('model'):
                for arm in ['mlp', 'best_classical']:
                    r = paired(seed_mean(g, 'q_svm_acc'), seed_mean(g, arms(k)[arm] + '_acc'))
                    rows.append({'stage': lab(k), 'seedset': ss, 'model': m, 'comparator': arm, **r,
                                 'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])),
                                 'adjustment': f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'})
    con = pd.DataFrame(rows)
    con['favourable'] = ((con.delta_mean > 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['unfavourable'] = ((con.delta_mean < 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['reading'] = np.where(con.favourable == 1, 'ahead', np.where(con.unfavourable == 1, 'behind', 'tie'))
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)
    cc = pd.read_csv(os.path.join(CMP, 'contrasts.csv'))
    for _, r in con[con.stage == lab('cmp')].iloc[:0 if a.partial else None].iterrows():       # the stored contrasts of the comparators run must come out again
        o = cc[(cc.quantum_arm == 'q_svm') & (cc.seedset == r.seedset) & (cc.model == r.model) &
               (cc.comparator == {'mlp': 'mlp_retuned', 'best_classical': 'best_enlarged'}[r.comparator])].iloc[0]
        assert abs(o.delta_mean - r.delta_mean) < 1e-12 and abs(o.p_adjusted - r.p_adjusted) < 1e-12, 'stored contrast not reproduced'

    def c_(k, ss, m, arm):
        return con[(con.stage == lab(k)) & (con.seedset == ss) & (con.model == m) & (con.comparator == arm)].iloc[0]

    # ---------------------------------------------------------------- the perceptron's own gain per stage (descriptive)
    gr = []
    pairs = [(stages[i], stages[i - 1]) for i in range(1, len(stages))] + [(k, 0) for k in stages[2:]] + [(k, 'cmp') for k in stages]
    for k, j in pairs:
        for ss, seeds in SEEDSETS.items():
            sub = df[df.seed.isin(list(seeds))]
            for m, g in sub.groupby('model'):
                for arm in ['pca_mlp', 'full_mlp', 'mlp', 'best_classical']:
                    r = paired(seed_mean(g, arms(k)[arm] + '_acc'), seed_mean(g, arms(j)[arm] + '_acc'))
                    r = {('mean_later' if x == 'mean_quantum' else 'mean_earlier' if x == 'mean_comparator' else x): v for x, v in r.items()}
                    u = (g[arms(k)[arm] + '_acc'] - g[arms(j)[arm] + '_acc']).to_numpy()
                    gr.append({'arm': arm, 'later': lab(k), 'earlier': lab(j), 'seedset': ss, 'model': m, **r, 'p_is': 'unadjusted, descriptive',
                               'cv_acc_gain_mean': float((g[arms(k)[arm] + '_cv_acc'] - g[arms(j)[arm] + '_cv_acc']).mean()),
                               'units_higher': int((u > 1e-12).sum()), 'units_equal': int((np.abs(u) <= 1e-12).sum()),
                               'units_lower': int((u < -1e-12).sum())})
    gr = pd.DataFrame(gr)
    gr.to_csv(os.path.join(a.out, 'gains.csv'), index=False)

    # ---------------------------------------------------------------- edge shares, pick shares and CV profiles per stage
    es, ps, pr = [], [], []
    scopes = [('both encoders', df)] + [(m, df[df.model == m]) for m in MODELS]

    def picks_of(g, k, fs):
        if k == 'cmp':
            out = []
            for hp in g[f'{fs}_mlp_rt_hp']:
                d = dict(x.split('=', 1) for x in hp.split(';'))
                out.append({ax: d[G.CMP_HP[ax]] for ax in G.AXES})
            return out
        return [{ax: r[f's{k}_{fs}_{ax}'] for ax in G.AXES} for _, r in g.iterrows()]
    rule_ok = {}
    for k in labels:
        for fs in G.FS:
            kk = 0 if k == 'cmp' else k
            if k != 'cmp' and grids['stages'][str(k)].get(fs) is None:
                continue                                      # feature set not run at this stage: its picks are those of its last stage
            lists = grids['stages'][str(kk)][fs]
            for scope, g in scopes:
                picks = picks_of(g, k, fs)
                sh = G.shares_of(picks)
                for e in G.edges(lists, sh):
                    strict = np.nan
                    if k != 'cmp':
                        end = [G.val_str(e['axis'], v) for v in G.values(e['axis'], e['position'], e['position'])]
                        s_ = []
                        for x in g[f's{k}_{fs}_prof_{e["axis"]}']:
                            d = prof(x)
                            ins = [v for kx, v in d.items() if kx in end]
                            outs = [v for kx, v in d.items() if kx not in end]
                            s_.append(bool(ins) and (not outs or max(ins) > max(outs)))
                        strict = float(np.mean(s_))
                    es.append({'stage': lab(k), 'feature_set': fs, 'scope': scope, 'hyperparameter': G.AXIS_NAME[e['axis']], 'side': e['side'],
                               'end_value_of_the_grid': e['value'], 'share_of_units_with_the_pick_there': e['share'],
                               'share_of_units_where_it_is_strictly_best_in_cv': strict,
                               'above_10_percent': int(e['share'] > G.POPULAR), 'counts_for_the_rule': int(scope == 'both encoders' and e['hit']),
                               'bound_of_the_hyperparameter': int(e['bound_of_the_hyperparameter']), 'end_of_the_ladder': int(e['end_of_the_ladder']),
                               'n_units': len(g)})
                for ax in G.AXES:
                    vals = {}
                    for p_ in picks:
                        v = G.val_str(ax, G.net_tuple(p_[ax]) if ax == 'net' else p_[ax])
                        vals[v] = vals.get(v, 0) + 1
                    in_grid = [G.val_str(ax, v) for v in G.values(ax, *lists[ax])]
                    for v in sorted(set(vals) | set(in_grid), key=lambda v: (G.pos_of(ax, v), len(str(v)))):
                        ps.append({'stage': lab(k), 'feature_set': fs, 'scope': scope, 'hyperparameter': G.AXIS_NAME[ax], 'value': v,
                                   'share_of_units_with_the_pick_there': vals.get(v, 0) / len(g), 'in_the_grid_of_this_stage': int(v in in_grid),
                                   'n_units': len(g)})
                    if k != 'cmp':
                        d = pd.DataFrame([prof(x) for x in g[f's{k}_{fs}_prof_{ax}']])
                        for v in d.columns:
                            pr.append({'stage': lab(k), 'feature_set': fs, 'scope': scope, 'hyperparameter': G.AXIS_NAME[ax], 'value': v,
                                       'mean_over_units_of_the_best_cv_acc_at_this_value': float(d[v].mean()), 'n_units': int(d[v].notna().sum())})
                if scope == 'both encoders' and str(kk + 1) in grids['stages'] and grids['stages'][str(kk + 1)].get(fs) is not None \
                        and (k == 'cmp' or k >= 1):
                    rule_ok[f'{lab(k)} {fs}'] = bool(G.next_lists(sh) == grids['stages'][str(kk + 1)][fs])
    es, ps, pr = pd.DataFrame(es), pd.DataFrame(ps), pd.DataFrame(pr)
    es.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)
    ps.to_csv(os.path.join(a.out, 'pick_shares.csv'), index=False)
    pr.to_csv(os.path.join(a.out, 'profile.csv'), index=False)
    assert a.partial or all(rule_ok.values()), f'stage_grids.json is not what the rule gives: {rule_ok}'

    # ---------------------------------------------------------------- picks of the best classical model
    pk = []
    for k in labels:
        col = arms(k)['best_classical'] + '_pick'
        for scope, g in scopes:
            for name, n in g[col].value_counts().items():
                pk.append({'stage': lab(k), 'scope': scope, 'candidate': name, 'n_units_picked': int(n), 'n_units': len(g)})
            pk.append({'stage': lab(k), 'scope': scope, 'candidate': 'perceptron pick is the full embedding (within the perceptron)',
                       'n_units_picked': int((g[arms(k)['mlp'] + '_pick'] == 'full').sum()), 'n_units': len(g)})
    pk = pd.DataFrame(pk)
    pk.to_csv(os.path.join(a.out, 'best_classical_picks.csv'), index=False)

    def n_mlp_best(k, scope='both encoders'):
        x = pk[(pk.stage == lab(k)) & (pk.scope == scope) & pk.candidate.str.contains(':mlp_')]
        return int(x.n_units_picked.sum())

    # ---------------------------------------------------------------- reproduction of stage 0 and run-to-run noise
    rep = []

    def add_rep(name, scope, this, stored, note, absdiff=None):
        d = np.asarray(this, float) - np.asarray(stored, float) if absdiff is None else None
        ad = np.abs(d) if absdiff is None else np.asarray(absdiff, float)
        rep.append({'quantity': name, 'scope': scope, 'n': int(len(ad)), 'n_equal_1e-12': int((ad < 1e-12).sum()),
                    'max_abs_diff': float(ad.max()), 'mean_abs_diff': float(ad.mean()),
                    'mean_signed_diff_this_run_minus_stored': float(d.mean()) if d is not None else np.nan,
                    'n_this_run_higher': int((d > 1e-12).sum()) if d is not None else -1,
                    'n_this_run_lower': int((d < -1e-12).sum()) if d is not None else -1, 'note': note})
    add_rep('row counts (train, test) equal to the stored unit', 'units, both encoders', None, None, 'difference = 1 if a row count differs',
            1.0 - df.s0_repro_same_rows)
    add_rep('class share, training rows', 'units, both encoders', None, None, 'rebuilt engineered label against the comparators run',
            df.s0_repro_absdiff_pos_frac_train)
    add_rep('class share, test rows', 'units, both encoders', None, None, 'rebuilt engineered label against the comparators run',
            df.s0_repro_absdiff_pos_frac_test)
    add_rep('test accuracy, quantum SVM refitted at the stored pick', 'units, both encoders', None, None, 'against the stored second widening',
            df.s0_repro_absdiff_q_svm_acc)
    for scope, g in scopes:
        for arm, what in [('pca_mlp', 'perceptron on the reduced features'), ('full_mlp', 'perceptron on the full embedding'),
                          ('mlp', 'perceptron (feature set with the higher CV accuracy)'), ('best_classical', 'best classical model of the enlarged set')]:
            add_rep(f'test accuracy, {what}, stage 0 of this run', f'units, {scope}', g[arms(0)[arm] + '_acc'], g[arms('cmp')[arm] + '_acc'],
                    'same grid as the comparators run, fitted again')
            add_rep(f'CV accuracy, {what}, stage 0 of this run', f'units, {scope}', g[arms(0)[arm] + '_cv_acc'], g[arms('cmp')[arm] + '_cv_acc'],
                    'same grid as the comparators run, fitted again')
        for fs in G.FS:
            add_rep(f'pick of the perceptron on the {FS_NAME[fs]} differs from the stored pick', f'units, {scope}', None, None,
                    'difference = 1 if the selected point differs', 1.0 - g[f's0_{fs}_s0_same_pick_as_stored'])
            same = g[g[f's0_{fs}_s0_same_host_as_stored'] == 1]
            if len(same):
                add_rep(f'test accuracy, perceptron on the {FS_NAME[fs]}, stage 0, units fitted on the node of the comparators run', f'units, {scope}',
                        same[arms(0)[fs + '_mlp'] + '_acc'], same[arms('cmp')[fs + '_mlp'] + '_acc'], 'same node in both runs')
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for arm, what in [('pca_mlp', 'perceptron on the reduced features'), ('mlp', 'perceptron'), ('best_classical', 'best classical model')]:
                add_rep(f'test accuracy, {what}, stage 0 of this run', f'seed means (mean over the five q), {m}, {ss}',
                        seed_mean(g, arms(0)[arm] + '_acc'), seed_mean(g, arms('cmp')[arm] + '_acc'),
                        'the level of the statistic: mean_signed_diff is the change of the encoder mean between the two runs')
    for fs in G.FS:
        n_re = sum(int(df[f's{k}_{fs}_n_recomputed_points'].sum()) for k in stages)
        mx = max(float(df[f's{k}_{fs}_recomputed_max_abs_diff'].max()) for k in stages)
        rep.append({'quantity': f'fold accuracy of points fitted again at a later stage, {FS_NAME[fs]}', 'scope': 'grid points, all stages', 'n': n_re,
                    'n_equal_1e-12': -1, 'max_abs_diff': mx, 'mean_abs_diff': np.nan, 'mean_signed_diff_this_run_minus_stored': np.nan,
                    'n_this_run_higher': -1, 'n_this_run_lower': -1, 'note': 'same stored features, possibly another node; the first value is kept'})
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(a.out, 'reproduction.csv'), index=False)

    def rp(q, scope):
        return rep[(rep.quantity == q) & (rep.scope == scope)].iloc[0]

    # ---------------------------------------------------------------- outcome
    orig = {m: float(cd['verdict']['q_svm']['lead_ratios'][m]['lead_original_run']) for m in MODELS}
    lead = {m: {lab(k): {'lead_over_best_classical': float(c_(k, 's0-19', m, 'best_classical').delta_mean),
                         'p_adjusted': float(c_(k, 's0-19', m, 'best_classical').p_adjusted),
                         'seeds_ahead': int(c_(k, 's0-19', m, 'best_classical').wins),
                         'lead_over_the_perceptron': float(c_(k, 's0-19', m, 'mlp').delta_mean),
                         'ratio_to_the_original_lead': float(c_(k, 's0-19', m, 'best_classical').delta_mean) / orig[m]} for k in labels} for m in MODELS}
    cells, cells_strict = {}, {}
    for ss in ['s0-9', 's10-19']:
        for m in MODELS:
            x, y = c_(K, ss, m, 'best_classical'), c_(K, ss, m, 'mlp')
            cells[f'{m} {ss}'] = {'reading': x.reading, 'lead': float(x.delta_mean), 'p_adjusted': float(x.p_adjusted),
                                  'seeds_ahead': int(x.wins), 'seeds_tied': int(x.ties), 'seeds_behind': int(x.losses)}
            cells_strict[f'{m} {ss}'] = {'reading': y.reading, 'lead': float(y.delta_mean), 'p_adjusted': float(y.p_adjusted),
                                         'seeds_ahead': int(y.wins), 'seeds_tied': int(y.ties), 'seeds_behind': int(y.losses)}
    ratios = {m: lead[m][lab(K)]['ratio_to_the_original_lead'] for m in MODELS}

    def outcome(cs):
        if not all(v['reading'] == 'ahead' for v in cs.values()):
            return 'LEAD LOST'
        return 'LEAD SURVIVES' if min(ratios.values()) >= RATIO_MIN else 'LEAD NARROWS BELOW THE FLOOR'
    both = {kx: cells[kx] if cells[kx]['reading'] != 'ahead' else cells_strict[kx] for kx in cells}
    # the same rule read at every stage (the outcome of the folder is the one at the widest stage; the others are rows of a table)
    by_stage = {}
    for k in labels:
        cs = {f'{m} {ss}': c_(k, ss, m, 'best_classical') for ss in ['s0-9', 's10-19'] for m in MODELS}
        rk = {m: lead[m][lab(k)]['ratio_to_the_original_lead'] for m in MODELS}
        ok_ = all(x.reading == 'ahead' for x in cs.values())
        by_stage[lab(k)] = {'outcome': 'LEAD LOST' if not ok_ else 'LEAD SURVIVES' if min(rk.values()) >= RATIO_MIN else 'LEAD NARROWS BELOW THE FLOOR',
                            'lead_20_seeds': {m: lead[m][lab(k)]['lead_over_best_classical'] for m in MODELS}, 'ratio_to_the_original_lead': rk,
                            'cells_not_ahead': [f"{kx}: {x.reading} (lead {x.delta_mean:+.4f}, adjusted p {x.p_adjusted:.4f}, {int(x.wins)} of {int(x.n_seeds)} seeds ahead)"
                                                for kx, x in cs.items() if x.reading != 'ahead'],
                            'perceptron_test_acc_20_seeds': {m: float(sm[(sm.seedset == 's0-19') & (sm.model == m) & (sm.stage == lab(k)) & (sm.arm == 'mlp')].test_acc_mean.iloc[0]) for m in MODELS},
                            'perceptron_cv_acc_20_seeds': {m: float(sm[(sm.seedset == 's0-19') & (sm.model == m) & (sm.stage == lab(k)) & (sm.arm == 'mlp')].cv_acc_mean.iloc[0]) for m in MODELS},
                            'perceptron_is_the_best_classical_pick_units': n_mlp_best(k)}
    # criterion line: the 10 percent rule at the last stage of each feature set
    crit = {}
    for fs in G.FS:
        kl = last_active[fs]
        e = es[(es.stage == lab(kl)) & (es.feature_set == fs) & (es.scope == 'both encoders')]
        hit = e[e.counts_for_the_rule == 1]
        status = grids.get('log', {}).get(str(kl), {}).get(fs, {}).get('status', 'rule not applied yet at this stage')
        if fs == 'pca' and not all_planned and str(K) in grids.get('log', {}):
            status = grids['log'][str(K)][fs]['status'] + f'; stage {K + 1}, which the rule asks for, is not complete'
        crit[fs] = {'last_stage': int(kl), 'rule_met': bool(len(hit) == 0),
                    'ends_above_10_percent': [f"{r.hyperparameter}: {r.side} end {r.end_value_of_the_grid}, share {r.share_of_units_with_the_pick_there:.3f}"
                                              for _, r in hit.iterrows()],
                    'how_it_stopped': status,
                    'share_of_units_where_it_is_the_perceptron_pick': float((df[f's{K}_mlp_pick'] == fs).mean()),
                    'mean_cv_acc_below_the_other_feature_set': float((df[f's{K}_{"full" if fs == "pca" else "pca"}_cv_acc'] - df[f's{K}_{fs}_cv_acc']).mean())}
    trend = {}
    if K >= 1:
        for m in MODELS:
            x = gr[(gr.arm == 'mlp') & (gr.later == lab(K)) & (gr.earlier == lab(K - 1)) & (gr.seedset == 's0-19') & (gr.model == m)].iloc[0]
            trend[m] = {'test_acc_gain_last_stage': float(x.delta_mean), 'p_unadjusted': float(x.p_two_sided), 'cv_acc_gain_last_stage': float(x.cv_acc_gain_mean),
                        'rising': bool(x.delta_mean > 0 and x.p_two_sided < ALPHA)}
    # a stage that the rule asked for and that is not complete on all units: descriptive only, no rule
    unfinished = None
    kp = K + 1
    if str(kp) in grids['stages'] and not all_planned:
        p = raw[raw.stage == kp]
        cols = ['pca_cv_acc', 'pca_acc', 'pca_net', 'pca_alpha', 'pca_lr', 'pca_pat']
        g_ = df.merge(p[KEYS + cols].rename(columns={c: 'u_' + c for c in cols}), on=KEYS, how='inner') if len(p) else df.iloc[:0]
        per = {}
        for scope, g in [('both encoders', g_)] + [(m, g_[g_.model == m] if len(g_) else g_) for m in MODELS]:
            if len(g) == 0:
                per[scope] = {'n_units': 0}
                continue
            u = (g.u_pca_acc - g[f's{K}_pca_acc']).to_numpy()
            sh = G.shares_of([{ax: r['u_pca_' + ax] for ax in G.AXES} for _, r in g.iterrows()])
            per[scope] = {'n_units': int(len(g)),
                          'perceptron_reduced_test_acc_this_stage': float(g.u_pca_acc.mean()),
                          'perceptron_reduced_test_acc_previous_stage_same_units': float(g[f's{K}_pca_acc'].mean()),
                          'test_acc_gain_mean': float(u.mean()), 'cv_acc_gain_mean': float((g.u_pca_cv_acc - g[f's{K}_pca_cv_acc']).mean()),
                          'units_higher': int((u > 1e-12).sum()), 'units_equal': int((np.abs(u) <= 1e-12).sum()), 'units_lower': int((u < -1e-12).sum()),
                          'quantum_svm_minus_perceptron_this_stage': float((g.q_svm_acc - g.u_pca_acc).mean()),
                          'quantum_svm_minus_perceptron_previous_stage_same_units': float((g.q_svm_acc - g[f's{K}_pca_acc']).mean()),
                          'ends_of_its_grid': [{'hyperparameter': G.AXIS_NAME[e['axis']], 'side': e['side'], 'value': e['value'], 'share': e['share']}
                                               for e in G.edges(grids['stages'][str(kp)]['pca'], sh)]}
        unfinished = {'stage': kp, 'units_finished': int(len(g_)), 'units_expected': expected, 'grid_reduced_features': G.describe(grids['stages'][str(kp)].get('pca')),
                      'note': (closed or {}).get('note', ''), 'descriptive_summary_of_the_finished_units': per}
    decision = {
        'post_hoc': True, 'complete': complete, 'units': int(len(df)), 'units_expected': expected, 'stages_complete': stages,
        'stages_planned_so_far': planned, 'widest_stage': int(K), 'all_planned_stages_complete': all_planned,
        'stage_required_by_the_rule_and_not_complete': unfinished,
        'rule': 'section 6 of RUNBOOK.md: ahead = mean D above 0 and adjusted p (12 x p) below 0.05 against the best classical model of the enlarged '
                'set with the perceptron of the widest stage; both encoders; seeds 0 to 9 and 10 to 19; lead ratio at least 0.5',
        'outcome': outcome(cells) if complete else 'not available (run not complete)',
        'outcome_if_also_required_against_the_perceptron_alone': outcome(both) if complete else 'not available (run not complete)',
        'cells_against_the_best_classical_model': cells, 'cells_against_the_perceptron_alone': cells_strict,
        'the_rule_read_at_every_stage': by_stage, 'tie_tolerance_of_the_seed_counts': TIE_TOL,
        'lead_20_seeds': lead, 'lead_original_run': orig, 'lead_ratio_floor': RATIO_MIN,
        'criterion_10_percent_rule_at_the_last_stage': crit,
        'criterion_met_for_both_feature_sets': bool(all(v['rule_met'] for v in crit.values())),
        'trend_of_the_perceptron_at_the_last_stage': trend,
        'trend': ('not available' if K < 1 else 'still rising' if any(v['rising'] for v in trend.values()) else 'flat'),
        'perceptron_is_the_best_classical_pick_units_of_200': {lab(k): n_mlp_best(k) for k in labels},
        'noise_stage0_against_the_comparators_run': {
            'reduced_features_units_max_abs_diff_test_acc': float(rp('test accuracy, perceptron on the reduced features, stage 0 of this run', 'units, both encoders').max_abs_diff),
            'reduced_features_units_mean_abs_diff_test_acc': float(rp('test accuracy, perceptron on the reduced features, stage 0 of this run', 'units, both encoders').mean_abs_diff),
            'reduced_features_units_equal': int(rp('test accuracy, perceptron on the reduced features, stage 0 of this run', 'units, both encoders')['n_equal_1e-12']),
            'full_embedding_units_max_abs_diff_test_acc': float(rp('test accuracy, perceptron on the full embedding, stage 0 of this run', 'units, both encoders').max_abs_diff),
            'full_embedding_units_equal': int(rp('test accuracy, perceptron on the full embedding, stage 0 of this run', 'units, both encoders')['n_equal_1e-12']),
            'change_of_the_encoder_mean_of_the_best_classical_model': {
                f'{m} {ss}': float(rp('test accuracy, best classical model, stage 0 of this run', f'seed means (mean over the five q), {m}, {ss}').mean_signed_diff_this_run_minus_stored)
                for m in MODELS for ss in SEEDSETS},
            'change_of_the_encoder_mean_of_the_perceptron': {
                f'{m} {ss}': float(rp('test accuracy, perceptron, stage 0 of this run', f'seed means (mean over the five q), {m}, {ss}').mean_signed_diff_this_run_minus_stored)
                for m in MODELS for ss in SEEDSETS}},
        'stage_grids': {str(k): {fs: G.describe(grids['stages'][str(k)].get(fs)) for fs in G.FS} for k in planned},
        'rule_reproduces_stage_grids': rule_ok,
        'fits': {fs: {'cv_fits_at_the_epoch_limit': int(sum(df[f's{k}_{fs}_cv_fits_at_limit'].sum() for k in stages)),
                      'cv_fits_failed': int(sum(df[f's{k}_{fs}_n_cv_fits_failed'].sum() for k in stages)),
                      'refits_at_the_epoch_limit': int(sum(df[f's{k}_{fs}_refit_at_limit'].sum() for k in stages)),
                      'largest_number_of_epochs_of_a_cv_fit': int(max(df[f's{k}_{fs}_max_cv_epochs'].max() for k in stages)),
                      'points_in_the_selection_at_the_widest_stage': int(df[f's{K}_{fs}_n_pool'].max())} for fs in G.FS},
        'code_versions': int(pd.concat([df[f's{k}_code_md5'] for k in stages]).nunique()),
        'hosts': int(pd.concat([df[f's{k}_host'] for k in stages]).nunique()),
        'stage_hours_on_16_cpus': {str(k): float(df[f's{k}_sec_stage'].sum() / 3600.0) for k in stages},
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    show = {k: v for k, v in decision.items() if k not in ('stage_grids', 'lead_20_seeds', 'cells_against_the_perceptron_alone', 'the_rule_read_at_every_stage')}
    print(json.dumps(show, indent=1))
    print('wrote per_seed.csv stage_means.csv contrasts.csv gains.csv edge_shares.csv pick_shares.csv profile.csv best_classical_picks.csv '
          'reproduction.csv decision.json')


if __name__ == '__main__':
    main()
