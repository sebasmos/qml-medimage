#!/usr/bin/env python
"""
wg2_aggregate.py -- results/2026-11_favourable_regime_widegrid2, part B: statistics, rule and outcome of
RUNBOOK.md for the extended C grid of the feature map bsp_r2.

  python wg2_aggregate.py [--parts parts] [--out .]

parts/*.csv (per-seed aggregates of wg2_run.py) + tracked aggregates, read only, of
../2026-11_favourable_regime (per_seed.csv, map_level.csv) and ../2026-11_favourable_regime_widegrid
(per_seed.csv, map_level.csv) -> per_seed.csv, edge_shares.csv, continuity.csv, map_level.csv,
stage_table.csv, cv_by_C.csv, cv_gamma_by_C.csv, plateau.csv, lead_subsets.csv, decision.json.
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
ORIG = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime')
WG = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime_widegrid')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))
wgs = _load('wg2_stored', os.path.join(HERE, 'wg2_stored.py'))

MODELS = ['medsiglip-448-v2', 'rad-dino']
HEADLINE = 'bsp_r2'
WG_RERUN = ['bsp_r3', 'zz_r2_b0.5', 'zz_r1_b0.5', 'proj_bsp']     # other maps of the widegrid run (stage 4 p values)
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
COMPARATORS = ['rbf_tuned', 'lin_tuned', 'bestpooled']
COMP_PREFIX = {'rbf_tuned': 'rbf', 'lin_tuned': 'lin', 'bestpooled': 'bestpooled'}
METRICS = ['acc', 'bacc', 'f1', 'auc']
CLASSIFIERS = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
K_BASE, STAGES_NEW = 4, [5, 6]
STAGES = list(range(7))
FIXED_ARMS = ['lin', 'pca_logreg', 'full_rbf', 'full_logreg']      # computed at stages 0 to 4 only
ALPHA, EDGE_MAX, CAP_MAX, RATIO_MIN = 0.05, 0.10, 0.05, 0.5
PLATEAU_CV_RANGE, PLATEAU_LEAD_TOL, PLATEAU_MIN_UNITS = 0.001, 0.01, 20
EDGE_COLS = lambda k: [f'k{k}_rbf_C_lo', f'k{k}_rbf_C_hi', f'k{k}_rbf_gamma_lo', f'k{k}_rbf_gamma_hi']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.parts, '*_s*.csv')))
    if not files:
        raise SystemExit(f'no parts in {a.parts}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values(['model', 'variant', 'q', 'seed']).reset_index(drop=True)
    keys = ['model', 'variant', 'q', 'seed']
    assert set(df.variant) == {HEADLINE}

    # arms that were not widened: stages 5 and 6 use their stage 4 pick
    for k in STAGES_NEW:
        for arm in FIXED_ARMS:
            for c in [c for c in df.columns if c.startswith(f'k{K_BASE}_{arm}_')]:
                df[c.replace(f'k{K_BASE}_', f'k{k}_', 1)] = df[c]

    # ---------------------------------------------------------------- stored aggregates of the original run
    o = pd.read_csv(os.path.join(ORIG, 'per_seed.csv'))
    o = o[o.label == 'huang']
    keep = keys + ['pos_frac_train', 'pos_frac_test', 'q_tuned_acc', 'bestpooled_acc']
    for fs in ['pca', 'full']:
        for c in ['rf', 'hgb', 'mlp']:
            keep += [f'{fs}_{c}_cv_acc'] + [f'{fs}_{c}_{m}' for m in METRICS]
    o = o[keep].rename(columns={c: 'stored_' + c for c in keep if c not in keys})
    n0 = len(df)
    df = df.merge(o, on=keys, how='left', validate='one_to_one')
    assert len(df) == n0 and df.stored_q_tuned_acc.notna().all(), 'a unit has no stored counterpart'

    present = set(map(tuple, df[keys].values.tolist()))
    missing = [f'{m}/{HEADLINE}/q{q}/s{s}' for m in MODELS for q in QS for s in range(20) if (m, HEADLINE, q, s) not in present]
    expected = len(MODELS) * len(QS) * 20
    ok = df[df.degenerate == 0].copy()

    # ---------------------------------------------------------------- best classical per stage (as wg_aggregate.py)
    def cand_cols(k, fs, c):
        if c == 'logreg':
            return f'k{k}_{fs}_logreg'
        if c == 'svm_rbf':
            return f'k{k}_rbf' if fs == 'pca' else f'k{k}_full_rbf'
        return f'stored_{fs}_{c}'
    cands = [(fs, c) for fs in ['pca', 'full'] for c in CLASSIFIERS]
    for k in STAGES:
        cv = np.column_stack([ok[cand_cols(k, fs, c) + '_cv_acc'].to_numpy() for fs, c in cands])
        pick = np.argmax(cv, axis=1)
        ok[f'k{k}_bestpooled_pick'] = [f'{cands[i][0]}:{cands[i][1]}' for i in pick]
        for m in METRICS:
            vals = np.column_stack([ok[cand_cols(k, fs, c) + '_' + m].to_numpy() for fs, c in cands])
            ok[f'k{k}_bestpooled_{m}'] = vals[np.arange(len(ok)), pick]
    ok.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)

    # ---------------------------------------------------------------- continuity with the widegrid run (stages 0 to 4)
    w = pd.read_csv(os.path.join(WG, 'per_seed.csv'))
    w = w[w.variant == HEADLINE]
    m_ = ok.merge(w, on=keys, how='left', suffixes=('', '_wg'), validate='one_to_one')
    cont = []
    quantities = ['pos_frac_train', 'pos_frac_test']
    for k in range(K_BASE + 1):
        for arm in ['q', 'rbf', 'lin', 'pca_logreg', 'full_rbf', 'full_logreg', 'bestpooled']:
            quantities += [f'k{k}_{arm}_{x}' for x in (['acc'] if arm == 'bestpooled' else ['C', 'cv_acc', 'acc'])]
    for qn in quantities:
        d = (m_[qn] - m_[qn + '_wg']).abs()
        cont.append({'quantity': qn, 'n_units': int(len(m_)), 'n_equal_1e-12': int((d < 1e-12).sum()),
                     'max_abs_diff': float(d.max()), 'mean_abs_diff': float(d.mean())})
    cont = pd.DataFrame(cont)
    cont.to_csv(os.path.join(a.out, 'continuity.csv'), index=False)

    # ---------------------------------------------------------------- edge and cap shares per stage
    edge = []
    for k in STAGES:
        for m in ['both encoders'] + MODELS:
            g = ok if m == 'both encoders' else ok[ok.model == m]
            for arm in ['q', 'rbf']:
                lo, hi = g[f'k{k}_{arm}_C_lo'], g[f'k{k}_{arm}_C_hi']
                r = {'stage': k, 'model': m, 'arm': arm, 'n_units': int(len(g)), 'C_min': None, 'C_max': None,
                     'share_C_lower_edge': float(lo.mean()), 'share_C_upper_edge': float(hi.mean()),
                     'share_gamma_lower_edge': np.nan, 'share_gamma_upper_edge': np.nan}
                anyedge = (lo + hi) > 0
                if arm == 'rbf':
                    glo, ghi = g[f'k{k}_rbf_gamma_lo'], g[f'k{k}_rbf_gamma_hi']
                    r['share_gamma_lower_edge'], r['share_gamma_upper_edge'] = float(glo.mean()), float(ghi.mean())
                    anyedge = anyedge | ((glo + ghi) > 0)
                r['share_any_edge'] = float(anyedge.mean())
                r['share_pick_fit_capped'] = float(g[f'k{k}_{arm}_pick_capped'].mean())
                r['share_edge_or_capped'] = float((anyedge | (g[f'k{k}_{arm}_pick_capped'] > 0)).mean())
                r['C_min'] = 10.0 ** (-2 - min(k, K_BASE))
                r['C_max'] = 10.0 ** (2 + k) if k <= K_BASE else {5: 1e8, 6: 1e10}[k]
                edge.append(r)
    edge = pd.DataFrame(edge)
    edge.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)

    def e_(k, arm, col, m='both encoders'):
        return float(edge[(edge.stage == k) & (edge.arm == arm) & (edge.model == m)][col].iloc[0])
    met = [k for k in STAGES_NEW if e_(k, 'rbf', 'share_any_edge') <= EDGE_MAX and e_(k, 'rbf', 'share_pick_fit_capped') <= CAP_MAX]
    k_star = met[0] if met else STAGES_NEW[-1]
    criterion_met = bool(met)

    # ---------------------------------------------------------------- map level, every stage; Holm inside the family of 12
    om = pd.read_csv(os.path.join(ORIG, 'map_level.csv'))
    om = om[(om.label == 'huang') & (om.quantum_arm == 'q_tuned') & (om.metric == 'acc')]
    wm = pd.read_csv(os.path.join(WG, 'map_level.csv'))
    wm = wm[(wm.stage == K_BASE) & (wm.metric == 'acc') & wm.variant.isin(WG_RERUN)]
    rows = []
    for k in STAGES:
        for ss, seeds in SEEDSETS.items():
            sub = ok[ok.seed.isin(list(seeds))]
            for m, g in sub.groupby('model'):
                for cname in COMPARATORS:
                    for met_ in (['acc'] if ss == 's0-19' else METRICS):
                        ca, cb = f'k{k}_q_{met_}', f'k{k}_{COMP_PREFIX[cname]}_{met_}'
                        ps = g.groupby('seed').agg(a=(ca, 'mean'), b=(cb, 'mean'))
                        r = wga.paired(ps.a.to_numpy(), ps.b.to_numpy())
                        row = {'stage': k, 'seedset': ss, 'model': m, 'variant': HEADLINE, 'comparator': cname, 'metric': met_, **r,
                               'p_holm': np.nan, 'holm_family_size': 0, 'orig_delta_mean': np.nan, 'orig_p_holm': np.nan,
                               'widegrid_stage4_delta_mean': np.nan}
                        if met_ == 'acc':
                            sel = lambda t: t[(t.seedset == ss) & (t.model == m) & (t.comparator == cname)]
                            o7 = sel(om)
                            o7 = o7[~o7.variant.isin([HEADLINE] + WG_RERUN)]
                            w4 = sel(wm)
                            allp = np.concatenate([[r['p_two_sided']], w4.p_two_sided.to_numpy(), o7.p_two_sided.to_numpy()])
                            row['p_holm'] = float(wga.holm(allp)[0])
                            row['holm_family_size'] = int(len(allp))
                            oh = sel(om)
                            oh = oh[oh.variant == HEADLINE].iloc[0]
                            row['orig_delta_mean'], row['orig_p_holm'] = float(oh.delta_mean), float(oh.p_holm)
                            wh = pd.read_csv(os.path.join(WG, 'map_level.csv'))
                            wh = wh[(wh.stage == K_BASE) & (wh.metric == 'acc') & (wh.variant == HEADLINE) & (wh.seedset == ss) &
                                    (wh.model == m) & (wh.comparator == cname)].iloc[0]
                            row['widegrid_stage4_delta_mean'] = float(wh.delta_mean)
                        rows.append(row)
    maps = pd.DataFrame(rows)
    maps['favourable'] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps['unfavourable'] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    maps['lead_ratio_to_original'] = maps.delta_mean / maps.orig_delta_mean
    maps.to_csv(os.path.join(a.out, 'map_level.csv'), index=False)

    def row_(k, ss, m, c):
        return maps[(maps.stage == k) & (maps.seedset == ss) & (maps.model == m) & (maps.comparator == c) & (maps.metric == 'acc')].iloc[0]

    # ---------------------------------------------------------------- stage table (20 seeds, test accuracy)
    st = []
    for k in STAGES:
        for m in MODELS:
            g = ok[ok.model == m]
            r = {'stage': k, 'model': m, 'variant': HEADLINE, 'n_units': int(len(g)), 'C_max_q_and_rbf': e_(k, 'rbf', 'C_max')}
            for arm in ['q', 'rbf', 'lin', 'bestpooled']:
                r[f'{arm}_acc'] = float(g.groupby('seed')[f'k{k}_{arm}_acc'].mean().mean())
            r['q_cv_acc'] = float(g[f'k{k}_q_cv_acc'].mean())
            r['rbf_cv_acc'] = float(g[f'k{k}_rbf_cv_acc'].mean())
            for cname in COMPARATORS:
                x = row_(k, 's0-19', m, cname)
                r[f'lead_over_{cname}'], r[f'p_holm_{cname}'], r[f'wins_{cname}'] = x.delta_mean, x.p_holm, int(x.wins)
            for col in ['share_any_edge', 'share_C_upper_edge', 'share_C_lower_edge', 'share_gamma_lower_edge', 'share_gamma_upper_edge',
                        'share_pick_fit_capped']:
                r[f'rbf_{col}_both_encoders'] = e_(k, 'rbf', col)
                r[f'rbf_{col}_this_encoder'] = e_(k, 'rbf', col, m)
            r['q_share_any_edge_both_encoders'] = e_(k, 'q', 'share_any_edge')
            r['q_share_pick_fit_capped_both_encoders'] = e_(k, 'q', 'share_pick_fit_capped')
            st.append(r)
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(a.out, 'stage_table.csv'), index=False)

    # ---------------------------------------------------------------- CV accuracy by C, plateau, subsets
    long = wgs.by_C_tables(ok, k=k_star)
    Cs = sorted(long[long.arm == 'rbf'].C.unique())
    cvC = wgs.cv_by_C(long, {'rbf': 5 * 12, 'q': 5})
    cvC.to_csv(os.path.join(a.out, 'cv_by_C.csv'), index=False)
    # bandwidth of the best CV accuracy at each C, relative to the training-row scale s (added 14 Nov 2026, descriptive)
    gb = []
    for _, r in ok.iterrows():
        s_ = float(r.rbf_gamma_scale)
        val = {'scale': s_, '0.01': 0.01, '0.1': 0.1, '1': 1.0}
        val.update({f's*4^{j}': s_ * 4.0 ** j for j in range(-K_BASE, K_BASE + 1) if j != 0})
        allv = sorted(val.values())
        for item in str(r.rbf_cv_gamma_by_C).split(';'):
            C, g = item.split('=', 1)
            gb.append({'model': r.model, 'C': float(C), 'ratio': val[g] / s_, 'smallest': int(val[g] <= allv[0]), 'largest': int(val[g] >= allv[-1])})
    gb = pd.DataFrame(gb)
    gtab = []
    for m in ['both encoders'] + MODELS:
        g = gb if m == 'both encoders' else gb[gb.model == m]
        for C, h in g.groupby('C'):
            gtab.append({'model': m, 'C': C, 'n_units': int(len(h)), 'median_best_gamma_over_scale': float(h.ratio.median()),
                         'share_units_best_gamma_above_scale': float((h.ratio > 1.0 + 1e-9).mean()),
                         'share_units_best_gamma_below_scale': float((h.ratio < 1.0 - 1e-9).mean()),
                         'share_units_best_gamma_smallest_of_grid': float(h.smallest.mean()),
                         'share_units_best_gamma_largest_of_grid': float(h.largest.mean())})
    pd.DataFrame(gtab).to_csv(os.path.join(a.out, 'cv_gamma_by_C.csv'), index=False)
    pl = wgs.plateau(long, Cs[-3:], [c for c in Cs if c >= 100.0], k=k_star)
    pl.to_csv(os.path.join(a.out, 'plateau.csv'), index=False)
    sub = pd.concat([wgs.subsets(ok, k, {'rbf_tuned': 'rbf', 'bestpooled': 'bestpooled'}, EDGE_COLS(k), f'k{k}_rbf_pick_capped')
                     for k in [K_BASE] + STAGES_NEW], ignore_index=True)
    sub.to_csv(os.path.join(a.out, 'lead_subsets.csv'), index=False)

    # ---------------------------------------------------------------- outcome
    def holds(k, ss):
        return bool(all(row_(k, ss, m, c).favourable == 1 for m in MODELS for c in COMPARATORS))
    ratios = {f'{m}|{c}': {'lead_this_run': float(row_(k_star, 's0-19', m, c).delta_mean),
                           'lead_widegrid_stage4': float(row_(k_star, 's0-19', m, c).widegrid_stage4_delta_mean),
                           'lead_original': float(row_(k_star, 's0-19', m, c).orig_delta_mean),
                           'ratio_to_original': float(row_(k_star, 's0-19', m, c).lead_ratio_to_original)}
              for m in MODELS for c in ['rbf_tuned', 'bestpooled']}
    rmin = min(x['ratio_to_original'] for x in ratios.values())
    p1 = {m: float(pl[pl.model == m].range_mean_cv_acc_top_three_C.iloc[0]) for m in MODELS}
    p2 = {}
    for m in MODELS:
        x = sub[(sub.stage == k_star) & (sub.model == m) & (sub.comparator == 'rbf_tuned') & (sub.subset == 'interior and not capped')].iloc[0]
        p2[m] = {'n_units': int(x.n_units), 'lead_interior_uncapped': None if x.n_units == 0 else float(x.lead_mean_over_units),
                 'lead_minus_lead_all_units': None if x.n_units == 0 else float(x.lead_minus_lead_all_units)}
    p1_ok = bool(all(v < PLATEAU_CV_RANGE for v in p1.values()))
    p2_ok = bool(all(v['n_units'] >= PLATEAU_MIN_UNITS and abs(v['lead_minus_lead_all_units']) <= PLATEAU_LEAD_TOL for v in p2.values()))
    complete = not missing
    outcome = 'not available (units missing)'
    if complete:
        if not holds(k_star, 's0-9'):
            lead = 'LEAD DISAPPEARS'
        elif holds(k_star, 's10-19') and rmin >= RATIO_MIN:
            lead = 'LEAD SURVIVES'
        else:
            lead = 'LEAD SHRINKS'
        if criterion_met:
            grid = f'edge criterion met at stage {k_star}'
        elif p1_ok and p2_ok:
            grid = 'edge criterion not met at the widest grid; plateau conditions met'
        else:
            grid = 'edge criterion not met at the widest grid; plateau conditions not met'
        outcome = f'{lead} ({grid})'
    decision = {
        'post_hoc': True, 'complete': complete, 'units_present': int(len(df)), 'units_expected': expected,
        'n_missing_units': len(missing), 'missing_units': missing[:50], 'n_degenerate_units': int(df.degenerate.sum()),
        'cap_q': int(df.cap_q.max()), 'cap_rbf': int(df.cap_rbf.max()),
        'criterion': f'share of rbf_tuned picks with C or gamma at an edge <= {EDGE_MAX} and share of units whose scored RBF fit '
                     f'stopped at the iteration cap <= {CAP_MAX}, {HEADLINE}, both encoders pooled',
        'rbf_edge_share_by_stage': {str(k): e_(k, 'rbf', 'share_any_edge') for k in STAGES},
        'rbf_upper_C_edge_share_by_stage': {str(k): e_(k, 'rbf', 'share_C_upper_edge') for k in STAGES},
        'rbf_scored_fit_capped_share_by_stage': {str(k): e_(k, 'rbf', 'share_pick_fit_capped') for k in STAGES},
        'q_edge_share_by_stage': {str(k): e_(k, 'q', 'share_any_edge') for k in STAGES},
        'q_scored_fit_capped_share_by_stage': {str(k): e_(k, 'q', 'share_pick_fit_capped') for k in STAGES},
        'edge_criterion_met': criterion_met, 'stage_used': k_star,
        'plateau_condition_1_range_of_mean_cv_acc_over_top_three_C': p1, 'plateau_condition_1_met': p1_ok,
        'plateau_condition_2_lead_in_interior_uncapped_units': p2, 'plateau_condition_2_met': p2_ok,
        'holds_s0-9': holds(k_star, 's0-9'), 'holds_s10-19': holds(k_star, 's10-19'),
        'holds_by_stage': {str(k): {'s0-9': holds(k, 's0-9'), 's10-19': holds(k, 's10-19')} for k in STAGES},
        'lead_20_seeds_at_stage_used': ratios, 'min_ratio_to_original': rmin,
        'headline_map': HEADLINE, 'outcome': outcome,
        'rbf_cv_fits': int(ok.rbf_n_cv_fits.sum()), 'rbf_cv_fits_capped': int(ok.rbf_n_cv_fits_capped.sum()),
        'q_cv_fits_capped': int(ok.q_cv_capped_by_C.apply(lambda s: sum(int(x) for x in str(s).split(';'))).sum()),
        'full_rbf_cv_fits_capped': int(ok.full_rbf_n_cv_fits_capped.sum()),
        'bestpooled_pick_counts_at_stage_used': ok[f'k{k_star}_bestpooled_pick'].value_counts().to_dict(),
        'units_by_host_cpu_count': int(ok.host.nunique()),
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    print(json.dumps({k: v for k, v in decision.items() if k not in ('missing_units',)}, indent=1))
    print('wrote per_seed.csv edge_shares.csv continuity.csv map_level.csv stage_table.csv cv_by_C.csv cv_gamma_by_C.csv plateau.csv lead_subsets.csv decision.json')


if __name__ == '__main__':
    main()
