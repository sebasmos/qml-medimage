#!/usr/bin/env python
"""
wg_aggregate.py -- results/2026-11_favourable_regime_widegrid: statistics, widening rule and outcome of
RUNBOOK.md.

  python wg_aggregate.py [--parts parts] [--out .]

parts/*.csv (per-seed aggregates) + the tracked aggregates of ../2026-11_favourable_regime (per_seed.csv,
map_level.csv, cells.csv; read only) -> per_seed.csv, edge_shares.csv, continuity.csv, map_level.csv,
cells.csv, stage_table.csv, decision.json, summary.md.  No per-row data is read or written.  No git.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime')
MODELS = ['medsiglip-448-v2', 'rad-dino']
MAPS = ['bsp_r2', 'bsp_r3', 'zz_r2_b0.5', 'zz_r1_b0.5', 'proj_bsp']
HEADLINE = 'bsp_r2'
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
DECISION_COMPARATORS = ['rbf_tuned', 'lin_tuned', 'bestpooled']
COMP_PREFIX = {'rbf_tuned': 'rbf', 'lin_tuned': 'lin', 'bestpooled': 'bestpooled'}
METRICS = ['acc', 'bacc', 'f1', 'auc']
CLASSIFIERS = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
ARMS_C = ['q', 'rbf', 'lin', 'pca_logreg', 'full_rbf', 'full_logreg']
ALPHA, EDGE_MAX, RATIO_MIN = 0.05, 0.10, 0.5


def sign_sums(d):
    if len(d) == 0:
        return np.zeros(1)
    return np.array(list(itertools.product([-1.0, 1.0], repeat=len(d)))) @ d


def signflip_two_sided(d):
    """Exact paired sign-flip test on the mean (same statistic and tolerance as the original run)."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    S = (sign_sums(d[:h])[:, None] + sign_sums(d[h:])[None, :]) / n
    return float(np.mean(np.abs(S) >= abs(d.mean()) - 1e-12))


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    order = ok[np.argsort(p[ok], kind='stable')]
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {'n_seeds': len(d), 'mean_quantum': float(np.mean(a)) if len(d) else np.nan,
            'mean_comparator': float(np.mean(b)) if len(d) else np.nan,
            'delta_mean': float(d.mean()) if len(d) else np.nan,
            'delta_sd': float(d.std(ddof=1)) if len(d) > 1 else np.nan,
            'wins': int((d > 0).sum()), 'ties': int((d == 0).sum()), 'losses': int((d < 0).sum()),
            'p_two_sided': signflip_two_sided(d)}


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
    K = int(df.k_max.max())
    stages = list(range(K + 1))
    keys = ['model', 'variant', 'q', 'seed']

    # ---------------------------------------------------------------- stored aggregates of the original run
    o = pd.read_csv(os.path.join(ORIG, 'per_seed.csv'))
    o = o[o.label == 'huang']
    keep = keys + ['pos_frac_train', 'pos_frac_test', 'q_tuned_C', 'q_tuned_cv_acc', 'q_tuned_acc', 'lin_tuned_C',
                   'lin_tuned_cv_acc', 'lin_tuned_acc', 'bestpooled_pick', 'bestpooled_acc']
    for fs in ['pca', 'full']:
        for c in CLASSIFIERS:
            keep += [f'{fs}_{c}_cv_acc'] + [f'{fs}_{c}_{m}' for m in METRICS] + [f'{fs}_{c}_hp']
    o = o[keep].rename(columns={c: 'stored_' + c for c in keep if c not in keys})
    n0 = len(df)
    df = df.merge(o, on=keys, how='left', validate='one_to_one')
    assert len(df) == n0 and df.stored_q_tuned_acc.notna().all(), 'a unit has no stored counterpart'

    # ---------------------------------------------------------------- completeness
    present = set(map(tuple, df[keys].values.tolist()))
    missing = [f'{m}/{v}/q{q}/s{s}' for m in MODELS for v in MAPS for q in QS for s in range(20) if (m, v, q, s) not in present]
    expected = len(MODELS) * len(MAPS) * len(QS) * 20
    maps_done = {v: {ss: all((m, v, q, s) in present for m in MODELS for q in QS for s in seeds)
                     for ss, seeds in SEEDSETS.items()} for v in MAPS}
    ok = df[df.degenerate == 0].copy()

    # ---------------------------------------------------------------- best classical per stage
    def cand_cols(k, fs, c):
        if c == 'logreg':
            return f'k{k}_{fs}_logreg'
        if c == 'svm_rbf':
            return f'k{k}_rbf' if fs == 'pca' else f'k{k}_full_rbf'
        return f'stored_{fs}_{c}'
    cands = [(fs, c) for fs in ['pca', 'full'] for c in CLASSIFIERS]
    for k in stages:
        cv = np.column_stack([ok[cand_cols(k, fs, c) + '_cv_acc'].to_numpy() for fs, c in cands])
        pick = np.argmax(cv, axis=1)            # first maximum: PCA before full, then the listed order
        ok[f'k{k}_bestpooled_pick'] = [f'{cands[i][0]}:{cands[i][1]}' for i in pick]
        for m in METRICS:
            vals = np.column_stack([ok[cand_cols(k, fs, c) + '_' + m].to_numpy() for fs, c in cands])
            ok[f'k{k}_bestpooled_{m}'] = vals[np.arange(len(ok)), pick]
    ok.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)

    # ---------------------------------------------------------------- continuity of stage 0 with the stored run
    cont = []
    pairs = [('pos_frac_train', 'stored_pos_frac_train'), ('pos_frac_test', 'stored_pos_frac_test'),
             ('k0_q_C', 'stored_q_tuned_C'), ('k0_q_cv_acc', 'stored_q_tuned_cv_acc'), ('k0_q_acc', 'stored_q_tuned_acc'),
             ('k0_rbf_cv_acc', 'stored_pca_svm_rbf_cv_acc'), ('k0_rbf_acc', 'stored_pca_svm_rbf_acc'),
             ('k0_lin_C', 'stored_lin_tuned_C'), ('k0_lin_cv_acc', 'stored_lin_tuned_cv_acc'), ('k0_lin_acc', 'stored_lin_tuned_acc'),
             ('k0_pca_logreg_cv_acc', 'stored_pca_logreg_cv_acc'), ('k0_pca_logreg_acc', 'stored_pca_logreg_acc'),
             ('k0_full_rbf_cv_acc', 'stored_full_svm_rbf_cv_acc'), ('k0_full_rbf_acc', 'stored_full_svm_rbf_acc'),
             ('k0_full_logreg_cv_acc', 'stored_full_logreg_cv_acc'), ('k0_full_logreg_acc', 'stored_full_logreg_acc'),
             ('k0_bestpooled_acc', 'stored_bestpooled_acc')]
    for v in ['ALL'] + MAPS:
        g = ok if v == 'ALL' else ok[ok.variant == v]
        if not len(g):
            continue
        for new, old in pairs:
            d = (g[new] - g[old]).abs()
            cont.append({'variant': v, 'quantity': new, 'stored_column': old[7:], 'n_units': int(len(g)),
                         'n_equal_1e-12': int((d < 1e-12).sum()), 'max_abs_diff': float(d.max()), 'mean_abs_diff': float(d.mean())})
        same = (g.k0_bestpooled_pick == g.stored_bestpooled_pick)
        cont.append({'variant': v, 'quantity': 'k0_bestpooled_pick', 'stored_column': 'bestpooled_pick', 'n_units': int(len(g)),
                     'n_equal_1e-12': int(same.sum()), 'max_abs_diff': np.nan, 'mean_abs_diff': np.nan})
    cont = pd.DataFrame(cont)
    cont.to_csv(os.path.join(a.out, 'continuity.csv'), index=False)

    # ---------------------------------------------------------------- edge shares and the widening rule
    edge = []
    for k in stages:
        for v in ['ALL'] + MAPS:
            g = ok if v == 'ALL' else ok[ok.variant == v]
            if not len(g):
                continue
            for arm in ARMS_C:
                lo, hi = g[f'k{k}_{arm}_C_lo'], g[f'k{k}_{arm}_C_hi']
                r = {'stage': k, 'variant': v, 'arm': arm, 'n_units': int(len(g)), 'share_C_lower_edge': float(lo.mean()),
                     'share_C_upper_edge': float(hi.mean()), 'share_gamma_lower_edge': np.nan, 'share_gamma_upper_edge': np.nan}
                anyedge = (lo + hi) > 0
                if arm in ('rbf', 'full_rbf'):
                    glo, ghi = g[f'k{k}_{arm}_gamma_lo'], g[f'k{k}_{arm}_gamma_hi']
                    r['share_gamma_lower_edge'], r['share_gamma_upper_edge'] = float(glo.mean()), float(ghi.mean())
                    anyedge = anyedge | ((glo + ghi) > 0)
                r['share_any_edge'] = float(anyedge.mean())
                r['share_pick_fit_capped'] = float(g[f'k{k}_{arm}_pick_capped'].mean())
                edge.append(r)
    edge = pd.DataFrame(edge)
    edge.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)

    def worst(k, arm):
        e = edge[(edge.stage == k) & (edge.arm == arm) & (edge.variant != 'ALL')]
        return float(e.share_any_edge.max())
    met = [k for k in stages if worst(k, 'rbf') <= EDGE_MAX]
    k_star = met[0] if met else K
    criterion_met = bool(met)

    # ---------------------------------------------------------------- map level and cells, every stage
    om = pd.read_csv(os.path.join(ORIG, 'map_level.csv'))
    om = om[(om.label == 'huang') & (om.quantum_arm == 'q_tuned')]
    oc = pd.read_csv(os.path.join(ORIG, 'cells.csv'))
    oc = oc[(oc.label == 'huang') & (oc.quantum_arm == 'q_tuned')]
    map_rows, cell_rows = [], []
    for k in stages:
        for ss, seeds in SEEDSETS.items():
            sub = ok[ok.seed.isin(list(seeds))]
            metrics = ['acc'] if ss == 's0-19' else METRICS
            for (m, v), g in sub.groupby(['model', 'variant']):
                for cname in DECISION_COMPARATORS:
                    for met_ in metrics:
                        ca, cb = f'k{k}_q_{met_}', f'k{k}_{COMP_PREFIX[cname]}_{met_}'
                        ps = g.groupby('seed').agg(a=(ca, 'mean'), b=(cb, 'mean'))
                        r = paired(ps.a.to_numpy(), ps.b.to_numpy())
                        per_q = g.groupby('q')[ca].mean() - g.groupby('q')[cb].mean()
                        map_rows.append({'stage': k, 'seedset': ss, 'model': m, 'variant': v, 'comparator': cname, 'metric': met_, **r,
                                         'n_cell_seed_units': int(len(g)), 'delta_min_over_q': float(per_q.min()),
                                         'delta_max_over_q': float(per_q.max()), 'q_of_max_delta': int(per_q.idxmax())})
                        if met_ == 'acc':
                            for q, gq in g.groupby('q'):
                                gq = gq.sort_values('seed')
                                cell_rows.append({'stage': k, 'seedset': ss, 'model': m, 'variant': v, 'q': q, 'comparator': cname,
                                                  'metric': 'acc', **paired(gq[ca].to_numpy(), gq[cb].to_numpy())})
    maps = pd.DataFrame(map_rows)
    cells = pd.DataFrame(cell_rows)

    def add_holm(new, old, unit_cols, fam_cols, label):
        """Holm inside the original family: p of the units not rerun are the stored p values."""
        new = new.copy()
        new['p_holm'], new['holm_family_size'], new['p_holm_rerun_only'] = np.nan, 0, np.nan
        new['orig_delta_mean'], new['orig_p_holm'], new['orig_favourable'] = np.nan, np.nan, np.nan
        for fk, g in new.groupby(fam_cols):
            fk = fk if isinstance(fk, tuple) else (fk,)
            sel = np.ones(len(old), bool)
            for c, val in zip(fam_cols, fk):
                if c != 'stage':
                    sel &= (old[c] == val).to_numpy()
            og = old[sel]
            mine = set(map(tuple, g[unit_cols].values.tolist()))
            rest = og[[tuple(x) not in mine for x in og[unit_cols].values.tolist()]]
            allp = np.concatenate([g.p_two_sided.to_numpy(), rest.p_two_sided.to_numpy()])
            new.loc[g.index, 'p_holm'] = holm(allp)[:len(g)]
            new.loc[g.index, 'holm_family_size'] = int(np.sum(~np.isnan(allp)))
            new.loc[g.index, 'p_holm_rerun_only'] = holm(g.p_two_sided.to_numpy())
            oi = og.set_index(unit_cols)
            for i, row in g.iterrows():
                key = tuple(row[c] for c in unit_cols)
                key = key[0] if len(key) == 1 else key
                if key in oi.index:
                    new.loc[i, 'orig_delta_mean'] = oi.loc[key, 'delta_mean']
                    new.loc[i, 'orig_p_holm'] = oi.loc[key, 'p_holm']
                    new.loc[i, 'orig_favourable'] = int(oi.loc[key, label] == 1)
        return new

    maps = add_holm(maps, om, ['variant'], ['stage', 'seedset', 'model', 'comparator', 'metric'], 'favourable')
    maps['favourable'] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps['unfavourable'] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    maps['lead_ratio_to_original'] = maps.delta_mean / maps.orig_delta_mean
    maps.to_csv(os.path.join(a.out, 'map_level.csv'), index=False)
    cells = add_holm(cells, oc[oc.metric == 'acc'], ['variant', 'q'], ['stage', 'seedset', 'model', 'comparator', 'metric'], 'ahead_after_holm')
    cells['ahead_after_holm'] = ((cells.delta_mean > 0) & (cells.p_holm < ALPHA)).astype(int)
    cells['behind_after_holm'] = ((cells.delta_mean < 0) & (cells.p_holm < ALPHA)).astype(int)
    cells.to_csv(os.path.join(a.out, 'cells.csv'), index=False)

    # ---------------------------------------------------------------- stage table (20 seeds, test accuracy)
    st = []
    for k in stages:
        for (m, v), g in ok.groupby(['model', 'variant']):
            r = {'stage': k, 'model': m, 'variant': v, 'n_units': int(len(g))}
            for arm in ['q', 'rbf', 'lin', 'bestpooled']:
                r[f'{arm}_acc'] = float(g.groupby('seed')[f'k{k}_{arm}_acc'].mean().mean())
            for cname in DECISION_COMPARATORS:
                x = maps[(maps.stage == k) & (maps.seedset == 's0-19') & (maps.model == m) & (maps.variant == v) &
                         (maps.comparator == cname) & (maps.metric == 'acc')].iloc[0]
                r[f'lead_over_{cname}'] = x.delta_mean
                r[f'p_holm_{cname}'] = x.p_holm
                r[f'wins_{cname}'] = int(x.wins)
            e = edge[(edge.stage == k) & (edge.variant == v)].set_index('arm')
            for arm in ['rbf', 'q', 'lin']:
                r[f'{arm}_share_any_edge_both_encoders'] = e.loc[arm, 'share_any_edge']
            r['rbf_share_C_upper_edge_both_encoders'] = e.loc['rbf', 'share_C_upper_edge']
            st.append(r)
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(a.out, 'stage_table.csv'), index=False)

    # ---------------------------------------------------------------- outcome
    def row(k, ss, m, v, c, met_='acc'):
        x = maps[(maps.stage == k) & (maps.seedset == ss) & (maps.model == m) & (maps.variant == v) & (maps.comparator == c) & (maps.metric == met_)]
        return x.iloc[0] if len(x) else None

    def fav(k, ss, m, v, c):
        r = row(k, ss, m, v, c)
        return bool(r is not None and r.favourable == 1)

    def lead(k, ss, m, v, c):
        r = row(k, ss, m, v, c)
        return None if r is None else float(r.delta_mean)

    def holds(k, ss, v):
        rs = [row(k, ss, m, v, c) for m in MODELS for c in DECISION_COMPARATORS]
        return bool(all(r is not None and r.favourable == 1 for r in rs))

    def orig_holds(ss, v):
        x = om[(om.seedset == ss) & (om.variant == v) & (om.metric == 'acc') & om.comparator.isin(DECISION_COMPARATORS)]
        return bool(len(x) == 6 and (x.favourable == 1).all())

    per_map = {}
    for v in MAPS:
        if v not in set(ok.variant):
            continue
        ratios = {}
        for m in MODELS:
            for c in ['rbf_tuned', 'bestpooled']:
                r = row(k_star, 's0-19', m, v, c)
                if r is None:
                    continue
                ratios[f'{m}|{c}'] = {'lead_widegrid': float(r.delta_mean), 'lead_original': float(r.orig_delta_mean),
                                      'ratio': float(r.lead_ratio_to_original)}
        per_map[v] = {'complete': maps_done[v],
                      'holds_s0-9': holds(k_star, 's0-9', v), 'holds_s10-19': holds(k_star, 's10-19', v),
                      'original_held_s0-9': orig_holds('s0-9', v), 'original_held_s10-19': orig_holds('s10-19', v),
                      'favourable_vs_rbf_tuned_both_encoders_s0-9': bool(all(fav(k_star, 's0-9', m, v, 'rbf_tuned') for m in MODELS)),
                      'favourable_vs_rbf_tuned_both_encoders_s10-19': bool(all(fav(k_star, 's10-19', m, v, 'rbf_tuned') for m in MODELS)),
                      'lead_20_seeds': ratios}
    outcome = 'not available (headline map incomplete)'
    if HEADLINE in per_map and maps_done[HEADLINE]['s0-19']:
        h = per_map[HEADLINE]
        rmin = min(x['ratio'] for x in h['lead_20_seeds'].values())
        if not h['holds_s0-9']:
            outcome = 'LEAD DISAPPEARS'
        elif h['holds_s10-19'] and rmin >= RATIO_MIN:
            outcome = 'LEAD SURVIVES'
        else:
            outcome = 'LEAD SHRINKS'
        if not criterion_met:
            outcome += ' (edge criterion not met at the widest grid)'
    decision = {
        'post_hoc': True, 'complete': not missing, 'units_present': int(len(df)), 'units_expected': expected,
        'n_missing_units': len(missing), 'missing_units': missing[:50], 'n_degenerate_units': int(df.degenerate.sum()),
        'widest_stage_run': K, 'edge_criterion': f'per map, share of rbf_tuned picks with C or gamma at an edge <= {EDGE_MAX}',
        'worst_map_rbf_tuned_edge_share_by_stage': {str(k): worst(k, 'rbf') for k in stages},
        'worst_map_q_tuned_edge_share_by_stage': {str(k): worst(k, 'q') for k in stages},
        'worst_map_lin_tuned_edge_share_by_stage': {str(k): worst(k, 'lin') for k in stages},
        'edge_criterion_met': criterion_met, 'stage_used': k_star,
        'headline_map': HEADLINE, 'outcome': outcome, 'per_map_at_stage_used': per_map,
        'R1_maps_s0-9': [v for v in per_map if per_map[v]['favourable_vs_rbf_tuned_both_encoders_s0-9']],
        'R2_maps_s0-9': [v for v in per_map if per_map[v]['holds_s0-9']],
        'R1_maps_s10-19': [v for v in per_map if per_map[v]['favourable_vs_rbf_tuned_both_encoders_s10-19']],
        'R2_maps_s10-19': [v for v in per_map if per_map[v]['holds_s10-19']],
        'outcome_by_stage_headline_map': {},
        'cv_fits_stopped_by_iteration_cap': {arm: int(ok[f'{arm}_n_cv_fits_capped'].sum()) for arm in ARMS_C if arm != 'q'},
        'units_with_capped_pick_at_stage_used': {arm: int(ok[f'k{k_star}_{arm}_pick_capped'].sum()) for arm in ARMS_C},
        'bestpooled_pick_counts_at_stage_used': ok[f'k{k_star}_bestpooled_pick'].value_counts().to_dict(),
        'continuity_stage0_all_units': {r.quantity: {'n_units': int(r.n_units), 'n_equal': int(r['n_equal_1e-12']),
                                                     'max_abs_diff': None if pd.isna(r.max_abs_diff) else float(r.max_abs_diff)}
                                        for _, r in cont[cont.variant == 'ALL'].iterrows()},
    }
    decision['q_cv_fits_capped_units'] = int(ok.q_cv_capped_by_C.apply(lambda s: sum(int(x) for x in str(s).split(';')) > 0).sum())
    for k in stages:
        if HEADLINE in per_map:
            decision['outcome_by_stage_headline_map'][str(k)] = {
                'holds_s0-9': holds(k, 's0-9', HEADLINE), 'holds_s10-19': holds(k, 's10-19', HEADLINE),
                'lead_over_rbf_tuned_20_seeds': {m: lead(k, 's0-19', m, HEADLINE, 'rbf_tuned') for m in MODELS},
                'lead_over_bestpooled_20_seeds': {m: lead(k, 's0-19', m, HEADLINE, 'bestpooled') for m in MODELS}}
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)

    # ---------------------------------------------------------------- summary.md
    def fp(p):
        return 'n/a' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')
    L = ['# Favourable regime, widened grids (post hoc): summary (aggregates only, generated by wg_aggregate.py)', '',
         f'Units present: {len(df)} of {expected}. Degenerate labels: {int(df.degenerate.sum())}.',
         'STATUS: COMPLETE.' if not missing else f'STATUS: INCOMPLETE ({len(missing)} units missing). Lines below are NOT valid for incomplete maps.', '',
         f'Edge criterion (tuned RBF SVM, worst map) by stage: ' + ', '.join(f'k={k}: {worst(k, "rbf"):.3f}' for k in stages) + '.',
         f'Stage used: k = {k_star} (criterion met: {criterion_met}). Outcome for {HEADLINE}: {outcome}.', '',
         '## Lead by stage, 20 seeds, test accuracy (mean over the five q); Holm inside the original family of 12', '',
         '| map | encoder | stage | quantum | tuned RBF | tuned linear | best classical | q minus RBF (Holm p) | q minus linear (Holm p) | q minus best (Holm p) | RBF picks at an edge | quantum picks at an edge |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for v in MAPS:
        for m in MODELS:
            for k in stages:
                x = st[(st.stage == k) & (st.model == m) & (st.variant == v)]
                if not len(x):
                    continue
                x = x.iloc[0]
                L.append(f"| {v} | {m} | {k} | {x.q_acc:.4f} | {x.rbf_acc:.4f} | {x.lin_acc:.4f} | {x.bestpooled_acc:.4f} | "
                         f"{x.lead_over_rbf_tuned:+.4f} ({fp(x.p_holm_rbf_tuned)}) | {x.lead_over_lin_tuned:+.4f} ({fp(x.p_holm_lin_tuned)}) | "
                         f"{x.lead_over_bestpooled:+.4f} ({fp(x.p_holm_bestpooled)}) | {x.rbf_share_any_edge_both_encoders:.3f} | {x.q_share_any_edge_both_encoders:.3f} |")
    for ss in ['s0-9', 's10-19']:
        L += ['', f'## Map level at the stage used (k = {k_star}), {ss}', '',
              '| encoder | map | q minus RBF (Holm p) | original | q minus linear (Holm p) | original | q minus best (Holm p) | original |', '|---|---|---|---|---|---|---|---|']
        for m in MODELS:
            for v in MAPS:
                rs = {c: row(k_star, ss, m, v, c) for c in DECISION_COMPARATORS}
                if any(r is None for r in rs.values()):
                    continue
                cell = lambda c: f"{rs[c].delta_mean:+.4f} ({fp(rs[c].p_holm)}){' *' if rs[c].favourable else ''} | {rs[c].orig_delta_mean:+.4f} ({fp(rs[c].orig_p_holm)}){' *' if rs[c].orig_favourable == 1 else ''}"
                L.append(f"| {m} | {v} | {cell('rbf_tuned')} | {cell('lin_tuned')} | {cell('bestpooled')} |")
        L += ['', '`*` = mean above 0 and Holm-adjusted two-sided p below 0.05.']
    L += ['', '## Decision', '', '```', json.dumps({k: v for k, v in decision.items() if k != 'missing_units'}, indent=1), '```', '']
    with open(os.path.join(a.out, 'summary.md'), 'w') as f:
        f.write('\n'.join(L))
    print('\n'.join(L[:8]))
    print('wrote per_seed.csv edge_shares.csv continuity.csv map_level.csv cells.csv stage_table.csv decision.json summary.md')


if __name__ == '__main__':
    main()
