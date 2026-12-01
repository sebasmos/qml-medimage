#!/usr/bin/env python
"""
fv_aggregate.py -- results/2026-11_favourable_regime (X15): statistics and decision of RUNBOOK.md.

  python fv_aggregate.py [--parts parts] [--out .]

parts/*.csv (per-seed aggregates) -> per_seed.csv, cells.csv, map_level.csv, decision.json, summary.md.
No per-row data is read or written.  No git.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
VARIANTS = ['bsp_b1', 'bsp_b0.5', 'bsp_b0.25', 'bsp_r2', 'bsp_r3', 'zz_r1_b1', 'zz_r1_b0.5', 'zz_r2_b1',
            'zz_r2_b0.5', 'proj_bsp', 'hwe_r2_b1', 'hwe_r2_b0.5']
PAPER_MAPS = ['bsp_b1', 'bsp_b0.5', 'bsp_b0.25']
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
QARMS = ['q_tuned', 'q_c1']
# comparator name -> column prefix in the part files
COMPARATORS = {'rbf_tuned': 'pca_svm_rbf', 'lin_tuned': 'lin_tuned', 'bestpooled': 'bestpooled',
               'bestpca': 'bestpca', 'rbf_c1': 'rbf_c1', 'lin_c1': 'lin_c1',
               'bestpooled_oracle': 'bestpooled_oracle'}
TOP1_COMPARATORS = ['rbf_tuned', 'lin_tuned', 'rbf_c1', 'lin_c1']
DECISION_COMPARATORS = ['rbf_tuned', 'lin_tuned', 'bestpooled']
METRICS = ['acc', 'bacc', 'f1', 'auc']
GEO = ['g_rbf_to_q', 'g_lin_to_q', 'g_q_to_rbf', 'g_centred_rbf_to_q_union', 'offdiag_mean',
       'offdiag_frac_lt_1e-3', 'eff_rank']
ALPHA = 0.05


def sign_sums(d):
    if len(d) == 0:
        return np.zeros(1)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    return signs @ d


def signflip_two_sided(d):
    """Exact paired sign-flip test on the mean of d (all 2^n assignments, meet in the middle).  Same
    statistic and tolerance as qml_exact.stats.signflip_p; returns the two-sided p."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    S = (sign_sums(d[:h])[:, None] + sign_sums(d[h:])[None, :]) / n
    obs = d.mean()
    return float(np.mean(np.abs(S) >= abs(obs) - 1e-12))


def holm(p):
    """Holm step-down adjusted p values (NaN entries stay NaN and do not count in the family)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    if m == 0:
        return out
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
    df = df.sort_values(['model', 'variant', 'q', 'seed', 'label']).reset_index(drop=True)
    df.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)
    expected = len(MODELS) * len(VARIANTS) * len(QS) * 20
    have = df[df.label == 'huang'].groupby(['model', 'variant', 'q', 'seed']).ngroups
    missing = []
    present = set(map(tuple, df[df.label == 'huang'][['model', 'variant', 'q', 'seed']].values.tolist()))
    for m in MODELS:
        for v in VARIANTS:
            for q in QS:
                for s in range(20):
                    if (m, v, q, s) not in present:
                        missing.append(f'{m}/{v}/q{q}/s{s}')
    print(f'per_seed.csv: {len(df)} rows, {have} of {expected} (cell, seed) units, {len(missing)} missing')

    # ------------------------------------------------------------------ cells
    cell_rows = []
    for ss, seeds in SEEDSETS.items():
        for lab in ['huang', 'top1']:
            comps = COMPARATORS if lab == 'huang' else {c: COMPARATORS[c] for c in TOP1_COMPARATORS}
            metrics = ['acc'] if ss == 's0-19' else METRICS
            sub = df[(df.label == lab) & df.seed.isin(list(seeds)) & (df.degenerate == 0)]
            for (m, v, q), g in sub.groupby(['model', 'variant', 'q']):
                g = g.sort_values('seed')
                geo = {f'{c}_mean': float(g[c].mean()) for c in GEO}
                for qa in QARMS:
                    for cname, cpre in comps.items():
                        for met in metrics:
                            ca, cb = f'{qa}_{met}', f'{cpre}_{met}'
                            if ca not in g or cb not in g:
                                continue
                            gg = g[[ca, cb]].dropna()
                            r = paired(gg[ca].to_numpy(), gg[cb].to_numpy())
                            cell_rows.append({'seedset': ss, 'label': lab, 'model': m, 'variant': v, 'q': q,
                                              'quantum_arm': qa, 'comparator': cname, 'metric': met, **r,
                                              'pos_frac_train_mean': float(g.pos_frac_train.mean()), **geo})
    cells = pd.DataFrame(cell_rows)
    fam = ['seedset', 'label', 'model', 'quantum_arm', 'comparator', 'metric']
    cells['holm_family_size'] = cells.groupby(fam)['p_two_sided'].transform(lambda s: s.notna().sum())
    cells['p_holm'] = cells.groupby(fam)['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
    cells['ahead_after_holm'] = ((cells.delta_mean > 0) & (cells.p_holm < ALPHA)).astype(int)
    cells['behind_after_holm'] = ((cells.delta_mean < 0) & (cells.p_holm < ALPHA)).astype(int)
    cells.to_csv(os.path.join(a.out, 'cells.csv'), index=False)
    print(f'cells.csv: {len(cells)} rows')

    # ------------------------------------------------------------------ map level (primary endpoint)
    map_rows = []
    for ss, seeds in SEEDSETS.items():
        for lab in ['huang', 'top1']:
            comps = COMPARATORS if lab == 'huang' else {c: COMPARATORS[c] for c in TOP1_COMPARATORS}
            metrics = ['acc'] if ss == 's0-19' else METRICS
            sub = df[(df.label == lab) & df.seed.isin(list(seeds)) & (df.degenerate == 0)]
            for (m, v), g in sub.groupby(['model', 'variant']):
                for qa in QARMS:
                    for cname, cpre in comps.items():
                        for met in metrics:
                            ca, cb = f'{qa}_{met}', f'{cpre}_{met}'
                            if ca not in g or cb not in g:
                                continue
                            gg = g[['seed', 'q', ca, cb]].dropna()
                            per_seed = gg.groupby('seed').agg(a=(ca, 'mean'), b=(cb, 'mean'), nq=('q', 'count'))
                            r = paired(per_seed.a.to_numpy(), per_seed.b.to_numpy())
                            per_q = (gg.groupby('q')[ca].mean() - gg.groupby('q')[cb].mean())
                            map_rows.append({'seedset': ss, 'label': lab, 'model': m, 'variant': v,
                                             'quantum_arm': qa, 'comparator': cname, 'metric': met, **r,
                                             'n_cell_seed_units': int(len(gg)),
                                             'delta_min_over_q': float(per_q.min()), 'delta_max_over_q': float(per_q.max()),
                                             'q_of_max_delta': int(per_q.idxmax()),
                                             'g_rbf_to_q_min_over_q': float(g.groupby('q').g_rbf_to_q.mean().min()),
                                             'g_rbf_to_q_max_over_q': float(g.groupby('q').g_rbf_to_q.mean().max())})
    maps = pd.DataFrame(map_rows)
    fam = ['seedset', 'label', 'model', 'quantum_arm', 'comparator', 'metric']
    maps['holm_family_size'] = maps.groupby(fam)['p_two_sided'].transform(lambda s: s.notna().sum())
    maps['p_holm'] = maps.groupby(fam)['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
    maps['favourable'] = ((maps.delta_mean > 0) & (maps.p_holm < ALPHA)).astype(int)
    maps['unfavourable'] = ((maps.delta_mean < 0) & (maps.p_holm < ALPHA)).astype(int)
    maps.to_csv(os.path.join(a.out, 'map_level.csv'), index=False)
    print(f'map_level.csv: {len(maps)} rows')

    # ------------------------------------------------------------------ decision
    def fav(ss, model, comp, qa='q_tuned', met='acc', lab='huang'):
        s = maps[(maps.seedset == ss) & (maps.label == lab) & (maps.model == model) & (maps.quantum_arm == qa) &
                 (maps.comparator == comp) & (maps.metric == met) & (maps.favourable == 1)]
        return sorted(s.variant.tolist(), key=VARIANTS.index)

    def rules(ss, qa='q_tuned', met='acc'):
        f = {m: {c: fav(ss, m, c, qa, met) for c in DECISION_COMPARATORS} for m in MODELS}
        r1 = sorted(set(f[MODELS[0]]['rbf_tuned']) & set(f[MODELS[1]]['rbf_tuned']), key=VARIANTS.index)
        r2 = sorted(set.intersection(*[set(f[m][c]) for m in MODELS for c in DECISION_COMPARATORS]), key=VARIANTS.index)
        return {'favourable_maps': f, 'R1_maps': r1, 'R1': bool(r1), 'R2_maps': r2, 'R2': bool(r2),
                'P_R1_maps': [v for v in r1 if v in PAPER_MAPS], 'P_R2_maps': [v for v in r2 if v in PAPER_MAPS]}

    def outcome(r):
        return 'R1 and R2 hold' if r['R1'] and r['R2'] else ('R1 holds, R2 fails' if r['R1'] else 'R1 fails')

    prim, repl = rules('s0-9'), rules('s10-19')
    rank = {'R1 fails': 0, 'R1 holds, R2 fails': 1, 'R1 and R2 hold': 2}
    o_p, o_r = outcome(prim), outcome(repl)
    used = o_p if rank[o_p] <= rank[o_r] else o_r
    decision = {
        'complete': not missing, 'primary_set_complete': not [m for m in missing if int(m.rsplit('/s', 1)[1]) <= 9],
        'replication_set_complete': not [m for m in missing if int(m.rsplit('/s', 1)[1]) >= 10],
        'units_present': int(have), 'units_expected': expected, 'n_missing_units': len(missing), 'missing_units': missing[:50],
        'n_degenerate_units_huang': int(df[(df.label == 'huang')].degenerate.sum()),
        'primary_s0-9': {**prim, 'outcome': o_p},
        'replication_s10-19': {**repl, 'outcome': o_r},
        'replicated': o_p == o_r and prim['R1_maps'] == repl['R1_maps'] and prim['R2_maps'] == repl['R2_maps'],
        'same_outcome_both_sets': o_p == o_r,
        'outcome_used_for_title': used,
        'sensitivity_q_c1_s0-9': {k: v for k, v in rules('s0-9', qa='q_c1').items() if k != 'favourable_maps'},
        'sensitivity_bacc_s0-9': {k: v for k, v in rules('s0-9', met='bacc').items() if k != 'favourable_maps'},
        'sensitivity_auc_s0-9': {k: v for k, v in rules('s0-9', met='auc').items() if k != 'favourable_maps'},
    }
    # descriptive: g against the lead, per encoder
    sp = {}
    for ss in ['s0-9', 's10-19']:
        for m in MODELS:
            c = cells[(cells.seedset == ss) & (cells.label == 'huang') & (cells.model == m) & (cells.quantum_arm == 'q_tuned') &
                      (cells.comparator == 'rbf_tuned') & (cells.metric == 'acc')]
            if len(c) > 2:
                rho, p = spearmanr(c.g_rbf_to_q_mean, c.delta_mean)
                sp[f'{ss}|{m}'] = {'n_cells': int(len(c)), 'spearman_rho': float(rho), 'p': float(p)}
    decision['spearman_g_rbf_to_q_vs_delta_rbf_tuned'] = sp
    # tuned C at the grid edge
    hz = df[(df.label == 'huang') & (df.degenerate == 0)]
    decision['share_tuned_C_at_grid_edge'] = {k: float(hz[f'{k}_tuned_C_at_edge'].mean()) for k in ['q', 'lin']}
    decision['libsvm_fits_stopped_by_iteration_cap'] = {k: int(hz[f'{k}_n_capped'].sum()) for k in ['q', 'rbf', 'lin']}
    decision['units_with_a_capped_quantum_fit'] = int((hz['q_n_capped'] > 0).sum())
    decision['bestpooled_pick_counts_s0-9'] = hz[hz.seed <= 9].bestpooled_pick.value_counts().to_dict()
    # continuity with the stored screen (seeds 0 to 2, training-row CV, C = 1)
    stored = os.path.join(os.path.dirname(HERE), '2026-11_featuremap_screen_v2', 'synthetic_all.csv')
    if os.path.exists(stored) and 'storedcv_q_acc' in df:
        st = pd.read_csv(stored)
        st = st[st.label == 'huang'][['model', 'variant', 'q', 'seed', 'qsvm_cv_acc', 'rbf_cv_acc', 'lin_cv_acc']]
        mg = df[df.label == 'huang'].merge(st, on=['model', 'variant', 'q', 'seed'])
        if len(mg):
            decision['continuity_stored_screen'] = {
                'n_units_compared': int(len(mg)),
                'max_abs_diff_q_cv_acc': float((mg.storedcv_q_acc - mg.qsvm_cv_acc).abs().max()),
                'max_abs_diff_rbf_cv_acc': float((mg.storedcv_rbf_acc - mg.rbf_cv_acc).abs().max()),
                'max_abs_diff_lin_cv_acc': float((mg.storedcv_lin_acc - mg.lin_cv_acc).abs().max())}
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)

    # ------------------------------------------------------------------ summary.md
    def fp(p):
        return 'n/a' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')

    L = ['# X15 favourable regime: summary (aggregates only, generated by fv_aggregate.py)', '',
         f'Units present: {have} of {expected} (cell, seed). Degenerate engineered labels (huang): '
         f"{decision['n_degenerate_units_huang']}.", '',
         ('STATUS: COMPLETE.' if decision['complete'] else
          f"STATUS: INCOMPLETE ({len(missing)} units missing; primary set complete: {decision['primary_set_complete']}; "
          f"replication set complete: {decision['replication_set_complete']}). The outcome lines below are NOT valid for an incomplete set."), '',
         f"Primary set (seeds 0 to 9): {o_p}. R1 maps: {prim['R1_maps'] or 'none'}. R2 maps: {prim['R2_maps'] or 'none'}.",
         f"Replication set (seeds 10 to 19): {o_r}. R1 maps: {repl['R1_maps'] or 'none'}. R2 maps: {repl['R2_maps'] or 'none'}.",
         f'Outcome used for the title (weaker of the two): {used}.', '']
    for ss in ['s0-9', 's10-19']:
        L += [f'## Map level, {ss}, huang label, test accuracy, quantum arm q_tuned (mean over the five q; Holm over 12 maps per encoder)', '',
              '| encoder | map | quantum | tuned RBF | tuned linear | best classical | q minus RBF (Holm p) | q minus linear (Holm p) | q minus best (Holm p) | g(RBF to Q) range over q |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for m in MODELS:
            for v in VARIANTS:
                r = {c: maps[(maps.seedset == ss) & (maps.label == 'huang') & (maps.model == m) & (maps.variant == v) &
                             (maps.quantum_arm == 'q_tuned') & (maps.comparator == c) & (maps.metric == 'acc')] for c in DECISION_COMPARATORS}
                if any(len(x) == 0 for x in r.values()):
                    continue
                x = {c: r[c].iloc[0] for c in r}
                cell = lambda c: f"{x[c].delta_mean:+.4f} ({fp(x[c].p_holm)}){' *' if x[c].favourable else ''}"
                L.append(f"| {m} | {v} | {x['rbf_tuned'].mean_quantum:.4f} | {x['rbf_tuned'].mean_comparator:.4f} | "
                         f"{x['lin_tuned'].mean_comparator:.4f} | {x['bestpooled'].mean_comparator:.4f} | {cell('rbf_tuned')} | "
                         f"{cell('lin_tuned')} | {cell('bestpooled')} | {x['rbf_tuned'].g_rbf_to_q_min_over_q:.2f} to {x['rbf_tuned'].g_rbf_to_q_max_over_q:.2f} |")
        L += ['', '`*` = mean above 0 and Holm-adjusted two-sided p below 0.05.', '']
    L += ['## Per-cell counts, huang label, test accuracy, q_tuned (Holm over 60 cells per encoder)', '',
          '| seed set | encoder | comparator | cells | nominally ahead | ahead, raw p < 0.05 | ahead after Holm | behind after Holm | smallest Holm p |',
          '|---|---|---|---|---|---|---|---|---|']
    for ss in SEEDSETS:
        for m in MODELS:
            for c in DECISION_COMPARATORS:
                x = cells[(cells.seedset == ss) & (cells.label == 'huang') & (cells.model == m) & (cells.quantum_arm == 'q_tuned') &
                          (cells.comparator == c) & (cells.metric == 'acc')]
                if len(x):
                    L.append(f"| {ss} | {m} | {c} | {len(x)} | {(x.delta_mean > 0).sum()} | "
                             f"{((x.delta_mean > 0) & (x.p_two_sided < ALPHA)).sum()} | {x.ahead_after_holm.sum()} | "
                             f"{x.behind_after_holm.sum()} | {fp(x.p_holm.min())} |")
    L += ['', '## Other', '', '```', json.dumps({k: decision[k] for k in decision if k not in ('primary_s0-9', 'replication_s10-19', 'missing_units')}, indent=1), '```', '']
    with open(os.path.join(a.out, 'summary.md'), 'w') as f:
        f.write('\n'.join(L))
    print('\n'.join(L[:8]))
    print('wrote decision.json, summary.md')


if __name__ == '__main__':
    main()
