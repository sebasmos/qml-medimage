#!/usr/bin/env python
"""
mlx_aggregate.py -- results/2026-11_favourable_regime_comparators_mlp_ext: the tables of this folder
(RUNBOOK.md).  The ladder of the stored perceptron run is continued by the stored rule; a stage is run only if
its cost is under the ceiling of the runbook.  This script writes what the folder states at its close.

  python mlx_aggregate.py [--profile /orcd/pool/005/sebasmos/qfx_controls/mlp_ext/profile] [--out .]

Reads: the stored part files and tracked aggregates of results/2026-11_favourable_regime_comparators_mlp and of
results/2026-11_favourable_regime_comparators (read only), cost_stage4.json (mlx_cost.py), the smoke table of
mlx_profile.py.  Writes ladder.json, edge_shares.csv, pick_shares.csv, lead_widest_stage.csv, smoke_stage3.csv,
decision.json.  No fit.  No per-row data.  No git.

If a stage of the extension had been run, its part files would be read here in place of the stored stage 3;
no stage was run (decision.json says why), so the widest stage is stage 3 of the stored folder.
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
sys.path.insert(0, HERE)
import mlx_grid as X  # noqa: E402  (the stored qcp_grid with the extended ladders)

G = X.G
RES = os.path.dirname(HERE)
MLP = X.MLP
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
PROFILE = '/orcd/pool/005/sebasmos/qfx_controls/mlp_ext/profile'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))
TIE_TOL = 1e-12
MODELS = ['medsiglip-448-v2', 'rad-dino']
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
FAMILY, ALPHA, RATIO_MIN = 12, 0.05, 0.5
KEYS = ['model', 'variant', 'q', 'seed']
K = X.STORED_MAX_STAGE                      # widest stage complete on all 200 units: stage 3 of the stored folder


def paired(a, b):
    r = wga.paired(a, b)
    d = np.asarray(a, float) - np.asarray(b, float)
    r.update({'wins': int((d > TIE_TOL).sum()), 'ties': int((np.abs(d) <= TIE_TOL).sum()), 'losses': int((d < -TIE_TOL).sum())})
    return r


def seed_mean(g, col):
    return g.groupby('seed')[col].mean().to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default=PROFILE)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    cost = json.load(open(os.path.join(a.out, 'cost_stage4.json')))
    stored = json.load(open(os.path.join(MLP, 'stage_grids.json')))
    sd = json.load(open(os.path.join(MLP, 'decision.json')))
    s4 = X.stage4()
    assert s4 == cost['stage4'], 'the stage 4 grid of the cost estimate is not the one the rule gives now'

    # ---- edge shares and pick shares at the last stage of each feature set, from the stored part files, with the extended ladders
    es, ps = [], []
    for fs, k_last in [('pca', K), ('full', 1)]:
        rows, picks = X.stored_picks(K, fs)                # a stopped feature set keeps the pick of its last stage in the later parts
        lists = stored['stages'][str(k_last)][fs]
        for scope in ['both encoders'] + MODELS:
            sel = [p for r, p in zip(rows, picks) if scope == 'both encoders' or r['model'] == scope]
            sh = G.shares_of(sel)
            for e in G.edges(lists, sh):
                es.append({'feature_set': fs, 'last_stage': k_last, 'scope': scope, 'hyperparameter': G.AXIS_NAME[e['axis']], 'side': e['side'],
                           'end_value_of_the_grid': e['value'], 'share_of_units_with_the_pick_there': e['share'], 'above_10_percent': int(e['share'] > G.POPULAR),
                           'counts_for_the_rule': int(scope == 'both encoders' and e['hit']), 'bound_of_the_hyperparameter': int(e['bound_of_the_hyperparameter']),
                           'end_of_the_stored_ladder': int((e['position'] == 0) if e['side'] == 'lower' else
                                                           (e['position'] == (X.STORED_TOP[e['axis']] if e['axis'] in X.STORED_TOP else len(G.LADDERS[e['axis']]) - 1))),
                           'end_of_the_extended_ladder': int(e['end_of_the_ladder']), 'n_units': len(sel)})
            for ax in G.AXES:
                for i, s in sh[ax].items():
                    ps.append({'feature_set': fs, 'last_stage': k_last, 'scope': scope, 'hyperparameter': G.AXIS_NAME[ax], 'value': G.pos_str(ax, i),
                               'share_of_units_with_the_pick_there': s, 'n_units': len(sel)})
    es, ps = pd.DataFrame(es), pd.DataFrame(ps)
    es.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)
    ps.to_csv(os.path.join(a.out, 'pick_shares.csv'), index=False)
    # the stored edge shares of stage 3 must come out again
    se = pd.read_csv(os.path.join(MLP, 'edge_shares.csv'))
    se = se[(se.stage == f'stage {K}') & (se.feature_set == 'pca')]
    for _, r in es[es.feature_set == 'pca'].iterrows():
        o = se[(se.scope == r.scope) & (se.hyperparameter == r.hyperparameter) & (se.side == r.side)].iloc[0]
        assert abs(o.share_of_units_with_the_pick_there - r.share_of_units_with_the_pick_there) < 1e-12, 'stored edge share not reproduced'

    # ---- the lead at the widest stage (stage 3 of the stored folder), from its tracked per-unit aggregates
    df = pd.read_csv(os.path.join(MLP, 'per_seed.csv'), float_precision='round_trip')
    assert len(df) == X.N_UNITS
    rows = []
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            for comp, col in [('perceptron at the widest stage', f's{K}_mlp_acc'), ('best classical model with it', f's{K}_best_acc'),
                              ('best classical model of the comparators run (stored)', 'best_enlarged_acc')]:
                r = paired(seed_mean(g, 'q_svm_acc'), seed_mean(g, col))
                rows.append({'widest_stage': K, 'seedset': ss, 'model': m, 'comparator': comp, **r, 'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])),
                             'adjustment': f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'})
    con = pd.DataFrame(rows)
    con['favourable'] = ((con.delta_mean > 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['unfavourable'] = ((con.delta_mean < 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['reading'] = np.where(con.favourable == 1, 'ahead', np.where(con.unfavourable == 1, 'behind', 'tie'))
    con.to_csv(os.path.join(a.out, 'lead_widest_stage.csv'), index=False)
    sc = pd.read_csv(os.path.join(MLP, 'contrasts.csv'))
    sc = sc[sc.stage == f'stage {K}']
    for _, r in con[con.comparator != 'best classical model of the comparators run (stored)'].iterrows():
        o = sc[(sc.seedset == r.seedset) & (sc.model == r.model) &
               (sc.comparator == {'perceptron at the widest stage': 'mlp', 'best classical model with it': 'best_classical'}[r.comparator])].iloc[0]
        assert abs(o.delta_mean - r.delta_mean) < 1e-12 and abs(o.p_adjusted - r.p_adjusted) < 1e-12 and int(o.wins) == int(r.wins), 'stored contrast not reproduced'

    # ---- smoke table (stage 3 of ten units from the stored parts)
    sm = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.profile, 'smoke_*.csv')))], ignore_index=True)
    sm.drop(columns=['host']).to_csv(os.path.join(a.out, 'smoke_stage3.csv'), index=False)

    def c_(ss, m, comp='best classical model with it'):
        return con[(con.seedset == ss) & (con.model == m) & (con.comparator == comp)].iloc[0]
    orig = {m: float(sd['lead_original_run'][m]) for m in MODELS}
    hit = es[(es.feature_set == 'pca') & (es.counts_for_the_rule == 1)]
    over = bool(cost['stage4_over_the_ceiling'])
    cells = {f'{m} {ss}': {'reading': c_(ss, m).reading, 'lead': float(c_(ss, m).delta_mean), 'p_adjusted': float(c_(ss, m).p_adjusted),
                           'seeds_ahead': int(c_(ss, m).wins), 'seeds_tied': int(c_(ss, m).ties), 'seeds_behind': int(c_(ss, m).losses)}
             for m in MODELS for ss in SEEDSETS}
    ratios = {m: cells[f'{m} s0-19']['lead'] / orig[m] for m in MODELS}
    all_ahead = all(cells[f'{m} {ss}']['reading'] == 'ahead' for m in MODELS for ss in ['s0-9', 's10-19'])
    decision = {
        'post_hoc': True, 'units': X.N_UNITS,
        'extended_ladders': {'hidden layers, three further steps': [G.pos_str('net', i) for i in range(X.STORED_TOP['net'] + 1, len(G.NET_LADDER))],
                             'patience, three further steps': [G.pos_str('pat', i) for i in range(X.STORED_TOP['pat'] + 1, len(G.PAT_LADDER))]},
        'stage_limit': G.MAX_STAGE,
        'stage4_grid_by_the_rule': s4['describe_stage4'], 'stage4_points': s4['n_points'], 'stage4_new_points': s4['n_new_points'],
        'stage4_fits_per_fold': s4['n_fits_per_fold'],
        'ceiling_cpu_hours_per_stage': cost['ceiling_cpu_hours'], 'stage4_cpu_hours_lower_bound': cost['stage4_cpu_hours_lower_bound'],
        'stage4_cpu_hours_with_profile_epochs': cost['stage4_cpu_hours_with_profile_epochs'], 'stage4_over_the_ceiling': over,
        'stages_run_in_this_folder': [],
        'how_the_ladder_stopped': {
            'reduced features': ('clause (e) of the runbook of this folder at stage 4: the rule asks for stage 4, its cost is above the ceiling, the stage is not run'
                                 if over else 'stage 4 is under the ceiling and has to be run: this script does not cover that case'),
            'full embedding': 'clause (d) of the stored runbook, unchanged: stopped at stage 1, the perceptron pick in '
                              f"{s4['share_of_units_where_the_full_embedding_is_the_perceptron_pick_at_stage3']:.3f} of the units at stage {K}"},
        'widest_stage': K, 'widest_stage_folder': os.path.relpath(MLP, RES),
        'criterion_10_percent_rule_met_at_the_last_stage': {'reduced features': bool(len(hit) == 0), 'full embedding': False},
        'ends_above_10_percent_at_the_last_stage_reduced_features': [
            f"{r.hyperparameter}: {r.side} end {r.end_value_of_the_grid}, share {r.share_of_units_with_the_pick_there:.3f}" for _, r in hit.iterrows()],
        'ends_above_10_percent_at_the_last_stage_full_embedding': [
            f"{r.hyperparameter}: {r.side} end {r.end_value_of_the_grid}, share {r.share_of_units_with_the_pick_there:.3f}"
            for _, r in es[(es.feature_set == 'full') & (es.counts_for_the_rule == 1)].iterrows()],
        'rule': 'section 6 of the stored runbook, read at the widest stage: ahead = mean D above 0 and adjusted p (12 x p) below 0.05 against the best classical '
                'model of the enlarged set with the perceptron of the widest stage; both encoders; seeds 0 to 9 and 10 to 19; lead ratio at least 0.5',
        'outcome': ('LEAD SURVIVES' if all_ahead and min(ratios.values()) >= RATIO_MIN else 'LEAD NARROWS BELOW THE FLOOR' if all_ahead else 'LEAD LOST'),
        'outcome_is_the_stored_one': True, 'stored_outcome': sd['outcome'],
        'cells_against_the_best_classical_model': cells, 'lead_original_run': orig, 'ratio_to_the_original_lead': ratios,
        'stored_trend_of_the_perceptron_at_stage_3': sd['trend'],
        'smoke_stage3': {'units': int(len(sm)), 'picks_equal': int(sm.same_pick_as_stored.sum()),
                         'test_accuracy_equal_1e-12': int((sm.absdiff_test_acc_vs_stored < 1e-12).sum()),
                         'largest_abs_diff_test_accuracy': float(sm.absdiff_test_acc_vs_stored.max()),
                         'largest_abs_diff_cv_accuracy': float(sm.absdiff_cv_acc_vs_stored.max())},
    }
    assert decision['outcome'] == sd['outcome'], 'the outcome at stage 3 is not the stored one'
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    with open(os.path.join(a.out, 'ladder.json'), 'w') as f:
        json.dump({'note': 'ladder positions (first, last) per hyperparameter, extended ladders of mlx_grid.py',
                   'ladders': {ax: [G.pos_str(ax, i) for i in range(len(G.LADDERS[ax]))] for ax in G.AXES},
                   'stage4_by_the_rule': s4, 'stage4_run': False, 'reason': decision['how_the_ladder_stopped']['reduced features']}, f, indent=1)
    print(json.dumps(decision, indent=1))
    print('wrote ladder.json edge_shares.csv pick_shares.csv lead_widest_stage.csv smoke_stage3.csv decision.json')


if __name__ == '__main__':
    main()
