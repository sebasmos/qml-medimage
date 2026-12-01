#!/usr/bin/env python
"""
qcp_readme.py -- results/2026-11_favourable_regime_comparators_mlp: writes README.md from the aggregates of
qcp_aggregate.py (decision.json and the CSV files) and stage_grids.json.  Prints numbers of the aggregates
only.  Written after RUNBOOK.md; the wording of each outcome follows section 6 of the runbook.

  python qcp_readme.py [--dir .]
"""
import argparse
import json
import os
import re

import pandas as pd

import qcp_grid as G

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
MNAME = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}
SSNAME = {'s0-9': '0 to 9', 's10-19': '10 to 19', 's0-19': '0 to 19'}
FSNAME = {'pca': 'reduced features', 'full': 'full embedding'}
CMPLAB = 'comparators run (stored)'


def f4(x):
    return f'{x:.4f}'


def sg(x):
    return f'{x:+.4f}'


def pf(p):
    return f'{p:.4f}' if p >= 1e-4 else f'{p:.1e}'


def pretty(s):
    """Networks written as 768-384 in the aggregates are printed as (768, 384)."""
    return re.sub(r'\b\d+(?:-\d+)+\b', lambda m: '(' + m.group(0).replace('-', ', ') + ')', str(s))


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=HERE)
    ap.add_argument('--grids', default=G.GRIDS)
    a = ap.parse_args()
    d = json.load(open(os.path.join(a.dir, 'decision.json')))
    grids = json.load(open(a.grids))
    rd = lambda n: pd.read_csv(os.path.join(a.dir, n))
    sm, con, gr, es, pk, rep = rd('stage_means.csv'), rd('contrasts.csv'), rd('gains.csv'), rd('edge_shares.csv'), rd('best_classical_picks.csv'), \
        rd('reproduction.csv')
    K = d['widest_stage']
    stages = d['stages_complete']
    SK = f'stage {K}'

    def mean(ss, m, stage, arm, col='test_acc_mean'):
        return float(sm[(sm.seedset == ss) & (sm.model == m) & (sm.stage == stage) & (sm.arm == arm)][col].iloc[0])

    def c_(stage, ss, m, arm):
        return con[(con.stage == stage) & (con.seedset == ss) & (con.model == m) & (con.comparator == arm)].iloc[0]

    def g_(arm, later, earlier, ss, m):
        return gr[(gr.arm == arm) & (gr.later == later) & (gr.earlier == earlier) & (gr.seedset == ss) & (gr.model == m)].iloc[0]

    def rp(q, scope):
        return rep[(rep.quantity == q) & (rep.scope == scope)].iloc[0]

    L = []
    w = L.append
    out, crit = d['outcome'], d['criterion_10_percent_rule_at_the_last_stage']
    lead = d['lead_20_seeds']
    w('# Favourable regime: the lead on engineered labels against a perceptron with a grid widened in stages (post hoc)')
    w('')
    w('15 Nov 2026. Written by `qcp_readme.py` from the aggregates of this folder. Design, grids, rule and the reading of each outcome: '
      '`RUNBOOK.md`, committed and pushed before the first fit; its dated amendments record the grids of the later stages and everything '
      'seen before production. This run is post hoc: it was specified after the comparators run '
      '(`results/2026-11_favourable_regime_comparators`) was finished and its results were known.')
    w('')
    w('## 1. Outcome')
    w('')
    w(f'Question: does the lead of the two-repetition quantum SVM (`bsp_r2`) on engineered labels survive a perceptron whose tuning is no '
      f'longer at the edge of its grid? Units: the 200 units of the comparators run (two encoders, q in 4, 6, 8, 11, 16, seeds 0 to 19). '
      f'The perceptron grid was widened in {K} stage(s) by the rule of the runbook; every other model is the stored one.')
    w('')
    if not d['complete']:
        w(f'**The run is not complete (stages complete: {stages}; planned so far: {d["stages_planned_so_far"]}). No outcome is stated.**')
    else:
        if not d['all_planned_stages_complete']:
            w(f'**Outcome by the fixed rule at stage {K}, the widest stage that is complete on all 200 units: {out}.**')
        else:
            w(f'**Outcome by the fixed rule, read at stage {K}, the last stage the rule asked for (every stage is complete on all 200 units): {out}.**')
        w('')
        lm, lr_ = lead[MODELS[0]], lead[MODELS[1]]
        bits = []
        for m in MODELS:
            x = lead[m]
            bits.append(f'{MNAME[m]} {sg(x[SK]["lead_over_best_classical"])} accuracy over 20 seeds ({x[SK]["seeds_ahead"]} of 20 seeds ahead, adjusted p '
                        f'{pf(x[SK]["p_adjusted"])}; {sg(x[CMPLAB]["lead_over_best_classical"])} in the comparators run; {f4(x[SK]["ratio_to_the_original_lead"])} '
                        f'of the original lead of {sg(d["lead_original_run"][m])})')
        cells = d['cells_against_the_best_classical_model']
        n_ahead = sum(v['reading'] == 'ahead' for v in cells.values())
        if out == 'LEAD SURVIVES':
            w('With the perceptron tuned on the widened grid, the quantum SVM is still ahead of the best classical model of the enlarged set '
              f'in both encoders and in both seed sets, and the lead is at least half of the original one: {"; ".join(bits)}.')
        elif out == 'LEAD NARROWS BELOW THE FLOOR':
            w('With the perceptron tuned on the widened grid, the quantum SVM is still ahead of the best classical model of the enlarged set '
              f'in both encoders and in both seed sets, but at less than half of the original lead in at least one encoder: {"; ".join(bits)}.')
        else:
            bad = '; '.join(f'{MNAME[k.split(" ")[0]]} seeds {SSNAME[k.split(" ")[1]]}: {v["reading"]} (lead {sg(v["lead"])}, adjusted p {pf(v["p_adjusted"])}, '
                            f'{v["seeds_ahead"]} of 10 seeds ahead)' for k, v in cells.items() if v['reading'] != 'ahead')
            w('With the perceptron tuned on the widened grid, the quantum SVM is not ahead of the best classical model of the enlarged set in '
              f'{4 - n_ahead} of the 4 cells (encoder x seed set): {bad}. Over 20 seeds: {"; ".join(bits)}. "Tie" means no significant difference; '
              '"behind" means the classical model is significantly ahead, which is a loss.')
        w('')
        gm = '; '.join(f'{MNAME[m]} {sg(g_("mlp", SK, CMPLAB, "s0-19", m).delta_mean)} test accuracy (CV accuracy '
                       f'{sg(g_("mlp", SK, CMPLAB, "s0-19", m).cv_acc_gain_mean)})' for m in MODELS)
        w(f'What the widening did to the perceptron itself, from the stored comparators grid to stage {K}, over 20 seeds: {gm}. It is the pick '
          f'of the enlarged classical set in {d["perceptron_is_the_best_classical_pick_units_of_200"][SK]} of {d["units"]} units ('
          f'{d["perceptron_is_the_best_classical_pick_units_of_200"][CMPLAB]} in the comparators run).')
        w('')
        early = []
        for s_ in stages[:-1]:
            for m in MODELS:
                for ss in ['s0-9', 's10-19']:
                    x = c_(f'stage {s_}', ss, m, 'best_classical')
                    if x.reading != 'ahead':
                        early.append(f'stage {s_}, {MNAME[m]}, seeds {SSNAME[ss]}: {x.reading} (lead {sg(x.delta_mean)}, adjusted p {pf(x.p_adjusted)}, '
                                     f'{int(x.wins)} of {int(x.n_seeds)} seeds ahead)')
        if early:
            w('The reading of single cells is not stable across the stages, because the perceptron pick of a unit changes when the grid grows. '
              'Cells that were not ahead at an earlier stage: ' + '; '.join(early) + '. With ten seeds a cell is "ahead" only if all ten seeds '
              'are ahead, or nine with the smallest difference as the exception.')
            w('')
        strict = d['outcome_if_also_required_against_the_perceptron_alone']
        w(f'Stricter reading (the quantum SVM must also be ahead of the widened perceptron alone in every cell): {strict}.')
    w('')
    un = d.get('stage_required_by_the_rule_and_not_complete')
    if un:
        b = un['descriptive_summary_of_the_finished_units']
        w(f'**Stage {un["stage"]}, which the rule asks for, is not complete: {un["units_finished"]} of {un["units_expected"]} units.** '
          f'{un["note"]} The outcome above is for stage {K}, the last stage complete on all units. Grid of stage {un["stage"]} (reduced features): '
          f'{pretty(un["grid_reduced_features"])}.')
        if un['units_finished']:
            w('')
            w(f'Descriptive only, not part of the outcome, on the units of stage {un["stage"]} that finished (they are not a planned sample): '
              + '; '.join(f'{MNAME[m]} {b[m]["n_units"]} units, perceptron on the reduced features {f4(b[m]["perceptron_reduced_test_acc_this_stage"])} against '
                          f'{f4(b[m]["perceptron_reduced_test_acc_previous_stage_same_units"])} at stage {K} on the same units (test accuracy {sg(b[m]["test_acc_gain_mean"])}, '
                          f'CV accuracy {sg(b[m]["cv_acc_gain_mean"])}; {b[m]["units_higher"]} units higher, {b[m]["units_equal"]} equal, {b[m]["units_lower"]} lower); '
                          f'quantum SVM minus perceptron {sg(b[m]["quantum_svm_minus_perceptron_this_stage"])} against '
                          f'{sg(b[m]["quantum_svm_minus_perceptron_previous_stage_same_units"])}' for m in MODELS if b[m]['n_units']) + '.')
        w('')
    bs = d.get('the_rule_read_at_every_stage')
    if bs and d['complete']:
        w(f'The same rule read at every stage. The outcome of this folder is the row of stage {K}; the other rows are kept for the record '
          '(the row of stage 2 was the outcome of this folder while stage 3 was unfinished, commit `6648832b`).')
        w('')
        w(table(['stage', 'outcome by the rule', 'lead, MedSigLIP (20 seeds)', 'lead, RAD-DINO (20 seeds)', 'ratio to the original lead', 'cells not ahead',
                 'perceptron test accuracy, MedSigLIP / RAD-DINO', 'perceptron CV accuracy, MedSigLIP / RAD-DINO', 'units where the perceptron is the best classical pick'],
                [[k, v['outcome'], sg(v['lead_20_seeds'][MODELS[0]]), sg(v['lead_20_seeds'][MODELS[1]]),
                  f"{v['ratio_to_the_original_lead'][MODELS[0]]:.2f} / {v['ratio_to_the_original_lead'][MODELS[1]]:.2f}",
                  '; '.join(x.replace('medsiglip-448-v2', 'MedSigLIP').replace('rad-dino', 'RAD-DINO').replace('s0-9', 'seeds 0 to 9').replace('s10-19', 'seeds 10 to 19')
                            for x in v['cells_not_ahead']) or 'none',
                  f"{f4(v['perceptron_test_acc_20_seeds'][MODELS[0]])} / {f4(v['perceptron_test_acc_20_seeds'][MODELS[1]])}",
                  f"{f4(v['perceptron_cv_acc_20_seeds'][MODELS[0]])} / {f4(v['perceptron_cv_acc_20_seeds'][MODELS[1]])}",
                  v['perceptron_is_the_best_classical_pick_units']] for k, v in bs.items()]))
        w('')
    w('Criterion line (10 percent rule at the last stage of each feature set):')
    w('')
    for fs in G.FS:
        c = crit[fs]
        if c['rule_met']:
            w(f'- {FSNAME[fs].capitalize()}: met at stage {c["last_stage"]}. No end value of the grid is the pick in more than 10 percent of the units.')
        else:
            w(f'- {FSNAME[fs].capitalize()}: NOT met at its last stage ({c["last_stage"]}). Still selected in more than 10 percent of the units: '
              f'{pretty("; ".join(c["ends_above_10_percent"]))}. How it stopped: {c["how_it_stopped"]}. The perceptron on the {FSNAME[fs]} is therefore '
              f'still not shown at its best. It is the perceptron pick in {c["share_of_units_where_it_is_the_perceptron_pick"]:.3f} of the units at the '
              f'widest stage; its CV accuracy is {sg(-c["mean_cv_acc_below_the_other_feature_set"])} relative to the other feature set on average.')
    if K >= 1:
        t = d['trend_of_the_perceptron_at_the_last_stage']
        w(f'- Trend of the perceptron at the last stage (stage {K} minus stage {K - 1}, 20 seeds, descriptive): **{d["trend"]}**. '
          + '; '.join(f'{MNAME[m]} test accuracy {sg(t[m]["test_acc_gain_last_stage"])} (unadjusted p {pf(t[m]["p_unadjusted"])}), CV accuracy '
                      f'{sg(t[m]["cv_acc_gain_last_stage"])}' for m in MODELS) + '.')
    w('')
    nz = d['noise_stage0_against_the_comparators_run']
    ch = nz['change_of_the_encoder_mean_of_the_best_classical_model']
    w('Run-to-run noise, to be read beside the lead. Stage 0 is the grid of the comparators run fitted again. On the reduced features the '
      f'test accuracy of the perceptron is the stored one in {nz["reduced_features_units_equal"]} of {d["units"]} units; the largest difference in a unit is '
      f'{f4(nz["reduced_features_units_max_abs_diff_test_acc"])} and the mean absolute difference {f4(nz["reduced_features_units_mean_abs_diff_test_acc"])}. '
      f'On the full embedding it is the stored one in {nz["full_embedding_units_equal"]} of {d["units"]} units (largest difference '
      f'{f4(nz["full_embedding_units_max_abs_diff_test_acc"])}). At the level of the statistic the noise is small: between the two runs the mean test '
      'accuracy of the best classical model changes by '
      + ', '.join(f'{sg(ch[f"{m} s0-19"])} ({MNAME[m]}, 20 seeds)' for m in MODELS) + ' and by at most '
      + f4(max(abs(v) for k, v in ch.items() if 's0-19' not in k)) + ' in a set of ten seeds.')
    w('')
    w('The engineered label is constructed from the quantum kernel geometry and is not a clinical task. No outcome here supports a claim on '
      'real labels, and the run covers one feature map.')
    w('')
    w('## 2. The lead at the widest stage, per encoder and seed set')
    w('')
    w('Mean test accuracy over the five q and the seeds of the set. Lead = quantum SVM minus the best classical model of the enlarged set '
      f'with the perceptron of stage {K}; paired over seeds, exact two-sided sign-flip test, adjusted p = 12 x p.')
    w('')
    rows = []
    for m in MODELS:
        for ss in ['s0-9', 's10-19', 's0-19']:
            x = c_(SK, ss, m, 'best_classical')
            rows.append([MNAME[m], SSNAME[ss], f4(mean(ss, m, 'stored', 'q_svm')), f4(mean(ss, m, CMPLAB, 'mlp')), f4(mean(ss, m, 'stage 0', 'mlp')),
                         f4(mean(ss, m, SK, 'mlp')), f4(mean(ss, m, SK, 'best_classical')), sg(x.delta_mean), pf(x.p_adjusted),
                         f'{int(x.wins)} of {int(x.n_seeds)}', x.reading])
    w(table(['encoder', 'seeds', 'quantum SVM', 'perceptron, comparators grid (stored)', 'perceptron, same grid, this run (stage 0)',
             f'perceptron, widest stage ({K})', 'best classical model with it', 'lead', 'adjusted p', 'seeds ahead', 'reading'], rows))
    w('')
    w('The same against the widened perceptron alone:')
    w('')
    rows = []
    for m in MODELS:
        for ss in ['s0-9', 's10-19', 's0-19']:
            x = c_(SK, ss, m, 'mlp')
            rows.append([MNAME[m], SSNAME[ss], sg(x.delta_mean), pf(x.p_adjusted), f'{int(x.wins)} of {int(x.n_seeds)}', x.reading])
    w(table(['encoder', 'seeds', 'quantum SVM minus perceptron', 'adjusted p', 'seeds ahead', 'reading'], rows))
    w('')
    w('## 3. Every stage (20 seeds per encoder)')
    w('')
    rows = []
    for k in [CMPLAB] + [f'stage {s}' for s in stages]:
        for m in MODELS:
            x = c_(k, 's0-19', m, 'best_classical')
            r1, r2 = c_(k, 's0-9', m, 'best_classical').reading, c_(k, 's10-19', m, 'best_classical').reading
            rows.append([k, MNAME[m], f4(mean('s0-19', m, k, 'pca_mlp')), f4(mean('s0-19', m, k, 'full_mlp')), f4(mean('s0-19', m, k, 'mlp')),
                         f4(mean('s0-19', m, k, 'mlp', 'cv_acc_mean')), f4(mean('s0-19', m, k, 'best_classical')), sg(x.delta_mean),
                         f4(lead[m][k]['ratio_to_the_original_lead']), pf(x.p_adjusted), f'{int(x.wins)} of {int(x.n_seeds)}', f'{r1} / {r2}'])
    w(table(['stage', 'encoder', 'perceptron, reduced features', 'perceptron, full embedding', 'perceptron (pick by CV)', 'its CV accuracy',
             'best classical model', 'lead of the quantum SVM', 'ratio to the original lead', 'adjusted p', 'seeds ahead',
             'reading seeds 0 to 9 / 10 to 19'], rows))
    w('')
    qsvm = ', '.join(MNAME[m] + ' ' + f4(mean('s0-19', m, 'stored', 'q_svm')) for m in MODELS)
    w(f'Quantum SVM (stored): {qsvm}. A feature set that stopped keeps the values of its last stage in the later rows.')
    w('')
    w('## 4. The grid of every stage and how each feature set stopped')
    w('')
    rows = []
    for k in sorted(grids['stages'], key=int):
        for fs in G.FS:
            lists = grids['stages'][k].get(fs)
            if lists is None:
                rows.append([k, FSNAME[fs], 'not run', '', '', '', ''])
                continue
            v = {ax: ', '.join(('(' + G.val_str(ax, x).replace('-', ', ') + ')') if ax == 'net' else (G.val_str(ax, x) if ax == 'pat' else f'{x:g}')
                               for x in G.values(ax, *lists[ax])) for ax in G.AXES}
            rows.append([k, FSNAME[fs], v['net'], v['alpha'], v['lr'], v['pat'], len(G.points(lists))])
    w(table(['stage', 'feature set', 'hidden layers', 'alpha', 'learning rate', 'patience', 'points'], rows))
    w('')
    w('Selection at stage k is over all points of stages 0 to k. Epoch limit 2,000 for the points of stage 0 and 20,000 for every other point.')
    w('')
    for fs in G.FS:
        w(f'- {FSNAME[fs].capitalize()}: {crit[fs]["how_it_stopped"]} (last stage {crit[fs]["last_stage"]}).')
    w('')
    w('## 5. Edge shares per stage (the 10 percent rule)')
    w('')
    w('Share of the 200 units (both encoders, the scope of the rule) whose pick is the smallest or the largest value of the grid of that stage. '
      'In brackets: the share of units in which that end value is strictly better in CV accuracy than every other value of the hyperparameter. '
      'A star marks a share above 0.10 that counts for the rule (alpha = 0 is the bound of the hyperparameter and does not count). The shares per '
      'encoder are in `edge_shares.csv`; the share of every value is in `pick_shares.csv`.')
    w('')
    rows = []
    e0 = es[es.scope == 'both encoders']
    for (st_, fs), g in e0.groupby(['stage', 'feature_set'], sort=False):
        for hp, h in g.groupby('hyperparameter', sort=False):
            cell = {}
            for _, r in h.iterrows():
                s = f'{pretty(r.end_value_of_the_grid)}: {r.share_of_units_with_the_pick_there:.3f}'
                if pd.notna(r.share_of_units_where_it_is_strictly_best_in_cv):
                    s += f' ({r.share_of_units_where_it_is_strictly_best_in_cv:.3f})'
                s += ' *' if r.counts_for_the_rule == 1 else (' (bound)' if r.bound_of_the_hyperparameter == 1 else '')
                cell[r.side] = s
            rows.append([st_, FSNAME[fs], hp, cell['lower'], cell['upper']])
    w(table(['stage', 'feature set', 'hyperparameter', 'lower end: share', 'upper end: share'], rows))
    w('')
    w('## 6. The perceptron\'s own gain per stage (descriptive, unadjusted p, 20 seeds)')
    w('')
    rows = []
    for i in range(1, len(stages)):
        for arm, nm in [('pca_mlp', 'perceptron, reduced features'), ('full_mlp', 'perceptron, full embedding'), ('mlp', 'perceptron (pick by CV)'),
                        ('best_classical', 'best classical model')]:
            for m in MODELS:
                x = g_(arm, f'stage {stages[i]}', f'stage {stages[i - 1]}', 's0-19', m)
                rows.append([f'{stages[i]} minus {stages[i - 1]}', nm, MNAME[m], sg(x.delta_mean), pf(x.p_two_sided), sg(x.cv_acc_gain_mean),
                             f'{int(x.units_higher)} / {int(x.units_equal)} / {int(x.units_lower)}'])
    for arm, nm in [('mlp', 'perceptron (pick by CV)'), ('best_classical', 'best classical model')]:
        for m in MODELS:
            x = g_(arm, SK, CMPLAB, 's0-19', m)
            rows.append([f'{K} minus the comparators run (stored)', nm, MNAME[m], sg(x.delta_mean), pf(x.p_two_sided), sg(x.cv_acc_gain_mean),
                         f'{int(x.units_higher)} / {int(x.units_equal)} / {int(x.units_lower)}'])
    w(table(['stages', 'model', 'encoder', 'test accuracy gain', 'p', 'CV accuracy gain', 'units higher / equal / lower (of 100)'], rows))
    w('')
    w('## 7. How often the perceptron is the pick of the enlarged set')
    w('')
    nb = d['perceptron_is_the_best_classical_pick_units_of_200']
    w(table(['stage', 'units of 200 where the widened perceptron is the best classical pick', 'of them on the full embedding'],
            [[k, v, int(pk[(pk.stage == k) & (pk.scope == 'both encoders') & pk.candidate.str.startswith('full:mlp_')].n_units_picked.sum())]
             for k, v in nb.items()]))
    w('')
    w('The other picks are the tuned RBF SVM on the reduced features (`best_classical_picks.csv`).')
    w('')
    w('## 8. Reproduction of stage 0 and run-to-run noise')
    w('')
    rows = []
    for q, sc in [('row counts (train, test) equal to the stored unit', 'units, both encoders'),
                  ('class share, training rows', 'units, both encoders'),
                  ('test accuracy, quantum SVM refitted at the stored pick', 'units, both encoders'),
                  ('test accuracy, perceptron on the reduced features, stage 0 of this run', 'units, both encoders'),
                  ('CV accuracy, perceptron on the reduced features, stage 0 of this run', 'units, both encoders'),
                  ('pick of the perceptron on the reduced features differs from the stored pick', 'units, both encoders'),
                  ('test accuracy, perceptron on the full embedding, stage 0 of this run', 'units, both encoders'),
                  ('CV accuracy, perceptron on the full embedding, stage 0 of this run', 'units, both encoders'),
                  ('pick of the perceptron on the full embedding differs from the stored pick', 'units, both encoders'),
                  ('test accuracy, best classical model of the enlarged set, stage 0 of this run', 'units, both encoders')] + \
                 [('test accuracy, best classical model, stage 0 of this run', f'seed means (mean over the five q), {m}, {ss}')
                  for m in MODELS for ss in ['s0-9', 's10-19', 's0-19']]:
        x = rp(q, sc)
        rows.append([q, sc, int(x.n), int(x['n_equal_1e-12']), f'{x.max_abs_diff:.2e}', f'{x.mean_abs_diff:.2e}',
                     '' if pd.isna(x.mean_signed_diff_this_run_minus_stored) else f'{x.mean_signed_diff_this_run_minus_stored:+.5f}'])
    w(table(['quantity', 'scope', 'n', 'equal to 1e-12', 'largest absolute difference', 'mean absolute difference', 'mean signed difference (this run minus stored)'], rows))
    w('')
    ft = d['fits']
    ra, rb = rp('fold accuracy of points fitted again at a later stage, reduced features', 'grid points, all stages'), \
        rp('fold accuracy of points fitted again at a later stage, full embedding', 'grid points, all stages')
    w('The perceptron on the reduced features is not deterministic across nodes. Within this run every stage of a unit uses the same stored '
      f'features, and still: of the {int(ra.n)} grid points on the reduced features that were fitted a second time at a later stage (same '
      f'features, same seed, often another node) the largest difference of a fold accuracy is {ra.max_abs_diff:.4f}; for the {int(rb.n)} such '
      f'points on the full embedding it is {rb.max_abs_diff:.4f}. On one node a repeated fit gave the same numbers (smoke test). So the '
      'differences to the comparators run come from the arithmetic of the node as well as from the last digits of the reduced features. The '
      'first value of a point is kept, so the selection of a unit can mix fits from several nodes; this is part of the noise above. '
      + ' '.join(f'{FSNAME[fs].capitalize()}: {ft[fs]["points_in_the_selection_at_the_widest_stage"]} points in the selection at the widest stage, '
                 f'{ft[fs]["cv_fits_failed"]} CV fits failed, {ft[fs]["cv_fits_at_the_epoch_limit"]} CV fits and {ft[fs]["refits_at_the_epoch_limit"]} refits '
                 f'reached their epoch limit, longest CV fit {ft[fs]["largest_number_of_epochs_of_a_cv_fit"]} epochs.' for fs in G.FS)
      + ' The check of one fit per patience against separate fits is in the runbook amendments (smoke test).')
    w('')
    w('## 9. Reading for the paper and limits')
    w('')
    if d['complete']:
        if out == 'LEAD SURVIVES':
            w('Row of the runbook that applies: the lead on engineered labels holds against a perceptron tuned on the widened grid. The numbers of '
              'the comparators run are replaced by the ones of section 2. The words post hoc, engineered labels and one feature map stay.')
        elif out == 'LEAD NARROWS BELOW THE FLOOR':
            w('Row of the runbook that applies: the paper says "ahead of every comparator at less than half of the original lead" and gives the '
              'numbers of section 2.')
        else:
            w('Row of the runbook that applies: the claim "ahead of the best tuned classical model" is withdrawn for the cells named in section 1, '
              'each with its word (tie or behind). Title and abstract do not state an advantage over classical models in general.')
        if not d['criterion_met_for_both_feature_sets']:
            w('')
            w('The criterion line is a second statement beside the outcome: the 10 percent rule was not met for '
              + ' and '.join(f'the {FSNAME[fs]}' for fs in G.FS if not crit[fs]['rule_met'])
              + ', so the outcome holds for the grids of section 4 and the perceptron is not shown at its best there. The trend is in section 1.')
    w('')
    ps_ = os.path.join(a.dir, 'paper_sentence.md')
    if os.path.exists(ps_):
        w('')
        w('Sentence for the paper (written by hand after the result; its numbers are those of sections 1 and 2):')
        w('')
        w('> ' + ' '.join(open(ps_).read().split()))
        w('')
    w('Limits.')
    w('')
    w('- Post hoc. The grids of stages 2 and later depend on the picks of the stage before, by a rule fixed in advance.')
    if K >= 3:
        w('- Stage 3 was run in two parts on the same evening (43 units, then the other 157 from their stored fits; runbook amendments 3 to 5), with '
          'the same grid and the same code. The folder was closed at stage 2 in between, and the stage 2 reading was known when stage 3 was resumed.')
    w('- The ladders are finite: three steps beyond each end of the comparators grid, networks up to (1024, 512) and (512, 256, 128), learning '
      'rate up to 0.1, patience up to 400 epochs, alpha from 0 to 1000.')
    w('- The rule looks at the 200 units of both encoders together; the shares per encoder are in `edge_shares.csv`.')
    w('- Not varied: the activation (ReLU), the optimiser (Adam with its default momentum terms), the batch size (200), the share of rows held out '
      'for early stopping (10 percent), the oversampling of the minority class, and the model family (a fully connected network of scikit-learn).')
    w('- Values far from every often-selected value are not crossed with the new values of a stage (runbook 3.4).')
    w('- The other classical models (RBF SVM, RBF kernel ridge, gradient boosting, random forest, logistic regressions) are the stored ones; '
      'the retuned gradient boosting also sits at edges of its grid in the comparators run and was not widened here.')
    w('- Engineered labels, one feature map (`bsp_r2`), exact statevector kernels, about 1,900 training rows per unit.')
    w('')
    w('## 10. Files')
    w('')
    w('`RUNBOOK.md` (design, rule, amendments), `REPRODUCE.md`, `stage_grids.json` (grid of every stage as ladder positions, pick shares and the '
      'status of each feature set after each stage), `qcp_grid.py`, `qcp_run.py`, `qcp_aggregate.py`, `qcp_readme.py`, the three job scripts, '
      '`jobs_submitted.txt`, `checksums.md5`. Aggregates: `per_seed.csv` (one row per unit: stored references and the pick, CV and test accuracy '
      'of every stage), `stage_means.csv`, `contrasts.csv` (the rule), `gains.csv`, `edge_shares.csv`, `pick_shares.csv`, `profile.csv` (mean of '
      'the best CV accuracy at each value of each hyperparameter), `best_classical_picks.csv`, `reproduction.csv`, `decision.json`. Not tracked: '
      '`parts/` (per unit and stage one row of aggregates; per unit and feature set the CV accuracy of every grid point), `logs/`.')
    w('')
    txt = '\n'.join(L)
    assert chr(0x2014) not in txt
    with open(os.path.join(a.dir, 'README.md'), 'w') as f:
        f.write(txt)
    print(f'wrote README.md ({len(L)} lines)')


if __name__ == '__main__':
    main()
