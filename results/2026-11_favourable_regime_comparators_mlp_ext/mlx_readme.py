#!/usr/bin/env python
"""
mlx_readme.py -- results/2026-11_favourable_regime_comparators_mlp_ext: writes README.md from the aggregates of
this folder (mlx_cost.py, mlx_aggregate.py).  Every number is printed from a table; the sentence for the paper is
read from paper_sentence.md when that file exists.  No git.
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}
SS = {'s0-9': '0 to 9', 's10-19': '10 to 19', 's0-19': '0 to 19'}
FS = {'pca': 'reduced features', 'full': 'full embedding'}


def f4(x):
    return f'{x:+.4f}'


def a4(x):
    return f'{x:.4f}'


def pf(p):
    return f'{p:.4f}' if p >= 0.0001 else f'{p:.1e}'


def net(s):
    return ' and '.join('(' + ', '.join(x.split('-')) + ')' for x in str(s).split(' and ')) if '-' in str(s) else str(s)


def main():
    d = json.load(open(os.path.join(HERE, 'decision.json')))
    c = json.load(open(os.path.join(HERE, 'cost_stage4.json')))
    cost = pd.read_csv(os.path.join(HERE, 'cost_stage4.csv'))
    prof = pd.read_csv(os.path.join(HERE, 'profile_summary.csv'))
    es = pd.read_csv(os.path.join(HERE, 'edge_shares.csv'))
    lead = pd.read_csv(os.path.join(HERE, 'lead_widest_stage.csv'))
    sm = d['smoke_stage3']
    K = d['widest_stage']
    L = []
    w = L.append
    w('# Favourable regime: continuing the perceptron ladder beyond its third stage (post hoc)')
    w('')
    w('20 Nov 2026. Written by `mlx_readme.py` from the aggregates of this folder. Design, extended ladders, rule, stopping clauses and the cost ceiling: '
      '`RUNBOOK.md`. This run is post hoc: it was specified on 20 Nov 2026, after the perceptron ladder of '
      '`results/2026-11_favourable_regime_comparators_mlp` was finished and its results were known.')
    w('')
    w('## 1. Outcome')
    w('')
    w('Question: the stored ladder widened the perceptron grid in three stages and ended with two end values still selected in more than 10 percent of the 200 '
      'units (largest networks 0.295, patience 400 epochs 0.315). Does the lead of the two-repetition quantum SVM hold when the same rule is continued on ladders '
      'extended by three further values (stages 4 to 6 at most)?')
    w('')
    if d['stage4_over_the_ceiling']:
        w(f"**The ladder was not continued. Stage 4, the stage the rule asks for, would need at least {d['stage4_cpu_hours_lower_bound']:,.0f} CPU hours "
          f"(about {d['stage4_cpu_hours_with_profile_epochs']:,.0f} with the epoch counts of the profile), against the ceiling of about "
          f"{d['ceiling_cpu_hours_per_stage']:,.0f} CPU hours per stage that the runbook fixed before the estimate. By clause (e) of the runbook the stage was not run, "
          f"and the ladder stops there. No fit of a widened grid was run in this folder and no result of the stored folder changes.**")
    w('')
    w(f"What the stage would have been (the stored rule applied to the stored stage 3 picks, on the extended ladders): {d['stage4_grid_by_the_rule']}. "
      f"That is {d['stage4_new_points']} new points; all {d['stage4_fits_per_fold']} fits per fold have to be run again from their start to a patience of 800 epochs, "
      'because a stored fit cannot be continued (no weights are stored).')
    w('')
    w(f"The widest stage of the perceptron therefore stays stage {K} of `results/{d['widest_stage_folder']}`. Read there by the unchanged rule of the stored runbook: "
      f"**{d['outcome']}** (the stored outcome). Lead of the quantum SVM over the best classical model of the enlarged set with the perceptron of stage {K}, "
      'over 20 seeds: ' + '; '.join(
          f"{ENC[m]} {f4(d['cells_against_the_best_classical_model'][m + ' s0-19']['lead'])} accuracy ({d['cells_against_the_best_classical_model'][m + ' s0-19']['seeds_ahead']} "
          f"of 20 seeds ahead, adjusted p {pf(d['cells_against_the_best_classical_model'][m + ' s0-19']['p_adjusted'])}; {a4(d['ratio_to_the_original_lead'][m])} of the "
          f"original lead of {f4(d['lead_original_run'][m])})" for m in ENC) + '.')
    w('')
    w('Criterion line (10 percent rule at the last stage of each feature set), unchanged from the stored folder:')
    w('')
    w(f"- Reduced features: NOT met at its last stage ({K}). Still selected in more than 10 percent of the units: "
      + '; '.join(d['ends_above_10_percent_at_the_last_stage_reduced_features'])
      + f". How it stopped in this folder: {d['how_the_ladder_stopped']['reduced features']}. The perceptron on the reduced features is still not shown at its best.")
    w(f"- Full embedding: NOT met at its last stage (1). Still selected in more than 10 percent of the units: "
      + '; '.join(d['ends_above_10_percent_at_the_last_stage_full_embedding'])
      + f". How it stopped: {d['how_the_ladder_stopped']['full embedding']}.")
    w(f"- Trend of the perceptron at stage {K} against the stage before it (stored): {d['stored_trend_of_the_perceptron_at_stage_3']}.")
    w('')
    w(f"Smoke test (stored numbers first): for {sm['units']} units the stage {K} pick was selected again from the stored part files and refitted once. Pick equal to "
      f"the stored pick in {sm['picks_equal']} of {sm['units']} units (largest difference of the CV accuracy {sm['largest_abs_diff_cv_accuracy']:.1e}); test accuracy "
      f"equal to the stored one (to 1e-12) in {sm['test_accuracy_equal_1e-12']} of {sm['units']}, largest difference {sm['largest_abs_diff_test_accuracy']:.4f}. "
      'The stored README reports that the perceptron on the reduced features is not deterministic across nodes (stage 0 against the comparators run: equal in 135 of '
      '200 units), so a difference here would have been inside the stored noise.')
    w('')
    w('The engineered label is constructed from the quantum kernel geometry and is not a clinical task. No outcome here supports a claim on real labels, and the '
      'run covers one feature map.')
    w('')
    w('## 2. The cost of stage 4')
    w('')
    w('CPU hours are allocated CPU hours of 16-CPU jobs, as the stored stage 3 was run. Lower bound: every stored fit run again needs at least its stored epochs '
      'plus 400 (patience 800 instead of 400), with no further improvement of the validation accuracy. With the epochs of the profile: the measured mean number of '
      'further epochs between patience 400 and 800.')
    w('')
    w('| item | fits per fold | CPU hours, lower bound | CPU hours, with the epochs of the profile |')
    w('|---|---|---|---|')
    for _, r in cost.iterrows():
        w(f"| {r['item']} | {int(r.fits_per_fold)} | {r.cpu_hours_lower_bound:,.0f} | {r.cpu_hours_with_profile_epochs:,.0f} |")
    w('')
    w(f"Ceiling fixed in the runbook: about {c['ceiling_cpu_hours']:,.0f} CPU hours per stage. Stage 4 is {c['ratio_lower_bound_to_ceiling']:.1f} times the ceiling at its "
      f"lower bound. Share of the allocated CPU time that the stored stage 3 spent inside fits: {c['share_of_allocated_cpu_time_inside_fits_at_stage3']:.2f} "
      f"({c['units_whose_stage3_ran_in_one_job']} units whose stage 3 ran in one job). Seconds per epoch of the new networks over the largest stored network of the "
      'same shape: ' + ', '.join(f'{net(k)} {v:.2f}' for k, v in c['seconds_per_epoch_ratio_new_over_stored'].items())
      + f". Mean number of further epochs from patience 400 to 800 in the profile: {c['mean_further_epochs_400_to_800_in_the_profile']:.0f}.")
    w('')
    w(f"Profile (before the runbook was fixed; seconds and epochs only, no accuracy kept): {c['profile_fits']} fits to patience 800 on {len(c['profile_units'])} units "
      f"({c['profile_hosts']} nodes), and the largest network of the extended ladder at the longest patience.")
    w('')
    w('| quantity | fits | median | min | max |')
    w('|---|---|---|---|---|')
    for _, r in prof.iterrows():
        mn = '' if pd.isna(r['min']) else f"{r['min']:,.2f}"
        mx = '' if pd.isna(r['max']) else f"{r['max']:,.2f}"
        w(f"| {r.quantity} | {int(r.n_fits)} | {r['median']:,.2f} | {mn} | {mx} |")
    w('')
    w('In the rows "fits at the epoch limit" the median column holds the count; in the row "units and nodes of the profile" it holds the number of units and the '
      'min column the number of nodes.')
    w('')
    w(f'## 3. The lead at the widest stage (stage {K} of the stored folder), per encoder and seed set')
    w('')
    w('Recomputed here from the stored per-unit aggregates; equal to the stored tables. Lead = quantum SVM minus the comparator; paired over seeds, exact two-sided '
      'sign-flip test, adjusted p = 12 x p.')
    w('')
    w('| encoder | seeds | comparator | quantum SVM | comparator | lead | adjusted p | seeds ahead / tied / behind | reading |')
    w('|---|---|---|---|---|---|---|---|---|')
    for m in ENC:
        for ss in SS:
            for comp in ['best classical model with it', 'perceptron at the widest stage', 'best classical model of the comparators run (stored)']:
                x = lead[(lead.model == m) & (lead.seedset == ss) & (lead.comparator == comp)].iloc[0]
                w(f"| {ENC[m]} | {SS[ss]} | {comp} | {a4(x.mean_quantum)} | {a4(x.mean_comparator)} | {f4(x.delta_mean)} | {pf(x.p_adjusted)} | "
                  f"{x.wins} / {x.ties} / {x.losses} | {x.reading} |")
    w('')
    w('## 4. Edge shares at the last stage of each feature set (the 10 percent rule)')
    w('')
    w('Share of the units whose pick is the smallest or the largest value of the grid of the last stage. A star marks a share above 0.10 that counts for the rule '
      '(both encoders; alpha = 0 is the bound of the hyperparameter and does not count).')
    w('')
    w('| feature set | last stage | scope | hyperparameter | side | end value | share | end of the stored ladder | end of the extended ladder |')
    w('|---|---|---|---|---|---|---|---|---|')
    for _, r in es.iterrows():
        star = ' *' if r.counts_for_the_rule == 1 else (' (bound)' if r.bound_of_the_hyperparameter == 1 else '')
        w(f"| {FS[r.feature_set]} | {r.last_stage} | {ENC.get(r.scope, r.scope)} | {r.hyperparameter} | {r.side} | {net(r.end_value_of_the_grid)} | "
          f"{r.share_of_units_with_the_pick_there:.3f}{star} | {'yes' if r.end_of_the_stored_ladder else 'no'} | {'yes' if r.end_of_the_extended_ladder else 'no'} |")
    w('')
    w('## 5. Reading for the paper and limits')
    w('')
    w('Nothing in the paper changes because of this folder. The stored reading stands: the lead holds against the perceptron of the third stage, and the 10 percent '
      'criterion is not met, so the perceptron is not shown at its best. This folder adds one fact: continuing the ladder by one more stage under the same rule '
      'costs more than the ceiling set for it, so the reservation "the retuned perceptron is still at the edge of its grid and may improve" stays open.')
    w('')
    ps = os.path.join(HERE, 'paper_sentence.md')
    if os.path.exists(ps):
        w('Sentence for the paper (written by hand after the result; its numbers are those of the tables above):')
        w('')
        for line in open(ps).read().strip().splitlines():
            w('> ' + line if line.strip() else '>')
        w('')
    w('Limits.')
    w('')
    w('- No fit of a widened grid was run. The cost is an estimate from the stored timings of stage 3 and a profile of a few units; its lower bound does not '
      'depend on the profile.')
    w('- The cost follows from the rule as written: a full factorial grid, and every fit carried again to the longer patience. A cheaper design (fewer points, a '
      'subset of units, or stored weights) would be another experiment and was not run here.')
    w('- The stored trend of the perceptron at stage 3 was flat, which is not evidence that a larger grid would not help.')
    w('- Engineered labels, one feature map (`bsp_r2`), exact statevector kernels, about 1,900 training rows per unit.')
    w('')
    w('## 6. Files')
    w('')
    w('`RUNBOOK.md`, `REPRODUCE.md`, `mlx_grid.py` (extended ladders, the stored rule), `mlx_profile.py` and `mlx_profile.sbatch` (smoke test and profile), '
      '`mlx_cost.py`, `mlx_aggregate.py`, `mlx_readme.py`, `mlx_recount.py` (independent recount, result in `recount.csv`), `mlx_agg.sbatch`, '
      '`jobs_submitted.txt`, `checksums.md5`. Aggregates: `cost_stage4.csv`, `cost_stage4.json`, `profile_summary.csv`, `ladder.json`, `decision.json`, '
      '`edge_shares.csv`, `pick_shares.csv`, `lead_widest_stage.csv`, `smoke_stage3.csv`. Outside git, on the cluster: the timing files of the profile and the '
      'logs under `/orcd/pool/005/sebasmos/qfx_controls/mlp_ext`.')
    w('')
    with open(os.path.join(HERE, 'README.md'), 'w') as f:
        f.write('\n'.join(L))
    print(f'wrote README.md ({len(L)} lines)')


if __name__ == '__main__':
    main()
