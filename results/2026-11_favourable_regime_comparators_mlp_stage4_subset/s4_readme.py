#!/usr/bin/env python
"""
s4_readme.py -- results/2026-11_favourable_regime_comparators_mlp_stage4_subset: writes README.md from the aggregates
of this folder (s4_aggregate.py).  Every number is printed from a table; the sentence for the paper is read from
paper_sentence.md when that file exists.  No git.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO', 'both encoders': 'both encoders'}
N19, N20, NDIFF = '19 candidates (stage-3 perceptron)', '20 candidates (stage-4 perceptron added)', '20 minus 19 candidates'


def f4(x):
    return f'{x:+.4f}'


def a4(x):
    return f'{x:.4f}'


def net(s):
    return ' and '.join('(' + ', '.join(x.split('-')) + ')' for x in str(s).split(' and ')) if '-' in str(s) else str(s)


def end(x):
    # an entry of the lists of grid ends in decision.json: 'name: value, share s'
    name, rest = str(x).split(': ', 1)
    val, share = rest.rsplit(', share ', 1)
    return f'{name}: {net(val)}, share {share}'


def main():
    global HERE
    if len(sys.argv) > 2 and sys.argv[1] == '--dir':          # test of the script on tables written to another folder
        HERE = sys.argv[2]
    d = json.load(open(os.path.join(HERE, 'decision.json')))
    pc = pd.read_csv(os.path.join(HERE, 'perceptron_change.csv'))
    es = pd.read_csv(os.path.join(HERE, 'edge_shares.csv'))
    ld = pd.read_csv(os.path.join(HERE, 'lead.csv'))
    sm = d['smoke_stage3']

    def l_(scope, name):
        return ld[(ld.scope == scope) & (ld.lead_over_the_best_classical_model_of == name)].iloc[0]

    def p_(scope, q):
        return pc[(pc.scope == scope) & pc.quantity.str.contains(q)].iloc[0]
    L = []
    w = L.append
    w('# Favourable regime: stage 4 of the perceptron ladder on a fixed fifth of the units (post hoc)')
    w('')
    w('21 Nov 2026. Written by `s4_readme.py` from the aggregates of this folder. Units, stage, what is reported, the escalation rule and the wording of '
      'both branches: `RUNBOOK.md`, committed and pushed before the first production fit. This run is post hoc.')
    w('')
    w('## 1. Outcome')
    w('')
    w('Stage 4 of the perceptron ladder, exactly as the widening rule defines it (2,268 grid points per unit, networks up to (1280, 640) and (640, 320, 160), '
      'patience up to 800 epochs, every fit from its start), was run on 40 of the 200 units: both encoders, q in 4, 6, 8, 11, 16, seeds 0, 1, 10 and 11, fixed '
      'in advance by position. The stage is too costly for all 200 units under the ceiling of the extension folder (at least 14,485 CPU hours against about 3,000).')
    w('')
    if d['escalate_to_all_200_units']:
        w('**Escalation rule: triggered.** For at least one encoder the lead with the stage-4 perceptron among the candidates is below 0.75 of the lead with the '
          'stage-3 perceptron on the same units (' + ', '.join(f"{ENC[m]} {d['ratio_20_over_19'][m]:.3f}" for m in d['ratio_20_over_19'])
          + '). By section 5 of the runbook stage 4 has to be run on all 200 units regardless of the cost ceiling; the numbers below are the first 40 units.')
    else:
        w('**Escalation rule: not triggered, the subset is the reported result.** Ratio of the lead with the stage-4 perceptron among the candidates to the lead '
          'with the stage-3 perceptron, on the same units: ' + ', '.join(f"{ENC[m]} {d['ratio_20_over_19'][m]:.3f}" for m in d['ratio_20_over_19'])
          + f" (stage 4 on all 200 units only below {d['ratio_floor']}).")
    w('')
    w('Lead of the quantum SVM fitted with no iteration cap over the best classical model, on the 40 units (mean over the four seeds of the mean over the five q; '
      '95 percent t interval over the four seeds):')
    w('')
    w('| scope | units | lead, 19 candidates (stage-3 perceptron) | lead, 20 candidates (stage-4 perceptron added) | change | seeds ahead with 20 candidates | '
      'lead on all 200 units, 19 candidates |')
    w('|---|---|---|---|---|---|---|')
    for scope in ENC:
        a_, b_, c_ = l_(scope, N19), l_(scope, N20), l_(scope, NDIFF)
        w(f"| {ENC[scope]} | {a_.n_units} | {f4(a_['mean'])} ({f4(a_.ci95_low)} to {f4(a_.ci95_high)}) | {f4(b_['mean'])} ({f4(b_.ci95_low)} to {f4(b_.ci95_high)}) | "
          f"{f4(c_['mean'])} ({f4(c_.ci95_low)} to {f4(c_.ci95_high)}) | {b_.seeds_above_zero} of {b_.n_seeds} | {f4(a_.lead_on_all_200_units_with_19_candidates)} |")
    w('')
    w('What the stage did to the perceptron itself (reduced features, stage 4 minus stage 3; exact sign-flip p over four seeds, unadjusted, smallest attainable '
      'value 0.125):')
    w('')
    w('| scope | quantity | stage 3 | stage 4 | change | 95 percent interval | p | units with another pick | units higher / equal / lower |')
    w('|---|---|---|---|---|---|---|---|---|')
    for scope in ENC:
        for q in ['CV accuracy', 'test accuracy']:
            r = p_(scope, q)
            w(f"| {ENC[scope]} | {q} | {a4(r.stage3_mean)} | {a4(r.stage4_mean)} | {f4(r['mean'])} | {f4(r.ci95_low)} to {f4(r.ci95_high)} | {r.p_sign_flip_unadjusted:.3f} | "
              f"{r.units_with_another_pick} of {r.n_units} | {r.units_higher} / {r.units_equal} / {r.units_lower} |")
    w('')
    up, lo = d['upper_ends_of_the_stage_4_grid_above_10_percent_of_the_40_units'], d['lower_ends_of_the_stage_4_grid_above_10_percent_of_the_40_units']
    if up:
        w('Grid ends. Upper end values of the stage 4 grid that are still the pick in more than 10 percent of the 40 units: ' + '; '.join(end(x) for x in up)
          + '. **The perceptron is still not claimed to be tuned to its optimum.**')
    else:
        w('Grid ends. No upper end value of the stage 4 grid is the pick in more than 10 percent of the 40 units. The widening rule is defined on all 200 units and '
          'was evaluated here on a fifth of them, so this is not a claim that the perceptron is at its optimum on all units.')
    if lo:
        w('Lower end values above 10 percent: ' + '; '.join(end(x) for x in lo) + '.')
    w('')
    w(f"The stage-4 perceptron is the best classical pick in {d['units_where_the_stage4_perceptron_is_the_best_classical_pick']} of 40 units; the pick of the "
      f"perceptron changed in {d['units_with_another_pick_at_stage_4']} of 40 units ({d['points_in_the_selection_at_stage_4']:,} points in the selection of a unit).")
    w('')
    w('Limits of a subset. Four seeds per encoder cannot carry a significance test (smallest two-sided p 0.125), so the intervals are the result and the p values '
      'are a description. The units share images across seeds as the stored seed sets do. Post hoc; the labels are engineered from the quantum kernel and are not a '
      'clinical task; one feature map.')
    w('')
    w(f"Smoke test (stored numbers first): for {sm['units']} units the stage 3 pick was selected again from the stored part files and refitted once: pick equal to "
      f"the stored pick in {sm['picks_equal']} of {sm['units']}, test accuracy equal to the stored one (to 1e-12) in {sm['test_accuracy_equal_1e-12']} of "
      f"{sm['units']}, largest difference {sm['largest_abs_diff_test_accuracy']:.4f}.")
    w('')
    w('## 2. Edge shares (share of the units whose pick is an end value of the grid)')
    w('')
    w('A star marks a share above 0.10 (alpha = 0 is the bound of the hyperparameter and does not count). On 40 units the shares are a description; the rule is '
      'defined on all 200 units.')
    w('')
    w('| set | units | hyperparameter | lower end: share | upper end: share |')
    w('|---|---|---|---|---|')
    for s_ in es.set.drop_duplicates():
        for hp in es.hyperparameter.drop_duplicates():
            g = es[(es.set == s_) & (es.hyperparameter == hp)].set_index('side')
            cell = lambda r: f"{net(r.end_value_of_the_grid)}: {r.share_of_units_with_the_pick_there:.3f}" + (' *' if r.above_10_percent else (' (bound)' if r.bound_of_the_hyperparameter else ''))
            w(f"| {s_.replace('medsiglip-448-v2', 'MedSigLIP').replace('rad-dino', 'RAD-DINO')} | {g.loc['lower'].n_units} | {hp} | {cell(g.loc['lower'])} | {cell(g.loc['upper'])} |")
    w('')
    w('The share of every value is in `pick_shares.csv`.')
    w('')
    w('## 3. Fits and cost')
    w('')
    f_ = d['fits']
    w(f"CV fits at the epoch limit of 20,000: {f_['cv_fits_at_the_epoch_limit']}; CV fits failed: {f_['cv_fits_failed']}; refits at the epoch limit: "
      f"{f_['refits_at_the_epoch_limit']}; longest CV fit {f_['largest_number_of_epochs_of_a_cv_fit']:,} epochs. Stored points fitted again for the longer patience: "
      f"{f_['stored_points_fitted_again']:,}; largest difference of a fold accuracy against the stored value {f_['largest_difference_of_a_fold_accuracy_of_a_stored_point_fitted_again']:.4f} "
      f"(the perceptron on the reduced features is not deterministic across nodes; the stored value is kept). {d['hosts']} nodes. Wall time of the last job of each "
      f"unit, summed: {d['stage_hours_on_16_cpus_last_job_of_each_unit']:.0f} hours of 16 CPUs (a unit that was requeued counts its last part only).")
    w('')
    w('## 4. Reading for the paper')
    w('')
    ps = os.path.join(HERE, 'paper_sentence.md')
    if os.path.exists(ps):
        w('Sentence for the paper (written by hand after the result, in the wording fixed in section 6 of the runbook; its numbers are those of the tables above):')
        w('')
        for line in open(ps).read().strip().splitlines():
            w('> ' + line if line.strip() else '>')
        w('')
    w('## 5. Files')
    w('')
    w('`RUNBOOK.md`, `REPRODUCE.md`, `s4_run.py` (wrapper around the stored `qcp_run.py`), `s4_unit.sbatch`, `s4_aggregate.py`, `s4_readme.py`, `s4_recount.py` '
      '(independent recount, result in `recount.csv`), `s4_agg.sbatch`, `s4_checksums.sh`, `outage_check.py` (check of every output file after the two storage '
      'incidents of the run, runbook amendments 1 to 3), `paper_sentence.md`, `jobs_submitted.txt`, `checksums.md5`. Aggregates: `per_unit.csv` (one row per unit), '
      '`perceptron_change.csv`, `edge_shares.csv`, `pick_shares.csv`, `lead.csv`, `smoke_stage3.csv`, `decision.json`. Outside git, on the cluster: the part '
      'files (`parts/unit`, `parts/cv`) and the logs under `/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4`; their checksums are in `parts_checksums.md5`.')
    w('')
    with open(os.path.join(HERE, 'README.md'), 'w') as f:
        f.write('\n'.join(L))
    print(f'wrote README.md ({len(L)} lines)')


if __name__ == '__main__':
    main()
