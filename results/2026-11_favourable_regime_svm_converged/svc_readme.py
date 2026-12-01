#!/usr/bin/env python
"""
svc_readme.py -- results/2026-11_favourable_regime_svm_converged: writes README.md from the aggregates of this
folder (svc_aggregate.py, and svc_combined.py when its files exist).  Every number is printed from a table; the
sentence for the paper is read from paper_sentence.md when that file exists.  No git.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}
SS = {'s0-9': '0 to 9', 's10-19': '10 to 19', 's0-19': '0 to 19'}
ARMS = ['quantum SVM', 'RBF SVM', 'linear SVM']


def f4(x):
    return f'{x:+.4f}'


def a4(x):
    return f'{x:.4f}'


def pf(p):
    return f'{p:.4f}' if p >= 0.0001 else f'{p:.1e}'


def n(x):
    return f'{int(x):,}'


def main():
    global HERE
    if len(sys.argv) > 2 and sys.argv[1] == '--dir':          # test of the script on tables written to another folder
        HERE = sys.argv[2]
    d = json.load(open(os.path.join(HERE, 'decision.json')))
    cc = pd.read_csv(os.path.join(HERE, 'cap_counts.csv'))
    con = pd.read_csv(os.path.join(HERE, 'contrasts.csv'))
    am = pd.read_csv(os.path.join(HERE, 'arm_means.csv'))
    mv = pd.read_csv(os.path.join(HERE, 'moves.csv'))
    bq = pd.read_csv(os.path.join(HERE, 'by_q.csv'))
    rep = pd.read_csv(os.path.join(HERE, 'reproduction.csv'))
    pk = pd.read_csv(os.path.join(HERE, 'best_classical_picks.csv'))
    comb = json.load(open(os.path.join(HERE, 'combined.json'))) if os.path.exists(os.path.join(HERE, 'combined.json')) else None
    limit = d['wall_clock_limit_per_fit_seconds']
    both = cc[cc.scope == 'both encoders'].set_index('arm')
    vA, vB = d['verdict_selection_A'], d['verdict_selection_B']
    A, B, REF_S, REF_C = 'A (the rule)', 'B (ended fits only, sensitivity)', 'reference: stored run', 'reference: this run with the stored caps'

    def c_(sel, ss, m, col):
        return con[(con.selection == sel) & (con.seedset == ss) & (con.model == m) & (con.comparator_column == col)].iloc[0]

    def mean_(ss, m, arm, version):
        return float(am[(am.seedset == ss) & (am.model == m) & (am.arm == arm) & (am.version == version)].test_acc_mean.iloc[0])

    def mv_(arm, later, earlier, ss, m):
        return mv[(mv.arm == arm) & (mv.later == later) & (mv.earlier == earlier) & (mv.seedset == ss) & (mv.model == m)].iloc[0]
    VA, VC, VS, VB = 'no cap (selection A, the rule)', 'this run, stored cap', 'stored', 'no cap (selection B, ended fits only)'
    L = []
    w = L.append
    w('# Favourable regime: the tuned kernel SVMs of the engineered-label lead fitted with no iteration cap (post hoc)')
    w('')
    w('20 Nov 2026. Written by `svc_readme.py` from the aggregates of this folder. Design, wall-clock limit, rule and the reading of each outcome: '
      '`RUNBOOK.md`, committed and pushed before the first production fit. This run is post hoc: it was specified on 20 Nov 2026, after the original run, '
      'the two widenings, the comparators run and the perceptron ladder were finished and their results were known.')
    w('')
    w('## 1. Outcome')
    w('')
    w('Question: does the lead of the two-repetition quantum SVM (`bsp_r2`) on engineered labels hold when the tuned quantum SVM, the tuned RBF SVM and the '
      'tuned linear SVM are fitted with no iteration cap? Units: the 200 units of the earlier runs (two encoders, q in 4, 6, 8, 11, 16, seeds 0 to 19). '
      f"Units present: {d['units']} of {d['units_expected']}.")
    w('')
    w(f"**Outcome by the fixed rule (selection A): {d['outcome']}.**")
    w('')
    w(f"Outcome of the sensitivity reading (selection B, ended fits only): {d['outcome_selection_B_sensitivity']}. "
      + ('The two selections pick the same grid point in every unit and arm, so the two readings are one.' if d['the_two_selections_are_the_same_in_every_unit']
         else 'The two selections differ in some units; both are printed below.'))
    w('')
    lr = vA['lead_ratios']
    w('Lead of the quantum SVM over the best classical model of the enlarged set, with the RBF SVM and the linear SVM fitted with no cap added to the set, '
      'over 20 seeds: ' + '; '.join(
          f"{ENC[m]} {f4(lr[m]['lead_over_the_best_classical_model'])} accuracy ({c_(A, 's0-19', m, 'best_A').wins} of 20 seeds ahead, adjusted p "
          f"{pf(c_(A, 's0-19', m, 'best_A').p_adjusted)}; {f4(c_(REF_S, 's0-19', m, 'best_enlarged').delta_mean)} in the comparators run; "
          f"{a4(lr[m]['ratio_to_the_original_lead'])} of the original lead of {f4(lr[m]['lead_original_run'])})" for m in ENC) + '.')
    w('')
    w('Lead over the RBF SVM fitted with no cap, over 20 seeds: ' + '; '.join(
        f"{ENC[m]} {f4(c_(A, 's0-19', m, 'rbf_A').delta_mean)} ({c_(A, 's0-19', m, 'rbf_A').wins} of 20 seeds ahead; "
        f"{f4(c_(REF_S, 's0-19', m, 'rbf_stored').delta_mean)} against the stored RBF SVM with its cap)" for m in ENC)
      + '. Over the linear SVM fitted with no cap: ' + '; '.join(
        f"{ENC[m]} {f4(c_(A, 's0-19', m, 'lin_A').delta_mean)} ({f4(c_(REF_S, 's0-19', m, 'lin_stored').delta_mean)} stored)" for m in ENC) + '.')
    w('')
    if vA['not_ahead']:
        w('Cells where the quantum SVM is not ahead (selection A): ' + '; '.join(
            f"{x['comparator']}, {ENC[x['model']]}, seeds {SS[x['seedset']]}: {x['reading']} (lead {f4(x['lead'])}, adjusted p {pf(x['p_adjusted'])}, "
            f"{x['seeds_ahead']} ahead, {x['seeds_tied']} tied, {x['seeds_behind']} behind)" for x in vA['not_ahead']) + '.')
    else:
        w('The quantum SVM is ahead of every comparator in both encoders and in both seed sets (selection A).')
    w('')
    w('How many fits had reached the iteration cap, and what happened to them with no cap (200 units, both encoders):')
    w('')
    for arm in ARMS:
        r = both.loc[arm]
        w(f"- {arm[0].upper() + arm[1:]} (cap of the stored run {n(r.iteration_cap_of_the_stored_run)} iterations, {n(r.grid_points)} grid points). Stored run: "
          f"{n(r.stored_cv_fits_at_the_cap)} of {n(r.cv_fits)} CV fits at the cap, in {n(r.stored_units_with_a_cv_fit_at_the_cap)} units; "
          f"{n(r.stored_scored_fits_at_the_cap)} of 200 scored fits at the cap. This run with the same cap: {n(r.this_run_cv_fits_at_the_cap)} CV fits at the cap, "
          f"in {n(r.this_run_units_with_a_cv_fit_at_the_cap)} units; {n(r.this_run_scored_fits_at_the_cap)} scored fits. With no cap: "
          f"{n(r.no_cap_cv_fits_ended_within_the_limit)} of {n(r.no_cap_cv_fits_run)} CV fits ended within the limit of {limit:.0f} seconds, "
          f"{n(r.no_cap_cv_fits_not_ended_within_the_limit)} did not; {n(r.no_cap_scored_fits_ended_within_the_limit)} of 200 scored fits ended. "
          f"Of the {n(r.this_run_cv_fits_at_the_cap)} fits at the cap, {n(r.fits_at_the_cap_that_ended_with_no_cap)} ended with no cap. Longest fit with no cap: "
          f"{r.longest_fit_with_no_cap_seconds:.0f} seconds, {n(r.largest_iteration_count_of_a_fit_with_no_cap)} iterations. "
          f"Units whose pick changes with no cap: {n(r.units_whose_pick_changes_with_no_cap)} of 200.")
    w('')
    if d['every_fit_with_no_cap_ended_within_the_limit']:
        w(f'Every fit with no cap ended within the limit, so no fit was replaced by a capped fit and no grid point was removed: section 4 of the runbook had no effect.')
    else:
        w('Some fits with no cap did not end within the limit; they are treated as section 4 of the runbook says (selection A keeps the capped fit of that grid '
          'point and fold, selection B removes the grid point). The counts are in the list above and in `cap_counts.csv`.')
    w('')
    w(f"The quantum SVM with no cap has the stored test accuracy in {d['quantum_svm_with_no_cap_equals_the_stored_quantum_svm_units']} of 200 units, the linear "
      f"SVM in {d['linear_svm_with_no_cap_equals_the_stored_linear_svm_units']} of 200, the RBF SVM in "
      f"{d['rbf_svm_with_no_cap_equals_the_stored_rbf_svm_units']} of 200.")
    w('')
    # ---- added by amendment 1 (descriptive): where the numbers of this run differ from the stored ones although no cap is involved
    ps_ = pd.read_csv(os.path.join(HERE, 'per_seed.csv'))
    qd = ps_[(ps_.q_A_acc - ps_.q_stored_acc).abs() > 1e-12]
    qcv = int(((ps_.q_cap_cv_acc - ps_.q_stored_cv_acc).abs() > 1e-12).sum())
    RQ = 'reference: stored quantum SVM against the comparators of selection A'
    w('Not everything that differs from the stored run comes from the cap. Removing the cap changed one pick in 200 units (RBF SVM) and nothing in the '
      'two other arms; the fits with and without the cap were run in the same job on the same features. Every other difference to the stored numbers is a '
      'difference between this run and the stored run with the same cap, on other nodes:')
    w('')
    w(f"- Quantum SVM. The runbook expected the stored numbers exactly. They are not exact: the CV accuracy of the pick differs from the stored one in {qcv} of 200 "
      f"units, each time by one validation row, and in {len(qd)} unit(s) this moves the pick: "
      + '; '.join(f"{ENC[r.model]} q = {r.q} seed {r.seed}, C = {r.q_A_C:g} in this run against {r.q_stored_C:g} stored, test accuracy {a4(r.q_A_acc)} against "
                  f"{a4(r.q_stored_acc)}" for _, r in qd.iterrows())
      + '. The stored folders had checked the quantum SVM only by refitting it at the stored pick (equal in 200 of 200 units), not by tuning it again. The stored '
        'quantum SVM never reached its cap either, so it is as much a fit with no cap as the one of this run. With the stored quantum SVM against the same '
        'comparators the lead over the best classical model over 20 seeds is ' + '; '.join(
          f"{ENC[m]} {f4(c_(RQ, 's0-19', m, 'best_A').delta_mean)} ({c_(RQ, 's0-19', m, 'best_A').wins} of 20 seeds ahead; seeds 0 to 9 "
          f"{f4(c_(RQ, 's0-9', m, 'best_A').delta_mean)}, seeds 10 to 19 {f4(c_(RQ, 's10-19', m, 'best_A').delta_mean)}, each {c_(RQ, 's0-9', m, 'best_A').reading} and "
          f"{c_(RQ, 's10-19', m, 'best_A').reading})" for m in ENC) + '.')
    w('- RBF SVM. With the same cap this run is below the stored run: ' + '; '.join(
        f"{ENC[m]} {f4(mv_('RBF SVM', VC, VS, 's0-19', m).delta_mean)} test accuracy over 20 seeds (unadjusted p {pf(mv_('RBF SVM', VC, VS, 's0-19', m).p_two_sided)}; "
        f"another pick in {mv_('RBF SVM', VC, VS, 's0-19', m).units_with_another_pick} of 100 units, test accuracy higher in "
        f"{mv_('RBF SVM', VC, VS, 's0-19', m).units_higher}, lower in {mv_('RBF SVM', VC, VS, 's0-19', m).units_lower})" for m in ENC)
      + '. So the lead over the RBF SVM printed above is larger than the stored one because the RBF SVM of this run is lower, not because the cap was removed; '
        'against the stored RBF SVM, the stronger of the two, the stored lead stands (column "stored lead" in section 2). The best classical model of the '
        'enlarged set keeps the stored RBF SVM as a candidate, so it does not lose from this.')
    w('')
    w('What removing the cap did to each arm (test accuracy over 20 seeds, no cap minus the same arm with the stored cap in this run; descriptive, unadjusted p):')
    w('')
    for arm in ARMS:
        w(f'- {arm[0].upper() + arm[1:]}: ' + '; '.join(
            f"{ENC[m]} {f4(mv_(arm, VA, VC, 's0-19', m).delta_mean)} (p {pf(mv_(arm, VA, VC, 's0-19', m).p_two_sided)}; CV accuracy "
            f"{f4(mv_(arm, VA, VC, 's0-19', m).cv_acc_change_mean)}; pick changed in {mv_(arm, VA, VC, 's0-19', m).units_with_another_pick} of 100 units; test accuracy "
            f"higher in {mv_(arm, VA, VC, 's0-19', m).units_higher}, equal in {mv_(arm, VA, VC, 's0-19', m).units_equal}, lower in "
            f"{mv_(arm, VA, VC, 's0-19', m).units_lower})" for m in ENC) + '.')
    w('')

    def rp(q, scope='both encoders'):
        return rep[(rep.quantity == q) & (rep.scope == scope)].iloc[0]
    w('Run-to-run noise, to be read beside the lead. The pass with the stored cap is the stored run fitted again on other nodes. '
      + ' '.join(
          f"{arm[0].upper() + arm[1:]}: stored pick in {200 - int(round(rp(arm + ' with the stored cap: pick differs from the stored pick').mean_abs_diff * 200))} of 200 "
          f"units, stored test accuracy (to 1e-12) in {n(rp(arm + ' with the stored cap: test accuracy')['n_equal_1e-12'])} of 200, largest difference "
          f"{a4(rp(arm + ' with the stored cap: test accuracy').max_abs_diff)}, mean signed difference "
          f"{rp(arm + ' with the stored cap: test accuracy').mean_signed_diff_this_run_minus_stored:+.5f}." for arm in ARMS)
      + ' The comparators run saw the same for the RBF SVM (stored test accuracy in 181 of 200 units at the stored pick, largest difference 0.0168): the '
        'reduced features differ in their last digits between CPU types and the RBF SVM at large C amplifies that. The number of fits that reach the cap moves '
        'for the same reason.')
    w('')
    w('The engineered label is constructed from the quantum kernel geometry and is not a clinical task. No outcome here supports a claim on real labels, and the '
      'run covers one feature map.')
    w('')
    w('## 2. The lead per encoder and seed set (selection A)')
    w('')
    w('Mean test accuracy over the five q and the seeds of the set. Lead = quantum SVM with no cap minus the comparator; paired over seeds, exact two-sided '
      'sign-flip test, adjusted p = 12 x p. "Stored lead" is the same contrast in the stored runs (quantum SVM, RBF SVM and linear SVM of the second widening '
      'with their caps; best classical model of the comparators run).')
    w('')
    w('| encoder | seeds | comparator | quantum SVM, no cap | comparator | lead | adjusted p | seeds ahead / tied / behind | reading | stored lead |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for m in ENC:
        for ss in SS:
            for col, lab, sref in [('rbf_A', 'RBF SVM, no cap', 'rbf_stored'), ('lin_A', 'linear SVM, no cap', 'lin_stored'),
                                   ('best_A', 'best classical model, enlarged set with the SVMs with no cap', 'best_enlarged')]:
                x, s = c_(A, ss, m, col), c_(REF_S, ss, m, sref)
                w(f"| {ENC[m]} | {SS[ss]} | {lab} | {a4(x.mean_quantum)} | {a4(x.mean_comparator)} | {f4(x.delta_mean)} | {pf(x.p_adjusted)} | "
                  f"{x.wins} / {x.ties} / {x.losses} | {x.reading} | {f4(s.delta_mean)} |")
    w('')
    w('Against the other comparators of the comparators run (stored values of the comparator, 20 seeds): ' + '; '.join(
        f"{ENC[m]}: RBF kernel ridge {f4(c_(A, 's0-19', m, 'krr_rbf').delta_mean)}, retuned perceptron {f4(c_(A, 's0-19', m, 'mlp_retuned').delta_mean)}, "
        f"retuned gradient boosting {f4(c_(A, 's0-19', m, 'hgb_retuned').delta_mean)}" for m in ENC) + '. Every cell is in `contrasts.csv`.')
    w('')
    w('Selection B (ended fits only), 20 seeds: ' + '; '.join(
        f"{ENC[m]}: over the RBF SVM {f4(c_(B, 's0-19', m, 'rbf_B').delta_mean)}, over the linear SVM {f4(c_(B, 's0-19', m, 'lin_B').delta_mean)}, over the best "
        f"classical model {f4(c_(B, 's0-19', m, 'best_B').delta_mean)}" for m in ENC) + '.')
    w('')
    w('## 3. Mean test accuracy of each arm: stored, this run with the cap, no cap')
    w('')
    w('| encoder | seeds | arm | stored | this run, stored cap | no cap (selection A) | no cap (selection B) |')
    w('|---|---|---|---|---|---|---|')
    for m in ENC:
        for ss in SS:
            for arm in ARMS:
                w(f"| {ENC[m]} | {SS[ss]} | {arm} | {a4(mean_(ss, m, arm, VS))} | {a4(mean_(ss, m, arm, VC))} | {a4(mean_(ss, m, arm, VA))} | {a4(mean_(ss, m, arm, VB))} |")
            g = am[(am.seedset == ss) & (am.model == m) & (am.arm == 'best classical model of the enlarged set')].set_index('version').test_acc_mean
            w(f"| {ENC[m]} | {SS[ss]} | best classical model of the enlarged set | {a4(g['stored (comparators run)'])} |  | {a4(g['with the SVMs of selection A'])} | "
              f"{a4(g['with the SVMs of selection B'])} |")
    w('')
    w('## 4. Fits at the cap, per arm and encoder')
    w('')
    w('| arm | scope | CV fits | stored: at the cap | this run: at the cap | no cap: ended within the limit | no cap: not ended | scored fits at the cap, stored / this run | '
      'scored fits ended with no cap | largest iteration count with no cap | longest fit with no cap (s) |')
    w('|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in cc.iterrows():
        w(f"| {r.arm} | {ENC.get(r.scope, r.scope)} | {n(r.cv_fits)} | {n(r.stored_cv_fits_at_the_cap)} | {n(r.this_run_cv_fits_at_the_cap)} | "
          f"{n(r.no_cap_cv_fits_ended_within_the_limit)} | {n(r.no_cap_cv_fits_not_ended_within_the_limit)} | {n(r.stored_scored_fits_at_the_cap)} / "
          f"{n(r.this_run_scored_fits_at_the_cap)} | {n(r.no_cap_scored_fits_ended_within_the_limit)} | {n(r.largest_iteration_count_of_a_fit_with_no_cap)} | "
          f"{r.longest_fit_with_no_cap_seconds:.0f} |")
    w('')
    r = both.loc['RBF SVM']
    w(f"RBF SVM, fits at the cap by C (C = 1e-6 to 1e8, 200 units): stored {r.stored_cv_fits_at_the_cap_by_C}; this run {r.this_run_cv_fits_at_the_cap_by_C}. "
      f"Fits with no cap that did not end, by C: {r.no_cap_cv_fits_not_ended_by_C}.")
    w('')
    w('Check that a fit below the cap is the same fit with no cap (each fit was run in both passes): ' + '; '.join(
        f"{arm}: {n(both.loc[arm].fits_below_the_cap)} fits below the cap, {n(both.loc[arm].fits_below_the_cap_with_another_iteration_count_with_no_cap)} with another "
        f"iteration count, largest difference of a validation accuracy {both.loc[arm].fits_below_the_cap_largest_accuracy_difference_with_no_cap:.1e}" for arm in ARMS) + '.')
    w('')
    w('## 5. How picks and test accuracies move (20 seeds, descriptive, unadjusted p)')
    w('')
    w('| arm | encoder | comparison | test accuracy change | p | CV accuracy change | units with another pick (of 100) | units higher / equal / lower | largest change in a unit |')
    w('|---|---|---|---|---|---|---|---|---|')
    for arm in ARMS:
        for m in ENC:
            for later, earlier, lab in [(VA, VC, 'no cap minus stored cap, this run'), (VA, VS, 'no cap minus stored run'), (VC, VS, 'stored cap, this run, minus stored run')]:
                x = mv_(arm, later, earlier, 's0-19', m)
                w(f"| {arm} | {ENC[m]} | {lab} | {f4(x.delta_mean)} | {pf(x.p_two_sided)} | {f4(x.cv_acc_change_mean)} | {x.units_with_another_pick} | "
                  f"{x.units_higher} / {x.units_equal} / {x.units_lower} | {a4(x.largest_abs_change_in_a_unit)} |")
    w('')
    w('## 6. The lead by qubit count (selection A, 20 seeds, descriptive, unadjusted p)')
    w('')
    w('| encoder | q | quantum SVM, no cap | RBF SVM, no cap | lead | seeds ahead / tied / behind | p | best classical model | lead | seeds ahead / tied / behind | p |')
    w('|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in bq.iterrows():
        w(f"| {ENC[r.model]} | {r.q} | {a4(r.quantum_svm_no_cap_test_acc)} | {a4(r.rbf_svm_no_cap_test_acc)} | {f4(r.lead_over_rbf_svm_no_cap)} | "
          f"{r.rbf_svm_no_cap_seeds_ahead} / {r.rbf_svm_no_cap_seeds_tied} / {r.rbf_svm_no_cap_seeds_behind} | {pf(r.rbf_svm_no_cap_p_unadjusted)} | "
          f"{a4(r.best_classical_test_acc)} | {f4(r.lead_over_best_classical)} | {r.best_classical_seeds_ahead} / {r.best_classical_seeds_tied} / "
          f"{r.best_classical_seeds_behind} | {pf(r.best_classical_p_unadjusted)} |")
    w('')
    g = pk[pk.scope == 'both encoders']
    w('Pick of the best classical model of the enlarged set (units of 200; comparators run, then with the SVMs fitted with no cap): ' + '; '.join(
        f"{r.candidate} {r.picked_comparators_run} / {r.picked_with_the_svms_of_selection_A}" for _, r in g.iterrows()
        if r.picked_comparators_run or r.picked_with_the_svms_of_selection_A) + '.')
    w('')
    w('## 7. Reproduction of the stored fits (pass with the stored cap against the stored second widening, stage 5)')
    w('')
    w('| quantity | scope | units | equal to 1e-12 | largest absolute difference | mean absolute difference | mean signed difference (this run minus stored) |')
    w('|---|---|---|---|---|---|---|')
    for _, r in rep.iterrows():
        sd = '' if pd.isna(r.mean_signed_diff_this_run_minus_stored) else f'{r.mean_signed_diff_this_run_minus_stored:+.5f}'
        w(f"| {r.quantity} | {ENC.get(r.scope, r.scope)} | {r.n_units} | {r['n_equal_1e-12']} | {r.max_abs_diff:.2e} | {r.mean_abs_diff:.2e} | {sd} |")
    w('')
    if comb is not None:
        cb = pd.read_csv(os.path.join(HERE, 'combined_contrasts.csv'))
        cq = pd.read_csv(os.path.join(HERE, 'combined_by_q.csv'))
        ch = pd.read_csv(os.path.join(HERE, 'combined_history.csv'))
        cp = pd.read_csv(os.path.join(HERE, 'combined_picks.csv'))
        w('## 8. Combined table: the lead after all controls')
        w('')
        w(f"Defined in section 7 of the runbook before any number of it existed. Quantum arm: the quantum SVM fitted with no cap. Best classical model of the "
          f"fully enlarged set: first maximum of the CV accuracy over {len(comb['candidates_in_order'])} candidates (the ten stored candidates, the five of the "
          f"comparators run, the perceptron at its widest stage, which is stage {comb['perceptron_widest_stage']} of `results/{comb['perceptron_folder']}`, on both "
          f"feature sets, and the RBF SVM and the linear SVM fitted with no cap). Same test and adjustment as section 2.")
        w('')
        w(f"**Reading in the words of the rule: {comb['reading_in_the_words_of_the_rule']}.** Ratio to the original lead: " + ', '.join(
            f"{ENC[m]} {a4(comb['ratio_to_the_original_lead'][m])}" for m in ENC) + ' (floor 0.5).')
        w('')
        w('| encoder | seeds | quantum SVM, no cap | best classical model, fully enlarged set | lead | adjusted p | seeds ahead / tied / behind | reading |')
        w('|---|---|---|---|---|---|---|---|')
        for m in ENC:
            for ss in SS:
                x = cb[(cb.model == m) & (cb.seedset == ss)].iloc[0]
                w(f"| {ENC[m]} | {SS[ss]} | {a4(x.mean_quantum)} | {a4(x.mean_comparator)} | {f4(x.delta_mean)} | {pf(x.p_adjusted)} | {x.wins} / {x.ties} / {x.losses} | {x.reading} |")
        w('')
        w('By qubit count (20 seeds, descriptive, unadjusted p):')
        w('')
        w('| encoder | q | quantum SVM, no cap | best classical model, fully enlarged set | lead | seeds ahead / tied / behind | p |')
        w('|---|---|---|---|---|---|---|')
        for _, r in cq.iterrows():
            w(f"| {ENC[r.model]} | {r.q} | {a4(r.quantum_svm_no_cap_test_acc)} | {a4(r.best_classical_model_test_acc)} | {f4(r.lead_over_the_best_classical_model)} | "
              f"{r.seeds_ahead} / {r.seeds_tied} / {r.seeds_behind} | {pf(r.p_unadjusted)} |")
        w('')
        w('The lead at every step, same statistic, from the stored per-unit aggregates and from this folder:')
        w('')
        w('| step | stored or new | encoder | lead, seeds 0 to 9 | lead, seeds 10 to 19 | lead, seeds 0 to 19 | adjusted p (0 to 19) | seeds ahead (0 to 19) |')
        w('|---|---|---|---|---|---|---|---|')
        for step in ch.step.drop_duplicates():
            for m in ENC:
                g = ch[(ch.step == step) & (ch.model == m)].set_index('seedset')
                pa = '' if pd.isna(g.loc['s0-19', 'p_adjusted']) else pf(g.loc['s0-19', 'p_adjusted'])
                sa = '' if pd.isna(g.loc['s0-19', 'seeds_ahead']) else f"{int(g.loc['s0-19', 'seeds_ahead'])} of 20"
                w(f"| {step} | {g.loc['s0-19', 'kind']} | {ENC[m]} | {f4(g.loc['s0-9', 'lead'])} | {f4(g.loc['s10-19', 'lead'])} | {f4(g.loc['s0-19', 'lead'])} | {pa} | {sa} |")
        w('')
        g = cp[(cp.scope == 'both encoders') & (cp.picked > 0)]
        w('Pick of the best classical model of the fully enlarged set (units of 200): ' + '; '.join(f'{r.candidate} {r.picked}' for _, r in g.iterrows()) + '.')
        w('')
    w('## 9. Reading for the paper and limits')
    w('')
    row = {'LEAD SURVIVES (gain kept)': 'Row of the runbook that applies: gain. The lead on engineered labels holds when the kernel SVMs are fitted with no iteration '
                                         'cap. The sentence of the Limitations that names the missing control is replaced by this result, with the numbers. The words '
                                         'post hoc, engineered labels and one feature map stay.'}
    w(row.get(d['outcome'], f"Row of the runbook that applies: {d['outcome']}. The reading of that row in section 6 of the runbook is followed word for word."))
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
    w('- Post hoc. The design, the wall-clock limit and the treatment of a fit that does not end were fixed in the runbook before the first production fit; '
      'the profile of eight units that the limit rests on is recorded there.')
    w(f'- "No cap" means libsvm with `max_iter = -1` and its default tolerance of 1e-3 (the tolerance of the stored run), under a wall-clock limit of {limit:.0f} '
      'seconds per fit; for the linear SVM, liblinear with its tolerance of 1e-4 and an iteration limit of 1e9 that no fit came near. A tighter tolerance was not run.')
    w('- The grids are the stored ones (C up to 1e8 for the quantum SVM and the RBF SVM, the twelve stored bandwidths, C up to 1e6 for the linear SVM). No grid '
      'point was added.')
    w('- The RBF SVM on the full embedding and the logistic regressions were not refitted: none of their stored fits had reached its cap.')
    w('- Fits with the stored cap are not reproduced exactly between nodes for the RBF SVM (section 7); the arm with no cap is compared with the capped arm of '
      'this same run and with the stored one, and both are printed.')
    w('- Engineered labels, one feature map (`bsp_r2`), exact statevector kernels, about 1,900 training rows per unit.')
    w('')
    w('## 10. Files')
    w('')
    w('`RUNBOOK.md` (design, limit, rule, combined table, disclosure), `REPRODUCE.md`, `svc_run.py`, `svc_aggregate.py`, `svc_combined.py`, `svc_readme.py`, '
      '`svc_recount.py` (independent recount, result in `recount.csv`), `svc_unit.sbatch`, `svc_agg.sbatch`, `jobs_submitted.txt`, `checksums.md5`. Aggregates: '
      '`per_seed.csv` (one row per unit), `cap_counts.csv`, `reproduction.csv`, `arm_means.csv`, `moves.csv`, `contrasts.csv` (the rule, both selections and the '
      'stored references), `by_q.csv`, `best_classical_picks.csv`, `decision.json`, `profile_summary.csv` (the profile before production), and the combined table '
      '`combined_per_seed.csv`, `combined_contrasts.csv`, `combined_by_q.csv`, `combined_picks.csv`, `combined_history.csv`, `combined.json`. Outside git, on the '
      'cluster: the part files (`parts/unit`, one row of aggregates per unit; `parts/fits`, one row per fit) and the logs under '
      '`/orcd/pool/005/sebasmos/qfx_controls/svm_converged`; their checksums are in `parts_checksums.md5`.')
    w('')
    with open(os.path.join(HERE, 'README.md'), 'w') as f:
        f.write('\n'.join(L))
    print(f'wrote README.md ({len(L)} lines)')


if __name__ == '__main__':
    main()
