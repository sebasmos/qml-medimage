#!/usr/bin/env python
"""
fp_readme.py -- results/2026-11_favourable_regime_fresh_patients: writes README.md from the aggregates of this folder
(fp_draws.py, fp_aggregate.py).  Every number is printed from a table; the sentence for the paper is read from
paper_sentence.md when that file exists.  No git.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO', 'both encoders': 'both encoders'}


def f4(x):
    return f'{x:+.4f}'


def a4(x):
    return f'{x:.4f}'


def pf(p):
    return f'{p:.4f}' if p >= 0.0001 else f'{p:.1e}'


FIRST_OUTCOME = 'LEAD PRESENT ON FRESH PATIENTS AT A SIZE INSIDE THE STORED RANGE'


def clarification(rows):
    """Dated line under the outcome line (added 21 Nov 2026).  The short name of the first outcome of section 5 of the runbook says "inside the stored range" while its
    condition, fixed before the run, is "inside or above"; the line states the position of each encoder.  rows: (encoder, position, mean lead, range low, range high)."""
    pos = ', '.join(f'{e} {p} the stored range (mean lead {f4(float(x))}, range {f4(float(lo))} to {f4(float(hi))})' for e, p, x, lo, hi in rows)
    above = [e for e, p, x, lo, hi in rows if p == 'above']
    s = ('Clarification, 21 Nov 2026 (the outcome line above and `decision.json` are kept as written): the outcome is the first category of section 5 of `RUNBOOK.md`, whose '
         'condition, fixed before the run, is "ahead in both encoders, and in both the mean lead is inside or above the stored range". Its short name says "inside the stored '
         f'range"; the position by encoder (table below and `reference_range.csv`) is: {pos}.')
    if above:
        s += (' Above the range is covered by the same category (the runbook: "If above the range in an encoder, that is said"), so the category is the right one and only '
              f'its short name is loose for {" and ".join(above)}.')
    return s


def main():
    global HERE
    if len(sys.argv) > 2 and sys.argv[1] == '--dir':          # test of the script on tables written to another folder
        HERE = sys.argv[2]
    d = json.load(open(os.path.join(HERE, 'decision.json')))
    cnt = json.load(open(os.path.join(HERE, 'fresh_pool_counts.json')))
    con = pd.read_csv(os.path.join(HERE, 'contrasts.csv')).set_index('model')
    bq = pd.read_csv(os.path.join(HERE, 'by_q.csv'))
    ref = pd.read_csv(os.path.join(HERE, 'reference_range.csv')).set_index('model')
    pk = pd.read_csv(os.path.join(HERE, 'picks.csv'))
    ft = pd.read_csv(os.path.join(HERE, 'fits.csv')).set_index('scope')
    pdw = pd.read_csv(os.path.join(HERE, 'per_draw.csv'))
    sm = pd.read_csv(os.path.join(HERE, 'smoke_reproduction.csv')) if os.path.exists(os.path.join(HERE, 'smoke_reproduction.csv')) else None
    n = d['draws']
    ms = [m for m in ENC if m in con.index]
    L = []
    w = L.append
    w('# Favourable regime: the engineered-label lead on patients outside the 20 stored subsets (post hoc)')
    w('')
    w('20 Nov 2026. Written by `fp_readme.py` from the aggregates of this folder. Draws, candidates, test, outcomes and wording: `RUNBOOK.md`, committed and '
      'pushed before the first production fit. This run is post hoc.')
    w('')
    w('## 1. Outcome')
    w('')
    w(f"Question: does the lead of the two-repetition quantum SVM (`bsp_r2`) on engineered labels hold on patients that the stored analysis never used? {n} draws "
      f"of {cnt['draw_training_rows']:,} training and {cnt['draw_test_rows']} test patients, patient-disjoint from all 20 stored subsets and from each other, "
      f"two encoders, q in 4, 6, 8, 11, 16: {d['units']} of {d['units_expected']} units. Quantum SVM with no iteration cap against the best of "
      f"{len(d['candidates'])} tuned classical candidates per unit.")
    w('')
    w(f"**Outcome by the fixed rule: {d['outcome']}.**")
    if d['outcome'] == FIRST_OUTCOME:
        w('')
        w(clarification([(ENC[m], ref.loc[m].position, ref.loc[m].fresh_lead_mean, ref.loc[m]['mean_of_n_stored_seeds_2.5_percent'],
                          ref.loc[m]['mean_of_n_stored_seeds_97.5_percent']) for m in ms]))
    w('')
    w('| encoder | draws | quantum SVM | best classical model | lead | draws ahead / tied / behind | p | adjusted p (2 x p) | reading | stored lead, 20 seeds | ratio | '
      'stored range for a mean of this many seeds | position |')
    w('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for m in ms:
        r = con.loc[m]
        w(f"| {ENC[m]} | {r.n_draws} | {a4(r.quantum_svm_test_acc_mean)} | {a4(r.best_classical_test_acc_mean)} | {f4(r.lead_mean)} | {r.draws_ahead} / {r.draws_tied} / "
          f"{r.draws_behind} | {pf(r.p_two_sided)} | {pf(r.p_adjusted_two_encoders)} | {r.reading} | {f4(r.stored_lead_20_seeds_after_all_controls)} | "
          f"{r.ratio_to_the_stored_lead:.2f} | {f4(r.stored_range_low)} to {f4(r.stored_range_high)} | {r.position_in_the_stored_range} |")
    w('')
    w(f"The test and what it can show. Exact two-sided paired sign-flip test over the {n} draws, per encoder; the smallest attainable p is "
      f"{pf(2.0 / 2 ** n)}. One map, fixed before these patients were used, is tested on rows its selection never saw, so the adjustment is for the two encoders "
      f"only (2 x p, smallest attainable value {pf(d['smallest_attainable_adjusted_p'])}). With the adjustment of the stored tables (12 x p, for the 12 maps of "
      f"the screen) the smallest attainable value would be {pf(d['smallest_attainable_p_times_12_as_in_the_stored_tables'])}, so by that adjustment no result of "
      f"{n} draws could read \"ahead\"; 12 x p here: " + ', '.join(f"{ENC[m]} {pf(con.loc[m].p_times_12_as_in_the_stored_tables)}" for m in ms) + '.')
    w('')
    w('The lead of each draw (mean over the five q): ' + '; '.join(
        f"{ENC[m]} " + ', '.join(f4(x) for x in pdw[pdw.model == m].sort_values('draw').lead) for m in ms) + '.')
    w('')
    w('What this run does and does not show. It answers one question: whether the lead holds on patients outside the stored subsets. The labels are still '
      'engineered from the quantum kernel (the sign of a function in the span of that kernel on the rows used), which favours the quantum arm by construction; '
      'they are not a clinical task. One feature map. The draws are random samples of the rest of the same pool (same hospital, same source), not another '
      'cohort, and a draw is not built by the selection method of the stored seed files.')
    w('')
    w('## 2. The patients')
    w('')
    w(f"Pool of `results/2026-11_bands_pool`: {cnt['training_pool_rows']:,} training-pool rows and {cnt['test_rows']:,} test rows, one row per patient "
      f"({cnt['patients_in_both_training_pool_and_test']} patients in both parts). The 20 stored subsets of the two encoders hold "
      f"{cnt['stored_patients_union_of_both_encoders']:,} patients (all rows of the seed files). Outside all of them: "
      f"**{cnt['training_pool_rows_outside_all_stored_subsets']:,} training-pool patients and {cnt['test_rows_outside_all_stored_subsets']:,} test patients** "
      f"(the audit reported {cnt['audit_figures']['training']:,} and {cnt['audit_figures']['test']:,}). Patient-disjoint draws of the stored sizes that fit: "
      f"{cnt['disjoint_training_draws_that_fit']} by the training rows, {cnt['disjoint_test_draws_that_fit']} by the test rows "
      f"({cnt['disjoint_draws_that_fit_if_the_partition_of_the_pool_is_ignored']} if the two parts of the pool were pooled); used: {cnt['draws_used']} (the audit "
      f"estimated {cnt['audit_figures']['draws']}). The test rows of the draws are disjoint. Left over: {cnt['training_rows_left_over']:,} training and "
      f"{cnt['test_rows_left_over']:,} test patients.")
    w('')
    c = cnt['checks']
    w(f"Checks on patients: {c['patients_in_the_draws']:,} rows in the draws, {c['distinct_patients_in_the_draws']:,} distinct patients; in a stored subset: "
      f"{c['patients_of_the_draws_in_a_stored_subset']}; shared by two draws: {c['largest_number_of_patients_shared_by_two_draws']}; shared by the training and the "
      f"test rows of a draw: {c['patients_shared_by_training_and_test_rows_of_a_draw']}. The pool holds the embedding of the seed files for a shared image "
      '(largest absolute difference: ' + ', '.join(f"{ENC.get({'medsiglip-448': 'medsiglip-448-v2'}.get(k, k), k)} {v['largest_abs_difference_pool_minus_seed_file']:.1e}"
                                                 for k, v in cnt['pool_embedding_equals_seed_file'].items()) + ').')
    w('')
    w('## 3. The lead by qubit count (descriptive, unadjusted p)')
    w('')
    w('| encoder | q | quantum SVM | best classical model | lead | draws ahead / tied / behind | p | stored lead after all controls |')
    w('|---|---|---|---|---|---|---|---|')
    for _, r in bq.iterrows():
        w(f"| {ENC[r.model]} | {r.q} | {a4(r.quantum_svm_test_acc)} | {a4(r.best_classical_test_acc)} | {f4(r.lead_mean)} | {r.draws_ahead} / {r.draws_tied} / "
          f"{r.draws_behind} | {pf(r.p_two_sided)} | {f4(r.stored_lead_20_seeds_after_all_controls)} |")
    w('')
    w('## 4. The stored range')
    w('')
    w('For each encoder: the means of every subset of as many of the 20 stored seeds as there are draws, and the central 95 percent of these means. The stored '
      'seeds share patients, so this is a yardstick, not a test.')
    w('')
    w('| encoder | subsets | stored per-seed lead, smallest to largest | 2.5 percent | 97.5 percent | mean lead of the draws | position |')
    w('|---|---|---|---|---|---|---|')
    for m in ms:
        r = ref.loc[m]
        w(f"| {ENC[m]} | {int(r.subsets_of_the_20_stored_seeds):,} | {f4(r.stored_seed_lead_min)} to {f4(r.stored_seed_lead_max)} | {f4(r['mean_of_n_stored_seeds_2.5_percent'])} | "
          f"{f4(r['mean_of_n_stored_seeds_97.5_percent'])} | {f4(r.fresh_lead_mean)} | {r.position} |")
    w('')
    w('## 5. The best classical model and the fits')
    w('')
    g = pk[(pk.scope == 'both encoders') & (pk.picked > 0)]
    w(f"Best classical pick (units of {int(pk[pk.scope == 'both encoders'].n_units.max())}): " + '; '.join(f'{r.candidate} {r.picked}' for _, r in g.iterrows()) + '.')
    w('')
    r = ft.loc['both encoders']
    w(f"SVM fits. RBF SVM: {int(r.rbf_cv_fits_at_the_stored_cap):,} of {int(r.rbf_cv_fits):,} CV fits reach the stored cap of 50,000,000 iterations; with no cap "
      f"{int(r.rbf_cv_fits_with_no_cap_not_ended)} did not end within 7,200 seconds (longest fit {r.longest_fit_with_no_cap_seconds:.0f} seconds, "
      f"{int(r.largest_iteration_count_with_no_cap):,} iterations). Quantum SVM: {int(r.q_cv_fits_at_the_stored_cap)} of {int(r.q_cv_fits):,} at the cap, "
      f"{int(r.q_cv_fits_with_no_cap_not_ended)} not ended. Linear SVM: {int(r.lin_cv_fits_at_the_stored_cap)} of {int(r.lin_cv_fits):,}, "
      f"{int(r.lin_cv_fits_with_no_cap_not_ended)} not ended. Fits failed: {int(r.svm_fits_failed)}.")
    w('')
    w(f"Perceptron on the stored stage grids: {int(r.perceptron_reduced_points_in_the_selection):,} points per unit on the reduced features and "
      f"{int(r.perceptron_full_points_in_the_selection)} on the full embedding; CV fits at the epoch limit {int(r.perceptron_cv_fits_at_the_epoch_limit)}, failed "
      f"{int(r.perceptron_cv_fits_failed)}. Its pick on the reduced features is at the largest networks of the grid in {int(r.perceptron_reduced_pick_at_the_largest_networks)} "
      f"and at the longest patience in {int(r.perceptron_reduced_pick_at_patience_400)} of {int(r.n_units)} units, so here too the perceptron is not claimed to be at "
      f"its optimum. Share of class 1 of the engineered label on the training rows: {r.class_share_training_min:.3f} to {r.class_share_training_max:.3f}. "
      f"Degenerate labels: {d['degenerate_units']}.")
    w('')
    if sm is not None:
        w('## 6. Smoke test: the pipeline of this folder on stored subsets, against the stored tables')
        w('')
        w('| candidate | units | CV accuracy equal to stored (1e-12) | largest difference | test accuracy equal to stored (1e-12) | largest difference |')
        w('|---|---|---|---|---|---|')
        for _, r in sm.iterrows():
            te = '' if pd.isna(r.test_max_abs_diff) else f'{int(r.test_equal_1e12)}'
            tm = '' if pd.isna(r.test_max_abs_diff) else f'{r.test_max_abs_diff:.2e}'
            w(f"| {r.quantity} | {r.n_units} | {int(r.cv_equal_1e12)} | {r.cv_max_abs_diff:.2e} | {te} | {tm} |")
        w('')
    w('## 7. Reading for the paper')
    w('')
    ps = os.path.join(HERE, 'paper_sentence.md')
    if os.path.exists(ps):
        w('Sentence for the paper (written by hand after the result, in the wording fixed in section 5 of the runbook; its numbers are those of the tables above):')
        w('')
        for line in open(ps).read().strip().splitlines():
            w('> ' + line if line.strip() else '>')
        w('')
    w('## 8. Files')
    w('')
    w('`RUNBOOK.md`, `REPRODUCE.md`, `fp_draws.py`, `fp_draws.sbatch`, `fp_run.py`, `fp_unit.sbatch`, `fp_aggregate.py`, `fp_readme.py`, `fp_recount.py` '
      '(independent recount, result in `recount.csv`), `fp_agg.sbatch`, `fp_checksums.sh`, `outage_check.py` (check of every output file after the two storage '
      'incidents of the run, runbook amendments 1 to 3), `paper_sentence.md`, `jobs_submitted.txt`, `checksums.md5`. Aggregates: `fresh_pool_counts.json`, '
      '`smoke_reproduction.csv`, `per_unit.csv` (one row per unit, every candidate), `per_draw.csv`, `contrasts.csv`, `by_q.csv`, `reference_range.csv`, `picks.csv`, '
      '`fits.csv`, `decision.json`. Outside git, on the cluster, under `/orcd/pool/005/sebasmos/qfx_controls/fresh_patients`: the row numbers of the draws, the '
      'per-unit features and labels, the part files and the logs; the checksums of the part files are in `parts_checksums.md5`.')
    w('')
    with open(os.path.join(HERE, 'README.md'), 'w') as f:
        f.write('\n'.join(L))
    print(f'wrote README.md ({len(L)} lines)')


if __name__ == '__main__':
    main()
