#!/usr/bin/env python
"""
qrp_readme.py -- results/2026-11_candidate_leads_new_data: README.md and paper_sentence.md from the tables of this folder.

  python qrp_readme.py

Every number is read from a tracked table (qrp_cells.csv, qrp_family_test.csv, qrp_picks_summary.csv,
qrp_other_comparators.csv, qrp_pool_counts.json, qrp_pipeline_check.csv, qrp_aggregator_check.csv, qrp_summary.json).
Free text that is not a number of a table comes from three files of this folder that are written by hand and included
as they are: notes_run.md, notes_review.md, notes_deviations.md.
"""
import json
import os

import numpy as np
import pandas as pd

import qrp_common as Q

H = Q.HERE
ENC = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO', 'none (descriptors)': 'none (descriptors)'}


def f(x, d=4, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ''
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def fp(p):
    if p is None or not np.isfinite(p):
        return ''
    return f'{p:.4f}' if p >= 0.0001 else f'{p:.1e}'


def md(header, rows):
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]


def note(name):
    p = os.path.join(H, name)
    return open(p).read().strip() if os.path.exists(p) else ''


def counts_of(s, keys):
    v = s.value_counts().to_dict()
    return ', '.join(f'{k} {v.get(k, 0)}' for k in keys)


def atb(r, suf=''):
    return f"{int(r['draws_ahead' + suf])} / {int(r['draws_tied' + suf])} / {int(r['draws_behind' + suf])}"


def band_text(r):
    if r.interval_inside_the_band == 'no band defined':
        return f'no band defined by the source; inside 0.01: {r["interval_inside_0.01"]}'
    return f'{r.interval_inside_the_band} (band {r.equivalence_band:g})'


def main():
    cells = pd.read_csv(os.path.join(H, 'qrp_cells.csv'))
    fam = pd.read_csv(os.path.join(H, 'qrp_family_test.csv'))
    picks = pd.read_csv(os.path.join(H, 'qrp_picks_summary.csv'))
    other = pd.read_csv(os.path.join(H, 'qrp_other_comparators.csv'))
    c = json.load(open(os.path.join(H, 'qrp_pool_counts.json')))
    summ = json.load(open(os.path.join(H, 'qrp_summary.json')))
    chk = pd.read_csv(os.path.join(H, 'qrp_pipeline_check.csv'))
    agg = pd.read_csv(os.path.join(H, 'qrp_aggregator_check.csv'))
    census = pd.read_csv(Q.CENSUS)
    R = {name: cells[cells.reading == name].set_index('no') for name in cells.reading.unique()}
    A, At, As = R['A primary'], R.get('A training rows only'), R.get('A stored-size construction')
    B, Bt, Bc = R['B primary'], R.get('B training rows only'), R.get('B approximate, 20 draws')
    Pb, Pt = R['public primary'], R.get('public training rows only')
    ft = fam[fam.reading == 'B primary'].set_index('weighting')
    f1_, f2_ = ft.loc['equal weight per cell'], ft.loc['one entry per distinct arm, label and encoder']
    nA, nB = int(A.n_draws.max()), int(B.n_draws.max())
    VK = ['replicated', 'contradicted', 'not replicated']
    WK = ['ahead on new patients (unadjusted)', 'behind on new patients (unadjusted)', 'not separated']
    L = ['# The 16 candidate cells of the census on new data', '',
         'Written by `qrp_readme.py` from the tables of this folder. Cells, families, data, arms, tests and what is stated for each family: `PREREGISTRATION.md`, committed and pushed before the first fit on new data. Deviations from it: section 8. No sequential testing was used: every draw was run, and the tests were computed once, when every unit was present.', '',
         '## 1. Outcome', '',
         'Question: the census of stored contrasts lists 16 cells in which a quantum or hybrid kernel is ahead of the strongest classical comparator of its cell on real or public labels, none of them ever tested on data that the stored fits had not used. Does each of them hold on new data?', '']
    # ---- family A
    L += [f'**Family A, small training sets (cells 1 to 4; {nA} patient-disjoint draws of new patients, each with {int(c["draw_sets"]["A20"]["test_rows"])} test patients and a training block of {int(c["draw_sets"]["A20"]["training_rows"])} patients from which the source code draws its 100 or 200 labelled rows): '
          f'{counts_of(A.verdict, VK)}.** Holm over the four cells; smallest reachable adjusted p {fp(float(A.smallest_reachable_p_holm_one_sided.iloc[0]))} one-sided. '
          + ' '.join(f'Cell {no}: `{r.arm}` against `{r.comparator}` ({ENC[r.encoder]}, {r.labelled_training_rows} labelled rows, {r.metric.upper()}): difference {f(r.mean_difference)} (stored {f(r.stored_lead)}, share {f(r.share_of_stored_lead, 2)}), '
                     f'ahead in {int(r.draws_ahead)} of {int(r.n_draws)} draws, Holm-adjusted one-sided p {fp(r.p_holm_one_sided)}: {r.verdict}.' for no, r in A.iterrows()), '']
    # ---- family B
    L += [f'**Family B, stored-size cells (10 cells; {nB} patient-disjoint draws of 1,896 training and 237 test patients). No verdict is given for a single cell of this family: with {nB} draws the smallest Holm-adjusted p of the family is '
          f'{fp(float(B.smallest_reachable_p_holm_one_sided.iloc[0]))} one-sided, so no Holm-level rule can be met, and the word "replicated" is not used for these cells. Two statements were fixed instead.**', '',
          f'- Family test (one test, one-sided at 0.05): per draw, the mean over the 10 cells of the difference on the new draw divided by the stored lead of the cell. Mean share of the stored lead that carries over: {f(f1_.mean_share_of_stored_lead, 2)} '
          f'(95 percent Student t interval {f(f1_.t95_lo, 2)} to {f(f1_.t95_hi, 2)}; share by draw: {f1_.share_by_draw}); above 0 in {int(f1_.draws_with_a_share_above_0)} of {int(f1_.draws)} draws; exact sign-flip p = {fp(f1_.p_one_sided)} one-sided '
          f'(smallest possible {fp(f1_.smallest_reachable_p_one_sided)}). **Statement: {f1_.statement}.** Sensitivity with one entry per distinct arm, label and encoder ({int(f2_.entries)} entries): mean share {f(f2_.mean_share_of_stored_lead, 2)}, p = {fp(f2_.p_one_sided)}: {f2_.statement}.',
          f'- Per cell, descriptive and unadjusted: {counts_of(B.word, WK)}. With no true difference, {f(float(B.cells_expected_ahead_by_chance.iloc[0]), 2, False)} of the 10 cells are expected to read "ahead" and {f(float(B.cells_expected_behind_by_chance.iloc[0]), 2, False)} to read "behind" by chance alone. '
          f'The arm is ahead on the mean in {int((B.mean_difference > 0).sum())} of 10 cells and ahead in every draw in {int((B.draws_ahead == B.n_draws).sum())}; the share of the stored lead per cell lies between {f(float(B.share_of_stored_lead.min()), 2)} and {f(float(B.share_of_stored_lead.max()), 2)} (median {f(float(B.share_of_stored_lead.median()), 2)}).', '']
    # ---- public
    L += [f'**Public cells (2, DYRK1A), 100 new splits of the same data (split seeds 1000 to 1099; not new data): {counts_of(Pb.verdict, VK)}.** '
          + ' '.join(f'Cell {no}: `{r.arm}` against `{r.comparator}`, difference {f(r.mean_difference)} AUC (stored {f(r.stored_lead)}), ahead in {int(r.draws_ahead)} of {int(r.n_draws)} splits, Holm-adjusted one-sided p {fp(r.p_holm_one_sided)}: {r.verdict}.' for no, r in Pb.iterrows()), '']
    # ---- secondary readings in one paragraph
    sec = []
    if At is not None:
        sec.append(f'Family A with every preprocessing step fitted on the training rows only: {counts_of(At.verdict, VK)}.')
    if As is not None:
        sec.append(f'Family A on the {int(As.n_draws.max())} stored-size draws with the exact stored construction (descriptive, no verdict): {counts_of(As.word, WK)}; ahead on the mean in {int((As.mean_difference > 0).sum())} of 4.')
    if Bt is not None:
        g = fam[(fam.reading == 'B training rows only') & (fam.weighting == 'equal weight per cell')].iloc[0]
        sec.append(f'Family B with every preprocessing step fitted on the training rows only: mean share {f(g.mean_share_of_stored_lead, 2)}, p = {fp(g.p_one_sided)} ({g.statement}); per cell {counts_of(Bt.word, WK)}.')
    if Bc is not None:
        g = fam[(fam.reading == 'B approximate, 20 draws') & (fam.weighting == 'equal weight per cell')].iloc[0]
        sec.append(f'Family B, approximate reading on 20 draws whose test sets are patient-disjoint and whose training sets share patients (on average {c["checks_by_draw_set"]["C20"]["patients_shared_by_two_training_sets_mean"]:.0f} of 1,896 between two draws): '
                   f'standing after Holm over the 10 cells: {counts_of(Bc.standing_two_sided_holm, ["ahead", "tie", "behind"])}; mean share {f(g.mean_share_of_stored_lead, 2)}, p = {fp(g.p_one_sided)}. Shared training patients make these p-values approximate and, if anything, too favourable. No verdict rests on this reading.')
    if Pt is not None:
        sec.append(f'Public cells with every preprocessing step fitted on the training rows only: {counts_of(Pt.verdict, VK)}.')
    L += ['Secondary readings (no verdict of a primary reading rests on them). ' + ' '.join(sec), '']
    # ---- table 1
    L += ['### The 16 cells, primary reading of each family (preprocessing as stored)', '',
          'Difference = arm minus comparator of the stored lead, mean over the draws of the mean over the units the cell is pooled over. Interval: 95 percent Student t over the draws. p: paired sign-flip test over the draws (exact; 200,000 random sign patterns for the public cells). Holm inside the family. '
          'Word: ahead if the difference is above 0 and the unadjusted one-sided p is below 0.05, behind if it is below 0 and the unadjusted two-sided p is below 0.05, otherwise not separated. Band: whether the 90 percent interval of the difference lies inside the equivalence band of the source for the metric.', '']
    hdr = ['No', 'Family', 'Label', 'Encoder', 'Cell', 'Metric', 'Arm', 'Comparator', 'Draws', 'Arm', 'Comparator', 'Difference', '95 percent interval', 'Stored lead (seeds)', 'Share of stored lead', 'Ahead / tied / behind', 'p one-sided', 'Holm p one-sided', 'Word (unadjusted)', 'Verdict', 'Interval inside the equivalence band']
    rows = []
    P1 = pd.concat([A, B, Pb]).sort_index()
    for no, r in P1.iterrows():
        rows.append([no, r.family.split(' ')[0], r.label, ENC.get(r.encoder, r.encoder), r.cell, r.metric, f'`{r.arm}`', f'`{r.comparator}`', int(r.n_draws), f(r.arm_mean, 4, False), f(r.comparator_mean, 4, False), f(r.mean_difference),
                     f'{f(r.t95_lo)} to {f(r.t95_hi)}', f'{f(r.stored_lead)} ({int(r.stored_seeds)})', f(r.share_of_stored_lead, 2), atb(r), fp(r.p_one_sided), fp(r.p_holm_one_sided), r.word,
                     r.verdict if r.verdict in VK else 'none (family test above)', band_text(r)])
    L += md(hdr, rows) + ['']
    # ---- table 2
    L += ['### The same cells against the strongest comparator of the cell, and the secondary readings', '',
          'Strongest comparator: the one the census names for the cell (the comparator of the lead in 14 cells; another one in cells 5 and 13). Training rows only: the MinMax scaling fitted on the training rows only, same draws. '
          'Other reading: for family A the 7 stored-size draws with the exact stored construction; for family B the approximate reading on 20 draws (Holm over the 10 cells).', '']
    hdr = ['No', 'Strongest comparator', 'Difference', 'Ahead / tied / behind', 'p one-sided', 'Word', 'Verdict', 'Training rows only: difference', 'p one-sided', 'Holm p one-sided', 'Word', 'Other reading: draws', 'Difference', 'Ahead / tied / behind', 'p one-sided', 'Holm p one-sided', 'Word']
    rows = []
    for no, r in P1.iterrows():
        row = [no, f'`{r.strongest_comparator}`', f(r.mean_difference_strongest), atb(r, '_strongest'), fp(r.p_one_sided_strongest), r.word_strongest, r.verdict_against_strongest if r.verdict_against_strongest in VK else 'none']
        t = next((x.loc[no] for x in (At, Bt, Pt) if x is not None and no in x.index), None)
        row += [f(t.mean_difference), fp(t.p_one_sided), fp(t.p_holm_one_sided), t.word] if t is not None else ['', '', '', '']
        o = next((x.loc[no] for x in (As, Bc) if x is not None and no in x.index), None)
        row += [int(o.n_draws), f(o.mean_difference), atb(o), fp(o.p_one_sided), fp(o.p_holm_one_sided), o.word] if o is not None else ['', '', '', '', '', '']
        rows.append(row)
    L += md(hdr, rows) + ['']
    L += ['### The family test of family B in every reading (`qrp_family_test.csv`)', '']
    L += md(['Reading', 'Weighting', 'Entries', 'Draws', 'Mean share of the stored lead', '95 percent interval', 'Draws with a share above 0', 'p one-sided', 'Statement'],
            [[r.reading + ('' if r.role == 'primary' else f' ({r.role})'), r.weighting, int(r.entries), int(r.draws), f(r.mean_share_of_stored_lead, 2), f'{f(r.t95_lo, 2)} to {f(r.t95_hi, 2)}', int(r.draws_with_a_share_above_0), fp(r.p_one_sided), r.statement]
             for _, r in fam.iterrows()]) + ['']
    L += ['How the census can read these rows: `qrp_cells.csv` holds, per cell and reading, the data unit (draw set), the family size, the two-sided Holm-adjusted p and the standing (column `standing_two_sided_holm`). '
          f'Standing of the primary readings: family A (other patients, {nA} draws): {counts_of(A.standing_two_sided_holm, ["ahead", "tie", "behind"])}; family B (other patients, {nB} draws): {counts_of(B.standing_two_sided_holm, ["ahead", "tie", "behind"])}; '
          f'public (same data, new splits): {counts_of(Pb.standing_two_sided_holm, ["ahead", "tie", "behind"])}. By the census rule a cell is "replicated on new data" only with a reading that is ahead on new data, and a reading on the same data can at most be "repeated on the same data".', '']
    # ------------------------------------------------------------------ 2 data
    ds, cb = c['draw_sets'], c['checks_by_draw_set']
    L += ['## 2. The new data', '',
          f'Pool of `results/2026-11_bands_pool`: {c["pool_patients"]:,} patients, one image each. Stored subsets: every row of the 20 type-9 seed files of the two encoders, {c["stored_patients_union_of_both_encoders"]:,} patients. '
          f'Outside all of them: {c["training_pool_patients_outside_all_stored_subsets"]:,} patients of the training part of the pool and {c["test_patients_outside_all_stored_subsets"]:,} of its test part, {ds["A20"]["new_patients"]:,} new patients in all.', '',
          f'- Draw set B7 (family B, and the stored-size sensitivity of family A): the rule and the rows of `results/2026-11_favourable_regime_fresh_patients/fp_draws.py` ({"same rows" if c["same_rows_as_the_draws_of_fp_draws"] else "NOT the same rows"}): '
          f'{ds["B7"]["draws"]} patient-disjoint draws of {ds["B7"]["training_rows"]:,} training and {ds["B7"]["test_rows"]} test patients. The pool allows no more draws of this size.',
          f'- Draw set A20 (family A): {ds["A20"]["draws"]} patient-disjoint draws of {ds["A20"]["test_rows"]} test patients and a training block of {ds["A20"]["training_rows"]} patients, the largest block that fits {ds["A20"]["draws"]} times ({ds["A20"]["new_patients_left_over"]} new patient left over). '
          'The source code prepares the features on the block and draws its stratified subsample of 100 or 200 labelled rows from it. The one difference from the stored cells: scaling and PCA see 546 rows without labels instead of 1,896.',
          f'- Draw set C20 (approximate reading of family B): the {ds["C20"]["draws"]} test sets of A20, each with {ds["C20"]["training_rows"]:,} training patients drawn from the {ds["C20"]["new_patients_outside_all_test_sets"]:,} new patients outside all test sets. '
          f'Two training sets share {cb["C20"]["patients_shared_by_two_training_sets_mean"]:.0f} patients on average ({cb["C20"]["patients_shared_by_two_training_sets_min"]} to {cb["C20"]["patients_shared_by_two_training_sets_max"]}; expected {ds["C20"]["expected_patients_shared_by_two_training_sets"]:.0f}).', '',
          'Checks on patients (`qrp_pool_counts.json`): ' + ' '.join(
              f'{k}: in a stored subset {v["patients_of_the_draws_in_a_stored_subset"]}; shared by two test sets {v["largest_number_of_patients_shared_by_two_test_sets"]}; training patients in any test set of the set {v["training_patients_that_are_in_any_test_set_of_the_set"]}; '
              f'shared by two training sets {v["patients_shared_by_two_training_sets_min"]} to {v["patients_shared_by_two_training_sets_max"]}.' for k, v in cb.items())
          + f' Patients of the three draw sets in a type-9 seed file of any encoder folder: {c["patients_of_the_draws_in_any_type9_seed_file_of_any_encoder"]}. '
          'For every image of the 20 seed files of both encoders that is also in the pool, the pool gives the insurance label, the study and the patient of the seed file ('
          + ', '.join(f'{ENC[k]}: {v["of_them_in_the_pool"]:,} rows, {v["insurance_label_differs"] + v["study_differs"] + v["patient_differs"]} differences' for k, v in c['pool_against_seed_files'].items()) + ').', '',
          f'The three draw sets are cut from the same {ds["A20"]["new_patients"]:,} new patients: {c["patients_shared_between_draw_sets"]["A20_patients_that_are_in_B7"]:,} of the {c["patients_shared_between_draw_sets"]["A20_patients"]:,} patients of A20 are also in B7. The families are therefore not independent of each other.', '',
          'The patients are new to the 16 cells and to the two source studies. They are not unseen by the project: they are in seed files of types 5 or 11, pool-scale runs used patients of the pool with the insurance label and some finding labels, and the draws of B7 were used once with engineered labels. They come from the same hospital and source.', '',
          'Class shares. The draws are not stratified. Share of class 1 among all new patients, in the stored seed files, and per draw (the share of every draw is in `qrp_per_cell_draw.csv`):', '']
    per = pd.DataFrame(c['per_draw_and_label'])
    ref = pd.DataFrame(c['stored_seed_files_sizes_and_class_shares'])
    ref = ref[ref.encoder == 'rad-dino'].set_index('label')
    allnew = pd.DataFrame(c['class_shares_of_all_new_patients']).set_index('label')
    rows = []
    for lab in allnew.index:
        row = [lab, f'{allnew.share_of_class_1[lab]:.3f}', f'{ref.training_share_of_class_1_mean[lab]:.3f}']
        for dsn in ('B7', 'A20', 'C20'):
            g = per[(per.label == lab) & (per.draw_set == dsn)]
            row += [f'{(g.training_positives / g.training_rows).min():.3f} to {(g.training_positives / g.training_rows).max():.3f}; {(g.test_positives / g.test_rows).min():.3f} to {(g.test_positives / g.test_rows).max():.3f}' if len(g) else 'not used']
        rows.append(row)
    L += md(['Label', 'All new patients', 'Stored seed files', 'B7 draws: training; test', 'A20 draws: training block; test', 'C20 draws: training; test'], rows) + ['']
    L += ['Public cells. The 1,036 DYRK1A molecules of the stored table, split seeds 1000 to 1099 (stored table of the cells: 0 to 99; no stored table has a seed above 999). New splits of the same data.', '']
    # ------------------------------------------------------------------ 3 what ran
    L += ['## 3. What ran', '', note('notes_run.md'), '',
          f'Units computed: {summ["units"]:,} in {summ["part_files"]} part files' + (f' ({summ["units_in_the_unit_list"]:,} in the unit list)' if summ.get('units_in_the_unit_list') else '') + '; by draw set, scaling and code family: '
          + '; '.join(f'{k.replace("|", ", ")}: {v}' for k, v in summ['units_by_draw_set_scaling_and_family'].items()) + '. '
          f'Sum of the unit wall times {summ["unit_wall_seconds_total"] / 3600:.1f} hours on 4 CPUs each: {summ["cpu_hours_of_the_units"]:.0f} CPU hours. Code versions of the units: {", ".join(summ["code_commits_of_the_units"])}.', '']
    # ------------------------------------------------------------------ 4 picks
    L += ['## 4. Picks and weights of the selecting and weighting arms (`qrp_picks_summary.csv`)', '',
          'Every fit of a selecting or weighting arm stored the selected member, or the weight of every member without rounding. "With a quantum member": the selected member is a quantum kernel, or the weight on the quantum members is above 0. Primary reading of each family; the other readings are in the table file.', '']
    rows = []
    prim = {name for name, _, _, _, role in Q.READINGS if role == 'primary'}
    pk = picks[picks.reading.isin(prim)].set_index('no').sort_index()
    for no, r in pk.iterrows():
        cen = census.iloc[no - 1]
        wm = r.get('weight_on_quantum_members_mean', np.nan)
        w = '' if not np.isfinite(wm) else f'mean {wm:.3f} (min {r.weight_on_quantum_members_min:.3f}, max {r.weight_on_quantum_members_max:.3f})'
        fq = r.get('fits_with_a_quantum_member', np.nan)
        rows.append([no, f'`{r.arm}`', r.rule, '' if not np.isfinite(r.fits) else int(r.fits), '' if not np.isfinite(fq) else int(fq), w, r.picks if isinstance(r.picks, str) else '',
                     cen.selection_picks if isinstance(cen.selection_picks, str) else '', f'{int(cen.selection_fits_with_a_quantum_member)} of {int(cen.selection_fits)}' if cen.selection_fits else ''])
    L += md(['No', 'Arm', 'Rule', 'Fits', 'With a quantum member', 'Weight on the quantum members', 'Picks (number of fits) or mean weight by member', 'Stored fits: picks', 'Stored fits: with a quantum member'], rows) + ['']
    # ------------------------------------------------------------------ 5 other comparators
    L += ['## 5. The arm against every classical arm of the source run (`qrp_other_comparators.csv`)', '',
          'Descriptive and unadjusted; no verdict. One call of the source code computes every classical arm of the source run, so each cell can be read against all of them. Primary reading of each family. Listed: the classical arms that are level with or ahead of the arm on the mean (difference at or below 0).', '']
    o = other[other.reading.isin(prim)]
    rows = []
    for no, g in o.groupby('no'):
        beh = g[g.mean_difference <= 0].sort_values('mean_difference')
        rows.append([no, f'`{g.arm.iloc[0]}`', g.metric.iloc[0], len(g), len(beh), '; '.join(f'`{r.classical_arm}` {f(r.mean_difference)} ({int(r.draws_ahead)} of {int(r.n_draws)} ahead)' for _, r in beh.iterrows()) or 'none'])
    L += md(['No', 'Arm', 'Metric', 'Classical arms compared', 'Level with or ahead of the arm', 'Which (difference arm minus classical arm; draws in which the arm is ahead)'], rows) + ['']
    # ------------------------------------------------------------------ 6 checks
    L += ['## 6. Checks', '', '### Pipeline check on stored seeds, before any new data (`qrp_pipeline_check.csv`)', '',
          'Mode "stored": the source function called by the runner of this folder on a stored seed, compared with the stored part file. Mode "stored_as_draw": the same stored split handed to the data replacement of this folder, which must change nothing.', '']
    rows = []
    g = lambda r, k: r[k] if k in r.index else np.nan
    for _, r in chk.iterrows():
        rows.append([r['mode'], r.source_script, r.encoder_or_data, r.q, r.label, r.training_rows_argument, r.training_subsample, r.stored_seed, '' if not np.isfinite(g(r, 'arms_compared')) else int(r.arms_compared),
                     '' if not np.isfinite(g(r, 'arms_with_f1_and_auc_equal_to_stored')) else int(r.arms_with_f1_and_auc_equal_to_stored), f'{r.tolerance:.0e}' if np.isfinite(g(r, 'tolerance')) else '',
                     f'{r.largest_abs_difference_f1:.1e}' if np.isfinite(g(r, 'largest_abs_difference_f1')) else '', f'{r.largest_abs_difference_auc:.1e}' if np.isfinite(g(r, 'largest_abs_difference_auc')) else '',
                     r.arms_not_equal if isinstance(g(r, 'arms_not_equal'), str) else ''])
    L += md(['Mode', 'Source script', 'Encoder or data', 'q', 'Label', 'Training rows', 'Subsample', 'Stored seed', 'Arms compared', 'F1 and AUC equal to stored', 'Tolerance', 'Largest difference F1', 'Largest difference AUC', 'Arms not equal'], rows) + ['']
    L += ['### Cell definitions against the census (`qrp_aggregator_check.csv`)', '',
          f'The pooled reading of this folder applied to the stored part files of the source runs gives the stored lead of the census in {int((agg.abs_difference_lead < 1e-9).sum())} of {len(agg)} cells within 1e-9 '
          f'(largest difference {agg.abs_difference_lead.max():.1e}), and the stored difference against the strongest comparator in {int((agg.abs_difference_against_strongest < 1e-9).sum())} of {len(agg)} (largest difference {agg.abs_difference_against_strongest.max():.1e}).', '']
    L += ['### Independent review', '', note('notes_review.md'), '']
    # ------------------------------------------------------------------ 7 limits
    L += ['## 7. Limits', '',
          f'- Family B has {nB} draws. The pool holds no more patient-disjoint draws of the stored size. No single cell of the family can be confirmed or contradicted at the level of a Holm rule; the family test speaks about the 10 cells as a set, and the words per cell are unadjusted.',
          '- Family A: the training block of a draw has 546 patients, so scaling and PCA see 546 rows without labels where the stored cells had 1,896. The stored-size sensitivity keeps the stored construction on 7 draws.',
          '- The approximate reading of family B shares training patients between draws. Its p-values are approximate and, if anything, too favourable.',
          '- The new patients are a different slice of the same pool: same hospital and source, in none of the type-9 seed files, with other class shares than the seed files (section 2). A draw is not built by the selection that built a seed file, and its split is not stratified by the label.',
          '- The draw sets reuse the same new patients, and several cells are read from the same fits (related cells: `PREREGISTRATION.md`, section 1). The families and the cells inside a family are not independent.',
          '- Public cells: new splits of the same 1,036 molecules. The splits overlap with each other and with the stored splits. This is a repetition on the same data.',
          '- Primary readings: the MinMax scaling of the source is fitted on training and test rows together, without labels. The secondary readings fit it on the training rows only.',
          '- Equivalence bands are those of the source folders (hybrid study: 0.01 AUC and 0.02 F1 on the 90 percent bootstrap interval); the finite-shot sweep defines none for AUC.',
          '- One circuit family, exact simulation, no device noise, as in the source cells. The integer that seeds folds, subsamples and classifiers is the draw number; no other seed was tried.', '']
    L += ['## 8. Deviations from the preregistration', '', note('notes_deviations.md') or 'None.', '']
    L += ['## 9. Files', '',
          '- `PREREGISTRATION.md`: cells, families, data, arms, tests and statements, fixed before the fits. `REPRODUCE.md`: commands and jobs. `jobs_submitted.txt`: job ids.',
          '- `qrp_cells.csv`: one row per cell and reading. `qrp_family_test.csv`: the family test of family B. `qrp_per_cell_draw.csv`: one row per cell, reading and draw, with the class shares of the draw. `qrp_picks_summary.csv`: picks and weights. `qrp_other_comparators.csv`: the arm against every classical arm of the source run. `qrp_summary.json`: units and cost.',
          '- `qrp_pool_counts.json`: patients, draw sets, checks, class shares (step 0). `qrp_pipeline_check.csv`, `qrp_aggregator_check.csv`: the checks before the run. `qrp_recount.csv`: the recount by the independent reviewer (`qrp_recount.py`).',
          '- `qrp_common.py`, `qrp_draws.py`, `qrp_jobs.py`, `qrp_run.py`, `qrp_check_stored.py`, `qrp_aggregate.py`, `qrp_readme.py`, `qrp_checksums.sh`, the `.sbatch` files.',
          '- `paper_sentence.md`, `checksums.md5`.',
          '- Not tracked (MIMIC-CXR derived or working files): `work/qrp_candidates/` in the clone, with the row numbers of the draws, the identifiers of the pool rows, the unit lists, the part files and the logs.', '']
    text = '\n'.join(L) + '\n'
    assert chr(0x2014) not in text
    open(os.path.join(H, 'README.md'), 'w', encoding='utf-8').write(text)
    # ------------------------------------------------------------------ paper sentences
    S = ['# Sentences for the paper', '',
         f'1. Small training sets (4 candidate cells at 100 or 200 labelled rows): on {nA} patient-disjoint draws of patients that no stored fit had used, with Holm over the four cells, the result is {counts_of(A.verdict, VK)}; '
         + '; '.join(f'cell {no} (`{r.arm}` against `{r.comparator}`, {ENC[r.encoder]}, {r.metric.upper()}) {f(r.mean_difference)} against a stored {f(r.stored_lead)}, adjusted one-sided p {fp(r.p_holm_one_sided)}' for no, r in A.iterrows())
         + '. Table: `qrp_cells.csv`, rows with `reading` = A primary.', '',
         f'2. Stored-size cells (10 candidate cells): the pool holds {nB} patient-disjoint draws of the stored size, too few for a verdict on a single cell (smallest Holm-adjusted p {fp(float(B.smallest_reachable_p_holm_one_sided.iloc[0]))}). '
         f'As a set, the share of the stored lead that carries over to the new patients is {f(f1_.mean_share_of_stored_lead, 2)} (95 percent interval {f(f1_.t95_lo, 2)} to {f(f1_.t95_hi, 2)}; exact one-sided sign-flip p = {fp(f1_.p_one_sided)}): {f1_.statement}. '
         f'Unadjusted, per cell: {counts_of(B.word, WK)}, where {f(float(B.cells_expected_ahead_by_chance.iloc[0]), 2, False)} cells would read ahead by chance alone. Tables: `qrp_family_test.csv` and `qrp_cells.csv`, rows with `reading` = B primary.', '',
         '3. On 100 new splits of the public DYRK1A data (the same molecules, so a repetition and not new data) '
         + '; '.join(f'`{r.arm}` against `{r.comparator}` gave {f(r.mean_difference)} AUC (stored {f(r.stored_lead)}), Holm-adjusted one-sided p {fp(r.p_holm_one_sided)}, {r.verdict}' for no, r in Pb.iterrows())
         + '. Table: `qrp_cells.csv`, rows with `reading` = public primary.', '']
    text = '\n'.join(S) + '\n'
    assert chr(0x2014) not in text
    open(os.path.join(H, 'paper_sentence.md'), 'w', encoding='utf-8').write(text)
    print('README.md and paper_sentence.md written')


if __name__ == '__main__':
    main()
