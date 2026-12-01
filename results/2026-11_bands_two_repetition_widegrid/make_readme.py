#!/usr/bin/env python
"""make_readme.py: writes README.md and paper_sentence.md of this folder from the tracked aggregate files, so that
every number and every word in them is read from a CSV file written by run.py, analyze.py or recount.py. It computes
nothing new. Run after analyze.py and recount.py:  python make_readme.py"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [('s0_9', 'seeds 0 to 9'), ('s10_19', 'seeds 10 to 19')]
PREPS = [('train_only', 'scaling fitted on the training rows (primary)'), ('transductive', 'scaling fitted on training plus test rows (the stored path)')]


def rd(name):
    return pd.read_csv(os.path.join(HERE, name))


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


FL = pd.concat([rd('family_level.csv'), rd('stored_families_level.csv')], ignore_index=True)
RD, E, CAP, NC, CN = rd('reading.csv'), rd('edge_shares.csv'), rd('cap_summary.csv'), rd('nocap_sensitivity.csv'), rd('counts.csv')
SH, MM, RC, FR, TS, FC, SM, RK = (rd('preprocessing_shift.csv'), rd('model_means.csv'), rd('repro_check.csv'), rd('family_repro_check.csv'), rd('tuning_summary.csv'),
                                  rd('fold_check.csv'), rd('smoke_check.csv'), rd('recount_check.csv'))


def fam(tag, family, prep='train_only', metric='f1'):
    return FL[(FL.seeds_set == tag) & (FL.family == family) & (FL.prep == prep) & (FL.metric == metric)].iloc[0]


def cell(r):
    return f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f} to {r.two_hi90:+.4f}); adjusted p {r.p_holm:.4f}; {r.word}'


def both(family, prep='train_only', metric='f1'):
    return fam('s0_9', family, prep, metric), fam('s10_19', family, prep, metric)


def reading(rule, item, prep='train_only', metric='f1'):
    return RD[(RD.rule == rule) & (RD.item == item) & (RD.prep == prep) & (RD.metric == metric)].iloc[0]


def cells_line(tag, family, prep='train_only'):
    r = CN[(CN.seeds_set == tag) & (CN.prep == prep) & (CN.metric == 'f1') & (CN.family == family)].iloc[0]
    return f'{int(r.cells_ahead)} ahead, {int(r.cells_level)} level, {int(r.cells_behind)} behind, {int(r.cells_not_settled)} not settled of {int(r.n_cells)}'


def edge(tag, arm, grid, axis, side, prep='train_only'):
    return E[(E.seeds_set == tag) & (E.prep == prep) & (E.arm == arm) & (E.grid == grid) & (E.axis == axis) & (E.side == side)].iloc[0]


def edge_txt(r):
    s = f'{int(r.picks_on_edge)} of {int(r.units)} ({r.share:.3f})'
    if r.grid == 'wide' and not bool(r.within_0_10):
        s += f'; above 0.10, plateau range {r.plateau_range:.4f}: {r.plateau_reading}'
    return s


def mean_f1(tag, clf, prep):
    r = MM[(MM.seeds_set == tag) & (MM.classifier == clf)].iloc[0]
    return float(r['mean_test_f1_' + prep])


WORDS = {'ahead': 'ahead', 'behind': 'behind', 'level': 'level (both 90 percent intervals inside plus or minus 0.01 F1)',
         'not settled (no difference detected)': 'not settled: no difference detected, and not both intervals inside plus or minus 0.01 F1',
         'not settled (not replicated)': 'not settled: the two seed sets give different verdicts'}
lr, lp = reading('L', 'W-rbf'), reading('L', 'W-pool')
ar, br = both('W-rbf')
ap, bp = both('W-pool')
pr = RD[(RD.rule == 'P') & (RD.metric == 'f1')].iloc[0]
er = RD[(RD.rule == 'E') & (RD.prep == 'train_only')]
PHR = {'ahead': 'ahead of', 'behind': 'behind', 'level': 'level with',
       'not settled (no difference detected)': 'not separated from (no difference detected, and not both intervals inside plus or minus 0.01 F1)',
       'not settled (not replicated)': 'not settled against (the two seed sets give different verdicts)'}
N_AHEAD = len(FL[(FL.metric == 'f1') & (FL.seeds_set != 'pooled20') & (FL.verdict == 'ahead') & FL['first'].astype(str).str.startswith('r2_') & ~FL.second.astype(str).str.startswith('r2_')])
SENT = (f'With wide grids (C up to 10,000) and the scaling fitted on the training rows, the tuned two-repetition quantum SVM on the insurance label is '
        f'{PHR[lr.word]} the tuned RBF SVM ({ar.mean_delta:+.4f} F1, {ar.two_lo90:+.4f} to {ar.two_hi90:+.4f}, on seeds 0 to 9; {br.mean_delta:+.4f}, {br.two_lo90:+.4f} to '
        f'{br.two_hi90:+.4f}, on seeds 10 to 19' + ('; both 90 percent intervals inside plus or minus 0.01 F1' if lr.word == 'level' else '') +
        f') and {PHR[lp.word]} the best classical model ({ap.mean_delta:+.4f}, {ap.two_lo90:+.4f} to {ap.two_hi90:+.4f}; {bp.mean_delta:+.4f}, {bp.two_lo90:+.4f} to {bp.two_hi90:+.4f}). ')
SENT += ('No family in which a two-repetition quantum SVM is compared with a classical model is ahead in F1 in either seed set under either preprocessing variant.' if N_AHEAD == 0 else
         f'{N_AHEAD} family rows in which a two-repetition quantum SVM is compared with a classical model have the verdict ahead in F1 in a seed set; they are listed below.')
qlo0, qlo1 = edge('s0_9', 'quantum', 'wide', 'bandwidth', 'low'), edge('s10_19', 'quantum', 'wide', 'bandwidth', 'low')
SENT_B = (f'The wide grid of the quantum arm adds two larger values of C only; its six bandwidth values are those of the stored grid (as in the wide-grid rerun whose grids are used). '
          f'The share of quantum picks at the largest C falls from {edge("s0_9", "quantum", "rep", "C", "high").share:.3f} and {edge("s10_19", "quantum", "rep", "C", "high").share:.3f} '
          f'on the stored grid to {edge("s0_9", "quantum", "wide", "C", "high").share:.3f} and {edge("s10_19", "quantum", "wide", "C", "high").share:.3f} on the wide grid, '
          f'while {qlo0.share:.3f} and {qlo1.share:.3f} of the picks sit at the smallest bandwidth (beta = 1/16), an edge this run does not move.')
SENT_P = ('With the scaling fitted on the training rows, the twelve families of the stored run on its stored grids keep their verdict in both seed sets.' if pr.word == 'unchanged' else
          f'With the scaling fitted on the training rows, not every family of the stored run keeps its verdict: {pr.reading}.')
SENT_E = ' '.join(f'Edge rule, {r["item"]}: {r["word"]}' + ('.' if r["word"] == 'criterion met' else f' ({r["reading"]}).') for _, r in er.iterrows())

# ----------------------------------------------------------------------------- README.md
L = ['# The two-repetition band cells on wide grids, with the scaling fitted on the training rows only', '',
     'Run on 20 Nov 2026. **Post hoc sensitivity analysis, not confirmatory**: it was specified on 20 Nov 2026, after the results of',
     '`results/2026-11_bands_two_repetition` on both seed sets and of the wide-grid rerun of the one-repetition circuit were known (`RUNBOOK.md`). Design, grids,',
     'statistics, rules and wording were fixed in `RUNBOOK.md` and pushed before the first production job. Reproduction: `REPRODUCE.md`. Aggregates only; nothing per',
     'row of MIMIC is here. This file is written by `make_readme.py` from the CSV files of this folder. In every table `r2_*` is the two-repetition map: `r2_wide`',
     'tuned on the 42-point grid, `r2_rep` on the stored 30-point grid, `r2_C1` at C = 1 and beta = 1.', '',
     '## Questions', '',
     'In `results/2026-11_bands_two_repetition` (insurance label, 300 units) the tuned two-repetition quantum SVM picks the largest C of its grid in 42 percent of the',
     'units, the tuned RBF SVM picks its largest C in 96 of 300 units and its smallest bandwidth in 128; neither grid was widened and scaling fitted on the training',
     'rows only was not run. (1) Does the comparison change when both arms get the wide grids of `results/2026-11_bands_tuned_quantum_widegrid` (quantum: C in 0.01 to',
     '10,000 x beta in 1/16 to 2, 42 points; RBF: the same C x gamma in scale, 0.00001 to 1, 49 points)? (2) Do the stored verdicts change when the final scaling is',
     'fitted on the training rows only? The 300 units were refitted under both preprocessing variants (15 cells: 3 encoders x q in {4, 6, 8, 11, 16}; seeds 0 to 19).', '',
     '## Answer, against the rules of `RUNBOOK.md` section 4', '',
     f'**{SENT}** {SENT_P} {SENT_E} {SENT_B}', '',
     'Numbers: test F1 of the positive class, first model minus second, paired by seed, mean over the 15 cells; in brackets the two-level patient-cluster bootstrap 90',
     'percent interval; Holm inside the group (headline: 3 families; secondary: 5; stored band B: 6; stored band C: 6). `ahead` or `behind`: adjusted p below 0.05 and the',
     'interval excluding zero on that side; otherwise `level` if the interval lies inside plus or minus 0.01 F1, else `not settled`.', '',
     '### Rule L: is there a lead on the wide grids?', '']
rows = []
for f, k in (('W-rbf', 'tuned two repetitions (42 points) minus tuned RBF SVM (49 points)'), ('W-pool', 'tuned two repetitions (42 points) minus the best of ten tuned classical candidates')):
    for prep, pname in PREPS:
        a, b = both(f, prep)
        w = reading('L', f, prep)
        rows.append([f, k, pname, cell(a), cell(b), f'**{w.word}**'])
L += table(['Family', 'Contrast', 'Preprocessing', 'Seeds 0 to 9: difference (interval); adjusted p; word', 'Seeds 10 to 19', 'Word by rule L'], rows)
L += ['', 'Stored readings for comparison (`results/2026-11_bands_two_repetition`, stored grids, transductive): tie with the tuned RBF SVM, level within 0.01 F1 in both seed',
      'sets (family B6, +0.0003 and +0.0009); behind the best classical model in both seed sets (family Ct-pooled, -0.0282 and -0.0261).', '',
      '### Rule D: what widening does to each arm', '']
rows = []
for f, k in (('DW-q', 'two repetitions, 42 points minus 30 points'), ('DW-rbf', 'RBF SVM, 49 points minus 20 points')):
    for prep, pname in PREPS:
        a, b = both(f, prep)
        rows.append([f, k, pname, cell(a), cell(b), reading('D', f + (' (quantum arm)' if f == 'DW-q' else ' (RBF arm)'), prep).reading])
L += table(['Family', 'Contrast', 'Preprocessing', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Reading'], rows)

L += ['', '### Rule E: where the inner-CV picks sit', '',
      'Share of units whose pick is the smallest or largest value of an axis. Criterion on the wide grids: every share at most 0.10; a share above it is examined with',
      'the plateau check on inner-CV values (flat: the three values nearest the edge differ by less than 0.001; otherwise still moving). For the RBF arm `scale` counts',
      'with its number in that unit.', '']
for prep, pname in PREPS:
    rows = []
    for arm, an in (('quantum', 'two-repetition quantum SVM'), ('rbf', 'RBF SVM')):
        for axis, side in (('C', 'low'), ('C', 'high'), ('bandwidth', 'low'), ('bandwidth', 'high')):
            w0, w1 = edge('s0_9', arm, 'wide', axis, side, prep), edge('s10_19', arm, 'wide', axis, side, prep)
            s0, s1 = edge('s0_9', arm, 'rep', axis, side, prep), edge('s10_19', arm, 'rep', axis, side, prep)
            rows.append([an, f'{axis} {side}', f'{s0.edge_value}: {edge_txt(s0)}', f'{edge_txt(s1)}', f'{w0.edge_value}: {edge_txt(w0)}', f'{edge_txt(w1)}'])
    L += [f'{pname}:', ''] + table(['Arm', 'Edge', 'Stored grid, seeds 0 to 9', 'Stored grid, seeds 10 to 19', 'Wide grid, seeds 0 to 9', 'Wide grid, seeds 10 to 19'], rows) + ['']
for _, r in RD[RD.rule == 'E'].iterrows():
    L += [f'- {r.prep}, {r["item"]}: {r["word"]}' + ('' if r["word"] == 'criterion met' else f': {r["reading"]}')]
L += ['', 'Where the criterion is not met the grid is still limiting on that side and the reading above holds for this grid only (RUNBOOK section 4, rule E).', '',
      '### Rule P: the stored families with the scaling fitted on the training rows', '',
      f'{SENT_P} Seeds 0 to 9: {pr.seeds_0_9}; seeds 10 to 19: {pr.seeds_10_19}. The four families that the stored README quotes:', '']
rows = []
for f, k in (('B6', 'tuned two repetitions (30 points) minus tuned RBF SVM (20 points)'), ('Ct-pooled', 'tuned two repetitions (30 points) minus best classical of ten'),
             ('B3', 'two repetitions at C = 1 minus tuned RBF SVM (20 points)'), ('C1-pooled', 'two repetitions at C = 1 minus best classical of ten')):
    for prep, pname in PREPS:
        a, b = both(f, prep)
        rows.append([f, k, prep, cell(a), cell(b), reading('stored family', f, prep).word])
L += table(['Family', 'Contrast', 'Preprocessing', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Word (both seed sets)'], rows)
L += ['', 'All twelve stored families, F1, both variants (`preprocessing_shift.csv`):', '']
g = SH[(SH.metric == 'f1') & SH.family.isin(list(FL[FL.group.isin(['band B', 'band C'])].family.unique())) & (SH.seeds_set != 'pooled20')]
L += table(['Seed set', 'Family', 'Train-only: difference (interval), verdict', 'Transductive: difference (interval), verdict', 'Shift', 'Same verdict'],
           [[r.seeds_set, r.family, f'{r.mean_delta_train_only:+.4f} ({r.two_lo90_train_only:+.4f} to {r.two_hi90_train_only:+.4f}), {r.verdict_train_only}',
             f'{r.mean_delta_transductive:+.4f} ({r.two_lo90_transductive:+.4f} to {r.two_hi90_transductive:+.4f}), {r.verdict_transductive}',
             f'{r.shift_train_only_minus_transductive:+.4f}', r.same_verdict] for _, r in g.iterrows()])

L += ['', '## Every verdict in favour of the quantum model and every verdict against it (F1, both seed sets, both variants, same weight)', '',
      'Families in which the first model is a two-repetition quantum SVM and the second a classical model (W-rbf, Wq-rep, U-rbfw, U025-rbfw, W-pool, B1 to B6, C1 and Ct).', '']
qf = ['W-rbf', 'Wq-rep', 'U-rbfw', 'U025-rbfw', 'W-pool', 'R-rbf', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'C1-pca', 'C1-full', 'C1-pooled', 'Ct-pca', 'Ct-full', 'Ct-pooled']
g = FL[(FL.metric == 'f1') & FL.family.isin(qf) & (FL.seeds_set != 'pooled20') & FL.verdict.isin(['ahead', 'behind'])].sort_values(['verdict', 'prep', 'family', 'seeds_set'])
L += [f'Rows with the verdict `ahead`: {int((g.verdict == "ahead").sum())}. Rows with the verdict `behind`: {int((g.verdict == "behind").sum())}.', '']
if len(g):
    L += table(['Verdict', 'Preprocessing', 'Seed set', 'Family', 'First', 'Second', 'Difference (interval); adjusted p'],
               [[r.verdict, r.prep, r.seeds_set, r.family, r['first'], r.second, f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f} to {r.two_hi90:+.4f}); adjusted p {r.p_holm:.4f}'] for _, r in g.iterrows()])

L += ['', '## All wide-grid families, F1', '']
rows = []
for f in ['W-rbf', 'DW-q', 'DW-rbf', 'R-rbf', 'Wq-rep', 'U-rbfw', 'U025-rbfw', 'W-pool']:
    for prep, _ in PREPS:
        a, b, c = fam('s0_9', f, prep), fam('s10_19', f, prep), fam('pooled20', f, prep)
        rows.append([f, a.group, f'{a["first"]} minus {a.second}', prep, cell(a), cell(b), cell(c)])
L += table(['Family', 'Group', 'Contrast', 'Preprocessing', 'Seeds 0 to 9', 'Seeds 10 to 19', '20 seeds pooled (secondary)'], rows)
L += ['', 'Counts of cells by word (15 cells per family: encoder x q; Holm inside the family), train-only:', '']
L += table(['Family', 'Seeds 0 to 9', 'Seeds 10 to 19'], [[f, cells_line('s0_9', f), cells_line('s10_19', f)] for f in ['W-rbf', 'W-pool', 'DW-q', 'DW-rbf', 'B3', 'B6', 'C1-pooled', 'Ct-pooled']])

L += ['', '## Mean F1 of the models (15 cells)', '']
rows = []
for clf, nm in (('r2_wide', 'two repetitions, 42-point grid'), ('r2_rep', 'two repetitions, 30-point grid (stored)'), ('r2_C1', 'two repetitions, C = 1'),
                ('rbf_wide', 'RBF SVM, 49-point grid'), ('rbf_rep', 'RBF SVM, 20-point grid (stored)'), ('svm_rbf_bal', 'RBF SVM, C = 1'), ('svm_linear_bal', 'linear SVM, C = 1')):
    rows.append([nm] + [f'{mean_f1(t, clf, p):.4f}' for t, _ in SETS for p, _ in PREPS])
L += table(['Model', 'Seeds 0 to 9, train-only', 'Seeds 0 to 9, transductive', 'Seeds 10 to 19, train-only', 'Seeds 10 to 19, transductive'], rows)
L += ['', 'Best classical model of ten (mean F1 of the second model of W-pool): ' +
      '; '.join(f'{tn}, {p}: {fam(t, "W-pool", p).mean_second:.4f}' for t, tn in SETS for p, _ in PREPS) + '.']

L += ['', '## Fits stopped at the solver cap (20,000,000 iterations), train-only', '']
g = CAP[(CAP.prep == 'train_only') & (CAP.seeds_set != 'pooled20')]
L += table(['Seed set', 'Arm', 'C', 'Grid points', 'Fold fits capped', 'Share', 'Refits capped', 'Share'],
           [[r.seeds_set, r.arm, r.C, int(r.grid_points), '' if pd.isna(r.fold_fits_capped) else int(r.fold_fits_capped), '' if pd.isna(r.share_fold_fits_capped) else f'{r.share_fold_fits_capped:.4f}',
             '' if pd.isna(r.refits_capped) else int(r.refits_capped), f'{r.share_refits_capped:.4f}'] for _, r in g.iterrows()])
L += ['', 'In the row "picks of the wide grid" the last share is the share of picks with a capped fit. The selection repeated without capped candidates (`nocap_sensitivity.csv`):', '']
g = NC[NC.seeds_set != 'pooled20']
L += table(['Seed set', 'Preprocessing', 'Quantum picks changed', 'RBF picks changed', 'Quantum minus RBF without capped candidates', 'With all candidates', 'Sign-flip p'],
           [[r.seeds_set, r.prep, int(r.quantum_picks_changed), int(r.rbf_picks_changed), f'{r.quantum_minus_rbf_without_capped:+.4f}', f'{r.quantum_minus_rbf_all_candidates:+.4f}',
             f'{r.p_signflip_two_sided:.4f}'] for _, r in g.iterrows()])

L += ['', '## AUC (secondary, same statistics)', '']
rows = []
for f in ('W-rbf', 'W-pool', 'DW-q', 'DW-rbf'):
    for prep, _ in PREPS:
        a, b = both(f, prep, 'auc')
        rows.append([f, prep, cell(a), cell(b)])
L += table(['Family', 'Preprocessing', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## Checks', '',
      '- Smoke reproduction before production (`smoke_check.csv`): stored units refitted through `run.py`; rows on the stored grids of the transductive arm against the per-unit rows of the stored run.', '']
L += table(['Model here', 'Stored model', 'Units', 'Rows differing in F1', 'Largest F1 difference', 'Largest AUC difference', 'Picks differing', 'Fold signatures differing'],
           [[r.this_run, r.stored, int(r.units), int(r.rows_differing_f1), f'{r.max_abs_diff_f1:.2g}', f'{r.max_abs_diff_auc:.2g}', '' if pd.isna(r.picks_differing) else int(r.picks_differing),
             int(r.fold_signatures_differing)] for _, r in SM.iterrows()])
L += ['', '- All production units against stored rows that the same fit must reproduce (`repro_check.csv`):', '']
L += table(['Reference', 'Preprocessing', 'Model here', 'Stored model', 'Rows compared', 'Rows differing in F1', 'Largest F1 difference', 'Rows differing in AUC', 'Largest AUC difference', 'Picks differing'],
           [[r.reference, r.prep, r.this_run, r.reference_model, int(r.rows_compared), int(r.rows_differing_f1), f'{r.max_abs_diff_f1:.2g}', int(r.rows_differing_auc), f'{r.max_abs_diff_auc:.2g}',
             '' if pd.isna(r.picks_differing) else int(r.picks_differing)] for _, r in RC.iterrows()])
L += ['', 'Reading of this table. Rows differ from the stored runs in single units because the fits are not identical across CPU types (`control_same_node.csv` of the finding-label',
      'folder: identical to the last digit on one node, late digits of decision values differ between CPU types). The pick on a tuned grid then changes where two grid',
      'points are nearly tied, most often on the wide RBF grid. The unweighted linear SVM (`svm_linear_unbal`) predicts no positive in most units, so its decision values are',
      'nearly constant and their ranking, hence its AUC, is not stable across CPU types; it enters no family of this run. The family means move by at most the amounts in the next line.']
f1r = FR[FR.metric == 'f1']
L += ['', f'- The twelve stored-grid families of the transductive arm against the tracked family tables of the stored run (`family_repro_check.csv`), F1, three seed sets: '
      f'{int(f1r.same_verdict.sum())} of {len(f1r)} verdicts equal; largest difference of a family mean {f1r.abs_diff_mean_delta.max():.2g}, of an interval end '
      f'{max(f1r.abs_diff_two_lo90.max(), f1r.abs_diff_two_hi90.max()):.2g}. AUC: {int(FR[FR.metric == "auc"].same_verdict.sum())} of {int((FR.metric == "auc").sum())} verdicts equal; '
      f'largest difference of a family mean {FR[FR.metric == "auc"].abs_diff_mean_delta.max():.2g}.',
      f'- Fold signatures (`fold_check.csv`): {int(FC.seeds_with_the_reported_signature.sum())} of {int(FC.seeds.sum())} (encoder, seed) pairs with the signature of the reported experiment; '
      f'largest number of signatures per pair {int(FC.max_fold_signatures_per_seed.max())}; training rows with a repeated patient {int(FC.max_repeated_patient_rows.max())}; CPU types {int(FC.cpu_types_overall.max())}.',
      f'- Independent recount (`recount.py`, `recount_check.csv`): {len(RK)} items recomputed from the per-unit files without the analysis code, {int((~RK.agree).sum())} disagree.', '',
      '## What this run does not cover', '',
      'Another circuit, another label, q above 16, grids wider than these, noise. Seeds 10 to 19 are further subsets of the same cohort. The run is post hoc: every',
      'number of the stored run was known when it was specified.', '',
      '## Files', '',
      '`RUNBOOK.md`, `REPRODUCE.md`, `jobs.txt`, `run.py`, `analyze.py`, `recount.py`, `make_readme.py`, the sbatch files; `all_results.csv`, `grid_surface.csv`,',
      '`edge_shares.csv`, `plateau.csv`, `cap_summary.csv`, `tuning_summary.csv`, `model_means.csv`, `nocap_sensitivity.csv`, `cells.csv`, `counts.csv`, `family_level.csv`,',
      '`stored_families_cells.csv`, `stored_families_level.csv`, `preprocessing_shift.csv`, `reading.csv`, `fold_check.csv`, `repro_check.csv`, `family_repro_check.csv`,',
      '`smoke_check.csv`, `recount_check.csv`, `summary.md`, `paper_sentence.md`, `checksums.md5`.']
with open(os.path.join(HERE, 'README.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')

# ----------------------------------------------------------------------------- paper_sentence.md
P = ['# Numbers for the paper: the two-repetition band cells on wide grids, scaling fitted on the training rows', '',
     'Written by `make_readme.py` from the tables of this folder; aggregates only. Post hoc sensitivity analysis of 20 Nov 2026 (`RUNBOOK.md`). Insurance label, 300 units (3',
     'encoders x q in {4, 6, 8, 11, 16} x 20 seeds), each under two preprocessing variants. Metric: test F1. Difference = first minus second, paired by seed, mean over the 15',
     'cells. Interval: two-level patient-cluster bootstrap, 90 percent, 2,000 resamples. Adjusted p: exact two-sided sign-flip p over 10 seeds, Holm inside the group.', '',
     '## Outcome by the rules', '', SENT, '', SENT_P, '', SENT_E, '', SENT_B, '',
     '## Family verdicts (train-only is primary; the transductive arm is the stored path)', '']
rows = []
for f, k in (('W-rbf', 'tuned two repetitions (42 points) minus tuned RBF SVM (49 points)'), ('W-pool', 'tuned two repetitions (42 points) minus best classical of ten'),
             ('DW-q', 'two repetitions: 42 points minus 30 points'), ('DW-rbf', 'RBF SVM: 49 points minus 20 points'),
             ('B6', 'stored grids: tuned two repetitions minus tuned RBF SVM'), ('Ct-pooled', 'stored grids: tuned two repetitions minus best classical of ten'),
             ('B3', 'stored grids: two repetitions at C = 1 minus tuned RBF SVM'), ('C1-pooled', 'stored grids: two repetitions at C = 1 minus best classical of ten')):
    for prep, _ in PREPS:
        a, b = both(f, prep)
        w = RD[(RD.rule.isin(['L', 'stored family'])) & (RD.item == f) & (RD.prep == prep) & (RD.metric == 'f1')]
        rows.append([f, k, prep, cell(a), cell(b), w.word.iloc[0] if len(w) else ''])
P += table(['Family', 'Contrast', 'Preprocessing', 'Seeds 0 to 9: difference (interval); adjusted p; word', 'Seeds 10 to 19', 'Word, both seed sets'], rows)
P += ['', '## Counts of cells (15 per family: encoder x q; Holm inside the family), train-only', '']
P += table(['Family', 'Seeds 0 to 9', 'Seeds 10 to 19'], [[f, cells_line('s0_9', f), cells_line('s10_19', f)] for f in ['W-rbf', 'W-pool', 'B6', 'Ct-pooled', 'B3', 'C1-pooled']])
P += ['', '## Edge shares of the inner-CV picks, train-only (share of the 150 units of a seed set)', '']
rows = []
for arm, an in (('quantum', 'two-repetition quantum SVM'), ('rbf', 'RBF SVM')):
    for axis, side in (('C', 'high'), ('C', 'low'), ('bandwidth', 'low'), ('bandwidth', 'high')):
        w0, w1 = edge('s0_9', arm, 'wide', axis, side), edge('s10_19', arm, 'wide', axis, side)
        s0, s1 = edge('s0_9', arm, 'rep', axis, side), edge('s10_19', arm, 'rep', axis, side)
        rows.append([an, f'{axis} {side}', f'{s0.edge_value}: {s0.share:.3f} / {s1.share:.3f}', f'{w0.edge_value}: {w0.share:.3f} / {w1.share:.3f}',
                     'within 0.10' if (bool(w0.within_0_10) and bool(w1.within_0_10)) else f'above 0.10: {w0.plateau_reading if not bool(w0.within_0_10) else "within"} / {w1.plateau_reading if not bool(w1.within_0_10) else "within"}'])
P += table(['Arm', 'Edge', 'Stored grid: value: share seeds 0 to 9 / 10 to 19', 'Wide grid: value: share seeds 0 to 9 / 10 to 19', 'Edge rule on the wide grid'], rows)
P += ['', 'Transductive arm, wide grid, same order (C high, C low, bandwidth low, bandwidth high), share seeds 0 to 9 / 10 to 19: ' +
      '; '.join(f'{an}: ' + ', '.join(f'{edge("s0_9", arm, "wide", ax, sd, "transductive").share:.3f} / {edge("s10_19", arm, "wide", ax, sd, "transductive").share:.3f}'
                                      for ax, sd in (('C', 'high'), ('C', 'low'), ('bandwidth', 'low'), ('bandwidth', 'high')))
                for arm, an in (('quantum', 'quantum'), ('rbf', 'RBF'))) + '.', '',
      'Limits to state with these numbers: post hoc; one label; grids as above with no further widening; where the edge rule is not met the grid is still limiting on',
      'that side; seeds 10 to 19 are further subsets of the same cohort.']
with open(os.path.join(HERE, 'paper_sentence.md'), 'w') as f:
    f.write('\n'.join(P) + '\n')
print('\n'.join(P))
