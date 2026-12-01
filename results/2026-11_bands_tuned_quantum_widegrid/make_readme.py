#!/usr/bin/env python
"""make_readme.py: writes README.md of this folder from the tracked aggregate files, so that every number and
every verdict in it is read from a CSV. Run after analyze.py:  python make_readme.py"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
SETS = [('s0_9', 'seeds 0 to 9'), ('s10_19', 'seeds 10 to 19'), ('pooled20', '20 seeds pooled (secondary)')]


def rd(name):
    return pd.read_csv(os.path.join(HERE, name))


FL = pd.concat([rd('family_level.csv'), rd('bands_family_level.csv')], ignore_index=True)
RD, E, CAP, NC = rd('reading.csv'), rd('edge_shares.csv'), rd('cap_summary.csv'), rd('nocap_sensitivity.csv')
SH, MM, RC, TS, FC = rd('preprocessing_shift.csv'), rd('model_means.csv'), rd('repro_check.csv'), rd('tuning_summary.csv'), rd('fold_check.csv')


def fam(tag, family, prep='train_only', metric='f1'):
    return FL[(FL.seeds_set == tag) & (FL.family == family) & (FL.prep == prep) & (FL.metric == metric)].iloc[0]


def cell(r, short=False):
    s = f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f} to {r.two_hi90:+.4f})'
    return s + f', {r.verdict}' if short else s + f'; {int(r.wins)} of {int(r.n_seeds)} seeds above zero; Holm p {r.p_holm:.3f}; {r.verdict}'


def both(family, prep='train_only', metric='f1'):
    a, b = fam('s0_9', family, prep, metric), fam('s10_19', family, prep, metric)
    return a, b


def label(a, b, words):
    if a.verdict == b.verdict:
        return words[a.verdict]
    return f'not replicated ({a.verdict} on seeds 0 to 9, {b.verdict} on seeds 10 to 19)'


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


def pick_share(tag, clf, item, value, prep='train_only'):
    g = TS[(TS.seeds_set == tag) & (TS.prep == prep) & (TS.classifier == clf) & (TS.item == item) & (TS.value.astype(str) == str(value))]
    return float(g.share.iloc[0]) if len(g) else 0.0


L = []
L += ['# The band cells with wider C and bandwidth grids, and the bands under both preprocessing variants', '',
      'Run on 14 Nov 2026. **Dated post hoc sensitivity analysis, not confirmatory**: it was specified after the results of',
      '`results/2026-11_bands_tuned_quantum` on both seed sets were known. Design, grids, statistics and the readings were',
      'fixed in `RUNBOOK.md` and pushed before the first production job. Reproduction: `REPRODUCE.md`. Aggregates only;',
      'nothing per row of MIMIC is here. This file is written by `make_readme.py` from the CSV files of this folder.', '',
      '## Questions', '',
      '1. In the reported experiment the tuned quantum arm selects the largest C of its grid in 40 percent of the units and',
      '   the tuned RBF SVM selects the smallest gamma of its 20-point grid in 48.5 and 40.3 percent. Does the comparison',
      '   change when both arms get wider grids (quantum 42 points, RBF 49 points, C up to 10,000 for both, gamma down to',
      '   0.00001)?',
      '2. Do the band verdicts A and B1 to B6 change when the final MinMax scaling is fitted on the training rows only',
      '   instead of on training plus test rows?', '',
      '## Answer', '']

# ---- rule L
a, b = both('W-rbf')
p = fam('pooled20', 'W-rbf')
rl = RD[(RD.rule == 'L') & (RD.role == 'primary')].iloc[0]
L += [f'Result against rule L: {rl.reading}.', '',
      f'- **Tuned quantum arm against the tuned RBF SVM, both on the wide grids (W-rbf, F1, train-only preprocessing): '
      f"{label(a, b, {'ahead': 'gain', 'behind': 'loss', 'not separated': 'tie (not separated)'})}.** "
      f'Quantum minus RBF: {cell(a)} on seeds 0 to 9 and {cell(b)} on seeds 10 to 19. '
      f'Level within 0.01 F1: {str(a["level_within_0.01"]).lower()} and {str(b["level_within_0.01"]).lower()}. '
      f'Over the 20 pooled seeds (secondary): {cell(p)}.']
ra, rb = both('R-rbf')
L += [f'  The same comparison on the reported grids, from the fits of this run (30 quantum against 20 RBF points, R-rbf): '
      f'{cell(ra, True)} and {cell(rb, True)}; the reported values were -0.0043 (behind) and -0.0004 (not separated).']
for f, arm in (('DW-q', 'quantum arm'), ('DW-rbf', 'RBF arm')):
    a, b = both(f)
    words = {'ahead': 'gain for that arm', 'behind': 'loss for that arm (the wider grid selects worse settings)', 'not separated': 'no measurable change'}
    L += [f'- **Effect of the wider grid on the {arm} ({f}): {label(a, b, words)}.** Wide minus reported grid: {cell(a)} on seeds 0 to 9 and {cell(b)} on seeds 10 to 19.']
a, b = both('W-pool')
L += [f"- **Against the best of ten tuned classical candidates (W-pool, secondary): {label(a, b, {'ahead': 'gain', 'behind': 'loss', 'not separated': 'tie (not separated)'})}.** "
      f'{cell(a)} on seeds 0 to 9 and {cell(b)} on seeds 10 to 19. The classical candidates are those of the reported experiment, not refitted.']
for arm in ('quantum', 'rbf'):
    r = RD[(RD.rule == 'E') & (RD.role == 'primary') & RD.item.str.startswith(arm)].iloc[0]
    L += [f'- **Edge rule E, {arm} arm on its wide grid: {r.reading}.** Shares of picks on an edge, seeds 0 to 9: {r.seeds_0_9}; seeds 10 to 19: {r.seeds_10_19}.']
rp = RD[(RD.rule == 'P') & (RD.metric == 'f1')].iloc[0]
s = SH[(SH.metric == 'f1') & SH.family.isin(['A', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']) & (SH.seeds_set != 'pooled20')]
big = s.loc[s.shift_train_only_minus_transductive.abs().idxmax()]
L += [f'- **Preprocessing rule P (families A, B1 to B6, F1): {rp.reading}.** Seeds 0 to 9: {rp.seeds_0_9}; seeds 10 to 19: {rp.seeds_10_19}. '
      f'The largest shift of a family mean between the two variants is {big.shift_train_only_minus_transductive:+.4f} F1 (family {big.family}, {dict(SETS)[big.seeds_set]}).', '']

L += ['Difference = first model minus second, test F1 of the positive class, paired by seed, averaged over the 33 cells;',
      'interval = two-level patient-cluster bootstrap, 90 percent, 2,000 resamples; Holm over the three headline families',
      '(W-rbf, DW-q, DW-rbf), separately over the secondary families, and inside each band. A family is `ahead` or `behind`',
      'only if the Holm-adjusted exact sign-flip p is below 0.05 and the interval excludes zero; `not separated` is not a',
      'demonstrated equivalence.', '',
      '## What was run', '',
      '- 3 encoders (MedSigLIP v2, RAD-DINO, ViT-B/32 timm) x 11 qubit counts (2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16) = 33 cells,',
      '  seeds 0 to 19, two preprocessing arms (`train_only`, `transductive`): 1,320 units, all finished. Same rows, splits and',
      '  inner folds as the reported experiment (`fold_check.csv`: the fold signature of every encoder and seed equals the',
      '  reported one).',
      '- Quantum arm: class-weighted SVM on the exact fidelity kernel of the paper circuit, C in {0.01, 0.1, 1, 10, 100, 1000,',
      '  10000} x beta in {1/16, 1/8, 1/4, 1/2, 1, 2}, 42 points. RBF arm: class-weighted RBF SVM on the same PCA features, the',
      '  same seven values of C x gamma in {scale, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1}, 49 points. Both selected by inner',
      '  5-fold CV F1 on the same folds, ties to the first candidate with the reported grid first.',
      '- The picks on the reported grids (30 quantum points, 20 RBF points) are recomputed from the same fits.',
      '- Every grid fit of both arms has a solver cap of 20,000,000 iterations (the reported runs had none).',
      '- Fixed band models at C = 1 as in the band tables: quantum unweighted and class-weighted (beta 1 and 1/4), linear SVM and',
      '  RBF SVM unweighted and class-weighted, logistic regression.', '']

# ---- family tables
for prep, ttl in (('train_only', 'train-only preprocessing (primary)'), ('transductive', 'transductive preprocessing (sensitivity)')):
    for metric in ('f1', 'auc'):
        if prep == 'transductive' and metric == 'auc':
            continue
        L += [f'## Families, {metric.upper() if metric == "auc" else "F1"}, {ttl}', '']
        rows = []
        for f in ['W-rbf', 'DW-q', 'DW-rbf', 'R-rbf', 'Wq-rep', 'U-rbfw', 'U025-rbfw', 'W-pool']:
            r0 = fam('s0_9', f, prep, metric)
            rows.append([f + (' (headline)' if f in ('W-rbf', 'DW-q', 'DW-rbf') else ''), f'`{r0["first"]}` minus `{r0["second"]}`'] + [cell(fam(t, f, prep, metric), True) for t, _ in SETS])
        L += table(['Family', 'Contrast'] + [n for _, n in SETS], rows) + ['']
        if metric == 'auc':
            L += ['AUC verdicts are secondary and do not enter the readings.', '']
a0, b0 = both('W-rbf')
L += [f'Mean F1 over the 33 cells, train-only, seeds 0 to 9 / seeds 10 to 19: tuned quantum, wide grid {a0.mean_first:.4f} / {b0.mean_first:.4f}; tuned RBF, wide grid {a0.mean_second:.4f} / {b0.mean_second:.4f}; '
      f'tuned quantum, reported grid {fam("s0_9", "R-rbf").mean_first:.4f} / {fam("s10_19", "R-rbf").mean_first:.4f}; tuned RBF, reported grid {fam("s0_9", "R-rbf").mean_second:.4f} / {fam("s10_19", "R-rbf").mean_second:.4f} '
      '(`family_level.csv`, `model_means.csv`).', '']

# ---- edges
L += ['## Grid edges (`edge_shares.csv`, `plateau.csv`, `tuning_summary.csv`)', '',
      'Share of units whose inner-CV pick sits on an edge of its grid, train-only. Criterion of the runbook: at most 0.10 on',
      'every edge of the wide grids.', '']
rows = []
for tag, nm in SETS[:2]:
    for arm in ('quantum', 'rbf'):
        for grid in ('rep', 'wide'):
            e = E[(E.seeds_set == tag) & (E.prep == 'train_only') & (E.arm == arm) & (E.grid == grid)].set_index(['axis', 'side'])
            rows.append([f'{"Quantum" if arm == "quantum" else "RBF"}, {"reported" if grid == "rep" else "wide"} ({int(e.grid_points.iloc[0])}), {nm}'] +
                        [f'{e.loc[k, "share"]:.3f} ({e.loc[k, "edge_value"]})' for k in (('C', 'low'), ('C', 'high'), ('bandwidth', 'low'), ('bandwidth', 'high'))])
L += table(['Arm, grid, seeds', 'smallest C', 'largest C', 'smallest bandwidth', 'largest bandwidth'], rows) + ['']
over = E[(E.prep == 'train_only') & (E.grid == 'wide') & (E.seeds_set != 'pooled20') & (E.within_0_10.astype(str) == 'False')]
if len(over):
    L += ['Edges above 0.10 on the wide grids and their plateau check (mean over units of the best inner-CV F1 at the three values',
          'nearest the edge; `flat` if they differ by less than 0.001):', '']
    L += table(['Arm', 'Edge', 'Seeds', 'Share', 'Values', 'Mean best inner-CV F1', 'Range', 'Reading'],
               [[r.arm, f'{r.axis} {r.side}', dict(SETS)[r.seeds_set], f'{r.share:.3f}', r.plateau_values, r.plateau_mean_best_cv_f1, f'{r.plateau_range:.4f}', r.plateau_reading] for r in over.itertuples()]) + ['']
    if (over.plateau_reading == 'still moving').any():
        L += ['Where the reading is `still moving`, the grid is still limiting on that side by the rule of the runbook, and the',
              'comparison above holds for these grids only. There is no further widening in this folder.', '']
else:
    L += ['No edge of a wide grid is above 0.10.', '']
L += ['Share of picks at C = 10,000 and at C = 1,000 on the wide grids, train-only, seeds 0 to 9 / seeds 10 to 19: quantum '
      f'{pick_share("s0_9", "q_wide", "pick_C", "10000"):.3f} / {pick_share("s10_19", "q_wide", "pick_C", "10000"):.3f} and {pick_share("s0_9", "q_wide", "pick_C", "1000"):.3f} / {pick_share("s10_19", "q_wide", "pick_C", "1000"):.3f}; RBF '
      f'{pick_share("s0_9", "rbf_wide", "pick_C", "10000"):.3f} / {pick_share("s10_19", "rbf_wide", "pick_C", "10000"):.3f} and {pick_share("s0_9", "rbf_wide", "pick_C", "1000"):.3f} / {pick_share("s10_19", "rbf_wide", "pick_C", "1000"):.3f}.']
ch = TS[(TS.item == 'units_where_the_wide_grid_changes_the_pick') & (TS.prep == 'train_only') & (TS.seeds_set == 'pooled20')].set_index('classifier')
L += [f'The wide grid changes the pick in {int(ch.loc["q_wide", "count"])} of {int(ch.loc["q_wide", "units"])} quantum units and in {int(ch.loc["rbf_wide", "count"])} of {int(ch.loc["rbf_wide", "units"])} RBF units (20 seeds, train-only).', '']

# ---- cap
L += ['## Fits stopped at the iteration cap (`cap_summary.csv`, `nocap_sensitivity.csv`)', '']
c = CAP[(CAP.prep == 'train_only') & (CAP.seeds_set == 'pooled20')]
rows = []
for arm in ('quantum', 'rbf'):
    for C in ('1000', '10000', 'all', 'reported grid'):
        r = c[(c.arm == arm) & (c.C.astype(str) == C)].iloc[0]
        rows.append([arm, C, int(r.fold_fits), int(r.fold_fits_capped), f'{r.share_fold_fits_capped:.4f}', int(r.grid_points), int(r.refits_capped), f'{r.share_refits_capped:.4f}'])
    r = c[(c.arm == arm) & (c.C.astype(str) == 'picks of the wide grid')].iloc[0]
    rows.append([arm, 'picks of the wide grid', '', '', '', int(r.grid_points), int(r.points_with_a_capped_fold), f'{r.share_refits_capped:.4f}'])
L += table(['Arm', 'C', 'Fold fits', 'Fold fits at the cap', 'Share', 'Grid points (refits)', 'Refits at the cap (for the picks: picks with a capped fit)', 'Share'], rows) + ['',
     '20 seeds, train-only. A fit at the cap stays a candidate with the scores it reached. The selection repeated without any',
     'candidate that has a capped fit (unit aggregates, exact sign-flip p over seeds, no bootstrap):', '']
n = NC[NC.prep == 'train_only']
L += table(['Seeds', 'Quantum picks changed', 'RBF picks changed', 'Quantum minus RBF without capped candidates', 'Seeds above / below zero', 'p', 'Quantum minus RBF, all candidates'],
           [[dict(SETS)[r.seeds_set], int(r.quantum_picks_changed), int(r.rbf_picks_changed), f'{r.quantum_minus_rbf_without_capped:+.4f}', f'{int(r.wins)} / {int(r.losses)}', f'{r.p_signflip_two_sided:.3f}',
             f'{r.quantum_minus_rbf_all_candidates:+.4f}'] for r in n.itertuples()]) + ['']

# ---- bands under both variants
L += ['## Bands A and B under both preprocessing variants (`bands_family_level.csv`, `preprocessing_shift.csv`)', '',
      'Families as in `results/2026-11_bands_holm`: A unweighted quantum SVM minus unweighted linear SVM; A-rbf unweighted quantum',
      'SVM minus unweighted RBF SVM; B1, B2, B3 class-weighted quantum SVM (beta 1) minus class-weighted linear SVM, RBF SVM and',
      'CV-tuned RBF SVM; B4, B5, B6 the same with beta 1/4. All models at C = 1 except the CV-tuned RBF SVM. F1.', '']
rows = []
for tag, nm in SETS[:2]:
    for f in ['A', 'A-rbf', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']:
        r = SH[(SH.seeds_set == tag) & (SH.metric == 'f1') & (SH.family == f)].iloc[0]
        rows.append([nm, f, f'{r.mean_delta_train_only:+.4f} ({r.two_lo90_train_only:+.4f} to {r.two_hi90_train_only:+.4f}), {r.verdict_train_only}',
                     f'{r.mean_delta_transductive:+.4f} ({r.two_lo90_transductive:+.4f} to {r.two_hi90_transductive:+.4f}), {r.verdict_transductive}',
                     f'{r.shift_train_only_minus_transductive:+.4f}', 'yes' if r.same_verdict else 'no'])
L += table(['Seeds', 'Family', 'Train-only', 'Transductive', 'Shift', 'Same verdict'], rows) + ['']
m = MM[MM.seeds_set == 'pooled20'].set_index('classifier')
names = [('qsvm_unbal', 'quantum SVM, unweighted'), ('svm_linear_unbal', 'linear SVM, unweighted'), ('svm_rbf_unbal', 'RBF SVM, unweighted'), ('qsvm_bal', 'quantum SVM, class-weighted, beta 1'),
         ('qsvm_bal_b0.25', 'quantum SVM, class-weighted, beta 1/4'), ('svm_linear_bal', 'linear SVM, class-weighted'), ('svm_rbf_bal', 'RBF SVM, class-weighted'), ('rbf_rep', 'RBF SVM, CV-tuned, reported grid'),
         ('logreg_bal', 'logistic regression, class-weighted'), ('q_wide', 'quantum SVM, tuned, wide grid'), ('rbf_wide', 'RBF SVM, tuned, wide grid')]
L += ['Mean test F1 and share of fits without a positive prediction over the 660 units of the 20 seeds (`model_means.csv`):', '']
L += table(['Model', 'F1, train-only', 'F1, transductive', 'Difference', 'No positive prediction, train-only', 'No positive prediction, transductive'],
           [[nm, f'{m.loc[k, "mean_test_f1_train_only"]:.4f}', f'{m.loc[k, "mean_test_f1_transductive"]:.4f}', f'{m.loc[k, "f1_train_only_minus_transductive"]:+.4f}',
             f'{m.loc[k, "share_no_positive_prediction_train_only"]:.3f}', f'{m.loc[k, "share_no_positive_prediction_transductive"]:.3f}'] for k, nm in names]) + ['']
# Band C from the reported experiment (tracked files, not refitted)
try:
    d = os.path.join(RESULTS, '2026-11_bands_tuned_quantum')
    rows = []
    for fn, nm in (('family_level.csv', 'seeds 0 to 9'), ('holdout_family_level.csv', 'seeds 10 to 19')):
        t = pd.read_csv(os.path.join(d, fn))
        for f in ('U-pool', 'U-pool-6'):
            x = t[(t.family == f) & (t.metric == 'f1')].set_index('prep')
            rows.append([nm, f, f'{x.loc["train_only", "mean_delta"]:+.4f} ({x.loc["train_only", "two_lo90"]:+.4f} to {x.loc["train_only", "two_hi90"]:+.4f}), {x.loc["train_only", "verdict"]}',
                         f'{x.loc["transductive", "mean_delta"]:+.4f} ({x.loc["transductive", "two_lo90"]:+.4f} to {x.loc["transductive", "two_hi90"]:+.4f}), {x.loc["transductive", "verdict"]}'])
    L += ['Band C under both variants is already tracked in `results/2026-11_bands_tuned_quantum` (`family_level.csv`, `holdout_family_level.csv`; class-weighted',
          'quantum SVM at C = 1, beta 1, minus the best of ten tuned classical candidates; U-pool on all 33 cells, U-pool-6 on the six',
          'cells of the reported Band C) and is quoted here, not refitted:', '']
    L += table(['Seeds', 'Family', 'Train-only', 'Transductive'], rows) + ['']
except Exception as ex:                                                  # the quotation is optional
    L += [f'Band C under both variants: see `results/2026-11_bands_tuned_quantum` (could not be quoted here: {type(ex).__name__}).', '']

# ---- reproduction
L += ['## Reproduction of reported values (`repro_check.csv`, `fold_check.csv`)', '']
L += table(['Reference', 'Preprocessing', 'This run', 'Reference model', 'Units compared', 'Units with another F1', 'Largest difference', 'Picks differing', 'Mean, this run', 'Mean, reference'],
           [[r.reference, r.prep, r.this_run, r.reference_model, int(r.rows_compared), int(r.rows_differing_f1), f'{r.max_abs_diff_f1:.4f}', '' if pd.isna(r.picks_differing) else int(r.picks_differing),
             f'{r.mean_this_run:.4f}', f'{r.mean_reference:.4f}'] for r in RC.itertuples()]) + ['',
     'The fits are not bit-identical across compute nodes, as reported before for this pipeline.',
     f'Fold signatures: {int(FC.seeds_with_the_reported_signature.sum())} of {int(FC.seeds.sum())} (encoder, seed) pairs have the signature of the reported experiment; '
     f'training rows with a repeated patient: {int(FC.max_repeated_patient_rows.max())}; CPU types in the run: {int(FC.cpu_types_overall.max())}.', '']

L += ['## Limits', '',
      '- Post hoc: the reported results on both seed sets were known when this run was specified. Both seed sets share',
      '  images with earlier experiments and are not independent cohorts.',
      '- The readings hold for the grids of this folder. Where rule E is not met the grid is still used at an edge.',
      '- Fits at C = 10,000 can stop at the iteration cap; their shares and the selection without them are given above.',
      '- One circuit, one label, up to 16 qubits, exact noiseless kernels.',
      '- W-pool uses the classical candidates of the reported experiment without a refit; their grids were not widened.',
      '- A family that is `not separated` is not shown to be equivalent; "level within 0.01" is stated only where the interval',
      '  lies inside plus or minus 0.01 F1.', '',
      '## Files', '',
      '`RUNBOOK.md` (design, fixed rules, amendments), `run.py`, `analyze.py`, `make_readme.py`, `smoke.sbatch`, `run_wide.sbatch`,',
      '`run_help.sbatch`, `run_analysis.sbatch`, `REPRODUCE.md`, `checksums.md5`; `all_results.csv` (one row per unit and model),',
      '`grid_surface.csv`, `edge_shares.csv`, `plateau.csv`, `cap_summary.csv`, `nocap_sensitivity.csv`, `tuning_summary.csv`,',
      '`cells.csv`, `counts.csv`, `family_level.csv`, `reading.csv`, `bands_cells.csv`, `bands_family_level.csv`,',
      '`preprocessing_shift.csv`, `model_means.csv`, `fold_check.csv`, `repro_check.csv`, `summary.md` (all tables as written by',
      '`analyze.py`).']

txt = '\n'.join(L) + '\n'
assert chr(8212) not in txt
with open(os.path.join(HERE, 'README.md'), 'w') as f:
    f.write(txt)
print(txt)
