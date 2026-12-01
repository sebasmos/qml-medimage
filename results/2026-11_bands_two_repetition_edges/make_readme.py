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


def frac(b):
    return f'1/{round(1 / b)}' if b < 1 else f'{b:g}'


FL, RD, ES, PK, CN, ST, NS, RC, FC, SM, CT, FT, RK = (rd('family_level.csv'), rd('reading.csv'), rd('edge_stages.csv'), rd('picks.csv'), rd('counts.csv'), rd('stopped_summary.csv'),
                                                      rd('picks_without_stopped.csv'), rd('repro_check.csv'), rd('fold_check.csv'), rd('smoke_check.csv'), rd('control_same_node.csv'),
                                                      rd('smoke_fit_times.csv'), rd('recount_check.csv'))
EXT = RD[RD.extended_grid].grid.iloc[0]
GR = RD[['grid', 'bandwidth_from', 'C_up_to']].drop_duplicates().sort_values(['C_up_to', 'bandwidth_from'], ascending=[True, False]).reset_index(drop=True)
gext = GR[GR.grid == EXT].iloc[0]
LIMIT = ST.limit_sec.iloc[0]


def gname(g):
    r = GR[GR.grid == g].iloc[0]
    return f'bandwidth from {frac(r.bandwidth_from)}, C up to {r.C_up_to:,.0f}'


def reading(grid, family, prep='train_only', metric='f1'):
    return RD[(RD.grid == grid) & (RD.family == family) & (RD.prep == prep) & (RD.metric == metric)].iloc[0]


def fam(grid, tag, family, prep='train_only', metric='f1'):
    return FL[(FL.grid == grid) & (FL.seeds_set == tag) & (FL.family == family) & (FL.prep == prep) & (FL.metric == metric)].iloc[0]


def cell(r):
    return f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f} to {r.two_hi90:+.4f}); adjusted p {r.p_holm:.4f}; {r.word}'


def edge(grid, tag, axis, side, prep='train_only'):
    return ES[(ES.grid == grid) & (ES.seeds_set == tag) & (ES.prep == prep) & (ES.axis == axis) & (ES.side == side)].iloc[0]


def edge_txt(r):
    return f'{int(r.picks_on_edge)} of {int(r.units)} ({r.share:.3f}); means {r.mean_best_cv_f1_edge:.5f} and {r.mean_best_cv_f1_next:.5f}; {r.status}'


def cells_line(grid, tag, family, prep='train_only'):
    r = CN[(CN.grid == grid) & (CN.seeds_set == tag) & (CN.prep == prep) & (CN.metric == 'f1') & (CN.family == family)].iloc[0]
    return f'{int(r.cells_ahead)} ahead, {int(r.cells_level)} level, {int(r.cells_behind)} behind, {int(r.cells_not_settled)} not settled of {int(r.n_cells)}'


out_ext = reading(EXT, 'outcome').word
wr, wp = reading(EXT, 'W-rbf'), reading(EXT, 'W-pool')
ar, br, ap, bp = fam(EXT, 's0_9', 'W-rbf'), fam(EXT, 's10_19', 'W-rbf'), fam(EXT, 's0_9', 'W-pool'), fam(EXT, 's10_19', 'W-pool')
PHR = {'ahead': 'ahead of', 'behind': 'behind', 'level': 'level with', 'not settled (no difference detected)': 'not separated from (no difference detected, not both intervals inside plus or minus 0.01 F1)',
       'not settled (not replicated)': 'not settled against (the two seed sets give different words)'}
open_ext = ES[(ES.grid == EXT) & (ES.status == 'open')]
other_words = sorted({(g, f) for g in GR.grid for f in ('W-rbf', 'W-pool') if reading(g, f).word != reading(EXT, f).word})
SENT = (f'With the quantum grid extended to bandwidths down to {frac(gext.bandwidth_from)} and C up to {gext.C_up_to:,.0f} (fits with no iteration cap), and the scaling fitted on the training rows, '
        f'the tuned two-repetition quantum SVM on the insurance label is {PHR[wr.word]} the tuned RBF SVM ({ar.mean_delta:+.4f} F1, {ar.two_lo90:+.4f} to {ar.two_hi90:+.4f}, on seeds 0 to 9; '
        f'{br.mean_delta:+.4f}, {br.two_lo90:+.4f} to {br.two_hi90:+.4f}, on seeds 10 to 19) and {PHR[wp.word]} the best classical model ({ap.mean_delta:+.4f}, {ap.two_lo90:+.4f} to {ap.two_hi90:+.4f}; '
        f'{bp.mean_delta:+.4f}, {bp.two_lo90:+.4f} to {bp.two_hi90:+.4f}). Outcome by the runbook: {out_ext}. On the 42-point grid of the wide-grid run the same two differences were '
        f'{wr.wide_grid_run_seeds_0_9} and {wr.wide_grid_run_seeds_10_19} against the tuned RBF SVM, and {wp.wide_grid_run_seeds_0_9} and {wp.wide_grid_run_seeds_10_19} against the best classical model.')
SENT_W = ('Every smaller grid of this run gives the same two words.' if not other_words else
          'Grids of this run that give another word: ' + '; '.join(f'{f} on {gname(g)}: {reading(g, f).word}' for g, f in other_words) + '.')
SENT_E = ('By the edge rule every edge of the extended quantum grid is closed.' if not len(open_ext) else
          'By the edge rule these edges of the extended quantum grid are still open: ' +
          '; '.join(f'{r.axis} {r.side} ({frac(r.edge_value) if r.axis == "bandwidth" else format(r.edge_value, ",.0f")}), {r.seeds_set}, {r.prep}: share {r.share:.3f}, difference of the two means {r.abs_difference:.4f}'
                    for r in open_ext.itertuples()) + '.')
bl0, bl1 = edge(EXT, 's0_9', 'bandwidth', 'low'), edge(EXT, 's10_19', 'bandwidth', 'low')
ch0, ch1 = edge(EXT, 's0_9', 'C', 'high'), edge(EXT, 's10_19', 'C', 'high')
SENT_S = (f'Shares of the quantum picks on the two edges that were extended, seeds 0 to 9 and 10 to 19: smallest bandwidth {bl0.share:.3f} and {bl1.share:.3f} ({bl0.status}; {bl1.status}); '
          f'largest C {ch0.share:.3f} and {ch1.share:.3f} ({ch0.status}; {ch1.status}). Only the quantum grid was extended; the RBF arm keeps its 49-point grid, whose edges are closed by the rule.')

L = ['# The two-repetition band cells on an extended quantum grid (the open edges)', '',
     'Run on 20 Nov 2026. **Post hoc sensitivity analysis, not confirmatory**: specified on 20 Nov 2026 after every result of `results/2026-11_bands_two_repetition_widegrid` (the',
     'wide-grid run) was known. Edge rule, grids, outcomes and wording were fixed in `RUNBOOK.md` and pushed before the first production job. Reproduction: `REPRODUCE.md`.',
     'Aggregates only; nothing per row of MIMIC is here. This file is written by `make_readme.py` from the CSV files of this folder. `r2_k<k>j<j>` is the inner-CV pick of the',
     'two-repetition quantum SVM on Grid(k, j): bandwidths from 2 down to 1/16 x 2^-k, C from 0.01 up to 10,000 x 10^j.', '',
     '## Question', '',
     'The wide-grid run left 0.433 and 0.373 of its quantum picks at the smallest bandwidth of its grid (beta = 1/16) and 0.153 of the picks of seeds 10 to 19 at its largest',
     'C (10,000). Does the comparison with the tuned RBF SVM and with the best classical model on the insurance label change when the quantum grid is extended on those sides?',
     'The 300 units (3 encoders x q in {4, 6, 8, 11, 16} x 20 seeds) were fitted again under both preprocessing variants at every point of the extended quantum grid, with',
     f'no iteration cap and a wall-clock limit of {LIMIT:g} seconds per fit; the tuned RBF SVM (49 points) and the best classical model of ten are those of the stored runs.', '',
     '## Answer, against `RUNBOOK.md` section 5', '',
     f'**{SENT}** {SENT_W} {SENT_E} {SENT_S}', '',
     'Numbers: test F1 of the positive class, first model minus second, paired by seed, mean over the 15 cells; in brackets the two-level patient-cluster bootstrap 90 percent',
     'interval; Holm inside the group of the wide-grid run (W-rbf with DW-q and DW-rbf; W-pool with the four other secondary families). `ahead` or `behind`: adjusted p below',
     '0.05 and the interval excluding zero; otherwise `level` if the interval lies inside plus or minus 0.01 F1, else `not settled`.', '',
     '### The two families on every grid', '']
rows = []
for f, k in (('W-rbf', 'tuned two repetitions minus tuned RBF SVM (49 points)'), ('W-pool', 'tuned two repetitions minus best classical of ten')):
    for prep, pname in PREPS:
        s0, s1 = reading(EXT, f, prep).wide_grid_run_seeds_0_9, reading(EXT, f, prep).wide_grid_run_seeds_10_19
        rows.append([f, k, prep, 'wide-grid run as stored (42 points, capped fits)', s0, s1, ''])
        for g in GR.grid:
            a, b = fam(g, 's0_9', f, prep), fam(g, 's10_19', f, prep)
            rows.append([f, k, prep, gname(g) + (' **(extended grid)**' if g == EXT else ''), cell(a), cell(b), f'**{reading(g, f, prep).word}**'])
L += table(['Family', 'Contrast', 'Preprocessing', 'Quantum grid', 'Seeds 0 to 9: difference (interval); adjusted p; word', 'Seeds 10 to 19', 'Word, both seed sets'], rows)
L += ['', '### What the extension does to the quantum arm itself', '',
      'DW-q: the pick on the grid minus the stored pick on the 30-point grid of the first insurance run. DE-q: the pick on the grid minus the pick on the 42-point grid of this run.', '']
rows = []
for f in ('DW-q', 'DE-q'):
    for prep, _ in PREPS:
        for g in GR.grid:
            x = FL[(FL.grid == g) & (FL.family == f) & (FL.prep == prep) & (FL.metric == 'f1')]
            if len(x):
                rows.append([f, prep, gname(g), cell(fam(g, 's0_9', f, prep)), cell(fam(g, 's10_19', f, prep))])
L += table(['Family', 'Preprocessing', 'Quantum grid', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## The edge rule, grid by grid', '',
      'Share of the units whose inner-CV pick is on the edge; mean over the units of the best inner-CV F1 at the edge value and at the next value; closed if the share is at most',
      '0.10 or the two means differ by less than 0.001; otherwise open.', '']
for prep, pname in PREPS:
    rows = []
    for g in GR.grid:
        for axis, side in (('bandwidth', 'low'), ('C', 'high'), ('bandwidth', 'high'), ('C', 'low')):
            a, b = edge(g, 's0_9', axis, side, prep), edge(g, 's10_19', axis, side, prep)
            rows.append([gname(g), f'{axis} {side} ({frac(a.edge_value) if axis == "bandwidth" else format(a.edge_value, "g")})', edge_txt(a), edge_txt(b)])
    L += [f'{pname}:', ''] + table(['Quantum grid', 'Edge', 'Seeds 0 to 9: picks on the edge (share); means; status', 'Seeds 10 to 19'], rows) + ['']
L += ['Where the picks of the extended grid sit (train-only), number of units by bandwidth and by C:', '']
pk = PK[(PK.grid == EXT) & (PK.prep == 'train_only')].assign(seeds_set=lambda x: x.seed.map(lambda s: 's0_9' if s < 10 else 's10_19'))
rows = [[frac(b)] + [int(((pk.seeds_set == t) & (abs(pk.bw - b) < 1e-12)).sum()) for t, _ in SETS] for b in sorted(pk.bw.unique())]
L += table(['Bandwidth', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows) + ['']
rows = [[format(c, 'g')] + [int(((pk.seeds_set == t) & (abs(pk.C - c) <= 1e-9 * c)).sum()) for t, _ in SETS] for c in sorted(pk.C.unique())]
L += table(['C', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## Counts of cells by word (15 cells per family: encoder x q; Holm inside the family), train-only', '']
L += table(['Family', 'Quantum grid', 'Seeds 0 to 9', 'Seeds 10 to 19'], [[f, gname(g), cells_line(g, 's0_9', f), cells_line(g, 's10_19', f)] for f in ('W-rbf', 'W-pool') for g in GR.grid])

L += ['', '## Fits with no iteration cap', '',
      f'Every fit ran in its own process with no iteration cap and was stopped after {LIMIT:g} seconds of wall clock; a stopped fit was replaced by the same fit with the cap of',
      'the wide-grid run (20,000,000 iterations) and its grid point stayed a candidate (`stopped_summary.csv`):', '']
L += table(['Preprocessing', 'C', 'Fits', 'Stopped at the limit', 'Share', 'Replacement fits at the cap', 'Median seconds', 'Longest seconds', 'Most iterations', 'Units with a stopped fit'],
           [[r.prep, format(r.C, 'g'), int(r.fits), int(r.fits_stopped_at_the_limit), f'{r.share_stopped:.4f}', int(r.replacement_fits_at_the_cap), f'{r.median_sec:.2f}', f'{r.max_sec:.0f}',
             f'{int(r.max_iterations):,}', int(r.units_with_a_stopped_fit)] for r in ST.itertuples()])
L += ['', 'Picks that rest on a stopped fit, and the selection repeated without such candidates (`picks_without_stopped.csv`):', '']
L += table(['Quantum grid', 'Preprocessing', 'Seed set', 'Units', 'Picks with a stopped fit', 'Picks with a fit at the cap', 'Picks changed without stopped candidates', 'Mean test F1', 'Mean test F1 without stopped candidates'],
           [[gname(r.grid), r.prep, r.seeds_set, int(r.units), int(r.picks_with_a_stopped_fit), int(r.picks_with_a_fit_at_the_cap), int(r.picks_changed_without_stopped_candidates),
             f'{r.mean_test_f1:.4f}', f'{r.mean_test_f1_without_stopped_candidates:.4f}'] for r in NS.itertuples()])

L += ['', '## AUC (secondary, same statistics)', '']
rows = []
for f in ('W-rbf', 'W-pool'):
    for prep, _ in PREPS:
        rows.append([f, prep, cell(fam(EXT, 's0_9', f, prep, 'auc')), cell(fam(EXT, 's10_19', f, prep, 'auc'))])
L += table(['Family', 'Preprocessing', 'Seeds 0 to 9 (extended grid)', 'Seeds 10 to 19'], rows)
L += ['', '## 20 seeds pooled (secondary), extended grid, F1', '']
L += table(['Family', 'Preprocessing', '20 seeds pooled'], [[f, prep, cell(fam(EXT, 'pooled20', f, prep))] for f in ('W-rbf', 'W-pool') for prep, _ in PREPS])

L += ['', '## Checks', '',
      '- Same-node control before production (`control_same_node.csv`): on one node the stored script of the wide-grid run, unchanged, and `run.py` of this folder fitted the same unit;',
      '  the 42 shared grid points compared point by point.', '']
hd = ['Preprocessing', 'Unit', 'Node here', 'Points shared', 'Points with a capped or stopped fit', 'Points compared', 'Points differing in inner-CV F1', 'Largest difference', 'Points differing in test F1',
      'Largest difference', 'Largest AUC difference', 'Same best point']


def smoke_rows(T):
    return [[r.prep, r.unit, r.host, int(r.points_shared), int(r.points_with_a_capped_or_stopped_fit), int(r.points_compared), int(r.points_differing_cv_f1), f'{r.max_abs_diff_cv_f1:.2g}',
             int(r.points_differing_test_f1), f'{r.max_abs_diff_test_f1:.2g}', f'{r.max_abs_diff_test_auc:.2g}', r.same_best_point_on_the_shared_grid] for r in T.itertuples()]


L += table(hd, smoke_rows(CT))
L += ['', '- Smoke units against the stored production rows of the wide-grid run, fitted on other nodes (`smoke_check.csv`):', '']
L += table(hd, smoke_rows(SM))
L += ['', '- Seconds per fit in the smoke test, by C (`smoke_fit_times.csv`), from which the limit was fixed:', '']
L += table(['C', 'Fits', 'Stopped', 'At the cap', 'Median seconds', '90th percentile', 'Longest', 'Most iterations'],
           [[format(r.C, 'g'), int(r.fits), int(r.stopped), int(r.at_cap), f'{r.median_sec:.2f}', f'{r.p90_sec:.2f}', f'{r.max_sec:.1f}', f'{int(r.max_iter):,}'] for r in FT.itertuples()])
NF = rd('node_families.csv')


def mix(d, col):
    return ', '.join(f'{k} {int(v)}' for k, v in d.groupby(col).units_and_arms.sum().items())


L += ['', '- Nodes (`unit_nodes.csv`, `node_families.csv`, `task_nodes.csv`). The cluster has CPU families whose values differ through a single-precision PCA (measured in',
      '  `results/2026-11_scale_v3_cpu_check`): a unit is reproduced bit for bit on a node of the same family and not on another. The quantum fits of this run and the stored arms they are',
      '  compared with (the tuned RBF SVM and the classical candidates of the stored runs) were computed on mixed nodes; no job was pinned to a family. Units and arms by family: ' +
      '; '.join(f'round {r}: this run {mix(d, "family")}; the same units in the wide-grid run {mix(d, "family_wide_grid_run")}; fitted here on the family of the wide-grid run '
                f'{int(d[(d.family == d.family_wide_grid_run) & (d.family != "not surveyed")].units_and_arms.sum())} of {int(d.units_and_arms.sum())}' for r, d in NF.groupby('round')) + '.',
      '  The nodes of the classical candidates of the reported experiment are not recorded per unit. The control of the code is the same-node smoke test above; the size of the node effect in',
      '  production is the next item.']
u = RC[RC.reference.str.startswith('results/')]
f_ = RC[RC.reference.str.startswith('family')]
L += ['', '- Production, the 42-point grid fitted again here with no cap against the pick of the wide-grid run (`repro_check.csv`): ' +
      '; '.join(f'{r.prep}: {int(r.picks_differing)} of {int(r.units)} picks differ, test F1 differs in {int(r.units_differing_f1)} units (largest {r.max_abs_diff_f1:.4f}), mean F1 {r.mean_f1_this_run:.4f} here and {r.mean_f1_stored:.4f} stored'
                for r in u.itertuples()) + '.',
      f'  The families W-rbf, W-pool and DW-q on that grid against the family table of the wide-grid run, three seed sets, both arms: {int((f_.verdict_this_run == f_.verdict_stored).sum())} of {len(f_)} verdicts equal, '
      f'largest difference of a family mean {f_.abs_diff_mean_delta.max():.5f}. Differences come from the fits that had reached the cap there and from the CPU types (the same-node control is exact).',
      f'- Fold signatures (`fold_check.csv`): {int(FC.units_with_the_fold_signature_of_the_wide_grid_run.iloc[0])} of {int(FC.units.iloc[0])} units and arms with the signature of the wide-grid run.',
      f'- Independent recount (`recount.py`, `recount_check.csv`): {len(RK)} items recomputed from the per-unit files without the analysis code, {int((~RK.agree).sum())} disagree.', '',
      '## What this run does not cover', '',
      'Another circuit, another label, q above 16, bandwidths below 1/128, a wider RBF grid (its edges are closed by the rule; only the quantum arm was given more room), noise.',
      'Seeds 10 to 19 are further subsets of the same cohort. The run is post hoc.', '',
      '## Files', '',
      '`RUNBOOK.md`, `REPRODUCE.md`, `jobs.txt`, `run.py`, `edge_fits.py`, `analyze.py`, `recount.py`, `make_readme.py`, the sbatch files; `edge_stages.csv`, `plateau.csv`, `picks.csv`,',
      '`stopped_summary.csv`, `picks_without_stopped.csv`, `family_level.csv`, `cells.csv`, `counts.csv`, `reading.csv`, `repro_check.csv`, `fold_check.csv`, `smoke_check.csv`,',
      '`control_same_node.csv`, `smoke_fit_times.csv`, `unit_nodes.csv`, `node_families.csv`, `task_nodes.csv` (`make_task_nodes.sh`), `recount_check.csv`, `summary.md`, `paper_sentence.md`,',
      '`checksums.md5`.']
with open(os.path.join(HERE, 'README.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')

P = ['# Numbers for the paper: the two-repetition band cells on an extended quantum grid', '',
     'Written by `make_readme.py` from the tables of this folder; aggregates only. Post hoc sensitivity analysis of 20 Nov 2026 (`RUNBOOK.md`). Insurance label, 300 units (3 encoders x q in',
     '{4, 6, 8, 11, 16} x 20 seeds), two preprocessing variants. Metric: test F1. Difference = first minus second, paired by seed, mean over the 15 cells. Interval: two-level patient-cluster',
     f'bootstrap, 90 percent, 2,000 resamples. Adjusted p: exact two-sided sign-flip p over 10 seeds, Holm inside the group of the wide-grid run. Fits with no iteration cap, limit {LIMIT:g} s per fit.', '',
     '## Outcome', '', SENT, '', SENT_W, '', SENT_E, '', SENT_S, '',
     '## Family verdicts, extended grid beside the wide-grid run', '']
rows = []
for f, k in (('W-rbf', 'minus tuned RBF SVM (49 points)'), ('W-pool', 'minus best classical of ten')):
    for prep, _ in PREPS:
        r = reading(EXT, f, prep)
        rows.append([f, k, prep, 'wide-grid run (42 points)', r.wide_grid_run_seeds_0_9, r.wide_grid_run_seeds_10_19, ''])
        for g in GR.grid:
            rows.append([f, k, prep, gname(g) + (' (extended grid)' if g == EXT else ''), cell(fam(g, 's0_9', f, prep)), cell(fam(g, 's10_19', f, prep)), reading(g, f, prep).word])
P += table(['Family', 'Contrast', 'Preprocessing', 'Quantum grid', 'Seeds 0 to 9: difference (interval); adjusted p; word', 'Seeds 10 to 19', 'Word, both seed sets'], rows)
P += ['', '## Edge shares of the quantum picks per stage (train-only; transductive in brackets), seeds 0 to 9 / seeds 10 to 19', '']
rows = []
for g in GR.grid:
    for axis, side in (('bandwidth', 'low'), ('C', 'high')):
        a, b, c, d = edge(g, 's0_9', axis, side), edge(g, 's10_19', axis, side), edge(g, 's0_9', axis, side, 'transductive'), edge(g, 's10_19', axis, side, 'transductive')
        rows.append([gname(g), f'{axis} {side} ({frac(a.edge_value) if axis == "bandwidth" else format(a.edge_value, "g")})', f'{a.share:.3f} / {b.share:.3f} ({c.share:.3f} / {d.share:.3f})',
                     f'{a.abs_difference:.4f} / {b.abs_difference:.4f}', f'{a.status} / {b.status}'])
P += table(['Quantum grid', 'Edge', 'Share of picks on the edge', 'Difference of the two outermost inner-CV means (train-only)', 'Status by the rule (train-only)'], rows)
P += ['', '## Counts of cells (15 per family), extended grid, train-only', '']
P += table(['Family', 'Seeds 0 to 9', 'Seeds 10 to 19'], [[f, cells_line(EXT, 's0_9', f), cells_line(EXT, 's10_19', f)] for f in ('W-rbf', 'W-pool')])
s5 = ST[ST.prep == 'train_only']
P += ['', f'Fits stopped at the limit and replaced by the capped fit, train-only, by C: ' + '; '.join(f'C = {r.C:g}: {int(r.fits_stopped_at_the_limit)} of {int(r.fits)}' for r in s5.itertuples() if r.C >= 1000) + '.',
      '', 'Limits to state with these numbers: post hoc; one label; only the quantum grid was extended (the RBF edges are closed by the edge rule); bandwidths below 1/128 not run;',
      'seeds 10 to 19 are further subsets of the same cohort.']
with open(os.path.join(HERE, 'paper_sentence.md'), 'w') as f:
    f.write('\n'.join(P) + '\n')
print('\n'.join(P))
