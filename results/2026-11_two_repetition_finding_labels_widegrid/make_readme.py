#!/usr/bin/env python
"""make_readme.py: writes README.md and paper_sentence.md of this folder from the tracked aggregate files of this
folder and, for the values printed beside, of results/2026-11_two_repetition_finding_labels (the first run). Every
number and every word is read from a CSV or JSON file; it computes nothing new. Run after analyze.py compare and
recount.py:  python make_readme.py"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D1 = os.path.join(os.path.dirname(HERE), '2026-11_two_repetition_finding_labels')
LABELS = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
ENC = {'medsiglip-v2': 'MedSigLIP v2', 'rad-dino': 'RAD-DINO', 'vit-b32-timm': 'ViT-B/32'}
SHARED = ['medsiglip-v2', 'rad-dino']
PRIMARY = [('T-best', 'the best classical model (best of ten tuned candidates)', 'best classical of ten'), ('T-rbf', 'the tuned RBF SVM on the same PCA features', 'tuned RBF SVM')]
SETS = [('disc', '', 'seeds 0 to 9'), ('hold', 'holdout_', 'seeds 10 to 19')]
PREPS = [('train_only', 'scaling fitted on the training rows (primary)'), ('transductive', 'band-table path (last scaling step on training plus test rows)')]


def rd(name, base=HERE):
    return pd.read_csv(os.path.join(base, name))


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


def cell(r, s):
    return f"{r[f'mean_delta_{s}']:+.4f} ({r[f'two_lo90_{s}']:+.4f} to {r[f'two_hi90_{s}']:+.4f}); adjusted p {r[f'p_holm_{s}']:.4f}; {r[f'verdict_{s}']}"


def short(r, s):
    return f"{r[f'mean_delta_{s}']:+.4f} ({r[f'two_lo90_{s}']:+.4f} to {r[f'two_hi90_{s}']:+.4f}); {r[f'verdict_{s}']}"


J, GJ = json.load(open(os.path.join(HERE, 'counts_check.json'))), json.load(open(os.path.join(HERE, 'grids.json')))
REP, AC, ES, ST, FR, RK = rd('replication.csv'), rd('answer_counts.csv'), rd('edge_stages.csv'), rd('stopped_summary.csv'), rd('family_repro_check.csv'), rd('recount_check.csv')
RC = pd.concat([rd('repro_check.csv'), rd('holdout_repro_check.csv')], ignore_index=True)
SM, CT, FT = rd('smoke_check.csv'), rd('control_same_node.csv'), rd('smoke_fit_times.csv')
VC, VJ = rd('label_counts_vit_summary.csv'), rd('join_check_vit.csv')
R1, A1 = rd('replication.csv', D1), rd('answer_counts.csv', D1)
TS = {(p, s): rd(f'{p}_{pre}tuning_summary.csv') for p, _ in PREPS for s, pre, _ in SETS}
CNT = {(p, s): rd(f'{p}_{pre}counts.csv') for p, _ in PREPS for s, pre, _ in SETS}
OV = {(p, s): rd(f'{p}_{pre}overall_level.csv') for p, _ in PREPS for s, pre, _ in SETS}
P20 = {p: (rd(f'{p}_pooled20_label_level.csv'), rd(f'{p}_pooled20_overall_level.csv')) for p, _ in PREPS}
LIMIT = ST.limit_sec.iloc[0]


def rep(level, contrast, label='all labels', model='all encoders of the level', prep='train_only', metric='f1'):
    g = REP[(REP.prep == prep) & (REP.level == level) & (REP.metric == metric) & (REP.contrast == contrast) & (REP.label == label) & (REP.model == model)]
    return g.iloc[0]


def rep1(level, contrast, label='all labels', model='both encoders'):
    g = R1[(R1.level == level) & (R1.metric == 'f1') & (R1.contrast == contrast) & (R1.label == label) & (R1.model == model)]
    return g.iloc[0]


def ac(contrast, prep='train_only'):
    return AC[(AC.prep == prep) & (AC.metric == 'f1') & (AC.contrast == contrast)].iloc[0]


def count_line(a):
    return f'ahead on {int(a.labels_ahead)}, level on {int(a.labels_level)}, behind on {int(a.labels_behind)} and not settled on {int(a.labels_not_settled)} of the {int(a.labels)} labels'


def cells_line(contrast, s, prep='train_only', label='all labels'):
    c = CNT[(prep, s)]
    r = c[(c.metric == 'f1') & (c.contrast == contrast) & (c.label == label)].iloc[0]
    return f'{int(r.cells_ahead)} ahead, {int(r.cells_level)} level, {int(r.cells_behind)} behind, {int(r.cells_not_settled)} not settled of {int(r.n_cells)}'


def grid_txt(arm):
    g = GJ[arm]
    return f"C in {{{', '.join(format(float(c), 'g') for c in sorted(g['C']))}}} x {'beta' if arm == 'quantum' else 'gamma'} in {{{', '.join(g['bw'])}}} ({len(g['C']) * len(g['bw'])} points)"


leads = REP[(REP.level == 'label') & (REP.prep == 'train_only') & (REP.lead == True)]                 # noqa: E712
ab, ar_ = ac('T-best'), ac('T-rbf')
a1b, a1r = A1[(A1.metric == 'f1') & (A1.contrast == 'T-best')].iloc[0], A1[(A1.metric == 'f1') & (A1.contrast == 'T-rbf')].iloc[0]
ahead_rbf = REP[(REP.level == 'label') & (REP.prep == 'train_only') & (REP.metric == 'f1') & (REP.contrast == 'T-rbf') & (REP.word == 'ahead')]
ob, orb = rep('all labels together', 'T-best'), rep('all labels together', 'T-rbf')
if len(leads):
    HEAD = f'The lead extends to a real label: {", ".join(leads.label)}.'
elif int(ab.labels_ahead) == 0 and len(ahead_rbf) == 0:
    HEAD = ('With wide grids on both arms, the scaling fitted on the training rows and three encoders, no chest finding label shows the tuned two-repetition quantum SVM ahead of the '
            'tuned RBF SVM or of the best classical model in both seed sets.')
else:
    HEAD = ('No label is a lead, but some label is ahead of a comparator in both seed sets: ' +
            '; '.join([f'{l} against the tuned RBF SVM' for l in ahead_rbf.label] +
                      [f'{r.label} against the best classical model ({r.word_detail})' for r in REP[(REP.level == "label") & (REP.prep == "train_only") & (REP.metric == "f1") & (REP.contrast == "T-best") & (REP.word == "ahead")].itertuples()]) + '.')
SENT = (f'{HEAD} Against the best classical model it is {count_line(ab)} (first run, two encoders, its grids, band-table preprocessing: {count_line(a1b)}); against the tuned RBF SVM it is '
        f'{count_line(ar_)} (first run: {count_line(a1r)}).')
SENT_ALL = (f'All six labels together, against the best classical model: {cell(ob, "disc")} on seeds 0 to 9 and {cell(ob, "hold")} on seeds 10 to 19 (word: {ob.word}); '
            f'against the tuned RBF SVM: {cell(orb, "disc")} and {cell(orb, "hold")} (word: {orb.word}).')
chg = []
for con, _, nm in PRIMARY:
    for lab in LABELS:
        a, b = rep('label', con, lab), rep1('label', con, lab)
        if a.word != b.word:
            chg.append(f'{lab} against the {nm}: {b.word} in the first run, {a.word} here')
SENT_CHG = ('Every label has the same word as in the first run for both comparators.' if not chg else 'Labels whose word differs from the first run: ' + '; '.join(chg) + '.')
open_edges = [f"{arm} arm: {', '.join(GJ[arm]['open_after_third_value'])}" for arm in ('quantum', 'rbf') if GJ[arm]['open_after_third_value']]
SENT_G = (f'Final grids by the edge rule: quantum {grid_txt("quantum")}; RBF {grid_txt("rbf")}. ' +
          ('Every edge of both final grids is closed by the rule.' if not open_edges else 'Edges still open after their third further value: ' + '; '.join(open_edges) + '.'))

L = ['# The two-repetition feature map on the six chest finding labels: wide grids, train-only scaling, three encoders', '',
     'Run on 20 Nov 2026. **Post hoc**: specified on 20 Nov 2026 after every result of `results/2026-11_two_repetition_finding_labels` (the first run) and of the insurance runs was known',
     '(`RUNBOOK.md`). Edge rule, grids, decision rule and wording were fixed in `RUNBOOK.md` and pushed before the first production job; the edge rule read inner-CV values only; the tables of',
     'seeds 0 to 9 were frozen (`freeze.json`) and pushed before any test value of seeds 10 to 19 was read. Reproduction: `REPRODUCE.md`. Aggregates only; nothing per row of MIMIC is here.',
     'This file is written by `make_readme.py` from the CSV files of this folder and of the first run.', '',
     '## Question', '',
     'The first run stated three limits: grids not extended, band-table preprocessing only, two encoders. Do its two readings (level with the tuned RBF SVM, behind the best classical model)',
     'hold with wide grids on both arms extended by an edge rule, with the scaling fitted on the training rows (primary; the band-table path beside it), and with ViT-B/32 as third encoder?',
     f'Six labels x three encoders x q in {{4, 6, 8, 11, 16}} x 20 seeds, both preprocessing variants; fits with no iteration cap and a wall-clock limit of {LIMIT:g} seconds per fit.', '',
     '## Answer, against `RUNBOOK.md` section 5', '',
     f'**{SENT}** {SENT_ALL} {SENT_CHG} {SENT_G}', '',
     'Rule: test F1 of the finding, tuned two-repetition quantum SVM minus the comparator, averaged over the 15 cells of a label (3 encoders x 5 qubit counts) within each seed; exact sign-flip',
     'p over the 10 seeds, Holm over the six labels; two-level patient-cluster bootstrap 90 percent interval. `ahead` or `behind`: adjusted p below 0.05 and the interval excluding zero;',
     'otherwise `level` if the interval lies inside plus or minus 0.01 F1, else `not settled`. A word counts only if both seed sets give it. A lead needs `ahead` of the best classical model in',
     'both seed sets and a positive difference in all three encoders.', '']
for con, name, nm in PRIMARY:
    L += [f'### Against {name} (contrast {con}), train-only scaling, final grids', '']
    rows = []
    for lab in LABELS:
        r, s2, f1 = rep('label', con, lab), rep('label, two shared encoders', con, lab), rep1('label', con, lab)
        rows.append([lab, cell(r, 'disc'), cell(r, 'hold'), f'**{r.word_detail}**', f'{short(s2, "disc")} / {short(s2, "hold")}', f'{short(f1, "disc")} / {short(f1, "hold")}', f1.word])
    r, s2, f1 = rep('all labels together', con), rep('all labels together, two shared encoders', con), rep1('all labels together', con)
    rows.append(['all six labels together', cell(r, 'disc'), cell(r, 'hold'), f'**{r.word}**', f'{short(s2, "disc")} / {short(s2, "hold")}', f'{short(f1, "disc")} / {short(f1, "hold")}', f1.word])
    L += table(['Label', 'Seeds 0 to 9: difference (90 percent interval); adjusted p; verdict', 'Seeds 10 to 19', 'Word by the rule', 'This run, the two shared encoders only (seeds 0 to 9 / 10 to 19)',
                'First run (two encoders, its grids, band-table)', 'Word of the first run'], rows)
    a = ac(con)
    L += ['', f'Cells (label x encoder x q; Holm inside the label): seeds 0 to 9 {cells_line(con, "disc")}; seeds 10 to 19 {cells_line(con, "hold")}.', '']

L += ['### The same with the band-table preprocessing (secondary arm), final grids', '']
rows = []
for con, _, nm in PRIMARY:
    for lab in LABELS + ['all labels']:
        r = rep('label' if lab != 'all labels' else 'all labels together', con, lab, prep='transductive')
        rows.append([nm, lab, cell(r, 'disc'), cell(r, 'hold'), r.word])
L += table(['Comparator', 'Label', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Word'], rows)
tb, tr_ = ac('T-best', 'transductive'), ac('T-rbf', 'transductive')
L += ['', f'Band-table arm, labels by word: against the best classical model {count_line(tb)}; against the tuned RBF SVM {count_line(tr_)}.', '',
      '## The edge rule and the final grids', '',
      'An edge is closed if at most 0.10 of the units of a seed set (900 per preprocessing arm) pick its value, or if the mean best inner-CV F1 at the edge value and at the next value differ by less',
      'than 0.001; an open edge is extended by the next value of its list, at most three times. One grid for all units: an edge is extended if it is open in either seed set of either arm.', '']
rows = []
for r in ES.itertuples():
    rows.append([r.arm, int(r.step), r.prep, r.seeds_set, f'{r.axis} {r.side} ({r.edge_value})', f'{int(r.picks_on_edge)} of {int(r.units)} ({r.share:.3f})',
                 f'{r.mean_best_cv_f1_edge:.5f} and {r.mean_best_cv_f1_next:.5f} ({r.abs_difference:.5f})', r.status])
L += table(['Arm', 'Step', 'Preprocessing', 'Seed set', 'Edge', 'Picks on the edge (share)', 'Means at the edge value and at the next (difference)', 'Status'], rows)
for arm in ('quantum', 'rbf'):
    g = GJ[arm]
    L += ['', f"{arm} arm: {g['steps']} extension step(s); further values used: " + (', '.join(f'{k}: {v}' for k, v in g['further_values_used'].items() if v) or 'none') +
          f"; final grid {grid_txt(arm)}; edges open after the third further value: {', '.join(g['open_after_third_value']) or 'none'}."]
L += ['', 'Shares per label: `edge_shares_by_label.csv`. Mean best inner-CV F1 per value: `plateau.csv`.', '',
      '## By label and encoder (primary contrasts, F1, train-only; Holm over the 18 label and encoder groups)', '']
for con, name, nm in PRIMARY:
    rows = []
    for lab in LABELS:
        for m in ENC:
            r = rep('label and encoder', con, lab, m)
            f1 = f'{short(rep1("label and encoder", con, lab, m), "disc")} / {short(rep1("label and encoder", con, lab, m), "hold")}' if m in SHARED else 'not run'
            rows.append([lab, ENC[m], cell(r, 'disc'), cell(r, 'hold'), r.word, f1])
    L += [f'Against {name} ({con}):', ''] + table(['Label', 'Encoder', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Word', 'First run (seeds 0 to 9 / 10 to 19)'], rows) + ['']

L += ['## Every verdict in favour of the quantum model and every verdict against it (primary contrasts, F1, train-only, same weight)', '']
rows = []
for level in ('all labels together', 'label', 'label and encoder'):
    g = REP[(REP.prep == 'train_only') & (REP.level == level) & (REP.metric == 'f1') & REP.contrast.isin(['T-rbf', 'T-best'])]
    for _, r in g.iterrows():
        for s, _, sname in SETS:
            if r[f'verdict_{s}'] in ('ahead', 'behind'):
                rows.append([r[f'verdict_{s}'], sname, level, r.contrast, r.label, ENC.get(r.model, 'all'), cell(r, s),
                             'same verdict in the other seed set' if r.verdict_disc == r.verdict_hold else f"other seed set: {r['verdict_hold' if s == 'disc' else 'verdict_disc']}"])
rows.sort(key=lambda x: (x[0], x[2], x[3], x[4], x[5], x[1]))
L += [f'Rows with the verdict `ahead`: {sum(1 for x in rows if x[0] == "ahead")}. Rows with the verdict `behind`: {sum(1 for x in rows if x[0] == "behind")}.', '']
if rows:
    L += table(['Verdict', 'Seed set', 'Level', 'Contrast', 'Label', 'Encoder', 'Difference (interval); adjusted p; verdict', 'Replication'], rows)

L += ['', '## Other contrasts, all labels together (no adjustment, no verdict), train-only', '',
      'DG-q, DG-rbf: the pick on the final grid minus the pick on the grid of the first run, per arm (what the wider grids do). G1-rbf, G1-best: the two primary contrasts on the grids of the',
      'first run. C1-: the two-repetition map at C = 1, beta = 1. T-best-pca, T-best-full: against the best of five on the PCA features, on the full embedding.', '']
rows = []
o0, o1 = OV[('train_only', 'disc')], OV[('train_only', 'hold')]
for con in [c for c in o0[o0.metric == 'f1'].contrast if c not in ('T-rbf', 'T-best')]:
    a, b = o0[(o0.metric == 'f1') & (o0.contrast == con)].iloc[0], o1[(o1.metric == 'f1') & (o1.contrast == con)].iloc[0]
    rows.append([con, a.role, f'{a["first"]} minus {a.second}', f'{a.mean_delta:+.4f} ({a.two_lo90:+.4f} to {a.two_hi90:+.4f}); raw p {a.p_signflip_two_sided:.4f}',
                 f'{b.mean_delta:+.4f} ({b.two_lo90:+.4f} to {b.two_hi90:+.4f}); raw p {b.p_signflip_two_sided:.4f}'])
L += table(['Contrast', 'Role', 'Models', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)
L += ['', 'Mean test F1 over all cells (train-only; band-table in brackets), seeds 0 to 9 / seeds 10 to 19:', '']
rows = []
for clf, nm in (('r2_tuned', 'two repetitions, final grid'), ('r2_g1', 'two repetitions, grid of the first run'), ('r2_C1', 'two repetitions, C = 1'), ('svm_rbf_cv', 'RBF SVM, final grid'),
                ('rbf_g1', 'RBF SVM, grid of the first run'), ('svm_rbf_bal', 'RBF SVM, C = 1')):
    v = {}
    for p, _ in PREPS:
        for s, _, _ in SETS:
            t = TS[(p, s)]
            v[(p, s)] = float(t[(t.label == 'all labels') & (t.classifier == clf) & (t.item == 'mean_test_f1_all_cells')].value.iloc[0])
    rows.append([nm, f'{v[("train_only", "disc")]:.4f} / {v[("train_only", "hold")]:.4f}', f'({v[("transductive", "disc")]:.4f} / {v[("transductive", "hold")]:.4f})'])
for con, nm in (('T-best', 'best classical of ten'), ('T-best-pca', 'best classical, PCA features'), ('T-best-full', 'best classical, full embedding')):
    v = {(p, s): float(OV[(p, s)][(OV[(p, s)].metric == 'f1') & (OV[(p, s)].contrast == con)].mean_second.iloc[0]) for p, _ in PREPS for s, _, _ in SETS}
    rows.append([nm, f'{v[("train_only", "disc")]:.4f} / {v[("train_only", "hold")]:.4f}', f'({v[("transductive", "disc")]:.4f} / {v[("transductive", "hold")]:.4f})'])
L += table(['Model', 'Train-only', 'Band-table'], rows)
rows = []
for s, _, sname in SETS:
    t = TS[('train_only', s)]
    g = t[(t.label == 'all labels') & (t.classifier == 'best classical of ten') & (t.item == 'pick_candidate')]
    rows.append([sname, '; '.join(f'{r.value} {int(r["count"])}' for _, r in g.iterrows()), int(g.units.iloc[0])])
L += ['', 'Which candidate is the best classical model of a unit (train-only, by inner-CV F1):', ''] + table(['Seed set', 'Candidate and number of units', 'Units'], rows)

L += ['', '## Fits with no iteration cap', '',
      f'Every fit ran in its own process with no iteration cap and was stopped after {LIMIT:g} seconds of wall clock; a stopped fit was replaced by the same fit with a cap of 20,000,000 iterations',
      'and its grid point stayed a candidate (`stopped_summary.csv`). Rows with at least one stopped fit:', '']
g = ST[ST.fits_stopped_at_the_limit > 0]
L += table(['Arm', 'Preprocessing', 'C', 'Fits', 'Stopped at the limit', 'Share', 'Replacement fits at the cap', 'Grid points with a stopped fit'],
           [[r.arm, r.prep, format(r.C, 'g'), int(r.fits), int(r.fits_stopped_at_the_limit), f'{r.share_fits_stopped:.5f}', int(r.replacement_fits_at_the_cap), int(r.points_with_a_stopped_fit)]
            for r in g.itertuples()]) if len(g) else ['No fit was stopped at the limit.']
rows = []
for p, _ in PREPS:
    for s, _, sname in SETS:
        t = TS[(p, s)]
        for clf in ('r2_tuned', 'svm_rbf_cv'):
            r = t[(t.label == 'all labels') & (t.classifier == clf) & (t.item == 'picks_with_a_stopped_fit')].iloc[0]
            rows.append([p, sname, clf, f'{int(r["count"])} of {int(r.units)}'])
L += ['', 'Picks of the final grids that rest on a stopped fit:', ''] + table(['Preprocessing', 'Seed set', 'Model', 'Picks'], rows)

L += ['', '## AUC (secondary, same statistics, no reading), train-only', '']
rows = []
for con, _, nm in PRIMARY:
    for lab in LABELS:
        r = rep('label', con, lab, metric='auc')
        rows.append([nm, lab, cell(r, 'disc'), cell(r, 'hold')])
    r = rep('all labels together', con, metric='auc')
    rows.append([nm, 'all six labels together', cell(r, 'disc'), cell(r, 'hold')])
L += table(['Comparator', 'Label', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)
L += ['', '## 20 seeds pooled (secondary), train-only', '']
rows = []
for con, _, nm in PRIMARY:
    ll, ov = P20['train_only']
    for lab in LABELS:
        x = ll[(ll.metric == 'f1') & (ll.contrast == con) & (ll.label == lab)].iloc[0]
        rows.append([nm, lab, f'{x.mean_delta:+.4f} ({x.two_lo90:+.4f} to {x.two_hi90:+.4f}); adjusted p {x.p_holm:.4f}; {x.verdict}'])
    x = ov[(ov.metric == 'f1') & (ov.contrast == con)].iloc[0]
    rows.append([nm, 'all six labels together', f'{x.mean_delta:+.4f} ({x.two_lo90:+.4f} to {x.two_hi90:+.4f}); adjusted p {x.p_holm:.4f}; {x.verdict}'])
L += table(['Comparator', 'Label', '20 seeds pooled: difference (interval); adjusted p; verdict'], rows)

cv = J['checks_vit']
L += ['', '## Checks', '',
      f'- ViT-B/32 join (`label_counts_vit.csv`, `join_check_vit.csv`, `counts_check.json`): verification passed = {J["verification_passed"]}; {cv["join"]["groups"]} label and seed-set groups, '
      f'{cv["join"]["groups_failing_nomatch"]} failing the match check, {cv["join"]["groups_failing_class_share"]} the class-share check, {cv["join"]["groups_failing_rows"]} the row-count check; training rows '
      f'with a repeated patient {cv["repeated_patients"]["max_train_rows_repeated_patient"]}; test patients also in training {cv["repeated_patients"]["max_test_patients_also_in_train"]}; embedding dimension '
      f'{cv["embedding_dimensions"]}; same kept rows, positives and split counts as the RAD-DINO file in {cv["same_rows_positives_and_split_counts_as_rad_dino"]["pairs_equal"]} of '
      f'{cv["same_rows_positives_and_split_counts_as_rad_dino"]["label_seed_pairs"]} label and seed pairs. Labels testable for all three encoders: seeds 0 to 9: {", ".join(J["testable"]["s0_9"])}; '
      f'seeds 10 to 19: {", ".join(J["testable"]["s10_19"])}.', '']
L += table(['Seed set', 'Label', 'Mean kept rows', 'Mean positive share', 'Mean test positives', 'Smallest test positives', 'Smallest training positives', 'Testable'],
           [[r.seed_set, r.label, f'{r.mean_rows:.1f}', f'{r.mean_pos_share:.4f}', f'{r.mean_test_pos:.2f}', int(r.min_test_pos), int(r.min_train_pos), r.testable] for r in VC.itertuples()])
hd = ['Label', 'Unit', 'Node here', 'Node stored', 'Quantum points shared', 'Points with a stopped fit', 'Points differing in inner-CV F1', 'Largest', 'Points differing in test F1', 'Largest',
      'RBF pick equal', 'RBF test F1 difference', 'PCA candidates differing in test F1', 'Largest']


def srows(T):
    return [[r.label, r.unit, r.host, r.host_stored, int(r.quantum_points_shared), int(r.quantum_points_with_a_stopped_fit), int(r.quantum_points_differing_cv_f1), f'{r.max_abs_diff_cv_f1:.2g}',
             int(r.quantum_points_differing_test_f1), f'{r.max_abs_diff_test_f1:.2g}', r.rbf_pick_equal, f'{r.rbf_abs_diff_test_f1:.2g}',
             '' if pd.isna(r.pca_candidates_differing_test_f1) else f'{int(r.pca_candidates_differing_test_f1)} of {int(r.pca_candidates_compared)}',
             '' if pd.isna(r.pca_max_abs_diff_test_f1) else f'{r.pca_max_abs_diff_test_f1:.2g}'] for r in T.itertuples()]


L += ['', '- Same-node control before production (`control_same_node.csv`): on one node `run.py` of the first run, unchanged, and `run.py` of this folder fitted the same units; band-table arm.', '']
L += table(hd, srows(CT))
L += ['', '- Smoke units against the stored production rows of the first run, fitted on other nodes (`smoke_check.csv`):', '']
L += table(hd, srows(SM))
NF = rd('node_families.csv')


def mix(d, col):
    return ', '.join(f'{k} {int(v)}' for k, v in d.groupby(col).units.sum().items())


_sh = NF[NF.family_first_run != 'not in the first run']
L += ['', '- Nodes (`unit_nodes.csv`, `node_families.csv`, `task_nodes.csv`). The cluster has CPU families whose values differ through a single-precision PCA (measured in',
      '  `results/2026-11_scale_v3_cpu_check`): a unit is reproduced bit for bit on a node of the same family and not on another. The fits of this run and the stored arms it uses or is compared',
      '  with (the full-embedding candidates and the tables of the first run) were computed on mixed nodes; no job was pinned to a family. Units and arms of this run by family: ' +
      '; '.join(f'round {r}: {mix(d, "family")}' for r, d in NF.groupby('round')) + '. Units and arms of the two shared encoders (round r1) by the family of the same unit in the first run: ' +
      mix(_sh[_sh['round'] == 'r1'], 'family_first_run') + f'; fitted here on the family of the first run: '
      f'{int(_sh[(_sh["round"] == "r1") & (_sh.family == _sh.family_first_run) & (_sh.family != "not surveyed")].units.sum())} of {int(_sh[_sh["round"] == "r1"].units.sum())}.',
      '  The control of the code is the same-node smoke test above; the size of the node effect in production is the next item.']
L += ['', '- Production, band-table arm, the two shared encoders, against the tracked unit rows of the first run (`repro_check.csv`, `holdout_repro_check.csv`):', '']
L += table(['Seed set', 'Model here', 'Model of the first run', 'Rows compared', 'Rows differing in F1', 'Largest F1 difference', 'Largest difference of a cell mean', 'Picks differing'],
           [[r.seeds_set, r.this_run, r.first_run, int(r.rows_compared), int(r.rows_differing_f1), f'{r.max_abs_diff_f1:.2g}', f'{r.max_abs_diff_of_a_cell_mean_f1:.2g}',
             '' if pd.isna(r.picks_differing) else int(r.picks_differing)] for r in RC.itertuples()])
f1r = FR[FR.metric == 'f1']
L += ['', f'- The two primary contrasts on the grids of the first run, two shared encoders, band-table arm, against the label-level tables of the first run (`family_repro_check.csv`), F1, both seed sets: '
      f'{int(f1r.same_verdict.sum())} of {len(f1r)} verdicts equal; largest difference of a label mean {f1r.abs_diff_mean_delta.max():.5f}, of an interval end '
      f'{max(f1r.abs_diff_two_lo90.max(), f1r.abs_diff_two_hi90.max()):.5f}.',
      f'- Independent recount (`recount.py`, `recount_check.csv`): {len(RK)} items recomputed from the per-unit files without the analysis code, {int((~RK.agree).sum())} disagree.', '',
      '## What this run does not cover', '',
      'Three or more repetitions, labels beyond these six, q above 16, noise' + ('' if not open_edges else '; the edges named above, still open after three further values') +
      '. Seeds 10 to 19 are further subsets of the same cohort. The run is post hoc.', '',
      '## Files', '',
      '`RUNBOOK.md`, `REPRODUCE.md`, `jobs.txt`, `run.py`, `analyze.py`, `recount.py`, `make_readme.py`, the sbatch files; `counts_check.json`, `label_counts_vit.csv`, `label_counts_vit_summary.csv`,',
      '`join_check_vit.csv`, `edge_stages.csv`, `edge_shares_by_label.csv`, `plateau.csv`, `grids.json`, `stopped_summary.csv`; per preprocessing arm (`train_only_`, `transductive_`) and seed set (no further',
      'prefix, `holdout_`, `pooled20_`): `all_results.csv`, `cells.csv`, `label_encoder_level.csv`, `label_level.csv`, `label_level_shared.csv`, `overall_level.csv`, `overall_level_shared.csv`, `q_level.csv`,',
      '`counts.csv`, `tuning_summary.csv`, `fold_check.csv`, `summary.md`; `repro_check.csv`, `holdout_repro_check.csv`, `family_repro_check.csv`, `freeze.json`, `replication.csv`, `answer.csv`,',
      '`answer_counts.csv`, `smoke_check.csv`, `control_same_node.csv`, `smoke_fit_times.csv`, `control_fit_times.csv`, `unit_nodes.csv`, `node_families.csv`, `task_nodes.csv` (`make_task_nodes.sh`), `recount_check.csv`, `paper_sentence.md`, `checksums.md5`.']
with open(os.path.join(HERE, 'README.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')

P = ['# Numbers for the paper: the two-repetition feature map on the six chest finding labels, wide grids, train-only scaling, three encoders', '',
     'Written by `make_readme.py` from the tables of this folder and of the first run; aggregates only. Post hoc run of 20 Nov 2026 (`RUNBOOK.md`). Metric: test F1 of the finding. Difference = tuned',
     'two-repetition quantum SVM minus the comparator, paired by seed. Interval: two-level patient-cluster bootstrap, 90 percent, 2,000 resamples. Adjusted p: exact two-sided sign-flip p over 10 seeds with',
     'Holm (over the six labels at the label level, over the 18 label and encoder groups at that level, over the two primary contrasts for all labels together). Words: ahead, behind (adjusted p below 0.05 and',
     'the interval excluding zero), level (interval inside plus or minus 0.01 F1), not settled. Primary arm: scaling fitted on the training rows. "First run": two encoders, its grids, band-table preprocessing.', '',
     '## Outcome by the rule', '', SENT, '', SENT_ALL, '', SENT_CHG, '', SENT_G, '',
     '## Per label (15 cells: 3 encoders x q in {4, 6, 8, 11, 16}), train-only, beside the first run', '']
rows = []
for lab in LABELS:
    for con, _, nm in PRIMARY[::-1]:
        r, f1 = rep('label', con, lab), rep1('label', con, lab)
        rows.append([lab, nm, cell(r, 'disc'), cell(r, 'hold'), r.word_detail, f'{short(f1, "disc")} / {short(f1, "hold")}; {f1.word}'])
P += table(['Label', 'Comparator', 'Seeds 0 to 9: difference (interval); adjusted p; verdict', 'Seeds 10 to 19', 'Word by the rule', 'First run (seeds 0 to 9 / 10 to 19; word)'], rows)
P += ['', '## Per label, encoder and seed set (5 cells), train-only, beside the first run', '']
rows = []
for lab in LABELS:
    for m in ENC:
        for con, _, nm in PRIMARY[::-1]:
            r = rep('label and encoder', con, lab, m)
            f1 = f'{short(rep1("label and encoder", con, lab, m), "disc")} / {short(rep1("label and encoder", con, lab, m), "hold")}' if m in SHARED else 'not run'
            rows.append([lab, ENC[m], nm, cell(r, 'disc'), cell(r, 'hold'), f1])
P += table(['Label', 'Encoder', 'Comparator', 'Seeds 0 to 9: difference (interval); adjusted p; verdict', 'Seeds 10 to 19', 'First run (seeds 0 to 9 / 10 to 19)'], rows)
P += ['', '## Band-table arm (secondary), per label', '']
rows = []
for lab in LABELS + ['all labels']:
    for con, _, nm in PRIMARY[::-1]:
        r = rep('label' if lab != 'all labels' else 'all labels together', con, lab, prep='transductive')
        rows.append([lab, nm, cell(r, 'disc'), cell(r, 'hold'), r.word])
P += table(['Label', 'Comparator', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Word'], rows)
P += ['', '## Counts', '']
rows = []
for con, _, nm in PRIMARY[::-1]:
    a, t, f1 = ac(con), ac(con, 'transductive'), A1[(A1.metric == 'f1') & (A1.contrast == con)].iloc[0]
    rows.append([nm, 'labels, both seed sets required, train-only', count_line(a)])
    rows.append([nm, 'labels, band-table arm', count_line(t)])
    rows.append([nm, 'labels, first run', count_line(f1)])
    rows.append([nm, 'cells (label x encoder x q), train-only, seeds 0 to 9 / seeds 10 to 19', f'{cells_line(con, "disc")} / {cells_line(con, "hold")}'])
P += table(['Comparator', 'What is counted', 'Count'], rows)
P += ['', '## Edge shares of the inner-CV picks on the final grids (train-only), seeds 0 to 9 / seeds 10 to 19', '']
rows = []
for arm in ('quantum', 'rbf'):
    last = ES[(ES.arm == arm) & (ES.step == ES[ES.arm == arm].step.max()) & (ES.prep == 'train_only')]
    for axis, side in (('C', 'high'), ('C', 'low'), ('bandwidth', 'low'), ('bandwidth', 'high')):
        a, b = last[(last.axis == axis) & (last.side == side) & (last.seeds_set == 's0_9')].iloc[0], last[(last.axis == axis) & (last.side == side) & (last.seeds_set == 's10_19')].iloc[0]
        rows.append([arm, f'{axis} {side} ({a.edge_value})', f'{a.share:.3f} / {b.share:.3f}', f'{a.abs_difference:.4f} / {b.abs_difference:.4f}', f'{a.status} / {b.status}'])
P += table(['Arm', 'Edge', 'Share of picks on the edge', 'Difference of the two outermost inner-CV means', 'Status by the edge rule'], rows)
P += ['', f'Final grids: quantum {grid_txt("quantum")}; RBF {grid_txt("rbf")}.', '',
      'Limits to state with these numbers: post hoc; six labels; q up to 16; seeds 10 to 19 are further subsets of the same cohort' +
      ('' if not open_edges else '; edges still open after three further values: ' + '; '.join(open_edges)) + '.']
with open(os.path.join(HERE, 'paper_sentence.md'), 'w') as f:
    f.write('\n'.join(P) + '\n')
print('\n'.join(P))
