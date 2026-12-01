#!/usr/bin/env python
"""make_readme.py: writes README.md and paper_sentence.md of this folder from the tracked aggregate files, so that
every number and every word in them is read from a CSV or JSON file written by run.py, analyze.py or recount.py.
It computes nothing new. Run after analyze.py compare and recount.py:  python make_readme.py"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
ENC = {'medsiglip-v2': 'MedSigLIP v2', 'rad-dino': 'RAD-DINO'}
PRIMARY = [('T-best', 'the best classical model (best of ten tuned candidates)'), ('T-rbf', 'the tuned RBF SVM on the same PCA features')]
SETS = [('disc', '', 'seeds 0 to 9'), ('hold', 'holdout_', 'seeds 10 to 19')]


def rd(name):
    return pd.read_csv(os.path.join(HERE, name))


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


def cell(r, s):
    return f"{r[f'mean_delta_{s}']:+.4f} ({r[f'two_lo90_{s}']:+.4f} to {r[f'two_hi90_{s}']:+.4f}); adjusted p {r[f'p_holm_{s}']:.4f}; {r[f'verdict_{s}']}"


def one(r):
    return f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f} to {r.two_hi90:+.4f}); adjusted p {r.p_holm:.4f}; {r.verdict}'


J = json.load(open(os.path.join(HERE, 'counts_check.json')))
REP, AC = rd('replication.csv'), rd('answer_counts.csv')
LL = {s: rd(p + 'label_level.csv') for s, p, _ in SETS}
LE = {s: rd(p + 'label_encoder_level.csv') for s, p, _ in SETS}
OV = {s: rd(p + 'overall_level.csv') for s, p, _ in SETS}
QL = {s: rd(p + 'q_level.csv') for s, p, _ in SETS}
CNT = {s: rd(p + 'counts.csv') for s, p, _ in SETS}
ES = {s: rd(p + 'edge_shares.csv') for s, p, _ in SETS}
TS = {s: rd(p + 'tuning_summary.csv') for s, p, _ in SETS}
FC = {s: rd(p + 'fold_check.csv') for s, p, _ in SETS}
P20 = {'label': rd('pooled20_label_level.csv'), 'overall': rd('pooled20_overall_level.csv')}
RC, SM, RP, RK, LC, JC = rd('repro_check.csv'), rd('smoke_check.csv'), rd('replay_check.csv'), rd('recount_check.csv'), rd('label_counts_summary.csv'), rd('join_check.csv')
JOBS = open(os.path.join(HERE, 'jobs.txt')).read().strip() if os.path.exists(os.path.join(HERE, 'jobs.txt')) else ''


def rep(level, contrast, label='all labels', model='both encoders', metric='f1'):
    g = REP[(REP.level == level) & (REP.metric == metric) & (REP.contrast == contrast) & (REP.label == label) & (REP.model == model)]
    return g.iloc[0]


def ac(contrast, metric='f1'):
    return AC[(AC.metric == metric) & (AC.contrast == contrast)].iloc[0]


def count_line(contrast):
    a = ac(contrast)
    return (f'ahead on {int(a.labels_ahead)}, level on {int(a.labels_level)}, behind on {int(a.labels_behind)} and not settled on {int(a.labels_not_settled)} of the {int(a.labels)} labels')


def set_line(contrast, s):
    a = ac(contrast)
    return f'{int(a[f"labels_ahead_{s}"])} ahead, {int(a[f"labels_level_{s}"])} level, {int(a[f"labels_behind_{s}"])} behind, {int(a[f"labels_not_settled_{s}"])} not settled'


def cells_line(contrast, s, label='all labels'):
    c = CNT[s]
    r = c[(c.metric == 'f1') & (c.contrast == contrast) & (c.label == label)].iloc[0]
    return f'{int(r.cells_ahead)} ahead, {int(r.cells_level)} level, {int(r.cells_behind)} behind, {int(r.cells_not_settled)} not settled of {int(r.n_cells)}'


def edge(s, clf, axis, side, label='all labels'):
    e = ES[s]
    r = e[(e.label == label) & (e.classifier == clf) & (e.axis == axis) & (e.side == side)].iloc[0]
    return r


leads = REP[(REP.level == 'label') & (REP.lead == True)]                    # noqa: E712
lead_labels = list(leads.label)
ahead_not_lead = REP[(REP.level == 'label') & (REP.metric == 'f1') & (REP.contrast == 'T-best') & (REP.word == 'ahead') & (REP.lead != True)]   # noqa: E712
if lead_labels:
    SENT = (f'The lead extends to a real label: {", ".join(lead_labels)}. Against the best classical model the tuned two-repetition quantum SVM is {count_line("T-best")}; '
            f'against the tuned RBF SVM it is {count_line("T-rbf")}.')
else:
    SENT = (f'The lead on engineered labels does not extend to the six chest finding labels: against the best classical model the tuned two-repetition quantum SVM is '
            f'{count_line("T-best")}; against the tuned RBF SVM it is {count_line("T-rbf")}.')
ob, orb = rep('all labels together', 'T-best'), rep('all labels together', 'T-rbf')

# ----------------------------------------------------------------------------- README.md
L = ['# The two-repetition feature map on the six chest finding labels', '',
     'Run on 20 Nov 2026. **Post hoc**: the run was specified on 20 Nov 2026, after the results listed in `RUNBOOK.md` section 1 were known; it is not a blind',
     'pre-registration. Design, grids, statistics, the decision rule and the wording of every outcome were fixed in `RUNBOOK.md` and pushed before the first',
     'production job; the tables of seeds 0 to 9 were frozen (`freeze.json`) and pushed before any file of seeds 10 to 19 was opened by the analysis.',
     'Reproduction: `REPRODUCE.md`. Aggregates only; nothing per row of MIMIC is here. This file is written by `make_readme.py` from the CSV files of this folder.', '',
     '## Question', '',
     'The one lead of the quantum kernel in this project is for the feature map `bsp_r2` (the block of the paper circuit applied twice with the same angles) on',
     'labels engineered from the kernel geometry. On the six chest finding labels (Atelectasis, Cardiomegaly, Lung Opacity, No Finding, Pleural Effusion, Support',
     'Devices), is the tuned two-repetition quantum SVM ahead of, level with or behind the tuned RBF SVM and the best of ten tuned classical candidates, and does',
     'the lead extend to any of these real labels? Protocol of `results/2026-11_bands_two_repetition` (same grids, inner folds, selection, tests, adjustment),',
     'encoders MedSigLIP v2 and RAD-DINO, q in {4, 6, 8, 11, 16}, seeds 0 to 9 to decide and seeds 10 to 19 to replicate.', '',
     '## Answer, against the rule of `RUNBOOK.md` section 6', '',
     f'**{SENT}**', '',
     'Rule: test F1 of the finding, tuned two-repetition quantum SVM minus the comparator, averaged over the 10 cells of a label (2 encoders x 5 qubit counts) within',
     'each seed; exact sign-flip p over the 10 seeds, Holm over the six labels; two-level patient-cluster bootstrap 90 percent interval. `ahead` or `behind`: adjusted',
     'p below 0.05 and the interval excluding zero on that side; otherwise `level` if the interval lies inside plus or minus 0.01 F1, else `not settled`. A word',
     'counts only if both seed sets give it. A lead needs `ahead` of the best classical model in both seed sets and a positive difference in both encoders.', '']
for con, name in PRIMARY:
    L += [f'### Against {name} (contrast {con})', '']
    rows = []
    for lab in LABELS:
        r = rep('label', con, lab)
        rows.append([lab, cell(r, 'disc'), cell(r, 'hold'), f'**{r.word_detail}**'])
    r = rep('all labels together', con)
    rows.append(['all six labels together (60 cells; Holm over the two primary contrasts)', cell(r, 'disc'), cell(r, 'hold'), f'**{r.word}**'])
    L += table(['Label', 'Seeds 0 to 9: difference (90 percent interval); adjusted p; verdict', 'Seeds 10 to 19', 'Word by the rule'], rows)
    L += ['', f'Labels by word, both seed sets required: {count_line(con)}. Seeds 0 to 9 alone: {set_line(con, "disc")}. Seeds 10 to 19 alone: {set_line(con, "hold")}.',
          f'Cells (label x encoder x q, Holm inside the label): seeds 0 to 9 {cells_line(con, "disc")}; seeds 10 to 19 {cells_line(con, "hold")}.', '']
if len(ahead_not_lead):
    L += ['Ahead of the best classical model in both seed sets but not a lead, because the mean difference is not positive in both encoders in both seed sets: '
          + ', '.join(ahead_not_lead.label) + '.', '']
L += ['### Mean F1 of the models (mean over all cells and seeds of the seed set)', '']
rows = []
for clf, nm in (('r2_tuned', 'two repetitions, tuned'), ('r2_C1', 'two repetitions, C = 1'), ('r1_C1', 'one repetition, C = 1'), ('svm_rbf_cv', 'tuned RBF SVM'),
                ('svm_rbf_bal', 'RBF SVM, C = 1'), ('svm_linear_bal', 'linear SVM, C = 1')):
    v = []
    for s, _, _ in SETS:
        t = TS[s]
        v.append(t[(t.label == 'all labels') & (t.classifier == clf) & (t.item == 'mean_test_f1_all_cells')].value.iloc[0])
    rows.append([nm, f'{float(v[0]):.4f}', f'{float(v[1]):.4f}'])
for s_, nm in (('T-best', 'best classical of ten'), ('T-best-pca', 'best classical, PCA features'), ('T-best-full', 'best classical, full embedding')):
    rows.append([nm, f"{OV['disc'][(OV['disc'].metric == 'f1') & (OV['disc'].contrast == s_)].mean_second.iloc[0]:.4f}",
                 f"{OV['hold'][(OV['hold'].metric == 'f1') & (OV['hold'].contrast == s_)].mean_second.iloc[0]:.4f}"])
L += table(['Model', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)


def ovr(s, con, col):
    t = OV[s]
    return float(t[(t.metric == 'f1') & (t.contrast == con)][col].iloc[0])


def full_picks(s):
    t = TS[s]
    g = t[(t.label == 'all labels') & (t.classifier == 'best classical of ten') & (t.item == 'pick_candidate')]
    return int(g[g.value.astype(str).str.startswith('full:')]['count'].sum()), int(g.units.iloc[0])


fp0, fp1 = full_picks('disc'), full_picks('hold')
L += ['', 'What the best classical model is, and what the deficit to it is. The best classical model of a unit is a model on the full embedding in '
      f'{fp0[0]} of {fp0[1]} units on seeds 0 to 9 and in {fp1[0]} of {fp1[1]} on seeds 10 to 19 (most often logistic regression; table in the section on tuning). The tuned RBF SVM on the same PCA '
      f'features has a deficit of the same size to it: {ovr("disc", "T-rbf", "mean_second") - ovr("disc", "T-best", "mean_second"):+.4f} on seeds 0 to 9 and '
      f'{ovr("hold", "T-rbf", "mean_second") - ovr("hold", "T-best", "mean_second"):+.4f} on seeds 10 to 19 (difference of the two means in the table above), against '
      f'{ovr("disc", "T-best", "mean_delta"):+.4f} and {ovr("hold", "T-best", "mean_delta"):+.4f} for the tuned two-repetition quantum SVM. Against the best of the five classical candidates on the '
      f'same PCA features (contrast T-best-pca, secondary, all labels together, no adjustment) the difference is {ovr("disc", "T-best-pca", "mean_delta"):+.4f} '
      f'({ovr("disc", "T-best-pca", "two_lo90"):+.4f} to {ovr("disc", "T-best-pca", "two_hi90"):+.4f}) and {ovr("hold", "T-best-pca", "mean_delta"):+.4f} '
      f'({ovr("hold", "T-best-pca", "two_lo90"):+.4f} to {ovr("hold", "T-best-pca", "two_hi90"):+.4f}). The deficit to the best classical model is that of models on the reduced features against models '
      'on the full embedding; these tables do not show it to be specific to the quantum kernel.']

L += ['', '## Every verdict in favour of the quantum model and every verdict against it (primary contrasts, F1, same weight)', '']
rows = []
for level in ('all labels together', 'label', 'label and encoder'):
    g = REP[(REP.level == level) & (REP.metric == 'f1') & REP.contrast.isin([c for c, _ in PRIMARY])]
    for _, r in g.iterrows():
        for s, _, sname in SETS:
            if r[f'verdict_{s}'] in ('ahead', 'behind'):
                rows.append([r[f'verdict_{s}'], sname, level, r.contrast, r.label, ENC.get(r.model, r.model), cell(r, s), 'same verdict in the other seed set' if r.verdict_disc == r.verdict_hold else
                             f"other seed set: {r['verdict_hold' if s == 'disc' else 'verdict_disc']}"])
rows.sort(key=lambda x: (x[0], x[2], x[3], x[4], x[1]))
n_a, n_b = sum(1 for x in rows if x[0] == 'ahead'), sum(1 for x in rows if x[0] == 'behind')
L += [f'Rows with the verdict `ahead`: {n_a}. Rows with the verdict `behind`: {n_b}. Levels: all labels together, label, label and encoder; both seed sets.', '']
if rows:
    L += table(['Verdict', 'Seed set', 'Level', 'Contrast', 'Label', 'Encoder', 'Difference (interval); adjusted p; verdict', 'Replication'], rows)
else:
    L += ['No row has the verdict `ahead` or `behind`.']

L += ['', '## By label and encoder (primary contrasts, F1; Holm over the 12 label and encoder groups)', '']
for con, name in PRIMARY:
    rows = []
    for lab in LABELS:
        for m in ENC:
            r = rep('label and encoder', con, lab, m)
            rows.append([lab, ENC[m], cell(r, 'disc'), cell(r, 'hold'), r.word])
    L += [f'Against {name} ({con}):', ''] + table(['Label', 'Encoder', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Word'], rows) + ['']

L += ['## Counts of cells by word (F1; a cell is label x encoder x q; Holm inside the label)', '']
rows = []
for con, _ in PRIMARY:
    for lab in ['all labels'] + LABELS:
        rows.append([con, lab, cells_line(con, 'disc', lab), cells_line(con, 'hold', lab)])
L += table(['Contrast', 'Label', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)
ag = REP[(REP.level == 'label') & (REP.metric == 'f1') & REP.contrast.isin([c for c, _ in PRIMARY])]
L += ['', 'Cell-level agreement between the seed sets (reported, not binding): ' +
      '; '.join(f'{r.contrast} {r.label}: {int(r.cells_same_verdict)} of {int(r.cells_in_both_seed_sets)} cells with the same word, {int(r.cells_ahead_in_one_behind_in_other)} ahead in one set and behind in the other'
                for _, r in ag.iterrows()) + '.']

L += ['', '## Other contrasts (secondary, sensitivity, reference: no reading; F1, label level, Holm over the six labels)', '',
      'C1-rbf, C1-best: the two-repetition map at C = 1 against the tuned RBF SVM and the best classical model. T-lin, T-rbf1: the tuned map against the linear and',
      'the RBF SVM at C = 1. T-best-pca, T-best-full: against the best of five on the PCA features and on the full embedding. R-C1: two repetitions minus one, both at',
      'C = 1. Tb-: the 20-point base grid. O-: the one-repetition map at C = 1 under this protocol.', '']
rows = []
g = REP[(REP.level == 'label') & (REP.metric == 'f1') & ~REP.contrast.isin([c for c, _ in PRIMARY])]
for _, r in g.iterrows():
    rows.append([r.contrast, r.role, r.label, cell(r, 'disc'), cell(r, 'hold'), r.word])
L += table(['Contrast', 'Role', 'Label', 'Seeds 0 to 9', 'Seeds 10 to 19', 'Same word in both'], rows)
L += ['', 'All labels together, no adjustment and no verdict (difference and interval):', '']
rows = []
for con in [c for c in OV['disc'][OV['disc'].metric == 'f1'].contrast if c not in [p for p, _ in PRIMARY]]:
    a = OV['disc'][(OV['disc'].metric == 'f1') & (OV['disc'].contrast == con)].iloc[0]
    b = OV['hold'][(OV['hold'].metric == 'f1') & (OV['hold'].contrast == con)].iloc[0]
    rows.append([con, a.role, f'{a.mean_delta:+.4f} ({a.two_lo90:+.4f} to {a.two_hi90:+.4f}); raw p {a.p_signflip_two_sided:.4f}', f'{b.mean_delta:+.4f} ({b.two_lo90:+.4f} to {b.two_hi90:+.4f}); raw p {b.p_signflip_two_sided:.4f}'])
L += table(['Contrast', 'Role', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## By qubit count (descriptive: all labels together, no correction, no verdict)', '']
rows = []
for con, _ in PRIMARY:
    for q in (4, 6, 8, 11, 16):
        v = []
        for s, _, _ in SETS:
            t = QL[s]
            r = t[(t.metric == 'f1') & (t.contrast == con) & (t.label == 'all labels') & (t.q == q)].iloc[0]
            v.append(f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f} to {r.two_hi90:+.4f})')
        rows.append([con, q] + v)
L += table(['Contrast', 'q', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## AUC (secondary, same statistics, no reading)', '']
rows = []
for con, _ in PRIMARY:
    for lab in LABELS:
        r = rep('label', con, lab, metric='auc')
        rows.append([con, lab, cell(r, 'disc'), cell(r, 'hold')])
    r = rep('all labels together', con, metric='auc')
    rows.append([con, 'all six labels together', cell(r, 'disc'), cell(r, 'hold')])
L += table(['Contrast', 'Label', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## 20 seeds pooled (secondary)', '']
rows = []
for con, _ in PRIMARY:
    t = P20['label']
    for lab in LABELS:
        g = t[(t.metric == 'f1') & (t.contrast == con) & (t.label == lab)]
        if len(g):
            rows.append([con, lab, one(g.iloc[0])])
    g = P20['overall'][(P20['overall'].metric == 'f1') & (P20['overall'].contrast == con)].iloc[0]
    rows.append([con, 'all six labels together', one(g)])
L += table(['Contrast', 'Label', '20 seeds pooled: difference (interval); adjusted p; verdict'], rows)

L += ['', '## Tuning: where the inner-CV picks sit (all labels; the grids were not extended)', '']
rows = []
for clf, nm in (('r2_tuned', 'two-repetition quantum SVM, 30 points'), ('svm_rbf_cv', 'tuned RBF SVM, 20 points')):
    for axis, side in (('C', 'low'), ('C', 'high'), ('bandwidth', 'low'), ('bandwidth', 'high')):
        a, b = edge('disc', clf, axis, side), edge('hold', clf, axis, side)
        rows.append([nm, f'{axis} {side} ({a.edge_value})', f'{int(a.picks_on_edge)} of {int(a.units)} ({a.share:.3f})', f'{int(b.picks_on_edge)} of {int(b.units)} ({b.share:.3f})'])
L += table(['Arm', 'Edge', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)
over = []
for s, _, sname in SETS:
    e = ES[s]
    for _, r in e[(e.above_0_5 == True) & (e.classifier != 'r2_tuned_base')].iterrows():       # noqa: E712
        over.append(f'{r.classifier} {r.axis} {r.side} ({r.edge_value}), {r.label}, {sname}: {r.share:.3f}')
L += ['', 'For the RBF arm `scale` counts with its number in that unit. Shares above 0.5 (stated as a limit of the comparison, RUNBOOK section 3): ' + ('; '.join(over) if over else 'none') + '.',
      'Per label: `edge_shares.csv`, `holdout_edge_shares.csv`; distribution of the picks: `tuning_summary.csv`, `holdout_tuning_summary.csv`.', '']
rows = []
for s, _, sname in SETS:
    t = TS[s]
    g = t[(t.label == 'all labels') & (t.classifier == 'best classical of ten') & (t.item == 'pick_candidate')]
    rows.append([sname, '; '.join(f'{r.value} {int(r["count"])}' for _, r in g.iterrows()), int(g.units.iloc[0])])
L += ['Which candidate is the best classical model of a unit (by inner-CV F1):', ''] + table(['Seed set', 'Candidate and number of units', 'Units'], rows)

L += ['', '## One-class predictions', '',
      'A fit that predicts no positive has F1 = 0 and stays in every table (RUNBOOK section 8). Number of such fits (all labels):', '']
rows = []
for clf in ('r2_tuned', 'r2_C1', 'r2_tuned_base', 'r1_C1', 'svm_rbf_cv', 'svm_rbf_bal', 'svm_linear_bal', 'pca candidates', 'full-embedding candidates'):
    v = []
    for s, _, _ in SETS:
        t = TS[s]
        r = t[(t.label == 'all labels') & (t.classifier == clf) & (t.item == 'fits_with_no_positive_prediction_or_f1_zero')].iloc[0]
        v.append(f'{int(r["count"])} of {int(r.units)}')
    rows.append([clf] + v)
L += table(['Model', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)

L += ['', '## Checks', '',
      f'- Join and counts (`label_counts.csv`, `join_check.csv`, `counts_check.json`): verification passed = {J["verification_passed"]}. Stored counts of seeds 0 to 4 reproduced in '
      f'{J["checks"]["stored_label_counts_seeds_0_4"]["rows_compared"] - J["checks"]["stored_label_counts_seeds_0_4"]["rows_differing"]} of {J["checks"]["stored_label_counts_seeds_0_4"]["rows_expected"]} rows, '
      f'stored unit counts of seeds 0 to 9 in {J["checks"]["stored_unit_counts_seeds_0_9"]["rows_compared"] - J["checks"]["stored_unit_counts_seeds_0_9"]["rows_differing"]} of '
      f'{J["checks"]["stored_unit_counts_seeds_0_9"]["rows_expected"]} rows. Join of seeds 10 to 19: {J["checks"]["join_seeds_10_19"]["groups"]} label and encoder groups, '
      f'{J["checks"]["join_seeds_10_19"]["groups_failing_nomatch"]} failing the match check, {J["checks"]["join_seeds_10_19"]["groups_failing_class_share"]} the class-share check, '
      f'{J["checks"]["join_seeds_10_19"]["groups_failing_rows"]} the row-count check. Training rows with a repeated patient: {J["checks"]["repeated_patients"]["max_train_rows_repeated_patient"]}; '
      f'test patients also in training: {J["checks"]["repeated_patients"]["max_test_patients_also_in_train"]}. The two encoder files of a seed hold the same rows and positives for a label in '
      f'{J["checks"]["encoder_files_agree_on_rows_and_positives"]["pairs_equal"]} of {J["checks"]["encoder_files_agree_on_rows_and_positives"]["label_seed_pairs"]} label and seed pairs '
      '(the files of the two encoders are not row-identical in every seed; each encoder is analysed on its own rows).',
      f'- Labels testable by the clause of RUNBOOK section 7: seeds 0 to 9: {", ".join(J["testable"]["s0_9"])}; seeds 10 to 19: {", ".join(J["testable"]["s10_19"])}.', '']
L += table(['Seed set', 'Label', 'Mean kept rows', 'Mean positive share', 'Mean test positives', 'Smallest test positives', 'Smallest training positives', 'Testable'],
           [[r.seed_set, r.label, f'{r.mean_rows:.1f}', f'{r.mean_pos_share:.4f}', f'{r.mean_test_pos:.2f}', int(r.min_test_pos), int(r.min_train_pos), r.testable] for _, r in LC.iterrows()])
L += ['', '- Smoke reproduction before any new fit (`smoke_check.csv`): units refitted through `run.py` of this folder against stored unit rows.', '']
L += table(['Reference', 'Label', 'Model', 'Units', 'Rows differing in F1', 'Largest F1 difference', 'Largest AUC difference', 'Picks differing', 'Largest inner-CV F1 difference'],
           [[r.reference, r.label, r.this_run, int(r.units), int(r.rows_differing_f1), f'{r.max_abs_diff_f1:.2g}', f'{r.max_abs_diff_auc:.2g}',
             '' if pd.isna(r.get('picks_differing')) else int(r.picks_differing), '' if pd.isna(r.get('max_abs_diff_cv_f1')) else f'{r.max_abs_diff_cv_f1:.2g}'] for _, r in SM.iterrows()])
L += ['', '- All production units of seeds 0 to 9 at q in {4, 8, 16} against the tracked rows of `results/2026-11_method_chexpert_labels` (`repro_check.csv`):', '']
L += table(['Model here', 'Stored model', 'Metric', 'Rows compared', 'Rows differing', 'Largest difference', 'Largest difference of a cell mean'],
           [[r.this_run, r.stored, r.metric, int(r.rows_compared), int(r.rows_differing), f'{r.max_abs_diff:.2g}', f'{r.max_abs_diff_of_a_cell_mean:.2g}'] for _, r in RC.iterrows()])
worst = float(RP[[c for c in RP.columns if c.startswith('max_abs_diff_')]].max().max())
L += ['', f'- Replay of the analysis (`replay_check.csv`): the statistics of `analyze.py` on the stored insurance units against the tracked tables of `results/2026-11_bands_two_repetition` '
      f'(cells, families, encoder groups; F1 and AUC; {int(RP.rows_compared.sum())} table rows): largest absolute difference over all compared numbers {worst:.2g}; '
      f'cell verdicts differing: {int(RP.cell_verdicts_differing.fillna(0).sum())}.',
      f'- Fold signatures (`fold_check.csv`, `holdout_fold_check.csv`): largest number of signatures per (label, encoder, seed) '
      f'{int(max(FC["disc"].max_fold_signatures_per_seed.max(), FC["hold"].max_fold_signatures_per_seed.max()))}; CPU types in the run {int(max(FC["disc"].cpu_types_overall.max(), FC["hold"].cpu_types_overall.max()))}.',
      f'- Independent recount (`recount.py`, `recount_check.csv`): {len(RK)} items recomputed from the per-unit files without the analysis code, {int((~RK.agree).sum())} disagree.', '']

L += ['## What this run does not cover', '',
      'Three or more repetitions, another entangling pattern, labels beyond these six (the eight other findings were not testable), a third encoder (ViT-B/32 was never joined',
      'to the finding labels), q above 16, scaling fitted on the training rows only (the band-table path is used: the last scaling step sees the test rows without labels),',
      'grids wider than `RUNBOOK.md` section 3, noise. Seeds 10 to 19 are further subsets of the same cohort, not an independent cohort.', '',
      '## Files', '',
      '`RUNBOOK.md` (design and fixed rules, amendments), `REPRODUCE.md`, `jobs.txt` (job ids), `run.py`, `analyze.py`, `recount.py`, `make_readme.py`, the sbatch files;',
      'tables per seed set (no prefix: seeds 0 to 9; `holdout_`: seeds 10 to 19; `pooled20_`: 20 seeds): `all_results.csv`, `cells.csv`, `label_encoder_level.csv`,',
      '`label_level.csv`, `overall_level.csv`, `q_level.csv`, `counts.csv`, `edge_shares.csv`, `tuning_summary.csv`, `fold_check.csv`, `summary.md`; `repro_check.csv`,',
      '`freeze.json`, `replication.csv`, `answer.csv`, `answer_counts.csv`, `replay_check.csv`, `recount_check.csv`, `smoke_check.csv`, `label_counts.csv`,',
      '`label_counts_summary.csv`, `join_check.csv`, `counts_check.json`, `paper_sentence.md`, `checksums.md5`.']
with open(os.path.join(HERE, 'README.md'), 'w') as f:
    f.write('\n'.join(L) + '\n')

# ----------------------------------------------------------------------------- paper_sentence.md
P = ['# Numbers for the paper: the two-repetition feature map on the six chest finding labels', '',
     'Written by `make_readme.py` from the tables of this folder; aggregates only. Post hoc run of 20 Nov 2026 (`RUNBOOK.md`). Metric: test F1 of the finding. Difference =',
     'tuned two-repetition quantum SVM minus the comparator, paired by seed. Interval: two-level patient-cluster bootstrap, 90 percent, 2,000 resamples. Adjusted p: exact',
     'two-sided sign-flip p over 10 seeds with Holm (over the six labels at the label level, over the 12 label and encoder groups at that level, over the two primary',
     'contrasts for all labels together). Words: ahead, behind (adjusted p below 0.05 and the interval excluding zero), level (interval inside plus or minus 0.01 F1), not settled.', '',
     '## Outcome by the rule', '', SENT, '',
     f'All six labels together, against the best classical model: {cell(ob, "disc")} on seeds 0 to 9, {cell(ob, "hold")} on seeds 10 to 19; word: {ob.word}.',
     f'All six labels together, against the tuned RBF SVM: {cell(orb, "disc")} on seeds 0 to 9, {cell(orb, "hold")} on seeds 10 to 19; word: {orb.word}.', '',
     '## Per label (10 cells: 2 encoders x q in {4, 6, 8, 11, 16})', '']
rows = []
for lab in LABELS:
    for con, name in (('T-rbf', 'tuned RBF SVM'), ('T-best', 'best classical of ten')):
        r = rep('label', con, lab)
        rows.append([lab, name, cell(r, 'disc'), cell(r, 'hold'), r.word_detail])
P += table(['Label', 'Comparator', 'Seeds 0 to 9: difference (interval); adjusted p; verdict', 'Seeds 10 to 19', 'Word by the rule'], rows)
P += ['', '## Per label, encoder and seed set (5 cells: q in {4, 6, 8, 11, 16})', '']
rows = []
for lab in LABELS:
    for m in ENC:
        for con, name in (('T-rbf', 'tuned RBF SVM'), ('T-best', 'best classical of ten')):
            r = rep('label and encoder', con, lab, m)
            rows.append([lab, ENC[m], name, cell(r, 'disc'), cell(r, 'hold')])
P += table(['Label', 'Encoder', 'Comparator', 'Seeds 0 to 9: difference (interval); adjusted p; verdict', 'Seeds 10 to 19'], rows)
P += ['', '## Counts', '']
rows = []
for con, name in (('T-rbf', 'tuned RBF SVM'), ('T-best', 'best classical of ten')):
    rows.append([name, 'labels, both seed sets required', count_line(con), ''])
    rows.append([name, 'labels, one seed set', set_line(con, 'disc'), set_line(con, 'hold')])
    rows.append([name, 'cells (label x encoder x q)', cells_line(con, 'disc'), cells_line(con, 'hold')])
P += table(['Comparator', 'What is counted', 'Seeds 0 to 9 (or both)', 'Seeds 10 to 19'], rows)
P += ['', '## Edge shares of the inner-CV picks (all labels; grids not extended)', '']
rows = []
for clf, nm in (('r2_tuned', 'two-repetition quantum SVM (C 0.01 to 100, beta 1/16 to 2)'), ('svm_rbf_cv', 'tuned RBF SVM (C 0.01 to 100, gamma scale, 0.01, 0.1, 1)')):
    for axis, side in (('C', 'high'), ('C', 'low'), ('bandwidth', 'low'), ('bandwidth', 'high')):
        a, b = edge('disc', clf, axis, side), edge('hold', clf, axis, side)
        rows.append([nm, f'{axis} {side} ({a.edge_value})', f'{int(a.picks_on_edge)} of {int(a.units)} ({a.share:.3f})', f'{int(b.picks_on_edge)} of {int(b.units)} ({b.share:.3f})'])
P += table(['Arm', 'Edge', 'Seeds 0 to 9', 'Seeds 10 to 19'], rows)
P += ['', 'Limits to state with these numbers: two encoders (MedSigLIP v2, RAD-DINO); the band-table preprocessing (last scaling step fitted on training plus test rows',
      'without labels); grids as above, not extended; seeds 10 to 19 are further subsets of the same cohort; the run was specified after earlier results were known.']
with open(os.path.join(HERE, 'paper_sentence.md'), 'w') as f:
    f.write('\n'.join(P) + '\n')
print('\n'.join(P))
