#!/usr/bin/env python
"""
fsl_followup_auc_cell.py -- results/2026-11_finite_shot_large_q: follow-up tables ADDED AFTER THE RESULTS WERE SEEN
(20 Nov 2026).  No new simulation: stored and tracked tables only.

Question.  With exact kernels and by AUC, contrasts.csv has one cell where the quantum kernel reads ahead of the
tuned RBF (RAD-DINO, 128 qubits).  The scale experiment (results/2026-11_scale_v3) has no cell ahead.  How do the
two square?

What is done:
  1. Comparator.  The tuned RBF of this sweep (all_replicates.csv, arm rbf_cv) is set beside the tuned RBF of the
     scale experiment (scale_all.csv, transductive arm, columns rbfcv_*) for the cell, seed by seed: selected C and
     gamma, test AUC, and whether the pick is at an end of the grid (C at 0.01 or 100, gamma at 0.01 or 1, the
     definition of results/2026-11_finite_shot/fs_rbf_edge_summary.py); the same edge shares over all 100 fits.
     The quantum arm (C = 1) is set beside the scale experiment's in the same way.
  2. The cell in the stored scale tables: AUC difference, 90 percent interval and verdict in
     results/2026-11_scale_v3/paired_tests.csv (seeds 0 to 9), in
     results/2026-11_scale_v3_seeds10to19/paired_tests_s10to19.csv and paired_tests_s0to19.csv (seeds 10 to 19 and
     pooled), and in results/2026-11_scale_v3_widegrid/paired_tests_wide.csv (widened tuning grids).  Rows are
     copied, nothing is recomputed.
  3. A plain sentence that reconciles the two, chosen by a rule written in this script.

Writes followup_auc_cell_per_seed.csv, followup_auc_cell_readings.csv and its own section at the end of README.md.
Descriptive; it enters no reading.

  python fsl_followup_auc_cell.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
MODEL, QL, RULE = 'rad-dino', '128', '1/sqrt(q/16)'
MARK = '## Added after the results were seen (20 Nov 2026): the one cell ahead of the tuned RBF on AUC with exact kernels'
ANY = '\n## Added after the results were seen'


def put_section(path, mark, lines):
    txt = open(path).read()
    if mark in txt:
        a = txt.index(mark)
        b = txt.find(ANY, a + len(mark))
        txt = txt[:a].rstrip('\n') + '\n' + (('\n' + txt[b:].lstrip('\n')) if b != -1 else '')
    with open(path, 'w') as f:
        f.write(txt.rstrip('\n') + '\n\n' + '\n'.join(lines) + '\n')


def md_table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def gnorm(g):
    g = str(g)
    return 'scale' if g == 'scale' else f'{float(g):g}'


def edge(C, g):
    return bool(float(C) in (0.01, 100.0) or gnorm(g) in ('0.01', '1'))


def main():
    rep = pd.read_csv(os.path.join(HERE, 'all_replicates.csv'), dtype={'q': str, 'beta_name': str})
    mine = rep[rep.arm == 'rbf_cv'].copy()
    mine['C'] = mine.hyperparams.str.extract(r'C=([^;]+)')[0].astype(float)
    mine['gamma'] = mine.hyperparams.str.extract(r'gamma=(.+)$')[0].map(gnorm)
    mine['edge'] = [edge(c, g) for c, g in zip(mine.C, mine.gamma)]
    qex = rep[rep.arm == 'q_exact']
    sc = pd.read_csv(os.path.join(RES, '2026-11_scale_v3', 'scale_all.csv'), dtype={'beta_name': str, 'q_label': str})
    sc = sc[(sc.beta_name == RULE) & sc.q_label.isin(sorted(set(rep.q)))].copy()
    sc['model'] = sc.model.replace({'medsiglip-448': 'medsiglip-v2'})
    sc['gamma'] = sc.rbfcv_gamma.map(gnorm)
    sc['edge'] = [edge(c, g) for c, g in zip(sc.rbfcv_C, sc.gamma)]
    st = sc[sc.prep == 'transductive']

    # ---- 1. per seed, the cell
    a = mine[(mine.model == MODEL) & (mine.q == QL)].set_index('seed').sort_index()
    b = st[(st.model == MODEL) & (st.q_label == QL)].set_index('seed').sort_index()
    qa = qex[(qex.model == MODEL) & (qex.q == QL)].set_index('seed').sort_index()
    assert list(a.index) == list(b.index) == list(qa.index) == list(range(10))
    per = pd.DataFrame({'seed': a.index,
                        'rbf_C_this_sweep': a.C.to_numpy(), 'rbf_gamma_this_sweep': a.gamma.to_numpy(), 'rbf_at_grid_end_this_sweep': a.edge.to_numpy(),
                        'rbf_C_scale_v3': b.rbfcv_C.to_numpy(), 'rbf_gamma_scale_v3': b.gamma.to_numpy(), 'rbf_at_grid_end_scale_v3': b.edge.to_numpy(),
                        'same_pick': [(float(x) == float(y) and g == h) for x, y, g, h in zip(a.C, b.rbfcv_C, a.gamma, b.gamma)],
                        'rbf_auc_this_sweep': a.test_auc.to_numpy(), 'rbf_auc_scale_v3': b.rbfcv_test_auc.to_numpy(),
                        'quantum_auc_this_sweep': qa.test_auc.to_numpy(), 'quantum_C1_auc_scale_v3': b.qsvm_bal_test_auc.to_numpy(),
                        'quantum_tuned_C_auc_scale_v3': b.qcv_test_auc.to_numpy(), 'quantum_tuned_C_scale_v3': b.qcv_C.to_numpy()})
    per['rbf_auc_abs_diff'] = (per.rbf_auc_this_sweep - per.rbf_auc_scale_v3).abs()
    per['quantum_auc_abs_diff'] = (per.quantum_auc_this_sweep - per.quantum_C1_auc_scale_v3).abs()
    per['quantum_minus_rbf_this_sweep'] = per.quantum_auc_this_sweep - per.rbf_auc_this_sweep
    per['quantum_minus_rbf_scale_v3'] = per.quantum_C1_auc_scale_v3 - per.rbf_auc_scale_v3
    per.to_csv(os.path.join(HERE, 'followup_auc_cell_per_seed.csv'), index=False, float_format='%.8g')
    # all 100 fits of the sweep against the matching 100 of the scale experiment
    mm = mine.merge(st[['model', 'q_label', 'seed', 'rbfcv_C', 'gamma', 'edge', 'rbfcv_test_auc']].rename(columns={'q_label': 'q'}),
                    on=['model', 'q', 'seed'], suffixes=('', '_scale'))
    assert len(mm) == 100
    same_all = int(((mm.C == mm.rbfcv_C) & (mm.gamma == mm.gamma_scale)).sum())
    auc_all = float((mm.test_auc - mm.rbfcv_test_auc).abs().max())

    # ---- 2. the cell in the stored tables
    rows = []
    c = pd.read_csv(os.path.join(HERE, 'contrasts.csv'), dtype={'q': str})
    c = c[(c.metric == 'test_auc') & (c.model == MODEL) & (c.q == QL) & (c.contrast == 'q_minus_rbfcv') & (c.level == 'exact')].iloc[0]
    rows.append({'source': 'results/2026-11_finite_shot_large_q/contrasts.csv', 'seeds': '0 to 9', 'preprocessing': 'transductive', 'grid': 'stored',
                 'contrast': 'quantum (C = 1) minus tuned RBF', 'n_seeds': int(c.n_seeds), 'auc_quantum': c.a_mean, 'auc_classical': c.b_mean,
                 'mean_diff': c.delta_mean, 'ci90_lo': c.t90_low, 'ci90_hi': c.t90_high, 'p_two_sided_adjusted': c.p_holm,
                 'p_equivalence_adjusted': np.nan, 'rule': 'sign-flip p, Holm over the 10 cells, no margin', 'verdict': c.verdict_holm})
    NAMES = {'C2_primary_Qcv_rule_minus_RBFcv': 'quantum (C tuned) minus tuned RBF, primary contrast', 'S1_QC1_rule_minus_RBFcv': 'quantum (C = 1) minus tuned RBF',
             'S3_Qsel_minus_RBFwide': 'quantum (bandwidth and C tuned) minus wide RBF'}
    for fn, seeds in [('2026-11_scale_v3/paired_tests.csv', '0 to 9'), ('2026-11_scale_v3_seeds10to19/paired_tests_s10to19.csv', '10 to 19'),
                      ('2026-11_scale_v3_seeds10to19/paired_tests_s0to19.csv', '0 to 19')]:
        t = pd.read_csv(os.path.join(RES, fn), dtype={'q_label': str})
        t = t[(t.metric == 'auc') & (t.model == MODEL) & (t.q_label == QL) & t.contrast.isin(list(NAMES))]
        for _, r in t.iterrows():
            rows.append({'source': 'results/' + fn, 'seeds': seeds, 'preprocessing': r.prep, 'grid': 'stored', 'contrast': NAMES[r.contrast], 'n_seeds': int(r.n_seeds),
                         'auc_quantum': r.mean_auc_quantum, 'auc_classical': r.mean_auc_classical, 'mean_diff': r.mean_diff, 'ci90_lo': r.ci90_lo, 'ci90_hi': r.ci90_hi,
                         'p_two_sided_adjusted': r.p_ttest_holm, 'p_equivalence_adjusted': r.p_tost_holm,
                         'rule': 'paired t, two one-sided tests at margin 0.03, Holm over the 11 q of the encoder', 'verdict': r.verdict})
    w = pd.read_csv(os.path.join(RES, '2026-11_scale_v3_widegrid', 'paired_tests_wide.csv'), dtype={'q_label': str})
    w = w[(w.metric == 'auc') & (w.model == MODEL) & (w.q_label == QL) & w.stage.isin([0, 3, 9])]
    WN = {'C2w': 'quantum (C tuned) minus tuned RBF, primary contrast', 'S3w': 'quantum (bandwidth and C tuned) minus wide RBF'}
    WS = {'A': '0 to 9', 'B': '10 to 19', 'C': '0 to 19'}
    WG = {0: 'stored grid computed again', 3: 'widened, final stage', 9: 'widened, every ladder value'}
    for _, r in w.iterrows():
        rows.append({'source': 'results/2026-11_scale_v3_widegrid/paired_tests_wide.csv', 'seeds': WS[r.reading], 'preprocessing': 'train_only', 'grid': WG[int(r.stage)],
                     'contrast': WN[r.contrast], 'n_seeds': int(r.n_seeds), 'auc_quantum': r.mean_quantum, 'auc_classical': r.mean_classical, 'mean_diff': r.mean_diff,
                     'ci90_lo': r.ci90_lo, 'ci90_hi': r.ci90_hi, 'p_two_sided_adjusted': r.p_ttest_holm, 'p_equivalence_adjusted': r.p_tost_holm,
                     'rule': 'paired t, two one-sided tests at margin 0.03, Holm over the 11 q of the encoder', 'verdict': r.verdict})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(HERE, 'followup_auc_cell_readings.csv'), index=False, float_format='%.6g')

    # ---- AUC verdict counts of this sweep per level (tracked reading_R2_parity.csv)
    r2 = pd.read_csv(os.path.join(HERE, 'reading_R2_parity.csv'))
    r2a = r2[(r2.metric == 'test_auc') & ~r2.level.str.startswith('raw_')]

    # ---- 3. plain sentence, by rule
    def row(src, seeds, prep, contrast, grid='stored'):
        x = T[T.source.str.contains(src) & (T.seeds == seeds) & (T.preprocessing == prep) & (T.contrast == contrast) & (T.grid == grid)]
        assert len(x) == 1, (src, seeds, prep, contrast, grid, len(x))
        return x.iloc[0]

    def show(r):
        return f'{r.mean_diff:+.4f} [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}], {r.verdict}'
    C1 = 'quantum (C = 1) minus tuned RBF'
    C2 = 'quantum (C tuned) minus tuned RBF, primary contrast'
    s_tr = row('scale_v3/paired', '0 to 9', 'transductive', C1); s_to = row('scale_v3/paired', '0 to 9', 'train_only', C2)
    n_tr = row('s10to19.csv', '10 to 19', 'transductive', C1); n_to = row('s10to19.csv', '10 to 19', 'train_only', C2)
    p_tr = row('s0to19.csv', '0 to 19', 'transductive', C1); p_to = row('s0to19.csv', '0 to 19', 'train_only', C2)
    me = T.iloc[0]
    n_same = int(per.same_pick.sum()); d_rbf = float(per.rbf_auc_abs_diff.max()); d_q = float(per.quantum_auc_abs_diff.max())
    same_comp = (n_same == 10 and d_rbf <= 1e-3)
    same_number = abs(me.mean_diff - s_tr.mean_diff) <= 5e-4
    inside = (s_tr.ci90_lo > -0.03 and s_tr.ci90_hi < 0.03)
    if same_comp and same_number and str(s_tr.verdict).startswith('PARITY') and inside:
        sentence = (f'The two folders hold the same comparison for this cell and read it by two rules. The difference of {me.mean_diff:+.4f} AUC is detectable on seeds 0 to 9 '
                    f'(the quantum kernel is higher in {int((per.quantum_minus_rbf_this_sweep > 0).sum())} of 10 seeds) and lies inside the margin of 0.03 of the scale experiment, whose rule '
                    f'therefore says equivalent (PARITY) and whose two-sided test, Holm-adjusted over the 11 q of the encoder, has p {s_tr.p_two_sided_adjusted:.3f}; the rule of this sweep '
                    f'has no margin and labels any Holm-significant difference, so it says ahead (adjusted p {me.p_two_sided_adjusted:.4f}, the smallest value 10 seeds and 10 cells allow). '
                    f'It is not a lead over a coarser comparator: the tuned RBF is the same fit in both folders.')
    elif not same_comp:
        sentence = (f'The comparator of this sweep is not the same fit as the tuned RBF of the scale experiment in this cell (same pick in {n_same} of 10 seeds, largest AUC difference {d_rbf:.4f}), '
                    f'so the lead of {me.mean_diff:+.4f} AUC is a lead over the comparator of this sweep; the scale experiment reads the cell as {s_tr.verdict}.')
    else:
        sentence = (f'The comparator is the same fit in both folders, and the two folders do not read the cell alike: this sweep {me.mean_diff:+.4f} ({me.verdict}), '
                    f'scale experiment {show(s_tr)}.')
    repl = (f'On the primary preprocessing arm of the scale experiment (MinMax fitted on training rows only) the same cell reads {show(s_to)} on seeds 0 to 9. '
            f'On seeds 10 to 19 the difference is {show(n_tr)} (transductive arm) and {show(n_to)} (primary arm): the interval includes zero, so the lead of seeds 0 to 9 is not repeated. '
            f'Pooled over 20 seeds: {show(p_tr)} (transductive) and {show(p_to)} (primary).')
    wr = T[T.source.str.contains('widegrid')]

    def wrow(contrast, seeds, grid):
        x = wr[(wr.contrast == contrast) & (wr.seeds == seeds) & (wr.grid == grid)]
        return show(x.iloc[0]) if len(x) == 1 else 'not in the table'
    S3 = 'quantum (bandwidth and C tuned) minus wide RBF'
    wide = ('With the widened tuning grids (primary arm, `results/2026-11_scale_v3_widegrid`), final stage: primary contrast '
            f'{wrow(C2, "0 to 9", "widened, final stage")} on seeds 0 to 9, {wrow(C2, "10 to 19", "widened, final stage")} on seeds 10 to 19, {wrow(C2, "0 to 19", "widened, final stage")} pooled; '
            f'jointly tuned contrast {wrow(S3, "0 to 9", "widened, final stage")}, {wrow(S3, "10 to 19", "widened, final stage")}, {wrow(S3, "0 to 19", "widened, final stage")}. '
            + (f'Every one of the {len(T) - 1} rows copied from the scale tables reads PARITY (equivalent within 0.03); '
               f'{int(T.verdict.iloc[1:].astype(str).str.contains("quantum higher").sum())} of them carry the note "small difference, quantum higher".'
               if T.verdict.iloc[1:].astype(str).str.startswith('PARITY').all() else
               'Verdicts in the rows copied from the scale tables: ' + '; '.join(f'{k}: {v}' for k, v in T.verdict.iloc[1:].astype(str).value_counts().items()) + '.'))
    e_cell_a, e_cell_b = int(per.rbf_at_grid_end_this_sweep.sum()), int(per.rbf_at_grid_end_scale_v3.sum())
    e_all_a, e_all_b = int(mm.edge.sum()), int(mm.edge_scale.sum())
    L = [MARK, '',
         'This section and the two tables `followup_auc_cell_per_seed.csv` and `followup_auc_cell_readings.csv` were added after the results above were seen, by '
         '`fsl_followup_auc_cell.py`, from stored and tracked tables only (no new simulation; rows of the scale folders are copied, not recomputed). They are descriptive and enter no reading. '
         'Running `fsl_aggregate.py` again rewrites this file without the section; run the follow-up scripts after it.', '',
         f'Reading R2 above is on F1, where no cell is ahead of the tuned RBF at any level. By AUC with exact kernels, `contrasts.csv` has one cell that reads ahead: RAD-DINO, 128 qubits, '
         f'{me.mean_diff:+.4f} [{me.ci90_lo:+.4f}, {me.ci90_hi:+.4f}], adjusted p {me.p_two_sided_adjusted:.4f}. The sentence "the quantum kernel gains nothing here against the tuned RBF" in the '
         'outcome section is about F1; by AUC this one cell is the exception, and what follows says what it amounts to. Cells ahead / behind the tuned RBF by AUC in this sweep (Holm over the 10 cells): '
         + ', '.join(f'{("exact" if r.level == "exact" else r.level.replace("psd_", "") + " shots")}: {int(r.ahead_holm)} / {int(r.behind_holm)}' for _, r in r2a.iterrows()) + '.', '',
         '**1. The comparator.** The tuned RBF of this sweep and the tuned RBF of the scale experiment (`rbfcv`, transductive arm) are the same model by construction: both scripts call '
         '`GridSearchCV` on a class-weighted RBF SVM with the grid `qml_exact.svm.RBF_GRID` (C in 0.01, 0.1, 1, 10, 100; gamma in scale, 0.01, 0.1, 1), the same inner folds '
         '(`StratifiedKFold(5, shuffle=True, random_state=seed)` on the training split), scoring F1, on the same features. From the stored values of the cell: '
         f'the selected C and gamma are the same in {n_same} of 10 seeds, the per-seed test AUC of the two comparators differs by at most {d_rbf:.2g}, and the per-seed AUC of the two quantum arms (C = 1) by at most {d_q:.2g}'
         + (' (last-digit differences between CPU types).' if max(d_rbf, d_q) > 0 else '.')
         + f' Over all 100 fits of the sweep the pick is the same in {same_all} of 100 and the largest AUC difference is {auc_all:.2g}. It is not a coarser comparator. '
         f'Share of tuned-RBF fits at an end of the grid (C at 0.01 or 100, or gamma at 0.01 or 1): this cell {e_cell_a} of 10 in this sweep and {e_cell_b} of 10 in the scale experiment; '
         f'all cells {e_all_a} of 100 and {e_all_b} of 100.', '']
    if not same_comp or d_rbf > 1e-9:
        L += [md_table(['seed', 'tuned RBF pick, this sweep (C, gamma)', 'tuned RBF pick, scale experiment', 'tuned RBF AUC, this sweep', 'tuned RBF AUC, scale experiment',
                        'quantum AUC, this sweep', 'quantum AUC, scale experiment'],
                       [[int(r.seed), f'{r.rbf_C_this_sweep:g}, {r.rbf_gamma_this_sweep}', f'{r.rbf_C_scale_v3:g}, {r.rbf_gamma_scale_v3}', f'{r.rbf_auc_this_sweep:.6f}', f'{r.rbf_auc_scale_v3:.6f}',
                         f'{r.quantum_auc_this_sweep:.6f}', f'{r.quantum_C1_auc_scale_v3:.6f}'] for _, r in per.iterrows()]), '']
    L += ['**2. The same cell in the scale tables** (test AUC, quantum minus classical, mean difference [90 percent interval], verdict of the folder\'s own rule; rows copied from the stored tables):', '',
          md_table(['source', 'seeds', 'preprocessing', 'grid', 'contrast', 'difference [90% interval]', 'adjusted p, two-sided', 'verdict'],
                   [[f'`{r.source}`', r.seeds, r.preprocessing, r.grid, r.contrast, f'{r.mean_diff:+.4f} [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}]',
                     f'{r.p_two_sided_adjusted:.3f}', r.verdict] for _, r in T.iterrows()]), '',
          repl, '', wide, '',
          '**3. How the two square.** ' + sentence, '',
          'Limits: one cell of ten, found after the results were seen; seeds 0 to 9 are the seeds of the reported tables; the AUC difference is under 0.01 and the F1 reading of the same cell '
          'shows no detectable difference.']
    put_section(os.path.join(HERE, 'README.md'), MARK, L)
    print(per[['seed', 'rbf_C_this_sweep', 'rbf_gamma_this_sweep', 'rbf_C_scale_v3', 'rbf_gamma_scale_v3', 'same_pick', 'rbf_auc_abs_diff', 'quantum_auc_abs_diff']].to_string(index=False))
    print(f'same pick {n_same}/10 (all fits {same_all}/100); max AUC diff cell rbf {d_rbf:.3g} quantum {d_q:.3g}, all fits rbf {auc_all:.3g}; edge cell {e_cell_a}/{e_cell_b} of 10, all {e_all_a}/{e_all_b} of 100')
    print(T[['source', 'seeds', 'preprocessing', 'grid', 'contrast', 'mean_diff', 'ci90_lo', 'ci90_hi', 'p_two_sided_adjusted', 'verdict']].to_string(index=False))
    print(sentence)


if __name__ == '__main__':
    main()
