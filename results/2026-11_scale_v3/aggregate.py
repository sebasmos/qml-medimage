#!/usr/bin/env python
"""
aggregate.py -- results/2026-11_scale_v3: parts -> aggregate CSVs and summary.md, by the fixed criteria of
RUNBOOK.md (C1 threshold bracket, C2 parity under the rule, C3 without the rule).

  python results/2026-11_scale_v3/aggregate.py [--parts DIR] [--out DIR]

Reads per-seed aggregate rows only.  Writes scale_all.csv, scale_summary.csv, threshold.csv,
paired_tests.csv, pooled_tests.csv, tuning_summary.csv, prep_shift.csv, v2_check.csv, summary.md and
README.md (the result stated against the readings written in RUNBOOK.md, produced by rule from the tables).
"""
import argparse
import glob
import os

import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3/parts'
PREPS = ['train_only', 'transductive']
PRIMARY_PREP = 'train_only'
MODELS = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
Q_ORDER = ['20', '24', '28', '32', '48', '64', '96', '128', '256', '512', 'full']
BETAS = ['1', '1/2', '1/4', '1/sqrt(q/16)']
RULE = '1/sqrt(q/16)'
C_GRID = [0.01, 0.1, 1, 10, 100]
SEEDS = list(range(10))
MARGIN = 0.03
ALPHA = 0.05
EXPECTED_ROWS = len(PREPS) * len(MODELS) * len(Q_ORDER) * len(SEEDS) * len(BETAS)

# name -> (quantum side, classical side, label); sides are column stems resolved in per_seed_table()
CONTRASTS = [
    ('C2_primary_Qcv_rule_minus_RBFcv', 'q_cv_rule', 'rbfcv', 'PRIMARY (C2)'),
    ('C3_Qcv_beta1_minus_RBFcv', 'q_cv_beta1', 'rbfcv', 'C3, without the rule'),
    ('S1_QC1_rule_minus_RBFcv', 'q_c1_rule', 'rbfcv', 'secondary'),
    ('S2_QC1_rule_minus_RBFC1', 'q_c1_rule', 'rbf_c1', 'secondary (v1 and v2 contrast)'),
    ('S3_Qsel_minus_RBFwide', 'q_sel', 'rbfwide', 'secondary'),
    ('S4_Qcv_rule_minus_LINcv', 'q_cv_rule', 'lincv', 'secondary'),
    ('S5_QC1_beta1_minus_RBFcv', 'q_c1_beta1', 'rbfcv', 'secondary, without the rule at C = 1'),
]


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def signflip_p(d):
    """Exact two-sided sign-flip p value of the mean (2^n assignments)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0 or n > 16:
        return np.nan
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    means = np.abs((signs * d).mean(axis=1))
    return float((means >= abs(d.mean()) - 1e-12).mean())


def paired_stats(d):
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    r = {'n_seeds': n, 'mean_diff': np.nan, 'sd_diff': np.nan, 'ci90_lo': np.nan, 'ci90_hi': np.nan,
         'ci95_lo': np.nan, 'ci95_hi': np.nan, 'p_ttest': np.nan, 'p_tost': np.nan, 'p_signflip': np.nan}
    if n < 3:
        return r
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    r.update({'mean_diff': m, 'sd_diff': sd, 'p_signflip': signflip_p(d)})
    if se == 0:
        r.update({'ci90_lo': m, 'ci90_hi': m, 'ci95_lo': m, 'ci95_hi': m,
                  'p_ttest': 1.0 if m == 0 else 0.0, 'p_tost': 0.0 if abs(m) < MARGIN else 1.0})
        return r
    t90, t95 = stats.t.ppf(0.95, n - 1), stats.t.ppf(0.975, n - 1)
    r.update({'ci90_lo': m - t90 * se, 'ci90_hi': m + t90 * se, 'ci95_lo': m - t95 * se, 'ci95_hi': m + t95 * se,
              'p_ttest': float(2 * stats.t.sf(abs(m) / se, n - 1)),
              'p_tost': float(max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1)))})
    return r


def verdict(row):
    if np.isnan(row['p_tost_holm']):
        return 'NO DATA'
    sig = row['p_ttest_holm'] < ALPHA
    if row['p_tost_holm'] < ALPHA:
        return 'PARITY' + (' (small difference, quantum %s)' % ('lower' if row['mean_diff'] < 0 else 'higher') if sig else '')
    if sig:
        return 'QUANTUM LOWER' if row['mean_diff'] < 0 else 'QUANTUM HIGHER'
    return 'NOT SHOWN'


def per_seed_table(df):
    """One row per (prep, model, q_label, seed) with the test F1 / AUC / collapse of every arm."""
    key = ['prep', 'model', 'q_label', 'seed']
    rows = []
    for k, g in df.groupby(key, sort=False):
        g = g.set_index('beta_name')
        if not all(b in g.index for b in BETAS):
            continue
        r0 = g.iloc[0]
        row = dict(zip(key, k))
        row['q'] = int(r0['q'])
        nt = int(r0['N_test'])

        def degen(npos):
            return int(int(npos) in (0, nt))
        for stem, col in [('rbfcv', 'rbfcv'), ('rbfwide', 'rbfwide'), ('lincv', 'lincv')]:
            row[f'{stem}_f1'], row[f'{stem}_auc'], row[f'{stem}_collapse'] = r0[f'{col}_test_f1'], r0[f'{col}_test_auc'], r0[f'{col}_collapse']
            row[f'{stem}_degenerate'] = degen(r0[f'{col}_n_pred_pos'])
        for stem, col in [('rbf_c1', 'rbf_bal'), ('lin_c1', 'lin_bal')]:
            row[f'{stem}_f1'], row[f'{stem}_auc'], row[f'{stem}_collapse'] = r0[f'{col}_test_f1'], r0[f'{col}_test_auc'], r0[f'{col}_collapse']
            row[f'{stem}_degenerate'] = degen(r0[f'{col}_n_pred_pos'])
        for tag, b in [('rule', RULE), ('beta1', '1')]:
            rb = g.loc[b]
            row[f'q_c1_{tag}_f1'], row[f'q_c1_{tag}_auc'], row[f'q_c1_{tag}_collapse'] = rb['qsvm_bal_test_f1'], rb['qsvm_bal_test_auc'], rb['qsvm_bal_collapse']
            row[f'q_cv_{tag}_f1'], row[f'q_cv_{tag}_auc'], row[f'q_cv_{tag}_collapse'] = rb['qcv_test_f1'], rb['qcv_test_auc'], rb['qcv_collapse']
            row[f'q_cv_{tag}_C'] = rb['qcv_C']
            row[f'q_c1_{tag}_degenerate'] = degen(rb['qsvm_bal_n_pred_pos'])
            row[f'q_cv_{tag}_degenerate'] = degen(rb['qcv_n_pred_pos'])
        # Q_sel: beta and C jointly by inner-CV F1; ties to the first beta in BETAS order, then the smaller C
        best = None
        for b in BETAS:
            for C in C_GRID:
                s = g.loc[b, f'qsvm_bal_cvf1_C{C}']
                if best is None or s > best[0]:
                    best = (s, b, C)
        _, b, C = best
        row['q_sel_f1'], row['q_sel_auc'] = g.loc[b, f'qsvm_bal_testf1_C{C}'], g.loc[b, f'qsvm_bal_testauc_C{C}']
        row['q_sel_collapse'] = g.loc[b, f'qsvm_bal_collapse_C{C}']
        row['q_sel_degenerate'] = degen(g.loc[b, f'qsvm_bal_npos_C{C}'])
        row['q_sel_beta'], row['q_sel_C'] = b, C
        row['rbfcv_C'], row['rbfcv_gamma'] = r0['rbfcv_C'], str(r0['rbfcv_gamma'])
        row['rbfwide_C'], row['rbfwide_gamma_mult'] = r0['rbfwide_C'], r0['rbfwide_gamma_mult']
        row['lincv_C'] = r0['lincv_C']
        rows.append(row)
    return pd.DataFrame(rows)


ENC = {'medsiglip-448': 'MedSigLIP-448 (v2 files)', 'rad-dino': 'RAD-DINO', 'vit-patch32-cls': 'ViT-B/32 CLS'}


def qlist(t):
    return ', '.join(t.q_label) if len(t) else 'none'


def reading_c2(t):
    """The pre-written reading of RUNBOOK.md for one encoder (rows of the primary contrast, test F1)."""
    par, low = t[t.verdict.str.startswith('PARITY')], t[t.verdict == 'QUANTUM LOWER']
    high, ns = t[t.verdict == 'QUANTUM HIGHER'], t[t.verdict == 'NOT SHOWN']
    oc = t[t.n_degenerate_quantum > t.n_seeds / 2]
    rng = (f'mean difference from {t.mean_diff.min():+.3f} (q = {t.loc[t.mean_diff.idxmin()].q_label}) to '
           f'{t.mean_diff.max():+.3f} (q = {t.loc[t.mean_diff.idxmax()].q_label}); widest 90 percent interval '
           f'[{t.ci90_lo.min():+.3f}, {t.ci90_hi.max():+.3f}] taken over all q')
    if len(low):
        head = (f'QUANTUM LOWER at q = {qlist(low)}. Reading: the rule does not keep parity there, and "parity up to '
                f'the full embedding dimension" is not supported for this encoder. PARITY at q = {qlist(par)}; '
                f'NOT SHOWN at q = {qlist(ns)}; QUANTUM HIGHER at q = {qlist(high)}.')
    elif len(par) == len(t):
        head = (f'PARITY at all {len(t)} q. Reading: with the rule the quantum kernel SVM is equivalent to the tuned '
                f'RBF SVM within {MARGIN} F1 from 20 qubits to the full embedding dimension. A tie, no advantage.')
    elif len(high):
        head = (f'QUANTUM HIGHER at q = {qlist(high)}. Reading: an observed difference on one dataset at 10 seeds, '
                f'not called an advantage. PARITY at q = {qlist(par)}; NOT SHOWN at q = {qlist(ns)}; no QUANTUM LOWER.')
    else:
        head = (f'PARITY at q = {qlist(par)}; NOT SHOWN at q = {qlist(ns)}; no QUANTUM LOWER. Reading: the rule keeps '
                f'the quantum kernel inside the reported intervals of tuned RBF, equivalence is shown only at the '
                f'listed q, the rest are not settled at 10 seeds. Not "parity at every q".')
    if len(oc):
        head += f' One-class predictions in more than half the seeds at q = {qlist(oc)}: those cells count as failed.'
    return head + ' ' + rng[0].upper() + rng[1:] + '.'


def verdict_block(f1, thr, ps):
    """Plain statement of the outcome, counted from the verdict column (no new rule, no new statistic)."""
    def counts(t):
        v = t.verdict
        return (int(v.str.startswith('PARITY').sum()), int((v == 'QUANTUM LOWER').sum()),
                int((v == 'QUANTUM HIGHER').sum()), int((v == 'NOT SHOWN').sum()))
    c2a = f1[f1.contrast == 'C2_primary_Qcv_rule_minus_RBFcv']
    c2 = c2a[c2a.prep == PRIMARY_PREP]
    c3 = f1[(f1.contrast == 'C3_Qcv_beta1_minus_RBFcv') & (f1.prep == PRIMARY_PREP)]
    L = ['## Verdict in plain words (primary arm, read against the runbook rule)', '']
    if not len(c2) or c2.mean_diff.isna().any():
        return L + ['Not available: the primary contrast has empty cells.', '']
    par, low, high, ns = counts(c2)
    L.append(f'- **With the bandwidth rule, quantum kernel SVM against the tuned RBF SVM, {len(c2)} cells '
             f'({c2.model.nunique()} encoders x {c2.q_label.nunique()} q):** the quantum kernel '
             + ('**does not gain in any cell**' if high == 0 else f'is higher in {high} cells (an observed difference, not called an advantage)')
             + f'. It ties (equivalent within {MARGIN} F1) in {par} cells, loses in {low} cells and {ns} cells are not settled at 10 seeds. '
             f'The mean difference is below zero in {int((c2.mean_diff < 0).sum())} of {len(c2)} cells.')
    for m in MODELS:
        t = c2[c2.model == m]
        p_, l_, h_, n_ = counts(t)
        word = ('loses at some q, so "parity up to the full embedding dimension" is not supported' if l_ else
                'ties at every q' if p_ == len(t) else 'ties at part of the grid, the rest is not settled, no loss shown')
        worst = t.loc[t.mean_diff.idxmin()]
        L.append(f'  - {ENC[m]}: {word} (tie {p_}, loss {l_}, gain {h_}, not settled {n_}; lowest mean difference '
                 f'{worst.mean_diff:+.3f} at q = {worst.q_label}, 90 percent interval [{worst.ci90_lo:+.3f}, {worst.ci90_hi:+.3f}], verdict {worst.verdict}).')
    if len(c3) and not c3.mean_diff.isna().any():
        p3, l3, h3, n3 = counts(c3)
        L.append(f'- **Without the rule (beta = 1):** the quantum kernel loses in {l3} of {len(c3)} cells, ties in {p3}, '
                 f'gains in {h3}, not settled in {n3}; the kernel concentrates and the classifier predicts one class at large q (Result 3).')
    pr = thr[thr.prep == PRIMARY_PREP]
    L.append('- **Concentration threshold (beta = 1):** ' + '; '.join(
        f'{ENC.get(r.model, r.model)} between {r["q_lo_last_share_le_0.5"]} and {r["q_hi_first_share_gt_0.5"]} qubits' for _, r in pr.iterrows()) + '.')
    tr = c2a[c2a.prep == 'transductive']
    if len(tr) == len(c2) and not tr.mean_diff.isna().any() and len(ps):
        a = c2.set_index(['model', 'q_label']).verdict
        b = tr.set_index(['model', 'q_label']).verdict.reindex(a.index)
        diff = [(ENC[m], q) for (m, q) in a.index if a[(m, q)] != b[(m, q)]]
        col = 'q_cv_rule_f1__diff_mean'
        big = ps.loc[ps[col].abs().idxmax()]
        pt, lt, ht, nt = counts(tr)
        L.append(f'- **Preprocessing arms:** fitting every step on the train split only (primary) against the earlier transductive MinMax step '
                 f'changes the verdict in {len(diff)} of {len(a)} cells'
                 + (' (' + '; '.join(f'{e} q = {q}' for e, q in diff) + ')' if diff else '')
                 + f'. Transductive arm: tie {pt}, loss {lt}, gain {ht}, not settled {nt}. Largest shift of the mean quantum F1 between arms: '
                 f'{big[col]:+.3f} ({ENC.get(big.model, big.model)}, q = {big.q_label}, train-only minus transductive); '
                 f'largest mean share of test angles outside [-1, 1] on the primary arm: {ps.test_frac_outside_unit_mean.max():.4f}.')
    L += ['', 'No cell supports a quantum advantage. NOT SHOWN is neither a tie nor a loss.', '']
    return L


def write_readme(out, status, df, thr, tests, pooled, tun, v2c, ps, shift):
    f1 = tests[tests.metric == 'f1']
    L = ['# Scale v3 (experiment X5): concentration threshold and bandwidth rule on clean embeddings', '',
         f'Status of the aggregate: **{status}**. This file is written by `aggregate.py` from the tables, by the',
         'readings fixed in `RUNBOOK.md` before the run. Numbers are means over seeds 0 to 9 unless stated.', '',
         'What was run: exact fidelity kernel (matrix product state contraction, CPU), three encoders, q from 20',
         'to the full embedding dimension (11 values), four bandwidth factors, two preprocessing arms',
         '(`train_only` is primary, `transductive` is the earlier path), quantum kernel SVM against a tuned RBF SVM',
         '(`RBF_cv`, the band-table definition). v1 (`../2026-11_scale`) and v2 (`../2026-11_scale_v2`) are kept as',
         'reported; this folder supersedes them for the scale section.', '']
    L += verdict_block(f1, thr, shift)
    L += ['## Result 1 (criterion C1): concentration threshold without the rule', '',
         'Criterion: at beta = 1, mean over seeds of the share of off-diagonal train Gram entries below 1e-3;',
         'the threshold is the bracket between the last grid q with share at most 0.5 and the first with share above 0.5.', '',
         '| encoder | arm | bracket (q_lo, q_hi] | share at q_lo | share at q_hi | seeds per bracket |', '|---|---|---|---|---|---|']
    for _, r in thr.iterrows():
        lo, hi = r['q_lo_last_share_le_0.5'], r['q_hi_first_share_gt_0.5']
        L.append(f'| {ENC.get(r.model, r.model)} | {r.prep} | ({lo}, {hi}] | {fmt(r.get(f"share_q{lo}", np.nan))} | '
                 f'{fmt(r.get(f"share_q{hi}", np.nan))} | {r.seeds_per_bracket} |')
    pr = thr[thr.prep == PRIMARY_PREP]
    br = sorted({f'({r["q_lo_last_share_le_0.5"]}, {r["q_hi_first_share_gt_0.5"]}]' for _, r in pr.iterrows()})
    same = all((thr[thr.model == m][['q_lo_last_share_le_0.5', 'q_hi_first_share_gt_0.5']].drop_duplicates().shape[0] == 1)
               for m in thr.model.unique())
    L += ['', f'Reading: on the primary arm the bracket is {" or ".join(br)} over the three encoders. The earlier wording '
          '("past about 48 qubits", "between 32 and 64") is to be replaced by these brackets, per encoder. '
          f'The two preprocessing arms give {"the same bracket for every encoder" if same else "different brackets for at least one encoder (both are in the table; the train-only one is the headline)"}.', '']
    L += ['## Result 2 (criterion C2): with the rule, quantum minus tuned RBF', '',
          f'Contrast: test F1 of the quantum kernel SVM at beta = 1/sqrt(q/16), C by inner CV, minus test F1 of `RBF_cv`, paired by seed. '
          f'Margin {MARGIN}, Holm over the 11 q of an encoder. Primary arm:', '']
    c2 = f1[f1.contrast == 'C2_primary_Qcv_rule_minus_RBFcv']
    for m in MODELS:
        t = c2[(c2.prep == PRIMARY_PREP) & (c2.model == m)]
        if len(t) and t.mean_diff.notna().all():
            L.append(f'- **{ENC[m]}**: {reading_c2(t)}')
    L += ['', 'Primary contrast per q, primary arm (test F1, 10 seeds; Holm over the 11 q of an encoder):', '',
          '| encoder | q | quantum | tuned RBF | mean difference | 90 percent interval | equivalence p (Holm) | two-sided p (Holm) | verdict |',
          '|---|---|---|---|---|---|---|---|---|']
    for m in MODELS:
        for _, r in c2[(c2.prep == PRIMARY_PREP) & (c2.model == m)].iterrows():
            L.append(f'| {ENC[m]} | {r.q_label} | {r.mean_quantum:.3f} | {r.mean_classical:.3f} | {r.mean_diff:+.3f} | '
                     f'[{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}] | {r.p_tost_holm:.3f} | {r.p_ttest_holm:.3f} | {r.verdict} |')
    L += ['', 'Sensitivity arm (transductive):', '']
    for m in MODELS:
        t = c2[(c2.prep == 'transductive') & (c2.model == m)]
        if len(t) and t.mean_diff.notna().all():
            L.append(f'- {ENC[m]}: {reading_c2(t)}')
    L += ['', 'Pooled over q (descriptive, mean over the 11 q inside a seed, then a paired interval over seeds):', '',
          '| encoder | arm | mean difference | 90 percent interval | 95 percent interval |', '|---|---|---|---|---|']
    for _, r in pooled[(pooled.metric == 'f1') & (pooled.contrast == 'C2_primary_Qcv_rule_minus_RBFcv') & pooled.mean_diff.notna()].iterrows():
        L.append(f'| {ENC.get(r.model, r.model)} | {r.prep} | {r.mean_diff:+.4f} | [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | [{r.ci95_lo:+.4f}, {r.ci95_hi:+.4f}] |')
    L += ['', 'Secondary contrasts on the primary arm (count of q by verdict, test F1):', '',
          '| contrast | encoder | PARITY | QUANTUM LOWER | QUANTUM HIGHER | NOT SHOWN | lowest mean difference (q) | highest mean difference (q) |',
          '|---|---|---|---|---|---|---|---|']
    for (cname, model), t in f1[f1.prep == PRIMARY_PREP].groupby(['contrast', 'model'], sort=False):
        if t.mean_diff.isna().all():
            continue
        v = t.verdict
        lo, hi = t.loc[t.mean_diff.idxmin()], t.loc[t.mean_diff.idxmax()]
        L.append(f'| {cname} | {ENC.get(model, model)} | {int(v.str.startswith("PARITY").sum())} | {int((v == "QUANTUM LOWER").sum())} | '
                 f'{int((v == "QUANTUM HIGHER").sum())} | {int((v == "NOT SHOWN").sum())} | {lo.mean_diff:+.3f} ({lo.q_label}) | {hi.mean_diff:+.3f} ({hi.q_label}) |')
    L += ['', '## Result 3 (criterion C3): without the rule', '',
          'Quantum kernel SVM at beta = 1 minus `RBF_cv`, primary arm. "Fails from" is the first q with verdict QUANTUM LOWER and',
          'mean difference below -0.03. Collapse and one-class counts are summed over the 10 seeds.', '',
          '| encoder | C by inner CV: fails from q | C by inner CV: one-class in more than half the seeds at q | C = 1: fails from q | C = 1: collapse in at least half the seeds from q | F1 at full, C by CV / C = 1 / RBF_cv | AUC at full, C by CV / RBF_cv |',
          '|---|---|---|---|---|---|---|']
    c3, s5 = f1[(f1.contrast == 'C3_Qcv_beta1_minus_RBFcv') & (f1.prep == PRIMARY_PREP)], f1[(f1.contrast == 'S5_QC1_beta1_minus_RBFcv') & (f1.prep == PRIMARY_PREP)]
    for m in MODELS:
        a, b = c3[c3.model == m], s5[s5.model == m]
        if not len(a) or a.mean_diff.isna().any():
            continue
        fa = a[(a.verdict == 'QUANTUM LOWER') & (a.mean_diff < -MARGIN)]
        fb = b[(b.verdict == 'QUANTUM LOWER') & (b.mean_diff < -MARGIN)]
        oc = a[a.n_degenerate_quantum > a.n_seeds / 2]
        col = b[b.n_collapse_quantum >= b.n_seeds / 2]
        af, bf = a[a.q_label == 'full'], b[b.q_label == 'full']
        tail = (f'{af.mean_quantum.iloc[0]:.3f} / {bf.mean_quantum.iloc[0]:.3f} / {af.mean_classical.iloc[0]:.3f} | '
                f'{af.mean_auc_quantum.iloc[0]:.3f} / {af.mean_auc_classical.iloc[0]:.3f}') if len(af) and len(bf) else '- | -'
        L.append(f'| {ENC[m]} | {fa.iloc[0].q_label if len(fa) else "none"} | {qlist(oc)} | {fb.iloc[0].q_label if len(fb) else "none"} | '
                 f'{col.iloc[0].q_label if len(col) else "none"} | {tail} |')
    L += ['', 'Note on reading F1 here: a classifier that predicts every test row positive scores F1 near 0.46 at this prevalence with',
          'AUC 0.5, so a concentrated kernel with a tuned C can avoid an F1 of zero without carrying any signal. The AUC',
          'and one-class columns in `paired_tests.csv` show which cells are of that kind.', '']
    fl = tun[tun.rbfcv_edge_flag]
    L += ['## Tuning checks', '',
          f'`RBF_cv` picked a C at the edge of its grid in more than half the seeds in {len(fl)} of {len(tun)} cells'
          + ('' if not len(fl) else ': ' + '; '.join(f'{r.prep} {r.model} q = {r.q_label} (modal C {r.rbfcv_C_mode})' for _, r in fl.iterrows()))
          + ('. For those cells read the `S3_Qsel_minus_RBFwide` rows beside the primary ones.' if len(fl) else '.')
          + ' Details in `tuning_summary.csv`.', '']
    L += ['## Check against v2', '']
    if len(v2c):
        L.append(f'Transductive arm, seeds 0 to 2, {int(v2c.n_cells.sum())} cells shared with `../2026-11_scale_v2/scale_all.csv`: largest absolute difference '
                 + ', '.join(f'{c[13:]} {v2c[c].max():.2e}' for c in v2c.columns if c.startswith('max_abs_diff_'))
                 + '. v2 predates the deterministic PCA, so cells with PCA are not expected to match to the last digit. Per cell group in `v2_check.csv`.')
    else:
        L.append('No shared cells found.')
    L += ['', '## Limits', '',
          '- One dataset and one label (insurance type on MIMIC-CXR embeddings), about 1,900 train and 237 test rows per seed.',
          '- The 10 seeds are different stored subsets sharing about 6 percent of rows pairwise; the paired intervals treat them as approximately independent. No per-row predictions are kept, so there is no patient-clustered interval here.',
          '- Exact simulation: no shot noise and no device noise.',
          '- NOT SHOWN means ten seeds do not settle the cell; it is not evidence of a difference and not evidence of a tie.', '',
          '## Files', '',
          '| file | content |', '|---|---|',
          '| `RUNBOOK.md` | design, arms, criteria and readings, committed before the first production job; dated amendments |',
          '| `run.py`, `run_scale.sbatch` | runner and SLURM array |',
          '| `aggregate.py`, `agg.sbatch` | aggregation by the fixed criteria; writes every file below and this README |',
          '| `scale_all.csv` | one row per arm, encoder, q, seed and beta (per-seed aggregates, nothing per image or patient) |',
          '| `scale_summary.csv` | mean and standard deviation over seeds per arm, encoder, q and beta |',
          '| `threshold.csv` | criterion C1: shares by q and the bracket per encoder and arm |',
          '| `paired_tests.csv` | every contrast, F1 and AUC: paired differences, intervals, p values, Holm, verdict |',
          '| `pooled_tests.csv` | the same contrasts pooled over q (descriptive) |',
          '| `tuning_summary.csv` | selected hyperparameters and grid-edge shares |',
          '| `prep_shift.csv` | train-only minus transductive, paired by seed |',
          '| `v2_check.csv` | difference to the v2 run on shared cells |',
          '| `summary.md` | all tables in one page |',
          '| `REPRODUCE.md`, `environment-qml-medimage.txt`, `checksums.md5` | how to rerun, versions, checksums |', '',
          'Parts and logs are on the cluster only: `/orcd/pool/005/sebasmos/qsc3_scale_v3`.']
    open(os.path.join(out, 'README.md'), 'w').write('\n'.join(L) + '\n')


def fmt(x, nd=3):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.parts, '*.csv')))
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True).copy()
    df['q_label'] = df['q_label'].astype(str)
    df['rbfcv_gamma'] = df['rbfcv_gamma'].astype(str)
    df['_p'] = df['prep'].map({p: i for i, p in enumerate(PREPS)})
    df['_m'] = df['model'].map({m: i for i, m in enumerate(MODELS)})
    df['_q'] = df['q_label'].map({q: i for i, q in enumerate(Q_ORDER)})
    df['_b'] = df['beta_name'].map({b: i for i, b in enumerate(BETAS)})
    df = df.sort_values(['_p', '_m', '_q', 'seed', '_b']).drop(columns=['_p', '_m', '_q', '_b']).reset_index(drop=True)
    assert not df.duplicated(['prep', 'model', 'q_label', 'seed', 'beta_name']).any(), 'duplicate cells'
    # built-in check: the C = 1 column of the sweep is the v1-style fit
    assert np.allclose(df['qsvm_bal_testf1_C1'], df['qsvm_bal_test_f1'], atol=1e-12), 'C sweep at C=1 differs from fit_eval_raw'
    complete = len(df) == EXPECTED_ROWS
    status = 'COMPLETE' if complete else f'INCOMPLETE ({len(df)} of {EXPECTED_ROWS} rows, {len(files)} of 132 parts)'
    df.to_csv(os.path.join(out, 'scale_all.csv'), index=False)

    # ---- per-cell means
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ('seed', 'q')]
    g = df.groupby(['prep', 'model', 'q_label', 'q', 'beta_name'], sort=False)
    summ = g[num].agg(['mean', 'std']).reset_index()
    summ.columns = ['_'.join(c).rstrip('_') for c in summ.columns]
    summ.insert(5, 'n_seeds', g.size().values)
    summ.to_csv(os.path.join(out, 'scale_summary.csv'), index=False)

    # ---- C1 threshold bracket
    b1 = df[df.beta_name == '1']
    thr = []
    for prep in PREPS:
        for model in MODELS:
            s = b1[(b1.prep == prep) & (b1.model == model)]
            if not len(s):
                continue
            mean_share = s.groupby('q_label')['frac_below_1e-3'].mean().reindex(Q_ORDER)
            nq = s.groupby('q_label')['q'].first().reindex(Q_ORDER)

            def bracket(series):
                series = series.dropna()
                above = [q for q in Q_ORDER if q in series.index and series[q] > 0.5]
                if not above:
                    return (series.index[-1] if len(series) else 'none', 'none')
                hi = above[0]
                i = Q_ORDER.index(hi)
                lo = next((q for q in reversed(Q_ORDER[:i]) if q in series.index), 'below grid')
                return (lo, hi)
            lo, hi = bracket(mean_share)
            per_seed = {}
            for seed, ss in s.groupby('seed'):
                k = '%s-%s' % bracket(ss.set_index('q_label')['frac_below_1e-3'].reindex(Q_ORDER))
                per_seed[k] = per_seed.get(k, 0) + 1
            row = {'prep': prep, 'model': model, 'criterion': 'mean over seeds of share(off-diagonal K < 1e-3) > 0.5 at beta = 1',
                   'q_lo_last_share_le_0.5': lo, 'q_hi_first_share_gt_0.5': hi,
                   'n_seeds_min': int(s.groupby('q_label').size().min()),
                   'seeds_per_bracket': '; '.join(f'{k}: {v}' for k, v in sorted(per_seed.items()))}
            for q in Q_ORDER:
                row[f'share_q{q}'] = mean_share.get(q, np.nan)
            row['qubits_full'] = nq.get('full', np.nan)
            thr.append(row)
    thr = pd.DataFrame(thr)
    thr.to_csv(os.path.join(out, 'threshold.csv'), index=False)

    # ---- paired tests
    ps = per_seed_table(df)
    tests = []
    for cname, qa, cb, label in CONTRASTS:
        for metric in ['f1', 'auc']:
            for prep in PREPS:
                for model in MODELS:
                    block = []
                    for q in Q_ORDER:
                        s = ps[(ps.prep == prep) & (ps.model == model) & (ps.q_label == q)]
                        if not len(s):
                            continue
                        d = (s[f'{qa}_{metric}'] - s[f'{cb}_{metric}']).to_numpy()
                        r = {'contrast': cname, 'role': label, 'metric': metric, 'prep': prep, 'model': model,
                             'q_label': q, 'q': int(s.q.iloc[0]),
                             'mean_quantum': float(s[f'{qa}_{metric}'].mean()), 'mean_classical': float(s[f'{cb}_{metric}'].mean()),
                             'n_collapse_quantum': int(s[f'{qa}_collapse'].sum()), 'n_collapse_classical': int(s[f'{cb}_collapse'].sum()),
                             'n_degenerate_quantum': int(s[f'{qa}_degenerate'].sum()), 'n_degenerate_classical': int(s[f'{cb}_degenerate'].sum()),
                             'mean_auc_quantum': float(s[f'{qa}_auc'].mean()), 'mean_auc_classical': float(s[f'{cb}_auc'].mean())}
                        r.update(paired_stats(d))
                        block.append(r)
                    if not block:
                        continue
                    hb_tost = holm([r['p_tost'] for r in block])
                    hb_t = holm([r['p_ttest'] for r in block])
                    for r, a1, a2 in zip(block, hb_tost, hb_t):
                        r['p_tost_holm'], r['p_ttest_holm'] = a1, a2
                        r['ci90_inside_margin_unadjusted'] = bool(r['ci90_lo'] > -MARGIN and r['ci90_hi'] < MARGIN)
                        r['verdict'] = verdict(r)
                        r['margin'] = MARGIN
                        tests.append(r)
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(out, 'paired_tests.csv'), index=False)

    # ---- pooled over q (descriptive)
    pooled = []
    for cname, qa, cb, label in CONTRASTS:
        for metric in ['f1', 'auc']:
            for prep in PREPS:
                for model in MODELS:
                    s = ps[(ps.prep == prep) & (ps.model == model)]
                    if not len(s):
                        continue
                    piv = (s[f'{qa}_{metric}'] - s[f'{cb}_{metric}']).groupby(s.seed).mean()
                    nq = s.groupby('seed').size()
                    piv = piv[nq == len(Q_ORDER)]
                    r = {'contrast': cname, 'role': label, 'metric': metric, 'prep': prep, 'model': model,
                         'n_q_per_seed': len(Q_ORDER)}
                    r.update(paired_stats(piv.to_numpy()))
                    pooled.append(r)
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(out, 'pooled_tests.csv'), index=False)

    # ---- tuning summary (edge hits, modal choices)
    tun = []
    for (prep, model, q), s in ps.groupby(['prep', 'model', 'q_label'], sort=False):
        def mode(x):
            return str(pd.Series(x).astype(str).mode().iloc[0])
        tun.append({'prep': prep, 'model': model, 'q_label': q, 'n_seeds': len(s),
                    'rbfcv_C_mode': mode(s.rbfcv_C), 'rbfcv_gamma_mode': mode(s.rbfcv_gamma),
                    'rbfcv_C_at_edge_share': float(s.rbfcv_C.isin([C_GRID[0], C_GRID[-1]]).mean()),
                    'rbfcv_edge_flag': bool(s.rbfcv_C.isin([C_GRID[0], C_GRID[-1]]).mean() > 0.5),
                    'rbfwide_C_mode': mode(s.rbfwide_C), 'rbfwide_gamma_mult_mode': mode(s.rbfwide_gamma_mult),
                    'rbfwide_C_at_edge_share': float(s.rbfwide_C.isin([C_GRID[0], C_GRID[-1]]).mean()),
                    'rbfwide_gamma_at_edge_share': float(s.rbfwide_gamma_mult.isin([0.01, 10]).mean()),
                    'qcv_rule_C_mode': mode(s.q_cv_rule_C),
                    'qcv_rule_C_at_edge_share': float(s.q_cv_rule_C.isin([C_GRID[0], C_GRID[-1]]).mean()),
                    'qcv_beta1_C_mode': mode(s.q_cv_beta1_C),
                    'qsel_beta_mode': mode(s.q_sel_beta), 'qsel_C_mode': mode(s.q_sel_C),
                    'lincv_C_mode': mode(s.lincv_C)})
    tun = pd.DataFrame(tun)
    tun.to_csv(os.path.join(out, 'tuning_summary.csv'), index=False)

    # ---- preprocessing arm shift (train_only minus transductive, paired by seed)
    shift = []
    cols = [('frac_below_1e-3 at beta=1', None), ('q_cv_rule_f1', 'q_cv_rule_f1'), ('rbfcv_f1', 'rbfcv_f1'),
            ('q_cv_beta1_f1', 'q_cv_beta1_f1')]
    for model in MODELS:
        for q in Q_ORDER:
            r = {'model': model, 'q_label': q}
            for name, col in cols:
                if col is None:
                    t = b1[(b1.model == model) & (b1.q_label == q)].pivot(index='seed', columns='prep', values='frac_below_1e-3')
                else:
                    t = ps[(ps.model == model) & (ps.q_label == q)].pivot(index='seed', columns='prep', values=col)
                if not set(PREPS) <= set(t.columns):
                    continue
                d = (t['train_only'] - t['transductive']).dropna()
                r[f'{name}__train_only_mean'] = float(t['train_only'].mean())
                r[f'{name}__transductive_mean'] = float(t['transductive'].mean())
                r[f'{name}__diff_mean'] = float(d.mean()) if len(d) else np.nan
                r[f'{name}__diff_max_abs'] = float(d.abs().max()) if len(d) else np.nan
            t = df[(df.model == model) & (df.q_label == q) & (df.prep == 'train_only') & (df.beta_name == '1')]
            if len(t):
                r['test_frac_outside_unit_mean'] = float(t['test_frac_outside_unit'].mean())
                r['test_abs_angle_max'] = float(t['test_abs_angle_max'].max())
            shift.append(r)
    shift = pd.DataFrame(shift)
    shift.to_csv(os.path.join(out, 'prep_shift.csv'), index=False)

    # ---- description against v2 (transductive arm, seeds 0-2, shared cells)
    v2p = os.path.join(os.path.dirname(HERE), '2026-11_scale_v2', 'scale_all.csv')
    v2rows = []
    if os.path.exists(v2p):
        v2 = pd.read_csv(v2p)
        v2['q_label'] = v2['q_label'].astype(str)
        v2['model'] = v2['model'].replace({'medsiglip-448-v2': 'medsiglip-448'})
        cur = df[df.prep == 'transductive']
        mcols = ['frac_below_1e-3', 'offdiag_mean', 'qsvm_bal_test_f1', 'qsvm_bal_test_auc', 'rbf_bal_test_f1', 'lin_bal_test_f1']
        j = cur.merge(v2, on=['model', 'q_label', 'seed', 'beta_name'], suffixes=('', '_v2'))
        for (model, q), s in j.groupby(['model', 'q_label'], sort=False):
            r = {'model': model, 'q_label': q, 'n_cells': len(s), 'same_N_train': bool((s.N_train == s.N_train_v2).all())}
            for c in mcols:
                r[f'max_abs_diff_{c}'] = float((s[c] - s[f'{c}_v2']).abs().max())
            v2rows.append(r)
    v2c = pd.DataFrame(v2rows)
    v2c.to_csv(os.path.join(out, 'v2_check.csv'), index=False)

    # ---- summary.md
    L = [f'# Scale v3 summary ({status})', '',
         f'{len(files)} parts, {len(df)} rows (expected {EXPECTED_ROWS}); seeds per cell '
         f'{int(g.size().min())} to {int(g.size().max())}. Criteria as fixed in RUNBOOK.md. '
         f'Primary preprocessing arm: {PRIMARY_PREP}. Means over seeds. Generated by aggregate.py.', '']
    L += ['## C1. Concentration threshold at beta = 1 (share of off-diagonal train Gram entries below 1e-3, mean over seeds)', '',
          '| arm | encoder | ' + ' | '.join(f'q={q}' for q in Q_ORDER) + ' | bracket (q_lo, q_hi] | seeds per bracket |',
          '|---|---|' + '---|' * (len(Q_ORDER) + 2)]
    for _, r in thr.iterrows():
        L.append(f'| {r.prep} | {r.model} | ' + ' | '.join(fmt(r[f'share_q{q}']) for q in Q_ORDER) +
                 f' | ({r["q_lo_last_share_le_0.5"]}, {r["q_hi_first_share_gt_0.5"]}] | {r.seeds_per_bracket} |')
    for cname, title in [('C2_primary_Qcv_rule_minus_RBFcv', 'C2. With the rule: Q_cv at beta = 1/sqrt(q/16) minus tuned RBF (RBF_cv), test F1'),
                         ('C3_Qcv_beta1_minus_RBFcv', 'C3. Without the rule: Q_cv at beta = 1 minus tuned RBF (RBF_cv), test F1')]:
        for prep in PREPS:
            L += ['', f'## {title}; arm {prep}' + (' (PRIMARY)' if prep == PRIMARY_PREP else ' (sensitivity)'), '',
                  '| encoder | q | F1 quantum | F1 RBF_cv | mean diff | 90% interval | 95% interval | TOST p (Holm) | t p (Holm) | AUC quantum | AUC RBF_cv | one-class predictions Q | verdict |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
            t = tests[(tests.contrast == cname) & (tests.metric == 'f1') & (tests.prep == prep)]
            for _, r in t.iterrows():
                if np.isnan(r.mean_diff):
                    continue
                L.append(f'| {r.model} | {r.q_label} | {fmt(r.mean_quantum)} | {fmt(r.mean_classical)} | {r.mean_diff:+.3f} | '
                         f'[{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}] | [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}] | '
                         f'{r.p_tost_holm:.3g} | {r.p_ttest_holm:.3g} | {fmt(r.mean_auc_quantum)} | {fmt(r.mean_auc_classical)} | '
                         f'{r.n_degenerate_quantum}/{r.n_seeds} | {r.verdict} |')
            L.append('')
            for model in MODELS:
                tm = t[t.model == model]
                if not len(tm):
                    continue
                vc = tm.verdict.str.replace(r' \(.*\)', '', regex=True).value_counts()
                L.append(f'- {model}: ' + ', '.join(f'{k} at {v} of {len(tm)} q' for k, v in vc.items()) +
                         '; q by verdict: ' + '; '.join(f'{k}: {", ".join(tm[tm.verdict.str.startswith(k)].q_label)}' for k in vc.index))
                if cname.startswith('C3'):
                    bad = tm[(tm.verdict == 'QUANTUM LOWER') & (tm.mean_diff < -MARGIN)]
                    L.append(f'  - first q with QUANTUM LOWER and mean diff below -{MARGIN}: {bad.iloc[0].q_label if len(bad) else "none"}')
    L += ['', '## Verdict counts for every contrast (test F1)', '',
          '| contrast | role | arm | encoder | PARITY | QUANTUM LOWER | QUANTUM HIGHER | NOT SHOWN | worst mean diff (q) | best mean diff (q) |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for (cname, role, prep, model), t in tests[tests.metric == 'f1'].groupby(['contrast', 'role', 'prep', 'model'], sort=False):
        v = t.verdict
        if t.mean_diff.isna().all():
            continue
        lo, hi = t.loc[t.mean_diff.idxmin()], t.loc[t.mean_diff.idxmax()]
        L.append(f'| {cname} | {role} | {prep} | {model} | {int(v.str.startswith("PARITY").sum())} | {int((v == "QUANTUM LOWER").sum())} | '
                 f'{int((v == "QUANTUM HIGHER").sum())} | {int((v == "NOT SHOWN").sum())} | {lo.mean_diff:+.3f} ({lo.q_label}) | {hi.mean_diff:+.3f} ({hi.q_label}) |')
    L += ['', '## Pooled over q (descriptive): mean over the 11 q inside each seed, then paired interval over seeds, test F1', '',
          '| contrast | arm | encoder | mean diff | 90% interval | 95% interval |', '|---|---|---|---|---|---|']
    for _, r in pooled[(pooled.metric == 'f1') & pooled.mean_diff.notna()].iterrows():
        L.append(f'| {r.contrast} | {r.prep} | {r.model} | {r.mean_diff:+.4f} | [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | [{r.ci95_lo:+.4f}, {r.ci95_hi:+.4f}] |')
    L += ['', '## Mean test F1 per arm and q (primary preprocessing arm)', '',
          '| encoder | q | Q_C1 beta=1 | Q_C1 rule | Q_cv beta=1 | Q_cv rule | Q_sel | RBF_C1 | RBF_cv | RBF_wide | LIN_C1 | LIN_cv |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    pm = ps[ps.prep == PRIMARY_PREP]
    for model in MODELS:
        for q in Q_ORDER:
            s = pm[(pm.model == model) & (pm.q_label == q)]
            if not len(s):
                continue
            L.append(f'| {model} | {q} | ' + ' | '.join(fmt(s[f'{c}_f1'].mean()) for c in
                     ['q_c1_beta1', 'q_c1_rule', 'q_cv_beta1', 'q_cv_rule', 'q_sel', 'rbf_c1', 'rbfcv', 'rbfwide', 'lin_c1', 'lincv']) + ' |')
    L += ['', '## Tuning: cells where RBF_cv picks an edge C in more than half the seeds', '']
    fl = tun[tun.rbfcv_edge_flag]
    L.append('none' if not len(fl) else '; '.join(f'{r.prep} {r.model} q={r.q_label} (share {r.rbfcv_C_at_edge_share:.1f}, modal C {r.rbfcv_C_mode})' for _, r in fl.iterrows()))
    L += ['', f'Flagged cells: {len(fl)} of {len(tun)}. Full table in tuning_summary.csv.', '',
          '## Check against v2 (transductive arm, seeds 0 to 2, shared cells)', '']
    if len(v2c):
        L.append(f'{int(v2c.n_cells.sum())} shared cells in {len(v2c)} (encoder, q) groups; largest absolute difference: ' +
                 ', '.join(f'{c[13:]} {v2c[c].max():.2e}' for c in v2c.columns if c.startswith('max_abs_diff_')) + '. Per group in v2_check.csv.')
    else:
        L.append('no shared cells found')
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    write_readme(out, status, df, thr, tests, pooled, tun, v2c, ps, shift)


if __name__ == '__main__':
    main()
