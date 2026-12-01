#!/usr/bin/env python3
"""Aggregate the unit files of run.py into the tracked tables of this folder (aggregates only).

    python aggregate.py --parts /orcd/pool/005/sebasmos/qfi_issues_work/parts --out results/2026-11_issues_55_56_57_exact

Writes the CSV files, summary.md (every table and the outcome lines by the rules of RUNBOOK.md) and, when
README.template.md exists in --out, README.md (the template with its @@NAME@@ tokens replaced by the tables).
Paired statistics: qml_exact.stats.paired_summary (wins, bootstrap interval, exact sign-flip p over seeds);
Holm over the 8 cells (2 encoders x 4 q) of a contrast, on the two-sided sign-flip p.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CLONE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CLONE)
from qml_exact import stats as qst  # noqa: E402

MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 11, 16]
MARGIN = 0.02
ALPHA = 0.05
NEAR0 = 0.1
METRICS = ['f1', 'auc', 'acc']
ITERS = qst.BOOTSTRAP_ITERS                 # 10,000; --iters lowers it for the smoke test only
V2 = os.path.join(CLONE, 'results', '2026-11_rerun_v2', 'all_results.csv')


# ----------------------------------------------------------------------------- helpers
def load_parts(parts, issue):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(parts, 'i%d' % issue, '*.json')))]


def holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def classify(mean, p_holm, lo, hi):
    if p_holm < ALPHA:
        return 'ahead' if mean > 0 else 'behind'
    if lo >= -MARGIN and hi <= MARGIN:
        return 'tie'
    return 'not separated'


def summarize(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = qst.paired_summary(a, b, n_iters=ITERS)
    return dict(n=len(a), mean_a=float(a.mean()), mean_b=float(b.mean()), **r)


def contrast_rows(W, contrasts, issue, variant, metric):
    """W: index (model, q, seed), columns = method labels. contrasts: (name, fa, fb) with fa, fb: frame -> series."""
    out = []
    for name, fa, fb in contrasts:
        cells = []
        for model in MODELS:
            if model not in W.index.get_level_values('model'):
                continue
            Wm = W.xs(model, level='model')
            try:
                d = pd.DataFrame({'a': fa(Wm), 'b': fb(Wm)}).dropna()
            except KeyError:
                continue
            if d.empty:
                continue
            for q in QS:
                if q not in d.index.get_level_values('q'):
                    continue
                dq = d.xs(q, level='q')
                cells.append(dict(issue=issue, variant=variant, metric=metric, contrast=name, model=model,
                                  cell='q%d' % q, **summarize(dq['a'].values, dq['b'].values)))
            cnt = d.groupby(level='seed').size()
            full = cnt[cnt == cnt.max()].index
            dm = d[d.index.get_level_values('seed').isin(full)].groupby(level='seed').mean()
            cells.append(dict(issue=issue, variant=variant, metric=metric, contrast=name, model=model,
                              cell='all q', **summarize(dm['a'].values, dm['b'].values)))
        if not cells:
            continue
        df = pd.DataFrame(cells)
        df['p_holm'] = np.nan
        for mask in (df.cell != 'all q', df.cell == 'all q'):
            df.loc[mask, 'p_holm'] = holm(df.loc[mask, 'p_signflip_two_sided'].values)
        df['verdict'] = [classify(r.delta_mean, r.p_holm, r.ci_low_95, r.ci_high_95) for r in df.itertuples()]
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def col(name):
    return lambda w: w[name]


def md(df, fmt=None, default='%.4f'):
    fmt = fmt or {}
    cols = list(df.columns)

    def one(c, v):
        if isinstance(v, (bool, np.bool_)):
            return str(bool(v))
        if isinstance(v, (float, np.floating)):
            return '' if np.isnan(v) else (fmt.get(c, default) % v)
        return str(v)

    text = {c: [one(c, v) for v in df[c].tolist()] for c in cols}
    lines = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '---|' * len(cols)]
    for i in range(len(df)):
        lines.append('| ' + ' | '.join(text[c][i] for c in cols) + ' |')
    return '\n'.join(lines)


def paired_md(C, metric='f1', contrasts=None):
    C = C[C.metric == metric]
    if contrasts is not None:
        C = C[C.contrast.isin(contrasts)]
    lines = ['| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |', '|---|---|---|---|---|---|---|---|']
    for (variant, contrast, model), g in C.groupby(['variant', 'contrast', 'model'], sort=False):
        cell = {r.cell: '%+.4f [%+.4f, %+.4f] %s' % (r.delta_mean, r.ci_low_95, r.ci_high_95, r.verdict) for r in g.itertuples()}
        lines.append('| %s | %s | %s | %s |' % (contrast, variant, model, ' | '.join(cell.get(k, '') for k in ['q4', 'q8', 'q11', 'q16', 'all q'])))
    return '\n'.join(lines)


def flagged_md(C, contrasts=None, metrics=('f1', 'auc', 'acc')):
    """Every row (cells and pooled rows) with the verdict ahead or behind, for the given contrasts and metrics."""
    s = C[C.verdict.isin(['ahead', 'behind']) & C.metric.isin(metrics)]
    if contrasts is not None:
        s = s[s.contrast.isin(contrasts)]
    if s.empty:
        return 'None.'
    lines = ['| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in s.itertuples():
        lines.append('| %s | %s | %s | %s | %s | %+.4f | [%+.4f, %+.4f] | %d / %d | %.4f | %s |' % (
            r.variant, r.metric, r.contrast, r.model, r.cell, r.delta_mean, r.ci_low_95, r.ci_high_95, r.wins, r.losses, r.p_holm, r.verdict))
    return '\n'.join(lines)


def count(C, contrast, variant, verdict, metric='f1'):
    s = C[(C.contrast == contrast) & (C.variant == variant) & (C.metric == metric) & (C.cell != 'all q')]
    return int((s.verdict == verdict).sum()), len(s)


def rng(C, contrast, variant, metric='f1'):
    s = C[(C.contrast == contrast) & (C.variant == variant) & (C.metric == metric) & (C.cell != 'all q')]
    return (float(s.delta_mean.min()), float(s.delta_mean.max())) if len(s) else (np.nan, np.nan)


def cells_of(C, contrast, variant, verdict, metric='f1'):
    s = C[(C.contrast == contrast) & (C.variant == variant) & (C.metric == metric) & (C.cell != 'all q') & (C.verdict == verdict)]
    return set(zip(s.model, s.cell))


def line(C, contrast, variant, label, metric='f1'):
    a, n = count(C, contrast, variant, 'ahead', metric)
    b, _ = count(C, contrast, variant, 'behind', metric)
    t, _ = count(C, contrast, variant, 'tie', metric)
    lo, hi = rng(C, contrast, variant, metric)
    s = '%s: ahead in %d, behind in %d, tie in %d, not separated in %d of %d cells; cell means %+.4f to %+.4f %s' % (
        label, a, b, t, n - a - b - t, n, lo, hi, {'f1': 'F1', 'auc': 'AUC', 'acc': 'accuracy'}[metric])
    for word in ('ahead', 'behind'):
        cs = sorted(cells_of(C, contrast, variant, word, metric))
        if cs:
            s += ' (%s: %s)' % (word, ', '.join('%s %s' % c for c in cs))
    return s


# ----------------------------------------------------------------------------- issue 55
def agg55(parts, out, T):
    P = load_parts(parts, 55)
    if not P:
        return None
    runs = pd.DataFrame([r for p in P for r in p['rows']])
    wts = pd.DataFrame([w for p in P for w in p['weights']]).sort_values(['model', 'beta', 'q', 'seed'], ascending=[True, False, True, True])
    runs.to_csv(os.path.join(out, 'i55_runs.csv'), index=False)
    wts.to_csv(os.path.join(out, 'i55_weights_per_seed.csv'), index=False)
    g = wts.groupby(['model', 'beta', 'q'], sort=False)
    wt = g.agg(n=('a', 'size'), a_mean=('a', 'mean'), a_sd=('a', 'std'), b_mean=('b', 'mean'), c_mean=('c', 'mean'),
               n_a_zero=('a', lambda s: int((s == 0).sum())), n_a_ge_half=('a', lambda s: int((s >= 0.5).sum())),
               share_q=('share_q', 'mean'), share_rbf=('share_rbf', 'mean'), share_lin=('share_lin', 'mean'),
               a_min_flat=('a_min_within', 'mean'), a_max_flat=('a_max_within', 'mean'),
               cv_best3=('cv_best3', 'mean'), cv_best2=('cv_best2', 'mean'), cv_q=('cv_q', 'mean'),
               cv_rbf=('cv_rbf', 'mean'), cv_lin=('cv_lin', 'mean')).reset_index()
    wt['cv_gain_of_q'] = wt.cv_best3 - wt.cv_best2
    wt.to_csv(os.path.join(out, 'i55_weights_table.csv'), index=False)
    per = []
    for (model, beta, q), s in g:
        r = {'encoder': model, 'beta': beta, 'q': q}
        for x in s.itertuples():
            r['s%d' % x.seed] = '%d/%d/%d' % (round(x.a * 10), round(x.b * 10), round(x.c * 10))
        per.append(r)
    per = pd.DataFrame(per).fillna('')
    geo = g.agg(g_rbf_to_q=('g_rbf_to_q', 'mean'), g_lin_to_q=('g_lin_to_q', 'mean'), g_rbf_to_mkl3=('g_rbf_to_mkl3', 'mean'),
                s_q=('s_q', 'mean'), s_rbf=('s_rbf', 'mean'), s_lin=('s_lin', 'mean'), s_mkl3=('s_mkl3', 'mean'),
                s_mkl2=('s_mkl2', 'mean'), q_offdiag_mean=('q_offdiag_mean', 'mean'), q_eff_rank=('q_eff_rank', 'mean')).reset_index()
    order = ['q', 'rbf', 'lin', 'mkl2', 'mkl3', 'svm_linear_bal', 'svm_rbf_cv']
    means = []
    for metric in METRICS:
        m = runs.pivot_table(index=['model', 'beta', 'q'], columns='method', values=metric, aggfunc='mean', sort=False)[order].rename(columns={'q': 'quantum'}).reset_index()
        m.insert(0, 'metric', metric)
        means.append(m)
    means = pd.concat(means, ignore_index=True).sort_values(['metric', 'model', 'beta', 'q'], ascending=[True, True, False, True])
    means = means.merge(geo, on=['model', 'beta', 'q'])
    means.to_csv(os.path.join(out, 'i55_means.csv'), index=False)
    contrasts = [('mkl3 minus mkl2 (classical only)', col('mkl3'), col('mkl2')), ('mkl3 minus rbf', col('mkl3'), col('rbf')),
                 ('mkl3 minus q', col('mkl3'), col('q')), ('mkl3 minus lin', col('mkl3'), col('lin')),
                 ('mkl3 minus svm_rbf_cv (bar)', col('mkl3'), col('svm_rbf_cv')),
                 ('mkl3 minus svm_linear_bal (bar)', col('mkl3'), col('svm_linear_bal')),
                 ('q minus rbf', col('q'), col('rbf')), ('mkl2 minus rbf', col('mkl2'), col('rbf')),
                 # added after the first results were seen (amendment 3): what the single quantum kernel and the classical-only combination do against the bar
                 ('q minus svm_rbf_cv (bar) (post hoc)', col('q'), col('svm_rbf_cv')),
                 ('q minus svm_linear_bal (bar) (post hoc)', col('q'), col('svm_linear_bal')),
                 ('mkl2 minus svm_rbf_cv (bar) (post hoc)', col('mkl2'), col('svm_rbf_cv')),
                 ('mkl2 minus lin (post hoc)', col('mkl2'), col('lin'))]
    C = []
    for beta in (1.0, 0.25):
        for metric in METRICS:
            W = runs[runs.beta == beta].pivot(index=['model', 'q', 'seed'], columns='method', values=metric)
            C.append(contrast_rows(W, contrasts, 55, 'beta %g' % beta, metric))
    C = pd.concat(C, ignore_index=True)
    C.to_csv(os.path.join(out, 'i55_contrasts.csv'), index=False)
    outl = []
    for beta in (1.0, 0.25):
        v = 'beta %g' % beta
        w = wt[wt.beta == beta]
        ws = wts[wts.beta == beta]
        near0 = bool((w.a_mean <= NEAR0).all())
        a3, n = count(C, 'mkl3 minus mkl2 (classical only)', v, 'ahead')
        oc = ('O3, the quantum kernel adds information in %d of %d cells' % (a3, n) if a3 >= 1 else
              'O1, learned weight near 0: closed for this circuit' if near0 else
              'O2, non-zero weight without a gain: the quantum kernel is used as a substitute, not as extra information')
        outl.append('- **%s: outcome %s.** Learned weight on K_Q: mean %.2f over %d runs (cell means %.2f to %.2f; exactly 0 in %d runs, '
                    '0.5 or more in %d); weights within %.3f CV-F1 of the best span a quantum weight of %.2f to %.2f on average. '
                    % (v, oc, ws.a.mean(), len(ws), w.a_mean.min(), w.a_mean.max(), int((ws.a == 0).sum()), int((ws.a >= 0.5).sum()),
                       0.005, ws.a_min_within.mean(), ws.a_max_within.mean())
                    + line(C, 'mkl3 minus mkl2 (classical only)', v, 'Combined kernel minus the classical-only combination') + '. '
                    + line(C, 'mkl3 minus rbf', v, 'Combined kernel minus the balanced RBF') + '. '
                    + line(C, 'mkl3 minus svm_rbf_cv (bar)', v, 'Combined kernel minus the CV-tuned RBF') + '. '
                    + line(C, 'mkl3 minus q', v, 'Combined kernel minus the quantum kernel alone') + '. '
                    + line(C, 'mkl3 minus lin', v, 'Combined kernel minus the linear kernel alone') + '. Same rule on AUC: '
                    + line(C, 'mkl3 minus mkl2 (classical only)', v, 'combined minus classical-only', 'auc') + '; '
                    + line(C, 'mkl3 minus rbf', v, 'combined minus balanced RBF', 'auc') + '.')
    f1 = means[means.metric == 'f1'].drop(columns=['metric', 'g_lin_to_q', 's_mkl2', 'q_offdiag_mean', 'q_eff_rank']).rename(columns={'model': 'encoder'})
    T['T55_WEIGHTS'] = md(wt.rename(columns={'model': 'encoder'})[['encoder', 'beta', 'q', 'n', 'a_mean', 'a_sd', 'b_mean', 'c_mean', 'n_a_zero',
                          'n_a_ge_half', 'share_q', 'share_rbf', 'share_lin', 'a_min_flat', 'a_max_flat', 'cv_gain_of_q']],
                          fmt={'beta': '%g', 'a_mean': '%.2f', 'a_sd': '%.2f', 'b_mean': '%.2f', 'c_mean': '%.2f', 'share_q': '%.2f',
                               'share_rbf': '%.2f', 'share_lin': '%.2f', 'a_min_flat': '%.2f', 'a_max_flat': '%.2f'})
    T['T55_PERSEED'] = md(per, fmt={'beta': '%g'})
    T['T55_F1'] = md(f1, fmt={'beta': '%g', 'g_rbf_to_q': '%.3f', 'g_rbf_to_mkl3': '%.3f', 's_q': '%.1f', 's_rbf': '%.1f', 's_lin': '%.1f', 's_mkl3': '%.1f'})
    T['T55_PAIRED'] = paired_md(C, 'f1')
    T['T55_FLAGGED'] = flagged_md(C)
    T['OUT55'] = '\n'.join(outl)
    return runs


# ----------------------------------------------------------------------------- issue 56
def agg56(parts, out, T):
    P = load_parts(parts, 56)
    if not P:
        return None
    runs = pd.DataFrame([r for p in P for r in p['rows']])
    leak = pd.DataFrame([r for p in P for r in p['leak']])
    runs.to_csv(os.path.join(out, 'i56_runs.csv'), index=False)
    projs = ['pca', 'pls', 'lda', 'pls_perm']
    geo_cols = ['g_rbf_to_q', 'g_lin_to_q', 'g_q_to_rbf', 's_q', 's_rbf', 's_lin', 'kta_q', 'kta_rbf', 'kta_lin', 'q_offdiag_mean', 'q_eff_rank']
    rows = []
    for (model, q, proj), s in runs.groupby(['model', 'q', 'projection'], sort=False):
        r = {'model': model, 'q': q, 'projection': proj, 'n': int(s[s.method == 'q'].shape[0])}
        for metric in METRICS:
            for m in ['q', 'rbf', 'lin', 'rbf_cvn', 'svm_linear_bal', 'svm_rbf_cv']:
                x = s[s.method == m][metric]
                r['%s_%s' % (metric, m)] = float(x.mean()) if len(x) else np.nan
        for m in ['q', 'rbf', 'lin']:
            x = s[s.method == m]
            r['train_f1_%s' % m] = float(x.train_f1.mean())
            r['train_minus_test_f1_%s' % m] = float((x.train_f1 - x.f1).mean())
        for c in geo_cols:
            r[c] = float(s[s.method == 'q'][c].mean())
        rows.append(r)
    means = pd.DataFrame(rows)
    means['projection'] = pd.Categorical(means.projection, projs, ordered=True)
    means = means.sort_values(['model', 'q', 'projection']).reset_index(drop=True)
    means.to_csv(os.path.join(out, 'i56_means.csv'), index=False)
    lk = leak.groupby('projection', sort=False).agg(
        units=('seed', 'size'), fit_rows_equal_train=('fit_rows_equal_train', 'sum'),
        max_train_projection_diff=('train_projection_maxdiff_other_block', 'max')).reset_index()
    if 'pca_vs_split_and_prepare_maxdiff' in leak:
        lk['pca_arm_maxdiff_vs_control'] = lk.projection.map(leak.groupby('projection').pca_vs_split_and_prepare_maxdiff.max())
    opt = runs[runs.method.isin(['q', 'rbf', 'lin'])].assign(gap=lambda d: d.train_f1 - d.f1).pivot_table(
        index='projection', columns='method', values='gap', aggfunc='mean')
    for m in ['q', 'rbf', 'lin']:
        lk['train_minus_test_f1_' + m] = lk.projection.map(opt[m])
    lk.to_csv(os.path.join(out, 'i56_leakcheck.csv'), index=False)
    runs['label'] = runs.method + '@' + runs.projection
    C = []
    for metric in METRICS:
        W = runs.pivot(index=['model', 'q', 'seed'], columns='label', values=metric)
        for p in projs:
            cs = [('q minus rbf, same features', col('q@' + p), col('rbf@' + p)),
                  ('q minus lin, same features', col('q@' + p), col('lin@' + p)),
                  ('q minus nested CV-tuned rbf, same features', col('q@' + p), col('rbf_cvn@' + p)),
                  ('q minus svm_rbf_cv on PCA (bar)', col('q@' + p), col('svm_rbf_cv@pca')),
                  ('q minus svm_linear_bal on PCA (bar)', col('q@' + p), col('svm_linear_bal@pca')),
                  ('nested CV-tuned rbf minus svm_rbf_cv on PCA (bar)', col('rbf_cvn@' + p), col('svm_rbf_cv@pca'))]
            if p != 'pca':
                cs += [('q: projection minus PCA', col('q@' + p), col('q@pca')),
                       ('rbf: projection minus PCA', col('rbf@' + p), col('rbf@pca')),
                       ('lin: projection minus PCA', col('lin@' + p), col('lin@pca')),
                       ('change of q minus change of rbf', lambda w, p=p: w['q@' + p] - w['q@pca'], lambda w, p=p: w['rbf@' + p] - w['rbf@pca']),
                       ('change of q minus change of lin', lambda w, p=p: w['q@' + p] - w['q@pca'], lambda w, p=p: w['lin@' + p] - w['lin@pca'])]
            C.append(contrast_rows(W, cs, 56, p, metric))
    C = pd.concat(C, ignore_index=True)
    C.to_csv(os.path.join(out, 'i56_contrasts.csv'), index=False)
    outl = []
    for p in ['pls', 'lda', 'pls_perm', 'pca']:
        ahead_r = cells_of(C, 'q minus rbf, same features', p, 'ahead')
        ahead_c = cells_of(C, 'q minus nested CV-tuned rbf, same features', p, 'ahead')
        both = ahead_r & ahead_c
        if p in ('pls', 'lda'):
            oc = ('O1, the quantum kernel is not ahead of the RBF on the same projected features in any cell' if not ahead_r else
                  'O3, ahead of the balanced RBF and of the nested CV-tuned RBF on the same features in %d cell(s): %s' % (
                      len(both), ', '.join('%s %s' % c for c in sorted(both))) if both else
                  'O2, ahead of the default-bandwidth RBF in %d cell(s) but in none of them ahead of the nested CV-tuned RBF on the same features' % len(ahead_r))
            head = '- **%s: outcome %s.** ' % (p, oc)
        else:
            head = '- %s (%s): ' % (p, 'null arm, projection fitted on permuted training labels' if p == 'pls_perm' else 'control, the preprocessing of the issues')
        s = head + line(C, 'q minus rbf, same features', p, 'Quantum minus balanced RBF on the same features') + '. ' \
            + line(C, 'q minus nested CV-tuned rbf, same features', p, 'Quantum minus nested CV-tuned RBF on the same features') + '. ' \
            + line(C, 'q minus lin, same features', p, 'Quantum minus linear on the same features') + '. ' \
            + line(C, 'q minus svm_rbf_cv on PCA (bar)', p, 'Quantum minus the CV-tuned RBF on PCA features (bar)') + '. ' \
            + line(C, 'q minus svm_linear_bal on PCA (bar)', p, 'Quantum minus the balanced linear SVM on PCA features (bar)') + '. Same rule on AUC: ' \
            + line(C, 'q minus rbf, same features', p, 'quantum minus balanced RBF on the same features', 'auc') + '; ' \
            + line(C, 'q minus nested CV-tuned rbf, same features', p, 'quantum minus nested CV-tuned RBF', 'auc') + '.'
        if p != 'pca':
            s += ' ' + line(C, 'q: projection minus PCA', p, 'Quantum kernel, %s minus PCA' % p) + '. ' \
                + line(C, 'rbf: projection minus PCA', p, 'RBF, %s minus PCA' % p) + '. ' \
                + line(C, 'lin: projection minus PCA', p, 'Linear, %s minus PCA' % p) + '. ' \
                + line(C, 'change of q minus change of rbf', p, 'Change of the quantum kernel minus change of the RBF') + '.'
        outl.append(s)
    for model in MODELS:
        m = means[means.model == model]
        if m.empty:
            continue
        T['T56_F1_' + ('MEDSIGLIP' if model.startswith('med') else 'RADDINO')] = md(
            m[['q', 'projection', 'f1_q', 'f1_rbf', 'f1_lin', 'f1_rbf_cvn', 'f1_svm_linear_bal', 'f1_svm_rbf_cv', 'auc_q', 'auc_rbf', 'auc_lin',
               'g_rbf_to_q', 'g_lin_to_q', 's_q', 's_rbf', 's_lin', 'kta_q', 'kta_rbf', 'train_minus_test_f1_q', 'train_minus_test_f1_rbf']],
            fmt={'g_rbf_to_q': '%.3f', 'g_lin_to_q': '%.3f', 's_q': '%.1f', 's_rbf': '%.1f', 's_lin': '%.1f', 'train_minus_test_f1_q': '%.3f',
                 'train_minus_test_f1_rbf': '%.3f'})
    main = ['q minus rbf, same features', 'q minus nested CV-tuned rbf, same features', 'q minus lin, same features',
            'q: projection minus PCA', 'rbf: projection minus PCA', 'lin: projection minus PCA', 'change of q minus change of rbf',
            'q minus svm_rbf_cv on PCA (bar)', 'q minus svm_linear_bal on PCA (bar)']
    T['T56_PAIRED'] = paired_md(C, 'f1', main)
    T['T56_FLAGGED'] = flagged_md(C, main[:3] + ['change of q minus change of rbf', 'change of q minus change of lin'])
    T['T56_LEAK'] = md(lk, fmt={'max_train_projection_diff': '%.1e', 'pca_arm_maxdiff_vs_control': '%.1e', 'train_minus_test_f1_q': '%.3f',
                                'train_minus_test_f1_rbf': '%.3f', 'train_minus_test_f1_lin': '%.3f'})
    T['OUT56'] = '\n'.join(outl)
    return runs


# ----------------------------------------------------------------------------- issue 57
def agg57(parts, out, T):
    P = load_parts(parts, 57)
    if not P:
        return None, None
    runs = pd.DataFrame([r for p in P for r in p['rows']])
    prof = pd.DataFrame([r for p in P for r in p['profiles']])
    meta = pd.DataFrame([p['meta'] for p in P])
    runs.to_csv(os.path.join(out, 'i57_runs.csv'), index=False)
    ps = prof.copy()
    ps['beta'] = ps.beta.map(lambda b: ' '.join('%g' % x for x in b))
    ps['changes'] = ps.changes.map(lambda c: ' '.join(str(x) for x in c))
    ps.sort_values(['family', 'rule', 'model', 'q', 'seed']).to_csv(os.path.join(out, 'i57_beta_per_seed.csv'), index=False)
    rows, tab = [], []
    for (fam, rule, model, q), s in prof.groupby(['family', 'rule', 'model', 'q'], sort=True):
        B = np.array(s.beta.tolist())
        for i in range(B.shape[1]):
            r = {'family': fam, 'rule': rule, 'model': model, 'q': q, 'feature': i + 1, 'n': len(B), 'mean_value': float(B[:, i].mean()),
                 'share_off': float((B[:, i] == 0).mean())}
            for v in [0.0, 0.25, 0.5, 1.0, 2.0]:
                r['n_at_%g' % v] = int((B[:, i] == v).sum())
            rows.append(r)
        gc = s.global_value.value_counts()
        tab.append({'kernel': 'quantum' if fam == 'q' else 'RBF control', 'rule': rule, 'encoder': model, 'q': q, 'n': len(B),
                    'mean value per feature (1 to q)': ' '.join('%.2f' % x for x in B.mean(axis=0)),
                    'share of seeds switched off per feature': ' '.join('%.1f' % x for x in (B == 0).mean(axis=0)),
                    'mean number switched off': float((B == 0).sum(axis=1).mean()),
                    'global value chosen (value:seeds)': ' '.join('%g:%d' % (v, gc.get(v, 0)) for v in [0.25, 0.5, 1.0, 2.0]),
                    'criterion start': float(s.crit_start.mean()), 'criterion final': float(s.crit_final.mean()),
                    'criterion global': float(s.crit_global.mean()), 'evaluations': float(s.n_eval.mean())})
    pd.DataFrame(rows).to_csv(os.path.join(out, 'i57_beta_profiles.csv'), index=False)
    tab = pd.DataFrame(tab)
    order = ['q_b1', 'q_b0.5', 'q_g_cv', 'q_ard_cv', 'q_g_kta', 'q_ard_kta', 'rbf', 'rbf_g_cv', 'rbf_ard_cv', 'rbf_g_kta', 'rbf_ard_kta',
             'lin', 'svm_linear_bal', 'svm_rbf_cv']
    means = []
    for metric in METRICS:
        m = runs.pivot_table(index=['model', 'q'], columns='method', values=metric, aggfunc='mean')[order].reset_index()
        m.insert(0, 'metric', metric)
        means.append(m)
    means = pd.concat(means, ignore_index=True)
    means.to_csv(os.path.join(out, 'i57_means.csv'), index=False)
    geo = runs[runs.method.isin(order[:11])].groupby(['model', 'q', 'method'], sort=False).agg(
        n=('f1', 'size'), f1=('f1', 'mean'), g_rbf_to_q=('g_rbf_to_q', 'mean'), s_q=('s_q', 'mean'), s_rbf=('s_rbf', 'mean'),
        kta=('kta', 'mean'), offdiag_mean=('offdiag_mean', 'mean'), eff_rank=('eff_rank', 'mean')).reset_index()
    geo['method'] = pd.Categorical(geo.method, order[:11], ordered=True)
    geo = geo.sort_values(['model', 'q', 'method']).reset_index(drop=True)
    geo.to_csv(os.path.join(out, 'i57_geometry.csv'), index=False)
    C = []
    for metric in METRICS:
        W = runs.pivot(index=['model', 'q', 'seed'], columns='method', values=metric)
        for rule in ('cv', 'kta'):
            a = 'q_ard_' + rule
            cs = [('q per-feature minus balanced rbf', col(a), col('rbf')),
                  ('q per-feature minus q global, same rule', col(a), col('q_g_' + rule)),
                  ('q per-feature minus q beta 1', col(a), col('q_b1')),
                  ('q per-feature minus rbf per-feature, same rule', col(a), col('rbf_ard_' + rule)),
                  ('rbf per-feature minus balanced rbf', col('rbf_ard_' + rule), col('rbf')),
                  ('q per-feature minus svm_rbf_cv (bar)', col(a), col('svm_rbf_cv')),
                  ('q per-feature minus svm_linear_bal (bar)', col(a), col('svm_linear_bal')),
                  ('q global minus balanced rbf', col('q_g_' + rule), col('rbf')),
                  # added after the first results were seen (amendment 3): the RBF with one scale chosen by the same rule, and the bar
                  ('q per-feature minus rbf global, same rule (post hoc)', col(a), col('rbf_g_' + rule)),
                  ('q global minus rbf global, same rule (post hoc)', col('q_g_' + rule), col('rbf_g_' + rule)),
                  ('q global minus svm_rbf_cv (bar) (post hoc)', col('q_g_' + rule), col('svm_rbf_cv'))]
            C.append(contrast_rows(W, cs, 57, 'rule ' + rule, metric))
        C.append(contrast_rows(W, [('q beta 1 minus balanced rbf', col('q_b1'), col('rbf'))], 57, 'no rule', metric))
    C = pd.concat(C, ignore_index=True)
    C.to_csv(os.path.join(out, 'i57_contrasts.csv'), index=False)
    outl = []
    for rule, name in (('cv', 'cross-validated F1'), ('kta', 'kernel-target alignment')):
        v = 'rule ' + rule
        ahead_r = cells_of(C, 'q per-feature minus balanced rbf', v, 'ahead')
        both = ahead_r & cells_of(C, 'q per-feature minus rbf per-feature, same rule', v, 'ahead')
        oc = ('O1, no lift above the balanced RBF in any cell' if not ahead_r else
              'O3, a lift specific to the quantum kernel in %d cell(s): %s' % (len(both), ', '.join('%s %s' % c for c in sorted(both))) if both else
              'O2, ahead of the balanced RBF in %d cell(s) but in none of them ahead of the RBF with per-feature bandwidths by the same rule' % len(ahead_r))
        s = prof[(prof.family == 'q') & (prof.rule == rule)]
        nq = np.array([len(b) for b in s.beta])
        outl.append('- **%s (%s): outcome %s.** Features switched off: %.2f of q on average (share %.3f of all features over %d searches). '
                    % (v, name, oc, s.n_off.mean(), s.n_off.sum() / nq.sum(), len(s))
                    + line(C, 'q per-feature minus balanced rbf', v, 'Per-feature quantum minus balanced RBF') + '. '
                    + line(C, 'q per-feature minus q global, same rule', v, 'Per-feature minus global bandwidth, same rule') + '. '
                    + line(C, 'q per-feature minus q beta 1', v, 'Per-feature minus the kernel of the paper (beta 1)') + '. '
                    + line(C, 'q per-feature minus rbf per-feature, same rule', v, 'Per-feature quantum minus per-feature RBF, same rule') + '. '
                    + line(C, 'rbf per-feature minus balanced rbf', v, 'Per-feature RBF minus balanced RBF') + '. '
                    + line(C, 'q per-feature minus svm_rbf_cv (bar)', v, 'Per-feature quantum minus the CV-tuned RBF (bar)') + '. '
                    + line(C, 'q per-feature minus svm_linear_bal (bar)', v, 'Per-feature quantum minus the balanced linear SVM (bar)') + '. Same rule on AUC: '
                    + line(C, 'q per-feature minus balanced rbf', v, 'per-feature quantum minus balanced RBF', 'auc') + '; '
                    + line(C, 'q per-feature minus rbf per-feature, same rule', v, 'per-feature quantum minus per-feature RBF', 'auc') + '.')
    T['T57_PROFILE'] = md(tab[tab.kernel == 'quantum'].drop(columns=['kernel']), fmt={'mean number switched off': '%.2f', 'evaluations': '%.0f'})
    T['T57_PROFILE_RBF'] = md(tab[tab.kernel != 'quantum'].drop(columns=['kernel']), fmt={'mean number switched off': '%.2f', 'evaluations': '%.0f'})
    T['T57_F1'] = md(means[means.metric == 'f1'].drop(columns=['metric']).rename(columns={'model': 'encoder'}))
    T['T57_AUC'] = md(means[means.metric == 'auc'].drop(columns=['metric']).rename(columns={'model': 'encoder'}))
    T['T57_GEO'] = md(geo[geo.method.astype(str).str.startswith('q_')].drop(columns=['s_rbf']).rename(columns={'model': 'encoder'}),
                      fmt={'g_rbf_to_q': '%.3f', 's_q': '%.1f', 'eff_rank': '%.1f'})
    T['T57_PAIRED'] = paired_md(C, 'f1')
    T['T57_FLAGGED'] = flagged_md(C)
    T['OUT57'] = '\n'.join(outl)
    return runs, meta


# ----------------------------------------------------------------------------- validity
def validity(r55, r56, r57, meta57, out, T, expected):
    rows = []
    for issue, r, keys in ((55, r55, ['model', 'seed', 'q']), (56, r56, ['model', 'seed', 'q']), (57, r57, ['model', 'seed', 'q'])):
        if r is None:
            rows.append({'check': 'units present, issue %d' % issue, 'value': 0, 'expected': expected, 'passed': False})
            continue
        n = len(r[keys].drop_duplicates())
        fin = bool(np.isfinite(r[['f1', 'acc', 'auc']].to_numpy(float)).all())
        rows.append({'check': 'units present, issue %d' % issue, 'value': n, 'expected': expected, 'passed': n == expected})
        rows.append({'check': 'all metrics finite, issue %d' % issue, 'value': int(fin), 'expected': 1, 'passed': fin})
        rows.append({'check': 'runs with no positive prediction or F1 = 0, issue %d' % issue, 'value': int(r.collapse.sum()), 'expected': '', 'passed': ''})
    if os.path.exists(V2):
        v2 = pd.read_csv(V2)
        v2['model'] = v2.model.replace({'medsiglip-v2': 'medsiglip-448-v2'})
        v2 = v2[v2.model.isin(MODELS) & v2.q.isin(QS)].pivot_table(index=['model', 'q', 'seed'], columns='classifier', values='test_f1')
        pairs = []
        if r55 is not None:
            b1, b025 = r55[r55.beta == 1.0], r55[r55.beta == 0.25]
            pairs += [('i55 q beta 1 vs rerun_v2 qsvm_bal', b1[b1.method == 'q'], 'qsvm_bal'),
                      ('i55 q beta 0.25 vs rerun_v2 qsvm_bal_b0.25', b025[b025.method == 'q'], 'qsvm_bal_b0.25'),
                      ('i55 rbf vs rerun_v2 svm_rbf_bal', b1[b1.method == 'rbf'], 'svm_rbf_bal'),
                      ('i55 lin (precomputed) vs rerun_v2 svm_linear_bal', b1[b1.method == 'lin'], 'svm_linear_bal'),
                      ('i55 svm_linear_bal vs rerun_v2 svm_linear_bal', b1[b1.method == 'svm_linear_bal'], 'svm_linear_bal'),
                      ('i55 svm_rbf_cv vs rerun_v2 svm_rbf_cv', b1[b1.method == 'svm_rbf_cv'], 'svm_rbf_cv')]
        if r56 is not None:
            pc = r56[r56.projection == 'pca']
            pairs += [('i56 pca q vs rerun_v2 qsvm_bal', pc[pc.method == 'q'], 'qsvm_bal'),
                      ('i56 pca rbf vs rerun_v2 svm_rbf_bal', pc[pc.method == 'rbf'], 'svm_rbf_bal'),
                      ('i56 pca svm_rbf_cv vs rerun_v2 svm_rbf_cv', pc[pc.method == 'svm_rbf_cv'], 'svm_rbf_cv')]
        if r57 is not None:
            pairs += [('i57 q_b1 vs rerun_v2 qsvm_bal', r57[r57.method == 'q_b1'], 'qsvm_bal'),
                      ('i57 rbf vs rerun_v2 svm_rbf_bal', r57[r57.method == 'rbf'], 'svm_rbf_bal'),
                      ('i57 svm_rbf_cv vs rerun_v2 svm_rbf_cv', r57[r57.method == 'svm_rbf_cv'], 'svm_rbf_cv')]
        for name, mine, ref in pairs:
            j = mine.set_index(['model', 'q', 'seed']).f1.to_frame('mine').join(v2[ref].rename('ref'), how='inner').dropna()
            if j.empty:
                continue
            d = (j.mine - j.ref).abs()
            cm = j.groupby(level=['model', 'q']).mean()
            cd = float((cm.mine - cm.ref).abs().max())
            rows.append({'check': name + ': largest absolute F1 difference of a cell mean', 'value': cd, 'expected': '<= 0.005', 'passed': cd <= 0.005})
            rows.append({'check': name + ': runs compared / differing by more than 1e-9 / largest run difference',
                         'value': '%d / %d / %.4f' % (len(d), int((d > 1e-9).sum()), d.max()), 'expected': '', 'passed': ''})
    # methods computed once in each issue, on whatever node the unit ran: agreement across the three issues (platform noise)
    def sel(r, f):
        return None if r is None else f(r).set_index(['model', 'q', 'seed']).f1
    reps = {
        'quantum SVM at beta 1': [sel(r55, lambda r: r[(r.beta == 1.0) & (r.method == 'q')]), sel(r56, lambda r: r[(r.projection == 'pca') & (r.method == 'q')]),
                                  sel(r57, lambda r: r[r.method == 'q_b1'])],
        'balanced RBF': [sel(r55, lambda r: r[(r.beta == 1.0) & (r.method == 'rbf')]), sel(r56, lambda r: r[(r.projection == 'pca') & (r.method == 'rbf')]),
                         sel(r57, lambda r: r[r.method == 'rbf'])],
        'linear kernel': [sel(r55, lambda r: r[(r.beta == 1.0) & (r.method == 'lin')]), sel(r56, lambda r: r[(r.projection == 'pca') & (r.method == 'lin')]),
                          sel(r57, lambda r: r[r.method == 'lin'])],
        'svm_linear_bal (bar)': [sel(r55, lambda r: r[(r.beta == 1.0) & (r.method == 'svm_linear_bal')]),
                                 sel(r56, lambda r: r[(r.projection == 'pca') & (r.method == 'svm_linear_bal')]), sel(r57, lambda r: r[r.method == 'svm_linear_bal'])],
        'svm_rbf_cv (bar)': [sel(r55, lambda r: r[(r.beta == 1.0) & (r.method == 'svm_rbf_cv')]),
                             sel(r56, lambda r: r[(r.projection == 'pca') & (r.method == 'svm_rbf_cv')]), sel(r57, lambda r: r[r.method == 'svm_rbf_cv'])],
    }
    strict = 0.0
    for name, ss in reps.items():
        ss = [x for x in ss if x is not None]
        if len(ss) < 2:
            continue
        b = pd.concat(ss, axis=1).dropna()
        if b.empty:
            continue
        d = b.max(axis=1) - b.min(axis=1)
        cm = b.groupby(level=['model', 'q']).mean()
        cd = float((cm.max(axis=1) - cm.min(axis=1)).max())
        if 'bar' in name:
            strict = max(strict, float(d.max()))
        rows.append({'check': '%s computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2)' % name,
                     'value': cd, 'expected': '<= 0.005', 'passed': cd <= 0.005})
        rows.append({'check': '%s computed in each issue: units compared / differing by more than 1e-9 / largest run difference' % name,
                     'value': '%d / %d / %.4f' % (len(d), int((d > 1e-9).sum()), d.max()), 'expected': '', 'passed': ''})
    rows.append({'check': 'rule as first written, replaced by amendment 2: the bar identical across the issues, largest absolute F1 difference of a run',
                 'value': strict, 'expected': '<= 1e-9', 'passed': bool(strict <= 1e-9)})
    if meta57 is not None:
        d = float(meta57.mps_vs_statevector_maxdiff.max())
        rows.append({'check': 'issue 57: largest absolute difference of the MPS and the statevector training Gram at the selected bandwidths', 'value': d, 'expected': '<= 1e-7', 'passed': d <= 1e-7})
    V = pd.DataFrame(rows)
    V.to_csv(os.path.join(out, 'validity.csv'), index=False)
    T['T_VALIDITY'] = md(V, default='%.3g')
    return V


def fill_readme(out, T):
    tpl = os.path.join(out, 'README.template.md')
    if not os.path.exists(tpl):
        return
    t = open(tpl).read()
    for k, v in T.items():
        t = t.replace('@@%s@@' % k, v)
    assert '@@' not in t, 'unreplaced token in README.template.md'
    assert chr(8212) not in t
    open(os.path.join(out, 'README.md'), 'w').write(t)
    print('wrote README.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--expected', type=int, default=80)
    ap.add_argument('--iters', type=int, default=qst.BOOTSTRAP_ITERS)
    ap.add_argument('--readme-only', action='store_true', help='fill README.template.md from the cached tables of the last full run')
    a = ap.parse_args()
    global ITERS
    ITERS = a.iters
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(os.path.dirname(os.path.abspath(a.parts)), 'tables_cache_%s.json' % os.path.basename(os.path.abspath(a.out)))
    if a.readme_only:
        fill_readme(a.out, json.load(open(cache)))
        return
    T = {}
    r55 = agg55(a.parts, a.out, T)
    r56 = agg56(a.parts, a.out, T)
    r57, meta57 = agg57(a.parts, a.out, T)
    V = validity(r55, r56, r57, meta57, a.out, T, a.expected)
    names = [('Validity', ['T_VALIDITY']),
             ('Issue 55: outcome by the rule of the runbook', ['OUT55']), ('Issue 55: learned weights (means over seeds)', ['T55_WEIGHTS']),
             ('Issue 55: learned weights per seed (a/b/c in tenths: quantum/RBF/linear)', ['T55_PERSEED']),
             ('Issue 55: mean test F1 and kernel geometry', ['T55_F1']), ('Issue 55: paired comparison (test F1)', ['T55_PAIRED']),
             ('Issue 55: every row ahead or behind, any metric', ['T55_FLAGGED']),
             ('Issue 56: outcome by the rule of the runbook', ['OUT56']), ('Issue 56: PCA, PLS, LDA tables, MedSigLIP', ['T56_F1_MEDSIGLIP']),
             ('Issue 56: PCA, PLS, LDA tables, RAD-DINO', ['T56_F1_RADDINO']), ('Issue 56: paired comparison (test F1)', ['T56_PAIRED']),
             ('Issue 56: rows ahead or behind for the same-features contrasts, any metric', ['T56_FLAGGED']),
             ('Issue 56: leakage check', ['T56_LEAK']),
             ('Issue 57: outcome by the rule of the runbook', ['OUT57']), ('Issue 57: bandwidth profiles, quantum kernel', ['T57_PROFILE']),
             ('Issue 57: scale profiles, RBF control', ['T57_PROFILE_RBF']), ('Issue 57: mean test F1', ['T57_F1']), ('Issue 57: mean test AUC', ['T57_AUC']),
             ('Issue 57: geometry and concentration of the quantum kernels', ['T57_GEO']), ('Issue 57: paired comparison (test F1)', ['T57_PAIRED']),
             ('Issue 57: every row ahead or behind, any metric', ['T57_FLAGGED'])]
    o = ['# Summary tables (written by aggregate.py; aggregates only)', '',
         'Paired cells read: mean difference [95 percent bootstrap interval] verdict. Verdict: ahead or behind = Holm-adjusted two-sided sign-flip p below 0.05 '
         'over the 8 cells of the contrast (the two "all q" cells are adjusted as their own family); tie = not ahead or behind and the interval inside plus or minus 0.02 F1; '
         'not separated = otherwise.', '']
    for title, keys in names:
        o += ['## ' + title, '']
        o += [T.get(k, '(no parts yet)') for k in keys]
        o += ['']
    text = '\n'.join(o)
    assert chr(8212) not in text
    open(os.path.join(a.out, 'summary.md'), 'w').write(text)
    json.dump(T, open(cache, 'w'))
    fill_readme(a.out, T)
    print(V.to_string(index=False))
    for k in ('OUT55', 'OUT56', 'OUT57'):
        print(T.get(k, ''))


if __name__ == '__main__':
    main()
