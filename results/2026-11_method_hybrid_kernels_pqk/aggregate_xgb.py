#!/usr/bin/env python
"""
aggregate_xgb.py -- follow-up XGB1 of issue #60 (RUNBOOK.md row XGB1): XGBoost as one more classical comparator, against the stored results of follow-up B (parts_b/, main label, full training size, 20 seeds, both encoders).

Contrasts (AUC, per-seed mean over the q cells of a regime, 90 percent bootstrap interval, exact paired sign-flip p, Holm over all contrasts of the table):
  xgb_pca  minus rbf_cv, gb, lr, bar_cvsel ; fid_cv, pqk_cv, HB_alignf minus xgb_pca      (q = 4, 8, 12 and q = 64, 128, 256)
  xgb_full minus lr_full, rbf_cv, bar_cvsel ; fid_cv, pqk_cv minus xgb_full               (xgb_full does not depend on q; the same value is paired with every q cell)
The classical bar of B (`bar_cvsel`: the classical method with the best cross-validated AUC) is recomputed with xgb_pca among the candidates.
Two passes: the first over four configurations (parts_xgb/, methods xgb_pca, xgb_full), the second over the wider grid of the RUNBOOK addendum (parts_xgb_wide/, methods xgb_pca_wide, xgb_full_wide); each gets the same contrasts.
Decision rule of RUNBOOK.md row XGB1 (applied mechanically): the bar is raised if, in any (regime, encoder) and in either pass, `xgb_pca` minus `rbf_cv` or `xgb_full` minus `lr_full` has a mean above +0.002 AUC and a 90 percent interval above 0.
Writes xgb_all_results.csv, xgb_means.csv, xgb_contrasts.csv, xgb_bar.csv, xgb_corner.csv, xgb_summary.md. Aggregates only (PhysioNet DUA).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
REG = {'q 4-12': [4, 8, 12], 'q 64-256': [64, 128, 256]}
rng = np.random.RandomState(17)
CLS = ['linear', 'rbf_scale', 'rbf_cv', 'C7_avg', 'C7_cka_select', 'C7_cv_select', 'C7_alignf', 'C7_cvgrid', 'gb', 'rf', 'lr']      # the classical candidates of bar_cvsel in run_b.py


def signflip(d):
    d = np.asarray(d, float)
    m = len(d)
    if m < 2 or np.allclose(d, 0):
        return 1.0
    obs, hits = abs(d.mean()), 0
    for st in range(0, 2 ** m, 2 ** 17):
        idx = np.arange(st, min(st + 2 ** 17, 2 ** m))
        s = (((idx[:, None] >> np.arange(m)) & 1) * 2 - 1).astype(np.int8)
        hits += int((np.abs((s * d).mean(axis=1)) >= obs - 1e-15).sum())
    return hits / 2 ** m


def ci90(d):
    d = np.asarray(d, float)
    b = d[rng.randint(0, len(d), size=(5000, len(d)))].mean(axis=1)
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def md_table(df):
    cols = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|'] + ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.values.tolist()])


X = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_xgb', 'res_*.csv'))) + sorted(glob.glob(os.path.join(HERE, 'parts_xgb_wide', 'res_*.csv')))], ignore_index=True)
VARIANTS = [v for v in ('', '_wide') if (X.method == 'xgb_pca' + v).any()]
B = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*_insurance_none_n0_d0_s*.csv')))], ignore_index=True)
B = B[(B.label == 'insurance') & (B.planted == 'none') & (B.ntrain >= 1800)]
assert not X.duplicated(['model', 'q', 'seed', 'method']).any()
X.to_csv(os.path.join(HERE, 'xgb_all_results.csv'), index=False)
nseeds = X.groupby('model').seed.nunique().to_dict()
P = B.pivot_table(index=['model', 'q', 'seed'], columns='method', values='auc', aggfunc='mean')
for v in VARIANTS:
    Xp = X[X.method == 'xgb_pca' + v].set_index(['model', 'q', 'seed'])
    P['xgb_pca' + v] = Xp.auc.reindex(P.index)
    full = X[X.method == 'xgb_full' + v].set_index(['model', 'seed']).auc
    P['xgb_full' + v] = [full.get((m, s), np.nan) for m, q, s in P.index]
P = P.reset_index()

rows = []
PAIRS = []
for v in VARIANTS:
    PAIRS += [('xgb_pca' + v, 'rbf_cv'), ('xgb_pca' + v, 'gb'), ('xgb_pca' + v, 'lr'), ('xgb_pca' + v, 'bar_cvsel'), ('fid_cv', 'xgb_pca' + v), ('pqk_cv', 'xgb_pca' + v), ('HB_alignf', 'xgb_pca' + v),
              ('xgb_full' + v, 'lr_full'), ('xgb_full' + v, 'rbf_cv'), ('xgb_full' + v, 'bar_cvsel'), ('fid_cv', 'xgb_full' + v), ('pqk_cv', 'xgb_full' + v)]
PAIRS.append(('xgb_pca_wide', 'xgb_pca') if len(VARIANTS) == 2 else None)
PAIRS.append(('xgb_full_wide', 'xgb_full') if len(VARIANTS) == 2 else None)
PAIRS = [p for p in PAIRS if p]
for a, b in PAIRS:
    for reg, qs in REG.items():
        for mdl in MODELS:
            g = P[(P.model == mdl) & P.q.isin(qs)]
            d = (g[a] - g[b]).groupby(g.seed).mean().dropna()
            if len(d) < 10:
                continue
            lo, hi = ci90(d.values)
            rows.append(dict(a=a, b=b, regime=reg, model=mdl, n_seeds=len(d), mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=signflip(d.values)))
T = pd.DataFrame(rows)
T['p_holm'] = holm(T.p.values)
T.to_csv(os.path.join(HERE, 'xgb_contrasts.csv'), index=False)

means = []
for reg, qs in REG.items():
    for mdl in MODELS:
        g = P[(P.model == mdl) & P.q.isin(qs)]
        for m in [x for v in VARIANTS for x in ('xgb_pca' + v, 'xgb_full' + v)] + ['rbf_cv', 'lr_full', 'gb', 'rf', 'lr', 'bar_cvsel', 'fid_cv', 'pqk_cv', 'HB_alignf']:
            if m in g:
                means.append(dict(regime=reg, model=mdl, method=m, mean_auc=round(float(g[m].groupby(g.seed).mean().mean()), 4)))
M = pd.DataFrame(means)
M.to_csv(os.path.join(HERE, 'xgb_means.csv'), index=False)

# the classical bar of B with xgb_pca among the candidates (selection by cross-validated AUC)
cand = B[B.method.isin(CLS) & B.cv_auc.notna()][['model', 'q', 'seed', 'method', 'cv_auc', 'auc']]
out_bar = []
for v in VARIANTS:
    xc = X[X.method == 'xgb_pca' + v][['model', 'q', 'seed', 'method', 'cv_auc', 'auc']]
    allc = pd.concat([cand, xc], ignore_index=True)
    bar_rows = []
    for (mdl, q, seed), g in allc.groupby(['model', 'q', 'seed']):
        r = g.loc[g.cv_auc.idxmax()]
        old = B[(B.model == mdl) & (B.q == q) & (B.seed == seed) & (B.method == 'bar_cvsel')].auc
        if len(old):
            bar_rows.append(dict(model=mdl, q=q, seed=seed, new_bar_auc=float(r.auc), old_bar_auc=float(old.iloc[0]), picked=r.method, xgb_picked=bool(r.method == 'xgb_pca' + v)))
    BR = pd.DataFrame(bar_rows)
    for reg, qs in REG.items():
        for mdl in MODELS:
            g = BR[(BR.model == mdl) & BR.q.isin(qs)]
            if not len(g):
                continue
            d = (g.new_bar_auc - g.old_bar_auc).groupby(g.seed).mean()
            lo, hi = ci90(d.values)
            out_bar.append(dict(pass_=('first' if v == '' else 'wide'), regime=reg, model=mdl, runs=len(g), share_xgb_picked=round(float(g.xgb_picked.mean()), 3), new_minus_old_bar=round(float(d.mean()), 4), lo90=round(lo, 4), hi90=round(hi, 4)))
OB = pd.DataFrame(out_bar)
OB.to_csv(os.path.join(HERE, 'xgb_bar.csv'), index=False)

corner = []
for v in VARIANTS:
    lowest = {'max_depth': 2, 'n_estimators': 100} if v == '' else {'max_depth': 1, 'n_estimators': 50, 'learning_rate': 0.05}
    for meth in ('xgb_pca' + v, 'xgb_full' + v):
        g = X[X.method == meth]
        det = g.detail.map(json.loads)
        at = det.map(lambda d: all(d.get(k) == val for k, val in lowest.items()))
        depth_min = det.map(lambda d: d['max_depth'] == (2 if v == '' else 1))
        corner.append(dict(method=meth, runs=len(g), share_lowest_capacity=round(float(at.mean()), 3), share_min_depth=round(float(depth_min.mean()), 3)))
CR = pd.DataFrame(corner)
CR.to_csv(os.path.join(HERE, 'xgb_corner.csv'), index=False)
key = T[((T.a.str.startswith('xgb_pca')) & (T.b == 'rbf_cv')) | ((T.a.str.startswith('xgb_full')) & (T.b == 'lr_full'))].copy()
raised = key[(key.mean_delta > 0.002) & (key.lo90 > 0)]
if len(raised):
    verdict = 'the classical bar is raised by XGBoost: ' + '; '.join(f'{r.a} minus {r.b} ({r.model}, {r.regime}) {r.mean_delta:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}]' for _, r in raised.iterrows())
else:
    verdict = ('the classical bar is unchanged: XGBoost is not above the tuned RBF on the kernel features and not above full-embedding logistic regression on the whole embedding in any cell '
               f'(largest mean difference {key.mean_delta.max():+.4f}, largest upper end {key.hi90.max():+.4f})')
L = ['# XGB1: XGBoost as a classical comparator (issue #60 follow-up)', '',
     'XGBoost 2.1.4 on the q PCA features (`xgb_pca`, q = 4, 8, 12, 64, 128, 256) and on the whole embedding (`xgb_full`), tuned by 5-fold cross-validated AUC over four configurations '
     '(max_depth 2 or 4, 100 or 300 trees, learning rate 0.1), class balance by scale_pos_weight; same splits and folds as B; seeds per encoder: ' + ', '.join(f'{k} {v}' for k, v in nseeds.items()) + '. '
     'Contrasts are AUC, per-seed mean over the q cells of the regime; Holm over all contrasts of the table.', '',
     '## Mean test AUC', '', md_table(M.pivot_table(index=['regime', 'model'], columns='method', values='mean_auc').reset_index().round(4)), '',
     '## Contrasts', '', md_table(T.round(4)), '',
     '## Classical bar of B recomputed with xgb_pca among the candidates (selection by cross-validated AUC)', '', md_table(OB), '',
     '## Where the picks sit in the grids (share of runs at the lowest-capacity configuration of the pass)', '', md_table(CR), '',
     '## Decision rule of RUNBOOK.md row XGB1, applied mechanically', '', f'Verdict: **{verdict}**.', '']
open(os.path.join(HERE, 'xgb_summary.md'), 'w').write('\n'.join(L))
print('wrote xgb_all_results.csv, xgb_means.csv, xgb_contrasts.csv, xgb_bar.csv, xgb_summary.md;', len(X), 'rows')
print('Verdict:', verdict)
