#!/usr/bin/env python
"""aggregate_b.py -- tables for follow-ups B (bandwidth confound, AUC, CV threshold, C grid, CV-selected bar, comparators), C1 (planted signal),
C2 (small n, training subsample draw 0), C2c (replication of the small-n fidelity signal on new training subsamples, draws 1 to 4), C3 (chest-finding labels) and C5 (learned-weight multiple-kernel learning). Reads parts_b/. Aggregates only."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(11)
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'geo_*.csv')))], ignore_index=True)
res['label'] = res.label.astype(str)
if 'flip' not in res.columns:
    res['flip'] = 0.10
OUT = []


def signflip(d):
    d = np.asarray(d, float)
    m = len(d)
    if m < 2 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    hits = 0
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
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def per_seed_diff(df, a, b, metric, model):
    """per-seed mean over the q cells present of (a - b)"""
    out = {}
    for q, g in df[df.model == model].groupby('q'):
        piv = g.pivot_table(index='seed', columns='method', values=metric, aggfunc='mean')
        if a in piv and b in piv:
            for s, v in (piv[a] - piv[b]).dropna().items():
                out.setdefault(s, []).append(v)
    return pd.Series({s: float(np.mean(v)) for s, v in out.items()}).sort_index()


def contrast_table(df, pairs, metrics=('f1', 'auc', 'f1_cvthr'), title='', min_seeds=3):
    rows = []
    for a, b in pairs:
        for metric in metrics:
            for model in sorted(df.model.unique()):
                d = per_seed_diff(df, a, b, metric, model)
                if len(d) < min_seeds:
                    continue
                lo, hi = ci90(d.values)
                rows.append(dict(a=a, b=b, metric=metric, model=model, n_seeds=len(d), mean_delta=d.mean(), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=signflip(d.values)))
    t = pd.DataFrame(rows)
    if len(t):
        t['p_holm'] = holm(t.p.values)
    return t


def md(t, cols):
    L = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in t.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f'{v:+.4f}' if c in ('mean_delta', 'lo90', 'hi90') else (f'{v:.4f}' if isinstance(v, float) else str(v)))
        L.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(L)


KEY = ['fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'fid_exp_rule', 'pqk_med', 'pqk_rule', 'pqk_cv', 'pqk_g1', 'pqk_g4', 'rbf_scale', 'rbf_cv', 'linear', 'gb', 'rf', 'lr', 'lr_full',
       'H7_cka_select', 'H7_cv_select', 'H7_alignf', 'HB_avg', 'HB_cka_select', 'HB_cv_select', 'HB_alignf', 'HB_cvgrid', 'C7_avg', 'C7_cka_select', 'C7_cv_select', 'C7_alignf', 'C7_cvgrid', 'C7t_avg', 'C7t_cka_select', 'C7t_cv_select', 'C7t_alignf', 'bar_cvsel']

# ============================================================================= B
B = res[(res.label == 'insurance') & (res.planted == 'none') & (res.ntrain >= 1800)]
if len(B):
    OUT += ['# Follow-up B: bandwidth confound, AUC, CV threshold, learned weights (insurance label, all training rows)', '',
            f'{B.seed.nunique()} seeds, q cells: {sorted(B.q.unique())}. Contrasts are per-seed means over the q cells; exact paired sign-flip over the seeds; Holm within this table.', '']
    means = B[B.method.isin(KEY)].groupby(['model', 'q', 'method'])[['f1', 'auc', 'f1_cvthr']].mean().round(4).reset_index()
    means.to_csv(os.path.join(HERE, 'b_means.csv'), index=False)
    OUT += ['## Mean F1, AUC and F1 at a CV-chosen threshold (per cell)', '']
    for (model, q), g in means.groupby(['model', 'q']):
        OUT += [f'### {model}, q = {q}', '', md(g.sort_values('auc', ascending=False), ['method', 'f1', 'auc', 'f1_cvthr']), '']
    pairs = [('fid_cv', 'fid_rule'), ('fid_exp', 'fid_b1'), ('fid_exp_rule', 'fid_rule'), ('pqk_med', 'fid_exp'), ('pqk_rule', 'fid_exp_rule'), ('pqk_g4', 'pqk_med'), ('pqk_g1', 'pqk_med'),
             ('pqk_cv', 'fid_cv'), ('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('pqk_rule', 'fid_rule')]
    for sname in ('H7', 'HB'):
        for rule in ('avg', 'cka_select', 'cv_select', 'alignf'):
            pairs += [(f'{sname}_{rule}', 'bar_cvsel'), (f'{sname}_{rule}', f'C7_{rule}'), (f'{sname}_{rule}', f'C7t_{rule}')]
    pairs += [('HB_cvgrid', 'bar_cvsel'), ('HB_cvgrid', 'C7_cvgrid'), ('lr_full', 'bar_cvsel'), ('fid_cv', 'lr_full'), ('pqk_cv', 'lr_full')]
    cols_ = ['a', 'b', 'metric', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm']
    t = contrast_table(B, pairs); t.insert(0, 'regime', 'q 4-256 pooled')
    t_s = contrast_table(B[B.q <= 12], pairs); t_s.insert(0, 'regime', 'q 4-12')
    t_l = contrast_table(B[B.q >= 64], pairs); t_l.insert(0, 'regime', 'q 64-256')
    pd.concat([t, t_s, t_l], ignore_index=True).to_csv(os.path.join(HERE, 'b_contrasts.csv'), index=False)
    OUT += ['## Contrasts (a minus b), pooled over all q cells, per encoder (Holm within this table)', '', md(t, cols_), '']
    OUT += ['## The same contrasts for the q = 4, 8, 12 cells only (exact statevectors; Holm within this table)', '', md(t_s, cols_), '']
    OUT += ['## The same contrasts for the q = 64, 128, 256 cells only (exact matrix-product states; Holm within this table)', '', md(t_l, cols_), '']
    if len(geo):
        g = geo[(geo.label == 'insurance') & (geo.planted == 'none') & (geo.ntrain >= 1800)].groupby(['model', 'q', 'kernel'])[['off_mean', 'off_std', 'frac_below_1e-3', 'eff_rank', 'g_rbf_to_k']].mean().round(4).reset_index()
        OUT += ['## Concentration and geometry of the training Gram (mean over seeds)', '', md(g, list(g.columns)), '']
    # C selected by CV and chosen C counts
    cc = B[B.method.isin(['rbf_scale', 'fid_rule', 'fid_cv', 'pqk_rule', 'pqk_cv', 'rbf_cv'])][['model', 'q', 'method', 'f1', 'f1_Ccv', 'auc', 'auc_Ccv']].dropna()
    if len(cc):
        c2 = cc.groupby(['model', 'q', 'method'])[['f1', 'f1_Ccv', 'auc', 'auc_Ccv']].mean().round(4).reset_index()
        OUT += ['## C chosen by CV (F1 and AUC with C = 1 against C chosen from 0.1, 1, 10, 100 by CV)', '', md(c2, list(c2.columns)), '']

# ============================================================================= C1
P = res[res.planted != 'none']
if len(P):
    OUT += ['# Follow-up C1: planted-signal positive control (10, 3 and 0 percent label flips)', '',
            'Labels planted from the projected kernel (Huang construction against the RBF), the fidelity kernel (same) or the RBF (top eigenvector). A working pipeline must show the planted kernel ahead on its own labels.', '']
    pk = ['pqk_rule', 'fid_rule', 'rbf_scale', 'rbf_cv', 'linear', 'H7_cka_select', 'HB_cka_select', 'C7_cka_select', 'HB_alignf', 'C7_alignf', 'bar_cvsel']
    C1ROWS = []
    for (pl, fl), g in P.groupby(['planted', 'flip']):
        m = g[g.method.isin(pk)].groupby(['model', 'q', 'method'])[['f1', 'auc']].mean().round(3).reset_index()
        OUT += [f'## planted from {pl}, {int(round(100 * fl))} percent label flips', '', md(m.sort_values(['model', 'q', 'auc'], ascending=[True, True, False]), ['model', 'q', 'method', 'f1', 'auc']), '']
        t = contrast_table(g, [('pqk_rule', 'rbf_scale'), ('fid_rule', 'rbf_scale'), ('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('HB_cv_select', 'C7_cv_select'), ('HB_cv_select', 'C7t_cv_select'), ('H7_cv_select', 'C7_cv_select')], metrics=('auc', 'f1'))
        OUT += [f'Contrasts on labels planted from {pl}, {int(round(100 * fl))} percent flips (p_holm: Holm within this table of {len(t)} contrasts):', '', md(t, ['a', 'b', 'metric', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm']), '']
        t.insert(0, 'planted', pl); t.insert(1, 'flip', fl); C1ROWS.append(t)

    pd.concat(C1ROWS, ignore_index=True).to_csv(os.path.join(HERE, 'c1_contrasts.csv'), index=False)

# ============================================================================= C2
S_ALL = res[(res.label == 'insurance') & (res.planted == 'none') & (res.ntrain < 1800)]
S = S_ALL[S_ALL.draw == 0]      # exploratory subsample (draw 0); draws 1 to 4 are the replication on new training subsamples (C2c) at the end of this file
if len(S):
    OUT += ['# Follow-up C2: small labelled sets', '', 'Mean AUC and F1 by number of labelled training rows (q = 4 and 8).', '']
    pk = ['fid_rule', 'pqk_cv', 'rbf_cv', 'linear', 'gb', 'lr', 'H7_cka_select', 'HB_cka_select', 'C7_cka_select', 'HB_alignf', 'C7_alignf', 'bar_cvsel']
    m = S[S.method.isin(pk)].groupby(['q', 'ntrain', 'method'])[['f1', 'auc']].mean().round(3).reset_index()
    for (q, n), g in m.groupby(['q', 'ntrain']):
        OUT += [f'### q = {q}, {n} training rows', '', md(g.sort_values('auc', ascending=False), ['method', 'f1', 'auc']), '']
    rows = []
    for n, g in S.groupby('ntrain'):
        t = contrast_table(g, [('HB_cka_select', 'C7_cka_select'), ('pqk_cv', 'rbf_cv'), ('fid_rule', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('HB_cv_select', 'C7t_cv_select'), ('HB_cv_select', 'bar_cvsel'), ('HB_cka_select', 'C7t_cka_select'), ('HB_alignf', 'C7t_alignf')], metrics=('auc', 'f1'))
        t.insert(0, 'ntrain', n); rows.append(t)
    t = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(t):
        t['p_holm_all'] = holm(t.p.values)
        t.to_csv(os.path.join(HERE, 'c2_contrasts.csv'), index=False)
        OUT += [f'Contrasts by size (p_holm: Holm within the {len(t) // t.ntrain.nunique()} contrasts of one size; p_holm_all: Holm over all {len(t)} contrasts of this table):', '',
                md(t, ['ntrain', 'a', 'b', 'metric', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm', 'p_holm_all']), '']

# ============================================================================= C3
Lb = res[(res.label != 'insurance') & (res.planted == 'none')]
if len(Lb):
    OUT += ['# Follow-up C3: chest-finding labels', '', 'Per label, mean AUC for key methods and contrasts of the hybrid and quantum sets against the CV-selected classical bar and the same-rule classical set (pooled over q = 4, 8, 12; exact sign-flip over seeds; Holm over labels within a contrast).', '']
    allt = []
    for lab, g in Lb.groupby('label'):
        t = contrast_table(g, [('HB_cv_select', 'bar_cvsel'), ('HB_cv_select', 'C7_cv_select'), ('pqk_cv', 'rbf_cv'), ('fid_rule', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('HB_cv_select', 'C7t_cv_select'), ('HB_alignf', 'C7_alignf'), ('HB_alignf', 'C7t_alignf'), ('HB_cka_select', 'C7t_cka_select')], metrics=('auc', 'f1'))
        t.insert(0, 'label', lab); allt.append(t)
    T = pd.concat(allt, ignore_index=True)
    for (a, b, metric), g in T.groupby(['a', 'b', 'metric']):
        T.loc[g.index, 'p_holm_labels'] = holm(g.p.values)
    T['p_holm_all'] = holm(T.p.values)      # Holm over all contrasts of the table (a family fixed before the hybrid contrast was singled out); p_holm is within the 36 contrasts of one label
    T.to_csv(os.path.join(HERE, 'c3_contrasts.csv'), index=False)
    m = Lb[Lb.method.isin(['fid_rule', 'pqk_cv', 'rbf_cv', 'gb', 'lr', 'HB_cka_select', 'C7_cka_select', 'bar_cvsel'])].groupby(['label', 'model', 'method'])[['f1', 'auc']].mean().round(3).reset_index()
    for lab, g in m.groupby('label'):
        OUT += [f'### {lab}', '', md(g.sort_values(['model', 'auc'], ascending=[True, False]), ['model', 'method', 'f1', 'auc']), '']
    OUT += ['### Contrasts per label', '', md(T, ['label', 'a', 'b', 'metric', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm_labels', 'p_holm_all']), '']

# ============================================================================= C2c: replication of the small-n fidelity signal on new training subsamples
# Pre-specified in RUNBOOK.md (committed before the replication draws were run). The embedding splits exist for seeds 0 to 19 only, so a replication on new seeds is not possible; draws 1 to 4 are new random
# training subsamples (`--draw`) of the same 20 splits, evaluated on the same test rows as draw 0. Primary contrast: fid_cv minus rbf_cv (AUC), per-seed mean over q = 4, 8, n = 100, 200 and draws 1 to 4,
# exact two-sided sign-flip over the 20 seeds, per encoder, Holm over the two encoders. The other contrasts are secondary and carry no confirmatory claim.
SC_ALL = S_ALL[S_ALL.ntrain.isin([100, 200]) & S_ALL.q.isin([4, 8])]
if len(SC_ALL[SC_ALL.draw >= 1]):
    pairs_c = [('fid_cv', 'rbf_cv'), ('fid_cv', 'rbf_scale'), ('rbf_cv', 'rbf_scale'), ('pqk_cv', 'rbf_cv')]
    rows = []
    for sample, dfS in (('draw 0', SC_ALL[SC_ALL.draw == 0]), ('draws 1-4', SC_ALL[SC_ALL.draw >= 1])):
        for nlab, dfn in (('pooled', dfS), ('100', dfS[dfS.ntrain == 100]), ('200', dfS[dfS.ntrain == 200])):
            t = contrast_table(dfn, pairs_c, metrics=('auc',), min_seeds=10)
            t.insert(0, 'ntrain', nlab)
            t.insert(0, 'sample', sample)
            rows.append(t)
    tc = pd.concat(rows, ignore_index=True)
    tc['p_holm'] = np.nan
    prim = (tc['sample'] == 'draws 1-4') & (tc.ntrain == 'pooled') & (tc.a == 'fid_cv') & (tc.b == 'rbf_cv')
    tc.loc[prim, 'p_holm'] = holm(tc.loc[prim, 'p'].values)
    tc.to_csv(os.path.join(HERE, 'c2c_contrasts.csv'), index=False)
    OUT += ['# Follow-up C2c: replication of the small-n fidelity signal on new training subsamples', '',
            'Pre-specified in RUNBOOK.md before the replication draws were run. Draw 0 is the exploratory subsample of C2; draws 1 to 4 are new random training subsamples of the same 20 splits (same test rows). '
            'Primary: `fid_cv` minus `rbf_cv`, AUC, per-seed mean over q = 4, 8, n = 100, 200 and draws 1 to 4 (ntrain = pooled), exact two-sided sign-flip over the 20 seeds, per encoder, '
            'Holm over the two encoders (`p_holm` is filled for these two rows only). All other rows are secondary and carry no confirmatory claim.', '',
            md(tc, ['sample', 'ntrain', 'a', 'b', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm']), '']

open(os.path.join(HERE, 'b_summary.md'), 'w').write('\n'.join(OUT))
print(f'wrote b_summary.md ({len(OUT)} blocks); rows {len(res)}; seeds {res.seed.nunique()}')
