#!/usr/bin/env python
"""
aggregate_h2.py -- controls E1 and H2 of issue #60 (RUNBOOK.md) and the table of hybrid-minus-classical contrasts without pre-tuned members.

H2: the hybrid set HB (stored in parts_b/) against the structure-matched classical set C7m (recomputed in parts_c7m/), the matched set C7t (stored, and recomputed with C7m as a pipeline check), and
    the sets without a pre-tuned member, H7 against C7 (both stored in parts_b/). Contrasts: per-seed mean over the q cells present (and, for the pooled label row, over the labels) of the AUC
    difference; exact two-sided paired sign-flip over the seeds; 90 percent bootstrap interval; wins; Holm within each group. Also: the recomputed rbf_cv and C7t_* against the stored values, the decision rule of
    RUNBOOK.md applied mechanically, and the correlation across experiments of the per-seed RAD-DINO effect (the splits are shared).
E1: the tuned projected kernel with an extended angle-scale grid (parts_ext/) against the original pick (recomputed, and stored) and the tuned RBF (stored).
Writes h2_contrasts.csv, h2_summary.md, e1_contrasts.csv, e1_summary.md. Aggregates only (PhysioNet DUA).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = ['avg', 'cka_select', 'cv_select', 'alignf']
MODELS = ['medsiglip-448-v2', 'rad-dino']
KEY = ['model', 'label', 'ntrain', 'draw', 'q', 'seed']
rng = np.random.RandomState(11)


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
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def md(df, cols):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f'{r[c]:+.4f}' if c in ('mean_delta', 'lo90', 'hi90') else (f'{r[c]:.4f}' if isinstance(r[c], float) else str(r[c])) for c in cols) + ' |')
    return '\n'.join(out)


def contrast(sub, a, b):
    """sub: wide table of one encoder (and one cell group); per-seed mean over the q cells (and labels) present"""
    d = (sub[a] - sub[b]).groupby(level='seed').mean().dropna()
    lo, hi = ci90(d.values)
    return dict(n_seeds=len(d), mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=signflip(d.values))


old = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
old['label'] = old.label.astype(str)
old = old[(old.planted == 'none') & (old.draw == 0)]

# =============================================================================================== H2
L = []
files = sorted(glob.glob(os.path.join(HERE, 'parts_c7m', 'res_*.csv')))
if files:
    new = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    new['label'] = new.label.astype(str)
    mm = ['rbf_cv'] + [f'C7t_{r}' for r in RULES if r != 'alignf'] + ['C7t_alignf']
    chk = old[old.method.isin(mm)][KEY + ['method', 'auc']].merge(new[new.method.isin(mm)][KEY + ['method', 'auc']], on=KEY + ['method'], suffixes=('_stored', '_again'))
    dd = (chk.auc_stored - chk.auc_again).abs()
    L += ['## Pipeline check: recomputed rbf_cv and C7t_* against the stored values', '',
          f'{len(chk)} (cell, seed, method) rows in common; largest absolute AUC difference {dd.max():.5f}, mean {dd.mean():.6f}; rows above 1e-3: {int((dd > 1e-3).sum())}; by method (largest difference): ' +
          ', '.join(f'{m} {dd[chk.method == m].max():.5f}' for m in mm), '']
    print(L[-1])
    hbn = old[old.method.str.startswith(('HB_', 'H7_', 'C7_', 'C7t_'))][KEY + ['method', 'auc']]
    rb = old[old.method == 'rbf_cv'][KEY + ['method', 'auc']]
    nw = new[new.method.str.startswith(('C7m_', 'C7t_'))][KEY + ['method', 'auc']].copy()
    nw['method'] = nw.method.str.replace('C7t_', 'C7tre_', regex=False)
    wide = pd.concat([hbn, rb, nw], ignore_index=True).pivot_table(index=KEY, columns='method', values='auc')
    need = [f'{s}_{r}' for s in ('HB', 'H7', 'C7', 'C7t', 'C7m', 'C7tre') for r in RULES] + ['rbf_cv']
    wide = wide.dropna(subset=need)
    # pooled over the two alignment-based rules (the main-label contrast of the hybrid set against the matched set, one number per encoder)
    wide['HB_pool'] = (wide['HB_alignf'] + wide['HB_cka_select']) / 2
    wide['C7t_pool'] = (wide['C7t_alignf'] + wide['C7t_cka_select']) / 2
    wide['C7m_pool'] = (wide['C7m_alignf'] + wide['C7m_cka_select']) / 2
    print('H2: cells x seeds with all methods:', len(wide))
    rows = []

    def add_group(group, subset, sub_by_model):
        pairs = []
        for r in RULES:
            pairs += [(f'HB_{r}', f'C7m_{r}'), (f'HB_{r}', f'C7t_{r}'), (f'C7m_{r}', f'C7tre_{r}'), (f'H7_{r}', f'C7_{r}')]
        pairs += [('HB_alignf', 'rbf_cv'), ('C7m_alignf', 'rbf_cv')]
        for a, b in pairs:
            for mdl in MODELS:
                sub = sub_by_model[mdl]
                if len(sub):
                    rows.append(dict(group=group, subset=subset, a=a, b=b, metric='auc', model=mdl, **contrast(sub, a, b)))

    idx = wide.index
    main = wide[(idx.get_level_values('label') == 'insurance') & (idx.get_level_values('ntrain') >= 1800)]
    for regime, qs in (('q 4-12', [4, 8, 12]), ('q 64-256', [64, 128, 256])):
        add_group('B', regime, {m: main[(main.index.get_level_values('model') == m) & main.index.get_level_values('q').isin(qs)] for m in MODELS})
    for mdl in MODELS:            # pooled over both regimes (all six q cells) and the two alignment-based rules
        sub = main[main.index.get_level_values('model') == mdl]
        for a, b in (('HB_pool', 'C7t_pool'), ('HB_pool', 'C7m_pool'), ('C7m_pool', 'C7t_pool')):
            if len(sub):
                rows.append(dict(group='B', subset='pooled rules and regimes', a=a, b=b, metric='auc', model=mdl, **contrast(sub, a, b)))
    oth = wide[idx.get_level_values('label') != 'insurance']
    for lab in sorted(oth.index.get_level_values('label').unique()):
        add_group('C3', lab, {m: oth[(oth.index.get_level_values('model') == m) & (oth.index.get_level_values('label') == lab)] for m in MODELS})
    add_group('C3', 'all six labels', {m: oth[oth.index.get_level_values('model') == m] for m in MODELS})
    small = wide[(idx.get_level_values('label') == 'insurance') & (idx.get_level_values('ntrain') < 1800)]
    for n in sorted(small.index.get_level_values('ntrain').unique()):
        add_group('C2', str(n), {m: small[(small.index.get_level_values('model') == m) & (small.index.get_level_values('ntrain') == n)] for m in MODELS})
    t = pd.DataFrame(rows)
    t['p_holm'] = np.nan
    for g, gi in t.groupby('group').groups.items():
        t.loc[gi, 'p_holm'] = holm(t.loc[gi, 'p'].values)
    t.to_csv(os.path.join(HERE, 'h2_contrasts.csv'), index=False)
    L += ['## Contrasts (AUC; Holm within each group; the C3 row "all six labels" is the per-seed mean over labels and q)', '',
          md(t, ['group', 'subset', 'a', 'b', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm']), '']

    # ---- the decision rule written in RUNBOOK.md before the run
    al = t[(t.a == 'HB_alignf') & (t.b == 'C7m_alignf')]
    main4 = al[(al.group == 'B') & (al.subset != 'pooled rules and regimes')]
    c3row = al[(al.group == 'C3') & (al.subset == 'all six labels') & (al.model == 'rad-dino')]
    complete = len(main4) == 4 and len(c3row) == 1
    c3r = c3row.mean_delta.iloc[0] if len(c3row) else float('nan')
    c3_labels = al[(al.group == 'C3') & (al.subset != 'all six labels') & (al.model == 'rad-dino')].mean_delta
    within = bool((main4.mean_delta.abs() <= 0.001).all())
    positive = bool((main4.mean_delta > 0).all())
    if not complete:
        verdict = 'NOT APPLIED: the results are incomplete'
    elif within and c3r < 0.001:
        verdict = 'attributed to set structure (HB minus C7m is within +-0.001 on the main label and the C3 RAD-DINO mean is below 0.001)'
    elif c3r >= 0.002 and positive:
        verdict = 'not explained by set structure (the C3 RAD-DINO mean stays at 0.002 or more and the four main-label cells stay positive)'
    else:
        verdict = 'unresolved (between the two pre-specified outcomes)'
    L += ['## Decision rule of RUNBOOK.md row H2, applied mechanically', '',
          f'HB_alignf minus C7m_alignf on the main label (q 4-12 and q 64-256, MedSigLIP and RAD-DINO): {main4.sort_values(["subset", "model"]).mean_delta.round(4).tolist()}; '
          f'C3 RAD-DINO mean over the six labels: {c3r:+.4f} (per label: {c3_labels.round(4).tolist()}). Verdict: **{verdict}**.', '']
    print(L[-1])

    # ---- correlation across experiments of the per-seed RAD-DINO effect (the 20 splits are shared by B, C2 and C3)
    def seedeff(sub, a, b):
        return (sub[a] - sub[b]).groupby(level='seed').mean().dropna()
    rd = wide[wide.index.get_level_values('model') == 'rad-dino']
    have_c3 = len(rd[rd.index.get_level_values('label') != 'insurance']) > 0
    if not have_c3:
        L += ['## Correlation block skipped: the results are incomplete (no C3 rows yet)', '']
    else:
        eff = {}
        for regime, qs in (('B q 4-12', [4, 8, 12]), ('B q 64-256', [64, 128, 256])):
            eff[regime] = seedeff(rd[(rd.index.get_level_values('label') == 'insurance') & (rd.index.get_level_values('ntrain') >= 1800) & rd.index.get_level_values('q').isin(qs)], 'HB_alignf', 'C7t_alignf')
        for n in (400, 600):
            eff[f'C2 n={n}'] = seedeff(rd[(rd.index.get_level_values('label') == 'insurance') & (rd.index.get_level_values('ntrain') == n)], 'HB_alignf', 'C7t_alignf')
        labs = sorted(rd[rd.index.get_level_values('label') != 'insurance'].index.get_level_values('label').unique())
        for lab in labs:
            eff['C3 ' + lab] = seedeff(rd[rd.index.get_level_values('label') == lab], 'HB_alignf', 'C7t_alignf')
        ed = pd.DataFrame(eff)
        cm = ed.corr()
        cm.to_csv(os.path.join(HERE, 'h2_corr.csv'))
        bc =['B q 4-12', 'B q 64-256', 'C2 n=400', 'C2 n=600']
        c3c = cm.loc[['C3 ' + l for l in labs], ['C3 ' + l for l in labs]].values
        off3 = (c3c.sum() - np.trace(c3c)) / (c3c.size - len(labs)) if len(labs) > 1 else float('nan')
        L += ['## Correlation across experiments of the per-seed RAD-DINO effect HB_alignf minus C7t_alignf (Pearson over the 20 seeds; B, C2 and C3 use the same 20 splits)', '',
              cm.loc[bc, bc].round(2).to_string(), '',
              f'Mean correlation between the six C3 labels: {off3:.2f}; B q 4-12 with C2 n=400: {cm.loc["B q 4-12", "C2 n=400"]:.2f}, with C2 n=600: {cm.loc["B q 4-12", "C2 n=600"]:.2f}.', '']
    open(os.path.join(HERE, 'h2_summary.md'), 'w').write('\n'.join(L))
    print(f'wrote h2_contrasts.csv ({len(t)} rows) and h2_summary.md')
else:
    print('no parts_c7m results yet')

# =============================================================================================== E1
E = []
files = sorted(glob.glob(os.path.join(HERE, 'parts_ext', 'res_*.csv')))
if files:
    ext = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ext['label'] = ext.label.astype(str)
    st = old[(old.label == 'insurance') & (old.ntrain >= 1800) & old.method.isin(['pqk_cv', 'rbf_cv'])][KEY + ['method', 'auc', 'detail']]
    # pipeline check: the recomputed pick and its test AUC against the stored ones
    a_ = ext[ext.method == 'pqk_cv_again'][KEY + ['auc', 'detail']].merge(st[st.method == 'pqk_cv'][KEY + ['auc', 'detail']], on=KEY, suffixes=('_again', '_stored'))
    same_pick = [(json.loads(x)['scale'], json.loads(x)['mult']) == tuple(json.loads(y)['pqk_cv']) for x, y in zip(a_.detail_again, a_.detail_stored)]
    dd = (a_.auc_again - a_.auc_stored).abs()
    E += ['## Pipeline check: the recomputed pqk_cv against the stored one', '',
          f'{len(a_)} runs in common; the pick (angle scale, gamma multiplier) is identical in {int(np.sum(same_pick))} of {len(a_)}; largest absolute test-AUC difference {dd.max():.5f}, mean {dd.mean():.6f}; '
          f'runs above 1e-3: {int((dd > 1e-3).sum())}; among the runs with an identical pick: largest {dd[np.array(same_pick)].max():.5f}.', '']
    print(E[-1])
    # picks
    x = ext[ext.method == 'pqk_cv_ext'].copy()
    dj = x.detail.map(json.loads)
    x['changed'] = [d['changed'] for d in dj]
    x['at_new_edge'] = [d['at_new_edge'] for d in dj]
    x['regime'] = np.where(x.q <= 12, 'q 4-12', 'q 64-256')
    sh = x.groupby(['regime', 'model']).agg(runs=('seed', 'size'), changed=('changed', 'mean'), at_new_edge=('at_new_edge', 'mean')).reset_index()
    sh['changed'] = (100 * sh.changed).round(0)
    sh['at_new_edge'] = (100 * sh.at_new_edge).round(0)
    E += ['## Share of runs (percent) in which the extended grid changed the pick, and in which the pick sits at the new smallest scale', '', sh.to_string(index=False), '']
    print(E[-1])
    # contrasts
    wide = pd.concat([ext[ext.method.isin(['pqk_cv_again', 'pqk_cv_ext'])][KEY + ['method', 'auc']], st[['model', 'label', 'ntrain', 'draw', 'q', 'seed', 'method', 'auc']]], ignore_index=True)
    wide['method'] = wide.method.where(~wide.method.isin(['pqk_cv']), 'pqk_cv_stored')
    wide = wide.pivot_table(index=KEY, columns='method', values='auc').dropna(subset=['pqk_cv_again', 'pqk_cv_ext', 'pqk_cv_stored', 'rbf_cv'])
    rows = []
    for regime, qs in (('q 4-12', [4, 8, 12]), ('q 64-256', [64, 128, 256])):
        for mdl in MODELS:
            sub = wide[(wide.index.get_level_values('model') == mdl) & wide.index.get_level_values('q').isin(qs)]
            if not len(sub):
                continue
            for a, b in (('pqk_cv_ext', 'pqk_cv_again'), ('pqk_cv_ext', 'rbf_cv'), ('pqk_cv_again', 'rbf_cv'), ('pqk_cv_stored', 'rbf_cv'), ('pqk_cv_ext', 'pqk_cv_stored')):
                rows.append(dict(regime=regime, a=a, b=b, metric='auc', model=mdl, **contrast(sub, a, b)))
    te = pd.DataFrame(rows)
    te['p_holm'] = holm(te.p.values)
    te.to_csv(os.path.join(HERE, 'e1_contrasts.csv'), index=False)
    E += ['## Contrasts (AUC; per-seed mean over the q cells of the regime; exact sign-flip; Holm over this table)', '', md(te, ['regime', 'a', 'b', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm']), '']
    key = te[(te.a == 'pqk_cv_ext') & (te.b == 'rbf_cv')]
    over = key[key.mean_delta > 0.002]
    verdict = ('the statements that the tuned projected kernel is not ahead of the tuned RBF are rewritten with the extended-grid values (a cell is above +0.002: ' +
               ', '.join(f'{r.regime} {r.model} {r.mean_delta:+.4f}' for r in over.itertuples()) + ')') if len(over) else 'the statements stand; the extended-grid values are quoted next to the original ones'
    E += ['## Decision rule of RUNBOOK.md row E1, applied mechanically', '',
          f'pqk_cv_ext minus rbf_cv by regime and encoder: {key.sort_values(["regime", "model"]).mean_delta.round(4).tolist()} (largest {key.mean_delta.max():+.4f}); verdict: **{verdict}**.', '']
    print(E[-1])
    open(os.path.join(HERE, 'e1_summary.md'), 'w').write('\n'.join(E))
    print(f'wrote e1_contrasts.csv ({len(te)} rows) and e1_summary.md')
else:
    print('no parts_ext results yet')
