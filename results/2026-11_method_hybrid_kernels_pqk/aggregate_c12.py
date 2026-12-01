#!/usr/bin/env python
"""
aggregate_c12.py -- control H1 of issue #60 (RUNBOOK.md): the hybrid set HB (stored in parts_b/) against the twelve-member classical set C12 and against the matched set C7t (both from parts_c12/).
Contrasts: per-seed mean over the q cells present (and, for the pooled label row, over the labels) of the AUC difference; exact two-sided paired sign-flip over the seeds; 90 percent bootstrap
interval; wins; Holm within each table (group). Also checks the pipeline: the recomputed rbf_cv and C7t_* must reproduce the stored values.
Writes c12_contrasts.csv and c12_summary.md. Aggregates only (PhysioNet DUA).
"""
import glob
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


new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_c12', 'res_*.csv')))], ignore_index=True)
new['label'] = new.label.astype(str)
old = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
old['label'] = old.label.astype(str)
old = old[(old.planted == 'none') & (old.draw == 0)]
L = []

# ---- pipeline check: the recomputed rbf_cv and C7t_* against the stored values
mm = ['rbf_cv'] + [f'C7t_{r}' for r in RULES]
chk = old[old.method.isin(mm)][KEY + ['method', 'auc']].merge(new[new.method.isin(mm)][KEY + ['method', 'auc']], on=KEY + ['method'], suffixes=('_stored', '_again'))
dd = (chk.auc_stored - chk.auc_again).abs()
L += ['## Pipeline check: recomputed rbf_cv and C7t_* against the stored values', '',
      f'{len(chk)} (cell, seed, method) rows in common; largest absolute AUC difference {dd.max():.5f}, mean {dd.mean():.6f}; rows above 1e-3: {int((dd > 1e-3).sum())}; by method (largest difference): ' +
      ', '.join(f'{m} {dd[chk.method == m].max():.5f}' for m in mm), '']
print(L[-1])

# ---- wide table: HB_* from the stored results, C7t_* and C12_* from the control
hb = old[old.method.str.startswith('HB_')][KEY + ['method', 'auc']]
ct = new[new.method.str.startswith(('C7t_', 'C12_'))][KEY + ['method', 'auc']]
wide = pd.concat([hb, ct], ignore_index=True).pivot_table(index=KEY, columns='method', values='auc')
need = [f'{s}_{r}' for s in ('HB', 'C7t', 'C12') for r in RULES]
wide = wide.dropna(subset=need)
print('cells x seeds with all methods:', len(wide))

rows = []


def contrast(sub, a, b):
    """sub: wide table of one encoder (and one cell group); per-seed mean over the q cells (and labels) present"""
    d = (sub[a] - sub[b]).groupby(level='seed').mean().dropna()
    lo, hi = ci90(d.values)
    return dict(n_seeds=len(d), mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=signflip(d.values))


def add_group(group, subset, sub_by_model):
    for r in RULES:
        for a, b in ((f'HB_{r}', f'C12_{r}'), (f'HB_{r}', f'C7t_{r}'), (f'C12_{r}', f'C7t_{r}')):
            for mdl in MODELS:
                sub = sub_by_model[mdl]
                if len(sub):
                    rows.append(dict(group=group, subset=subset, a=a, b=b, metric='auc', model=mdl, **contrast(sub, a, b)))


idx = wide.index
main = wide[(idx.get_level_values('label') == 'insurance') & (idx.get_level_values('ntrain') >= 1800)]
for regime, qs in (('q 4-12', [4, 8, 12]), ('q 64-256', [64, 128, 256])):
    add_group('B', regime, {m: main[(main.index.get_level_values('model') == m) & main.index.get_level_values('q').isin(qs)] for m in MODELS})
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
t.to_csv(os.path.join(HERE, 'c12_contrasts.csv'), index=False)


def md(df, cols):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f'{r[c]:+.4f}' if c in ('mean_delta', 'lo90', 'hi90') else (f'{r[c]:.4f}' if isinstance(r[c], float) else str(r[c])) for c in cols) + ' |')
    return '\n'.join(out)


L += ['## Contrasts (AUC; Holm within each group; the C3 row "all six labels" is the per-seed mean over labels and q)', '',
      md(t, ['group', 'subset', 'a', 'b', 'model', 'n_seeds', 'mean_delta', 'lo90', 'hi90', 'wins', 'p', 'p_holm']), '']

# ---- the decision rule written in RUNBOOK.md before the run
al = t[(t.metric == 'auc') & (t.a == 'HB_alignf') & (t.b == 'C12_alignf')]
main4 = al[al.group == 'B']
c3r = al[(al.group == 'C3') & (al.subset == 'all six labels') & (al.model == 'rad-dino')].mean_delta.iloc[0]
c3_labels = al[(al.group == 'C3') & (al.subset != 'all six labels') & (al.model == 'rad-dino')].mean_delta
within = bool((main4.mean_delta.abs() <= 0.001).all())
positive = bool((main4.mean_delta > 0).all())
if within and c3r < 0.001:
    verdict = 'attributed to width flexibility (HB minus C12 is within +-0.001 on the main label and the C3 RAD-DINO mean is below 0.001)'
elif c3r >= 0.002 and positive:
    verdict = 'not explained by width flexibility (the C3 RAD-DINO mean stays at 0.002 or more and the four main-label cells stay positive)'
else:
    verdict = 'unresolved (between the two pre-specified outcomes)'
L += ['## Decision rule of RUNBOOK.md row H1, applied mechanically', '',
      f'HB_alignf minus C12_alignf on the main label (q 4-12 and q 64-256, MedSigLIP and RAD-DINO): {main4.sort_values(["subset", "model"]).mean_delta.round(4).tolist()}; '
      f'C3 RAD-DINO mean over the six labels: {c3r:+.4f} (per label: {c3_labels.round(4).tolist()}). Verdict: **{verdict}**.', '']
print(L[-1])
open(os.path.join(HERE, 'c12_summary.md'), 'w').write('\n'.join(L))
print(f'wrote c12_contrasts.csv ({len(t)} rows) and c12_summary.md')
