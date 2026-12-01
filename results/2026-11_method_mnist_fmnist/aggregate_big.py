"""R5b part B: aggregate raw_big/ -> big_all_results.csv, big_comparison.csv, big_summary.md; applies the pre-registered readings 3 and 4 of README.md section R5b mechanically.
Same statistics as aggregate.py (paired over seeds, exact sign-flip, Holm within each (protocol, qsvm variant, baseline, metric) family)."""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from qml_exact.stats import signflip_p

files = sorted(glob.glob(os.path.join(HERE, 'raw_big', '*_s*_results.csv')))
res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
res.to_csv(os.path.join(HERE, 'big_all_results.csv'), index=False)
CELL = ['protocol', 'task', 'N', 'q', 'band']
QV, BASE = ['qsvm_b1', 'qsvm_bw', 'qsvm_b1_cvC'], ['linear', 'rbf', 'rbf_cv', 'logreg']


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


piv = res.pivot_table(index=CELL + ['seed'], columns='classifier', values='acc')
rows = []
for cell, g in piv.groupby(level=CELL):
    g = g.droplevel(CELL).sort_index()
    for qv in QV:
        if qv not in g or g[qv].isna().any():
            continue
        for b in BASE:
            if b not in g or len(g) < 10:
                continue
            a, bb = g[qv].values, g[b].values
            pb, p2 = signflip_p(a, bb)
            pw, _ = signflip_p(bb, a)
            rows.append(dict(zip(CELL, cell), metric='acc', qsvm=qv, baseline=b, n_seeds=len(a), mean_qsvm=a.mean(), mean_base=bb.mean(), delta=float((a - bb).mean()),
                             wins=int((a > bb).sum()), ties=int((a == bb).sum()), losses=int((a < bb).sum()), p_better=pb, p_worse=pw, p_two=p2))
cmp_ = pd.DataFrame(rows)
for c in ['p_better', 'p_worse']:
    cmp_['holm_' + c[2:]] = np.nan
    for _, g in cmp_.groupby(['protocol', 'qsvm', 'baseline', 'metric']):
        cmp_.loc[g.index, 'holm_' + c[2:]] = holm(g[c].values)
cmp_.to_csv(os.path.join(HERE, 'big_comparison.csv'), index=False)


def md(df, fmt='{:.4f}'):
    cols = list(df.columns)
    L = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        L.append('| ' + ' | '.join(fmt.format(v) if isinstance(v, float) else str(v) for v in r.values) + ' |')
    return L


S = ['# R5b part B summary: MNIST and Fashion-MNIST at the NVIDIA paper qubit range (exact matrix-product-state kernel, q = 32 to 784, 10 seeds)', '',
     f'Raw files: {len(files)} (expected 80). Seeds per cell: {res.groupby(CELL).seed.nunique().min()} to {res.groupby(CELL).seed.nunique().max()}.', '']
# ---- pre-registered readings 3 and 4
r3 = cmp_[(cmp_.protocol == 'fair') & (cmp_.baseline == 'rbf_cv') & cmp_.qsvm.isin(['qsvm_b1', 'qsvm_bw']) & (cmp_.q >= 32)]
n3, s3 = len(r3), int((r3.holm_better < 0.05).sum())
ahead = int((r3.delta > 0).sum())
conc = res[res.classifier.isin(['qsvm_b1', 'qsvm_bw']) & res.conc.notna()].groupby(['classifier', 'q']).conc.mean().unstack('classifier')
c1 = conc['qsvm_b1'] if 'qsvm_b1' in conc else pd.Series(dtype=float)
r4 = bool((c1[c1.index >= 128] > 0.5).any()) if len(c1) else False
S += ['## Pre-registered readings applied mechanically', '',
      f'**Reading 3: "outperforms classical SVMs" {"extends" if n3 and s3 >= n3 / 2 else "does not extend"} to the large-q range: the QSVM (qsvm_b1 and qsvm_bw counted separately) is ahead of the cross-validated RBF with Holm p below 0.05 in {s3} of {n3} cells of the fair protocol with q >= 32 (ahead on the mean in {ahead}); with ten seeds this reading cannot return "extends" (smallest corrected p 0.156), so it is not evidence: see the correction below and big_pooled.csv.**', '',
      f'**Reading 4: concentration {"limits" if r4 else "does not limit"} the unscaled kernel at large q: the share of off-diagonal training-Gram entries below 1e-3 for angle factor 1 is above 0.5 at some q >= 128: {r4}.**', '',
      'Share of off-diagonal training-Gram entries below 1e-3 (mean over runs):', ''] + md(conc.reset_index(), '{:.3f}') + ['']
for proto in ['their', 'fair']:
    for band in ['A', 'B']:
        S += ['', f'## {proto}, band {band}: mean accuracy over 10 seeds', '']
        d = res[(res.protocol == proto) & (res.band == band)].groupby(['task', 'N', 'q', 'classifier']).acc.mean().unstack('classifier')
        d = d[[c for c in ['qsvm_b1', 'qsvm_bw', 'qsvm_b1_cvC', 'linear', 'rbf', 'rbf_cv', 'logreg'] if c in d]].reset_index()
        S += md(d)
S += ['', '## Win counts (QSVM mean accuracy above baseline) and Holm-significant counts, accuracy', '']
t = cmp_.groupby(['protocol', 'band', 'qsvm', 'baseline']).apply(lambda g: pd.Series(dict(cells=len(g), W=int((g.delta > 0).sum()), L=int((g.delta < 0).sum()), T=int((g.delta == 0).sum()),
                                                                                       sigW=int((g.holm_better < 0.05).sum()), sigL=int((g.holm_worse < 0.05).sum()), mean_delta=g.delta.mean()))).reset_index()
S += md(t)
# ---- correction of 4 Nov 2026 (independent review): reading 3 as registered cannot return "extends" (ten seeds: smallest exact p 1/1024; Holm family of 160 cells: smallest adjusted p 0.156),
# so the decision rests on pooled per-seed contrasts: mean over tasks and sizes within a seed, paired over the ten seeds, exact one-sided sign-flip p (no multiplicity correction needed for the direction "behind")
fam_size = int(cmp_[(cmp_.protocol == 'fair') & (cmp_.qsvm == 'qsvm_b1') & (cmp_.baseline == 'rbf_cv')].shape[0])
rowsP = []
for (band, q), g in res[(res.protocol == 'fair') & (res.q >= 32)].groupby(['band', 'q']):
    P = g.pivot_table(index='seed', columns='classifier', values='acc', aggfunc='mean')
    for qv in QV:
        if qv in P and 'rbf_cv' in P and len(P) == 10:
            d = (P[qv] - P['rbf_cv']).values
            rowsP.append(dict(band=band, q=int(q), qsvm=qv, n_seeds=10, mean_diff=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                              p_better=signflip_p(P[qv].values, P['rbf_cv'].values)[0], p_worse=signflip_p(P['rbf_cv'].values, P[qv].values)[0]))
PL = pd.DataFrame(rowsP)
PL.to_csv(os.path.join(HERE, 'big_pooled.csv'), index=False)
S += ['', '## Correction of 4 Nov 2026 (independent review): the power of reading 3 and the pooled per-seed contrasts', '',
      f'Reading 3 as registered counts cells with Holm p below 0.05. With ten seeds the smallest attainable exact sign-flip p is 1/1024 = 0.00098 and the Holm family has {fam_size} cells, so the smallest attainable adjusted p is {fam_size / 1024:.3f}: the reading can never return "extends", and "0 of 320 cells" is a property of the test, not evidence. The decision rests on the pooled contrasts below (accuracy, fair protocol, mean over the eight tasks and two sizes within a seed, paired over the ten seeds, exact one-sided sign-flip p; QSVM minus cross-validated RBF).', '']
S += md(PL.assign(mean_diff=PL.mean_diff.round(4), p_better=PL.p_better.round(4), p_worse=PL.p_worse.round(4)), '{:.4f}')
S += ['', f'In {int((PL.wins == 0).sum())} of {len(PL)} (band, q, QSVM variant) combinations the QSVM trails the cross-validated RBF in all ten seeds; it is ahead in more than five seeds in {int((PL.wins > 5).sum())}. The QSVM runs at C = 1 (or, in qsvm_b1_cvC, with C chosen by cross-validation) at a fixed angle scale or the bandwidth rule, the RBF has its two parameters tuned over a grid.']
open(os.path.join(HERE, 'big_summary.md'), 'w').write('\n'.join(S) + '\n')
print('\n'.join(S[:14]))
