#!/usr/bin/env python
"""analyze_confirmatory.py -- follow-up A of issue #60, exactly as pre-registered in README.md ('Follow-up A') and prereg_confirmatory.json.
Bars and candidates were fixed from seeds 0 to 9; the confirmatory test uses seeds 10 to 19; a secondary view pools all 20 seeds.
Aggregates only."""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PRE = json.load(open(os.path.join(HERE, 'prereg_confirmatory.json')))
rng = np.random.RandomState(42)


def load(stage):
    d = 'parts' if stage == 'stage1' else 'parts_scale'
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, d, 'res_*.csv')))], ignore_index=True)


def signflip_exact(d):
    d = np.asarray(d, float)
    m = len(d)
    obs = abs(d.mean())
    total, hits = 0, 0
    for start in range(0, 2 ** m, 2 ** 17):
        idx = np.arange(start, min(start + 2 ** 17, 2 ** m))
        signs = (((idx[:, None] >> np.arange(m)) & 1) * 2 - 1).astype(np.int8)
        hits += int((np.abs((signs * d).mean(axis=1)) >= obs - 1e-15).sum())
        total += len(idx)
    return hits / total


def boot_ci(d, lo=5, hi=95, n=20000):
    d = np.asarray(d, float)
    b = d[rng.randint(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.percentile(b, lo)), float(np.percentile(b, hi))


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def per_seed_deltas(df, stage, cand, model, seeds, metric='f1'):
    """per-seed mean over the q cells of (candidate - the pre-registered bar method of that cell)"""
    bars = PRE[stage]['bar_method_per_cell']
    out = {}
    for (m, q), g in df[df.model == model].groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values=metric).sort_index()
        d = piv[cand] - piv[bars[f'{m}|{q}']]
        for s in seeds:
            out.setdefault(s, []).append(d.loc[s])
    return np.array([np.mean(out[s]) for s in seeds])


L = ['# Follow-up A: confirmatory result (seeds 10 to 19) and 20-seed view', '',
     'Bar method per cell and the three candidates per stage were fixed from seeds 0 to 9 (`prereg_confirmatory.json`). Test statistic: per encoder, the per-seed mean over the three q cells of (candidate minus bar), two-sided exact paired sign-flip over the seeds, Holm over the 6 tests of the stage; equivalence read from the 90 percent bootstrap CI.', '']
allrows = []
for stage in ('stage1', 'stage2'):
    df = load(stage)
    cands = PRE[stage]['candidates_top3_by_pooled_delta_seeds_0_9']
    L += [f'## {stage}: candidates {", ".join(cands)}', '']
    for view, seeds in (('confirmatory, seeds 10-19', list(range(10, 20))), ('exploratory, all 20 seeds', list(range(0, 20)))):
        rows = []
        for cand in cands:
            for model in sorted(df.model.unique()):
                d = per_seed_deltas(df, stage, cand, model, seeds)
                lo, hi = boot_ci(d)
                rows.append(dict(stage=stage, view=view, candidate=cand, model=model, n_seeds=len(seeds), mean_delta=d.mean(), ci90_lo=lo, ci90_hi=hi, wins=int((d > 0).sum()), p_signflip=signflip_exact(d),
                                 within_001=bool(lo > -0.01 and hi < 0.01), within_002=bool(lo > -0.02 and hi < 0.02)))
        r = pd.DataFrame(rows)
        r['p_holm'] = holm(r.p_signflip.values)
        allrows.append(r)
        L += [f'### {view}', '', '| candidate | encoder | mean delta F1 | 90% CI | wins | p (exact sign-flip) | Holm p | CI inside +-0.01 | inside +-0.02 |', '|---|---|---|---|---|---|---|---|---|']
        for _, x in r.iterrows():
            L.append(f'| {x.candidate} | {x.model} | {x.mean_delta:+.4f} | [{x.ci90_lo:+.4f}, {x.ci90_hi:+.4f}] | {x.wins}/{x.n_seeds} | {x.p_signflip:.4f} | {x.p_holm:.3f} | {"yes" if x.within_001 else "no"} | {"yes" if x.within_002 else "no"} |')
        L.append('')
    # AUC view (all 20 seeds): same statistic on AUC
    rows = []
    for cand in cands:
        for model in sorted(df.model.unique()):
            d = per_seed_deltas(df, stage, cand, model, list(range(0, 20)), metric='auc')
            lo, hi = boot_ci(d)
            rows.append((cand, model, d.mean(), lo, hi, int((d > 0).sum())))
    L += ['### AUC (all 20 seeds; same bar methods, so the bar is the best-F1 classical method, not the best-AUC one)', '', '| candidate | encoder | mean delta AUC | 90% CI | wins |', '|---|---|---|---|---|']
    L += [f'| {c} | {m} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {w}/20 |' for c, m, d, lo, hi, w in rows]
    L.append('')
pd.concat(allrows).to_csv(os.path.join(HERE, 'confirmatory_tests.csv'), index=False)
open(os.path.join(HERE, 'confirmatory_summary.md'), 'w').write('\n'.join(L))
print('\n'.join(L))
