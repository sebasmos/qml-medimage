"""Follow-up A, secondary: the same selection rule on quantum or hybrid sets against the classical-only set of the same size (stage 1), per encoder, 20 seeds. Aggregates only."""
import glob
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(7)
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts', 'res_*.csv')))], ignore_index=True)


def signflip(d):
    d = np.asarray(d, float); m = len(d); obs = abs(d.mean()); hits = 0
    for st in range(0, 2 ** m, 2 ** 17):
        idx = np.arange(st, min(st + 2 ** 17, 2 ** m))
        s = (((idx[:, None] >> np.arange(m)) & 1) * 2 - 1).astype(np.int8)
        hits += int((np.abs((s * d).mean(axis=1)) >= obs - 1e-15).sum())
    return hits / 2 ** m


def per_seed(metric, a, b, model, seeds):
    out = {}
    for (m, q), g in df[df.model == model].groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values=metric).sort_index()
        for s in seeds:
            out.setdefault(s, []).append(piv.loc[s, a] - piv.loc[s, b])
    return np.array([np.mean(out[s]) for s in seeds])


rows = []
for a, b in [('Q8_cv_select', 'C_cv_select'), ('H_cv_select', 'C_cv_select'), ('H_cka_weight', 'C_cka_weight'), ('Q8_avg', 'C_avg'), ('H_avg', 'C_avg'), ('Q8_cka_select', 'C_cka_select'), ('H_cka_select', 'C_cka_select')]:
    for model in sorted(df.model.unique()):
        for view, seeds in (('seeds 10-19', range(10, 20)), ('all 20', range(20))):
            d = per_seed('f1', a, b, model, list(seeds)); da = per_seed('auc', a, b, model, list(seeds))
            bs = d[rng.randint(0, len(d), size=(20000, len(d)))].mean(axis=1)
            rows.append(dict(contrast=f'{a} minus {b}', model=model, view=view, dF1=d.mean(), lo=np.percentile(bs, 5), hi=np.percentile(bs, 95), wins=int((d > 0).sum()), n=len(d), p=signflip(d), dAUC=da.mean()))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(HERE, 'samerule_stage1.csv'), index=False)
lines = ['| contrast | encoder | seeds | mean dF1 | 90% CI | wins | p (exact) | mean dAUC |', '|---|---|---|---|---|---|---|---|']
for _, x in r.iterrows():
    lines.append(f'| {x.contrast} | {x.model} | {x.view} | {x.dF1:+.4f} | [{x.lo:+.4f}, {x.hi:+.4f}] | {x.wins}/{x.n} | {x.p:.4f} | {x.dAUC:+.4f} |')
open(os.path.join(HERE, 'samerule_stage1.md'), 'w').write('\n'.join(lines))
print('\n'.join(l for l in lines if 'all 20' in l or l.startswith('|---') or l.startswith('| contrast')))
