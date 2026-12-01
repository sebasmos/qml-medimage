#!/usr/bin/env python
"""aggregate_l56b.py -- reading of RUNBOOK row L56b (fixed before any run). Aggregates only; the per-row scores are read from ~/orcd/pool/data_private/l56b_scores/ and never copied."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PRIVATE = os.path.expanduser('~/orcd/pool/data_private/l56b_scores')
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12, 64, 128]
REG = {'small(4,8,12)': [4, 8, 12], 'q64': [64], 'q128': [128]}
R = 2000
PAIRS = [('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('HB_alignf', 'C7t_alignf')]


def wauc(y, s, Wt):
    o = np.argsort(s, kind='mergesort')
    yo = y[o]
    Wo = Wt[:, o]
    wp, wn = Wo * (yo == 1), Wo * (yo == 0)
    cn = np.cumsum(wn, axis=1)
    return (wp * cn).sum(1) / np.maximum(wp.sum(1) * wn.sum(1), 1e-12)


def load(arm):
    fs = sorted(glob.glob(os.path.join(HERE, f'parts_l56b_{arm}', 'res_*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def prim(df, m):
    x = df[df.method == m]
    return x.auc_Ccv if m in ('pqk_cv', 'rbf_cv', 'fid_cv') else x.auc


def boot(arm):
    """cell -> (point estimate, bootstrap array) per contrast, patient-clustered."""
    rng = np.random.RandomState(0)
    out = {}
    for m in ENC:
        files = sorted(glob.glob(os.path.join(PRIVATE, f'{arm}_{m}_q*_s*.npz')))
        S = {}
        for f in files:
            b = os.path.basename(f)[len(arm) + len(m) + 3:-4]
            q, s = b.split('_s')
            S[(int(q), int(s))] = dict(np.load(f, allow_pickle=True))
        if not S:
            continue
        subj = sorted({x for d in S.values() for x in d['subject']})
        idx = {x: i for i, x in enumerate(subj)}
        C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R).astype(np.float64)
        per = {}
        for (q, s), d in S.items():
            Wt = C[:, np.array([idx[x] for x in d['subject']])]
            for me in {x for p in PAIRS for x in p}:
                per[(q, s, me)] = (wauc(d['y'], d['dec_' + me], Wt), float(wauc(d['y'], d['dec_' + me], np.ones((1, len(d['y']))))[0]))
        for rg, qs in REG.items():
            for a, b in PAIRS:
                seeds = sorted({s for (q, s) in S if q in qs})
                bd, pt = [], []
                for s in seeds:
                    if not all((q, s, a) in per for q in qs):
                        continue
                    bd.append(np.mean([per[(q, s, a)][0] - per[(q, s, b)][0] for q in qs], axis=0))
                    pt.append(np.mean([per[(q, s, a)][1] - per[(q, s, b)][1] for q in qs]))
                if bd:
                    out[(m, rg, a, b)] = (float(np.mean(pt)), len(bd), np.mean(bd, axis=0))
    return out


def main():
    arms = {a: load(a) for a in ('fair', 'null')}
    L = ['# L56b summary: the PLS arm rerun fairly (reading of RUNBOOK row L56b)', '']
    rows, valid = [], {}
    for arm, df in arms.items():
        n = len(df[df.method == 'pqk_cv']) if len(df) else 0
        ok = bool(n == 200 and np.isfinite(df.auc).all() and np.isfinite(df.cv_auc.dropna()).all())
        leak_ok = True
        if n:
            for m in ENC:
                for rg, qs in REG.items():
                    for me in ('rbf_cv', 'pqk_cv'):
                        x = df[(df.model == m) & df.q.isin(qs) & (df.method == me)]
                        gap = float((x.cv_auc - x.auc_Ccv).mean())
                        rows.append(dict(arm=arm, model=m, regime=rg, method=me, runs=len(x), cv_minus_test=gap, test_auc=float(x.auc_Ccv.mean())))
                        leak_ok &= abs(gap) <= 0.05
        valid[arm] = (n, ok, leak_ok)
        L.append(f'Arm {arm}: {n} of 200 runs; complete and finite: {ok}; |mean(inner-CV AUC minus test AUC)| at most 0.05 in every cell for rbf_cv and pqk_cv: {leak_ok}.')
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'l56b_leakcheck.csv'), index=False)
    B = {arm: boot(arm) for arm in arms}
    cells = []
    for arm in arms:
        for (m, rg, a, b), (est, ns, dist) in sorted(B[arm].items()):
            lo, hi = float(np.percentile(dist, 5)), float(np.percentile(dist, 95))
            cells.append(dict(arm=arm, model=m, regime=rg, contrast=f'{a} minus {b}', seeds=ns, estimate=est, lo90=lo, hi90=hi,
                              cls='above 0' if lo > 0 else 'below 0' if hi < 0 else 'contains 0'))
    T = pd.DataFrame(cells)
    T.to_csv(os.path.join(HERE, 'l56b_cells.csv'), index=False)
    main_c = 'pqk_cv minus rbf_cv'
    A = int(((T.arm == 'fair') & (T.contrast == main_c) & (T.cls == 'above 0')).sum()) if len(T) else 0
    N = int(((T.arm == 'null') & (T.contrast == main_c) & (T.cls != 'contains 0')).sum()) if len(T) else 0
    vr = all(valid[a][0] == 200 and valid[a][1] and valid[a][2] for a in arms)
    if not vr:
        word = 'inconclusive (an arm fails VR-b)'
    elif A >= 4 and N <= 1:
        word = 'the gap is real'
    elif A <= 1 or (A >= 4 and N >= 2):
        word = 'artefact'
    else:
        word = 'inconclusive'
    L += ['', f'**Reading: {word}.** A = {A} of 6 cells of the fair arm with the 90 percent clustered interval of pqk_cv minus rbf_cv entirely above 0; N = {N} of 6 cells of the null arm with an interval excluding 0.', '',
          '| arm | encoder | cell | contrast | seeds | mean | 90% clustered interval | class |', '|---|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        L.append(f'| {r.arm} | {r.model} | {r.regime} | {r.contrast} | {r.seeds} | {r.estimate:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {r.cls} |')
    # AUC levels
    L += ['', 'Mean test AUC (primary: tuned C for the singles, C = 1 for the sets), per arm and cell:', '', '| arm | encoder | cell | pqk_cv | rbf_cv | fid_cv | HB_alignf | C7t_alignf |', '|---|---|---|---|---|---|---|---|']
    for arm, df in arms.items():
        if not len(df):
            continue
        for m in ENC:
            for rg, qs in REG.items():
                x = df[(df.model == m) & df.q.isin(qs)]
                L.append(f'| {arm} | {m} | {rg} | ' + ' | '.join(f'{prim(x, me).mean():.4f}' for me in ('pqk_cv', 'rbf_cv', 'fid_cv', 'HB_alignf', 'C7t_alignf')) + ' |')
    L += ['', 'Inner-CV AUC minus test AUC (leak check):', '', '| arm | encoder | cell | method | runs | cv minus test | test AUC |', '|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['arm']} | {r['model']} | {r['regime']} | {r['method']} | {r['runs']} | {r['cv_minus_test']:+.4f} | {r['test_auc']:.4f} |")
    open(os.path.join(HERE, 'l56b_summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:8]))


if __name__ == '__main__':
    main()
