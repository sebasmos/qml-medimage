#!/usr/bin/env python
"""aggregate_l56c.py -- reading of RUNBOOK row L56c (fixed before any run). Aggregates only; per-row scores are read from ~/orcd/pool/data_private/ and never copied."""
import glob
import os

import numpy as np
import pandas as pd

import aggregate_l56b as A56

HERE = A56.HERE
ENC, REG = A56.ENC, A56.REG
SC_B = os.path.expanduser('~/orcd/pool/data_private/l56b_scores')
SC_C = os.path.expanduser('~/orcd/pool/data_private/l56c_scores')
ARMS = [('rand', 'A random orthogonal'), ('pca', 'B PCA nested'), ('pls', 'C PLS (L56b fair, stored)')]
CLASSICAL = ['rbf_cv', 'bar_cvsel', 'rbf_scale', 'linear', 'lr', 'lr_full', 'gb', 'rf']
MAIN = 'pqk_cv minus rbf_cv'


def load(arm):
    if arm == 'pls':
        fs = sorted(glob.glob(os.path.join(HERE, 'parts_l56b_fair', 'res_*.csv')))
    else:
        fs = sorted(glob.glob(os.path.join(HERE, f'parts_l56c_{arm}', 'res_*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def best_classical():
    out = {}
    for m in ENC:
        for rg, qs in REG.items():
            vals = {c: [] for c in CLASSICAL}
            for q in qs:
                for s in range(20):
                    f = os.path.join(HERE, 'parts_b', f'res_{m}_q{q}_insurance_none_n0_d0_s{s}.csv')
                    d = pd.read_csv(f)
                    for c in CLASSICAL:
                        x = d[d.method == c]
                        if len(x):
                            v = x.auc_Ccv.iloc[0] if c == 'rbf_cv' else x.auc.iloc[0]
                            vals[c].append(float(v))
            means = {c: float(np.mean(v)) for c, v in vals.items() if v}
            c = max(means, key=means.get)
            out[(m, rg)] = (means[c], c)
    return out


def main():
    dfs = {a: load(a) for a, _ in ARMS}
    L = ['# L56c summary: is the projected-kernel lead tied to the supervised projection or to the bounded feature map (reading of RUNBOOK row L56c)', '']
    valid, leak = {}, []
    for a, name in ARMS[:2]:
        df = dfs[a]
        n = len(df[df.method == 'pqk_cv']) if len(df) else 0
        ok = bool(n == 200 and np.isfinite(df.auc).all() and np.isfinite(df.cv_auc.dropna()).all())
        leak_ok = True
        for m in ENC:
            for rg, qs in REG.items():
                for me in ('rbf_cv', 'pqk_cv'):
                    x = df[(df.model == m) & df.q.isin(qs) & (df.method == me)]
                    gap = float((x.cv_auc - x.auc_Ccv).mean())
                    leak.append(dict(arm=a, model=m, regime=rg, method=me, runs=len(x), cv_minus_test=gap, test_auc=float(x.auc_Ccv.mean())))
                    leak_ok &= abs(gap) <= 0.05
        valid[a] = (n, ok, leak_ok)
        L.append(f'Arm {name}: {n} of 200 runs; complete and finite: {ok}; |mean(inner-CV AUC minus test AUC)| at most 0.05 in every cell for rbf_cv and pqk_cv: {leak_ok}.')
    pd.DataFrame(leak).to_csv(os.path.join(HERE, 'l56c_leakcheck.csv'), index=False)
    cells = []
    for a, _ in ARMS:
        A56.PRIVATE = SC_B if a == 'pls' else SC_C
        B = A56.boot('fair' if a == 'pls' else a)
        for (m, rg, x, y), (est, ns, dist) in sorted(B.items()):
            lo, hi = float(np.percentile(dist, 5)), float(np.percentile(dist, 95))
            cells.append(dict(arm=a, model=m, regime=rg, contrast=f'{x} minus {y}', seeds=ns, estimate=est, lo90=lo, hi90=hi, cls='above 0' if lo > 0 else 'below 0' if hi < 0 else 'contains 0'))
    T = pd.DataFrame(cells)
    T.to_csv(os.path.join(HERE, 'l56c_cells.csv'), index=False)
    cnt = {a: int(((T.arm == a) & (T.contrast == MAIN) & (T.cls == 'above 0')).sum()) for a, _ in ARMS}
    ar = cnt['rand']
    if not (valid['rand'][0] == 200 and valid['rand'][1] and valid['rand'][2]):
        word = 'inconclusive (arm A fails VR-c)'
    elif ar >= 4:
        word = 'the lead is tied to the feature map (not the supervision)'
    elif ar <= 1:
        word = 'the lead is tied to the supervised projection'
    else:
        word = 'mixed'
    L += ['', f'**Reading: {word}.** A_rand = {ar} of 6 cells of arm A with the 90 percent clustered interval of pqk_cv minus rbf_cv entirely above 0. Reported only: arm B {cnt["pca"]} of 6, arm C (stored L56b fair) {cnt["pls"]} of 6.', '',
          '| arm | encoder | cell | contrast | seeds | mean | 90% clustered interval | class |', '|---|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        L.append(f'| {r.arm} | {r.model} | {r.regime} | {r.contrast} | {r.seeds} | {r.estimate:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {r.cls} |')
    # out-of-range shares
    oo = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_l56c_oor', 'oor_*.csv')))]
    O = pd.concat(oo, ignore_index=True) if oo else pd.DataFrame()
    orows = []
    for a, _ in ARMS:
        for m in ENC:
            for rg, qs in REG.items():
                x = O[(O.arm == a) & (O.model == m) & O.q.isin(qs)] if len(O) else O
                if len(x):
                    orows.append(dict(arm=a, model=m, regime=rg, runs=len(x), share_rows=float(x.share_rows.mean()), share_entries=float(x.share_entries.mean())))
    OD = pd.DataFrame(orows)
    OD.to_csv(os.path.join(HERE, 'l56c_oor.csv'), index=False)
    L += ['', 'Share of test rows with any feature outside [-1, 1] after the MinMax step fitted on the training rows (final fit; mean over runs of the cell), and share of test entries outside:', '', '| arm | encoder | cell | runs | rows outside | entries outside |', '|---|---|---|---|---|---|']
    for r in OD.itertuples():
        L.append(f'| {r.arm} | {r.model} | {r.regime} | {r.runs} | {r.share_rows:.3f} | {r.share_entries:.4f} |')
    # AUC levels and comparison with the best classical PCA number
    BC = best_classical()
    L += ['', 'Mean test AUC (tuned C) per arm and cell, the best classical PCA number of the cell (stored parts_b rows; method in brackets), and whether any quantum number (pqk_cv or fid_cv) exceeds it:', '',
          '| arm | encoder | cell | pqk_cv | rbf_cv | fid_cv | best classical PCA | quantum exceeds it |', '|---|---|---|---|---|---|---|---|']
    for a, _ in ARMS:
        df = dfs[a]
        for m in ENC:
            for rg, qs in REG.items():
                x = df[(df.model == m) & df.q.isin(qs)]
                v = {me: float(A56.prim(x, me).mean()) for me in ('pqk_cv', 'rbf_cv', 'fid_cv')}
                b, bn = BC[(m, rg)]
                ex = max(v['pqk_cv'], v['fid_cv']) > b
                L.append(f'| {a} | {m} | {rg} | {v["pqk_cv"]:.4f} | {v["rbf_cv"]:.4f} | {v["fid_cv"]:.4f} | {b:.4f} ({bn}) | {"yes" if ex else "no"} |')
    L += ['', 'Inner-CV AUC minus test AUC (leak check, arms A and B):', '', '| arm | encoder | cell | method | runs | cv minus test | test AUC |', '|---|---|---|---|---|---|---|']
    for r in leak:
        L.append(f"| {r['arm']} | {r['model']} | {r['regime']} | {r['method']} | {r['runs']} | {r['cv_minus_test']:+.4f} | {r['test_auc']:.4f} |")
    open(os.path.join(HERE, 'l56c_summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:6]))


if __name__ == '__main__':
    main()
