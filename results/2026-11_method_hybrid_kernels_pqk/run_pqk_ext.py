#!/usr/bin/env python
"""
run_pqk_ext.py -- control E1 of issue #60 (RUNBOOK.md, specified before it was run).

Question: the tuned projected kernel of run_b.py (`pqk_cv`: angle scale x gamma multiplier chosen by 5-fold CV-AUC on the training rows) picks the smallest angle scale of its grid in
41 percent of the q = 4, 8, 12 runs (1/8) and 32 percent of the q = 64, 128, 256 runs (1/32). Does a wider angle-scale grid change it?

`pqk_cv_ext` = the same search with three smaller angle scales added to the grid (1/16, 1/32, 1/64 at q <= 12; 1/64, 1/128, 1/256 at q >= 64), the same gamma multipliers, the same CV-AUC
criterion, the same folds. The original `pqk_cv` is recomputed through the same code path (same order of the candidates, strict improvement to replace the incumbent), so that
aggregate_h2.py can check it against the stored values: `pqk_cv_ext` equals `pqk_cv` unless an added candidate has a strictly higher CV-AUC.

  python run_pqk_ext.py compute --model rad-dino --q 8 --seeds 0-4 [--label insurance] --out parts_ext
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
from qml_exact import data  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

EXTRA_SMALL_Q = [0.0625, 0.03125, 0.015625]          # q <= 12: 1/16, 1/32, 1/64 (the original grid ends at 1/8)
EXTRA_LARGE_Q = [0.015625, 0.0078125, 0.00390625]    # q >= 64: 1/64, 1/128, 1/256 (the original grid ends at 1/32)


def search(BLs, mults, ytr, folds, start=None):
    """strict-improvement search over (angle scale, gamma multiplier) in the order given; `start` is an incumbent (score, scale, mult, Ktr, Kte)."""
    best = start
    n = 0
    for bk, B in BLs:
        for m in mults:
            a_, b_, g_ = s1.pqk_from_bloch(*B, m)
            sc = RB.cv_auc(a_, ytr, folds)
            n += 1
            if best is None or sc > best[0]:
                best = (sc, bk, m, a_, b_)
    return best, n


def one_seed(model, q, seed, a):
    t0 = time.time()
    X, y = RB.load_xy(model, seed, a.label)
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
    del X
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
    rule = 1.0 / np.sqrt(q / 16.0)
    betas = [rule if b == 'rule' else b for b in RB.BETAS]
    if q >= RB.LARGE_Q:
        betas += [0.0625, 0.03125]
    mults = list(s1.PQK_MULTS) + [0.0625, 0.125] + ([8.0, 16.0] if q >= RB.LARGE_Q else [])
    common = dict(model=model, q=q, seed=seed, label=a.label, planted='none', flip=0.1, ntrain=len(ytr), draw=0, n_test=len(yte), test_pos=int(yte.sum()))
    rows = []

    def emit(method, K, detail):
        r = RB.eval_full(K[0], ytr, K[1], yte, folds, thr=False, cgrid=False)
        rows.append({**common, 'method': method, 'family': 'quantum', **r, 'detail': json.dumps(detail)})

    # original grid, in the order of run_b.py (dictionary keyed by the rounded scale, duplicates skipped)
    BL = {}
    for b in betas:
        if round(b, 6) not in BL:
            BL[round(b, 6)] = (RB.bsp_bloch(Ftr, b, q), RB.bsp_bloch(Fte, b, q))
    best, n0 = search(list(BL.items()), mults, ytr, folds)
    emit('pqk_cv_again', s1.scale_pair(best[3], best[4]), {'scale': best[1], 'mult': best[2], 'cv_auc': best[0], 'n_candidates': n0})
    # extension: the added scales are searched after the original ones, so that the original pick stays unless an added candidate is strictly better
    extra = EXTRA_LARGE_Q if q >= RB.LARGE_Q else EXTRA_SMALL_Q
    BLx = [(b, (RB.bsp_bloch(Ftr, b, q), RB.bsp_bloch(Fte, b, q))) for b in extra]
    best_x, n1 = search(BLx, mults, ytr, folds, start=best)
    changed = best_x[1] != best[1] or best_x[2] != best[2]
    emit('pqk_cv_ext', s1.scale_pair(best_x[3], best_x[4]), {'scale': best_x[1], 'mult': best_x[2], 'cv_auc': best_x[0], 'n_candidates': n0 + n1, 'changed': bool(changed),
                                                              'smallest_scale': min(extra), 'at_new_edge': bool(abs(best_x[1] - min(extra)) < 1e-12)})
    print(f'{model} q={q} seed={seed} | ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f" | changed={changed} scale {best[1]}->{best_x[1]} | {time.time() - t0:.0f}s", flush=True)
    return rows


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    os.makedirs(a.out, exist_ok=True)
    for s in seeds:
        tag = f"{a.model}_q{a.q}_{a.label.replace(' ', '_')}_s{s}"
        path = os.path.join(a.out, f'res_{tag}.csv')
        if os.path.exists(path):
            print('already done', tag, flush=True)
            continue
        rows = one_seed(a.model, a.q, s, a)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='insurance')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_ext'))
    compute(ap.parse_args())
