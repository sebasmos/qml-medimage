#!/usr/bin/env python
"""
run_b_review.py -- third-review checks B27, B29, B30 and B33 of issue #60 (RUNBOOK.md, each specified with its reading before it was run). run_b.py is imported unchanged and wrapped:

  --mode b27  records, per cell and seed, the centred alignment between the training Grams of pqk_cv and rbf_cv, the Spearman rank correlation of their test decision scores,
              and the angle scales picked by the cross-validation of pqk_cv and fid_cv (x27_*.csv beside the usual res_/geo_ files; same results as run_b.py).
  --mode b29  drops "degenerate" members (share of off-diagonal training-Gram entries below 1e-3 at or above 0.5) from every kernel set before the rules average, CKA selection,
              CV selection (run.combine) and alignment weights (run_b.alignf_weights) are applied; if every member is degenerate the set is kept whole. Singles are untouched.
  --mode b30  forces eval_full(cgrid=True) on every evaluation (C chosen from 0.1, 1, 10, 100 by 5-fold CV-AUC; the columns auc_Ccv and C_chosen are then filled for all methods).
  --mode b33  evaluates with SVC tol = 1e-6 instead of the scikit-learn default 1e-3 (every SVC of run_b.py).

  python run_b_review.py compute --mode b27 --model rad-dino --q 8 --seeds 0-4 --out parts_b27
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import functools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
from qml_exact import geometry  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

STORE = {}
DROPS = {'evals': 0, 'with_drop': 0, 'dropped': 0, 'members': 0}


def frac_small(K):
    off = K[~np.eye(len(K), dtype=bool)]
    return float((off < 1e-3).mean())


def install(mode):
    orig_eval = RB.eval_full
    if mode == 'b27':
        def ev(Ktr, ytr, Kte, yte, folds, thr=True, cgrid=False):
            r = orig_eval(Ktr, ytr, Kte, yte, folds, thr=thr, cgrid=cgrid)
            m = sys._getframe(1).f_locals.get('method')
            if m in ('pqk_cv', 'rbf_cv'):
                dec = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Ktr, ytr).decision_function(Kte)
                STORE[m] = (Ktr, dec)
            return r
        RB.eval_full = ev
    elif mode == 'b30':
        def ev(Ktr, ytr, Kte, yte, folds, thr=True, cgrid=False):
            return orig_eval(Ktr, ytr, Kte, yte, folds, thr=thr, cgrid=True)
        RB.eval_full = ev
    elif mode == 'b33':
        RB.SVC = functools.partial(SVC, tol=1e-6)
        if hasattr(s1, 'SVC'):
            s1.SVC = RB.SVC
    elif mode == 'b29':
        orig_comb, orig_aw = s1.combine, RB.alignf_weights

        def comb(kset, rule, ytr, y_pm, folds, cache):
            keep = {n: v for n, v in kset.items() if frac_small(v[0]) < 0.5}
            DROPS['evals'] += 1
            DROPS['members'] += len(kset)
            if 0 < len(keep) < len(kset):
                DROPS['with_drop'] += 1
                DROPS['dropped'] += len(kset) - len(keep)
            return orig_comb(keep if keep else kset, rule, ytr, y_pm, folds, cache)

        def aw(Ks, y_pm):
            ok = np.array([frac_small(K) < 0.5 for K in Ks])
            if ok.all() or not ok.any():
                return orig_aw(Ks, y_pm)
            w = np.zeros(len(Ks))
            w[ok] = orig_aw([K for K, o in zip(Ks, ok) if o], y_pm)
            return w
        s1.combine, RB.alignf_weights = comb, aw


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    os.makedirs(a.out, exist_ok=True)
    install(a.mode)
    for s in seeds:
        tag = f"{a.model}_q{a.q}_{a.label.replace(' ', '_')}_{a.planted}_n{a.ntrain}_d{a.draw}_s{s}"
        path = os.path.join(a.out, f'res_{tag}.csv')
        if os.path.exists(path):
            print('already done', tag, flush=True)
            continue
        STORE.clear()
        for k in DROPS:
            DROPS[k] = 0
        rows, geo = RB.one_seed(a.model, a.q, s, a)
        if not rows:
            continue
        if a.mode == 'b27':
            Kp, dp = STORE['pqk_cv']
            Kr, dr = STORE['rbf_cv']
            A, B = geometry.centre(Kp), geometry.centre(Kr)
            pr = next(r for r in rows if r['method'] == 'pqk_cv')
            det = json.loads(pr['detail']) if pr['detail'] else {}
            pd.DataFrame([dict(model=a.model, q=a.q, seed=s, label=a.label, align=float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum())),
                               spearman=float(spearmanr(dp, dr)[0]), pqk_beta=det.get('pqk_cv', [np.nan, np.nan])[0], pqk_mult=det.get('pqk_cv', [np.nan, np.nan])[1],
                               fid_beta=det.get('beta_cv', np.nan))]).to_csv(os.path.join(a.out, f'x27_{tag}.csv'), index=False)
        if a.mode == 'b29':
            pd.DataFrame([dict(model=a.model, q=a.q, seed=s, label=a.label, **DROPS)]).to_csv(os.path.join(a.out, f'x29_{tag}.csv'), index=False)
        pd.DataFrame(geo).to_csv(os.path.join(a.out, f'geo_{tag}.csv'), index=False)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--mode', required=True, choices=['b27', 'b29', 'b30', 'b33'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--label', default='insurance')
    ap.add_argument('--planted', default='none')
    ap.add_argument('--ntrain', type=int, default=0)
    ap.add_argument('--draw', type=int, default=0)
    ap.add_argument('--flip', type=float, default=0.10)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, 'parts_' + a.mode)
    compute(a)
