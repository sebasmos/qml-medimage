#!/usr/bin/env python
"""
run_entangling_ext.py -- control E2 of issue #60 (RUNBOOK.md, specified before it was run).

Question: the tuned projected kernels of the entangling circuits (`pqk_<circuit>_cvgrid` of run_entangling.py) pick the smallest angle scale of their grid (1/128) in 57 (zz2), 20 (hwe2) and 17 (hwe3)
percent of the runs, so every statement that they are worse than the tuned RBF is a lower bound. Does a wider grid change it?

`pqk_<circuit>_cvgrid_ext` = the same search with three smaller angle scales added (1/256, 1/512, 1/1024): the same gamma multipliers, the same 5-fold CV-AUC criterion on the same folds.
To save GPU time the original grid is not recomputed: the cross-validated AUC of every (scale, multiplier) of the original grid is stored in the detail of `pqk_<circuit>_cvgrid` in
parts_ent/res_<model>_q<q>_s<seed>.csv. A pick changes only if an added candidate has a strictly higher cross-validated AUC than the stored best; the test AUC of a changed pick is then computed with the
same evaluation as in run_entangling.py (RB.eval_full). When no pick changes, the row carries the stored test values.

  python run_entangling_ext.py compute --model rad-dino --q 128 --seeds 0 [--gpu] --out parts_ent_ext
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
import run_entangling as E  # noqa: E402
import mps_general as M  # noqa: E402
from qml_exact import data  # noqa: E402

EXTRA_BETAS = [0.00390625, 0.001953125, 0.0009765625]       # 1/256, 1/512, 1/1024 (the original grid ends at 1/128)
KEEP = ['model', 'q', 'seed', 'n_train', 'n_test', 'train_pos', 'test_pos']


def run_cell(model, q, seeds, out_dir, use_gpu):
    from sklearn.model_selection import StratifiedKFold
    os.makedirs(out_dir, exist_ok=True)
    for seed in seeds:
        path = os.path.join(out_dir, f'res_{model}_q{q}_s{seed}.csv')
        if os.path.exists(path):
            print('already done', model, q, seed, flush=True)
            continue
        t0 = time.time()
        src = pd.read_csv(os.path.join(HERE, 'parts_ent', f'res_{model}_q{q}_s{seed}.csv'))
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
        rows = []
        for cname, (circ, reps, chi) in E.CIRCUITS.items():
            st = src[src.method == f'pqk_{cname}_cvgrid']
            assert len(st) == 1, (model, q, seed, cname, len(st))
            st = st.iloc[0]
            det = json.loads(st.detail)
            stored_cv = float(max(det['cv_auc'].values()))
            best = None                                   # (cv-AUC, scale, multiplier, Ktr, Kte)
            cvs = {}
            for beta in EXTRA_BETAS:
                tt = time.time()
                T_tr, _ = M.build(beta * Ftr, circ, reps, chi, use_gpu)
                T_te, _ = M.build(beta * Fte, circ, reps, chi, use_gpu)
                B_tr, B_te = M.bloch(T_tr), M.bloch(T_te)
                if use_gpu:
                    B_tr, B_te = B_tr.get(), B_te.get()
                for m_ in E.GRID_MULTS:
                    a_, b_, g_ = s1.pqk_from_bloch(B_tr, B_te, m_)
                    sc = E.cv_auc(a_, ytr, folds)
                    cvs[f'{beta}|{m_}'] = sc
                    if best is None or sc > best[0]:
                        best = (sc, beta, m_, a_, b_)
                print(f'   {model} q={q} seed={seed} {cname} beta={beta}: {time.time() - tt:.0f}s', flush=True)
            changed = best[0] > stored_cv + 1e-12
            if changed:
                r = RB.eval_full(best[3], ytr, best[4], yte, folds, thr=False)
            else:
                r = {k: float(st[k]) for k in ('f1', 'auc', 'acc') if k in st.index}
                r['npp'] = int(st['npp']) if 'npp' in st.index else -1
            base = {k: st[k] for k in KEEP}
            rows.append({**base, 'method': f'pqk_{cname}_cvgrid_ext', 'family': 'pqk', **r,
                         'detail': json.dumps({'changed': bool(changed), 'stored_cv_auc': stored_cv, 'best_new_cv_auc': best[0], 'new_beta': best[1], 'new_mult': best[2], 'auc_orig': float(st['auc']),
                                               'stored_beta': det.get('beta'), 'stored_mult': det.get('mult')})})
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        print(f'{model} q={q} seed={seed}: ' + ' '.join(f"{r_['method']}={r_['auc']:.4f}(changed={json.loads(r_['detail'])['changed']})" for r_ in rows) + f' | {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=128)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--rb', type=int, default=256)
    ap.add_argument('--cb', type=int, default=256)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_ent_ext'))
    a = ap.parse_args()
    sd = a.seeds.split('-')
    run_cell(a.model, a.q, list(range(int(sd[0]), int(sd[-1]) + 1)), a.out, a.gpu)
    print('done', flush=True)
