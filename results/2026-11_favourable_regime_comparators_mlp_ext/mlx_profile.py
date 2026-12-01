#!/usr/bin/env python
"""
mlx_profile.py -- results/2026-11_favourable_regime_comparators_mlp_ext: checks run BEFORE the runbook of this
folder is fixed.  Nothing here is a production fit and no number of this script enters a result.

  python mlx_profile.py --mode smoke   --units m:q:s,...  --out FILE.csv
      Stage 3 of the stored folder, from its stored part files: the pick of the perceptron on the reduced
      features is recomputed from the stored CV table of the unit (first maximum over the points of stages 0 to
      3) and refitted once on all training rows; pick, CV accuracy and test accuracy are compared with the
      stored stage 3 part of the unit.  Only numbers that are already stored are reproduced.

  python mlx_profile.py --mode stage4  --units m:q:s,...  --out FILE.csv
      Run time of the networks that a stage 4 would add, (1280, 640) and (640, 320, 160), and of the largest
      stored networks, (1024, 512) and (512, 256, 128), each carried to a patience of 800 epochs, nine settings
      of alpha and learning rate, five folds.  Seconds and epochs only: no accuracy is kept or printed.

  python mlx_profile.py --mode largest --units m:q:s,...  --out FILE.csv
      Run time of the largest network of the extended ladder, (1792, 896) and (896, 448, 224), at the longest
      patience of the extended ladder (3,200 epochs), two settings, five folds.  Seconds and epochs only.

The unit (reduced features, labels, folds) and the fit are those of the stored folder: qcp_run.py and
qcp_grid.py of results/2026-11_favourable_regime_comparators_mlp are imported without change, and the stored
per-unit features under /orcd/pool/005/sebasmos/qcp_mlp_work/units are read, never written.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
MLP = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp')
sys.path.insert(0, MLP)
import qcp_grid as G  # noqa: E402
import qcp_run as R  # noqa: E402
from joblib import Parallel, delayed, parallel_backend  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

warnings.filterwarnings('ignore', category=ConvergenceWarning)
STORED_PARTS = os.path.join(MLP, 'parts')
STORED_WORK = os.path.join(R.WORK, 'units')
EPOCH_LIMIT = G.CAP                                   # 20,000, the epoch limit of every point outside the comparators grid
COMBOS = [(a, lr) for a in (0.0, 0.01, 1.0) for lr in (3e-4, 3e-3, 3e-2)]
SETS = {'stage4': {'nets': [(1280, 640), (640, 320, 160), (1024, 512), (512, 256, 128)], 'pats': [400, 800], 'combos': COMBOS},
        'largest': {'nets': [(1792, 896), (896, 448, 224)], 'pats': [3200], 'combos': [(0.01, 3e-3), (0.01, 3e-4)]}}


def timed_fold(X, y, tr, va, alpha, net, lr, variants, seed):
    """R.traj_fold with the accuracy dropped: epochs per patience, whether the epoch limit was reached, seconds."""
    out, sec = R.traj_fold(X, y, tr, va, alpha, net, lr, variants, seed)
    return [(int(o[1]), int(o[2])) for o in out], float(sec)


def unit_of(model, q, seed, st):
    u = R.Unit(model, q, seed, STORED_WORK, st)
    assert os.path.exists(u.cache), f'stored features of {u.name} not found'
    return u


def run_timing(mode, units, st, n_jobs, out):
    cfg = SETS[mode]
    rows = []
    for model, q, seed in units:
        u = unit_of(model, q, seed, st)
        F_tr, _, y_tr, _, _ = u.pca()
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr))
        variants = [(p, EPOCH_LIMIT) for p in cfg['pats']]
        jobs = [(net, a, lr, f) for net in cfg['nets'] for a, lr in cfg['combos'] for f in range(5)]
        jobs.sort(key=lambda j: -R.n_weights(j[0], F_tr.shape[1]))
        t0 = time.time()
        with parallel_backend('loky', inner_max_num_threads=1):
            res = Parallel(n_jobs=n_jobs)(delayed(timed_fold)(F_tr, y_tr, folds[f][0], folds[f][1], a, net, lr, variants, seed)
                                          for net, a, lr, f in jobs)
        for (net, a, lr, f), (eps, sec) in zip(jobs, res):
            row = {'mode': mode, 'unit': u.name, 'net': G.net_str(net), 'n_weights': R.n_weights(net, F_tr.shape[1]), 'alpha': a, 'lr': lr,
                   'fold': f, 'sec': round(sec, 2), 'host': os.uname().nodename}
            for p, (ep, lim) in zip(cfg['pats'], eps):
                row[f'epochs_pat{p}'] = ep
                row[f'at_epoch_limit_pat{p}'] = lim
            rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)
        d = pd.DataFrame([r for r in rows if r['unit'] == u.name])
        last = f'epochs_pat{cfg["pats"][-1]}'
        print(f"{u.name} {mode}: {len(d)} fits in {time.time() - t0:.0f}s on {n_jobs} CPUs; per network (seconds per fit median / max, "
              f"epochs median / max): " + '; '.join(
                  f"{n} {g.sec.median():.0f} / {g.sec.max():.0f} s, {g[last].median():.0f} / {g[last].max():.0f} epochs"
                  for n, g in d.groupby('net', sort=False)), flush=True)


def run_smoke(units, st, out):
    rows = []
    for model, q, seed in units:
        u = unit_of(model, q, seed, st)
        F_tr, F_te, y_tr, y_te, _ = u.pca()
        cv_rows = R.load_table(os.path.join(STORED_PARTS, 'cv', f'{u.name}_pca.csv'))
        s3 = pd.read_csv(os.path.join(STORED_PARTS, 'unit', f'{u.name}_k3.csv'), dtype={'pca_net': str, 'full_net': str},
                         float_precision='round_trip').iloc[0]
        bp, pool = R.pick_of(cv_rows, 3)
        same_pick = int(G.key(s3.pca_alpha, s3.pca_net, s3.pca_lr, s3.pca_pat) == bp['key'])
        t = time.time()
        sc, ep, lim = R.refit(F_tr, y_tr, F_te, y_te, bp, seed)
        row = {'unit': u.name, 'points_in_the_selection': len(pool), 'stored_points_in_the_selection': int(s3.pca_n_pool),
               'same_pick_as_stored': same_pick, 'absdiff_cv_acc_vs_stored': abs(float(bp['cv']) - float(s3.pca_cv_acc)),
               'absdiff_test_acc_vs_stored': abs(sc['acc'] - float(s3.pca_acc)), 'refit_epochs': ep, 'stored_refit_epochs': int(s3.pca_refit_epochs),
               'same_host_as_stored': int(os.uname().nodename == str(s3.host)), 'host': os.uname().nodename, 'refit_sec': round(time.time() - t, 1)}
        rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{u.name} stage 3 from the stored parts: same pick {same_pick}, |stored - recomputed| CV acc {row['absdiff_cv_acc_vs_stored']:.1e}, "
              f"|stored - refit| test acc {row['absdiff_test_acc_vs_stored']:.2e}, refit epochs {ep} (stored {row['stored_refit_epochs']}) "
              f"[{row['refit_sec']:.0f}s]", flush=True)
    d = pd.DataFrame(rows)
    print(f"smoke: {int(d.same_pick_as_stored.sum())} of {len(d)} picks equal, largest |diff| CV acc {d.absdiff_cv_acc_vs_stored.max():.1e}, "
          f"test accuracy equal (1e-12) in {int((d.absdiff_test_acc_vs_stored < 1e-12).sum())} of {len(d)}, largest |diff| "
          f"{d.absdiff_test_acc_vs_stored.max():.4f}, mean |diff| {d.absdiff_test_acc_vs_stored.mean():.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'stage4', 'largest'], required=True)
    ap.add_argument('--units', required=True, help='model:q:seed,...')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    R.load_cmp()
    st = pd.read_csv(os.path.join(R.CMP, 'per_seed.csv'), float_precision='round_trip')
    units = [(m, int(q), int(s)) for m, q, s in (x.split(':') for x in a.units.split(','))]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.mode == 'smoke':
        run_smoke(units, st, a.out)
    else:
        run_timing(a.mode, units, st, a.n_jobs, a.out)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
