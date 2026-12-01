#!/usr/bin/env python
"""
s4_run.py -- results/2026-11_favourable_regime_comparators_mlp_stage4_subset: stage 4 of the perceptron ladder on a
fixed subset of 40 of the 200 units (both encoders x the five qubit counts x seeds 0, 1, 10 and 11).  RUNBOOK.md.

  python s4_run.py --mode production --units medsiglip-448:16:0 [--n_jobs 16]
      Stage 4 of the unit: the grid the stored widening rule gives from the stored stage 3 picks on the ladders
      extended by three further values (mlx_grid.py of results/2026-11_favourable_regime_comparators_mlp_ext),
      2,268 points, reduced features, every fit from its start to a patience of 800 epochs.  The pick is the
      first maximum over all points of stages 0 to 4; the stored points of stages 0 to 3 are reused.
  python s4_run.py --mode smoke --units m:q:s,... --out_csv FILE
      Stage 3 from the stored parts: the pick is selected again and refitted once, and compared with the
      stored stage 3 part.  Only numbers that are already stored are reproduced.
  python s4_run.py --mode selftest --units m:q:s --out DIR
      Test of this wrapper before production, in a folder of its own: a made-up "stage 4" of one small network
      at one setting (four new points, patience up to 800), to run the code path of a stage once to its end.
      Nothing of it is used and no score is printed.

The stage is computed by the code of the stored run, imported without change: qcp_run.py (run_unit, cv_stage,
pick_of, refit) and qcp_grid.py of results/2026-11_favourable_regime_comparators_mlp, with the ladders extended by
mlx_grid.py.  The reduced features and labels of a unit are the stored per-unit files of that run (read only).
The stored part files of stages 0 to 3 of a unit are copied once to the folder of this run outside git; the
copies are extended, the stored files are never written.
"""
import argparse
import os
import shutil
import sys
import time
import types

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
EXT = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp_ext')
sys.path.insert(0, EXT)
import mlx_grid as X  # noqa: E402  (the stored qcp_grid with the ladders extended and the stage limit at 6)

G = X.G
import qcp_run as R  # noqa: E402  (stored run code; mlx_grid put its folder on the path)

OUT = '/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4'
STORED_PARTS = X.STORED_PARTS
STORED_WORK = os.path.join(R.WORK, 'units')
SEEDS = [0, 1, 10, 11]                       # the first two seeds of each seed set; fixed by position
STAGE = 4
SELFTEST_LISTS = {'alpha': [3, 3], 'net': [3, 3], 'lr': [5, 5], 'pat': [3, 8]}     # (64), alpha 0.01, learning rate 0.003, patience 10 to 800


def subset_units():
    return [(m, q, s) for s in SEEDS for q in R.Q_LIST for m in R.MODEL_LIST]


def unit_name(model, q, seed):
    return f'{R.MODEL_LABEL[model]}_{R.VARIANT}_q{q}_s{seed}'


def prepare(name, out):
    """Copies of the stored parts of stages 0 to 3 of the unit (never overwritten once they exist)."""
    for sub, files in [('unit', [f'{name}_k{k}.csv' for k in range(STAGE)]), ('cv', [f'{name}_pca.csv', f'{name}_full.csv'])]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        for f in files:
            src, dst = os.path.join(STORED_PARTS, sub, f), os.path.join(out, sub, f)
            if not os.path.exists(dst):
                tmp = dst + f'.tmp{os.getpid()}'
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)


def grids_with_stage4(selftest=False):
    g = G.load()                                   # the stored stage_grids.json: stages 0 to 3
    assert sorted(g['stages']) == ['0', '1', '2', '3']
    s4 = X.stage4()                                # the stored rule on the stored stage 3 picks of all 200 units
    lists = SELFTEST_LISTS if selftest else s4['lists_stage4']
    if not selftest:
        assert s4['n_points'] == 2268 and s4['n_fits_per_fold'] == 378 and lists == {'alpha': [0, 5], 'net': [6, 10], 'lr': [2, 8], 'pat': [3, 8]}
    g['stages'][str(STAGE)] = {'pca': lists, 'full': None}
    return g


def run_stage(units, out, n_jobs, selftest=False):
    R.load_cmp()
    R.CODE_MD5 = R.code_md5()
    st = pd.read_csv(os.path.join(R.CMP, 'per_seed.csv'), float_precision='round_trip')
    grids = grids_with_stage4(selftest)
    ns = types.SimpleNamespace(out=out, work=STORED_WORK, stages=[STAGE], n_jobs=n_jobs, check_path=False)
    for model, q, seed in units:
        name = unit_name(model, q, seed)
        assert (model, q, seed) in subset_units(), f'{name} is not one of the 40 units of the subset'
        assert os.path.exists(os.path.join(STORED_WORK, name + '.npz')), f'stored features of {name} not found'
        prepare(name, out)
        R.run_unit(model, q, seed, grids, ns, st)   # skips the unit if its stage 4 part exists; resumes from stored blocks of fits


def run_smoke(units, out_csv):
    R.load_cmp()
    st = pd.read_csv(os.path.join(R.CMP, 'per_seed.csv'), float_precision='round_trip')
    rows = []
    for model, q, seed in units:
        u = R.Unit(model, q, seed, STORED_WORK, st)
        assert os.path.exists(u.cache)
        F_tr, F_te, y_tr, y_te, _ = u.pca()
        cv_rows = R.load_table(os.path.join(STORED_PARTS, 'cv', f'{u.name}_pca.csv'))
        s3 = pd.read_csv(os.path.join(STORED_PARTS, 'unit', f'{u.name}_k3.csv'), dtype={'pca_net': str, 'full_net': str},
                         float_precision='round_trip').iloc[0]
        bp, pool = R.pick_of(cv_rows, 3)
        t = time.time()
        sc, ep, _ = R.refit(F_tr, y_tr, F_te, y_te, bp, seed)
        rows.append({'unit': u.name, 'points_in_the_selection': len(pool), 'stored_points_in_the_selection': int(s3.pca_n_pool),
                     'same_pick_as_stored': int(G.key(s3.pca_alpha, s3.pca_net, s3.pca_lr, s3.pca_pat) == bp['key']),
                     'absdiff_cv_acc_vs_stored': abs(float(bp['cv']) - float(s3.pca_cv_acc)), 'absdiff_test_acc_vs_stored': abs(sc['acc'] - float(s3.pca_acc)),
                     'refit_epochs': ep, 'stored_refit_epochs': int(s3.pca_refit_epochs), 'same_host_as_stored': int(os.uname().nodename == str(s3.host)),
                     'refit_sec': round(time.time() - t, 1)})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        r = rows[-1]
        print(f"{u.name} stage 3 from the stored parts: same pick {r['same_pick_as_stored']}, |stored - refit| test acc {r['absdiff_test_acc_vs_stored']:.2e}, "
              f"refit epochs {ep} (stored {r['stored_refit_epochs']}) [{r['refit_sec']:.0f}s]", flush=True)
    d = pd.DataFrame(rows)
    print(f"smoke: {int(d.same_pick_as_stored.sum())} of {len(d)} picks equal, test accuracy equal (1e-12) in {int((d.absdiff_test_acc_vs_stored < 1e-12).sum())} of "
          f"{len(d)}, largest |diff| {d.absdiff_test_acc_vs_stored.max():.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['production', 'smoke', 'selftest'], required=True)
    ap.add_argument('--units', required=True, help='model:q:seed,...')
    ap.add_argument('--out', default=os.path.join(OUT, 'parts'))
    ap.add_argument('--out_csv', default=None)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    units = [(m, int(q), int(s)) for m, q, s in (x.split(':') for x in a.units.split(','))]
    if a.mode == 'smoke':
        os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
        run_smoke(units, a.out_csv)
    else:
        assert a.mode == 'production' or os.path.abspath(a.out) != os.path.abspath(os.path.join(OUT, 'parts')), 'the self-test needs a folder of its own'
        run_stage(units, a.out, a.n_jobs, selftest=(a.mode == 'selftest'))
    print('task done', flush=True)


if __name__ == '__main__':
    main()
