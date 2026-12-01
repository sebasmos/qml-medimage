#!/usr/bin/env python
"""
flq_stage4.py -- results/2026-11_favourable_regime_large_q, sensitivity check of RUNBOOK amendment 8: stage 4 of the
perceptron ladder on the reduced features of a fixed subset of the units (seeds 0, 1, 10, 11; 16, 20, 24 qubits,
later 28 and 32).

  python flq_stage4.py --step work --units units_stage4.txt [--n_jobs 16]
      Worker: takes the units of the list that no other worker holds, one after the other, until none is left.
  python flq_stage4.py --step unit --unit rad-dino:20:0
      One unit.
  python flq_stage4.py --step selftest --unit rad-dino:20:0 --root <folder of its own>
      Test of this script before production: a made-up stage of one small network at one setting (the self-test
      lists of the run on 4 to 16 qubits), to run the code path once to its end.  Nothing of it is used and no
      score is printed.

Stage 4 is the grid of results/2026-11_favourable_regime_comparators_mlp_stage4_subset (the stored widening rule on
the stored stage 3 picks of the 200 units at 4 to 16 qubits, on the ladders of mlx_grid.py): 2,268 points, 378 fits
per fold.  Every fit is run from its start to a patience of 800 in one pass (qcp_run.traj_fold) and read at the six
patiences.  A point of stages 0 to 3 keeps its stored value; what it takes in the new fit is kept as run-to-run
noise only.  The pick is the first maximum of the CV accuracy over the points of stages 0 to 4 (qcp_run.pick_of); if
it differs from the stage 3 pick it is refitted and the test rows are scored once (qcp_run.refit).

Inputs.  20 qubits and above: the unit of this run (features, labels, folds, table of stages 0 to 3).  16 qubits: the
features and labels kept by the stored perceptron run and its stored points of stages 0 to 3 (read only; a copy of
the table is extended).  Outputs under work/qtn_large_q/stage4: one JSON of aggregates per unit (no rows, labels or
scores of single images).  No score is printed.  flq_run.py is imported and not changed.
"""
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import flq_run as P  # noqa: E402

EXT = os.path.join(P.RES, '2026-11_favourable_regime_comparators_mlp_ext')
ROOT4 = os.path.join(P.SCR, 'stage4')
PROD = os.path.join(P.SCR, 'prod')
SMOKE = os.path.join(P.SCR, 'smoke')
STAGE = 4
LISTS4 = {'alpha': [0, 5], 'net': [6, 10], 'lr': [2, 8], 'pat': [3, 8]}          # what the rule gives; asserted below
SELFTEST_LISTS = {'alpha': [3, 3], 'net': [3, 3], 'lr': [5, 5], 'pat': [3, 8]}   # (64), alpha 0.01, learning rate 0.003, patience 10 to 800
SEEDS = [0, 1, 10, 11]
X = None
pj, log = P.pj, P.log


def load():
    """The stored perceptron code with the ladders of the extension folder (mlx_grid.py appends three steps to the
    network and patience ladders of qcp_grid; nothing else changes)."""
    global X
    if X is None:
        if EXT not in sys.path:
            sys.path.insert(0, EXT)
        import mlx_grid
        X = mlx_grid
        P.load_code(('cmp', 'qcp'))
        assert P.G is X.G, 'two copies of qcp_grid'
        assert len(P.G.NET_LADDER) == 13 and P.G.PAT_LADDER == [1, 2, 5, 10, 50, 100, 200, 400, 800, 1600, 3200]


def stage_lists(selftest):
    if selftest:
        return SELFTEST_LISTS
    s4 = X.stage4()                               # the stored rule on the stored stage 3 picks of the 200 units at 4 to 16 qubits
    assert s4['lists_stage4'] == LISTS4 and s4['n_points'] == 2268 and s4['n_fits_per_fold'] == 378 and s4['n_new_points'] == 798, s4
    return s4['lists_stage4']


def stage_points(lists):
    G = P.G
    first, traj = {}, {}
    for i, p in enumerate(G.points(lists)):
        kk = G.key(*p)
        first[kk] = {'key': kk, 'order': i, 'alpha': float(p[0]), 'net': tuple(p[1]), 'lr': float(p[2]), 'pat': int(p[3]), 'cap': int(G.cap_of(*p))}
        traj.setdefault((float(p[0]), tuple(p[1]), float(p[2])), []).append((int(p[3]), int(G.cap_of(*p))))
    return first, {t: sorted(v) for t, v in traj.items()}


def code_md5():
    h = hashlib.md5()
    for f in [os.path.join(HERE, 'flq_stage4.py'), os.path.join(HERE, 'flq_run.py'), os.path.join(EXT, 'mlx_grid.py'), os.path.join(P.MLP, 'qcp_run.py'),
              os.path.join(P.MLP, 'qcp_grid.py'), os.path.join(P.MLP, 'stage_grids.json'), os.path.join(P.CMP, 'cmp_run.py')]:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


class Unit4:
    """What the stage needs of a unit: reduced features, labels, folds, the table of stages 0 to 3 and the stage 3
    pick with its stored test accuracy."""

    def __init__(self, model, q, seed):
        import pandas as pd
        from sklearn.model_selection import StratifiedKFold
        G = P.G
        self.model, self.q, self.seed = model, q, seed
        self.name = P.unit_name(model, q, seed)
        self.extra = {}
        if q == 16:
            z = np.load(pj(P.QCP_WORK, self.name + '.npz'), allow_pickle=False)
            self.table = pj(P.MLP, 'parts', 'cv', self.name + '_pca.csv')
            k3 = pd.read_csv(pj(P.MLP, 'parts', 'unit', self.name + '_k3.csv'), dtype={'pca_net': str, 'full_net': str}, float_precision='round_trip').iloc[0]
            self.s3 = {'key': G.key(k3.pca_alpha, k3.pca_net, k3.pca_lr, k3.pca_pat), 'cv': float(k3.pca_cv_acc), 'acc': float(k3.pca_acc)}
            self.features = 'stored perceptron run (work/qcp_mlp_work/units)'
            other = pj(SMOKE, 'work', self.name + '.npz')       # the copy of the features kept by the stored SVM run, where the gate made one
            if os.path.exists(other):
                o = np.load(other, allow_pickle=False)
                same_shape = o['F_tr'].shape == z['F_tr'].shape and o['F_te'].shape == z['F_te'].shape
                self.extra = {'features_max_abs_diff_vs_copy_of_the_svm_run': float(max(np.abs(o['F_tr'] - z['F_tr']).max(), np.abs(o['F_te'] - z['F_te']).max())) if same_shape else float('nan'),
                              'labels_equal_to_copy_of_the_svm_run': int(same_shape and np.array_equal(o['y_tr'], z['y_tr']) and np.array_equal(o['y_te'], z['y_te']))}
        else:
            z = np.load(pj(PROD, 'work', self.name + '.npz'), allow_pickle=False)
            self.table = pj(PROD, 'parts', 'cv', self.name + '_pca.csv')
            with open(pj(PROD, 'parts', 'arms', self.name + '__mlp_pca.json')) as f:
                a3 = json.load(f)
            self.s3 = {'key': a3['mlp_pca_s3_key'], 'cv': float(a3['mlp_pca_cv_acc']), 'acc': float(a3['mlp_pca_acc'])}
            self.features = 'unit of this run (work/qtn_large_q/prod)'
        self.F_tr, self.F_te, self.y_tr, self.y_te = z['F_tr'], z['F_te'], z['y_tr'], z['y_te']
        assert self.F_tr.shape[1] == q and len(self.F_tr) == len(self.y_tr) and len(self.F_te) == len(self.y_te)
        self.N = len(self.y_tr)
        self.folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(self.N), self.y_tr))


def _job(fn, t, f, X_, y, tr, va, variants, seed):
    return t, f, fn(X_, y, tr, va, t[0], t[1], t[2], variants, seed)


def load_noise(path):
    return P.qcp.load_table(path) if os.path.exists(path) and os.path.getsize(path) > 5 else []


def save_noise(noise, path):
    if noise:                                                     # an empty table is not written (it could not be read back)
        P.qcp.save_table(noise, path)


def stage_cv(rows, path, noise, noise_path, X_, y, folds, first, traj, seed, n_jobs):
    """The fits of the stage, all in one pool, largest networks first.  A (network, alpha, learning rate) is stored
    when its five folds are back; the table is written every two minutes, so an interrupted unit continues."""
    from joblib import Parallel, delayed, parallel_backend
    G, qcp = P.G, P.qcp
    index = {r['key']: r for r in rows}
    todo = [t for t in traj if not all(G.key(t[0], t[1], t[2], p) in index for p, _ in traj[t])]
    todo.sort(key=lambda t: -qcp.n_weights(t[1], X_.shape[1]))
    nf = len(folds)
    got, last, n_done = {}, time.time(), 0
    if todo:
        with parallel_backend('loky', inner_max_num_threads=1):
            gen = Parallel(n_jobs=n_jobs, return_as='generator_unordered')(
                delayed(_job)(qcp.traj_fold, t, f, X_, y, folds[f][0], folds[f][1], traj[t], seed) for t in todo for f in range(nf))
            for t, f, res in gen:
                t = (float(t[0]), tuple(t[1]), float(t[2]))
                got.setdefault(t, {})[f] = res
                if len(got[t]) < nf:
                    continue
                rr = [got[t][k] for k in range(nf)]
                del got[t]
                sec = sum(r[1] for r in rr)
                for j, (p, cap) in enumerate(traj[t]):
                    kk = G.key(t[0], t[1], t[2], p)
                    acc = [float(r[0][j][0]) for r in rr]
                    ep = [r[0][j][1] for r in rr]
                    if kk in index:                               # a point that the table already holds keeps its value
                        old = index[kk]
                        d = [abs(float(old[f'f{k}']) - acc[k]) for k in range(nf)]
                        noise.append({'key': kk, 'stage_of_the_stored_point': int(old['stage']), 'max_abs_diff_fold_acc': float(np.nanmax(d)) if not np.all(np.isnan(d)) else float('nan'),
                                      'cv_stored': float(old['cv']), 'cv_again': float(np.mean(acc)), 'ep_max_stored': int(old['ep_max']), 'ep_max_again': int(max(ep))})
                        continue
                    row = {'key': kk, 'stage': STAGE, 'order': first[kk]['order'], 'alpha': float(t[0]), 'net': G.net_str(t[1]), 'lr': float(t[2]),
                           'pat': int(p), 'cap': int(cap)}
                    row.update({f'f{k}': acc[k] for k in range(nf)})
                    row['cv'] = float(np.average(np.array([acc], dtype=float), axis=1)[0])
                    row.update({'ep_mean': float(np.mean(ep)), 'ep_max': int(max(ep)), 'n_at_cap': int(sum(r[0][j][2] for r in rr)), 'fit_sec': round(sec, 2)})
                    rows.append(row)
                    index[kk] = row
                n_done += 1
                if time.time() - last > 120:
                    P.retry_io(qcp.save_table, rows, path)
                    P.retry_io(save_noise, noise, noise_path)
                    last = time.time()
                    log(f'    stage 4: {n_done} of {len(todo)} fits per fold stored')
        P.retry_io(qcp.save_table, rows, path)
        P.retry_io(save_noise, noise, noise_path)
        log(f'    stage 4: {n_done} of {len(todo)} fits per fold stored')
    return len(todo)


def run_unit(model, q, seed, a, selftest=False):
    load()
    G, qcp = P.G, P.qcp
    name = P.unit_name(model, q, seed)
    part = pj(a.root, 'parts', 'arms', f'{name}__mlp4.json')
    if os.path.exists(part):
        log(f'skip (done): {name} mlp4')
        return
    t0 = time.time()
    warnings.filterwarnings('ignore')
    for d in ('parts/cv', 'parts/noise', 'parts/arms', 'meta'):
        P.retry_io(os.makedirs, pj(a.root, d), exist_ok=True)
    u = Unit4(model, q, seed)
    log(f'{P.STARTED}: {name} mlp4 host={os.uname().nodename} cpu={P.cpu_model()} n_jobs={a.n_jobs}')
    path, noise_path, meta_path = pj(a.root, 'parts', 'cv', name + '_pca.csv'), pj(a.root, 'parts', 'noise', name + '.csv'), pj(a.root, 'meta', name + '.json')
    if not os.path.exists(path):                                  # the table of stages 0 to 3: a copy is extended, the source is never written
        tmp = path + f'.tmp{os.getpid()}'
        shutil.copyfile(u.table, tmp)
        os.replace(tmp, path)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'hosts': [], 'cpu_models': [], 'sec': 0.0, 'starts': 0}
    meta['hosts'] = sorted(set(meta['hosts'] + [os.uname().nodename]))
    meta['cpu_models'] = sorted(set(meta['cpu_models'] + [P.cpu_model()]))
    meta['starts'] += 1
    P.retry_io(P.write_json, meta_path, meta)
    rows = qcp.load_table(path)
    n_before = sum(int(r['stage']) < STAGE for r in rows)
    if q != 16:
        first03, _ = P.ladder_points('pca')
        assert n_before == len(first03) == 1764 and {r['key'] for r in rows if int(r['stage']) < STAGE} == set(first03), 'the table of stages 0 to 3 is not complete'
    bp3, _ = qcp.pick_of(rows, 3)
    first, traj = stage_points(stage_lists(selftest))
    noise = load_noise(noise_path)
    n_todo = stage_cv(rows, path, noise, noise_path, u.F_tr, u.y_tr, u.folds, first, traj, seed, a.n_jobs)
    rows = qcp.load_table(path)                                   # read back, so that a resumed and a fresh run select from the same file
    keys = {r['key'] for r in rows}
    assert set(first) <= keys, 'points of the stage are missing in the table'
    new = [r for r in rows if int(r['stage']) == STAGE]
    bp4, pool = qcp.pick_of(rows, STAGE)
    changed = int(bp4['key'] != bp3['key'])
    out = {'model': P.MODEL_LABEL[model], 'variant': P.VARIANT, 'q': q, 'seed': seed, 'arm': 'mlp4', 'features': u.features, 'n_train': int(u.N), 'n_test': int(len(u.y_te)),
           'n_points_stages_0_3': int(n_before), 'n_points': len(rows), 'n_new_points': len(new), 'n_points_of_the_stage_grid': len(first), 'n_fits_per_fold': len(traj),
           'n_fits_per_fold_last_start': int(n_todo), 's3_key_stored': u.s3['key'], 's3_cv_acc_stored': u.s3['cv'], 's3_acc_stored': u.s3['acc'],
           's3_key_from_the_table': bp3['key'], 's3_cv_acc_from_the_table': float(bp3['cv']), 's3_pick_same_as_stored': int(bp3['key'] == u.s3['key']),
           's4_key': bp4['key'], 's4_cv_acc': float(bp4['cv']), 's4_alpha': float(bp4['alpha']), 's4_net': str(bp4['net']), 's4_lr': float(bp4['lr']),
           's4_pat': int(bp4['pat']), 's4_cap': int(bp4['cap']), 's4_pick_stage': int(bp4['stage']), 's4_pick_changed': changed, 's4_n_pool': len(pool),
           's4_best_cv_acc_of_the_new_points': float(np.nanmax([float(r['cv']) for r in new])) if new else float('nan')}
    if changed:
        sc, ep, lim = qcp.refit(u.F_tr, u.y_tr, u.F_te, u.y_te, bp4, seed)
        out.update({'s4_acc': float(sc['acc']), 's4_refit': 1, 's4_refit_epochs': int(ep), 's4_refit_at_limit': int(lim)})
    else:
        out.update({'s4_acc': u.s3['acc'], 's4_refit': 0, 's4_refit_epochs': 0, 's4_refit_at_limit': 0})
    seen, cpu_sec = set(), 0.0
    for r in new:                                                 # seconds of the fits of the stage: every (network, alpha, learning rate) once
        t = (float(r['alpha']), str(r['net']), float(r['lr']))
        if t not in seen:
            seen.add(t)
            cpu_sec += float(r['fit_sec'])
    nz = {}
    for r in noise:                                               # a stored point fitted again: the last value if a fit was repeated after an interruption
        nz[r['key']] = r
    dn = [float(r['max_abs_diff_fold_acc']) for r in nz.values()]
    out.update({'s4_cv_fits_at_limit': int(sum(int(r['n_at_cap']) for r in new)), 's4_max_cv_epochs': int(max([int(r['ep_max']) for r in new] or [0])),
                's4_n_cv_fits_failed': int(sum(sum(np.isnan(float(r[f'f{f}'])) for f in range(5)) for r in new)), 's4_fit_cpu_sec': round(cpu_sec, 1),
                'n_stored_points_fitted_again': len(nz), 'n_stored_points_equal_in_all_folds': int(sum(d == 0.0 for d in dn)),
                'max_abs_diff_fold_acc_of_a_stored_point': float(np.nanmax(dn)) if dn else float('nan'),
                'max_abs_diff_cv_acc_of_a_stored_point': float(np.nanmax([abs(float(r['cv_stored']) - float(r['cv_again'])) for r in nz.values()])) if nz else float('nan'),
                'hosts_of_the_fits': ';'.join(meta['hosts']), 'cpu_models_of_the_fits': ';'.join(meta['cpu_models']), 'n_starts': int(meta['starts']),
                'stage4_code_md5': code_md5()})
    out.update(u.extra)
    out.update(P.provenance(t0))
    out['sec_all_starts'] = round(float(meta['sec']) + (time.time() - t0), 1)
    P.retry_io(P.write_json, part, out)
    log(f'{name} mlp4 done [{out["sec"]:.0f}s]')                  # timings only: no score is printed


class Stop(Exception):
    pass


def step_work(a):
    units = P.read_units(a.units)
    me = f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'pid' + str(os.getpid())))}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    claims = P.Claims(a.root, me)

    def on_term(sig, frm):                                        # time limit or preemption: give the unit back and leave
        raise Stop()
    signal.signal(signal.SIGTERM, on_term)
    log(f'worker {me} host={os.uname().nodename} cpu={P.cpu_model()} n_jobs={a.n_jobs} units={len(units)} start={time.strftime("%Y-%m-%d %H:%M:%S")}')
    n_done, failed = 0, set()
    while True:
        took = False
        for model, q, seed in units:
            name = P.unit_name(model, q, seed)
            if os.path.exists(pj(a.root, 'parts', 'arms', f'{name}__mlp4.json')) or name in failed:
                continue
            if q != 16 and not os.path.exists(pj(PROD, 'parts', 'arms', f'{name}__mlp_pca.json')):
                continue                                          # the main unit is not finished: nothing to extend yet
            while not P.can_write(a.root):
                log('    the pool refuses a write; waiting a minute')
                time.sleep(60)
            if not claims.take(f'{name}__mlp4'):
                continue
            took = True
            t0 = time.time()
            try:
                run_unit(model, q, seed, a)
                n_done += 1
            except Stop:
                _add_sec(a.root, name, time.time() - t0)
                claims.release()
                log(f'worker {me}: stopped by a signal while on {name}; the unit continues from its stored fits')
                return
            except Exception as e:
                failed.add(name)
                log(f'FAILED: {name} mlp4 ({type(e).__name__}: {e})')
            finally:
                claims.release()
            break
        if not took:
            break
    log(f'worker {me}: done, {n_done} units finished here, {len(failed)} failed here {sorted(failed)} end={time.strftime("%Y-%m-%d %H:%M:%S")}')


def _add_sec(root, name, sec):
    p = pj(root, 'meta', name + '.json')
    try:
        m = json.load(open(p))
        m['sec'] = float(m.get('sec', 0.0)) + float(sec)
        P.write_json(p, m)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', choices=['work', 'unit', 'selftest'], required=True)
    ap.add_argument('--units', default=None)
    ap.add_argument('--unit', default=None)
    ap.add_argument('--root', default=ROOT4)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    if a.step == 'work':
        step_work(a)
    else:
        model, q, seed = P.parse_unit(a.unit)
        if a.step == 'selftest':
            assert os.path.abspath(a.root) != os.path.abspath(ROOT4), 'the self-test needs a folder of its own'
        else:
            assert seed in SEEDS, 'not a seed of the subset of amendment 8'
        run_unit(model, q, seed, a, selftest=(a.step == 'selftest'))
    log('step done')


if __name__ == '__main__':
    main()
