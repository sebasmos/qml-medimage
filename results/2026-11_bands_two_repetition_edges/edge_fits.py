#!/usr/bin/env python
"""edge_fits.py: grid fits of the class-weighted kernel SVMs with no iteration cap and a wall-clock limit per fit.

The estimators are those of results/2026-11_bands_tuned_quantum_widegrid/run.py (its _svc); only max_iter is changed:
  quantum arm  SVC(kernel='precomputed', C, class_weight='balanced', max_iter=-1)
  RBF arm      SVC(kernel='rbf', C, gamma, class_weight='balanced', random_state=seed, max_iter=-1)
Every fit runs in its own child process (fork), so that a fit can be stopped at the limit: the pattern of
results/2026-11_favourable_regime_svm_converged/svc_run.py. A fit that has not ended after `limit` seconds of wall
clock is stopped and the same fit is run with the iteration cap of the wide-grid runs (20,000,000); that fit stays a
candidate with the scores it reached (selection A of that runbook, and the convention of the wide-grid runs). Both
facts are recorded per fit: `stopped` (the fit without a cap did not end within the limit) and `hit_cap` (the
replacement reached the cap).

Two processes on purpose, as in that script: the caller builds the kernels with threaded linear algebra, writes the
arrays of the unit to a node-local folder and starts this file as a new single-threaded process, which forks one child
per fit. No threaded library has run in the process that forks.

  python edge_fits.py --tmp DIR --limit SECONDS --n_jobs 8        (called by write_and_fit below)

Input in DIR: spec.json, ytr.npy, folds.npz, Ftr.npy, Fte.npy, and per quantum bandwidth i Ktr_i.npy, Kte_i.npy.
Output in DIR: out.npz (per grid point: inner-CV F1, test predictions and decision values of the refit, counts) and
fits.csv (one row per fit: seconds, iterations, stopped, hit_cap; no per-row field).
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from multiprocessing.connection import wait as mp_wait

import numpy as np

CAP = 20_000_000                    # iteration cap of the replacement fit: the cap of the wide-grid runs
N_FOLDS = 5
G = {}                              # arrays of the unit, read by the child processes (fork, copy on write)


def _f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, pos_label=1, zero_division=0))


def _svc(kind, C, gamma, seed, max_iter):
    from sklearn.svm import SVC
    if kind == 'q':
        return SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=max_iter)
    return SVC(kernel='rbf', C=C, gamma=gamma, class_weight='balanced', random_state=seed, max_iter=max_iter)


def _work(task, max_iter):
    """One fit. task = (kind, index of the bandwidth, C, fold); fold -1 is the refit on all training rows."""
    import warnings
    warnings.filterwarnings('ignore')
    kind, bi, C, fold = task
    t0 = time.time()
    y = G['ytr']
    gamma = G['gammas'][bi] if kind == 'rbf' else None
    clf = _svc(kind, C, gamma, G['seed'], max_iter)
    X = G['Ktr'][bi] if kind == 'q' else G['Ftr']
    if fold >= 0:
        tr, va = G['folds'][fold]
        if kind == 'q':
            clf.fit(X[np.ix_(tr, tr)], y[tr])
            p = clf.predict(X[np.ix_(va, tr)])
        else:
            clf.fit(X[tr], y[tr])
            p = clf.predict(X[va])
        out = {'f1': _f1(y[va], p)}
    else:
        clf.fit(X, y)
        Xte = G['Kte'][bi] if kind == 'q' else G['Fte']
        out = {'pred': np.asarray(clf.predict(Xte)).astype(np.int8), 'score': np.asarray(clf.decision_function(Xte), dtype=np.float64),
               'n_sv': int(clf.n_support_.sum())}
    out.update(hit_cap=int(clf.fit_status_), n_iter=int(np.max(clf.n_iter_)), sec=time.time() - t0)
    return out


def _child(conn, task, max_iter):
    try:
        res = _work(task, max_iter)
    except Exception as e:                                   # reported to the parent, which stops the unit
        res = {'error': repr(e)}
    conn.send(res)
    conn.close()


def run_pool(tasks, n_jobs, limit):
    """One child process per fit, at most n_jobs at a time. Returns {task: result}; result['stopped'] is 1 if the fit
    without a cap did not end within `limit` seconds and was replaced by the fit with the cap."""
    ctx = mp.get_context('fork')
    queue = [(t, -1) for t in tasks]
    running, results = {}, {}
    while queue or running:
        while queue and len(running) < n_jobs:
            task, mi = queue.pop(0)
            r, w = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(w, task, mi))
            p.start()
            w.close()
            running[r] = (task, mi, p, time.time())
        for r in mp_wait(list(running), timeout=0.2):
            task, mi, p, t0 = running.pop(r)
            try:
                res = r.recv()
            except EOFError:
                res = {'error': 'the child process ended without a result'}
            r.close()
            p.join()
            if 'error' in res:
                for _, _, q, _ in running.values():
                    q.terminate()
                raise RuntimeError(f'fit {task} failed: {res["error"]}')
            res['stopped'] = int(mi != -1)
            results[task] = res
        now = time.time()
        for r in [r for r, (task, mi, p, t0) in running.items() if mi == -1 and now - t0 > limit]:
            task, mi, p, t0 = running.pop(r)
            p.terminate()
            p.join()
            r.close()
            queue.insert(0, (task, CAP))                     # the same fit with the cap, next in line
    return results


def fit_step(tmp, limit, n_jobs):
    import warnings
    warnings.filterwarnings('ignore')
    from sklearn.metrics import f1_score          # noqa: F401  (loaded once here, so that the children do not import it again)
    from sklearn.svm import SVC                    # noqa: F401
    spec = json.load(open(os.path.join(tmp, 'spec.json')))
    G['seed'] = int(spec['seed'])
    G['ytr'] = np.load(os.path.join(tmp, 'ytr.npy'))
    z = np.load(os.path.join(tmp, 'folds.npz'))
    G['folds'] = [(z[f'tr{i}'], z[f'va{i}']) for i in range(N_FOLDS)]
    G['Ftr'], G['Fte'] = np.load(os.path.join(tmp, 'Ftr.npy')), np.load(os.path.join(tmp, 'Fte.npy'))
    G['Ktr'] = [np.load(os.path.join(tmp, f'Ktr_{i}.npy')) for i in range(len(spec['q_betas']))]
    G['Kte'] = [np.load(os.path.join(tmp, f'Kte_{i}.npy')) for i in range(len(spec['q_betas']))]
    G['gammas'] = spec['rbf_gammas']
    n_te = G['Fte'].shape[0]
    arms = [('q', spec['q_cs'], len(spec['q_betas'])), ('rbf', spec['rbf_cs'], len(spec['rbf_gammas']))]
    tasks = []
    for C in sorted(set(spec['q_cs']) | set(spec['rbf_cs']), reverse=True):          # largest C first: the long fits start first
        for kind, cs, nb in arms:
            if C in cs:
                tasks += [(kind, bi, C, f) for bi in range(nb) for f in [-1] + list(range(N_FOLDS))]
    t0 = time.time()
    res = run_pool(tasks, n_jobs, limit)
    out, fit_rows = {}, []
    for kind, cs, nb in arms:
        pts = [(C, bi) for C in cs for bi in range(nb)]
        n = len(pts)
        A = {'C': np.array([p[0] for p in pts], float), 'bi': np.array([p[1] for p in pts], int), 'cv_f1': np.zeros(n), 'folds_stopped': np.zeros(n, int),
             'folds_capped': np.zeros(n, int), 'cv_max_iter': np.zeros(n, np.int64), 'cv_max_sec': np.zeros(n), 'full_stopped': np.zeros(n, int),
             'full_capped': np.zeros(n, int), 'full_n_iter': np.zeros(n, np.int64), 'full_sec': np.zeros(n), 'n_sv': np.zeros(n, int),
             'pred': np.zeros((n, n_te), np.int8), 'score': np.zeros((n, n_te), np.float64)}
        for j, (C, bi) in enumerate(pts):
            f = [res[(kind, bi, C, k)] for k in range(N_FOLDS)]
            r = res[(kind, bi, C, -1)]
            A['cv_f1'][j] = float(np.mean([x['f1'] for x in f]))
            A['folds_stopped'][j], A['folds_capped'][j] = sum(x['stopped'] for x in f), sum(x['hit_cap'] for x in f)
            A['cv_max_iter'][j], A['cv_max_sec'][j] = max(x['n_iter'] for x in f), max(x['sec'] for x in f)
            A['full_stopped'][j], A['full_capped'][j], A['full_n_iter'][j], A['full_sec'][j], A['n_sv'][j] = r['stopped'], r['hit_cap'], r['n_iter'], r['sec'], r['n_sv']
            A['pred'][j], A['score'][j] = r['pred'], r['score']
            for k, x in [(k, f[k]) for k in range(N_FOLDS)] + [(-1, r)]:
                fit_rows.append((kind, bi, C, k, round(x['sec'], 3), x['n_iter'], x['stopped'], x['hit_cap']))
        for k, v in A.items():
            out[f'{kind}_{k}'] = v
    np.savez(os.path.join(tmp, 'out.npz'), **out)
    with open(os.path.join(tmp, 'fits.csv'), 'w') as fh:
        fh.write('arm,bw_index,C,fold,sec,n_iter,stopped,hit_cap\n')
        for row in fit_rows:
            fh.write(','.join(str(x) for x in row) + '\n')
    n_stop = sum(r[6] for r in fit_rows)
    print(f'fit step: {len(fit_rows)} fits, {n_stop} stopped at the limit of {limit:g} s and replaced by the capped fit, '
          f'{sum(r[7] for r in fit_rows)} at the cap, longest fit {max(r[4] for r in fit_rows):.0f} s, {time.time() - t0:.0f} s', flush=True)


def write_and_fit(tmp, seed, ytr, folds, Ftr, Fte, q_betas, q_kernels, q_cs, rbf_gammas, rbf_cs, limit, n_jobs):
    """Called by the run scripts: writes the arrays of one unit to the node-local folder `tmp`, starts the fit step as a
    new single-threaded process and returns its output (dict of arrays) and the per-fit table (list of lines).
    q_kernels: one (K_train, K_test) per quantum bandwidth, in the order of q_betas."""
    os.makedirs(tmp, exist_ok=True)
    json.dump({'seed': int(seed), 'q_betas': [float(b) for b in q_betas], 'q_cs': [float(c) for c in q_cs],
               'rbf_gammas': list(rbf_gammas), 'rbf_cs': [float(c) for c in rbf_cs]}, open(os.path.join(tmp, 'spec.json'), 'w'))
    np.save(os.path.join(tmp, 'ytr.npy'), np.asarray(ytr))
    np.savez(os.path.join(tmp, 'folds.npz'), **{f'tr{i}': tr for i, (tr, va) in enumerate(folds)}, **{f'va{i}': va for i, (tr, va) in enumerate(folds)})
    np.save(os.path.join(tmp, 'Ftr.npy'), Ftr)
    np.save(os.path.join(tmp, 'Fte.npy'), Fte)
    for i, (Ktr, Kte) in enumerate(q_kernels):
        np.save(os.path.join(tmp, f'Ktr_{i}.npy'), Ktr)
        np.save(os.path.join(tmp, f'Kte_{i}.npy'), Kte)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--tmp', tmp, '--limit', str(limit), '--n_jobs', str(n_jobs)], check=True, env=env)
    out = dict(np.load(os.path.join(tmp, 'out.npz')))
    fits = open(os.path.join(tmp, 'fits.csv')).read()
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    return out, fits


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--limit', type=float, required=True)
    ap.add_argument('--n_jobs', type=int, default=8)
    a = ap.parse_args()
    fit_step(a.tmp, a.limit, a.n_jobs)
