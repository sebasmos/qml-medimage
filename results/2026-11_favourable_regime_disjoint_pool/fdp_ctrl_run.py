#!/usr/bin/env python
"""fdp_ctrl_run.py: Tier 2b comparator controls (< 500 CPU hours each) for bsp_r2 on 18 patient-disjoint subsets.

Design, CPU-hour budget (< 500 CPU-h run; >= 500 CPU-h not run), and rules: RUNBOOK.md of this folder.
Imports stored scripts directly without editing them:
  - results/2026-11_bands_disjoint_pool/dp_run.py (exact 18 disjoint subsets, SHUFFLE_SEED = 20261125)
  - results/2026-11_favourable_regime_widegrid2/wg2_run.py (widened SVM/logreg stages 0..6, cap 50M)
  - results/2026-11_favourable_regime_comparators/cmp_run.py (closed-form KRR, retuned PCA HGB, OversampleMLP)
  - results/2026-11_favourable_regime_comparators_mlp/qcp_grid.py and qcp_run.py (SnapMLP stage 0 PCA+full and stage 1 PCA)

Outputs: one atomic aggregate CSV per (model, q, subset) under parts/t2b_*.csv (or smoke/ when --smoke).
Zero patient IDs, row indices, embeddings, labels, kernels, or per-row predictions are written or printed.
Completed units are skipped so requeued tasks resume cleanly.
"""
import argparse
import gc
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
WG2_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_widegrid2')
CMP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators')
QCP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp')

sys.path.insert(0, REPO)
sys.path.insert(0, QCP_DIR)
_pp = os.environ.get('PYTHONPATH', '')
os.environ['PYTHONPATH'] = ':'.join(x for x in (QCP_DIR, REPO, _pp) if x)

VARIANT = 'bsp_r2'
MODEL_TO_DP = {'medsiglip-448': 'medsiglip-v2', 'rad-dino': 'rad-dino'}
NOCAP_LIMIT_SEC = 1800
warnings.filterwarnings('ignore', category=ConvergenceWarning)


def _load_module(name, path, register=False):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Preserve BLAS thread settings when importing dp_run.py.
_SAVED_ENV = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
dp = _load_module('dp_run_ref', os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'dp_run.py'))
for _k, _v in _SAVED_ENV.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v

wg2 = _load_module('wg2_run', os.path.join(WG2_DIR, 'wg2_run.py'))
cmp = _load_module('cmp_run', os.path.join(CMP_DIR, 'cmp_run.py'))
cmp.wg2, cmp.data, cmp.geometry, cmp.kernels = wg2, wg2.data, wg2.geometry, wg2.kernels
G = _load_module('qcp_grid', os.path.join(QCP_DIR, 'qcp_grid.py'), register=True)
qcp = _load_module('qcp_run', os.path.join(QCP_DIR, 'qcp_run.py'))
qcp.cmp = cmp

assert wg2.CAP_Q == 50_000_000 and wg2.CAP_RBF == 50_000_000
with open(os.path.join(QCP_DIR, 'stage_grids.json')) as _f:
    STAGE_GRIDS = json.load(_f)['stages']

POOL_DIR = os.environ.get('FDP_POOL_DIR', dp.POOL_DIR)
SUBSETS = dp.make_subsets(dp.N_POOL)
_POOL_CACHE = {}


def load_pool_cached(model):
    dp_key = MODEL_TO_DP[model]
    if dp_key not in _POOL_CACHE:
        path = os.path.join(POOL_DIR, dp.POOL_FILES[dp_key])
        p = np.load(path)
        X = p['X'].astype(np.float64)
        y = p['y'].astype(np.int64)
        assert len(X) == dp.N_POOL and len(y) == dp.N_POOL, (model, X.shape, y.shape)
        _POOL_CACHE[dp_key] = (X, y)
    return _POOL_CACHE[dp_key]


def _nocap_rbf_worker(conn, X_tr, y_tr, tr, va, C, gamma, seed, X_te=None, y_te=None):
    for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_v] = '1'
    t0 = time.time()
    try:
        clf = SVC(kernel='rbf', class_weight='balanced', random_state=seed, C=C, gamma=gamma, max_iter=-1)
        if X_te is None:
            clf.fit(X_tr[tr], y_tr[tr])
            val = float(accuracy_score(y_tr[va], clf.predict(X_tr[va])))
            conn.send(('ok', val, int(np.max(clf.n_iter_)), round(time.time() - t0, 2)))
        else:
            clf.fit(X_tr, y_tr)
            sc = wg2.test_scores(y_te, clf.predict(X_te), clf.decision_function(X_te))
            conn.send(('ok', sc, int(np.max(clf.n_iter_)), round(time.time() - t0, 2)))
    except Exception as exc:
        conn.send(('err', f'{type(exc).__name__}: {exc}', 0, round(time.time() - t0, 2)))
    finally:
        conn.close()


def _nocap_precomp_worker(conn, K_tr, y_tr, tr, va, C, seed, K_te=None, y_te=None):
    for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_v] = '1'
    t0 = time.time()
    try:
        clf = SVC(kernel='precomputed', class_weight='balanced', random_state=seed, C=C, max_iter=-1)
        if K_te is None:
            clf.fit(K_tr[np.ix_(tr, tr)], y_tr[tr])
            val = float(accuracy_score(y_tr[va], clf.predict(K_tr[np.ix_(va, tr)])))
            conn.send(('ok', val, int(np.max(clf.n_iter_)), round(time.time() - t0, 2)))
        else:
            clf.fit(K_tr, y_tr)
            sc = wg2.test_scores(y_te, clf.predict(K_te), clf.decision_function(K_te))
            conn.send(('ok', sc, int(np.max(clf.n_iter_)), round(time.time() - t0, 2)))
    except Exception as exc:
        conn.send(('err', f'{type(exc).__name__}: {exc}', 0, round(time.time() - t0, 2)))
    finally:
        conn.close()


def run_bounded_spawn(worker_fn, job_args_list, n_jobs, limit_sec=NOCAP_LIMIT_SEC):
    """Run independent fits in spawn processes with a hard per-fit wall-clock guard."""
    if not job_args_list:
        return []
    ctx = mp.get_context('spawn')
    results = [None] * len(job_args_list)
    active = []  # list of (idx, proc, recv_conn, t_start)
    next_i = 0
    max_workers = max(1, min(int(n_jobs), len(job_args_list)))

    while next_i < len(job_args_list) or active:
        while next_i < len(job_args_list) and len(active) < max_workers:
            recv_c, send_c = ctx.Pipe(duplex=False)
            p = ctx.Process(target=worker_fn, args=(send_c,) + job_args_list[next_i])
            p.start()
            send_c.close()
            active.append((next_i, p, recv_c, time.time()))
            next_i += 1
        still = []
        now = time.time()
        for idx, p, recv_c, ts in active:
            if not p.is_alive():
                p.join()
                if recv_c.poll():
                    results[idx] = recv_c.recv()
                else:
                    results[idx] = ('err', f'exitcode={p.exitcode}', 0, round(now - ts, 2))
                recv_c.close()
            elif now - ts >= limit_sec:
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join()
                results[idx] = ('timeout', None, 0, round(now - ts, 2))
                recv_c.close()
            else:
                still.append((idx, p, recv_c, ts))
        active = still
        if active:
            time.sleep(0.2)
    return results


def arm_quantum_with_nocap(K_tr, y_tr, K_te, y_te, folds, seed, n_jobs):
    """Exact wg2.arm_quantum (stages 0..6, cap 50M) plus no-cap refit if any stage-5 fit hits 50M."""
    out = wg2.arm_quantum(K_tr, y_tr, K_te, y_te, seed, n_jobs)
    Cs5 = wg2.svm_C(5)
    capped_by_C = [int(x) for x in out['q_cv_capped_by_C'].split(';')]
    Cs_all = wg2.svm_C(wg2.K_TOP)
    k5_capped_cv = sum(capped_by_C[Cs_all.index(c)] for c in Cs5)
    out['q_k5_cv_capped_50m'] = int(k5_capped_cv)
    if k5_capped_cv == 0 and int(out['k5_q_pick_capped']) == 0:
        for suf in ('C', 'cv_acc', 'acc', 'bacc', 'f1', 'auc'):
            out[f'k5_q_nocap_{suf}'] = out[f'k5_q_{suf}']
        out.update({'k5_q_nocap_pick_changed': 0, 'q_k5_nocap_ended': 0, 'q_k5_nocap_timed_out': 0,
                    'k5_q_nocap_final_ended': 1, 'q_k5_nocap_sec': 0.0})
        return out

    # Rare fallback if any QSVM stage-5 fit ever hits 50M iterations.
    t0 = time.time()
    cv_jobs = [(K_tr, y_tr, tr, va, C, seed, None, None) for C in Cs5 for tr, va in folds]
    res = run_bounded_spawn(_nocap_precomp_worker, cv_jobs, n_jobs)
    ended = sum(r[0] == 'ok' for r in res)
    tout = sum(r[0] == 'timeout' for r in res)
    # Build CV means (fallback to capped cv if timeout)
    cv_cap = {float(kv.split('=')[0]): float(kv.split('=')[1]) for kv in out['q_cv_by_C'].split(';')}
    means = []
    for ci, C in enumerate(Cs5):
        fres = res[ci * 5:(ci + 1) * 5]
        if all(r[0] == 'ok' for r in fres):
            means.append(float(np.mean([r[1] for r in fres])))
        else:
            means.append(cv_cap[C])
    best_i = wg2.first_max(means)
    best_C = Cs5[best_i]
    f_res = run_bounded_spawn(_nocap_precomp_worker, [(K_tr, y_tr, None, None, best_C, seed, K_te, y_te)], 1)[0]
    if f_res[0] == 'ok':
        sc = f_res[1]
        final_ended = 1
    else:
        sc = {m: out[f'k5_q_{m}'] for m in ('acc', 'bacc', 'f1', 'auc')}
        final_ended = 0
    out.update({
        'k5_q_nocap_C': best_C, 'k5_q_nocap_cv_acc': float(means[best_i]),
        'k5_q_nocap_pick_changed': int(best_C != out['k5_q_C']),
        'q_k5_nocap_ended': int(ended), 'q_k5_nocap_timed_out': int(tout),
        'k5_q_nocap_final_ended': int(final_ended), 'q_k5_nocap_sec': round(time.time() - t0, 1),
    })
    for m, v in sc.items():
        out[f'k5_q_nocap_{m}'] = v
    return out


def arm_rbf_with_nocap(F_tr, y_tr, F_te, y_te, folds, s_pca, seed, n_jobs):
    """Exact wg2.arm_classical('rbf', k_top=6, cap=50M) plus no-cap refit of every capped stage-5 fit."""
    t = time.time()
    k_top = wg2.K_TOP
    cap = wg2.CAP_RBF
    gam = wg2.gamma_list(k_top, s_pca)
    cands = [(C, gv, gname, gnum) for C in wg2.svm_C(k_top) for gname, gv, gnum in gam]
    with parallel_backend('loky', inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(
            delayed(wg2._cv_one)('rbf', c[:2], seed, F_tr, y_tr, tr, va, cap)
            for c in cands for tr, va in folds
        )
    acc_mat = np.array([r[0] for r in res], dtype=np.float64).reshape(len(cands), 5)
    cap_mat = np.array([r[1] for r in res], dtype=int).reshape(len(cands), 5)
    cv = np.average(acc_mat, axis=1)
    ncap = cap_mat.sum(axis=1)

    stage_indices = {}
    picks = {}
    for k in range(k_top + 1):
        Cg = wg2.svm_C(k)
        names = [g[0] for g in wg2.gamma_list(k, s_pca)]
        idx = [i for C in Cg for n in names for i, c in enumerate(cands) if c[0] == C and c[2] == n]
        stage_indices[k] = idx
        picks[k] = idx[wg2.first_max(cv[idx])]

    uniq = sorted(set(picks.values()))
    with parallel_backend('loky', inner_max_num_threads=1):
        fin = dict(zip(uniq, Parallel(n_jobs=n_jobs)(
            delayed(wg2._final_one)('rbf', cands[i][:2], seed, F_tr, y_tr, F_te, y_te, cap) for i in uniq
        )))

    out = {'rbf_n_cv_fits_capped': int(ncap.sum()), 'rbf_n_cv_fits': int(5 * len(cands))}
    allC = sorted(set(c[0] for c in cands))
    out['rbf_cv_by_C'] = ';'.join(f'{C:g}={max(cv[i] for i, c in enumerate(cands) if c[0] == C):.6f}' for C in allC)
    out['rbf_cv_capped_by_C'] = ';'.join(str(int(sum(ncap[i] for i, c in enumerate(cands) if c[0] == C))) for C in allC)
    out['rbf_cv_gamma_by_C'] = ';'.join(
        f"{C:g}={max(((cv[i], -i, c[2]) for i, c in enumerate(cands) if c[0] == C))[2]}" for C in allC
    )
    for k in range(k_top + 1):
        i = picks[k]
        C = cands[i][0]
        Cg = wg2.svm_C(k)
        nums = [g[2] for g in wg2.gamma_list(k, s_pca)]
        out.update({
            f'k{k}_rbf_C': C, f'k{k}_rbf_cv_acc': float(cv[i]),
            f'k{k}_rbf_C_lo': int(C == Cg[0]), f'k{k}_rbf_C_hi': int(C == Cg[-1]),
            f'k{k}_rbf_pick_capped': fin[i][1],
            f'k{k}_rbf_gamma': cands[i][2], f'k{k}_rbf_gamma_value': cands[i][3],
            f'k{k}_rbf_gamma_lo': int(cands[i][3] <= min(nums)),
            f'k{k}_rbf_gamma_hi': int(cands[i][3] >= max(nums)),
        })
        for m, v in fin[i][0].items():
            out[f'k{k}_rbf_{m}'] = v
    out['rbf_sec'] = round(time.time() - t, 1)

    # No-iteration-cap refit of EVERY stage-5 CV fit that hit 50M iterations (and final pick if needed).
    t_nc = time.time()
    idx5 = stage_indices[5]
    capped_pairs = [(ci, f) for ci in idx5 for f in range(5) if cap_mat[ci, f] == 1]
    acc_mat_nc = acc_mat.copy()
    nocap_ended, nocap_tout, nocap_max_iter, nocap_max_sec = 0, 0, 0, 0.0
    if capped_pairs:
        nc_jobs = [
            (F_tr, y_tr, folds[f][0], folds[f][1], cands[ci][0], cands[ci][1], seed, None, None)
            for ci, f in capped_pairs
        ]
        nc_res = run_bounded_spawn(_nocap_rbf_worker, nc_jobs, n_jobs)
        for (ci, f), r in zip(capped_pairs, nc_res):
            status, val, n_it, sec = r
            if status == 'ok':
                acc_mat_nc[ci, f] = float(val)
                nocap_ended += 1
                nocap_max_iter = max(nocap_max_iter, int(n_it))
                nocap_max_sec = max(nocap_max_sec, float(sec))
            elif status == 'timeout':
                nocap_tout += 1
                nocap_max_sec = max(nocap_max_sec, float(sec))
    cv_nc = np.average(acc_mat_nc, axis=1)
    best5_nc = idx5[wg2.first_max(cv_nc[idx5])]
    pick_changed = int(best5_nc != picks[5])
    if pick_changed == 0 and int(fin[picks[5]][1]) == 0:
        sc_nc = fin[picks[5]][0]
        final_ended = 1
        final_iter = 0
    else:
        f_res = run_bounded_spawn(
            _nocap_rbf_worker,
            [(F_tr, y_tr, None, None, cands[best5_nc][0], cands[best5_nc][1], seed, F_te, y_te)],
            1,
        )[0]
        if f_res[0] == 'ok':
            sc_nc = f_res[1]
            final_ended = 1
            final_iter = int(f_res[2])
            nocap_max_iter = max(nocap_max_iter, final_iter)
            nocap_max_sec = max(nocap_max_sec, float(f_res[3]))
        else:
            sc_nc, _ = wg2._final_one('rbf', cands[best5_nc][:2], seed, F_tr, y_tr, F_te, y_te, cap)
            final_ended = 0
            final_iter = 0

    out.update({
        'rbf_k5_cv_capped_50m': int(len(capped_pairs)),
        'rbf_k5_nocap_ended': int(nocap_ended),
        'rbf_k5_nocap_timed_out': int(nocap_tout),
        'rbf_k5_nocap_max_iter': int(nocap_max_iter),
        'rbf_k5_nocap_max_sec': round(nocap_max_sec, 1),
        'k5_rbf_nocap_C': cands[best5_nc][0],
        'k5_rbf_nocap_gamma': cands[best5_nc][2],
        'k5_rbf_nocap_gamma_value': cands[best5_nc][3],
        'k5_rbf_nocap_cv_acc': float(cv_nc[best5_nc]),
        'k5_rbf_nocap_pick_changed': pick_changed,
        'k5_rbf_nocap_final_ended': int(final_ended),
        'rbf_k5_nocap_sec': round(time.time() - t_nc, 1),
    })
    for m, v in sc_nc.items():
        out[f'k5_rbf_nocap_{m}'] = v
    return out


def run_mlp_stages(fs, X_tr, y_tr, X_te, y_te, folds, stages_to_run, seed, n_jobs, do_check_path=False):
    """Run SnapMLP trajectories (qcp_run.traj_fold) over stage 0 (and stage 1 for PCA) in one shared pass."""
    t0 = time.time()
    # Collect required (pat, cap) variants per unique trajectory across requested stages.
    traj_variants = {}
    point_meta = {}  # key -> (first_stage, order_in_first_stage, alpha, net, lr, pat, cap)
    for k in stages_to_run:
        lists = STAGE_GRIDS[str(k)][fs]
        assert lists is not None
        pats = G.values('pat', *lists['pat'])
        for order_i, p in enumerate(G.points(lists)):
            kk = G.key(*p)
            if kk not in point_meta:
                point_meta[kk] = (k, order_i, float(p[0]), p[1], float(p[2]), int(p[3]), int(G.cap_of(*p)))
        for t in G.trajectories(lists):
            s = traj_variants.setdefault(t, set())
            for pat in pats:
                s.add((int(pat), int(G.cap_of(*t, pat))))

    todo = sorted(traj_variants.keys(), key=lambda t: -qcp.n_weights(t[1], X_tr.shape[1]))
    jobs = [(t, f, sorted(traj_variants[t])) for t in todo for f in range(len(folds))]
    with parallel_backend('loky', inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(
            delayed(qcp.traj_fold)(X_tr, y_tr, folds[f][0], folds[f][1], t[0], t[1], t[2], vs, seed)
            for t, f, vs in jobs
        )

    rows = []
    n_at_cap_total = 0
    max_ep_total = 0
    n_failed_total = 0
    for ti, t in enumerate(todo):
        vs = sorted(traj_variants[t])
        rr = res[ti * len(folds):(ti + 1) * len(folds)]
        for vi, (pat, cap) in enumerate(vs):
            kk = G.key(t[0], t[1], t[2], pat)
            st_k, ord_i, alpha, net, lr, pat_i, cap_i = point_meta[kk]
            acc = np.array([r[0][vi][0] for r in rr], dtype=float)
            ep = [r[0][vi][1] for r in rr]
            at_c = sum(r[0][vi][2] for r in rr)
            n_at_cap_total += int(at_c)
            max_ep_total = max(max_ep_total, int(max(ep)))
            n_failed_total += int(np.isnan(acc).sum())
            row = {
                'key': kk, 'stage': st_k, 'order': ord_i,
                'alpha': alpha, 'net': G.net_str(net), 'lr': lr, 'pat': pat_i, 'cap': cap_i,
                'cv': float(np.average(acc)),
            }
            for f in range(len(folds)):
                row[f'f{f}'] = float(acc[f])
            rows.append(row)

    out = {
        f'{fs}_mlp_n_trajectories': len(todo),
        f'{fs}_mlp_cv_fits_at_limit': int(n_at_cap_total),
        f'{fs}_mlp_max_cv_epochs': int(max_ep_total),
        f'{fs}_mlp_n_cv_fits_failed': int(n_failed_total),
    }
    prev_key = None
    prev_refit = None
    for k in stages_to_run:
        tag = f'{fs}_mlp_s{k}'
        lists = STAGE_GRIDS[str(k)][fs]
        bp, pool = qcp.pick_of(rows, k)
        if prev_key == bp['key']:
            sc, ep, lim = prev_refit
        else:
            sc, ep, lim = qcp.refit(X_tr, y_tr, X_te, y_te, bp, seed)
            prev_key = bp['key']
            prev_refit = (sc, ep, lim)
        out.update({
            f'{tag}_cv_acc': float(bp['cv']),
            f'{tag}_alpha': float(bp['alpha']),
            f'{tag}_net': str(bp['net']),
            f'{tag}_lr': float(bp['lr']),
            f'{tag}_pat': int(bp['pat']),
            f'{tag}_cap': int(bp['cap']),
            f'{tag}_pick_stage': int(bp['stage']),
            f'{tag}_n_pool': int(len(pool)),
            f'{tag}_refit_epochs': int(ep),
            f'{tag}_refit_at_limit': int(lim),
        })
        for ax in G.AXES:
            pos = G.pos_of(ax, bp[ax])
            out[f'{tag}_{ax}_lo'] = int(pos == lists[ax][0])
            out[f'{tag}_{ax}_hi'] = int(pos == lists[ax][1])
        for m, v in sc.items():
            out[f'{tag}_{m}'] = v
        if k == 0 and do_check_path:
            rows_s0 = [r for r in rows if r['stage'] == 0]
            cp = qcp.check_path(fs, rows_s0, X_tr, y_tr, X_te, y_te, seed, n_jobs, bp, sc['acc'])
            out.update(cp)
            print(f'  check_path({fs} s0 vs GridSearchCV): max|diff_fold|={cp[f"{fs}_gs_max_abs_diff_fold_acc"]:.1e} '
                  f'same_pick={cp[f"{fs}_gs_same_pick"]} |diff_test|={cp[f"{fs}_gs_absdiff_test_acc"]:.1e}', flush=True)
    out[f'{fs}_mlp_sec'] = round(time.time() - t0, 1)
    return out


def run_one(model, q, subset, n_jobs, out_dir, do_check_path=False):
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f't2b_{wg2.MODEL_LABEL[model]}_{VARIANT}_q{int(q)}_k{int(subset):02d}.csv')
    if os.path.exists(dest):
        print(f'skip (done): {os.path.basename(dest)}', flush=True)
        return

    t0 = time.time()
    X_pool, y_pool = load_pool_cached(model)
    k = int(subset)
    idx = SUBSETS[k]
    X_tr, y_tr_ins, _, _, X_te, _ = wg2.data.split_like_qsvm(X_pool[idx], y_pool[idx], k)
    F_tr, F_te = wg2.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    test_out = int((np.abs(F_te) > 1.0 + 1e-12).any(axis=1).sum())
    max_te_ang = float(np.abs(F_te).max())
    sc = StandardScaler().fit(X_tr)
    G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
    del X_tr, X_te

    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    Kq_u, _, _ = wg2.kernels.featuremap_kernels(wg2.kernels.variant_by_name(VARIANT), F_u, F_u[:1])
    s_pca = wg2.kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = wg2.geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    del Kr_u
    y01 = wg2.canonical(syn['huang'])
    y_tr, y_te = y01[:N], y01[N:]
    t_k = time.time() - t0

    row = {
        'prep': 'train_only', 'model': wg2.MODEL_LABEL[model], 'variant': VARIANT,
        'q': int(q), 'seed': k, 'subset': k, 'shuffle_seed': int(dp.SHUFFLE_SEED), 'label': 'huang',
        'n_train': N, 'n_test': n_te,
        'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
        'test_rows_outside_range': test_out, 'max_abs_test_angle': max_te_ang,
        'rbf_gamma_scale': float(s_pca), 'full_gamma_scale': float(1.0 / (G_tr.shape[1] * G_tr.var())),
        'cap_q': wg2.CAP_Q, 'cap_rbf': wg2.CAP_RBF, 'cap_full': wg2.CAP_FULL,
        'host': os.uname().nodename,
    }
    ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and
          min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
    row['degenerate'] = int(not ok)

    if ok:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=k).split(np.zeros(N), y_tr))
        # 1. Widened QSVM + no-cap check + closed-form quantum KRR (before freeing Kq_u)
        row.update(arm_quantum_with_nocap(Kq_u[:N, :N], y_tr, Kq_u[N:, :N], y_te, folds, k, n_jobs))
        row.update(cmp.arm_krr('krr_q', [('quantum', float('nan'), lambda: Kq_u)], y_tr, y_te, k))
        del Kq_u

        # 2. Widened RBF SVM (stages 0..6, cap 50M) + stage-5 no-cap refit of capped fits
        row.update(arm_rbf_with_nocap(F_tr, y_tr, F_te, y_te, folds, s_pca, k, n_jobs))

        # 3. Widened linear SVM, PCA logreg, full RBF SVM, full logreg (stages 0..4)
        row.update(wg2.arm_classical('lin', 'lin', F_tr, y_tr, F_te, y_te, k, n_jobs))
        row.update(wg2.arm_classical('pca_logreg', 'logreg', F_tr, y_tr, F_te, y_te, k, n_jobs))
        row.update(wg2.arm_classical('full_rbf', 'rbf', G_tr, y_tr, G_te, y_te, k, n_jobs,
                                     s=row['full_gamma_scale'], cap=wg2.CAP_FULL))
        row.update(wg2.arm_classical('full_logreg', 'logreg', G_tr, y_tr, G_te, y_te, k, n_jobs))

        # 4. Closed-form RBF KRR (156 grid points)
        grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g)))
                 for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
        row.update(cmp.arm_krr('krr_rbf', grams, y_tr, y_te, k))

        # 5. Retuned gradient boosting on PCA (72 pts; full_hgb_rt >= 500 CPU-h NOT RUN)
        row.update(cmp.arm_grid('pca_hgb_rt', 'hgb', F_tr, y_tr, F_te, y_te, k, n_jobs))

        # 6. Retuned MLP: stage 0 + stage 1 on PCA (116 shared trajectories), stage 0 on full (48 trajectories)
        #    (stage 1 full and stages 2..4 are >= 500 CPU-h and NOT RUN)
        row.update(run_mlp_stages('pca', F_tr, y_tr, F_te, y_te, folds, [0, 1], k, n_jobs, do_check_path=do_check_path))
        row.update(run_mlp_stages('full', G_tr, y_tr, G_te, y_te, folds, [0], k, n_jobs, do_check_path=False))

    row['sec_kernels'] = round(t_k, 1)
    row['sec_total'] = round(time.time() - t0, 1)
    tmp = dest + f'.tmp{os.getpid()}'
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    if ok:
        print(f"t2b {row['model']} q={q} k={k:02d} | q5={row['k5_q_acc']:.3f} rbf5={row['k5_rbf_acc']:.3f} "
              f"rbf5nc={row['k5_rbf_nocap_acc']:.3f}(cap50m={row['rbf_k5_cv_capped_50m']}) "
              f"krr_q={row['krr_q_acc']:.3f} krr_r={row['krr_rbf_acc']:.3f} "
              f"mlp0={row['pca_mlp_s0_acc']:.3f} mlp1={row['pca_mlp_s1_acc']:.3f} "
              f"hgb={row['pca_hgb_rt_acc']:.3f} [{row['sec_kernels']:.0f}s kern, {row['sec_total']:.0f}s tot]",
              flush=True)
    else:
        print(f"t2b {row['model']} q={q} k={k:02d} DEGENERATE", flush=True)
    gc.collect()


def all_units():
    """All 180 bsp_r2 units ordered by (q, model, subset) so strided slicing balances q=16 evenly."""
    return [(m, q, k) for q in wg2.Q_LIST for m in wg2.MODEL_LIST for k in range(dp.K_SUBSETS)]


def run_task(task_id, n_jobs, out_dir):
    assert 0 <= task_id < 60, f'task_id out of range: {task_id}'
    units = all_units()[task_id::60]
    print(f't2b task={task_id} n_units={len(units)} units={units} n_jobs={n_jobs} host={os.uname().nodename}', flush=True)
    for model, q, k in units:
        run_one(model, q, k, n_jobs, out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--task', type=int)
    ap.add_argument('--model', choices=wg2.MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--subset', type=int)
    ap.add_argument('--pool-dir', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    a = ap.parse_args()

    global POOL_DIR
    if a.pool_dir:
        POOL_DIR = a.pool_dir

    if a.smoke:
        cmp.selftest()
        smoke_dir = os.path.join(HERE, 'smoke')
        run_one('rad-dino', 4, 0, a.n_jobs, smoke_dir, do_check_path=True)
    elif a.task is not None:
        run_task(a.task, a.n_jobs, a.out)
    elif a.subset is not None:
        models = [a.model] if a.model else wg2.MODEL_LIST
        qs = [a.q] if a.q else wg2.Q_LIST
        for model in models:
            for q in qs:
                run_one(model, q, a.subset, a.n_jobs, a.out)
    else:
        sys.exit('specify --smoke, --task <0..59>, or --subset <0..17>')
    print('fdp_ctrl_run finished', flush=True)


if __name__ == '__main__':
    main()
