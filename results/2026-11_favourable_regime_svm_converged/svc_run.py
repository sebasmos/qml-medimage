#!/usr/bin/env python
"""
svc_run.py -- results/2026-11_favourable_regime_svm_converged: the three tuned kernel SVMs of the engineered-label
lead of bsp_r2 (quantum SVM, RBF SVM, linear SVM) fitted with no iteration cap, on the 200 units of
results/2026-11_favourable_regime_widegrid2, over their stored stage 5 grids.  Design, limit, rule: RUNBOOK.md.

  python svc_run.py --step build --unit rad-dino:4:0 --tmp /tmp/dir
      Builds the unit with the code of the second widening (wg2_run.py, imported through cmp_run.py of the
      comparators run, both without change): rows, split, reduced features, quantum kernel, engineered label.
      Features and labels are per-row data: they are stored once per unit outside git (WORK) so that a job that
      is preempted continues on the same numbers; the kernel goes to the node-local folder --tmp.
  python svc_run.py --step fit --unit rad-dino:4:0 --tmp /tmp/dir --mode production --limit SECONDS
      Pass "cap": every CV fit of the three arms with the estimators and the iteration caps of the stored run.
      Pass "nocap": the same fits with no iteration cap (libsvm max_iter = -1; liblinear with an iteration limit
      of 1e9, which is never reached), each in its own process, stopped after --limit seconds of wall clock.
      Then the selections of RUNBOOK section 4 and one scoring of the test rows per selection.
  python svc_run.py --step fit ... --mode profile --limit SECONDS
      Before the runbook is fixed: pass "cap" and its selection (the stored numbers must come out again), then
      only the fits that reached the cap are run with no cap, hardest first; seconds, iterations and whether
      the fit ended are kept, the accuracy of these fits is not.

Per unit: parts/fits/<unit>.csv (one row per fit: validation or test accuracy of that fit, iterations, seconds;
no rows, labels, kernels, scores or identifiers) and parts/unit/<unit>.csv (one row of aggregates).  A unit
that is run again resumes from its stored fits.

The two steps are separate processes on purpose: the build uses the threaded linear algebra of the stored run,
the fit step runs single-threaded and starts one child process per fit (fork), so a fit can be stopped at the
wall-clock limit.
"""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from multiprocessing.connection import wait as mp_wait

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')
OUT = '/orcd/pool/005/sebasmos/qfx_controls/svm_converged'
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
VARIANT = 'bsp_r2'
K_STAR = 5                                   # stage of the stored references (second widening)
ARMS = ['q', 'rbf', 'lin']
LIN_NOCAP = 1_000_000_000                    # liblinear needs a number; its convergence criterion ends the fit long before
METRICS = ['acc', 'bacc', 'f1', 'auc']
FIT_COLS = ['arm', 'pass', 'ci', 'C', 'gamma', 'fold', 'status', 'acc', 'bacc', 'f1', 'auc', 'n_iter', 'hit_cap', 'sec', 'limit_sec', 'host']

cmp = wg2 = None
U = {}                                       # arrays of the unit, read by the child processes (fork, copy on write)


def load_code():
    global cmp, wg2
    if cmp is None:
        spec = importlib.util.spec_from_file_location('cmp_run', os.path.join(CMP, 'cmp_run.py'))
        cmp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cmp)
        wg2 = cmp.load_wg2()
        assert wg2.CAP_Q == 50_000_000 and wg2.CAP_RBF == 50_000_000 and wg2.LIN_ITER == 20000, 'caps of the stored run expected'
        assert cmp.K_STAR == K_STAR and cmp.VARIANT == VARIANT
    return cmp, wg2


def code_md5():
    repo = os.path.dirname(RES)
    h = hashlib.md5()
    for f in [os.path.join(HERE, 'svc_run.py'), os.path.join(CMP, 'cmp_run.py'), os.path.join(WG2, 'wg2_run.py'),
              os.path.join(repo, 'qml_exact', 'data.py'), os.path.join(repo, 'qml_exact', 'kernels.py'),
              os.path.join(repo, 'qml_exact', 'geometry.py'), os.path.join(repo, 'qve', 'process.py')]:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


def unit_name(model, q, seed):
    return f'{MODEL_LABEL[model]}_{VARIANT}_q{q}_s{seed}'


# ----------------------------------------------------------------------------- step build
def step_build(model, q, seed, work, tmp):
    load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    data, kernels, geometry = cmp.data, cmp.kernels, cmp.geometry
    name = unit_name(model, q, seed)
    cache = os.path.join(work, name + '.npz')
    variant = kernels.variant_by_name(VARIANT)
    t0 = time.time()
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        F_tr, F_te, y_tr, y_te = z['F_tr'], z['F_te'], z['y_tr'], z['y_te']
        info = json.loads(str(z['info']))
        info['features_from_store'] = 1
        F_u = np.vstack([F_tr, F_te])
        Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
    else:
        # ---- as wg2_run.run_unit and cmp_run.run_unit, line by line (the full embedding is not needed here)
        X, y_ins, _, _ = data.load_xy_model(model, seed)
        X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, seed)
        del X
        F_tr, F_te = data.prepare_features(q, X_tr, X_te)
        del X_tr, X_te
        N, n_te = len(F_tr), len(F_te)
        F_u = np.vstack([F_tr, F_te])
        Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
        s_pca = kernels.gamma_scale(F_tr)
        Kr_u = rbf_kernel(F_u, gamma=s_pca)
        syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
        del Kr_u
        y01 = wg2.canonical(syn['huang'])
        y_tr, y_te = y01[:N], y01[N:]
        ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
        assert ok, 'degenerate label (none in the stored run)'
        info = {'n_train': int(N), 'n_test': int(n_te), 'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
                'rbf_gamma_scale': float(s_pca), 'host_build': os.uname().nodename, 'features_from_store': 0}
        tmpf = cache + f'.tmp{os.getpid()}.npz'
        np.savez(tmpf, F_tr=F_tr, F_te=F_te, y_tr=y_tr, y_te=y_te, info=np.array(json.dumps(info)))
        os.replace(tmpf, cache)
    info['sec_build'] = round(time.time() - t0, 1)
    info['host_kernel'] = os.uname().nodename
    os.makedirs(tmp, exist_ok=True)
    np.save(os.path.join(tmp, name + '_Kq.npy'), Kq_u)
    with open(os.path.join(tmp, name + '_info.json'), 'w') as f:
        json.dump(info, f)
    print(f"{name} built: N={info['n_train']}/{info['n_test']} features from store {info['features_from_store']} [{info['sec_build']:.0f}s]", flush=True)


# ----------------------------------------------------------------------------- one fit (runs in a child process)
def candidates(arm):
    """Stage 5 grids of the stored run, in its tie order.  (C, value passed as gamma, gamma name, numeric gamma)."""
    if arm == 'q':
        return [(C, None, '', np.nan) for C in wg2.svm_C(K_STAR)]
    if arm == 'rbf':
        return [(C, gv, gname, gnum) for C in wg2.svm_C(K_STAR) for gname, gv, gnum in wg2.gamma_list(K_STAR, U['s_pca'])]
    return [(C, None, '', np.nan) for C in wg2.svm_C(wg2.K_MAX)]          # linear SVM: its stored grid ends at stage 4


def cap_of(arm):
    return {'q': wg2.CAP_Q, 'rbf': wg2.CAP_RBF, 'lin': wg2.LIN_ITER}[arm]


def make_est(arm, cand, nocap):
    """The estimators of wg2_run.py; for the pass without a cap only max_iter is changed."""
    seed = U['seed']
    if arm == 'q':
        clf = wg2._q_svc(cand[0], seed)
    elif arm == 'rbf':
        clf = wg2.make_est('rbf', (cand[0], cand[1]), seed, wg2.CAP_RBF)
    else:
        clf = wg2.make_est('lin', (cand[0], None), seed)
    if nocap:
        clf.set_params(max_iter=LIN_NOCAP if arm == 'lin' else -1)
    return clf


def do_fit(arm, pas, ci, fold):
    from sklearn.metrics import accuracy_score
    t = time.time()
    cand = U['cands'][arm][ci]
    y_tr, y_te = U['y_tr'], U['y_te']
    clf = make_est(arm, cand, pas == 'nocap')
    out = {}
    if fold >= 0:
        tr, va = U['folds'][fold]
        if arm == 'q':
            clf.fit(U['K_tr'][np.ix_(tr, tr)], y_tr[tr])
            pred = clf.predict(U['K_tr'][np.ix_(va, tr)])
        else:
            clf.fit(U['F_tr'][tr], y_tr[tr])
            pred = clf.predict(U['F_tr'][va])
        out['acc'] = float(accuracy_score(y_tr[va], pred))
    else:
        if arm == 'q':
            clf.fit(U['K_tr'], y_tr)
            pred, score = clf.predict(U['K_te']), clf.decision_function(U['K_te'])
        else:
            clf.fit(U['F_tr'], y_tr)
            pred, score = clf.predict(U['F_te']), clf.decision_function(U['F_te'])
        out.update(wg2.test_scores(y_te, pred, score))
    n_iter = int(np.max(clf.n_iter_))
    out.update({'n_iter': n_iter, 'hit_cap': int(n_iter >= cap_of(arm)) if pas == 'cap' else int(arm == 'lin' and n_iter >= LIN_NOCAP),
                'sec': round(time.time() - t, 3)})
    return out


def _child(conn, args):
    warnings.filterwarnings('ignore')
    try:
        res = do_fit(*args)
        res['status'] = 'ok'
    except Exception as e:                                   # reported and counted, never silently dropped
        res = {'status': f'failed: {type(e).__name__}: {e}'[:200]}
    conn.send(res)
    conn.close()
    os._exit(0)


def run_pool(tasks, n_jobs, limit):
    """tasks: list of (arm, pass, ci, fold).  One child process per fit, at most n_jobs at a time.  A fit of the
    pass without a cap that has not ended after `limit` seconds of wall clock is stopped: status not_converged."""
    ctx = mp.get_context('fork')
    pending = list(tasks)[::-1]
    running = {}
    while pending or running:
        while pending and len(running) < n_jobs:
            key = pending.pop()
            r, w = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(w, key))
            p.start()
            w.close()
            running[r] = (key, p, time.time())
        for r in mp_wait(list(running), timeout=1.0):
            key, p, t0 = running.pop(r)
            try:
                res = r.recv()
            except EOFError:
                res = {'status': 'failed: the child process ended without a result'}
            r.close()
            p.join()
            yield key, res
        now = time.time()
        for r in [r for r, (key, p, t0) in running.items() if key[1] == 'nocap' and limit is not None and now - t0 > limit]:
            key, p, t0 = running.pop(r)
            p.kill()
            p.join()
            r.close()
            yield key, {'status': 'not_converged', 'sec': round(now - t0, 1)}


# ----------------------------------------------------------------------------- stored fits of the unit
class Fits:
    def __init__(self, path, limit):
        self.path, self.limit, self.rows = path, limit, {}
        if os.path.exists(path):
            df = pd.read_csv(path, dtype={'gamma': str, 'status': str}, keep_default_na=False, na_values=[''], float_precision='round_trip')
            for r in df.to_dict('records'):
                if r['pass'] == 'nocap' and r['status'] == 'not_converged' and float(r['limit_sec']) != float(limit):
                    continue                                 # stopped under another limit: run again
                self.rows[(r['arm'], r['pass'], int(r['ci']), int(r['fold']))] = r

    def has(self, key):
        return key in self.rows

    def add(self, key, res):
        arm, pas, ci, fold = key
        cand = U['cands'][arm][ci]
        row = {c: np.nan for c in FIT_COLS}
        row.update({'arm': arm, 'pass': pas, 'ci': ci, 'C': cand[0], 'gamma': cand[2], 'fold': fold, 'limit_sec': self.limit if pas == 'nocap' else np.nan,
                    'host': os.uname().nodename})
        row.update(res)
        self.rows[key] = row

    def save(self):
        tmp = self.path + f'.tmp{os.getpid()}'
        df = pd.DataFrame([self.rows[k] for k in sorted(self.rows, key=lambda k: (ARMS.index(k[0]), k[1], k[2], k[3]))])[FIT_COLS]
        df.to_csv(tmp, index=False)
        os.replace(tmp, self.path)

    def run(self, tasks, n_jobs, limit, blank_acc=False):
        todo = [t for t in tasks if not self.has(t)]
        last = time.time()
        for key, res in run_pool(todo, n_jobs, limit):
            if blank_acc:                                    # profile: the accuracy of a fit without a cap is not kept
                res = {k: v for k, v in res.items() if k not in METRICS}
            self.add(key, res)
            if time.time() - last > 60:
                self.save()
                last = time.time()
        if todo:
            self.save()
        return len(todo)

    def get(self, arm, pas, ci, fold):
        return self.rows.get((arm, pas, ci, fold))


# ----------------------------------------------------------------------------- selections
def first_max_index(vals, idx):
    """Index (in the candidate list) of the first maximum of vals over idx, in the order of idx."""
    v = np.asarray([vals[i] for i in idx], dtype=float)
    return idx[int(np.argmax(v))]


def cv_table(fits, arm, n_cand):
    """Per candidate and fold: accuracy with the cap, whether the cap was reached, accuracy without a cap (nan if
    the fit did not end within the limit), whether it ended."""
    a_cap, hit, a_no, conv = (np.full((n_cand, 5), np.nan) for _ in range(4))
    for ci in range(n_cand):
        for f in range(5):
            r = fits.get(arm, 'cap', ci, f)
            assert r is not None and r['status'] == 'ok', f'fit with the cap missing or failed: {arm} {ci} {f}'
            a_cap[ci, f], hit[ci, f] = r['acc'], r['hit_cap']
            r = fits.get(arm, 'nocap', ci, f)
            if r is not None:
                assert r['status'] in ('ok', 'not_converged'), f"fit without a cap failed: {arm} {ci} {f}: {r['status']}"
                conv[ci, f] = float(r['status'] == 'ok' and not int(r['hit_cap'] if r['hit_cap'] == r['hit_cap'] else 0))
                a_no[ci, f] = r['acc'] if conv[ci, f] == 1 else np.nan
    return a_cap, hit, a_no, conv


def by_C(cands, mat):
    Cs = sorted(set(c[0] for c in cands))
    return ';'.join(str(int(np.nansum([mat[i].sum() for i, c in enumerate(cands) if c[0] == C]))) for C in Cs)


def step_fit(model, q, seed, a):
    load_code()
    from sklearn.model_selection import StratifiedKFold
    name = unit_name(model, q, seed)
    dest = os.path.join(a.out, 'unit', name + '.csv')
    if os.path.exists(dest) and a.mode == 'production':
        print(f'skip (done): {name}', flush=True)
        return
    t0 = time.time()
    z = np.load(os.path.join(a.work, name + '.npz'), allow_pickle=False)
    info = json.load(open(os.path.join(a.tmp, name + '_info.json')))
    Kq_u = np.load(os.path.join(a.tmp, name + '_Kq.npy'))
    F_tr, F_te, y_tr, y_te = z['F_tr'], z['F_te'], z['y_tr'], z['y_te']
    N = len(y_tr)
    U.update({'seed': seed, 'F_tr': F_tr, 'F_te': F_te, 'y_tr': y_tr, 'y_te': y_te, 'K_tr': Kq_u[:N, :N], 'K_te': Kq_u[N:, :N],
              's_pca': cmp.kernels.gamma_scale(F_tr),
              'folds': list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(N), y_tr))})
    U['cands'] = {arm: candidates(arm) for arm in ARMS}
    st = pd.read_csv(os.path.join(WG2, 'per_seed.csv'), dtype={f'k{K_STAR}_rbf_gamma': str}, float_precision='round_trip')
    s = cmp.stored_row(st, model, q, seed)
    fits = Fits(os.path.join(a.out, 'fits', name + '.csv'), a.limit)
    row = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'mode': a.mode, 'limit_sec': a.limit, 'host': os.uname().nodename,
           'code_md5': code_md5(), 'n_cpus': a.n_jobs}
    row.update({k: info[k] for k in ['n_train', 'n_test', 'pos_frac_train', 'pos_frac_test', 'host_build', 'features_from_store']})
    row.update({'repro_same_rows': int(info['n_train'] == int(s.n_train) and info['n_test'] == int(s.n_test)),
                'repro_absdiff_pos_frac_train': abs(info['pos_frac_train'] - float(s.pos_frac_train)),
                'repro_absdiff_pos_frac_test': abs(info['pos_frac_test'] - float(s.pos_frac_test)),
                'same_host_as_stored': int(os.uname().nodename == str(s.host))})

    # ---- pass with the stored caps: every CV fit of the three arms
    cv_tasks = [(arm, 'cap', ci, f) for arm in ARMS for ci in range(len(U['cands'][arm])) for f in range(5)]
    n_new = fits.run(cv_tasks, a.n_jobs, None)
    t_cap = time.time() - t0
    # ---- pass without a cap, hardest first (largest C)
    if a.mode == 'production':
        nocap_tasks = [(arm, 'nocap', ci, f) for arm in ARMS for ci in range(len(U['cands'][arm])) for f in range(5)]
    else:
        nocap_tasks = [(arm, 'nocap', ci, f) for arm, _, ci, f in cv_tasks if int(fits.get(arm, 'cap', ci, f)['hit_cap']) == 1]
    nocap_tasks.sort(key=lambda t: (-U['cands'][t[0]][t[2]][0], ARMS.index(t[0]), t[2], t[3]))
    fits.run(nocap_tasks, a.n_jobs, a.limit, blank_acc=(a.mode == 'profile'))
    t_nocap = time.time() - t0 - t_cap

    log = []
    for arm in ARMS:
        cands = U['cands'][arm]
        idx = list(range(len(cands)))
        a_cap, hit, a_no, conv = cv_table(fits, arm, len(cands))
        cv_cap = np.average(a_cap, axis=1)                   # the mean of the stored run (np.average over the folds)
        row.update({f'{arm}_n_cand': len(cands), f'{arm}_n_cv_fits': int(a_cap.size), f'{arm}_cap_n_cv_hit': int(hit.sum()),
                    f'{arm}_cap_cv_hit_by_C': by_C(cands, hit),
                    f'{arm}_cap_n_cand_with_a_hit': int((hit.sum(axis=1) > 0).sum())})
        # ---- selection with the caps (the stored arm, fitted again in this run)
        i_cap = first_max_index(cv_cap, idx)
        fits.run([(arm, 'cap', i_cap, -1)], a.n_jobs, None)
        r = fits.get(arm, 'cap', i_cap, -1)
        row.update({f'{arm}_cap_ci': i_cap, f'{arm}_cap_C': cands[i_cap][0], f'{arm}_cap_gamma': cands[i_cap][2], f'{arm}_cap_cv_acc': float(cv_cap[i_cap]),
                    f'{arm}_cap_pick_hit_cap': int(r['hit_cap']), f'{arm}_cap_pick_cv_fits_hit': int(hit[i_cap].sum())})
        row.update({f'{arm}_cap_{m}': float(r[m]) for m in METRICS})
        # ---- against the stored run (stage 5 of the second widening)
        sC, scv, sacc = float(s[f'k{K_STAR}_{arm}_C']), float(s[f'k{K_STAR}_{arm}_cv_acc']), float(s[f'k{K_STAR}_{arm}_acc'])
        same = int(cands[i_cap][0] == sC and (arm != 'rbf' or cands[i_cap][2] == str(s[f'k{K_STAR}_rbf_gamma'])))
        stored_hit = ';'.join(str(s[f'{arm}_cv_capped_by_C']).split(';')[:len(set(c[0] for c in cands))])
        row.update({f'{arm}_stored_C': sC, f'{arm}_stored_gamma': str(s[f'k{K_STAR}_rbf_gamma']) if arm == 'rbf' else '',
                    f'{arm}_stored_cv_acc': scv, f'{arm}_stored_acc': sacc, f'{arm}_stored_pick_hit_cap': int(s[f'k{K_STAR}_{arm}_pick_capped']),
                    f'{arm}_stored_cv_hit_by_C': stored_hit, f'{arm}_stored_n_cv_hit': int(sum(int(x) for x in stored_hit.split(';'))),
                    f'{arm}_cap_same_pick_as_stored': same, f'{arm}_cap_absdiff_cv_vs_stored': abs(float(cv_cap[i_cap]) - scv),
                    f'{arm}_cap_absdiff_acc_vs_stored': abs(float(r['acc']) - sacc),
                    f'{arm}_cap_same_cv_hit_by_C_as_stored': int(row[f'{arm}_cap_cv_hit_by_C'] == stored_hit)})
        log.append(f"{arm}: cap reached in {int(hit.sum())} of {a_cap.size} CV fits (stored {row[f'{arm}_stored_n_cv_hit']}), same pick as stored {same}, "
                   f"|stored - this run| CV acc {row[f'{arm}_cap_absdiff_cv_vs_stored']:.1e}, test acc {row[f'{arm}_cap_absdiff_acc_vs_stored']:.1e}")
        # ---- fits without a cap: counts and timings
        nc = [fits.get(arm, 'nocap', ci, f) for ci in idx for f in range(5)]
        nc = [r for r in nc if r is not None]
        ok_ = [r for r in nc if r['status'] == 'ok']
        hit_keys = [(ci, f) for ci in idx for f in range(5) if hit[ci, f] == 1]
        hit_res = [fits.get(arm, 'nocap', ci, f) for ci, f in hit_keys]
        row.update({f'{arm}_nocap_n_cv_run': len(nc), f'{arm}_nocap_n_cv_ended': len(ok_), f'{arm}_nocap_n_cv_not_ended': len(nc) - len(ok_),
                    f'{arm}_hit_n_ended_without_cap': int(sum(r is not None and r['status'] == 'ok' for r in hit_res)),
                    f'{arm}_hit_n_not_ended_without_cap': int(sum(r is not None and r['status'] != 'ok' for r in hit_res)),
                    f'{arm}_nocap_max_iter_ended': int(max([r['n_iter'] for r in ok_], default=0)),
                    f'{arm}_nocap_max_sec_ended': float(max([r['sec'] for r in ok_], default=0.0)),
                    f'{arm}_nocap_sum_sec': float(sum(r['sec'] for r in nc))})
        log.append(f"without a cap: {len(ok_)} of {len(nc)} fits ended, longest {row[f'{arm}_nocap_max_sec_ended']:.0f}s, "
                   f"{row[f'{arm}_nocap_max_iter_ended']:.2e} iterations")
        if a.mode != 'production':
            continue
        # ---- consistency: a fit that did not reach the cap is the same fit without a cap
        nohit = (hit == 0)
        d = np.abs(a_cap - a_no)[nohit]
        it_same = [int(fits.get(arm, 'cap', ci, f)['n_iter']) == int(fits.get(arm, 'nocap', ci, f)['n_iter'])
                   for ci in idx for f in range(5) if hit[ci, f] == 0 and conv[ci, f] == 1]
        row.update({f'{arm}_nohit_n': int(nohit.sum()), f'{arm}_nohit_n_not_ended_without_cap': int(np.isnan(d).sum()),
                    f'{arm}_nohit_max_absdiff_acc': float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                    f'{arm}_nohit_n_iterations_differ': int(len(it_same) - sum(it_same)),
                    f'{arm}_nocap_cv_not_ended_by_C': by_C(cands, 1.0 - conv)})
        # ---- selection A (rule): no cap wherever the fit ended within the limit; a fit that did not end keeps the fit with the stored cap
        a_A = np.where(conv == 1, a_no, a_cap)
        cv_A = np.average(a_A, axis=1)
        i_A = first_max_index(cv_A, idx)
        # ---- selection B (sensitivity): only grid points whose five CV fits and whose refit ended without a cap
        ok_pts = [ci for ci in idx if conv[ci].sum() == 5]
        cv_B = np.average(np.where(conv == 1, a_no, -np.inf), axis=1)
        dropped_refit = 0
        while True:
            assert ok_pts, f'{arm}: no grid point with five CV fits and a refit that ended without a cap'
            i_B = first_max_index(cv_B, ok_pts)
            fits.run(list(dict.fromkeys([(arm, 'nocap', i_A, -1), (arm, 'nocap', i_B, -1)])), a.n_jobs, a.limit)
            if fits.get(arm, 'nocap', i_B, -1)['status'] == 'ok':
                break
            ok_pts.remove(i_B)
            dropped_refit += 1
        rA = fits.get(arm, 'nocap', i_A, -1)
        A_ended = int(rA['status'] == 'ok')
        if not A_ended:
            fits.run([(arm, 'cap', i_A, -1)], a.n_jobs, None)
            rA = fits.get(arm, 'cap', i_A, -1)
        rB = fits.get(arm, 'nocap', i_B, -1)
        for tag, i, r_, cv in [('A', i_A, rA, cv_A), ('B', i_B, rB, cv_B)]:
            row.update({f'{arm}_{tag}_ci': i, f'{arm}_{tag}_C': cands[i][0], f'{arm}_{tag}_gamma': cands[i][2], f'{arm}_{tag}_cv_acc': float(cv[i]),
                        f'{arm}_{tag}_same_pick_as_cap': int(i == i_cap), f'{arm}_{tag}_refit_n_iter': int(r_['n_iter'])})
            row.update({f'{arm}_{tag}_{m}': float(r_[m]) for m in METRICS})
        row.update({f'{arm}_A_pick_cv_fits_not_ended': int(5 - conv[i_A].sum()), f'{arm}_A_refit_ended_without_cap': A_ended,
                    f'{arm}_A_pick_cv_fits_hit_cap': int(hit[i_A].sum()),
                    f'{arm}_B_n_points': len(ok_pts), f'{arm}_B_n_points_removed': len(idx) - len(ok_pts), f'{arm}_B_n_picks_dropped_for_the_refit': dropped_refit,
                    f'{arm}_B_same_pick_as_A': int(i_A == i_B)})
    fits.save()
    row['sec_cap_pass'], row['sec_nocap_pass'], row['sec_total'] = round(t_cap, 1), round(t_nocap, 1), round(time.time() - t0, 1)
    row['n_fits_failed'] = int(sum(str(r['status']).startswith('failed') for r in fits.rows.values()))
    tmp = dest + f'.tmp{os.getpid()}'
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    # the log line carries reproduction checks, counts and timings only
    print(f"{name} N={info['n_train']}/{info['n_test']} same rows {row['repro_same_rows']} class share {row['repro_absdiff_pos_frac_train']:.1e} | "
          + ' | '.join(log) + f" [{row['sec_cap_pass']:.0f}s with caps, {row['sec_nocap_pass']:.0f}s without, {row['sec_total']:.0f}s total]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', choices=['build', 'fit'], required=True)
    ap.add_argument('--unit', required=True, help='model:q:seed')
    ap.add_argument('--mode', choices=['production', 'profile'], default='production')
    ap.add_argument('--limit', type=float, default=None, help='wall-clock limit of one fit without a cap, seconds')
    ap.add_argument('--tmp', required=True, help='node-local folder for the kernel of the unit')
    ap.add_argument('--out', default=os.path.join(OUT, 'parts'))
    ap.add_argument('--work', default=os.path.join(OUT, 'work', 'units'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    model, q, seed = a.unit.split(':')
    q, seed = int(q), int(seed)
    for d in [os.path.join(a.out, 'unit'), os.path.join(a.out, 'fits'), a.work]:
        os.makedirs(d, exist_ok=True)
    if a.step == 'build':
        step_build(model, q, seed, a.work, a.tmp)
    else:
        assert a.limit is not None and a.limit > 0, 'a wall-clock limit is required'
        step_fit(model, q, seed, a)
    print('step done', flush=True)


if __name__ == '__main__':
    main()
