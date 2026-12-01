#!/usr/bin/env python
"""
qcp_run.py -- results/2026-11_favourable_regime_comparators_mlp: the multilayer perceptron of the comparators
run on the 200 units of the engineered-label lead of bsp_r2, with its grid widened in stages (RUNBOOK.md).

  python qcp_run.py --index 0                 SLURM array index (0-49): four units, every stage of stage_grids.json
  python qcp_run.py --units rad-dino:4:0 --stages 0,1 --check_path --out DIR --work DIR     (smoke test)
  python qcp_run.py --selftest                one fit per patience against separate fits, random numbers (no data)

Per unit and stage one CSV of aggregates under parts/unit/ and, per unit and feature set, the CV accuracy of
every grid point under parts/cv/ (no rows, labels, scores or identifiers).  The reduced features and the
labels of a unit are per-row data: they are kept outside git under /orcd/pool/005/sebasmos/qcp_mlp_work so
that every stage of a unit uses the same numbers.  Finished stages are skipped and a stage resumes from the
fits already stored, so a requeued task continues.

The unit (rows, split, features, kernel, engineered label, inner folds) is built by the code of the
comparators run (cmp_run.py, which imports wg2_run.py of the second widening), both imported without change.
The estimator is the OversampleMLP of cmp_run.py.  CV fits: one fit per (network, alpha, learning rate, fold)
is carried to the longest patience of the stage and the model that a shorter patience (or the epoch limit of
the comparators run) would have returned is taken from the same fit; scikit-learn stops such a fit at the
first epoch where its counter of epochs without improvement passes the patience and returns the best weights
seen so far, so the two are the same model.  --check_path compares this with GridSearchCV on the grid of the
comparators run, point by point.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import qcp_grid as G

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
WORK = '/orcd/pool/005/sebasmos/qcp_mlp_work'
MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
Q_LIST = [4, 6, 8, 11, 16]
VARIANT = 'bsp_r2'
N_SEEDS = 20
N_TASKS = 50
K_STAR = 5
CHUNK = 32                                     # fits (network, alpha, learning rate) per stored block
warnings.filterwarnings('ignore', category=ConvergenceWarning)
cmp = None
CODE_MD5 = ''


def load_cmp():
    """cmp_run.py of the comparators run, imported as it is; it imports wg2_run.py of the second widening."""
    global cmp
    if cmp is None:
        spec = importlib.util.spec_from_file_location('cmp_run', os.path.join(CMP, 'cmp_run.py'))
        cmp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cmp)
        cmp.load_wg2()
        assert cmp.VARIANT == VARIANT and cmp.Q_LIST == Q_LIST and cmp.MODEL_LABEL == MODEL_LABEL
        assert cmp.MLP_MAX_EPOCHS == G.CAP0
        s0 = [(a, tuple(n), lr, p) for a in cmp.MLP_GRID['alpha'] for n in cmp.MLP_GRID['hidden_layer_sizes']
              for lr in cmp.MLP_GRID['learning_rate_init'] for p in cmp.MLP_GRID['n_iter_no_change']]
        assert [G.key(*p) for p in s0] == [G.key(*p) for p in G.points(G.STAGE0)], 'stage 0 is not the grid of the comparators run'
    return cmp


def all_units():
    """The 200 units in the order used to deal them to the array tasks (q, seed, encoder)."""
    return [(m, q, s) for q in Q_LIST for s in range(N_SEEDS) for m in MODEL_LIST]


# ----------------------------------------------------------------------------- CV fits
class SnapMLP(MLPClassifier):
    """MLPClassifier that also keeps the model a shorter patience or a lower epoch limit would have returned.
    variants: list of (patience, epoch limit).  A fit with patience P stops at the first epoch where the
    counter of epochs without improvement is above P, or at its epoch limit, and returns the best weights seen
    up to that epoch; the path of the weights does not depend on P before that epoch."""

    def _update_no_improvement_count(self, early_stopping, X_val, y_val):
        super()._update_no_improvement_count(early_stopping, X_val, y_val)
        for v in self._qcp_variants:
            if v not in self._qcp_snaps and (self._no_improvement_count > v[0] or self.n_iter_ >= v[1]):
                self._qcp_snaps[v] = (self._best_coefs, self._best_intercepts, int(self.n_iter_),
                                      int(self._no_improvement_count <= v[0]))


def oversample_index(y, seed):
    """The row index of OversampleMLP.fit of the original run (minority class oversampled to parity)."""
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    small, big = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(small, size=len(big) - len(small), replace=True)
    return rng.permutation(np.concatenate([np.arange(len(y)), extra]))


def traj_fold(X, y, tr, va, alpha, net, lr, variants, seed):
    """One CV fit, read at every (patience, epoch limit) of `variants`.  Returns per variant
    (validation accuracy, epochs, reached the epoch limit) and the seconds."""
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    t = time.time()
    Xf, yf = np.asarray(X)[tr], np.asarray(y)[tr]
    idx = oversample_index(yf, seed)
    try:
        m = SnapMLP(hidden_layer_sizes=tuple(net), alpha=alpha, early_stopping=True, learning_rate_init=lr,
                    n_iter_no_change=max(v[0] for v in variants), max_iter=max(v[1] for v in variants), random_state=seed)
        m._qcp_variants, m._qcp_snaps = [tuple(v) for v in variants], {}
        m.fit(Xf[idx], yf[idx])
        Xv, yv = np.asarray(X)[va], np.asarray(y)[va]
        out = []
        for v in m._qcp_variants:
            coefs, inter, ep, at_cap = m._qcp_snaps[v]
            m.coefs_, m.intercepts_ = coefs, inter
            out.append((float(accuracy_score(yv, m.predict(Xv))), ep, at_cap))
    except Exception as e:                                   # as error_score = nan of GridSearchCV
        print(f'    fit failed ({type(e).__name__}: {e}) alpha={alpha} net={net} lr={lr}', flush=True)
        out = [(float('nan'), 0, 0) for _ in variants]
    return out, time.time() - t


def n_weights(net, d):
    u = [d] + list(net) + [1]
    return sum(u[i] * u[i + 1] for i in range(len(u) - 1))


def load_table(path):
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path, dtype={'net': str, 'key': str}, float_precision='round_trip')   # exact floats: ties must stay ties
    return df.to_dict('records')


def save_table(rows, path):
    tmp = path + f'.tmp{os.getpid()}'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def cv_stage(rows, path, X, y, folds, lists, k, seed, n_jobs):
    """Adds to `rows` the points of the stage grid that are not stored yet.  A fit is run again when the
    stage asks for a patience that its stored fit did not reach; the values of the points it already had
    are compared and the stored ones are kept."""
    t0 = time.time()
    index = {r['key']: r for r in rows}
    pats = G.values('pat', *lists['pat'])
    order = {G.key(*p): i for i, p in enumerate(G.points(lists))}
    todo = [t for t in G.trajectories(lists) if not all(G.key(*t, p) in index for p in pats)]
    todo.sort(key=lambda t: -n_weights(t[1], X.shape[1]))
    n_chunks = max(1, -(-len(todo) // CHUNK))
    st = {'n_new_fits_per_fold': len(todo), 'n_new_points': 0, 'n_recomputed_points': 0, 'recomputed_max_abs_diff': 0.0,
          'cv_fits_at_limit': 0, 'max_cv_epochs': 0, 'n_cv_fits_failed': 0}
    for c in range(n_chunks):
        chunk = todo[c::n_chunks]
        jobs = [(t, f) for t in chunk for f in range(len(folds))]
        with parallel_backend('loky', inner_max_num_threads=1):
            res = Parallel(n_jobs=n_jobs)(
                delayed(traj_fold)(X, y, folds[f][0], folds[f][1], t[0], t[1], t[2],
                                   [(p, G.cap_of(t[0], t[1], t[2], p)) for p in pats], seed) for t, f in jobs)
        for i, t in enumerate(chunk):
            rr = res[i * len(folds):(i + 1) * len(folds)]
            sec = sum(r[1] for r in rr)
            for j, p in enumerate(pats):
                acc = np.array([[r[0][j][0] for r in rr]], dtype=float)
                ep = [r[0][j][1] for r in rr]
                kk = G.key(*t, p)
                if kk in index:
                    old = np.array([index[kk][f'f{f}'] for f in range(len(folds))], dtype=float)
                    st['n_recomputed_points'] += 1
                    st['recomputed_max_abs_diff'] = max(st['recomputed_max_abs_diff'], float(np.nanmax(np.abs(old - acc[0]))))
                    continue
                row = {'key': kk, 'stage': k, 'order': order[kk], 'alpha': float(t[0]), 'net': G.net_str(t[1]), 'lr': float(t[2]),
                       'pat': int(p), 'cap': G.cap_of(t[0], t[1], t[2], p)}
                row.update({f'f{f}': float(acc[0, f]) for f in range(len(folds))})
                row['cv'] = float(np.average(acc, axis=1)[0])            # the mean of GridSearchCV
                row.update({'ep_mean': float(np.mean(ep)), 'ep_max': int(max(ep)), 'n_at_cap': int(sum(r[0][j][2] for r in rr)),
                            'fit_sec': round(sec, 2)})
                rows.append(row)
                index[kk] = row
                st['n_new_points'] += 1
                st['cv_fits_at_limit'] += row['n_at_cap']
                st['max_cv_epochs'] = max(st['max_cv_epochs'], row['ep_max'])
                st['n_cv_fits_failed'] += int(np.isnan(acc).sum())
        save_table(rows, path)
    st['sec'] = round(time.time() - t0, 1)
    return st


def pick_of(rows, k):
    """First maximum of the CV accuracy over the points of stages 0 to k, in the order stage, then grid order."""
    pool = sorted((r for r in rows if r['stage'] <= k), key=lambda r: (r['stage'], r['order']))
    cv = np.array([r['cv'] for r in pool], dtype=float)
    cv = np.where(np.isnan(cv), -np.inf, cv)
    return pool[int(np.argmax(cv))], pool


def profile(pool, axis):
    best = {}
    for r in pool:
        v = r[axis]
        if not np.isnan(r['cv']):
            best[v] = max(best.get(v, -np.inf), r['cv'])
    keyf = (lambda v: (G.pos_of('net', v), len(G.net_tuple(v)))) if axis == 'net' else float
    return ';'.join(f"{(v if axis == 'net' else G.val_str(axis, v))}={best[v]:.6f}" for v in sorted(best, key=keyf))


def refit(X_tr, y_tr, X_te, y_te, r, seed):
    """Refit of the pick on all training rows and one scoring of the test rows, as GridSearchCV does."""
    est = cmp.OversampleMLP(hidden_layer_sizes=G.net_tuple(r['net']), alpha=float(r['alpha']), learning_rate_init=float(r['lr']),
                            n_iter_no_change=int(r['pat']), max_iter=int(r['cap']), random_state=seed).fit(X_tr, y_tr)
    sc = cmp.wg2.test_scores(y_te, est.predict(X_te), est.predict_proba(X_te)[:, 1])
    return sc, int(est.mlp_.n_iter_), int(est.mlp_.n_iter_ >= int(r['cap']))


def check_path(tag, rows, X_tr, y_tr, X_te, y_te, seed, n_jobs, my_pick, my_acc):
    """GridSearchCV with the estimator and the grid of the comparators run against the stored stage 0 points."""
    t = time.time()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(cmp.OversampleMLP(random_state=seed), cmp.MLP_GRID, scoring='accuracy', cv=cv, n_jobs=n_jobs, refit=True,
                      error_score=np.nan)
    with parallel_backend('loky', inner_max_num_threads=1):
        gs.fit(X_tr, y_tr)
    index = {r['key']: r for r in rows}
    res, worst, worst_mean = gs.cv_results_, 0.0, 0.0
    for i, p in enumerate(res['params']):
        r = index[G.key(p['alpha'], p['hidden_layer_sizes'], p['learning_rate_init'], p['n_iter_no_change'])]
        worst = max(worst, max(abs(float(res[f'split{f}_test_score'][i]) - r[f'f{f}']) for f in range(5)))
        worst_mean = max(worst_mean, abs(float(res['mean_test_score'][i]) - r['cv']))
    bp = gs.best_params_
    same = G.key(bp['alpha'], bp['hidden_layer_sizes'], bp['learning_rate_init'], bp['n_iter_no_change']) == my_pick['key']
    acc = cmp.wg2.test_scores(y_te, gs.best_estimator_.predict(X_te), gs.best_estimator_.predict_proba(X_te)[:, 1])['acc']
    return {f'{tag}_gs_max_abs_diff_fold_acc': worst, f'{tag}_gs_max_abs_diff_cv_mean': worst_mean, f'{tag}_gs_same_pick': int(same),
            f'{tag}_gs_absdiff_test_acc': abs(acc - my_acc), f'{tag}_gs_sec': round(time.time() - t, 1)}


# ----------------------------------------------------------------------------- one unit
def code_md5():
    repo = os.path.dirname(RES)
    h = hashlib.md5()
    for f in [os.path.join(HERE, 'qcp_run.py'), os.path.join(HERE, 'qcp_grid.py'), os.path.join(CMP, 'cmp_run.py'),
              os.path.join(cmp.WG2, 'wg2_run.py'), os.path.join(repo, 'qml_exact', 'data.py'), os.path.join(repo, 'qml_exact', 'kernels.py'),
              os.path.join(repo, 'qml_exact', 'geometry.py'), os.path.join(repo, 'qve', 'process.py')]:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


class Unit:
    """Rows, split, features and engineered label of one unit, built as cmp_run.run_unit builds them.  The
    reduced features and the labels are stored once (per-row, outside git) and read by every later stage."""

    def __init__(self, model, q, seed, work, st):
        self.model, self.q, self.seed = model, q, seed
        self.name = f'{MODEL_LABEL[model]}_{VARIANT}_q{q}_s{seed}'
        self.cache = os.path.join(work, self.name + '.npz')
        self.s = cmp.stored_row(st, model, q, seed)
        self._emb = self._full = self._pca = None

    def emb(self):
        if self._emb is None:
            data = cmp.data
            X, y_ins, _, _ = data.load_xy_model(self.model, self.seed)
            X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, self.seed)
            self._emb = (X_tr, X_te)
        return self._emb

    def pca(self):
        """(F_tr, F_te, y_tr, y_te, info)"""
        if self._pca is None:
            if os.path.exists(self.cache):
                z = np.load(self.cache, allow_pickle=False)
                info = json.loads(str(z['info']))
                info['features_from_store'] = 1
                self._pca = (z['F_tr'], z['F_te'], z['y_tr'], z['y_te'], info)
            else:
                wg2, data, kernels, geometry, s = cmp.wg2, cmp.data, cmp.kernels, cmp.geometry, self.s
                t0 = time.time()
                X_tr, X_te = self.emb()
                F_tr, F_te = data.prepare_features(self.q, X_tr, X_te)
                N, n_te = len(F_tr), len(F_te)
                F_u = np.vstack([F_tr, F_te])
                Kq_u, _, _ = kernels.featuremap_kernels(kernels.variant_by_name(VARIANT), F_u, F_u[:1])
                s_pca = kernels.gamma_scale(F_tr)
                Kr_u = rbf_kernel(F_u, gamma=s_pca)
                syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
                del Kr_u
                y01 = wg2.canonical(syn['huang'])
                y_tr, y_te = y01[:N], y01[N:]
                ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
                assert ok, 'degenerate label (none in the comparators run)'
                qs, _ = wg2._q_final(Kq_u[:N, :N], y_tr, Kq_u[N:, :N], y_te, float(s[f'k{K_STAR}_q_C']), self.seed)
                info = {'n_train': int(N), 'n_test': int(n_te), 'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
                        'repro_same_rows': int(N == int(s.n_train) and n_te == int(s.n_test)),
                        'repro_absdiff_pos_frac_train': abs(float(y_tr.mean()) - float(s.pos_frac_train)),
                        'repro_absdiff_pos_frac_test': abs(float(y_te.mean()) - float(s.pos_frac_test)),
                        'repro_absdiff_q_svm_acc': abs(qs['acc'] - float(s[f'k{K_STAR}_q_acc'])),
                        'host_build': os.uname().nodename, 'sec_build': round(time.time() - t0, 1), 'features_from_store': 0}
                tmp = self.cache + f'.tmp{os.getpid()}.npz'
                np.savez(tmp, F_tr=F_tr, F_te=F_te, y_tr=y_tr, y_te=y_te, info=np.array(json.dumps(info)))
                os.replace(tmp, self.cache)
                self._pca = (F_tr, F_te, y_tr, y_te, info)
        return self._pca

    def X(self, fs):
        if fs == 'pca':
            return self.pca()[0], self.pca()[1]
        if self._full is None:
            if not os.path.exists(self.cache):
                self.pca()                                   # order of cmp_run: reduced features first, then the scaler
            X_tr, X_te = self.emb()
            sc = StandardScaler().fit(X_tr)
            self._full = (sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64))
        return self._full


def run_unit(model, q, seed, grids, a, st):
    u = Unit(model, q, seed, a.work, st)
    part = lambda k: os.path.join(a.out, 'unit', f'{u.name}_k{k}.csv')
    stages = sorted(int(k) for k in grids['stages'])
    if a.stages:
        stages = [k for k in stages if k in a.stages]
    todo = [k for k in stages if not os.path.exists(part(k))]
    if not todo:
        print(f'skip (done): {u.name} stages {stages}', flush=True)
        return
    _, _, y_tr, y_te, info = u.pca()
    N = len(y_tr)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(N), y_tr))
    s = u.s
    for k in todo:
        if k > 0 and not os.path.exists(part(k - 1)):
            print(f'{u.name}: stage {k} waits for stage {k - 1}', flush=True)
            break
        t0 = time.time()
        prev = pd.read_csv(part(k - 1), dtype={'pca_net': str, 'full_net': str}, float_precision='round_trip').iloc[0] if k > 0 else None
        row = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'stage': k, 'host': os.uname().nodename,
               'code_md5': CODE_MD5}
        row.update(info)
        log = []
        for fs in G.FS:
            lists = grids['stages'][str(k)].get(fs)
            path = os.path.join(a.out, 'cv', f'{u.name}_{fs}.csv')
            rows = load_table(path)
            stt = {'n_new_fits_per_fold': 0, 'n_new_points': 0, 'n_recomputed_points': 0, 'recomputed_max_abs_diff': 0.0,
                   'cv_fits_at_limit': 0, 'max_cv_epochs': 0, 'n_cv_fits_failed': 0, 'sec': 0.0}
            if lists is not None:
                X_tr, _ = u.X(fs)
                stt = cv_stage(rows, path, X_tr, y_tr, folds, lists, k, seed, a.n_jobs)
            bp, pool = pick_of(rows, k)
            row.update({f'{fs}_active': int(lists is not None), f'{fs}_alpha': bp['alpha'], f'{fs}_net': bp['net'], f'{fs}_lr': bp['lr'],
                        f'{fs}_pat': int(bp['pat']), f'{fs}_cap': int(bp['cap']), f'{fs}_pick_stage': int(bp['stage']),
                        f'{fs}_cv_acc': float(bp['cv']), f'{fs}_n_pool': len(pool)})
            if prev is not None and G.key(prev[f'{fs}_alpha'], prev[f'{fs}_net'], prev[f'{fs}_lr'], prev[f'{fs}_pat']) == bp['key']:
                for m in ['acc', 'bacc', 'f1', 'auc', 'refit_epochs', 'refit_at_limit']:
                    row[f'{fs}_{m}'] = prev[f'{fs}_{m}']
                row[f'{fs}_pick_changed'] = 0
            else:
                X_tr, X_te = u.X(fs)
                sc, ep, lim = refit(X_tr, y_tr, X_te, y_te, bp, seed)
                row.update({f'{fs}_{m}': v for m, v in sc.items()})
                row.update({f'{fs}_refit_epochs': ep, f'{fs}_refit_at_limit': lim, f'{fs}_pick_changed': int(prev is not None)})
            row.update({f'{fs}_{m}': v for m, v in stt.items()})
            for ax in G.AXES:
                row[f'{fs}_prof_{ax}'] = profile(pool, ax)
            if k == 0:                                       # stage 0 against the stored comparators run
                hp = (f"alpha={float(bp['alpha'])};hidden_layer_sizes={G.net_tuple(bp['net'])};learning_rate_init={float(bp['lr'])};"
                      f"n_iter_no_change={int(bp['pat'])}")
                row.update({f'{fs}_s0_absdiff_acc_vs_stored': abs(row[f'{fs}_acc'] - float(s[f'{fs}_mlp_rt_acc'])),
                            f'{fs}_s0_absdiff_cv_vs_stored': abs(row[f'{fs}_cv_acc'] - float(s[f'{fs}_mlp_rt_cv_acc'])),
                            f'{fs}_s0_same_pick_as_stored': int(hp == str(s[f'{fs}_mlp_rt_hp'])),
                            f'{fs}_s0_same_host_as_stored': int(os.uname().nodename == str(s.host))})
                log.append(f"{fs} |stored - this run| test acc {row[f'{fs}_s0_absdiff_acc_vs_stored']:.2e}, CV acc "
                           f"{row[f'{fs}_s0_absdiff_cv_vs_stored']:.2e}, same pick {row[f'{fs}_s0_same_pick_as_stored']}")
                if a.check_path:
                    X_tr, X_te = u.X(fs)
                    row.update(check_path(fs, rows, X_tr, y_tr, X_te, y_te, seed, a.n_jobs, bp, row[f'{fs}_acc']))
                    log.append(f"{fs} GridSearchCV against one fit per patience: max |diff| fold acc {row[f'{fs}_gs_max_abs_diff_fold_acc']:.1e}, "
                               f"same pick {row[f'{fs}_gs_same_pick']}, |diff| test acc {row[f'{fs}_gs_absdiff_test_acc']:.1e} "
                               f"[{row[f'{fs}_gs_sec']:.0f}s]")
            log.append(f"{fs}: {stt['n_new_fits_per_fold']} fits per fold, {stt['n_new_points']} new points, {stt['n_recomputed_points']} recomputed "
                       f"(max |diff| {stt['recomputed_max_abs_diff']:.1e}), max epochs {stt['max_cv_epochs']}, {stt['sec']:.0f}s")
        row['sec_stage'] = round(time.time() - t0, 1)
        tmp = part(k) + f'.tmp{os.getpid()}'
        pd.DataFrame([row]).to_csv(tmp, index=False)
        os.replace(tmp, part(k))
        # the log line carries reproduction checks, counts and timings only, no score of a widened grid
        print(f"{u.name} stage {k} N={N}/{len(y_te)} store {info['features_from_store']} same rows {info['repro_same_rows']} "
              f"|stored - refit| quantum SVM acc {info['repro_absdiff_q_svm_acc']:.1e} class share {info['repro_absdiff_pos_frac_train']:.1e} | "
              + ' | '.join(log) + f" [{row['sec_stage']:.0f}s]", flush=True)


def selftest():
    """One fit read at several patience values against separate fits of OversampleMLP (random numbers)."""
    load_cmp()
    rng = np.random.RandomState(0)
    X = rng.randn(700, 6)
    y = ((np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * rng.randn(700)) > 0.4).astype(int)
    tr, va = np.arange(0, 560), np.arange(560, 700)
    worst, n = 0.0, 0
    for net, alpha, lr in [((64,), 1e-4, 1e-3), ((128, 64), 1e-2, 3e-3), ((256, 128, 64), 0.0, 1e-2), ((32,), 1.0, 3e-4)]:
        variants = [(5, 20000), (10, 30), (10, 2000), (50, 2000), (100, 20000)]
        out, _ = traj_fold(X, y, tr, va, alpha, net, lr, variants, 3)
        idx = oversample_index(y[tr], 3)
        m = SnapMLP(hidden_layer_sizes=net, alpha=alpha, early_stopping=True, learning_rate_init=lr, n_iter_no_change=100, max_iter=20000,
                    random_state=3)
        m._qcp_variants, m._qcp_snaps = list(variants), {}
        m.fit(X[tr][idx], y[tr][idx])
        for (p, cap), (acc, ep, at_cap) in zip(variants, out):
            ref = cmp.OversampleMLP(hidden_layer_sizes=net, alpha=alpha, learning_rate_init=lr, n_iter_no_change=p, max_iter=cap,
                                    random_state=3).fit(X[tr], y[tr])
            d = abs(float(accuracy_score(y[va], ref.predict(X[va]))) - acc)
            coefs, inter, ep2, _ = m._qcp_snaps[(p, cap)]
            w = max(float(np.max(np.abs(c1 - c2))) for c1, c2 in zip(list(coefs) + list(inter), list(ref.mlp_.coefs_) + list(ref.mlp_.intercepts_)))
            assert ref.mlp_.n_iter_ == ep == ep2 and d == 0.0 and w == 0.0, \
                f'one fit per patience differs from a separate fit: {net} {alpha} {lr} {p} {cap} (epochs {ref.mlp_.n_iter_} {ep}, weights {w:.1e})'
            worst = max(worst, w)
            n += 1
    assert worst == 0.0
    print(f'selftest passed: {n} (network, alpha, learning rate, patience, epoch limit) settings, epochs and validation accuracy equal, '
          f'largest weight difference {worst:.1e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, help=f'0-{N_TASKS - 1}: four units each')
    ap.add_argument('--units', default=None, help='model:q:seed,... (smoke test)')
    ap.add_argument('--stages', default=None, help='comma list; default: every stage of stage_grids.json')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--work', default=os.path.join(WORK, 'units'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--check_path', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    global CODE_MD5
    load_cmp()
    CODE_MD5 = code_md5()
    a.stages = [int(x) for x in a.stages.split(',')] if a.stages else None
    st = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    grids = G.load()
    if a.units:
        units = [(m, int(q), int(s)) for m, q, s in (x.split(':') for x in a.units.split(','))]
    else:
        units = [x for i, x in enumerate(all_units()) if i % N_TASKS == a.index]
    for d in [os.path.join(a.out, 'unit'), os.path.join(a.out, 'cv'), a.work]:
        os.makedirs(d, exist_ok=True)
    for model, q, seed in units:
        run_unit(model, q, seed, grids, a, st)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
