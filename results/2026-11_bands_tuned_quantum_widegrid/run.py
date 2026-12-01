#!/usr/bin/env python
"""run.py: band cells with wider C and bandwidth grids for the tuned quantum arm and the tuned RBF SVM, and the
fixed band models under both preprocessing variants (design and fixed rules: RUNBOOK.md of this folder).

One unit = (preprocessing arm, encoder, q, seed). For each unit, on the same rows, features and inner folds as
results/2026-11_bands_tuned_quantum:
  quantum kernel SVM, class-weighted, raw fidelity kernel of the paper circuit: every (C, beta) of the wide grid
  RBF SVM, class-weighted, on the same PCA features: every (C, gamma) of the wide grid
      for both arms: inner 5-fold CV F1 on the training split and the refit on the whole training split
  the fixed band-table models at C = 1 (results/2026-11_rerun_v2/run.py): quantum unweighted and class-weighted,
      linear SVM and RBF SVM unweighted and class-weighted, logistic regression
The picks on the reported grids (30 quantum points, 20 RBF points) are subsets of the same fits.

  python run.py cell --model rad-dino --q 4 --seeds 0,1 [--preps train_only,transductive]
  python run.py worker --index 3 --of 40      (static share of the 660 (encoder, q, seed) items, heavy first)

Outputs, both outside git:
  per-unit aggregate rows  -> <work>/units/<prep>/<model>_q<q>_s<seed>.csv and <work>/grid/<prep>/... (no per-row field)
  per-row test predictions -> <store>/<prep>/<model>_q<q>_s<seed>.npz (cluster only, never printed)
Resumable: a unit whose CSV exists is skipped (the CSV is written last).
"""
import argparse
import hashlib
import importlib.util
import os
import platform
import sys
import time
import warnings

N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                                  # one thread per fit process; kernels use the parent pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
WORK = os.environ.get('QE6_WORK', '/orcd/pool/005/sebasmos/qe6_bands_widegrid')
STORE = os.environ.get('QE6_STORE', '/orcd/pool/005/sebasmos/data_private/bands_tunedq_wide')

PREPS = ['train_only', 'transductive']
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
N_FOLDS = 5
CAP = 20_000_000                                          # solver iteration cap of every grid fit (RUNBOOK section 2)

# reported grids (results/2026-11_bands_tuned_quantum), in the reported candidate order
C_REP = [0.01, 0.1, 1, 10, 100]
BETA_BASE = [0.25, 0.5, 1.0, 2.0]
BETA_EXT_LO = [0.125, 0.0625]
GAMMA_BASE = ['scale', 0.01, 0.1, 1]
GAMMA_EXT_LO = [0.001, 0.0001]
# wide grids
C_WIDE = [0.01, 0.1, 1, 10, 100, 1000, 10000]
BETA_WIDE = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]
GAMMA_WIDE = ['scale', 1e-05, 0.0001, 0.001, 0.01, 0.1, 1]


def order(cs, bws, first=()):
    """Candidate order: the given earlier candidates first, then C outer, bandwidth inner."""
    out = list(first)
    out += [(float(C), b) for C in cs for b in bws if (float(C), b) not in out]
    return out


Q_BASE = order(C_REP, BETA_BASE)                                      # 20
Q_REP = order(C_REP, BETA_EXT_LO, Q_BASE)                             # 30, the reported confirmatory grid
Q_WIDE = order(C_WIDE, BETA_WIDE, Q_REP)                              # 42
R_REP = order(C_REP, GAMMA_BASE)                                      # 20, the reported confirmatory grid
R_EXT = order(C_REP, GAMMA_EXT_LO, R_REP)                             # 30
R_WIDE = order(C_WIDE, GAMMA_WIDE, R_EXT)                             # 49
assert (len(Q_BASE), len(Q_REP), len(Q_WIDE), len(R_REP), len(R_EXT), len(R_WIDE)) == (20, 30, 42, 20, 30, 49)


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load_script('tq_run', '2026-11_bands_tuned_quantum/run.py')       # data, kernels, split, features: imported, not copied
data, kernels, svm = T.data, T.kernels, T.svm
assert T.C_GRID == C_REP and T.BETA_BASE == BETA_BASE and T.BETA_EXT_LO == BETA_EXT_LO and T.GAMMA_EXT_LO == GAMMA_EXT_LO
assert svm.RBF_GRID == {'C': C_REP, 'gamma': GAMMA_BASE}


def _f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, pos_label=1, zero_division=0))


def _svc(kind, C, gamma, seed):
    from sklearn.svm import SVC
    if kind == 'q':
        return SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=CAP)
    return SVC(kernel='rbf', C=C, gamma=gamma, class_weight='balanced', random_state=seed, max_iter=CAP)


def _fold(kind, X, y, tr, va, C, gamma, seed):
    """One inner fold. X is the training Gram (quantum) or the training features (RBF)."""
    warnings.filterwarnings('ignore')
    clf = _svc(kind, C, gamma, seed)
    if kind == 'q':
        clf.fit(X[np.ix_(tr, tr)], y[tr])
        p = clf.predict(X[np.ix_(va, tr)])
    else:
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[va])
    return _f1(y[va], p), int(clf.fit_status_), int(np.max(clf.n_iter_))


def _full(kind, Xtr, ytr, Xte, C, gamma, seed):
    warnings.filterwarnings('ignore')
    t0 = time.time()
    clf = _svc(kind, C, gamma, seed).fit(Xtr, ytr)
    return (np.asarray(clf.predict(Xte)), np.asarray(clf.decision_function(Xte)), int(clf.n_support_.sum()),
            int(clf.fit_status_), int(np.max(clf.n_iter_)), time.time() - t0)


def grid_fits(kind, Xtr, ytr, Xte, folds, cs, gamma, seed, n_jobs):
    """All C of one bandwidth: fold fits and refits, large C first so the long fits start first."""
    from joblib import Parallel, delayed
    cs = sorted(cs, reverse=True)
    cv = Parallel(n_jobs=n_jobs)(delayed(_fold)(kind, Xtr, ytr, tr, va, C, gamma, seed) for C in cs for tr, va in folds)
    full = Parallel(n_jobs=n_jobs)(delayed(_full)(kind, Xtr, ytr, Xte, C, gamma, seed) for C in cs)
    out = {}
    for i, C in enumerate(cs):
        f = cv[i * len(folds):(i + 1) * len(folds)]
        pred, score, nsv, status, nit, sec = full[i]
        out[float(C)] = dict(cv_f1=float(np.mean([x[0] for x in f])), cv_folds_capped=int(sum(x[1] for x in f)),
                             cv_max_iter=int(max(x[2] for x in f)), pred=pred, score=score, n_sv=nsv, full_capped=status,
                             full_n_iter=nit, full_sec=sec)
    return out


def first_argmax(v):
    return int(np.argmax(np.asarray(v, float)))


def fixed_models(Ftr, Fte, ytr, Kq_tr, Kq_te, seed):
    """The band-table models at C = 1 that are not grid points (estimators as in results/2026-11_rerun_v2/run.py)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    specs = [('qsvm_unbal', SVC(kernel='precomputed', C=1.0), True),
             ('svm_linear_unbal', SVC(kernel='linear', C=1.0, random_state=seed), False),
             ('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed), False),
             ('svm_rbf_unbal', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=seed), False),
             ('svm_rbf_bal', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed), False),
             ('logreg_bal', LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000), False)]
    out = {}
    for name, clf, quantum in specs:
        a, b = (Kq_tr, Kq_te) if quantum else (Ftr, Fte)
        clf.fit(a, ytr)
        out[name] = dict(pred=np.asarray(clf.predict(b)), score=np.asarray(clf.decision_function(b)),
                         n_sv=int(clf.n_support_.sum()) if hasattr(clf, 'n_support_') else -1)
    return out


def save_unit(prep, name, seed, rows, grid_rows, preds, sub, yte):
    for r in rows:
        assert abs(T.f1_of(yte, preds[r['classifier']]['pred']) - r['test_f1']) < 1e-12, (name, seed, r['classifier'])
    arrs = {'subject': sub.astype(np.int64), 'y': yte.astype(np.int8)}
    for c, d in preds.items():
        arrs['pred_' + c] = d['pred'].astype(np.int8)
        arrs['score_' + c] = d['score'].astype(np.float64)
    sdir, udir, gdir = os.path.join(STORE, prep), os.path.join(WORK, 'units', prep), os.path.join(WORK, 'grid', prep)
    for d in (sdir, udir, gdir):
        os.makedirs(d, exist_ok=True)
    tag = f'.{name}_s{seed}.{os.getpid()}.tmp'
    np.savez_compressed(os.path.join(sdir, tag + '.npz'), **arrs)
    os.replace(os.path.join(sdir, tag + '.npz'), os.path.join(sdir, f'{name}_s{seed}.npz'))
    pd.DataFrame(grid_rows).to_csv(os.path.join(gdir, tag), index=False)
    os.replace(os.path.join(gdir, tag), os.path.join(gdir, f'{name}_s{seed}.csv'))
    pd.DataFrame(rows).to_csv(os.path.join(udir, tag), index=False)
    os.replace(os.path.join(udir, tag), os.path.join(udir, f'{name}_s{seed}.csv'))        # done marker, written last


def run_item(model, q, seed, preps, n_jobs):
    from sklearn.model_selection import StratifiedKFold
    name = f'{model}_q{q}'
    todo = [p for p in preps if not os.path.exists(os.path.join(WORK, 'units', p, f'{name}_s{seed}.csv'))]
    if not todo:
        print(f'{name} seed {seed}: done, skipped', flush=True)
        return
    host, cpu = platform.node(), T.cpu_model()
    X, y, classes, fname = data.load_xy_model(model, seed)
    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
    ytr, yte = np.asarray(y_tr), np.asarray(y_te)
    del X
    sub, tr_idx, te_idx, yte2 = T.split_ids(model, seed)
    assert np.array_equal(yte, yte2), 'test labels differ from the recomputed split'
    n_rep = int(len(tr_idx) - len(np.unique(sub[tr_idx])))
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr))
    h = hashlib.sha256()
    h.update(np.asarray(te_idx, np.int64).tobytes())
    for _, va in folds:
        h.update(np.asarray(va, np.int64).tobytes())
    fold_sig = h.hexdigest()[:16]                           # same definition as the reported run
    for prep in todo:
        t0 = time.time()
        Ftr, Fte = T.prepare(q, X_tr, X_te, prep)
        if prep == 'transductive':                          # must be the band-table features, bit for bit
            G_tr, G_te = data.prepare_features(q, X_tr, X_te)
            assert np.array_equal(Ftr, G_tr) and np.array_equal(Fte, G_te)
            del G_tr, G_te
        gscale = float(kernels.gamma_scale(Ftr))
        common = {'prep': prep, 'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte),
                  'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()), 'gamma_scale': gscale,
                  'test_frac_outside_unit': float((np.abs(Fte) > 1.0).mean()), 'train_rows_repeated_patient': n_rep,
                  'fold_sig': fold_sig, 'host': host, 'cpu': cpu}
        rows, preds, grid_rows = [], {}, []

        def add(cname, d, hp):
            preds[cname] = {'pred': d['pred'], 'score': d['score']}
            rows.append({**common, 'classifier': cname, **T.metrics(yte, d['pred'], d['score']), **hp})

        def grid_row(arm, C, bw, label, d, flags):
            m = T.metrics(yte, d['pred'], d['score'])
            grid_rows.append({'prep': prep, 'model': model, 'q': q, 'seed': seed, 'arm': arm, 'C': C, 'bw': bw, 'bw_label': label,
                              **flags, 'cv_f1': d['cv_f1'], 'cv_folds_capped': d['cv_folds_capped'], 'cv_max_iter': d['cv_max_iter'],
                              'full_capped': d['full_capped'], 'full_n_iter': d['full_n_iter'], 'full_sec': round(d['full_sec'], 2),
                              'n_sv': d['n_sv'], 'test_f1': m['test_f1'], 'test_auc': m['test_auc'], 'collapse': m['collapse']})

        # ---- quantum arm, every (C, beta); the fixed quantum models share the beta = 1 kernel
        qp, fx, t_k = {}, {}, 0.0
        for beta in BETA_WIDE:
            t1 = time.time()
            with threadpool_limits(limits=N_THREADS):
                Ktr, Kte = kernels.quantum_kernels(Ftr, Fte, beta=beta)
            t_k += time.time() - t1
            for C, d in grid_fits('q', Ktr, ytr, Kte, folds, C_WIDE, None, seed, n_jobs).items():
                qp[(C, beta)] = d
            if beta == 1.0:
                fx = fixed_models(Ftr, Fte, ytr, Ktr, Kte, seed)
            del Ktr, Kte
        t_q = time.time() - t0
        for (C, b), d in qp.items():
            grid_row('quantum', C, b, str(b), d, {'in_base': int((C, b) in Q_BASE), 'in_rep': int((C, b) in Q_REP)})
        for tag, cand in (('q_base', Q_BASE), ('q_rep', Q_REP), ('q_wide', Q_WIDE)):
            C, b = cand[first_argmax([qp[k]['cv_f1'] for k in cand])]
            d = qp[(C, b)]
            add(tag, d, {'C': C, 'bw': b, 'bw_label': str(b), 'cv_f1': d['cv_f1'], 'n_sv': d['n_sv'], 'pick_capped': int(d['full_capped'] or d['cv_folds_capped'] > 0)})
        for cname, key in (('qsvm_bal', (1.0, 1.0)), ('qsvm_bal_b0.25', (1.0, 0.25))):
            d = qp[key]
            add(cname, d, {'C': 1.0, 'bw': key[1], 'bw_label': str(key[1]), 'cv_f1': d['cv_f1'], 'n_sv': d['n_sv']})

        # ---- RBF arm, every (C, gamma); 'scale' is passed as the string, so each fold uses its own value as GridSearchCV does
        t1 = time.time()
        rp = {}
        for g in GAMMA_WIDE:
            for C, d in grid_fits('rbf', Ftr, ytr, Fte, folds, C_WIDE, g, seed, n_jobs).items():
                rp[(C, g)] = d
        t_r = time.time() - t1
        for (C, g), d in rp.items():
            grid_row('rbf', C, gscale if g == 'scale' else float(g), str(g), d, {'in_base': int((C, g) in R_REP), 'in_rep': int((C, g) in R_REP)})
        for tag, cand in (('rbf_rep', R_REP), ('rbf_ext', R_EXT), ('rbf_wide', R_WIDE)):
            C, g = cand[first_argmax([rp[k]['cv_f1'] for k in cand])]
            d = rp[(C, g)]
            add(tag, d, {'C': C, 'bw': gscale if g == 'scale' else float(g), 'bw_label': str(g), 'cv_f1': d['cv_f1'], 'n_sv': d['n_sv'],
                         'pick_capped': int(d['full_capped'] or d['cv_folds_capped'] > 0)})

        # ---- fixed band-table models at C = 1
        for cname, d in fx.items():
            add(cname, d, {'C': 1.0, 'n_sv': d['n_sv']})

        save_unit(prep, name, seed, rows, grid_rows, preds, sub[te_idx], yte)
        got = {r['classifier']: r for r in rows}
        ncap = sum(int(r['full_capped']) + int(r['cv_folds_capped'] > 0) for r in grid_rows)
        print(f'{prep} {name} seed={seed} ntr={len(ytr)} nte={len(yte)} | picks q_wide C={got["q_wide"]["C"]:g} beta={got["q_wide"]["bw_label"]} '
              f'rbf_wide C={got["rbf_wide"]["C"]:g} gamma={got["rbf_wide"]["bw_label"]} | capped grid rows {ncap} | '
              f'quantum {t_q:.0f}s (kernels {t_k:.0f}s) rbf {t_r:.0f}s total {time.time() - t0:.0f}s fold_sig={fold_sig}', flush=True)


def items():
    """The 660 (encoder, q, seed) items, largest q first, so that a static share i % W holds every size."""
    return [(m, q, s) for q in sorted(QS, reverse=True) for s in range(20) for m in MODELS]


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['cell', 'worker'])
    ap.add_argument('--index', type=int)
    ap.add_argument('--of', type=int)
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds')
    ap.add_argument('--preps', default=','.join(PREPS))
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()
    print(f'run {a.kind} work={WORK} store={STORE} host={platform.node()} cpu={T.cpu_model()} cap={CAP}', flush=True)
    preps = a.preps.split(',')
    if a.kind == 'cell':
        for s in data.parse_seeds(a.seeds):
            run_item(a.model, a.q, s, preps, a.n_jobs)
    else:
        mine = [it for i, it in enumerate(items()) if i % a.of == a.index]
        print(f'worker {a.index} of {a.of}: {len(mine)} items', flush=True)
        for m, q, s in mine:
            run_item(m, q, s, preps, a.n_jobs)
    print('run finished', flush=True)
