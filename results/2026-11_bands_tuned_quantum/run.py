#!/usr/bin/env python
"""run.py: band cells with a TUNED quantum arm (design and fixed rules: RUNBOOK.md of this folder).

One unit = (preprocessing arm, encoder, q, seed). For each unit, on the same rows, features and inner folds:
  quantum kernel SVM, class-weighted, raw fidelity kernel of the paper circuit, every (C, beta) of the grid:
      inner 5-fold CV F1 on the training split and the test metrics of the refit on the whole training split
  RBF SVM, class-weighted, GridSearchCV exactly as the band tables (svm.RBF_GRID), plus the two extra gamma values
  the Band C candidates on the PCA features (logistic regression, random forest, gradient boosting, MLP; the
      RBF SVM candidate of that set is the tuned RBF above), through the reported script, unchanged
Mode `full` fits the five Band C candidates on the standardised full embedding (independent of q and of the
preprocessing arm).

  python run.py cell --model rad-dino --q 4 --seeds 0-4 [--preps train_only,transductive]
  python run.py full --model rad-dino --seeds 0-4
  python run.py cell --index 17        (array map: index = 33 * seed_chunk + 11 * encoder + q_i, 0 to 131)
  python run.py full --index 135       (132 + 3 * seed_chunk + encoder, 132 to 143)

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

# One thread per process for every fit (the setting of the reported best-classical job): the grid searches run 8
# worker processes, and workers that each open 8 OpenMP or BLAS threads stall. Set before numpy is imported so that
# the worker processes inherit it. The kernel matrices are computed in the parent with the full thread count.
N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
WORK = os.environ.get('QTQ_WORK', '/orcd/pool/005/sebasmos/qtq_bands_tuned')
STORE = os.environ.get('QTQ_STORE', '/orcd/pool/005/sebasmos/data_private/bands_tunedq')

PREPS = ['train_only', 'transductive']
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
SEED_CHUNKS = ['0-4', '5-9', '10-14', '15-19']
C_GRID = [0.01, 0.1, 1, 10, 100]                    # = svm.RBF_GRID['C']
BETA_BASE = [0.25, 0.5, 1.0, 2.0]                   # quantum bandwidth factor on the angles, base grid
BETA_EXT_LO = [0.125, 0.0625]                       # computed in the same pass, used only if the edge rule fires
GAMMA_EXT_LO = [0.001, 0.0001]                      # same for the RBF arm
N_FOLDS = 5
BC_OTHERS = ['logreg', 'rf', 'hgb', 'mlp']          # Band C candidates besides the RBF SVM


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')                   # registers the encoders, seeded PCA
B = load_script('best_classical_run', '2026-11_method_best_classical/run.py')
data, kernels, svm = R.data, R.kernels, R.svm
assert svm.RBF_GRID == {'C': C_GRID, 'gamma': ['scale', 0.01, 0.1, 1]}, svm.RBF_GRID


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def split_ids(model, seed):
    """Patient ids of all rows, train and test row indices, test labels: same filter and split as
    qml_exact.data.load_xy and split_like_qsvm (copied from results/2026-11_bands_holm/refit.py::test_subjects)."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    df = pd.read_parquet(data.model_path(model, seed))
    col = next(c for c in data.INSURANCE_COLS if c in df.columns)
    df = df[[col, 'embedding', 'subject_id']].dropna(subset=[col, 'embedding'])
    y = LabelEncoder().fit_transform(df[col].astype(str).values)
    idx = np.arange(len(df))
    tr, tmp, _, ytmp = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=seed)
    _, te, _, yte = train_test_split(tmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return df['subject_id'].to_numpy(), tr, te, np.asarray(yte)


def prepare(q, X_tr, X_te, prep):
    """StandardScaler (train) -> PCA-q (train, seeded full SVD) -> MinMax to [-1, 1]; fitted on the training rows
    only (train_only, test angles not clipped) or on training plus test rows (transductive, the band-table path)."""
    F_tr, F_te = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=(prep == 'train_only'), pi_angles=False)
    return np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)


def metrics(y, pred, score):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    f1 = float(f1_score(y, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_auc': float(roc_auc_score(y, score)),
            'test_precision': float(precision_score(y, pred, pos_label=1, zero_division=0)),
            'test_recall': float(recall_score(y, pred, pos_label=1, zero_division=0)),
            'test_accuracy': float(accuracy_score(y, pred)),
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0)}


def _fit_fold(K, y, tr, va, C):
    from sklearn.metrics import f1_score
    from sklearn.svm import SVC
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced')
    clf.fit(K[np.ix_(tr, tr)], y[tr])
    return float(f1_score(y[va], clf.predict(K[np.ix_(va, tr)]), pos_label=1, zero_division=0))


def _fit_full(Ktr, ytr, Kte, C):
    from sklearn.svm import SVC
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced')
    clf.fit(Ktr, ytr)
    return np.asarray(clf.predict(Kte)), np.asarray(clf.decision_function(Kte)), int(clf.n_support_.sum())


def first_argmax(v):
    """Index of the first maximum: the tie rule of GridSearchCV (rank 1, first in candidate order)."""
    return int(np.argmax(np.asarray(v, float)))


def quantum_arm(Ftr, Fte, ytr, yte, folds, n_jobs):
    """Every (C, beta): inner-CV F1 and the refit on the whole training split. Candidate order as
    sklearn ParameterGrid: C outer, beta inner, base grid first, then the extension values."""
    from joblib import Parallel, delayed
    pts, t_k = {}, 0.0
    for beta in BETA_BASE + BETA_EXT_LO:
        t0 = time.time()
        with threadpool_limits(limits=N_THREADS):
            Ktr, Kte = kernels.quantum_kernels(Ftr, Fte, beta=beta)
        t_k += time.time() - t0
        cv = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(Ktr, ytr, tr, va, C) for C in C_GRID for tr, va in folds)
        full = Parallel(n_jobs=n_jobs)(delayed(_fit_full)(Ktr, ytr, Kte, C) for C in C_GRID)
        for i, C in enumerate(C_GRID):
            pred, score, nsv = full[i]
            pts[(C, beta)] = dict(cv_f1=float(np.mean(cv[i * len(folds):(i + 1) * len(folds)])), pred=pred, score=score,
                                  n_sv=nsv, offdiag_mean=float((Ktr.sum() - np.trace(Ktr)) / (len(Ktr) * (len(Ktr) - 1))))
        del Ktr, Kte
    base = [(C, b) for C in C_GRID for b in BETA_BASE]
    ext = base + [(C, b) for C in C_GRID for b in BETA_EXT_LO]
    return pts, base, ext, t_k


def rbf_arm(Ftr, Fte, ytr, yte, seed, n_jobs):
    """GridSearchCV as in the band tables (results/2026-11_rerun_v2/run.py, classifier svm_rbf_cv). One search over
    the base grid followed by the extension values; the base pick is the first best among the first 20 candidates,
    which is what a search over the base grid alone returns (same folds, same fits)."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    grid = [svm.RBF_GRID, {'C': C_GRID, 'gamma': GAMMA_EXT_LO}]
    gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), grid, scoring='f1', cv=cv,
                      n_jobs=n_jobs, refit=False)
    gs.fit(Ftr, ytr)
    params, mean = gs.cv_results_['params'], np.asarray(gs.cv_results_['mean_test_score'], float)
    n_base = len(C_GRID) * len(svm.RBF_GRID['gamma'])
    assert len(params) == n_base + len(C_GRID) * len(GAMMA_EXT_LO)
    assert all(p['gamma'] in svm.RBF_GRID['gamma'] for p in params[:n_base])
    out = {}
    for tag, n in (('base', n_base), ('ext', len(params))):
        i = first_argmax(mean[:n])
        clf = SVC(kernel='rbf', class_weight='balanced', random_state=seed, **params[i]).fit(Ftr, ytr)
        out[tag] = dict(C=float(params[i]['C']), gamma=params[i]['gamma'], cv_f1=float(mean[i]),
                        pred=np.asarray(clf.predict(Fte)), score=np.asarray(clf.decision_function(Fte)),
                        n_sv=int(clf.n_support_.sum()))
    return out, [(float(p['C']), p['gamma'], float(m)) for p, m in zip(params, mean)]


def band_c_candidates(names, Ftr, ytr, Fte, yte, seed, n_jobs):
    """The Band C candidates through the reported run_one (grids, folds and estimators unchanged); the fitted best
    estimator is recorded for the per-row store, as in results/2026-11_bands_holm/refit.py."""
    import sklearn.model_selection as ms
    fitted = []
    orig = ms.GridSearchCV

    class RecordingGridSearchCV(orig):
        def fit(self, *args, **kw):
            out = super().fit(*args, **kw)
            fitted.append(self)
            return out

    ms.GridSearchCV = RecordingGridSearchCV
    rows, store = [], {}
    try:
        cands = B.candidates(seed)
        for name in names:
            est, grid = cands[name]
            n0 = len(fitted)
            r = B.run_one(name, est, grid, Ftr, ytr, Fte, yte, seed, n_jobs)
            assert len(fitted) == n0 + 1
            best = fitted[-1].best_estimator_
            store[name] = dict(pred=np.asarray(best.predict(Fte)), score=np.asarray(B.score_vec(best, Fte)))
            rows.append(r)
    finally:
        ms.GridSearchCV = orig
    return rows, store


def f1_of(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def save_unit(sub_dir, name, seed, rows, grid_rows, preds, sub, yte):
    for r in rows:
        assert abs(f1_of(yte, preds[r['classifier']]['pred']) - r['test_f1']) < 1e-12, (name, seed, r['classifier'])
    arrs = {'subject': sub.astype(np.int64), 'y': yte.astype(np.int8)}
    for c, d in preds.items():
        arrs['pred_' + c] = d['pred'].astype(np.int8)
        arrs['score_' + c] = d['score'].astype(np.float64)
    sdir = os.path.join(STORE, sub_dir)
    udir = os.path.join(WORK, 'units', sub_dir)
    gdir = os.path.join(WORK, 'grid', sub_dir)
    for d in (sdir, udir, gdir):
        os.makedirs(d, exist_ok=True)
    tmp = os.path.join(sdir, f'.{name}_s{seed}.tmp.npz')
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(sdir, f'{name}_s{seed}.npz'))
    if grid_rows is not None:
        tmpg = os.path.join(gdir, f'.{name}_s{seed}.tmp')
        pd.DataFrame(grid_rows).to_csv(tmpg, index=False)
        os.replace(tmpg, os.path.join(gdir, f'{name}_s{seed}.csv'))
    tmpc = os.path.join(udir, f'.{name}_s{seed}.tmp')
    pd.DataFrame(rows).to_csv(tmpc, index=False)
    os.replace(tmpc, os.path.join(udir, f'{name}_s{seed}.csv'))          # done marker, written last


def run_cell(model, q, seeds, preps, n_jobs):
    from sklearn.model_selection import StratifiedKFold
    name = f'{model}_q{q}'
    host, cpu = platform.node(), cpu_model()
    for seed in seeds:
        todo = [p for p in preps if not os.path.exists(os.path.join(WORK, 'units', p, f'{name}_s{seed}.csv'))]
        if not todo:
            print(f'{name} seed {seed}: done, skipped', flush=True)
            continue
        X, y, classes, fname = data.load_xy_model(model, seed)
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
        ytr, yte = np.asarray(y_tr), np.asarray(y_te)
        emb_dim = X.shape[1]
        del X
        sub, tr_idx, te_idx, yte2 = split_ids(model, seed)
        assert np.array_equal(yte, yte2), 'test labels differ from the recomputed split'
        n_rep = int(len(tr_idx) - len(np.unique(sub[tr_idx])))      # training rows whose patient has another training row
        folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr))
        h = hashlib.sha256()
        h.update(np.asarray(te_idx, np.int64).tobytes())
        for _, va in folds:
            h.update(np.asarray(va, np.int64).tobytes())
        fold_sig = h.hexdigest()[:16]
        for prep in todo:
            t0 = time.time()
            Ftr, Fte = prepare(q, X_tr, X_te, prep)
            if prep == 'transductive':                              # must be the band-table features, bit for bit
                G_tr, G_te = data.prepare_features(q, X_tr, X_te)
                assert np.array_equal(Ftr, G_tr) and np.array_equal(Fte, G_te)
                del G_tr, G_te
            gscale = float(kernels.gamma_scale(Ftr))
            common = {'prep': prep, 'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte),
                      'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()), 'emb_dim': emb_dim, 'source_file': fname,
                      'gamma_scale': gscale, 'test_abs_angle_max': float(np.abs(Fte).max()),
                      'test_frac_outside_unit': float((np.abs(Fte) > 1.0).mean()), 'train_rows_repeated_patient': n_rep,
                      'fold_sig': fold_sig, 'host': host, 'cpu': cpu}
            rows, preds, grid_rows = [], {}, []

            def add(cname, d, hp):
                preds[cname] = {'pred': d['pred'], 'score': d['score']}
                rows.append({**common, 'classifier': cname, **metrics(yte, d['pred'], d['score']), **hp})

            # quantum arm
            pts, base, ext, t_k = quantum_arm(Ftr, Fte, ytr, yte, folds, n_jobs)
            for (C, b), d in pts.items():
                m = metrics(yte, d['pred'], d['score'])
                grid_rows.append({'prep': prep, 'model': model, 'q': q, 'seed': seed, 'arm': 'quantum', 'C': C, 'bw': b,
                                  'bw_label': str(b), 'in_base': int((C, b) in base), 'cv_f1': d['cv_f1'],
                                  'test_f1': m['test_f1'], 'test_auc': m['test_auc'], 'collapse': m['collapse']})
            for tag, cand in (('base', base), ('ext', ext)):
                C, b = cand[first_argmax([pts[k]['cv_f1'] for k in cand])]
                add(f'q_tuned_{tag}', pts[(C, b)], {'C': C, 'bw': b, 'bw_label': str(b), 'cv_f1': pts[(C, b)]['cv_f1'],
                                                    'n_sv': pts[(C, b)]['n_sv'], 'kernel_sec': round(t_k, 1)})
            for cname, key in (('q_C1_b1', (1, 1.0)), ('q_C1_b0.25', (1, 0.25))):
                add(cname, pts[key], {'C': 1.0, 'bw': key[1], 'bw_label': str(key[1]), 'cv_f1': pts[key]['cv_f1'],
                                      'n_sv': pts[key]['n_sv'], 'offdiag_mean': pts[key]['offdiag_mean']})
            t_q = time.time() - t0

            # tuned RBF arm (band-table definition) and its extension
            t1 = time.time()
            rb, rgrid = rbf_arm(Ftr, Fte, ytr, yte, seed, n_jobs)
            for i, (C, g, m) in enumerate(rgrid):
                grid_rows.append({'prep': prep, 'model': model, 'q': q, 'seed': seed, 'arm': 'rbf', 'C': C,
                                  'bw': gscale if g == 'scale' else float(g), 'bw_label': str(g),
                                  'in_base': int(i < len(C_GRID) * 4), 'cv_f1': m})
            for tag in ('base', 'ext'):
                d = rb[tag]
                add(f'rbf_tuned_{tag}', d, {'C': d['C'], 'bw': gscale if d['gamma'] == 'scale' else float(d['gamma']),
                                            'bw_label': str(d['gamma']), 'cv_f1': d['cv_f1'], 'n_sv': d['n_sv']})
            t_r = time.time() - t1

            # Band C candidates on the PCA features; its RBF SVM candidate is the tuned RBF on the base grid
            t1 = time.time()
            brow, bstore = band_c_candidates(BC_OTHERS, Ftr, ytr, Fte, yte, seed, n_jobs)
            for r in brow:
                cname = 'pca:' + r['classifier']
                preds[cname] = bstore[r['classifier']]
                m = metrics(yte, bstore[r['classifier']]['pred'], bstore[r['classifier']]['score'])
                assert abs(m['test_f1'] - r['test_f1']) < 1e-12
                rows.append({**common, 'classifier': cname, **m, 'cv_f1': r['cv_f1'], 'hyperparams': r['hyperparams']})
            d = rb['base']
            add('pca:svm_rbf', d, {'C': d['C'], 'bw': gscale if d['gamma'] == 'scale' else float(d['gamma']),
                                   'bw_label': str(d['gamma']), 'cv_f1': d['cv_f1']})
            t_b = time.time() - t1

            save_unit(prep, name, seed, rows, grid_rows, preds, sub[te_idx], yte)
            got = {r['classifier']: r for r in rows}
            print(f'  times: quantum {t_q:.0f}s rbf {t_r:.0f}s band-C {t_b:.0f}s', flush=True)
            print(f'{prep} {name} seed={seed} ntr={len(ytr)} nte={len(yte)} | ' +
                  ' '.join(f"{k}={got[k]['test_f1']:.3f}" for k in ('q_tuned_base', 'q_tuned_ext', 'q_C1_b1', 'q_C1_b0.25', 'rbf_tuned_base', 'rbf_tuned_ext')) +
                  f" | q pick C={got['q_tuned_base']['C']} beta={got['q_tuned_base']['bw_label']} rbf pick C={got['rbf_tuned_base']['C']} gamma={got['rbf_tuned_base']['bw_label']}"
                  f' | quantum {t_q:.0f}s (kernels {t_k:.0f}s) rbf {t_r:.0f}s band-C {t_b:.0f}s fold_sig={fold_sig}', flush=True)


def run_full(model, seeds, n_jobs):
    from sklearn.preprocessing import StandardScaler
    host, cpu = platform.node(), cpu_model()
    for seed in seeds:
        if os.path.exists(os.path.join(WORK, 'units', 'full', f'{model}_s{seed}.csv')):
            print(f'full {model} seed {seed}: done, skipped', flush=True)
            continue
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, seed)
        sc = StandardScaler().fit(Xtr)                                   # as the reported script, featureset full
        Ftr, Fte = sc.transform(Xtr).astype(np.float64), sc.transform(Xte).astype(np.float64)
        ytr, yte = np.asarray(ytr), np.asarray(yte)
        sub, tr_idx, te_idx, yte2 = split_ids(model, seed)
        assert np.array_equal(yte, yte2)
        common = {'prep': 'full', 'model': model, 'q': 'full', 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte),
                  'emb_dim': X.shape[1], 'source_file': fname, 'host': host, 'cpu': cpu}
        del X
        brow, bstore = band_c_candidates(B.CLASSIFIERS, Ftr, ytr, Fte, yte, seed, n_jobs)
        rows, preds = [], {}
        for r in brow:
            cname = 'full:' + r['classifier']
            preds[cname] = bstore[r['classifier']]
            m = metrics(yte, bstore[r['classifier']]['pred'], bstore[r['classifier']]['score'])
            rows.append({**common, 'classifier': cname, **m, 'cv_f1': r['cv_f1'], 'hyperparams': r['hyperparams']})
        save_unit('full', model, seed, rows, None, preds, sub[te_idx], yte)
        print(f'full {model} seed={seed} | ' + ' '.join(f"{r['classifier']}={r['test_f1']:.3f}(cv{r['cv_f1']:.3f})" for r in rows) +
              f' | {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['cell', 'full'])
    ap.add_argument('--index', type=int)
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds')
    ap.add_argument('--preps', default=','.join(PREPS))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = ap.parse_args()
    if a.index is not None:
        if a.kind == 'cell':
            assert 0 <= a.index < 132
            a.seeds = SEED_CHUNKS[a.index // 33]
            a.model, a.q = MODELS[(a.index % 33) // 11], QS[a.index % 11]
        else:
            assert 132 <= a.index < 144
            a.seeds, a.model = SEED_CHUNKS[(a.index - 132) // 3], MODELS[(a.index - 132) % 3]
    if a.model is None or a.seeds is None or (a.kind == 'cell' and a.q is None):
        sys.exit('need --index, or --model, --seeds (and --q for cell)')
    print(f'run {a.kind} model={a.model} q={a.q} seeds={a.seeds} work={WORK} store={STORE} host={platform.node()} cpu={cpu_model()}', flush=True)
    if a.kind == 'cell':
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.preps.split(','), a.n_jobs)
    else:
        run_full(a.model, data.parse_seeds(a.seeds), a.n_jobs)
    print('run finished', flush=True)
