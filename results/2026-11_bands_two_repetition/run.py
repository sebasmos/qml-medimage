#!/usr/bin/env python
"""run.py: the band cells with the two-repetition feature map (design and fixed rules: RUNBOOK.md of this folder).

One unit = (encoder, q, seed) on the band-table features (results/2026-11_rerun_v2: StandardScaler and PCA-q fitted
on the training rows, scaling to [-1, 1] fitted on training plus test rows), the same rows, split and inner folds as
the band tables and as results/2026-11_bands_tuned_quantum. Fitted in the unit, all class-weighted:
  r1_C1           one-repetition quantum SVM, C = 1, beta = 1 (band-table model qsvm_bal; the reference)
  two-repetition quantum SVM at every (C, beta) of the grid of the tuned quantum arm: inner 5-fold CV F1 on the
  training split and the test metrics of the refit on the whole training split; three rows are kept from it:
      r2_C1           C = 1, beta = 1 (the map bsp_r2 of qml_exact.kernels.VARIANTS under the Band B protocol)
      r2_tuned        the CV pick on the 30-point grid (the confirmatory grid of the tuned quantum arm)
      r2_tuned_base   the CV pick on the 20-point base grid (sensitivity)
  svm_linear_bal, svm_rbf_bal, svm_rbf_cv   the class-weighted classical SVMs of the band tables, constructed as in
                  results/2026-11_rerun_v2/run.py
The Band C candidates are not fitted here: analyze.py reuses the stored candidates of
results/2026-11_bands_tuned_quantum (same rows, features, seeds and inner folds).

  python run.py cell  --model rad-dino --q 4 --seeds 0-4
  python run.py check --model rad-dino --q 4 --seeds 0        (kernel identity checks, aggregate numbers only)

Outputs, both outside git:
  per-unit aggregate rows  -> <work>/units/<model>_q<q>_s<seed>.csv and <work>/grid/... (no per-row field)
  per-row test predictions -> <store>/<model>_q<q>_s<seed>.npz (cluster only, never printed)
Resumable: a unit whose CSV exists is skipped (the CSV is written last).
The log prints test metrics for seeds 0 to 9 only; for seeds 10 to 19 it prints the CV picks and the timing.
"""
import argparse
import hashlib
import importlib.util
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

# One thread per fit process, the kernel matrices in the parent with the full thread count: the setting of
# results/2026-11_bands_tuned_quantum/run.py (set before numpy is imported so that worker processes inherit it).
N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
WORK = os.environ.get('QR2_WORK', '/orcd/pool/005/sebasmos/qr2_bands')
STORE = os.environ.get('QR2_STORE', '/orcd/pool/005/sebasmos/data_private/bands_r2')

MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [4, 6, 8, 11, 16]
REPS = 2
HOLDOUT_FROM = 10                                   # seeds from here on: no test metric in the log


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The tuned quantum arm of the band cells: its grid, its inner-CV fit functions and its selection rule are imported,
# not copied (it registers the encoders and the seeded PCA through results/2026-11_rerun_v2/run.py).
TQ = load_script('tq_run', '2026-11_bands_tuned_quantum/run.py')
data, kernels, svm = TQ.data, TQ.kernels, TQ.svm
C_GRID, BETA_BASE, BETA_EXT_LO, N_FOLDS = TQ.C_GRID, TQ.BETA_BASE, TQ.BETA_EXT_LO, TQ.N_FOLDS
assert C_GRID == [0.01, 0.1, 1, 10, 100] and BETA_BASE == [0.25, 0.5, 1.0, 2.0] and BETA_EXT_LO == [0.125, 0.0625]
assert kernels.variant_by_name('bsp_r2') == ('bsp_r2', 'bsp', dict(beta=1.0, reps=REPS))


def r2_statevectors(A):
    """Statevectors of two repetitions of the paper block on the angles A: kernels.statevectors(sim, A, 'bsp', 2),
    that is kernels.Sim.bsp_reps, called on row blocks in threads. Rows are independent, so the blocks do not
    change any amplitude (checked bit for bit in `run.py check`)."""
    S, n = A.shape
    rows = int(min(256, max(16, 2 ** 21 // 2 ** n)))
    sim = kernels.Sim(n)
    psi = np.empty((S, 2 ** n), dtype=np.complex128)

    def work(a):
        psi[a:a + rows] = kernels.statevectors(sim, A[a:a + rows], 'bsp', REPS, rows=rows)

    with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
        list(ex.map(work, range(0, S, rows)))
    return psi


def r2_kernels(Ftr, Fte, beta):
    """K_train (8 dp, unit diagonal) and K_test (test x train, 8 dp) of the two-repetition map on angles beta * F:
    the operations of kernels.featuremap_kernels(('bsp_r2', 'bsp', dict(beta=beta, reps=2)), Ftr, Fte)."""
    psi_tr = r2_statevectors(beta * Ftr)
    psi_te = r2_statevectors(beta * Fte)
    with threadpool_limits(limits=N_THREADS):
        K_tr = kernels.fidelity_kernel(psi_tr, psi_tr, unit_diag=True)
        K_te = kernels.fidelity_kernel(psi_te, psi_tr)
    del psi_tr, psi_te
    return K_tr, K_te


def offdiag_mean(K):
    return float((K.sum() - np.trace(K)) / (len(K) * (len(K) - 1)))


def save_unit(name, seed, rows, grid_rows, preds, sub, yte):
    for r in rows:
        assert abs(TQ.f1_of(yte, preds[r['classifier']]['pred']) - r['test_f1']) < 1e-12, (name, seed, r['classifier'])
    arrs = {'subject': sub.astype(np.int64), 'y': yte.astype(np.int8)}
    for c, d in preds.items():
        arrs['pred_' + c] = d['pred'].astype(np.int8)
        arrs['score_' + c] = d['score'].astype(np.float64)
    udir, gdir = os.path.join(WORK, 'units'), os.path.join(WORK, 'grid')
    for d in (STORE, udir, gdir):
        os.makedirs(d, exist_ok=True)
    tmp = os.path.join(STORE, f'.{name}_s{seed}.tmp.npz')
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(STORE, f'{name}_s{seed}.npz'))
    tmpg = os.path.join(gdir, f'.{name}_s{seed}.tmp')
    pd.DataFrame(grid_rows).to_csv(tmpg, index=False)
    os.replace(tmpg, os.path.join(gdir, f'{name}_s{seed}.csv'))
    tmpc = os.path.join(udir, f'.{name}_s{seed}.tmp')
    pd.DataFrame(rows).to_csv(tmpc, index=False)
    os.replace(tmpc, os.path.join(udir, f'{name}_s{seed}.csv'))          # done marker, written last


def prepare_unit(model, q, seed):
    """Band-table features, labels, patient ids, inner folds and their signature (the recipe of the tuned quantum
    arm, so that the signature can be compared with the stored one)."""
    from sklearn.model_selection import StratifiedKFold
    X, y, classes, fname = data.load_xy_model(model, seed)
    emb_dim = X.shape[1]
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)       # the call of results/2026-11_rerun_v2/run.py
    del X
    sub, tr_idx, te_idx, yte2 = TQ.split_ids(model, seed)
    assert np.array_equal(yte, yte2), 'test labels differ from the recomputed split'
    n_rep = int(len(tr_idx) - len(np.unique(sub[tr_idx])))           # training rows whose patient has another training row
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr))
    h = hashlib.sha256()
    h.update(np.asarray(te_idx, np.int64).tobytes())
    for _, va in folds:
        h.update(np.asarray(va, np.int64).tobytes())
    return dict(Ftr=Ftr, Fte=Fte, ytr=ytr, yte=yte, sub_te=sub[te_idx], folds=folds, fold_sig=h.hexdigest()[:16],
                n_rep=n_rep, emb_dim=emb_dim, fname=fname)


def run_cell(model, q, seeds, n_jobs):
    from joblib import Parallel, delayed
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC
    name = f'{model}_q{q}'
    host, cpu = platform.node(), TQ.cpu_model()
    for seed in seeds:
        if os.path.exists(os.path.join(WORK, 'units', f'{name}_s{seed}.csv')):
            print(f'{name} seed {seed}: done, skipped', flush=True)
            continue
        t0 = time.time()
        u = prepare_unit(model, q, seed)
        Ftr, Fte, ytr, yte, folds = u['Ftr'], u['Fte'], u['ytr'], u['yte'], u['folds']
        gscale = float(kernels.gamma_scale(Ftr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()),
                  'test_pos': int(yte.sum()), 'emb_dim': u['emb_dim'], 'source_file': u['fname'], 'gamma_scale': gscale,
                  'train_rows_repeated_patient': u['n_rep'], 'fold_sig': u['fold_sig'], 'host': host, 'cpu': cpu}
        rows, preds, grid_rows = [], {}, []

        def add(cname, pred, score, hp):
            preds[cname] = {'pred': np.asarray(pred), 'score': np.asarray(score)}
            rows.append({**common, 'classifier': cname, **TQ.metrics(yte, np.asarray(pred), np.asarray(score)), **hp})

        # one repetition, C = 1, beta = 1: the band-table model qsvm_bal (kernel call and estimator of rerun_v2)
        t1 = time.time()
        with threadpool_limits(limits=N_THREADS):
            K1_tr, K1_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
        clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K1_tr, ytr)
        add('r1_C1', clf.predict(K1_te), clf.decision_function(K1_te),
            {'C': 1.0, 'bw': 1.0, 'bw_label': '1.0', 'n_sv': int(clf.n_support_.sum()), 'offdiag_mean': offdiag_mean(K1_tr)})
        del K1_tr, K1_te
        t_r1 = time.time() - t1

        # two repetitions, every (C, beta): the loop of the tuned quantum arm (TQ.quantum_arm) with the kernel exchanged;
        # candidate order C outer, beta inner, base grid first, then the two lower beta values
        t1, t_k, pts = time.time(), 0.0, {}
        for beta in BETA_BASE + BETA_EXT_LO:
            tk = time.time()
            Ktr, Kte = r2_kernels(Ftr, Fte, beta)
            t_k += time.time() - tk
            cv = Parallel(n_jobs=n_jobs)(delayed(TQ._fit_fold)(Ktr, ytr, tr, va, C) for C in C_GRID for tr, va in folds)
            full = Parallel(n_jobs=n_jobs)(delayed(TQ._fit_full)(Ktr, ytr, Kte, C) for C in C_GRID)
            od = offdiag_mean(Ktr)
            for i, C in enumerate(C_GRID):
                pred, score, nsv = full[i]
                pts[(C, beta)] = dict(cv_f1=float(np.mean(cv[i * len(folds):(i + 1) * len(folds)])), pred=pred, score=score,
                                      n_sv=nsv, offdiag_mean=od)
            del Ktr, Kte
        base = [(C, b) for C in C_GRID for b in BETA_BASE]
        ext = base + [(C, b) for C in C_GRID for b in BETA_EXT_LO]
        for (C, b), d in pts.items():
            m = TQ.metrics(yte, d['pred'], d['score'])
            grid_rows.append({'model': model, 'q': q, 'seed': seed, 'arm': 'r2', 'C': C, 'bw': b, 'bw_label': str(b),
                              'in_base': int((C, b) in base), 'cv_f1': d['cv_f1'], 'test_f1': m['test_f1'],
                              'test_auc': m['test_auc'], 'collapse': m['collapse'], 'offdiag_mean': d['offdiag_mean']})

        def hp_of(key, extra=None):
            d = pts[key]
            return {'C': float(key[0]), 'bw': key[1], 'bw_label': str(key[1]), 'cv_f1': d['cv_f1'], 'n_sv': d['n_sv'],
                    'offdiag_mean': d['offdiag_mean'], **(extra or {})}

        add('r2_C1', pts[(1, 1.0)]['pred'], pts[(1, 1.0)]['score'], hp_of((1, 1.0)))
        for cname, cand in (('r2_tuned', ext), ('r2_tuned_base', base)):
            key = cand[TQ.first_argmax([pts[k]['cv_f1'] for k in cand])]
            add(cname, pts[key]['pred'], pts[key]['score'], hp_of(key, {'kernel_sec': round(t_k, 1)}))
        t_r2 = time.time() - t1

        # classical SVMs of the band tables on the same features (constructors of results/2026-11_rerun_v2/run.py)
        t1 = time.time()
        clf = SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed).fit(Ftr, ytr)
        add('svm_linear_bal', clf.predict(Fte), clf.decision_function(Fte), {'C': 1.0, 'n_sv': int(clf.n_support_.sum())})
        clf = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed).fit(Ftr, ytr)
        add('svm_rbf_bal', clf.predict(Fte), clf.decision_function(Fte),
            {'C': 1.0, 'bw': gscale, 'bw_label': 'scale', 'n_sv': int(clf.n_support_.sum())})
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                          scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
        gs.fit(Ftr, ytr)
        best, g = gs.best_estimator_, gs.best_params_['gamma']
        add('svm_rbf_cv', best.predict(Fte), best.decision_function(Fte),
            {'C': float(gs.best_params_['C']), 'bw': gscale if g == 'scale' else float(g), 'bw_label': str(g),
             'cv_f1': float(gs.best_score_), 'n_sv': int(best.n_support_.sum())})
        t_cl = time.time() - t1

        save_unit(name, seed, rows, grid_rows, preds, u['sub_te'], yte)
        got = {r['classifier']: r for r in rows}
        shown = (' '.join(f"{k}={got[k]['test_f1']:.3f}" for k in got) if seed < HOLDOUT_FROM
                 else 'hold-out seed, test metrics not printed')
        print(f"{name} seed={seed} ntr={len(ytr)} nte={len(yte)} | {shown} | r2 pick C={got['r2_tuned']['C']} "
              f"beta={got['r2_tuned']['bw_label']} rbf pick C={got['svm_rbf_cv']['C']} gamma={got['svm_rbf_cv']['bw_label']} | "
              f"r1 {t_r1:.0f}s r2 {t_r2:.0f}s (kernels {t_k:.0f}s) classical {t_cl:.0f}s total {time.time() - t0:.0f}s "
              f"fold_sig={u['fold_sig']}", flush=True)


def check(model, q, seeds):
    """Kernel identity checks; only the largest absolute differences are printed.
    1. the threaded two-repetition statevectors against kernels.statevectors in one call (expected: identical)
    2. this script's kernels against kernels.featuremap_kernels(bsp_r2) (the call of the feature-map screen)
    3. the same against the blocks of the Gram on training plus test rows, the way results/2026-11_favourable_regime
       computes it (fv_run.py: featuremap_kernels(variant, F_u, F_u[:1]))
    4. kernels.Sim with one repetition against the validated fast path of the paper circuit (bsp_statevectors)."""
    for seed in seeds:
        u = prepare_unit(model, q, seed)
        Ftr, Fte = u['Ftr'], u['Fte']
        sim = kernels.Sim(q)
        ref = kernels.statevectors(sim, Fte, 'bsp', REPS)
        d1 = float(np.abs(r2_statevectors(Fte) - ref).max())
        K_tr, K_te = r2_kernels(Ftr, Fte, 1.0)
        with threadpool_limits(limits=N_THREADS):
            G_tr, G_te, _ = kernels.featuremap_kernels(kernels.variant_by_name('bsp_r2'), Ftr, Fte)
            d2 = max(float(np.abs(K_tr - G_tr).max()), float(np.abs(K_te - G_te).max()))
            N = len(Ftr)
            F_u = np.vstack([Ftr, Fte])
            K_u, _, _ = kernels.featuremap_kernels(kernels.variant_by_name('bsp_r2'), F_u, F_u[:1])
            d3 = max(float(np.abs(K_tr - K_u[:N, :N]).max()), float(np.abs(K_te - K_u[N:, :N]).max()))
        d4 = float(np.abs(sim.bsp_reps(Fte, 1) - kernels.bsp_statevectors(Fte)).max())
        print(f'check {model} q={q} seed={seed}: threaded vs single-call statevectors max abs diff {d1:.3g}; '
              f'kernels vs featuremap_kernels(bsp_r2) {d2:.3g}; vs union-Gram blocks {d3:.3g}; '
              f'Sim one repetition vs fast path (amplitudes) {d4:.3g}; r2 train off-diagonal mean {offdiag_mean(K_tr):.4f}', flush=True)
        assert d1 == 0.0 and d2 <= 2e-8 and d3 <= 2e-8 and d4 < 1e-12


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['cell', 'check'])
    ap.add_argument('--model', choices=MODELS, required=True)
    ap.add_argument('--q', type=int, choices=QS, required=True)
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = ap.parse_args()
    print(f'run {a.kind} model={a.model} q={a.q} seeds={a.seeds} work={WORK} store={STORE} host={platform.node()} cpu={TQ.cpu_model()}', flush=True)
    if a.kind == 'cell':
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.n_jobs)
    else:
        check(a.model, a.q, data.parse_seeds(a.seeds))
    print('run finished', flush=True)
