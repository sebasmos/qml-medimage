#!/usr/bin/env python
"""run.py: the 300 insurance units of the two-repetition band run on an extended quantum grid, fits with no iteration
cap and a wall-clock limit per fit (design and fixed rules: RUNBOOK.md of this folder).

One unit = (preprocessing arm, encoder, q, seed), the units of results/2026-11_bands_two_repetition_widegrid: the same
rows, split, features, inner folds and two-repetition kernel (the same calls: split and features of
results/2026-11_bands_tuned_quantum/run.py, r2_kernels of results/2026-11_bands_two_repetition/run.py). Only the
quantum arm is fitted here, at every (C, beta) of
  beta in {1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1, 2}   (the three lowest values are new)
  C    in {0.01, 0.1, 1, 10, 100, 1000, 10000}             (round r1)
  C    in the further values given with --cs                (later rounds, only if the edge rule asks: 1e5, 1e6, 1e7)
inner 5-fold CV F1 on the training split and the refit on the whole training split, through edge_fits.py (one process
per fit, no iteration cap, stopped at --limit seconds and then replaced by the fit with the cap of 20,000,000).
The tuned RBF SVM and the classical candidates are not fitted: analyze.py reuses the stored ones.

  python run.py cell   --model rad-dino --q 4 --seeds 0,10 --limit 600 [--preps train_only,transductive] [--round r1] [--cs 100000]
  python run.py worker --index 3 --of 60 --limit 600 [--round r1] [--cs ...]
  python run.py smoke_compare        units under QFL_E1_ROOT against stored grid rows of the wide-grid folder (aggregates only)

Outputs, outside git, under QFL_E1_ROOT (default /orcd/pool/005/sebasmos/qfl_two_rep/e1):
  work/<round>/grid/<prep>/<encoder>_q<q>_s<seed>.csv    one row per grid point (aggregates; written last: done marker)
  work/<round>/fits/<prep>/<encoder>_q<q>_s<seed>.csv    one row per fit: seconds, iterations, stopped, hit_cap
  private/<round>/<prep>/<encoder>_q<q>_s<seed>.npz      per-row test predictions of every grid point (cluster only)
"""
import argparse
import glob
import hashlib
import importlib.util
import os
import platform
import sys
import time
import warnings

# as the stored scripts: one thread per fit process, set before numpy is imported; kernels use the parent pool
N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_E1_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/e1')
WORK, STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')
D2_GRID = os.environ.get('QFL_E1_D2GRID', '/orcd/pool/005/sebasmos/qfl_two_rep/d2/work/grid')    # stored grid rows of the wide-grid folder
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [4, 6, 8, 11, 16]
PREPS = ['train_only', 'transductive']
BETAS = [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0]
C_BASE = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
N_FOLDS = 5


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


QR2 = load_script('qr2_run', os.path.join(RESULTS, '2026-11_bands_two_repetition', 'run.py'))      # the two-repetition kernel
T, data, kernels = QR2.TQ, QR2.data, QR2.kernels
EF = load_script('edge_fits', os.path.join(HERE, 'edge_fits.py'))
W = load_script('qe6_run', os.path.join(RESULTS, '2026-11_bands_tuned_quantum_widegrid', 'run.py'))   # candidate order of the stored 42-point grid
assert QR2.QS == QS and QR2.MODELS == MODELS and T.PREPS == PREPS and EF.CAP == W.CAP == 20_000_000
assert W.C_WIDE == C_BASE and W.BETA_WIDE == BETAS[3:] and len(W.Q_WIDE) == 42


def unit_data(model, seed):
    """Rows, split, patient ids, inner folds and their signature: the calls of run_item of the wide-grid rerun."""
    from sklearn.model_selection import StratifiedKFold
    X, y, classes, fname = data.load_xy_model(model, seed)
    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
    ytr, yte = np.asarray(y_tr), np.asarray(y_te)
    del X
    sub, tr_idx, te_idx, yte2 = T.split_ids(model, seed)
    assert np.array_equal(yte, yte2), 'test labels differ from the recomputed split'
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr))
    h = hashlib.sha256()
    h.update(np.asarray(te_idx, np.int64).tobytes())
    for _, va in folds:
        h.update(np.asarray(va, np.int64).tobytes())
    return dict(X_tr=X_tr, X_te=X_te, ytr=ytr, yte=yte, sub_te=sub[te_idx], folds=folds, fold_sig=h.hexdigest()[:16],
                n_rep=int(len(tr_idx) - len(np.unique(sub[tr_idx]))))


def features(u, q, prep):
    Ftr, Fte = T.prepare(q, u['X_tr'], u['X_te'], prep)
    if prep == 'transductive':                              # must be the band-table features, bit for bit
        G_tr, G_te = data.prepare_features(q, u['X_tr'], u['X_te'])
        assert np.array_equal(Ftr, G_tr) and np.array_equal(Fte, G_te)
    return Ftr, Fte


def r2_kernel_list(Ftr, Fte, betas):
    """The two-repetition kernels of the stored insurance run, one (K_train, K_test) per beta. r2_kernels is called with
    one BLAS thread per state-vector thread, the state in which the stored run calls it; it raises the limit itself
    for the Gram products."""
    out = []
    for beta in betas:
        with threadpool_limits(limits=1):
            out.append(QR2.r2_kernels(Ftr, Fte, beta))
    return out


def run_unit(model, q, seed, preps, cs, rnd, limit, n_jobs):
    name = f'{model}_q{q}'
    gdir = os.path.join(WORK, rnd, 'grid')
    todo = [p for p in preps if not os.path.exists(os.path.join(gdir, p, f'{name}_s{seed}.csv'))]
    if not todo:
        print(f'{rnd} {name} seed {seed}: done, skipped', flush=True)
        return
    host, cpu = platform.node(), T.cpu_model()
    u = unit_data(model, seed)
    ytr, yte = u['ytr'], u['yte']
    for prep in todo:
        t0 = time.time()
        Ftr, Fte = features(u, q, prep)
        kern = r2_kernel_list(Ftr, Fte, BETAS)
        t_k = time.time() - t0
        tmp = os.path.join(os.environ.get('QFL_TMP', '/tmp'), f'qfl_e1_{os.getpid()}_{name}_s{seed}_{prep}')
        out, fits = EF.write_and_fit(tmp, seed, ytr, u['folds'], Ftr, Fte, BETAS, kern, cs, [], [], limit, n_jobs)
        del kern
        common = {'prep': prep, 'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()),
                  'test_pos': int(yte.sum()), 'gamma_scale': float(kernels.gamma_scale(Ftr)), 'test_frac_outside_unit': float((np.abs(Fte) > 1.0).mean()),
                  'train_rows_repeated_patient': u['n_rep'], 'fold_sig': u['fold_sig'], 'host': host, 'cpu': cpu, 'limit_sec': limit, 'kernel_sec': round(t_k, 1)}
        rows = []
        for j in range(len(out['q_C'])):
            m = T.metrics(yte, out['q_pred'][j], out['q_score'][j])
            assert abs(T.f1_of(yte, out['q_pred'][j]) - m['test_f1']) < 1e-12
            b = BETAS[int(out['q_bi'][j])]
            rows.append({**common, 'arm': 'quantum', 'C': float(out['q_C'][j]), 'bw': b, 'bw_label': repr(b), 'cv_f1': float(out['q_cv_f1'][j]),
                         'folds_stopped': int(out['q_folds_stopped'][j]), 'folds_capped': int(out['q_folds_capped'][j]), 'cv_max_iter': int(out['q_cv_max_iter'][j]),
                         'cv_max_sec': round(float(out['q_cv_max_sec'][j]), 2), 'full_stopped': int(out['q_full_stopped'][j]), 'full_capped': int(out['q_full_capped'][j]),
                         'full_n_iter': int(out['q_full_n_iter'][j]), 'full_sec': round(float(out['q_full_sec'][j]), 2), 'n_sv': int(out['q_n_sv'][j]),
                         'test_f1': m['test_f1'], 'test_auc': m['test_auc'], 'collapse': m['collapse'], 'n_pred_pos': m['n_pred_pos']})
        sdir, fdir = os.path.join(STORE, rnd, prep), os.path.join(WORK, rnd, 'fits', prep)
        for d in (sdir, fdir, os.path.join(gdir, prep)):
            os.makedirs(d, exist_ok=True)
        tag = f'.{name}_s{seed}.{os.getpid()}.tmp'
        np.savez_compressed(os.path.join(sdir, tag + '.npz'), subject=u['sub_te'].astype(np.int64), y=yte.astype(np.int8), C=out['q_C'],
                            bw=np.array([BETAS[int(i)] for i in out['q_bi']]), pred=out['q_pred'], score=out['q_score'])
        os.replace(os.path.join(sdir, tag + '.npz'), os.path.join(sdir, f'{name}_s{seed}.npz'))
        with open(os.path.join(fdir, tag), 'w') as fh:
            fh.write(fits)
        os.replace(os.path.join(fdir, tag), os.path.join(fdir, f'{name}_s{seed}.csv'))
        pd.DataFrame(rows).to_csv(os.path.join(gdir, prep, tag), index=False)
        os.replace(os.path.join(gdir, prep, tag), os.path.join(gdir, prep, f'{name}_s{seed}.csv'))        # done marker, written last
        g = pd.DataFrame(rows)
        best = g.loc[g.cv_f1.idxmax()]
        print(f'{rnd} {prep} {name} seed={seed} ntr={len(ytr)} nte={len(yte)} | {len(g)} points, best inner-CV point C={best.C:g} beta={best.bw:g} | '
              f'fold fits stopped {int(g.folds_stopped.sum())}, refits stopped {int(g.full_stopped.sum())}, fits at the cap {int(g.folds_capped.sum() + g.full_capped.sum())} | '
              f'kernels {t_k:.0f}s total {time.time() - t0:.0f}s fold_sig={u["fold_sig"]}', flush=True)


def items():
    """The 300 (encoder, q, seed) items, largest q first; a static share i % 60 is one (encoder, seed) at every q."""
    return [(m, q, s) for q in sorted(QS, reverse=True) for s in range(20) for m in MODELS]


def smoke_compare(rnd):
    """Grid points that this run shares with the wide-grid folder (C up to 10,000, beta from 1/16), unit by unit, against
    the stored grid rows named by QFL_E1_D2GRID: inner-CV F1, test F1 and test AUC per point. Points at which a stored
    fit had reached the cap, or a fit of this run was stopped, are counted apart: there the two runs are not the same fit."""
    rec = []
    for prep in PREPS:
        for f in sorted(glob.glob(os.path.join(WORK, rnd, 'grid', prep, '*_q*_s*.csv'))):
            ref = os.path.join(D2_GRID, prep, os.path.basename(f))
            if not os.path.exists(ref):
                continue
            a, b = pd.read_csv(f), pd.read_csv(ref)
            b = b[b.arm == 'quantum']
            j = a.merge(b, on=['C', 'bw'], suffixes=('', '_stored'))
            assert len(j) == len(b) == 42, (f, len(j), len(b))
            clean = (j.cv_folds_capped == 0) & (j.full_capped_stored == 0) & (j.folds_stopped == 0) & (j.full_stopped == 0)
            c = j[clean]
            order = [(float(C), float(bb)) for C, bb in W.Q_WIDE]                       # ties go to the first candidate of the stored order
            va, vb = a.set_index(['C', 'bw']).cv_f1, b.set_index(['C', 'bw']).cv_f1
            pa, pb = order[int(np.argmax([va.loc[k] for k in order]))], order[int(np.argmax([vb.loc[k] for k in order]))]
            rec.append(dict(prep=prep, unit=os.path.basename(f)[:-4], host=a.host.iloc[0], host_stored=b.host.iloc[0] if 'host' in b else '', points_shared=len(j),
                            points_with_a_capped_or_stopped_fit=int((~clean).sum()), points_compared=len(c),
                            points_differing_cv_f1=int(((c.cv_f1 - c.cv_f1_stored).abs() > 1e-12).sum()), max_abs_diff_cv_f1=float((c.cv_f1 - c.cv_f1_stored).abs().max()),
                            points_differing_test_f1=int(((c.test_f1 - c.test_f1_stored).abs() > 1e-12).sum()), max_abs_diff_test_f1=float((c.test_f1 - c.test_f1_stored).abs().max()),
                            max_abs_diff_test_auc=float((c.test_auc - c.test_auc_stored).abs().max()),
                            max_abs_diff_cv_f1_all_points=float((j.cv_f1 - j.cv_f1_stored).abs().max()),
                            same_best_point_on_the_shared_grid=bool(pa == pb)))
    R = pd.DataFrame(rec)
    R.to_csv(os.path.join(HERE, os.environ.get('QFL_E1_SMOKE_OUT', 'smoke_check.csv')), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 40)
    print(R.to_string())
    fs = sorted(glob.glob(os.path.join(WORK, rnd, 'fits', '*', '*.csv')))
    if fs:
        F = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        s = F.groupby('C').agg(fits=('sec', 'size'), stopped=('stopped', 'sum'), at_cap=('hit_cap', 'sum'), median_sec=('sec', 'median'),
                               p90_sec=('sec', lambda x: float(np.percentile(x, 90))), max_sec=('sec', 'max'), max_iter=('n_iter', 'max')).reset_index()
        s.to_csv(os.path.join(HERE, 'smoke_fit_times.csv'), index=False)
        print(s.to_string())


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['cell', 'worker', 'smoke_compare'])
    ap.add_argument('--index', type=int)
    ap.add_argument('--of', type=int)
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds')
    ap.add_argument('--preps', default=','.join(PREPS))
    ap.add_argument('--round', default='r1')
    ap.add_argument('--cs', default=','.join(repr(c) for c in C_BASE))
    ap.add_argument('--limit', type=float)
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()
    cs = [float(x) for x in a.cs.split(',')]
    print(f'run {a.kind} root={ROOT} round={a.round} C={cs} limit={a.limit} host={platform.node()} cpu={T.cpu_model()}', flush=True)
    if a.kind == 'smoke_compare':
        smoke_compare(a.round)
    else:
        assert a.limit is not None and a.limit > 0, 'a wall-clock limit per fit is required'
        if a.kind == 'cell':
            for s in data.parse_seeds(a.seeds):
                run_unit(a.model, a.q, s, a.preps.split(','), cs, a.round, a.limit, a.n_jobs)
        else:
            mine = [it for i, it in enumerate(items()) if i % a.of == a.index]
            print(f'worker {a.index} of {a.of}: {len(mine)} items', flush=True)
            for m, q, s in mine:
                run_unit(m, q, s, a.preps.split(','), cs, a.round, a.limit, a.n_jobs)
    print('run finished', flush=True)
