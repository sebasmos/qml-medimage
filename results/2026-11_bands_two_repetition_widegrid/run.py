#!/usr/bin/env python
"""run.py: the 300 insurance units of the two-repetition band run refitted on wide grids, with the scaling fitted
on the training rows only (primary) and on training plus test rows (the stored path) (design and fixed rules:
RUNBOOK.md of this folder).

One unit = (preprocessing arm, encoder, q, seed). The fits of a unit are those of the wide-grid rerun of the band
cells, results/2026-11_bands_tuned_quantum_widegrid/run.py, by calling its run_item unchanged: the same rows, split,
inner folds, grids (quantum 42 points, RBF 49 points), candidate order, selection, solver cap and fixed models.
One thing is exchanged: the kernel of the quantum arm is the two-repetition kernel of
results/2026-11_bands_two_repetition/run.py (its r2_kernels) in place of the one-repetition kernel.

Because the stored function writes the rows, the model names in the per-unit files are those of the stored script
and mean the TWO-repetition map here:
  q_wide, q_rep, q_base        the inner-CV pick on the 42-point, the 30-point (stored) and the 20-point grid
  qsvm_bal                     two repetitions, C = 1, beta = 1, class-weighted (r2_C1 of the stored insurance run)
  qsvm_bal_b0.25, qsvm_unbal   two repetitions at C = 1 with beta = 1/4, and without class weights
  rbf_wide, rbf_rep, rbf_ext   the RBF picks on 49, 20 (stored, svm_rbf_cv) and 30 points
  svm_linear_bal, svm_rbf_bal, svm_linear_unbal, svm_rbf_unbal, logreg_bal   the fixed models at C = 1
analyze.py renames the quantum rows to r2_* in every tracked table.

  python run.py cell   --model rad-dino --q 4 --seeds 0,10 [--preps train_only,transductive]
  python run.py worker --index 3 --of 60       static share of the 300 (encoder, q, seed) items
  python run.py smoke_compare                  units under QFL_D2_ROOT against the stored units (aggregates only)

Outputs, outside git, under QFL_D2_ROOT (default /orcd/pool/005/sebasmos/qfl_two_rep/d2):
  work/units/<prep>/<encoder>_q<q>_s<seed>.csv, work/grid/<prep>/...     per-unit aggregate rows
  private/<prep>/<encoder>_q<q>_s<seed>.npz                              per-row test predictions (cluster only)
Resumable: a unit whose CSV exists is skipped (the CSV is written last).
"""
import argparse
import glob
import importlib.util
import os
import platform
import sys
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
ROOT = os.environ.get('QFL_D2_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d2')
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [4, 6, 8, 11, 16]
PREPS = ['train_only', 'transductive']
STORED_UNITS = '/orcd/pool/005/sebasmos/qr2_bands/units'                       # per-unit rows of the stored insurance run


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


QR2 = load_script('qr2_run', '2026-11_bands_two_repetition/run.py')             # the two-repetition kernel
W = load_script('qe6_run', '2026-11_bands_tuned_quantum_widegrid/run.py')       # the wide-grid unit, called unchanged
assert QR2.QS == QS and QR2.MODELS == MODELS and W.MODELS == MODELS and set(QS) <= set(W.QS) and W.PREPS == PREPS
assert W.C_WIDE == [0.01, 0.1, 1, 10, 100, 1000, 10000] and W.BETA_WIDE == [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]
assert W.GAMMA_WIDE == ['scale', 1e-05, 0.0001, 0.001, 0.01, 0.1, 1] and W.CAP == 20_000_000
assert (len(W.Q_REP), len(W.Q_WIDE), len(W.R_REP), len(W.R_WIDE)) == (30, 42, 20, 49)
W.WORK, W.STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')
data = W.data


class R2Kernels:
    """Stands in for the module qml_exact.kernels inside the stored run_item, which uses two of its functions:
    gamma_scale (unchanged) and quantum_kernels, which here returns the two-repetition kernels of the stored
    insurance run (K_train with unit diagonal and K_test, 8 decimals, on angles beta times the features)."""
    gamma_scale = staticmethod(W.kernels.gamma_scale)

    @staticmethod
    def quantum_kernels(Ftr, Fte, beta=1.0):
        # the stored run_item calls this inside threadpool_limits(N_THREADS); the stored insurance run calls r2_kernels
        # with one BLAS thread per state-vector thread (r2_kernels raises the limit itself for the Gram products),
        # so that state is restored here
        with threadpool_limits(limits=1):
            return QR2.r2_kernels(Ftr, Fte, beta)


W.kernels = R2Kernels


def items():
    """The 300 (encoder, q, seed) items, largest q first; a static share i % 60 is one (encoder, seed) at every q."""
    return [(m, q, s) for q in sorted(QS, reverse=True) for s in range(20) for m in MODELS]


def smoke_compare():
    """Transductive units of this run on the stored grid against the per-unit rows of the stored insurance run."""
    pair = {'q_rep': 'r2_tuned', 'q_base': 'r2_tuned_base', 'qsvm_bal': 'r2_C1', 'rbf_rep': 'svm_rbf_cv',
            'svm_linear_bal': 'svm_linear_bal', 'svm_rbf_bal': 'svm_rbf_bal'}
    fs = sorted(glob.glob(os.path.join(W.WORK, 'units', 'transductive', '*_q*_s*.csv')))
    U = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    S = pd.concat([pd.read_csv(os.path.join(STORED_UNITS, os.path.basename(f))) for f in fs], ignore_index=True)
    U = U[U.classifier.isin(pair)].copy()
    U['stored_name'] = U.classifier.map(pair)
    j = U.merge(S.rename(columns={'classifier': 'stored_name'}), on=['model', 'q', 'seed', 'stored_name'], suffixes=('', '_stored'))
    assert len(j) == len(U), 'a stored unit row is missing'
    rec = []
    for a, g in j.groupby('classifier'):
        r = {'reference': 'results/2026-11_bands_two_repetition (per-unit files)', 'prep': 'transductive', 'this_run': a, 'stored': pair[a],
             'units': int(len(g)), 'rows_differing_f1': int(((g.test_f1 - g.test_f1_stored).abs() > 1e-12).sum()),
             'max_abs_diff_f1': float((g.test_f1 - g.test_f1_stored).abs().max()), 'max_abs_diff_auc': float((g.test_auc - g.test_auc_stored).abs().max()),
             'fold_signatures_differing': int((g.fold_sig != g.fold_sig_stored).sum())}
        if a in ('q_rep', 'q_base', 'rbf_rep'):
            r['max_abs_diff_cv_f1'] = float((g.cv_f1 - g.cv_f1_stored).abs().max())
            r['picks_differing'] = int((~(np.isclose(g.C.astype(float), g.C_stored.astype(float)) & (g.bw_label.astype(str) == g.bw_label_stored.astype(str)))).sum())
        rec.append(r)
    R = pd.DataFrame(rec)
    R.to_csv(os.path.join(HERE, 'smoke_check.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 60)
    print(R.to_string())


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
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()
    print(f'run {a.kind} root={ROOT} host={platform.node()} cpu={W.T.cpu_model()} cap={W.CAP}', flush=True)
    preps = a.preps.split(',')
    if a.kind == 'smoke_compare':
        smoke_compare()
    elif a.kind == 'cell':
        for s in data.parse_seeds(a.seeds):
            W.run_item(a.model, a.q, s, preps, a.n_jobs)
    else:
        mine = [it for i, it in enumerate(items()) if i % a.of == a.index]
        print(f'worker {a.index} of {a.of}: {len(mine)} items', flush=True)
        for m, q, s in mine:
            W.run_item(m, q, s, preps, a.n_jobs)
    print('run finished', flush=True)
