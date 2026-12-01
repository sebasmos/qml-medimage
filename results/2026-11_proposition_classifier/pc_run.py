#!/usr/bin/env python
"""
pc_run.py -- results/2026-11_proposition_classifier: does the Gaussian form of Proposition 1 give the same
classifier as the quantum kernel?  Design and readings: RUNBOOK.md in this folder (committed before any run).

One unit = (encoder, q, seed).  Split, preprocessing, kernel code, folds, C grid and the selection of C are
those of results/2026-11_scale_v3/run.py (imported unchanged), primary arm (every step fitted on the training
rows).  For each bandwidth arm of the unit three kernels are built on the same angles a = beta * u:
  Q   the fidelity kernel of the one-repetition circuit (qml_exact.kernels.mps_kernel, as scale_v3)
  G   the Gaussian form of Proposition 1, exp(-(5/4 D_1^2 + 3/4 sum_{d>=2} D_d^2)), D = a' - a
  I   the isotropic Gaussian exp(-3/4 |D|^2) (an RBF kernel with coefficient 3/4 beta^2)
and the same SVM (balanced class weights) is fitted on each, at C = 1 and at C chosen by inner CV.  The tuned
RBF SVM of the scale section and the RBF SVM with the default coefficient at C = 1 are the references.

Output: one CSV per unit, one row per bandwidth arm: test metrics per classifier, the number of test rows on
which two classifiers predict different labels, correlations of decision values, entry-level summaries.
No kernel, feature, label, score, prediction or identifier of a row is written or printed.

  python pc_run.py --index I [--seeds 0-9] --workers 8 --out parts     I = 11 * encoder + q_index, 0 to 32
  python pc_run.py --model rad-dino --q 256 --seeds 0 --workers 8 --out smoke
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, svm  # noqa: E402

_spec = importlib.util.spec_from_file_location('scale_v3_run_stored', os.path.join(REPO, 'results', '2026-11_scale_v3', 'run.py'))
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

PREP = 'train_only'
MODEL_LIST, Q_LIST = sc.MODEL_LIST, sc.Q_LIST
RULE = '1/sqrt(q/16)'
BETA1_MAX_Q = 48                  # the beta = 1 arm (angles not small) is run up to 48 qubits only
W_FIRST, W_BULK = 1.25, 0.75      # weights of Proposition 1 (first qubit, the others)
KERNELS = ['Q', 'G', 'I']
PAIRS = [('Q', 'G'), ('Q', 'I'), ('G', 'I')]


def exponents(Fa, Fb, beta):
    """Exponents of the two Gaussian forms for rows of Fa against rows of Fb (None: Fa against itself, zero
    diagonal): (5/4 D_1^2 + 3/4 sum_{d>=2} D_d^2, 3/4 |D|^2) with D = beta (b - a)."""
    D2 = euclidean_distances(Fa, squared=True) if Fb is None else euclidean_distances(Fa, Fb, squared=True)
    B = Fa if Fb is None else Fb
    d1 = (Fa[:, 0][:, None] - B[:, 0][None, :]) ** 2
    iso = W_BULK * beta * beta * D2
    return iso + (W_FIRST - W_BULK) * beta * beta * d1, iso


def reported_form(K_tr, K_te):
    """The form in which every reported kernel is fed to the SVM: 8 decimals, unit diagonal on train."""
    K_tr = np.round(K_tr, 8)
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, np.round(K_te, 8)


def fit(Ktr, ytr, Kte, yte, C):
    clf = SVC(kernel='precomputed', C=C, class_weight='balanced')
    clf.fit(Ktr, ytr)
    pred = clf.predict(Kte)
    dec = clf.decision_function(Kte)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return pred, dec, {'test_f1': f1, 'test_auc': float(roc_auc_score(yte, dec)), 'n_pred_pos': int(pred.sum()),
                       'collapse': int(pred.sum() == 0 or f1 == 0.0), 'n_sv': int(clf.n_support_.sum())}


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0.0 or b.std() == 0.0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def references(F_tr, y_tr, F_te, y_te, seed, workers):
    """Tuned RBF SVM of the scale section (run.py::classical_block, the band-table definition) and the RBF SVM
    with the default coefficient at C = 1 (the rbf_bal arm of run.py)."""
    n = F_tr.shape[1]
    gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID, scoring='f1',
                      cv=StratifiedKFold(n_splits=sc.N_FOLDS, shuffle=True, random_state=seed), n_jobs=workers, refit=True)
    gs.fit(F_tr, y_tr)
    best = gs.best_estimator_
    pred, dec = best.predict(F_te), best.decision_function(F_te)
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    out = {'rbfcv_test_f1': f1, 'rbfcv_test_auc': float(roc_auc_score(y_te, dec)), 'rbfcv_n_pred_pos': int(pred.sum()),
           'rbfcv_C': float(gs.best_params_['C']), 'rbfcv_gamma': str(gs.best_params_['gamma'])}
    gamma = 1.0 / (n * F_tr.var())
    p2, d2, m2 = fit(rbf_kernel(F_tr, gamma=gamma), y_tr, rbf_kernel(F_te, F_tr, gamma=gamma), y_te, 1.0)
    out.update({'rbfbal_test_f1': m2['test_f1'], 'rbfbal_test_auc': m2['test_auc'], 'rbfbal_n_pred_pos': m2['n_pred_pos'],
                'gamma_scale': float(gamma)})
    return out, (pred, dec), (p2, d2)


def run_unit(model, q, seed, workers):
    t0 = time.time()
    X, y, classes, _ = data.load_xy_model(model, seed)
    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    del X
    F_tr, F_te = sc.prepare(q, X_tr, X_te, PREP)
    del X_tr, X_te
    N, n = F_tr.shape
    nt = len(y_te)
    folds = list(StratifiedKFold(n_splits=sc.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(N), y_tr))
    ref, (p_cv, d_cv), (p_bal, d_bal) = references(F_tr, y_tr, F_te, y_te, seed, workers)
    t_ref = time.time() - t0
    iu = np.triu_indices(N, 1)
    rows = []
    for bname in [RULE] + (['1'] if n <= BETA1_MAX_Q else []):
        tb = time.time()
        beta = kernels.beta_value(bname, n)
        Kq_raw = kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)
        Kq_tr = np.round(Kq_raw, 8)
        np.fill_diagonal(Kq_tr, 1.0)
        Kq_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=True)
        t_k = time.time() - tb
        Ew_tr, Ei_tr = exponents(F_tr, None, beta)
        Ew_te, Ei_te = exponents(F_te, F_tr, beta)
        kern = {'Q': (Kq_tr, Kq_te), 'G': reported_form(np.exp(-Ew_tr), np.exp(-Ew_te)),
                'I': reported_form(np.exp(-Ei_tr), np.exp(-Ei_te))}
        row = {'model': model, 'q_label': str(q), 'q': n, 'seed': seed, 'beta_name': bname, 'beta': beta, 'N_train': N,
               'N_test': nt, 'n_pos_test': int(y_te.sum()), 'eta_train': float(beta * np.abs(F_tr).max()),
               'eta_test': float(beta * np.abs(F_te).max()), 'test_frac_outside_unit': float((np.abs(F_te) > 1.0).mean())}
        # entry level: training pairs i < j, unrounded kernel
        kq, ew, ei = Kq_raw[iu], Ew_tr[iu], Ei_tr[iu]
        ok = (kq > 1e-250) & (ew > 0)
        R = np.abs(-np.log(kq[ok]) - ew[ok])
        n2 = ei[ok] / W_BULK
        row.update({'n_pairs': int(len(kq)), 'share_pairs_used': float(ok.mean()), 'offdiag_median': float(np.median(kq)),
                    'frac_below_1e-3': float((kq < 1e-3).mean()),
                    'mean_rel_err_exponent': float((R / ew[ok]).mean()), 'max_rel_err_exponent': float((R / ew[ok]).max()),
                    'max_ratio_eta_D2': float((R / (row['eta_train'] * n2)).max()),
                    'mean_abs_dK_G': float(np.abs(kq - np.exp(-ew)).mean()), 'max_abs_dK_G': float(np.abs(kq - np.exp(-ew)).max()),
                    'mean_abs_dK_I': float(np.abs(kq - np.exp(-ei)).mean()), 'max_abs_dK_I': float(np.abs(kq - np.exp(-ei)).max()),
                    'mean_abs_dK_G_test': float(np.abs(Kq_te - kern['G'][1]).mean()),
                    'max_abs_dK_G_test': float(np.abs(Kq_te - kern['G'][1]).max())})
        del Kq_raw, kq, ew, ei, R, n2, ok
        res = {}
        for name in KERNELS:
            Ktr, Kte = kern[name]
            p1, d1, m1 = fit(Ktr, y_tr, Kte, y_te, 1.0)
            sw = sc.c_sweep(Ktr, y_tr, Kte, y_te, folds, workers)
            C, best = sc.pick(sw)
            pc, dc, mc = fit(Ktr, y_tr, Kte, y_te, C)
            res[name] = {'c1': (p1, d1), 'cv': (pc, dc)}
            row.update({f'{name}_c1_{key}': val for key, val in m1.items()})
            # C by inner CV: the test metrics of the stored sweep (what scale_v3 reports); the refit gives the
            # predictions, and its agreement with the sweep is recorded
            row.update({f'{name}_cv_test_f1': best['test_f1'], f'{name}_cv_test_auc': best['test_auc'],
                        f'{name}_cv_n_pred_pos': best['n_pred_pos'], f'{name}_cv_collapse': best['collapse'],
                        f'{name}_cv_C': C, f'{name}_cv_cvf1': best['cv_f1'],
                        f'{name}_cv_refit_equal': int(abs(mc['test_f1'] - best['test_f1']) < 1e-12 and mc['n_pred_pos'] == best['n_pred_pos'])})
        for s in ['c1', 'cv']:
            for a, b in PAIRS:
                row[f'ndiff_{s}_{a}{b}'] = int((res[a][s][0] != res[b][s][0]).sum())
                row[f'corr_{s}_{a}{b}'] = corr(res[a][s][1], res[b][s][1])
            for name in KERNELS:
                row[f'ndiff_{s}_{name}_rbfcv'] = int((res[name][s][0] != p_cv).sum())
                row[f'corr_{s}_{name}_rbfcv'] = corr(res[name][s][1], d_cv)
                row[f'ndiff_{s}_{name}_rbfbal'] = int((res[name][s][0] != p_bal).sum())
                row[f'corr_{s}_{name}_rbfbal'] = corr(res[name][s][1], d_bal)
        row['ndiff_rbfcv_rbfbal'] = int((p_cv != p_bal).sum())
        row.update(ref)
        row['t_kernel_s'] = round(t_k, 1)
        row['t_arm_s'] = round(time.time() - tb, 1)
        rows.append(row)
        print(f'{model} q={q}({n}) seed={seed} beta={bname}={beta:.4f} eta_train={row["eta_train"]:.3f} '
              f'rel.err exponent mean {row["mean_rel_err_exponent"]:.4g} max {row["max_rel_err_exponent"]:.4g} | '
              f'F1 cv Q {row["Q_cv_test_f1"]:.4f} G {row["G_cv_test_f1"]:.4f} I {row["I_cv_test_f1"]:.4f} rbfcv {ref["rbfcv_test_f1"]:.4f} | '
              f'different labels of {nt} at C=1: Q/G {row["ndiff_c1_QG"]} Q/I {row["ndiff_c1_QI"]} Q/rbfcv {row["ndiff_c1_Q_rbfcv"]} '
              f'Q/rbfbal {row["ndiff_c1_Q_rbfbal"]} [kernel {t_k:.0f}s, arm {time.time() - tb:.0f}s]', flush=True)
    print(f'  unit done in {time.time() - t0:.0f}s (references {t_ref:.0f}s) classes={classes}', flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, help='0-32 -> (encoder, q): index = 11 * encoder + q_index')
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', help="int or 'full'")
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.index is not None:
        if not 0 <= a.index < len(MODEL_LIST) * len(Q_LIST):
            sys.exit(f'no index {a.index}')
        a.model, a.q = MODEL_LIST[a.index // len(Q_LIST)], Q_LIST[a.index % len(Q_LIST)]
    if a.model is None or a.q is None:
        sys.exit('need --index, or --model and --q')
    q = a.q if a.q == 'full' else int(a.q)
    os.makedirs(a.out, exist_ok=True)
    print(f'model={a.model} q={q} seeds={a.seeds} workers={a.workers} numpy={np.__version__} pid={os.getpid()}', flush=True)
    for seed in data.parse_seeds(a.seeds):
        dest = os.path.join(a.out, f'P_{a.model}_q{q}_s{seed}.csv')
        if os.path.exists(dest):
            print(f'{os.path.basename(dest)} present, skipping', flush=True)
            continue
        rows = run_unit(a.model, q, seed, a.workers)
        tmp = dest + f'.tmp{os.getpid()}'
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, dest)
        print(f'wrote {os.path.basename(dest)} ({len(rows)} rows)', flush=True)
