#!/usr/bin/env python
"""
fs_run.py -- results/2026-11_finite_shot: finite-shot (sampling noise) arm of the fidelity kernel.
Design, arms, seeds and the fixed readings: RUNBOOK.md in this folder (committed before any run).

The exact kernels are recomputed inside the task with the code path of results/2026-11_rerun_v2
(qml_exact.data.split_and_prepare with the seeded PCA of qve/process.py; statevector kernel for
q <= 16, the matrix product state kernel of results/2026-11_scale for q > 16).  They stay in memory:
no kernel, feature, label, prediction or identifier is written anywhere.  The part files hold one
row per (seed, arm, shot count, replicate) with test metrics and kernel summaries only.

  arm S (tasks 0 to 119)   python fs_run.py --task T
      T = 60 * encoder + 10 * cell + seed
      encoder 0 rad-dino, 1 medsiglip-v2
      cell 0..5 = (q 4, beta 1), (q 8, beta 1), (q 12, beta 1), (q 16, beta 1), (q 64, beta 1),
                  (q 64, beta 1/sqrt(q/16) = 0.5)
      writes parts/S_<encoder>_q<q>_<beta tag>_s<seed>.csv and parts/K_<same>.csv
  arm C (tasks 120 to 127) python fs_run.py --task T
      T = 120 + 4 * encoder + j, q = (32, 48, 96, 128)[j]; both beta values, seeds 0 to 9, kernel
      summaries only (no SVM, no sampling); writes parts/K_<encoder>_q<q>_all.csv
  smoke                    python fs_run.py --task T --smoke     (2 replicates, shots 256 and 4096,
                           arm C seed 0 only; output in smoke/, never read by the aggregator)
A finished task is skipped (part file present), so a requeued array task resumes at once.
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, svm  # noqa: E402

# --- encoders (same registration as results/2026-11_rerun_v2/run.py; qml_exact is not edited)
data.MODELS['medsiglip-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
# --- seeded PCA from this clone's qve/process.py (as rerun_v2)
PROCESS_FILE = os.path.join(REPO, 'qve', 'process.py')
_spec = importlib.util.spec_from_file_location('qve_process_fs', PROCESS_FILE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

ENCODERS = ['rad-dino', 'medsiglip-v2']
CELLS = [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]
SEEDS = list(range(10))
SHOTS = [64, 256, 1024, 4096, 16384]
N_REP = 20
C_QS = [32, 48, 96, 128]
C_BETAS = ['1', '1/sqrt(q/16)']
EXT_SHOTS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
RNG_ROOT = 20261111
RAW_MAX_ITER = 2_000_000          # cap for the unprojected (possibly indefinite) arm only
BETA_TAG = {'1': 'b1', '1/sqrt(q/16)': 'brule'}
N_TASKS_S = len(ENCODERS) * len(CELLS) * len(SEEDS)


# ----------------------------------------------------------------------------- exact kernels
def exact_kernels(F_tr, F_te, beta, workers, need_test=True):
    """Unrounded fidelity kernels |<psi(x)|psi(y)>|^2 on angles beta * F: train Gram and test x train
    block.  q <= 16: statevector (qml_exact.kernels.statevectors_chunked + gram_abs2, the body of
    kernels.quantum_kernels before rounding).  q > 16: kernels.mps_kernel(round8=False), as
    results/2026-11_scale/run.py."""
    q = F_tr.shape[1]
    if q <= 16:
        psi_tr = kernels.statevectors_chunked(beta * F_tr)
        K_tr = kernels.gram_abs2(psi_tr, psi_tr)
        K_te = None
        if need_test:
            psi_te = kernels.statevectors_chunked(beta * F_te)
            K_te = kernels.gram_abs2(psi_te, psi_tr)
        return K_tr, K_te, 'statevector'
    K_tr = kernels.mps_kernel(beta * F_tr, beta * F_tr, workers=workers, round8=False)
    K_te = kernels.mps_kernel(beta * F_te, beta * F_tr, workers=workers, round8=False) if need_test else None
    return K_tr, K_te, 'mps'


def reported_form(K_tr_raw, K_te_raw):
    """The kernels as every reported run feeds them to the SVM: 8 dp, unit diagonal on train."""
    K_tr = np.round(K_tr_raw, 8)
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, np.round(K_te_raw, 8)


# ----------------------------------------------------------------------------- kernel summaries
def _solve_shots(logq, target, lo=1.0, hi=1e18):
    """Smallest S in [lo, hi] with z(S) = 1 - mean(exp(S * logq)) >= target (z increases with S).
    Returns (S, flag): flag 'below_1' if z(1) >= target, 'never' if z(hi) < target, else ''."""
    def z(S):
        return 1.0 - float(np.mean(np.exp(S * logq)))
    if z(lo) >= target:
        return lo, 'below_1'
    if z(hi) < target:
        return float('inf'), 'never'
    a, b = np.log10(lo), np.log10(hi)
    for _ in range(80):
        m = 0.5 * (a + b)
        if z(10.0 ** m) >= target:
            b = m
        else:
            a = m
    return float(10.0 ** b), ''


def kernel_summaries(K_tr_raw, K_te_raw):
    """Aggregate, model-free quantities of the exact kernel under the binomial shot model.
    p = off-diagonal train entries (i < j) clipped to [0, 1]; a measured entry is 0 with probability
    (1 - p)^S.  z(S) = expected share of off-diagonal entries with a nonzero count.
    b(S) = expected share of test rows whose whole measured kernel row is zero."""
    N = K_tr_raw.shape[0]
    iu = np.triu_indices(N, 1)
    p = np.clip(K_tr_raw[iu], 0.0, 1.0)
    logq = np.log1p(-np.minimum(p, 1.0 - 1e-16))
    out = {
        'offdiag_mean': float(p.mean()), 'offdiag_median': float(np.median(p)),
        'offdiag_max': float(p.max()),
        'frac_below_1e-3': float(np.mean(p < 1e-3)), 'frac_below_1e-6': float(np.mean(p < 1e-6)),
    }
    s_half, f_half = _solve_shots(logq, 0.5)
    s_01, f_01 = _solve_shots(logq, 0.01)
    out.update({'S_half': s_half, 'S_half_flag': f_half, 'S_z01': s_01, 'S_z01_flag': f_01})
    sig = float(np.sum(p * p))
    out['S_snr1'] = float(np.sum(p * (1.0 - p)) / sig) if sig > 0 else float('inf')
    for S in EXT_SHOTS:
        out[f'z_S{S}'] = 1.0 - float(np.mean(np.exp(S * logq)))
    if K_te_raw is not None:
        pt = np.clip(K_te_raw, 0.0, 1.0)
        lt = np.log1p(-np.minimum(pt, 1.0 - 1e-16)).sum(axis=1)
        out['test_mean'] = float(pt.mean())
        for S in EXT_SHOTS:
            out[f'blind_S{S}'] = float(np.mean(np.exp(S * lt)))
    return out


# ----------------------------------------------------------------------------- sampling and fits
def sample_kernels(K_tr_raw, K_te_raw, shots, rng):
    """One finite-shot estimate.  Train: one binomial draw per unordered pair (i < j), mirrored, unit
    diagonal (the diagonal is known to be 1 and is not measured).  Test: one draw per entry."""
    N = K_tr_raw.shape[0]
    iu = np.triu_indices(N, 1)
    p = np.clip(K_tr_raw[iu], 0.0, 1.0)
    Ks = np.zeros((N, N), dtype=np.float64)
    Ks[iu] = rng.binomial(shots, p) / float(shots)
    Ks = Ks + Ks.T
    np.fill_diagonal(Ks, 1.0)
    Kt = rng.binomial(shots, np.clip(K_te_raw, 0.0, 1.0)) / float(shots)
    return Ks, Kt


def psd_clip(Ks):
    """Nearest positive semidefinite matrix in Frobenius norm: negative eigenvalues set to 0."""
    w, V = np.linalg.eigh(Ks)
    n_neg = int((w < 0).sum())
    Kp = (V * np.clip(w, 0.0, None)) @ V.T
    Kp = 0.5 * (Kp + Kp.T)
    return Kp, float(w[0]), n_neg


def fit_metrics(K_tr, y_tr, K_te, y_te, max_iter=-1):
    """SVC(precomputed, C=1, class_weight='balanced') as qsvm_bal of rerun_v2; test metrics."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.svm import SVC
    clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced', max_iter=max_iter)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        clf.fit(K_tr, y_tr)
        conv = int(any(issubclass(x.category, ConvergenceWarning) for x in w))
    pred = clf.predict(K_te)
    dec = clf.decision_function(K_te)
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1,
            'test_auc': float(roc_auc_score(y_te, dec)),
            'test_precision': float(precision_score(y_te, pred, pos_label=1, zero_division=0)),
            'test_recall': float(recall_score(y_te, pred, pos_label=1, zero_division=0)),
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
            'n_sv': int(clf.n_support_.sum()),
            'train_f1': float(f1_score(y_tr, clf.predict(K_tr), pos_label=1, zero_division=0)),
            'conv_warn': conv}


def classical_rows(F_tr, y_tr, F_te, y_te, seed, n_jobs):
    """svm_rbf_cv (the tuned RBF of rerun_v2: 5-fold stratified grid search on the training split,
    scoring f1, class-weighted) and svm_rbf_bal (C = 1, gamma = scale), same features."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC

    def met(clf):
        pred = clf.predict(F_te)
        f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
        return {'test_f1': f1, 'test_auc': float(roc_auc_score(y_te, clf.decision_function(F_te))),
                'test_precision': float(precision_score(y_te, pred, pos_label=1, zero_division=0)),
                'test_recall': float(recall_score(y_te, pred, pos_label=1, zero_division=0)),
                'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
                'n_sv': int(clf.n_support_.sum()),
                'train_f1': float(f1_score(y_tr, clf.predict(F_tr), pos_label=1, zero_division=0)),
                'conv_warn': 0}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                      scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
    gs.fit(F_tr, y_tr)                      # training split only
    r_cv = met(gs.best_estimator_)
    r_cv.update({'arm': 'rbf_cv', 'hyperparams': f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']}"})
    bal = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed).fit(F_tr, y_tr)
    r_bal = met(bal)
    r_bal.update({'arm': 'rbf_bal', 'hyperparams': 'C=1;gamma=scale'})
    return [r_cv, r_bal]


def write_atomic(df, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + f'.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


# ----------------------------------------------------------------------------- arm S
def run_s(task, out_dir, n_jobs, smoke):
    e, rest = divmod(task, len(CELLS) * len(SEEDS))
    c, seed = divmod(rest, len(SEEDS))
    model, (q, bname) = ENCODERS[e], CELLS[c]
    tag = f'{model}_q{q}_{BETA_TAG[bname]}_s{seed}'
    dest_s, dest_k = os.path.join(out_dir, f'S_{tag}.csv'), os.path.join(out_dir, f'K_{tag}.csv')
    if os.path.exists(dest_s) and os.path.exists(dest_k):
        print(f'{tag}: parts present, skipping', flush=True)
        return
    shots_list = [256, 4096] if smoke else SHOTS
    n_rep = 2 if smoke else N_REP
    t0 = time.time()
    X, y, classes, _ = data.load_xy_model(model, seed)
    F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
    del X
    beta = kernels.beta_value(bname, q)
    common = {'model': model, 'q': q, 'beta_name': bname, 'beta': beta, 'seed': seed,
              'n_train': len(y_tr), 'n_test': len(y_te), 'train_pos': int(y_tr.sum()),
              'test_pos': int(y_te.sum()), 'positive_class': classes[1]}
    tk = time.time()
    K_tr_raw, K_te_raw, method = exact_kernels(F_tr, F_te, beta, n_jobs)
    t_kernel = time.time() - tk
    K_tr, K_te = reported_form(K_tr_raw, K_te_raw)
    rows = []
    blank = {'shots': 0, 'rep': 0, 'frac_zero_offdiag': np.nan, 'frac_blind_test_rows': np.nan,
             'min_eig': np.nan, 'n_neg_eig': np.nan, 'rel_err_offdiag': np.nan, 'hyperparams': ''}
    rows.append({**common, **blank, 'arm': 'q_exact', **fit_metrics(K_tr, y_tr, K_te, y_te),
                 'hyperparams': f'C=1;class_weight=balanced;kernel={method}'})
    for r in classical_rows(F_tr, y_tr, F_te, y_te, seed, n_jobs):
        rows.append({**common, **blank, **r})
    N = len(y_tr)
    iu = np.triu_indices(N, 1)
    sig = float(np.sqrt(np.sum(np.clip(K_tr_raw[iu], 0, 1) ** 2)))
    for S in shots_list:
        ts = time.time()
        for rep in range(n_rep):
            rng = np.random.default_rng([RNG_ROOT, e, c, seed, S, rep])
            Ks, Kt = sample_kernels(K_tr_raw, K_te_raw, S, rng)
            off = Ks[iu]
            desc = {'shots': S, 'rep': rep,
                    'frac_zero_offdiag': float(np.mean(off == 0.0)),
                    'frac_blind_test_rows': float(np.mean(~Kt.any(axis=1))),
                    'rel_err_offdiag': float(np.sqrt(np.sum((off - np.clip(K_tr_raw[iu], 0, 1)) ** 2)) / sig) if sig > 0 else np.nan,
                    'hyperparams': ''}
            Kp, min_eig, n_neg = psd_clip(Ks)
            desc.update({'min_eig': min_eig, 'n_neg_eig': n_neg})
            rows.append({**common, **desc, 'arm': 'q_shots_psd', **fit_metrics(Kp, y_tr, Kt, y_te)})
            rows.append({**common, **desc, 'arm': 'q_shots_raw',
                         **fit_metrics(Ks, y_tr, Kt, y_te, max_iter=RAW_MAX_ITER)})
            del Ks, Kt, Kp
        got = [x for x in rows if x['shots'] == S and x['arm'] == 'q_shots_psd']
        print(f'{tag} shots={S}: psd F1 {np.mean([x["test_f1"] for x in got]):.4f} '
              f'AUC {np.mean([x["test_auc"] for x in got]):.4f} zero-offdiag {np.mean([x["frac_zero_offdiag"] for x in got]):.3f} '
              f'[{time.time() - ts:.0f}s for {n_rep} replicates]', flush=True)
    ks = {**common, 'kernel_method': method, **kernel_summaries(K_tr_raw, K_te_raw), 't_kernel_s': round(t_kernel, 1)}
    ex = rows[0]
    print(f'{tag}: exact F1 {ex["test_f1"]:.4f} AUC {ex["test_auc"]:.4f} | rbf_cv F1 {rows[1]["test_f1"]:.4f} | '
          f'S_half {ks["S_half"]:.4g} | kernel {t_kernel:.0f}s total {time.time() - t0:.0f}s', flush=True)
    write_atomic(pd.DataFrame([ks]), dest_k)
    write_atomic(pd.DataFrame(rows), dest_s)
    print(f'wrote {os.path.basename(dest_s)} ({len(rows)} rows)', flush=True)


# ----------------------------------------------------------------------------- arm C
def run_c(task, out_dir, n_jobs, smoke):
    e, j = divmod(task - N_TASKS_S, len(C_QS))
    model, q = ENCODERS[e], C_QS[j]
    dest = os.path.join(out_dir, f'K_{model}_q{q}_all.csv')
    if os.path.exists(dest):
        print(f'{model} q{q}: part present, skipping', flush=True)
        return
    rows = []
    for seed in ([0] if smoke else SEEDS):
        X, y, classes, _ = data.load_xy_model(model, seed)
        F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
        del X
        for bname in C_BETAS:
            tk = time.time()
            beta = kernels.beta_value(bname, q)
            K_tr_raw, K_te_raw, method = exact_kernels(F_tr, F_te, beta, n_jobs)
            ks = kernel_summaries(K_tr_raw, K_te_raw)
            rows.append({'model': model, 'q': q, 'beta_name': bname, 'beta': beta, 'seed': seed,
                         'n_train': len(y_tr), 'n_test': len(y_te), 'train_pos': int(y_tr.sum()),
                         'test_pos': int(y_te.sum()), 'positive_class': classes[1],
                         'kernel_method': method, **ks, 't_kernel_s': round(time.time() - tk, 1)})
            print(f'{model} q={q} beta={bname} seed={seed}: S_half {ks["S_half"]:.4g} frac<1e-3 {ks["frac_below_1e-3"]:.3f} '
                  f'[{time.time() - tk:.0f}s]', flush=True)
            del K_tr_raw, K_te_raw
    write_atomic(pd.DataFrame(rows), dest)
    print(f'wrote {os.path.basename(dest)} ({len(rows)} rows)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    out = os.path.join(HERE, 'smoke' if a.smoke else 'parts')
    print(f'task={a.task} smoke={a.smoke} n_jobs={a.n_jobs} numpy={np.__version__} pid={os.getpid()}', flush=True)
    if a.task < N_TASKS_S:
        run_s(a.task, out, a.n_jobs, a.smoke)
    elif a.task < N_TASKS_S + len(ENCODERS) * len(C_QS):
        run_c(a.task, out, a.n_jobs, a.smoke)
    else:
        sys.exit(f'no task {a.task}')
