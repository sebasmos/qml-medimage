#!/usr/bin/env python
"""
wg2_run.py -- results/2026-11_favourable_regime_widegrid2: post hoc extension of
results/2026-11_favourable_regime_widegrid for the feature map bsp_r2.  The C grid of the tuned RBF SVM
and of the quantum kernel SVM is extended upward (stage 5: C up to 1e8, stage 6: C up to 1e10) and the
libsvm iteration cap of both is raised.  Design, rule and the reading of each outcome: RUNBOOK.md
(committed before the first production job).

  python wg2_run.py --index 0            SLURM array index (0-39): seed (20) x encoder (2); the five q
  python wg2_run.py --model rad-dino --variant bsp_r2 --q 4 --seeds 0-0 [--out DIR]

One CSV per (encoder, map, q, seed) under parts/ (per-seed aggregates only: no rows, labels, kernels,
scores or identifiers are written anywhere).  A finished unit is skipped, so a requeued task resumes.

This file is wg_run.py of the widegrid folder with these changes only: stages 5 and 6 for the arms
`q` and `rbf` (C upward, the twelve gamma values of stage 4 kept), the iteration caps of those two arms
read from WG2_CAP_Q and WG2_CAP_RBF, and the array layout.  The linear SVM, the logistic regressions and
the full-embedding RBF SVM are computed exactly as in wg_run.py (stages 0 to 4, cap 5,000,000).
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels  # noqa: E402

_spec = importlib.util.spec_from_file_location('qve_process_clone', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
assert data.MODELS['medsiglip-448'][0].endswith('medsiglip-448-embeddings-v2/20-seeds')
Q_LIST = [4, 6, 8, 11, 16]
MAPS = ['bsp_r2']
N_SEEDS = 20
LAMBDA_MAIN = 1e-2
MIN_TRAIN_CLASS, MIN_TEST_CLASS = 10, 2
K_MAX = 4                                               # widest stage of the widegrid run (all arms)
C_TOP_EXP = {5: 8, 6: 10}                               # stage -> largest exponent of C (arms q and rbf only)
K_TOP = 6
CAP_Q = int(os.environ.get('WG2_CAP_Q', 50_000_000))    # libsvm iteration cap, precomputed quantum kernel
CAP_RBF = int(os.environ.get('WG2_CAP_RBF', 50_000_000))  # libsvm iteration cap, RBF SVM on the PCA-q features
CAP_FULL = 5_000_000                                    # libsvm iteration cap, full-embedding RBF SVM (as in the widegrid run)
LIN_ITER, LR_ITER = 20000, 5000                         # as in the original run
VERBOSE = bool(os.environ.get('WG2_VERBOSE'))
warnings.filterwarnings('ignore', category=ConvergenceWarning)


# ----------------------------------------------------------------------------- nested grids
def svm_C(k):
    if k <= K_MAX:
        return [10.0 ** e for e in range(-2 - k, 3 + k)]
    return [10.0 ** e for e in range(-2 - K_MAX, C_TOP_EXP[k] + 1)]    # stages 5 and 6: upward only


def logreg_C(k):
    return [10.0 ** e for e in range(-4 - k, 3 + k)]


def gamma_list(k, s):
    """Stage k gamma candidates as (name, value used for the fit, numeric value).  Order = tie order:
    the four original values first, then outward steps of the training-row scale s."""
    out = [('scale', 'scale', s), ('0.01', 0.01, 0.01), ('0.1', 0.1, 0.1), ('1', 1.0, 1.0)]
    for j in range(1, min(k, K_MAX) + 1):    # stages 5 and 6 keep the twelve values of stage 4
        out.append((f's*4^-{j}', s * 4.0 ** -j, s * 4.0 ** -j))
        out.append((f's*4^{j}', s * 4.0 ** j, s * 4.0 ** j))
    return out


def test_scores(y_te, pred, score):
    return {'acc': float(accuracy_score(y_te, pred)),
            'bacc': float(balanced_accuracy_score(y_te, pred)),
            'f1': float(f1_score(y_te, pred, pos_label=1, zero_division=0)),
            'auc': float(roc_auc_score(y_te, score))}


def canonical(ys):
    y01 = (ys > 0).astype(int)
    return 1 - y01 if y01.mean() > 0.5 else y01


# ----------------------------------------------------------------------------- estimators
def make_est(kind, p, seed, cap=None):
    if kind == 'rbf':
        return SVC(kernel='rbf', class_weight='balanced', random_state=seed, C=p[0], gamma=p[1], max_iter=cap)
    if kind == 'lin':
        return LinearSVC(class_weight='balanced', dual=False, max_iter=LIN_ITER, random_state=seed, C=p[0])
    if kind == 'logreg':
        return LogisticRegression(class_weight='balanced', max_iter=LR_ITER, C=p[0])
    raise ValueError(kind)


def n_capped(kind, clf, cap):
    cap = {'rbf': cap, 'lin': LIN_ITER, 'logreg': LR_ITER}[kind]
    return int(np.max(clf.n_iter_) >= cap)


def _cv_one(kind, p, seed, X, y, tr, va, cap):
    clf = make_est(kind, p, seed, cap).fit(X[tr], y[tr])
    return float(accuracy_score(y[va], clf.predict(X[va]))), n_capped(kind, clf, cap)


def _final_one(kind, p, seed, X, y, X_te, y_te, cap):
    clf = make_est(kind, p, seed, cap).fit(X, y)
    return test_scores(y_te, clf.predict(X_te), clf.decision_function(X_te)), n_capped(kind, clf, cap)


def _q_svc(C, seed):
    return SVC(kernel='precomputed', C=C, class_weight='balanced', random_state=seed, max_iter=CAP_Q)


def _q_cv(K, y, tr, va, C, seed):
    clf = _q_svc(C, seed).fit(K[np.ix_(tr, tr)], y[tr])
    return float(accuracy_score(y[va], clf.predict(K[np.ix_(va, tr)]))), int(clf.n_iter_.max() >= CAP_Q)


def _q_final(K, y, K_te, y_te, C, seed):
    clf = _q_svc(C, seed).fit(K, y)
    return test_scores(y_te, clf.predict(K_te), clf.decision_function(K_te)), int(clf.n_iter_.max() >= CAP_Q)


def cv_means(res, n_cand):
    """Mean over the five folds per candidate, computed as GridSearchCV does (np.average over axis 1)."""
    arr = np.array([r[0] for r in res], dtype=np.float64).reshape(n_cand, 5)
    cap = np.array([r[1] for r in res], dtype=int).reshape(n_cand, 5).sum(axis=1)
    return np.average(arr, axis=1), cap


def first_max(vals):
    return int(np.argmax(np.asarray(vals)))    # first maximum in the given order


# ----------------------------------------------------------------------------- arms
def arm_quantum(K_tr, y_tr, K_te, y_te, seed, n_jobs):
    t = time.time()
    Cs = svm_C(K_TOP)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr))
    res = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_q_cv)(K_tr, y_tr, tr, va, C, seed) for C in Cs for tr, va in folds)
    cv, cap = cv_means(res, len(Cs))
    picks = {}
    for k in range(K_TOP + 1):
        g = svm_C(k)
        idx = [Cs.index(c) for c in g]
        picks[k] = g[first_max(cv[idx])]
    uniq = sorted(set(picks.values()))
    fin = dict(zip(uniq, Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(_q_final)(K_tr, y_tr, K_te, y_te, C, seed) for C in uniq)))
    out = {'q_cv_by_C': ';'.join(f'{c:g}={v:.6f}' for c, v in zip(Cs, cv)), 'q_cv_capped_by_C': ';'.join(str(int(x)) for x in cap)}
    for k in range(K_TOP + 1):
        g, C = svm_C(k), picks[k]
        out.update({f'k{k}_q_C': C, f'k{k}_q_cv_acc': float(cv[Cs.index(C)]), f'k{k}_q_C_lo': int(C == g[0]),
                    f'k{k}_q_C_hi': int(C == g[-1]), f'k{k}_q_pick_capped': fin[C][1]})
        for m, v in fin[C][0].items():
            out[f'k{k}_q_{m}'] = v
    out['q_sec'] = round(time.time() - t, 1)
    if VERBOSE:
        print(f'    [time] quantum: {time.time() - t:.1f}s capped by C {cap.tolist()} picks {picks}', flush=True)
    return out


def arm_classical(tag, kind, X_tr, y_tr, X_te, y_te, seed, n_jobs, s=None, k_top=K_MAX, cap=None):
    """One classical arm over the widest grid; picks per stage.  kind in rbf, lin, logreg."""
    t = time.time()
    if kind == 'rbf':
        gam = gamma_list(k_top, s)
        cands = [(C, gv, gname, gnum) for C in svm_C(k_top) for gname, gv, gnum in gam]
    else:
        cands = [(C, None, None, None) for C in (svm_C(K_MAX) if kind == 'lin' else logreg_C(K_MAX))]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr))
    with parallel_backend('loky', inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(_cv_one)(kind, c[:2], seed, X_tr, y_tr, tr, va, cap) for c in cands for tr, va in folds)
    cv, ncap = cv_means(res, len(cands))
    picks = {}
    for k in range(k_top + 1):
        Cg = svm_C(k) if kind != 'logreg' else logreg_C(k)
        if kind == 'rbf':
            names = [g[0] for g in gamma_list(k, s)]
            idx = [i for C in Cg for n in names for i, c in enumerate(cands) if c[0] == C and c[2] == n]
        else:
            idx = [i for C in Cg for i, c in enumerate(cands) if c[0] == C]
        picks[k] = idx[first_max(cv[idx])]
    uniq = sorted(set(picks.values()))
    with parallel_backend('loky', inner_max_num_threads=1):
        fin = dict(zip(uniq, Parallel(n_jobs=n_jobs)(
            delayed(_final_one)(kind, cands[i][:2], seed, X_tr, y_tr, X_te, y_te, cap) for i in uniq)))
    out = {f'{tag}_n_cv_fits_capped': int(ncap.sum()), f'{tag}_n_cv_fits': int(5 * len(cands))}
    allC = sorted(set(c[0] for c in cands))
    out[f'{tag}_cv_by_C'] = ';'.join(f'{C:g}={max(cv[i] for i, c in enumerate(cands) if c[0] == C):.6f}' for C in allC)
    out[f'{tag}_cv_capped_by_C'] = ';'.join(str(int(sum(ncap[i] for i, c in enumerate(cands) if c[0] == C))) for C in allC)
    if kind == 'rbf':
        # gamma (name) of the best CV accuracy at each C, first maximum in the gamma order
        out[f'{tag}_cv_gamma_by_C'] = ';'.join(
            f"{C:g}={max(((cv[i], -i, c[2]) for i, c in enumerate(cands) if c[0] == C))[2]}" for C in allC)
    for k in range(k_top + 1):
        i = picks[k]
        C = cands[i][0]
        Cg = svm_C(k) if kind != 'logreg' else logreg_C(k)
        out.update({f'k{k}_{tag}_C': C, f'k{k}_{tag}_cv_acc': float(cv[i]), f'k{k}_{tag}_C_lo': int(C == Cg[0]),
                    f'k{k}_{tag}_C_hi': int(C == Cg[-1]), f'k{k}_{tag}_pick_capped': fin[i][1]})
        if kind == 'rbf':
            nums = [g[2] for g in gamma_list(k, s)]
            out.update({f'k{k}_{tag}_gamma': cands[i][2], f'k{k}_{tag}_gamma_value': cands[i][3],
                        f'k{k}_{tag}_gamma_lo': int(cands[i][3] <= min(nums)), f'k{k}_{tag}_gamma_hi': int(cands[i][3] >= max(nums))})
        for m, v in fin[i][0].items():
            out[f'k{k}_{tag}_{m}'] = v
    out[f'{tag}_sec'] = round(time.time() - t, 1)
    if VERBOSE:
        print(f'    [time] {tag}: {time.time() - t:.1f}s cv fits capped {int(ncap.sum())} of {5 * len(cands)}; '
              f'picks {[(cands[picks[k]][0], cands[picks[k]][2]) for k in picks]}', flush=True)
    return out


def run_unit(model, variant_name, q, seed, n_jobs):
    variant = kernels.variant_by_name(variant_name)
    t0 = time.time()
    X, y_ins, _, _ = data.load_xy_model(model, seed)
    X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, seed)
    del X
    F_tr, F_te = data.prepare_features(q, X_tr, X_te)
    sc = StandardScaler().fit(X_tr)
    G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
    del X_tr, X_te
    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
    s_pca = kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = geometry.synthetic_labels(Kq_u, Kr_u, LAMBDA_MAIN)
    del Kr_u
    y01 = canonical(syn['huang'])
    y_tr, y_te = y01[:N], y01[N:]
    t_k = time.time() - t0
    row = {'model': MODEL_LABEL[model], 'variant': variant_name, 'q': q, 'seed': seed, 'label': 'huang',
           'n_train': N, 'n_test': n_te, 'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
           'rbf_gamma_scale': s_pca, 'full_gamma_scale': float(1.0 / (G_tr.shape[1] * G_tr.var())),
           'k_max': K_MAX, 'k_top': K_TOP, 'cap_q': CAP_Q, 'cap_rbf': CAP_RBF, 'cap_full': CAP_FULL,
           'host': os.uname().nodename}
    ok = (min(y_tr.sum(), N - y_tr.sum()) >= MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= MIN_TEST_CLASS)
    row['degenerate'] = int(not ok)
    if ok:
        row.update(arm_quantum(Kq_u[:N, :N], y_tr, Kq_u[N:, :N], y_te, seed, n_jobs))
        del Kq_u
        row.update(arm_classical('rbf', 'rbf', F_tr, y_tr, F_te, y_te, seed, n_jobs, s=s_pca, k_top=K_TOP, cap=CAP_RBF))
        row.update(arm_classical('lin', 'lin', F_tr, y_tr, F_te, y_te, seed, n_jobs))
        row.update(arm_classical('pca_logreg', 'logreg', F_tr, y_tr, F_te, y_te, seed, n_jobs))
        row.update(arm_classical('full_rbf', 'rbf', G_tr, y_tr, G_te, y_te, seed, n_jobs, s=row['full_gamma_scale'], cap=CAP_FULL))
        row.update(arm_classical('full_logreg', 'logreg', G_tr, y_tr, G_te, y_te, seed, n_jobs))
    row['sec_kernels'] = round(t_k, 1)
    row['sec_total'] = round(time.time() - t0, 1)
    if ok:
        print(f"{row['model']} {variant_name} q={q} seed={seed} N={N}/{n_te} pos={row['pos_frac_train']:.2f} test acc q/rbf at "
              f"k0 {row['k0_q_acc']:.3f}/{row['k0_rbf_acc']:.3f}, k{K_TOP} {row[f'k{K_TOP}_q_acc']:.3f}/{row[f'k{K_TOP}_rbf_acc']:.3f} "
              f"[{row['sec_kernels']:.0f}s kernels, {row['sec_total']:.0f}s total]", flush=True)
    else:
        print(f"{row['model']} {variant_name} q={q} seed={seed} DEGENERATE label", flush=True)
    return [row]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, help='0-39: seed (20) x encoder (2, order of MODEL_LIST); the five q')
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--variant', choices=kernels.VARIANT_NAMES)
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    if a.index is not None:
        a.variant = MAPS[0]
        seeds = [a.index // 2]
        a.model = MODEL_LIST[a.index % 2]
    else:
        seeds = data.parse_seeds(a.seeds)
    models = [a.model] if a.model is not None else MODEL_LIST
    qs = [a.q] if a.q is not None else Q_LIST
    os.makedirs(a.out, exist_ok=True)
    for seed in seeds:
        for q in qs:
            for model in models:
                dest = os.path.join(a.out, f'{MODEL_LABEL[model]}_{a.variant}_q{q}_s{seed}.csv')
                if os.path.exists(dest):
                    print(f'skip (done): {os.path.basename(dest)}', flush=True)
                    continue
                rows = run_unit(model, a.variant, q, seed, a.n_jobs)
                tmp = dest + f'.tmp{os.getpid()}'
                pd.DataFrame(rows).to_csv(tmp, index=False)
                os.replace(tmp, dest)
    print('task done', flush=True)


if __name__ == '__main__':
    main()
