#!/usr/bin/env python3
"""Issues #55, #56 and #57 run with the design written in each issue (see RUNBOOK.md in this folder).

    python run.py --task T --work DIR      T in 0..59: issue = (55, 56, 57)[T // 20], encoder = T % 20 // 10, seed = T % 10
    python run.py --smoke T --work DIR     T in 0..3: encoder = T // 2, seed = T % 2, q = 4 only, all three issues,
                                           parts under DIR/smoke/parts; T = 0 also runs the self-checks

One unit = (issue, encoder, seed, q). A unit writes one JSON file of aggregate numbers (metrics per method, learned
weights or bandwidths, kernel geometry); a unit whose file exists is skipped, so a task can be restarted.
Nothing per row is written or printed: no embeddings, kernels, labels, scores or predictions.

Controls of the issues (qml_exact, not edited): split and preprocessing qml_exact.data.split_and_prepare, kernels
qml_exact.kernels.quantum_kernels / rbf_kernels / linear_kernels (raw, no normalisation), classifier
SVC(kernel='precomputed', C=1, class_weight='balanced'), metrics qml_exact.svm.metrics_decision, geometry
qml_exact.geometry (trace-normalised kernels, lambda = 0.01 N).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLONE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CLONE)

from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.metrics.pairwise import rbf_kernel  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from qml_exact import data as qd, geometry as qg, kernels as qk, svm as qs  # noqa: E402

MODELS = ['medsiglip-448', 'rad-dino']                  # 'medsiglip-448' = the clean v2 folder (qml_exact.data.MODELS)
LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
ISSUES = [55, 56, 57]
QS = [4, 8, 11, 16]
LAM_REL = 1e-2                                          # headline value of every geometry folder
NCPU = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))

# ---- fixed choices of the runbook
STEP = 10                                               # simplex grid step 0.1 (#55)
FLAT = 0.005                                            # CV-F1 band used to report how flat the weight surface is (#55)
PROJECTIONS = ['pca', 'pls', 'lda', 'pls_perm']         # #56 (pls_perm = PLS fitted on permuted training labels)
PERM_BASE = 91000                                       # permutation seed base of the null arm (as L56b)
BGRID = [0.0, 0.25, 0.5, 1.0, 2.0]                      # candidate per-feature bandwidths (#57)
BGLOBAL = [0.25, 0.5, 1.0, 2.0]                         # global bandwidth candidates (#57)
B_START = 0.5                                           # start of the coordinate search, quantum kernel (issue #57)
S_START = 1.0                                           # start of the coordinate search, RBF control (gamma = scale)
N_SWEEPS = 2
TOL = {'cv': 1e-3, 'kta': 1e-4}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------- shared helpers
def load(model, seed):
    X, y, classes, fname = qd.load_xy_model(model, seed)
    assert classes == ['Medicaid_Medicare', 'Private'], classes
    return X, np.asarray(y)


def cv_folds(y, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(y)), y)]


def cv_f1(K, y, folds):
    """Mean minority-class F1 over the folds, balanced SVC, C = 1, on sub-blocks of the training Gram."""
    return qs.cv_f1_precomputed(K, y, folds, [1.0])[1.0]


def kta(K, y_pm):
    """Centred kernel-target alignment; same formula as qml_exact.geometry.kta_and_label_variance."""
    yc = y_pm - y_pm.mean()
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    Kc = 0.5 * (Kc + Kc.T)
    return float(yc @ Kc @ yc) / (np.linalg.norm(Kc) * float(yc @ yc))


def fit_bal(K_tr, y_tr, K_te, y_te, seed):
    """The classifier of the issues: SVC(precomputed, C=1, balanced) as qml_exact.svm.fit_balanced_precomputed,
    plus the training F1 (for the optimism column)."""
    svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed)
    svc.fit(K_tr, y_tr)
    m = qs.metrics_decision(y_te, svc.predict(K_te), svc.decision_function(K_te))
    return {'f1': m['test_f1'], 'acc': m['test_accuracy'], 'auc': m['auc_decision'],
            'precision': m['test_precision'], 'recall': m['test_recall'],
            'n_pred_pos': m['n_pred_pos'], 'collapse': m['collapse'], 'n_sv': int(svc.n_support_.sum()),
            'train_f1': float(f1_score(y_tr, svc.predict(K_tr), pos_label=1, zero_division=0))}


def bars(F_tr, y_tr, F_te, y_te, q, seed):
    """The bar of the issues, by the stored code: balanced linear SVM (C=1) and CV-tuned balanced RBF."""
    out = {}
    for r in qs.classical_baselines_for_q(F_tr, y_tr, F_te, y_te, q, seed, n_jobs=max(1, min(NCPU, 8))):
        if r['method'] in ('svm_linear_bal', 'svm_rbf_cv'):
            out[r['method']] = {'f1': r['test_f1'], 'acc': r['test_accuracy'], 'auc': r['test_auc'],
                                'precision': r['test_precision'], 'recall': r['test_recall'],
                                'n_pred_pos': r['n_pred_pos'],
                                'collapse': int(r['n_pred_pos'] == 0 or r['test_f1'] == 0.0),
                                'hyperparams': r['hyperparams']}
    return out


def eig(K):
    return qg.eigh_trace_normalised(K)


def gdiff(eA, eB, N):
    """g(K_A -> K_B), trace-normalised kernels, lambda = LAM_REL * N."""
    return qg.geometric_difference(eA[0], eA[1], eB[0], eB[1], LAM_REL * N)


def s_K(e, y_pm, N):
    return qg.model_complexity(e[0], e[1], y_pm, LAM_REL * N)[0]


def row(base, method, res, **extra):
    r = dict(base)
    r['method'] = method
    r.update(res)
    r.update(extra)
    return r


def write_part(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- issue 55
def simplex_grid(step=STEP):
    return [(a, b, step - a - b) for a in range(step + 1) for b in range(step + 1 - a)]


def pick(points, cvs, centre):
    """Largest mean CV-F1; exact ties go to the point nearest `centre`, then the smaller quantum weight,
    then the larger RBF weight."""
    best = max(cvs)
    tied = [p for p, v in zip(points, cvs) if v >= best - 1e-12]
    key = lambda p: (round(sum((pi / STEP - ci) ** 2 for pi, ci in zip(p, centre)), 12), p[0], -p[1])  # noqa: E731
    return min(tied, key=key), best, len(tied)


def unit55(model, seed, q, X, y):
    F_tr, F_te, y_tr, y_te = qd.split_and_prepare(X, y, q, seed)
    N = len(y_tr)
    y_pm = 2.0 * y_tr - 1.0
    base = {'issue': 55, 'model': LABEL[model], 'seed': seed, 'q': q, 'n_train': N, 'n_test': len(y_te)}
    gamma = qk.gamma_scale(F_tr)
    KR = qk.rbf_kernels(F_tr, F_te, gamma)
    KL = qk.linear_kernels(F_tr, F_te)
    folds = cv_folds(y_tr, seed)
    grid = simplex_grid()
    rows, weights = [], []
    bar = bars(F_tr, y_tr, F_te, y_te, q, seed)
    res_r = fit_bal(KR[0], y_tr, KR[1], y_te, seed)
    res_l = fit_bal(KL[0], y_tr, KL[1], y_te, seed)
    eR, eL = eig(KR[0]), eig(KL[0])
    sR, sL = s_K(eR, y_pm, N), s_K(eL, y_pm, N)
    tR, tL = float(np.trace(KR[0])), float(np.trace(KL[0]))
    for beta in (1.0, 0.25):
        t0 = time.time()
        KQ = qk.quantum_kernels(F_tr, F_te, beta=beta)
        tQ = float(np.trace(KQ[0]))

        def comb(p, blk):
            a, b, c = (v / STEP for v in p)
            return a * KQ[blk] + b * KR[blk] + c * KL[blk]

        with ThreadPoolExecutor(max_workers=max(1, NCPU)) as ex:
            cvs = list(ex.map(lambda p: cv_f1(comb(p, 0), y_tr, folds), grid))
        p3, cv3, n_tied3 = pick(grid, cvs, (1 / 3, 1 / 3, 1 / 3))
        edge = [(p, v) for p, v in zip(grid, cvs) if p[0] == 0]
        p2, cv2, n_tied2 = pick([p for p, _ in edge], [v for _, v in edge], (0.0, 0.5, 0.5))
        within = [p for p, v in zip(grid, cvs) if v >= cv3 - FLAT]
        cvd = dict(zip(grid, cvs))
        K3, K2 = (comb(p3, 0), comb(p3, 1)), (comb(p2, 0), comb(p2, 1))
        res_q = fit_bal(KQ[0], y_tr, KQ[1], y_te, seed)
        res_3 = fit_bal(K3[0], y_tr, K3[1], y_te, seed)
        res_2 = fit_bal(K2[0], y_tr, K2[1], y_te, seed)
        eQ, e3, e2 = eig(KQ[0]), eig(K3[0]), eig(K2[0])
        conc = qg.concentration(KQ[0])
        geo = {'g_rbf_to_q': gdiff(eR, eQ, N), 'g_lin_to_q': gdiff(eL, eQ, N), 'g_rbf_to_mkl3': gdiff(eR, e3, N),
               's_q': s_K(eQ, y_pm, N), 's_rbf': sR, 's_lin': sL, 's_mkl3': s_K(e3, y_pm, N), 's_mkl2': s_K(e2, y_pm, N),
               'q_offdiag_mean': conc['offdiag_mean'], 'q_eff_rank': conc['eff_rank']}
        b = dict(base, beta=beta)
        rows += [row(b, 'q', res_q), row(b, 'rbf', res_r), row(b, 'lin', res_l), row(b, 'mkl3', res_3),
                 row(b, 'mkl2', res_2), row(b, 'svm_linear_bal', bar['svm_linear_bal']),
                 row(b, 'svm_rbf_cv', bar['svm_rbf_cv'])]
        a, bb, c = (v / STEP for v in p3)
        tot = a * tQ + bb * tR + c * tL
        weights.append(dict(b, a=a, b=bb, c=c, share_q=a * tQ / tot, share_rbf=bb * tR / tot, share_lin=c * tL / tot,
                            b2=p2[1] / STEP, c2=p2[2] / STEP, cv_best3=cv3, cv_best2=cv2,
                            cv_q=cvd[(STEP, 0, 0)], cv_rbf=cvd[(0, STEP, 0)], cv_lin=cvd[(0, 0, STEP)],
                            n_tied3=n_tied3, n_tied2=n_tied2, n_within=len(within),
                            a_min_within=min(p[0] for p in within) / STEP, a_max_within=max(p[0] for p in within) / STEP,
                            gamma=gamma, trace_lin=tL, **geo))
        log('i55 %s s%d q%d beta %.2f: weights %s cv3 %.4f cv2 %.4f, %.0f s' % (model, seed, q, beta, p3, cv3, cv2, time.time() - t0))
    return {'rows': rows, 'weights': weights}


# ----------------------------------------------------------------------------- issue 56
def fit_projection(kind, q, X_fit, y_proj):
    """Fit q directions on the fit rows only. Returns a function rows -> projected rows (before MinMax)."""
    std = StandardScaler().fit(X_fit)
    Z = std.transform(X_fit)
    if kind == 'pca':
        pca = PCA(n_components=q, svd_solver='full', random_state=0).fit(Z)
        return lambda X: pca.transform(std.transform(X)), len(X_fit)
    Z = Z.astype(np.float64)
    if kind in ('pls', 'pls_perm'):
        pls = PLSRegression(n_components=q, scale=False).fit(Z, y_proj.astype(np.float64))
        return lambda X: pls.transform(std.transform(X).astype(np.float64)), len(X_fit)
    if kind == 'lda':
        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(Z, y_proj)
        w = lda.coef_[0] / np.linalg.norm(lda.coef_[0])
        mu = Z.mean(axis=0)
        resid = (Z - mu) - np.outer((Z - mu) @ w, w)
        pca = PCA(n_components=q - 1, svd_solver='full', random_state=0).fit(resid)

        def tf(X):
            Zx = std.transform(X).astype(np.float64) - mu
            l = Zx @ w
            return np.column_stack([l, pca.transform(Zx - np.outer(l, w))])
        return tf, len(X_fit)
    raise ValueError(kind)


def project(kind, q, X_fit, y_proj, X_other):
    """StandardScaler and the q directions fitted on the fit rows (and their labels for pls, lda), then
    MinMax[-1, 1] fitted on fit + other rows (features only), as qve.process.data_prepare_cv(fix_leakage=False)."""
    tf, n_fit = fit_projection(kind, q, X_fit, y_proj)
    P_fit, P_other = tf(X_fit), tf(X_other)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(P_fit, P_other, axis=0))
    return (np.asarray(mm.transform(P_fit), dtype=np.float64), np.asarray(mm.transform(P_other), dtype=np.float64),
            P_fit, n_fit)


def rbf_cv_nested(kind, q, X_tr, y_tr, y_proj, F_tr, F_te, y_te, seed):
    """CV-tuned balanced RBF on the projected features with the projection refitted inside every inner fold
    (grid and folds of qml_exact.svm.classical_baselines_for_q; first best in the GridSearchCV order)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    feats = []
    for tr, va in skf.split(X_tr, y_tr):
        f_tr, f_va, _, _ = project(kind, q, X_tr[tr], y_proj[tr], X_tr[va])
        feats.append((f_tr, y_tr[tr], f_va, y_tr[va]))
    combos = [(C, g) for C in qs.RBF_GRID['C'] for g in qs.RBF_GRID['gamma']]

    def one(job):
        (C, g), (f_tr, yt, f_va, yv) = job
        svc = SVC(kernel='rbf', C=C, gamma=g, class_weight='balanced', random_state=seed).fit(f_tr, yt)
        return f1_score(yv, svc.predict(f_va), pos_label=1, zero_division=0)

    jobs = [(cg, f) for cg in combos for f in feats]
    with ThreadPoolExecutor(max_workers=max(1, NCPU)) as ex:
        sc = np.array(list(ex.map(one, jobs))).reshape(len(combos), len(feats)).mean(axis=1)
    j = int(np.argmax(sc))
    C, g = combos[j]
    best = SVC(kernel='rbf', C=C, gamma=g, class_weight='balanced', random_state=seed).fit(F_tr, y_tr)
    m = qs.metrics_classical(y_te, best.predict(F_te), best.decision_function(F_te))
    return {'f1': m['test_f1'], 'acc': m['test_accuracy'], 'auc': m['test_auc'], 'precision': m['test_precision'],
            'recall': m['test_recall'], 'n_pred_pos': m['n_pred_pos'],
            'collapse': int(m['n_pred_pos'] == 0 or m['test_f1'] == 0.0),
            'train_f1': float(f1_score(y_tr, best.predict(F_tr), pos_label=1, zero_division=0)),
            'hyperparams': 'C=%s;gamma=%s;cv_f1=%.4f' % (C, g, sc[j])}


def unit56(model, seed, q, X, y):
    X_tr, y_tr, X_val, y_val, X_te, y_te = qd.split_like_qsvm(X, y, seed)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    N = len(y_tr)
    y_pm = 2.0 * y_tr - 1.0
    y_perm = np.random.RandomState(PERM_BASE + seed).permutation(y_tr)
    F_ctl = qd.split_and_prepare(X, y, q, seed)          # the control of the issues (PCA arm)
    assert np.array_equal(F_ctl[2], y_tr) and np.array_equal(F_ctl[3], y_te)
    rows, leak = [], []
    for kind in PROJECTIONS:
        t0 = time.time()
        y_proj = y_perm if kind == 'pls_perm' else y_tr
        F_tr, F_te, P_tr, n_fit = project(kind, q, X_tr, y_proj, X_te)
        # leakage check: same fit with the other block replaced by the validation rows; training projections must not move
        _, _, P_tr_b, n_fit_b = project(kind, q, X_tr, y_proj, X_val)
        lk = {'issue': 56, 'model': LABEL[model], 'seed': seed, 'q': q, 'projection': kind, 'n_fit_rows': n_fit,
              'n_train': N, 'n_test': len(y_te), 'fit_rows_equal_train': int(n_fit == N and n_fit_b == N),
              'train_projection_maxdiff_other_block': float(np.abs(P_tr - P_tr_b).max())}
        if kind == 'pca':
            lk['pca_vs_split_and_prepare_maxdiff'] = float(max(np.abs(F_tr - F_ctl[0]).max(), np.abs(F_te - F_ctl[1]).max()))
            F_tr, F_te = F_ctl[0], F_ctl[1]              # the PCA arm is the control itself
        base = {'issue': 56, 'model': LABEL[model], 'seed': seed, 'q': q, 'projection': kind, 'n_train': N, 'n_test': len(y_te)}
        KQ = qk.quantum_kernels(F_tr, F_te, beta=1.0)
        gamma = qk.gamma_scale(F_tr)
        KR = qk.rbf_kernels(F_tr, F_te, gamma)
        KL = qk.linear_kernels(F_tr, F_te)
        eQ, eR, eL = eig(KQ[0]), eig(KR[0]), eig(KL[0])
        conc = qg.concentration(KQ[0])
        geo = {'g_rbf_to_q': gdiff(eR, eQ, N), 'g_lin_to_q': gdiff(eL, eQ, N), 'g_q_to_rbf': gdiff(eQ, eR, N),
               's_q': s_K(eQ, y_pm, N), 's_rbf': s_K(eR, y_pm, N), 's_lin': s_K(eL, y_pm, N),
               'kta_q': kta(KQ[0], y_pm), 'kta_rbf': kta(KR[0], y_pm), 'kta_lin': kta(KL[0], y_pm),
               'q_offdiag_mean': conc['offdiag_mean'], 'q_eff_rank': conc['eff_rank'], 'gamma': gamma}
        rows.append(row(base, 'q', fit_bal(KQ[0], y_tr, KQ[1], y_te, seed), **geo))
        rows.append(row(base, 'rbf', fit_bal(KR[0], y_tr, KR[1], y_te, seed)))
        rows.append(row(base, 'lin', fit_bal(KL[0], y_tr, KL[1], y_te, seed)))
        del KQ, KR, KL, eQ, eR, eL
        rows.append(row(base, 'rbf_cvn', rbf_cv_nested(kind, q, X_tr, y_tr, y_proj, F_tr, F_te, y_te, seed)))
        if kind == 'pca':
            bar = bars(F_tr, y_tr, F_te, y_te, q, seed)
            rows += [row(base, 'svm_linear_bal', bar['svm_linear_bal']), row(base, 'svm_rbf_cv', bar['svm_rbf_cv'])]
        leak.append(lk)
        log('i56 %s s%d q%d %s: F1 q %.4f rbf %.4f lin %.4f, %.0f s' % (
            model, seed, q, kind, rows[-4 if kind != 'pca' else -6]['f1'], rows[-3 if kind != 'pca' else -5]['f1'],
            rows[-2 if kind != 'pca' else -4]['f1'], time.time() - t0))
    return {'rows': rows, 'leak': leak}


# ----------------------------------------------------------------------------- issue 57
def coord_search(kfun, crit, q, start, tol, tag):
    """Coordinate search over BGRID, N_SWEEPS sweeps in feature order. For one coordinate every other grid value
    is tried; the best one (ties: the smaller value) is kept if it raises the criterion by more than tol."""
    cache = {}

    def val(b):
        key = tuple(float(x) for x in b)
        if key not in cache:
            cache[key] = crit(kfun(np.asarray(key)))
        return cache[key]

    b = np.full(q, start, dtype=float)
    cur = val(b)
    v_start = cur
    changes = []
    for sweep in range(N_SWEEPS):
        n = 0
        for i in range(q):
            cands = []
            for v in BGRID:
                if v == b[i]:
                    continue
                c = b.copy()
                c[i] = v
                if np.any(c > 0):
                    cands.append(c)
            with ThreadPoolExecutor(max_workers=max(1, min(NCPU, len(cands)))) as ex:
                vals = list(ex.map(val, cands))
            j = int(np.argmax(vals))
            if vals[j] > cur + tol:
                b, cur = cands[j], vals[j]
                n += 1
            log('  %s sweep %d coord %d/%d: criterion %.5f' % (tag, sweep + 1, i + 1, q, cur))
        changes.append(n)
        if n == 0:
            break
    return b, cur, v_start, len(cache), changes


def best_global(kfun, crit, q):
    vals = [crit(kfun(np.full(q, v))) for v in BGLOBAL]
    j = int(np.argmax(vals))                              # ties: the smaller value
    return BGLOBAL[j], vals[j]


def unit57(model, seed, q, X, y):
    F_tr, F_te, y_tr, y_te = qd.split_and_prepare(X, y, q, seed)
    N = len(y_tr)
    y_pm = 2.0 * y_tr - 1.0
    base = {'issue': 57, 'model': LABEL[model], 'seed': seed, 'q': q, 'n_train': N, 'n_test': len(y_te)}
    folds = cv_folds(y_tr, seed)
    gamma0 = qk.gamma_scale(F_tr)
    crits = {'cv': lambda K: cv_f1(K, y_tr, folds), 'kta': lambda K: kta(K, y_pm)}

    def kq(b):                                            # training Gram, exact, O(q) per pair
        A = F_tr * b
        return qk.mps_kernel(A, A, row_chunk=64, workers=1, round8=True, unit_diag=True)

    def kr(s):
        return rbf_kernel(F_tr * s, gamma=gamma0)

    sel = {}                                              # name -> (family, vector)
    prof = []
    for rule in ('cv', 'kta'):
        for fam, kfun, start in (('q', kq, B_START), ('rbf', kr, S_START)):
            t0 = time.time()
            g, vg = best_global(kfun, crits[rule], q)
            b, vb, v0, n_eval, changes = coord_search(kfun, crits[rule], q, start, TOL[rule], '%s_%s q%d' % (fam, rule, q))
            sel['%s_g_%s' % (fam, rule)] = (fam, np.full(q, g))
            sel['%s_ard_%s' % (fam, rule)] = (fam, b)
            prof.append(dict(base, family=fam, rule=rule, global_value=g, crit_global=vg, crit_start=v0, crit_final=vb,
                             n_eval=n_eval, changes=changes, beta=[float(x) for x in b],
                             n_off=int((b == 0).sum()), search_sec=round(time.time() - t0, 1)))
            log('i57 %s s%d q%d %s %s: global %.2f, off %d of %d, %.0f s' % (model, seed, q, fam, rule, g, int((b == 0).sum()), q, time.time() - t0))
    sel['q_b1'] = ('q', np.ones(q))
    sel['q_b0.5'] = ('q', np.full(q, 0.5))
    sel['rbf'] = ('rbf', np.ones(q))

    KR = qk.rbf_kernels(F_tr, F_te, gamma0)
    eR = eig(KR[0])
    KL = qk.linear_kernels(F_tr, F_te)
    rows = []
    done = {}
    mps_maxdiff = 0.0
    for name, (fam, vec) in sel.items():
        key = (fam, tuple(float(x) for x in vec))
        if key not in done:
            if fam == 'q':
                Ktr, Kte = qk.quantum_kernels(F_tr * vec, F_te * vec, beta=1.0)
                if 'ard' in name:
                    mps_maxdiff = max(mps_maxdiff, float(np.abs(kq(vec) - Ktr).max()))
                e = eig(Ktr)
                conc = qg.concentration(Ktr)
                extra = {'g_rbf_to_q': gdiff(eR, e, N), 's_q': s_K(e, y_pm, N), 'kta': kta(Ktr, y_pm),
                         'offdiag_mean': conc['offdiag_mean'], 'eff_rank': conc['eff_rank']}
            else:
                Ktr, Kte = rbf_kernel(F_tr * vec, gamma=gamma0), rbf_kernel(F_te * vec, F_tr * vec, gamma=gamma0)
                e = eig(Ktr)
                conc = qg.concentration(Ktr)
                extra = {'s_rbf': s_K(e, y_pm, N), 'kta': kta(Ktr, y_pm), 'offdiag_mean': conc['offdiag_mean'],
                         'eff_rank': conc['eff_rank']}
            done[key] = (fit_bal(Ktr, y_tr, Kte, y_te, seed), extra)
            del Ktr, Kte
        res, extra = done[key]
        rows.append(row(base, name, res, **extra))
    rows.append(row(base, 'lin', fit_bal(KL[0], y_tr, KL[1], y_te, seed)))
    bar = bars(F_tr, y_tr, F_te, y_te, q, seed)
    rows += [row(base, 'svm_linear_bal', bar['svm_linear_bal']), row(base, 'svm_rbf_cv', bar['svm_rbf_cv'])]
    return {'rows': rows, 'profiles': prof,
            'meta': dict(base, mps_vs_statevector_maxdiff=mps_maxdiff, gamma0=gamma0,
                         rbf_ones_vs_rbf_kernels_maxdiff=float(np.abs(rbf_kernel(F_tr, gamma=gamma0) - KR[0]).max()))}


UNITS = {55: unit55, 56: unit56, 57: unit57}


# ----------------------------------------------------------------------------- self-checks (smoke only)
def selfcheck(X, y, model, seed, out):
    res = {}
    F_tr, F_te, y_tr, y_te = qd.split_and_prepare(X, y, 4, seed)
    y_pm = 2.0 * y_tr - 1.0
    KQ = qk.quantum_kernels(F_tr, F_te, beta=1.0)
    a = fit_bal(KQ[0], y_tr, KQ[1], y_te, seed)
    b = qs.fit_balanced_precomputed(KQ[0], y_tr, KQ[1], y_te, seed)
    res['fit_bal_equals_qml_exact'] = bool(a['f1'] == b['test_f1'] and a['auc'] == b['auc_decision'] and a['n_sv'] == b['n_sv'])
    res['kta_absdiff_vs_qml_exact'] = abs(kta(KQ[0], y_pm) - qg.kta_and_label_variance(KQ[0], y_pm)[0])
    res['mps_vs_statevector_maxdiff_q4'] = float(np.abs(qk.mps_kernel(F_tr, F_tr, unit_diag=True) - KQ[0]).max())
    X_tr, yy, _, _, X_te, _ = qd.split_like_qsvm(X, y, seed)
    P = project('pca', 4, X_tr, np.asarray(yy), X_te)
    res['pca_projection_maxdiff_vs_split_and_prepare'] = float(max(np.abs(P[0] - F_tr).max(), np.abs(P[1] - F_te).max()))
    folds = cv_folds(y_tr, seed)
    t0 = time.time()
    cv_f1(KQ[0], y_tr, folds)
    res['sec_cv_f1_one_kernel'] = round(time.time() - t0, 2)
    # timing probe at q = 16 (values not used)
    F16 = qd.split_and_prepare(X, y, 16, seed)
    t0 = time.time()
    K16 = qk.quantum_kernels(F16[0], F16[1], beta=1.0)
    res['sec_statevector_q16_train_and_test'] = round(time.time() - t0, 1)
    t0 = time.time()
    M16 = qk.mps_kernel(F16[0], F16[0], unit_diag=True)
    res['sec_mps_q16_train'] = round(time.time() - t0, 1)
    res['mps_vs_statevector_maxdiff_q16'] = float(np.abs(M16 - K16[0]).max())
    res['n_cpu'] = NCPU
    write_part(os.path.join(out, 'selfcheck.json'), res)
    log('selfcheck', json.dumps(res))


# ----------------------------------------------------------------------------- main
def run_units(issue, model, seed, qs_, X, y, parts):
    for q in qs_:
        path = os.path.join(parts, 'i%d' % issue, '%s_s%d_q%d.json' % (LABEL[model], seed, q))
        if os.path.exists(path):
            log('skip (exists)', path)
            continue
        t0 = time.time()
        out = UNITS[issue](model, seed, q, X, y)
        out['sec'] = round(time.time() - t0, 1)
        out['host'] = os.uname().nodename
        out['job'] = os.environ.get('SLURM_JOB_ID', '')
        write_part(path, out)
        log('done i%d %s s%d q%d in %.0f s' % (issue, model, seed, q, time.time() - t0))


def cpu_model():
    try:
        for l in open('/proc/cpuinfo'):
            if l.startswith('model name'):
                return l.split(':', 1)[1].strip()
    except OSError:
        pass
    return 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int)
    ap.add_argument('--smoke', type=int)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    log('host', os.uname().nodename, 'cpus', NCPU, 'affinity', len(os.sched_getaffinity(0)), 'cpu', cpu_model(), 'args', vars(a))
    if a.smoke is not None:
        model, seed = MODELS[a.smoke // 2], a.smoke % 2
        X, y = load(model, seed)
        parts = os.path.join(a.work, 'smoke', 'parts')
        if a.smoke == 0:
            selfcheck(X, y, model, seed, os.path.join(a.work, 'smoke'))
        for issue in ISSUES:
            run_units(issue, model, seed, [4], X, y, parts)
    else:
        issue, model, seed = ISSUES[a.task // 20], MODELS[(a.task % 20) // 10], a.task % 10
        X, y = load(model, seed)
        run_units(issue, model, seed, QS, X, y, os.path.join(a.work, 'parts'))
    log('task finished')


if __name__ == '__main__':
    main()
