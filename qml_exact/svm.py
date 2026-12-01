"""
qml_exact.svm -- SVMs on precomputed (raw) kernels and on features, test metrics, CV tuning.

All kernels passed here are RAW (unit diagonal, no trace normalisation), train and test alike, unless
a caller reproduces the paper path on purpose (results/2026-11_balanced_qsvm: K_train / trace with
K_test raw; see qve/core.py:346 normalize_kernel_trace and experiment A2).  Positive class = 1
(Private), minority-class F1 with zero_division=0; `collapse` = no positive prediction or F1 == 0.

Validated in:
  * metrics_proba, fit_eval_proba: results/2026-11_balanced_qsvm/balanced_qsvm_multiseed.py (job 27396374)
  * fit_eval_raw: results/2026-11_scale/scale_regime_multiseed.py::fit_eval
  * fit_svc, cv_svc: results/2026-11_featuremap_screen/featuremap_screen.py
  * test_metrics, fit_precomputed, cv_f1_precomputed: results/2026-11_tier3_labels/t3_common.py
  * metrics_decision, fit_balanced_precomputed, fit_balanced_features: results/2026-11_noise/noise_qsvm.py
  * metrics_classical, fit_eval_classical, classical_baselines_for_q, full_embedding_ceiling, RBF_GRID:
    scripts/classical_baselines_multiseed.py (results/2026-11_baselines, jobs 27389072 + 27390968)
  * learning_curves: results/2026-11_kernel_geometry/kernel_geometry_multiseed.py (job 27396517)
"""
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RBF_GRID = {'C': [0.01, 0.1, 1, 10, 100], 'gamma': ['scale', 0.01, 0.1, 1]}


# ----------------------------------------------------------------------------- metric dicts
def metrics_proba(y_true, y_pred, proba, decision):
    """accuracy, precision, recall, f1, auc_proba, auc_decision, n_pred_pos, collapse.  [balanced_qsvm]"""
    return {
        'test_accuracy':  float(accuracy_score(y_true, y_pred)),
        'test_precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'test_recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'test_f1':        float(f1_score(y_true, y_pred, zero_division=0)),
        'auc_proba':      float(roc_auc_score(y_true, proba)),
        'auc_decision':   float(roc_auc_score(y_true, decision)),
        'n_pred_pos':     int(np.sum(y_pred == 1)),
        'collapse':       int(np.sum(y_pred == 1) == 0 or f1_score(y_true, y_pred, zero_division=0) == 0.0),
    }


def metrics_decision(y_true, y_pred, decision):
    """accuracy, precision, recall, f1, auc_decision, n_pred_pos, collapse.  [noise_qsvm.py::metrics]"""
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return {
        'test_accuracy':  float(accuracy_score(y_true, y_pred)),
        'test_precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'test_recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'test_f1':        f1,
        'auc_decision':   float(roc_auc_score(y_true, decision)),
        'n_pred_pos':     int(np.sum(y_pred == 1)),
        'collapse':       int(np.sum(y_pred == 1) == 0 or f1 == 0.0),
    }


def test_metrics(y_true, y_pred, decision):
    """test_f1, test_accuracy, test_auc_decision, n_pred_pos, collapse.  [t3_common.py::test_metrics]"""
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    npos = int(np.sum(y_pred == 1))
    return {'test_f1': f1,
            'test_accuracy': float(accuracy_score(y_true, y_pred)),
            'test_auc_decision': float(roc_auc_score(y_true, decision)),
            'n_pred_pos': npos,
            'collapse': int(npos == 0 or f1 == 0.0)}


def metrics_classical(y_true, y_pred, score):
    """test_accuracy, precision, recall, f1, test_auc, n_pred_pos.  [classical_baselines_multiseed.py::metrics]"""
    return {
        'test_accuracy':  float(accuracy_score(y_true, y_pred)),
        'test_precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'test_recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'test_f1':        float(f1_score(y_true, y_pred, zero_division=0)),
        'test_auc':       float(roc_auc_score(y_true, score)),
        'n_pred_pos':     int(np.sum(y_pred == 1)),
    }


# ----------------------------------------------------------------------------- precomputed-kernel SVMs
def fit_eval_proba(K_train, y_train, K_test, y_test, seed, cw):
    """Paper classifier: SVC(precomputed, C=1, probability=True, random_state=seed, class_weight=cw);
    metrics_proba + fit_sec + n_sv.  The caller decides the scaling of K_train / K_test.
    [balanced_qsvm_multiseed.py::fit_eval]"""
    t0 = time.time()
    svc = SVC(kernel='precomputed', C=1.0, probability=True, random_state=seed, class_weight=cw)
    svc.fit(K_train, y_train)
    fit_s = time.time() - t0
    y_pred = svc.predict(K_test)
    proba = svc.predict_proba(K_test)[:, 1]
    dec = svc.decision_function(K_test)
    row = metrics_proba(y_test, y_pred, proba, dec)
    row['fit_sec'] = round(fit_s, 3)
    row['n_sv'] = int(svc.n_support_.sum())
    return row


def fit_eval_raw(Ktr, ytr, Kte, yte, cw):
    """SVC(precomputed, C=1, class_weight=cw): test_f1/acc/auc(decision), collapse, n_pred_pos, n_sv,
    train_f1, train_acc.  [scale_regime_multiseed.py::fit_eval]"""
    clf = SVC(kernel='precomputed', C=1.0, class_weight=cw)
    clf.fit(Ktr, ytr)
    pred = clf.predict(Kte)
    dec = clf.decision_function(Kte)
    pred_tr = clf.predict(Ktr)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {
        'test_f1': f1,
        'test_acc': float(accuracy_score(yte, pred)),
        'test_auc': float(roc_auc_score(yte, dec)),
        'collapse': int(pred.sum() == 0 or f1 == 0.0),
        'n_pred_pos': int(pred.sum()),
        'n_sv': int(clf.n_support_.sum()),
        'train_f1': float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0)),
        'train_acc': float(accuracy_score(ytr, pred_tr)),
    }


def fit_svc(K_tr, y_tr, K_te, y_te, balanced):
    """SVC(precomputed, C=1, class_weight='balanced' | None): f1, acc, auc, n_pred_pos, collapse.
    [featuremap_screen.py::fit_svc]"""
    clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced' if balanced else None)
    clf.fit(K_tr, y_tr)
    pred = clf.predict(K_te)
    dec = clf.decision_function(K_te)
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    return {'f1': f1, 'acc': float(accuracy_score(y_te, pred)),
            'auc': float(roc_auc_score(y_te, dec)) if len(np.unique(y_te)) == 2 else np.nan,
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0)}


def cv_svc(K, y, folds=5, seed=0):
    """Stratified k-fold CV on the training Gram, balanced SVC C=1; mean F1/acc/AUC (positive = 1).
    [featuremap_screen.py::cv_svc]"""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    f1s, accs, aucs = [], [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        r = fit_svc(K[np.ix_(tr, tr)], y[tr], K[np.ix_(te, tr)], y[te], balanced=True)
        f1s.append(r['f1']); accs.append(r['acc']); aucs.append(r['auc'])
    return float(np.mean(f1s)), float(np.mean(accs)), float(np.nanmean(aucs))


def fit_precomputed(K_train, y_train, K_test, y_test, C, seed, cw='balanced'):
    """SVC(precomputed, C, class_weight=cw, random_state=seed): test_metrics + n_sv + fit_sec.
    [t3_common.py::fit_precomputed]"""
    t0 = time.time()
    svc = SVC(kernel='precomputed', C=C, class_weight=cw, random_state=seed)
    svc.fit(K_train, y_train)
    row = test_metrics(y_test, svc.predict(K_test), svc.decision_function(K_test))
    row['n_sv'] = int(svc.n_support_.sum())
    row['fit_sec'] = round(time.time() - t0, 3)
    return row


def cv_f1_precomputed(K_train, y_train, folds, C_grid, cw='balanced'):
    """Mean minority-class F1 over the folds for each C (SVC on precomputed sub-blocks).
    [t3_common.py::cv_f1_precomputed]"""
    out = {}
    for C in C_grid:
        scores = []
        for tr, va in folds:
            svc = SVC(kernel='precomputed', C=C, class_weight=cw)
            svc.fit(K_train[np.ix_(tr, tr)], y_train[tr])
            pred = svc.predict(K_train[np.ix_(va, tr)])
            scores.append(f1_score(y_train[va], pred, pos_label=1, zero_division=0))
        out[C] = float(np.mean(scores))
    return out


def fit_balanced_precomputed(Ktr, ytr, Kte, yte, seed):
    """SVC(precomputed, C=1, balanced, random_state=seed): metrics_decision + n_sv.  [noise_qsvm.py]"""
    svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed)
    svc.fit(Ktr, ytr)
    row = metrics_decision(yte, svc.predict(Kte), svc.decision_function(Kte))
    row['n_sv'] = int(svc.n_support_.sum())
    return row


def fit_balanced_features(kernel, Ftr, ytr, Fte, yte, seed):
    """SVC(kernel, C=1, gamma='scale', balanced, random_state=seed) on features.  [noise_qsvm.py::fit_features]"""
    svc = SVC(kernel=kernel, C=1.0, gamma='scale', class_weight='balanced', random_state=seed)
    svc.fit(Ftr, ytr)
    row = metrics_decision(yte, svc.predict(Fte), svc.decision_function(Fte))
    row['n_sv'] = int(svc.n_support_.sum())
    return row


# ----------------------------------------------------------------------------- learning curves
N_TRAIN_GRID = [50, 100, 200, 400, 800]
N_DRAWS = 3
LC_CLASSIFIERS = [  # name, kernel, class_weight
    ('qsvm_unbal', 'quantum', None),
    ('qsvm_bal', 'quantum', 'balanced'),
    ('linear_bal', 'linear', 'balanced'),
    ('rbf_bal', 'rbf_scale', 'balanced'),
]


def learning_curves(kernels, y_tr, y_te, model, q, seed, n_grid=N_TRAIN_GRID, n_draws=N_DRAWS,
                    classifiers=LC_CLASSIFIERS):
    """Stratified subsamples of the training rows (train_test_split(train_size=n, random_state=draw)),
    Gram sub-matrices of the RAW kernels, SVC(precomputed, C=1); test F1/accuracy/AUC(decision).
    [kernel_geometry_multiseed.py::learning_curves]"""
    rows = []
    N = len(y_tr)
    idx_all = np.arange(N)
    for n in list(n_grid) + ['all']:
        draws = range(n_draws) if n != 'all' else [0]
        for d in draws:
            if n == 'all':
                sub = idx_all
            else:
                sub, _ = train_test_split(idx_all, train_size=n, stratify=y_tr, random_state=d)
                sub = np.sort(sub)
            n_tr = len(sub)
            for cname, kname, cw in classifiers:
                Ktr, Kte = kernels[kname]
                clf = SVC(kernel='precomputed', C=1.0, class_weight=cw)
                clf.fit(Ktr[np.ix_(sub, sub)], y_tr[sub])
                dec = clf.decision_function(Kte[:, sub])
                pred = clf.predict(Kte[:, sub])
                rows.append({'model': model, 'q': q, 'seed': seed, 'draw': d, 'n_train': n_tr,
                             'n_pos_train': int(y_tr[sub].sum()), 'classifier': cname,
                             'f1': float(f1_score(y_te, pred, pos_label=1, zero_division=0)),
                             'accuracy': float(accuracy_score(y_te, pred)),
                             'auc': float(roc_auc_score(y_te, dec)),
                             'n_pred_pos': int(pred.sum()), 'n_test': len(y_te), 'n_pos_test': int(y_te.sum())})
    return rows


# ----------------------------------------------------------------------------- classical baselines on features
def fit_eval_classical(name, clf, Xtr, ytr, Xte, yte, hp=None):
    """Fit a sklearn classifier on features; score = decision_function if available else proba[:, 1].
    [classical_baselines_multiseed.py::fit_eval]"""
    t0 = time.time()
    clf.fit(Xtr, ytr)
    fit_s = time.time() - t0
    y_pred = clf.predict(Xte)
    if hasattr(clf, 'decision_function'):
        score = clf.decision_function(Xte)
    else:
        score = clf.predict_proba(Xte)[:, 1]
    row = {'method': name, **metrics_classical(yte, y_pred, score), 'fit_sec': round(fit_s, 3)}
    row['hyperparams'] = '' if hp is None else ';'.join(f'{k}={v}' for k, v in hp.items())
    return row


def classical_baselines_for_q(Ftr, y_train, Fte, y_test, q, seed, n_jobs):
    """svm_linear_bal, logreg_bal, svm_rbf_cv (5-fold GridSearchCV on train, scoring f1), hgb_bal on the
    prepared features; n_params = q.  [classical_baselines_multiseed.py::run_one_q]"""
    rows = []
    rows.append(fit_eval_classical('svm_linear_bal',
                                   SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed),
                                   Ftr, y_train, Fte, y_test, {'C': 1.0, 'class_weight': 'balanced'}))
    rows.append(fit_eval_classical('logreg_bal',
                                   LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000),
                                   Ftr, y_train, Fte, y_test, {'C': 1.0, 'class_weight': 'balanced'}))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed),
                      RBF_GRID, scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
    t0 = time.time()
    gs.fit(Ftr, y_train)  # train split only; test never seen
    best = gs.best_estimator_
    y_pred = best.predict(Fte)
    row = {'method': 'svm_rbf_cv', **metrics_classical(y_test, y_pred, best.decision_function(Fte)),
           'fit_sec': round(time.time() - t0, 3),
           'hyperparams': f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']};"
                          f"cv_f1={gs.best_score_:.4f};class_weight=balanced"}
    rows.append(row)
    rows.append(fit_eval_classical('hgb_bal',
                                   HistGradientBoostingClassifier(class_weight='balanced', random_state=seed),
                                   Ftr, y_train, Fte, y_test, {'class_weight': 'balanced', 'defaults': True}))
    for r in rows:
        r['n_params'] = q
    return rows


def full_embedding_ceiling(X_train, y_train, X_test, y_test, seed):
    """svm_linear_full: balanced linear SVC C=1 on the StandardScaler'd full embedding (no PCA, no MinMax).
    [classical_baselines_multiseed.py::main]"""
    sc = StandardScaler().fit(X_train)
    row = fit_eval_classical('svm_linear_full',
                             SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed),
                             sc.transform(X_train), y_train, sc.transform(X_test), y_test,
                             {'C': 1.0, 'class_weight': 'balanced', 'features': 'full_std'})
    row['n_params'] = X_train.shape[1]
    return row
