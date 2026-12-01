#!/usr/bin/env python
"""
run_followup_design.py -- the design of the follow-up report (arXiv 2607.11701) on public DYRK1A data:
ZZFeatureMap fidelity kernel and projected quantum kernel (one-qubit Pauli expectations), combined with classical kernels (average, or
alignment-based weights), PCA to q = 4 ... 13 qubits, against Gradient Boosting on the same PCA features. The report picks the "optimal"
qubit count on test metrics; here q is also chosen by cross-validation on the training rows, to measure how much picking on the test set inflates AUC.

  python run_followup_design.py compute --mode n450_p46 --seeds 0-9 --out parts_fd
  python run_followup_design.py aggregate
Aggregates only (public data).
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q2sar_lib as L  # noqa: E402

DATA = os.path.join(HERE, 'data')
QS = list(range(4, 14))


def make_dataset(g, mode, seed):
    """n450_p46 = 450 molecules (all 242 inactives + 208 random actives, 46 percent active), 360 train / 90 test (the follow-up's test size; the public
    set has too few inactives for 35 percent at n = 450); otherwise as q2sar_lib."""
    if mode == 'n450_p46':
        rng = np.random.RandomState(2000 + seed)
        y = g.active.values
        act, ina = np.where(y == 1)[0], np.where(y == 0)[0]
        return np.sort(np.concatenate([rng.choice(act, 450 - len(ina), replace=False), ina]))
    return L.make_dataset(g, mode, seed)


def alignf_weights(Ks, y_pm):
    from scipy.optimize import nnls
    Kc = [L.centre(K) for K in Ks]
    Yc = L.centre(np.outer(y_pm, y_pm))
    a = np.array([float((k * Yc).sum()) for k in Kc])
    M = np.array([[float((ki * kj).sum()) for kj in Kc] for ki in Kc])
    M = M + 1e-8 * np.trace(M) / len(M) * np.eye(len(M))
    Lc = np.linalg.cholesky(M)
    w, _ = nnls(Lc.T, np.linalg.solve(Lc, a))
    return w / w.sum() if w.sum() > 0 else np.ones(len(Ks)) / len(Ks)


def cv_auc(Ktr, ytr, folds):
    from sklearn.metrics import roc_auc_score
    from sklearn.svm import SVC
    o = np.zeros(len(ytr))
    for tr, va in folds:
        o[va] = SVC(kernel='precomputed', C=1.0).fit(Ktr[np.ix_(tr, tr)], ytr[tr]).decision_function(Ktr[np.ix_(va, tr)])
    return float(roc_auc_score(ytr, o))


def one_rep(g, D, mode, seed, extra=False):
    """extra=True adds only the projected kernel on two-qubit reduced states (all pairs, 15 Paulis each) and the sets built with it (same splits and folds)."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC
    idx = make_dataset(g, mode, seed)
    rows = []
    for q in QS:
        P = L.prepare(D, g.active.values, idx, q, seed)
        Atr, Ate, Ztr, Zte, ytr, yte = P['Atr'], P['Ate'], P['Ztr'], P['Zte'], P['ytr'], P['yte']
        y_pm = np.where(ytr == 1, 1.0, -1.0)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Atr, ytr))
        ptr, pte = L.zz_states(Atr, 2, 'full'), L.zz_states(Ate, 2, 'full')
        KZ = L.scale_pair(L.fidelity(ptr, ptr), L.fidelity(pte, ptr))
        Rtr, Rte = L.bloch_features(ptr, q), L.bloch_features(pte, q)
        KP = L.scale_pair(*L.pqk_kernel(Rtr, Rte, 1.0))
        KR = {k: L.scale_pair(*v) for k, v in L.rbf_set(Ztr, Zte).items()}
        KC = {**KR, **{k: L.scale_pair(*v) for k, v in L.extra_classical(Ztr, Zte).items()}}
        if extra:
            KP2 = L.scale_pair(*L.pqk_kernel(L.pair_pauli_features(ptr, q), L.pair_pauli_features(pte, q), 1.0))
            singles = (('pqk2', KP2),)
            sets = {'QMKL3': {'zz': KZ, 'pqk': KP, 'pqk2': KP2, **KR}, 'CMKL3': {k: KC[k] for k in list(KC)[:6]}}      # 3 quantum + 3 RBF against 6 classical kernels
        else:
            singles = (('zz', KZ), ('pqk', KP), ('rbf_g1', KR['rbf_g1']))
            sets = {'QMKL': {'zz': KZ, 'pqk': KP, **KR}, 'CMKL': {k: KC[k] for k in list(KC)[:5]}}                    # 2 quantum + 3 RBF against 5 classical kernels

        def emit(method, m, cv=float('nan')):
            rows.append(dict(mode=mode, seed=seed, q=q, method=method, cv_auc=cv, **m))

        for name, K in singles:
            emit(name, L.svc_eval(K[0], ytr, K[1], yte), cv_auc(K[0], ytr, folds))
        for sname, S in sets.items():
            names = list(S)
            Kavg = (sum(S[n][0] for n in names) / len(names), sum(S[n][1] for n in names) / len(names))
            emit(f'{sname}_avg', L.svc_eval(Kavg[0], ytr, Kavg[1], yte), cv_auc(Kavg[0], ytr, folds))
            ca = {n: L.cka(S[n][0], y_pm) for n in names}
            b = max(names, key=ca.get)
            emit(f'{sname}_cka', L.svc_eval(S[b][0], ytr, S[b][1], yte), cv_auc(S[b][0], ytr, folds))
            w = alignf_weights([S[n][0] for n in names], y_pm)
            Kw = (sum(wi * S[n][0] for wi, n in zip(w, names)), sum(wi * S[n][1] for wi, n in zip(w, names)))
            emit(f'{sname}_alignf', L.svc_eval(Kw[0], ytr, Kw[1], yte), cv_auc(Kw[0], ytr, folds))
        if extra:
            continue
        for name, clf in (('gb', GradientBoostingClassifier(random_state=seed)), ('rf', RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)), ('lr', LogisticRegression(max_iter=2000))):
            clf.fit(Ztr, ytr)
            from sklearn.base import clone
            oof = np.zeros(len(ytr))
            for tr, va in folds:
                oof[va] = clone(clf).fit(Ztr[tr], ytr[tr]).predict_proba(Ztr[va])[:, 1]
            from sklearn.metrics import roc_auc_score
            emit(name, L.metrics(yte, clf.predict_proba(Zte)[:, 1], clf.predict(Zte)), float(roc_auc_score(ytr, oof)))
        sv = SVC(kernel='rbf', gamma='scale').fit(Ztr, ytr)
        emit('svm_rbf', L.metrics(yte, sv.decision_function(Zte), sv.predict(Zte)), float('nan'))
    return rows


def compute(a):
    g, D = L.load_data(DATA)
    sd = a.seeds.split('-')
    rows, t0 = [], time.time()
    for s in range(int(sd[0]), int(sd[-1]) + 1):
        rows += one_rep(g, D, a.mode, s, extra=a.extra)
        print(f'{a.mode} seed {s} done ({time.time() - t0:.0f}s)', flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f'{"fd2" if a.extra else "fd"}_{a.mode}_s{sd[0]}-{sd[-1]}.csv'), index=False)


def aggregate(a):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.parts, 'fd*_*.csv')))], ignore_index=True)
    rng = np.random.RandomState(1)
    lines = ['# Follow-up design on public DYRK1A data: ZZ and projected kernels, 4 to 13 qubits', '']
    summ = []
    for mode, gm in res.groupby('mode'):
        n_rep = gm.seed.nunique()
        lines += [f'## {mode}: {n_rep} splits, test set {"90" if "450" in mode else "71"} molecules, {"46" if "p46" in mode else "35"} percent active', '']
        # fixed q = 4 .. 13 mean AUC
        tab = gm.pivot_table(index='method', columns='q', values='auc', aggfunc='mean')
        lines += ['Mean test AUC by qubit count (PCA dimension):', '', '| method | ' + ' | '.join(str(q) for q in tab.columns) + ' |', '|---|' + '---|' * len(tab.columns)]
        lines += [f'| {m} | ' + ' | '.join(f'{v:.3f}' for v in tab.loc[m]) + ' |' for m in tab.index]
        lines.append('')
        # selection of q: on the test set (as reported) against by CV on the training rows
        sel = []
        for method in sorted(gm.method.unique()):
            piv_auc = gm[gm.method == method].pivot(index='seed', columns='q', values='auc')
            piv_cv = gm[gm.method == method].pivot(index='seed', columns='q', values='cv_auc')
            test_best = piv_auc.max(axis=1)
            cv_pick = piv_auc.values[np.arange(len(piv_auc)), np.nanargmax(piv_cv.values, axis=1)] if piv_cv.notna().all().all() else np.full(len(piv_auc), np.nan)
            fixed4 = piv_auc[4]
            sel.append((method, fixed4.mean(), test_best.mean(), np.nanmean(cv_pick), test_best.mean() - np.nanmean(cv_pick) if not np.isnan(cv_pick).all() else np.nan))
            summ.append(dict(mode=mode, method=method, auc_q4=fixed4.mean(), auc_best_q_on_test=test_best.mean(), auc_q_by_cv=np.nanmean(cv_pick) if not np.isnan(cv_pick).all() else np.nan))
        lines += ['AUC with the qubit count picked on the test set (as in the report) against picked by CV on the training rows, and the fixed 4-qubit value:', '',
                  '| method | q = 4 | best q on test | q by CV | optimism of the test pick |', '|---|---|---|---|---|']
        lines += [f'| {m} | {a4:.3f} | {tb:.3f} | {cv:.3f} | {op:+.3f} |' for m, a4, tb, cv, op in sel]
        lines.append('')
        # paired comparison at the CV-picked q against gb and against the classical multiple-kernel control
        def cvpick(method):
            p_auc = gm[gm.method == method].pivot(index='seed', columns='q', values='auc')
            p_cv = gm[gm.method == method].pivot(index='seed', columns='q', values='cv_auc')
            return pd.Series(p_auc.values[np.arange(len(p_auc)), np.nanargmax(p_cv.values, axis=1)], index=p_auc.index)
        lines += ['Paired AUC differences at the CV-picked qubit count (mean, 95 percent bootstrap interval over splits, share of splits with a gap of at least 0.07):', '', '| method | minus | mean | 95% CI | share >= 0.07 |', '|---|---|---|---|---|']
        for m, ref in (('QMKL_cka', 'gb'), ('QMKL_avg', 'gb'), ('QMKL_alignf', 'gb'), ('QMKL_cka', 'CMKL_cka'), ('QMKL_avg', 'CMKL_avg'), ('QMKL_alignf', 'CMKL_alignf'), ('zz', 'gb'), ('pqk', 'gb'), ('pqk', 'rbf_g1'),
                       ('QMKL3_cka', 'gb'), ('QMKL3_avg', 'gb'), ('QMKL3_alignf', 'gb'), ('QMKL3_cka', 'CMKL3_cka'), ('QMKL3_avg', 'CMKL3_avg'), ('QMKL3_alignf', 'CMKL3_alignf'),
                       ('pqk2', 'gb'), ('pqk2', 'pqk'), ('pqk2', 'rbf_g1'), ('pqk2', 'zz')):
            try:
                d = (cvpick(m) - cvpick(ref)).dropna()
            except Exception:
                continue
            lo, hi = np.percentile([rng.choice(d.values, len(d)).mean() for _ in range(2000)], [2.5, 97.5])
            lines.append(f'| {m} | {ref} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(d >= 0.07).mean():.2f} |')
        lines.append('')
    pd.DataFrame(summ).to_csv(os.path.join(HERE, 'fd_summary.csv'), index=False)
    res.to_csv(os.path.join(HERE, 'fd_all_results.csv'), index=False)
    open(os.path.join(HERE, 'fd_summary.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--mode', default='n450_p46')
    ap.add_argument('--seeds', default='0-1')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_fd'))
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts_fd'))
    ap.add_argument('--extra', action='store_true', help='compute only the two-qubit-reduced-state projected kernel and the sets built with it')
    a = ap.parse_args()
    compute(a) if a.cmd == 'compute' else aggregate(a)
