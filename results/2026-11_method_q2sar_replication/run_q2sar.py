#!/usr/bin/env python
"""
run_q2sar.py -- replication of the hybrid quantum multiple-kernel QSAR pipeline (see q2sar_lib.py) on public DYRK1A data, many random splits.

  compute    python run_q2sar.py compute --mode n354_p35 --q 4 --seeds 0-49 [--tuned] [--leak] [--angle pi] --out parts
  aggregate  python run_q2sar.py aggregate [--parts parts]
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


def one_rep(g, D, mode, q, seed, tuned, leak, angle):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    idx = L.make_dataset(g, mode, seed)
    P = L.prepare(D, g.active.values, idx, q, seed, leak=leak, angle=angle)
    Atr, Ate, Ztr, Zte, ytr, yte = P['Atr'], P['Ate'], P['Ztr'], P['Zte'], P['ytr'], P['yte']
    y_pm = np.where(ytr == 1, 1.0, -1.0)
    rows = []

    def emit(method, m, detail=''):
        rows.append(dict(mode=mode, q=q, seed=seed, leak=int(leak), angle=angle, n=len(idx), n_train=len(ytr), n_test=len(yte), pos_test=int(yte.sum()), method=method, detail=detail, **m))

    # quantum kernels
    KQ = {}
    for name, spec in L.FEATURE_MAPS:
        ptr, pte = L.embed_states(Atr, **spec), L.embed_states(Ate, **spec)
        KQ[name] = L.scale_pair(L.fidelity(ptr, ptr), L.fidelity(pte, ptr))
    KR = {k: L.scale_pair(*v) for k, v in L.rbf_set(Ztr, Zte).items()}                     # the 3 RBF of the hybrid set (on the PCA features)
    KC = {**KR, **{k: L.scale_pair(*v) for k, v in L.extra_classical(Ztr, Zte).items()}}  # 11 classical kernels (control)
    sets = {'Q8': KQ, 'H': {**KQ, **KR}, 'C': KC}
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Atr, ytr))
    cache_a = {n: L.cka(K[0], y_pm) for S in sets.values() for n, K in S.items()}
    cache_cv = {}
    for S in sets.values():
        for n, (Ktr, _) in S.items():
            if n not in cache_cv:
                sc = []
                for tr, va in folds:
                    from sklearn.svm import SVC
                    svc = SVC(kernel='precomputed', C=1.0).fit(Ktr[np.ix_(tr, tr)], ytr[tr])
                    sc.append(roc_auc(ytr[va], svc.decision_function(Ktr[np.ix_(va, tr)])))
                cache_cv[n] = float(np.mean(sc))
    for n, K in {**KQ, **KR}.items():
        emit('k_' + n, L.svc_eval(K[0], ytr, K[1], yte))
    for sname, S in sets.items():
        names = list(S)
        Kavg = (sum(S[n][0] for n in names) / len(names), sum(S[n][1] for n in names) / len(names))
        emit(f'{sname}_avg', L.svc_eval(*Kavg[:1], ytr, Kavg[1], yte))
        b = max(names, key=lambda n: cache_a[n])
        emit(f'{sname}_cka', L.svc_eval(S[b][0], ytr, S[b][1], yte), detail=b)
        b2 = max(names, key=lambda n: cache_cv[n])
        emit(f'{sname}_cvsel', L.svc_eval(S[b2][0], ytr, S[b2][1], yte), detail=b2)
        w = np.array([max(cache_a[n], 0.0) for n in names]); w = w / w.sum() if w.sum() > 0 else np.ones(len(names)) / len(names)
        emit(f'{sname}_ckaw', L.svc_eval(sum(wi * S[n][0] for wi, n in zip(w, names)), ytr, sum(wi * S[n][1] for wi, n in zip(w, names)), yte),
             detail=json.dumps({n: round(float(wi), 3) for wi, n in zip(w, names) if wi > 0.05}))
    # classical models on the same 4 PCA features (Ztr / Zte; the replicated baseline used the PCA features)
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    gb = GradientBoostingClassifier(random_state=seed).fit(Ztr, ytr)
    dec = gb.predict_proba(Zte)[:, 1]
    emit('gb', L.metrics(yte, dec, gb.predict(Zte)))
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Ztr, ytr)
    emit('rf', L.metrics(yte, rf.predict_proba(Zte)[:, 1], rf.predict(Zte)))
    lr = LogisticRegression(max_iter=2000).fit(Ztr, ytr)
    emit('lr', L.metrics(yte, lr.decision_function(Zte), lr.predict(Zte)))
    sv = SVC(kernel='rbf', gamma='scale', C=1.0).fit(Ztr, ytr)
    emit('svm_rbf', L.metrics(yte, sv.decision_function(Zte), sv.predict(Zte)))
    if tuned:
        from sklearn.model_selection import GridSearchCV
        gs = GridSearchCV(GradientBoostingClassifier(random_state=seed), {'n_estimators': [50, 100, 200], 'max_depth': [2, 3], 'learning_rate': [0.05, 0.1]}, cv=folds, scoring='roc_auc', n_jobs=1).fit(Ztr, ytr)
        emit('gb_cv', L.metrics(yte, gs.predict_proba(Zte)[:, 1], gs.predict(Zte)), detail=json.dumps(gs.best_params_))
        gs = GridSearchCV(SVC(kernel='rbf'), {'C': [0.1, 1, 10, 100], 'gamma': [0.01, 0.1, 1, 'scale']}, cv=folds, scoring='roc_auc', n_jobs=1).fit(Ztr, ytr)
        emit('svm_rbf_cv', L.metrics(yte, gs.decision_function(Zte), gs.predict(Zte)), detail=json.dumps({k: str(v) for k, v in gs.best_params_.items()}))
    return rows


def roc_auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def compute(a):
    g, D = L.load_data(DATA)
    seeds = list(range(int(a.seeds.split('-')[0]), int(a.seeds.split('-')[1]) + 1))
    rows, t0 = [], time.time()
    for s in seeds:
        rows += one_rep(g, D, a.mode, a.q, s, a.tuned, a.leak, a.angle)
        if (s - seeds[0]) % 10 == 0:
            r = [x for x in rows if x['seed'] == s]
            print(f'{a.mode} q={a.q} seed {s}: ' + ' '.join(f"{x['method']}={x['auc']:.3f}" for x in r if x['method'] in ('H_avg', 'H_cka', 'C_cka', 'gb', 'k_RX_chain_r1')) + f' | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.mode}_q{a.q}_{a.angle}{'_leak' if a.leak else ''}{'_tuned' if a.tuned else ''}_s{seeds[0]}-{seeds[-1]}"
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f'res_{tag}.csv'), index=False)
    print('wrote', tag, flush=True)


def aggregate(a):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.parts, 'res_*.csv')))], ignore_index=True)
    res.to_csv(os.path.join(HERE, 'q2sar_all_results.csv'), index=False)
    rng = np.random.RandomState(42)
    lines = ['# Replication of the hybrid quantum multiple-kernel QSAR pipeline on public DYRK1A data', '']
    summ = []
    for (mode, q, leak, angle), g in res.groupby(['mode', 'q', 'leak', 'angle']):
        piv = {m: x.set_index('seed') for m, x in g.groupby('method')}
        n_split = g.seed.nunique()
        lines += [f'## mode {mode}, q = {q}, angle {angle}, PCA fitted on {"all rows (leak)" if leak else "training rows"}; {n_split} splits (n = {int(g.n.iloc[0])}, test {int(g.n_test.iloc[0])}, active share in test {g.pos_test.iloc[0] / g.n_test.iloc[0]:.2f})', '']
        rows = []
        for m in sorted(piv, key=lambda k: -piv[k].auc.mean()):
            x = piv[m]
            d = (x.auc - piv['gb'].auc).dropna()
            lo, hi = np.percentile([rng.choice(d.values, len(d)).mean() for _ in range(2000)], [2.5, 97.5])
            rows.append((m, x.auc.mean(), x.auc.std(), np.percentile(x.auc, 5), np.percentile(x.auc, 95), x.acc.mean(), x.prec.mean(), x.rec.mean(), x.f1.mean(), d.mean(), lo, hi, float((d >= 0.07).mean())))
            summ.append(dict(mode=mode, q=q, leak=leak, angle=angle, method=m, auc=x.auc.mean(), auc_sd=x.auc.std(), d_vs_gb=d.mean(), d_lo=lo, d_hi=hi, frac_ge_007=float((d >= 0.07).mean()), n_split=n_split))
        lines += ['| method | AUC mean | AUC sd | AUC 5% | AUC 95% | acc | prec | rec | F1 | AUC minus GB | 95% CI | share of splits with gap >= 0.07 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        lines += [f'| {r[0]} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} | {r[7]:.3f} | {r[8]:.3f} | {r[9]:+.3f} | [{r[10]:+.3f}, {r[11]:+.3f}] | {r[12]:.2f} |' for r in rows]
        pairs = [('H_cka', 'gb'), ('H_avg', 'gb'), ('C_avg', 'gb'), ('C_cka', 'gb'), ('svm_rbf', 'gb'), ('rf', 'gb'), ('Q8_cka', 'gb'),
                 ('H_cka', 'C_cka'), ('H_avg', 'C_avg'), ('H_cvsel', 'C_cvsel'), ('H_ckaw', 'C_ckaw'), ('Q8_cka', 'C_cka'), ('H_cka', 'svm_rbf_cv')]
        lines += ['Paired AUC differences over splits (mean, 95 percent bootstrap interval, share of splits with a gap of at least 0.07); H = 8 quantum + 3 RBF kernels, C = 11 classical kernels, Q8 = the 8 quantum kernels:', '',
                  '| method | minus | mean | 95% CI | share >= 0.07 |', '|---|---|---|---|---|']
        for m, ref in pairs:
            if m in piv and ref in piv:
                d = (piv[m].auc - piv[ref].auc).dropna()
                lo2, hi2 = np.percentile([rng.choice(d.values, len(d)).mean() for _ in range(2000)], [2.5, 97.5])
                lines.append(f'| {m} | {ref} | {d.mean():+.3f} | [{lo2:+.3f}, {hi2:+.3f}] | {(d >= 0.07).mean():.2f} |')
        lines.append('')
        sel = g[g.method == 'H_cka'].detail.value_counts().head(4).to_dict()
        lines += ['', f'Kernel picked by alignment in the hybrid set (count over splits): {sel}', '']
    pd.DataFrame(summ).to_csv(os.path.join(HERE, 'q2sar_summary.csv'), index=False)
    open(os.path.join(HERE, 'q2sar_summary.md'), 'w').write('\n'.join(lines))
    print('wrote q2sar_all_results.csv, q2sar_summary.csv, q2sar_summary.md')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--mode', default='n354_p35')
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--tuned', action='store_true')
    ap.add_argument('--leak', action='store_true')
    ap.add_argument('--angle', default='pi', choices=['pi', '2pi', 'raw'])
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    compute(a) if a.cmd == 'compute' else aggregate(a)
