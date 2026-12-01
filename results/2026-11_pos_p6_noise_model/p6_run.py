#!/usr/bin/env python
"""
p6_run.py -- results/2026-11_pos_p6_noise_model: local-observable kernels against the global fidelity kernel
under a device noise model, 12 to 20 qubits.  Design, arms, grids, statistics and the fixed rule: RUNBOOK.md
(committed and pushed before the first production job).

One task = one data set, one number of qubits, one seed:  T = 30 * data set + 10 * q index + seed
  data sets  0 mnist_3v5, 1 mnist_4v9 (public), 2 mimic_rad-dino, 3 mimic_medsiglip-448 (insurance label,
             on the cluster only); q index 0..2 = 12, 16, 20; seeds 0 to 9.

  python p6_run.py --task T            writes WORK/parts/M_<tag>.csv (test metrics, one row per arm, level,
                                       mode and shot draw) and WORK/parts/K_<tag>.csv (kernel summaries)
  python p6_run.py --task T --smoke    one shot draw, at most 300 test rows, output in WORK/smoke

Only aggregates per split are written.  No kernel, feature vector, prediction or row id is stored.
A finished task is skipped.
"""
import argparse
import csv
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import p6_lib as L  # noqa: E402

WORK = os.environ.get('QP6_WORK', '/orcd/pool/005/sebasmos/p6_noise_model')
MNIST = '/orcd/pool/005/sebasmos/r5_datasets/mnist.npz'
DATASETS = ['mnist_3v5', 'mnist_4v9', 'mimic_rad-dino', 'mimic_medsiglip-448']
QS = [12, 16, 20]
SEEDS = list(range(10))
N_TRAIN = 400
N_TEST_MNIST = 1000
SHOTS = 1024
N_REP = 3
BETAS = [0.25, 0.5, 1.0]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
GMULT = [0.1, 1.0, 10.0]                         # projected kernels: gamma = m / (dim * var of training features)
RBF_GMULT = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]     # classical RBF: gamma = m / (q * var of training features)
LEVELS = ['noiseless', 'snap', 'snap3']
SCALE = {'snap': 1.0, 'snap3': 3.0}
RNG_ROOT = 20261115
MAX_ITER = 1_000_000
N_FOLDS = 5
# Post hoc sensitivity run (RUNBOOK.md, amendment 2): one more angle scale and one more width, appended to the
# grids so that every configuration of the main run keeps its index and its random draws.  Separate task files.
WIDE = os.environ.get('QP6_WIDE') == '1'
if WIDE:
    BETAS = BETAS + [2.0]
    GMULT = GMULT + [100.0]
PARTS = 'parts_wide' if WIDE else 'parts'


# ----------------------------------------------------------------------------- data
def load_unit(d, q, seed):
    name = DATASETS[d]
    if name.startswith('mnist'):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        classes = {'mnist_3v5': (3, 5), 'mnist_4v9': (4, 9)}[name]
        z = np.load(MNIST)
        X, y = z['X'].astype(np.float64), z['y'].astype(int)
        rs = np.random.RandomState(1000 + seed)                 # the draw of results/2026-11_method_mnist_fmnist
        trn, tst = np.arange(60000), np.arange(60000, 70000)
        trn, tst = trn[np.isin(y[trn], classes)], tst[np.isin(y[tst], classes)]
        itr = rs.choice(trn, N_TRAIN, replace=False)
        ite = rs.choice(tst, N_TEST_MNIST, replace=False)
        sc = StandardScaler().fit(X[itr])
        a, b = sc.transform(X[itr]), sc.transform(X[ite])
        pca = PCA(n_components=q, svd_solver='full', random_state=0).fit(a)
        a, b = pca.transform(a), pca.transform(b)
        mm = MinMaxScaler((-1, 1)).fit(a)
        return mm.transform(a), (y[itr] == classes[1]).astype(int), mm.transform(b), (y[ite] == classes[1]).astype(int)
    spec = importlib.util.spec_from_file_location('noise_v1', os.path.join(RES, '2026-11_noise', 'run.py'))
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)
    v1.MODEL = name.split('_', 1)[1]
    Fsub, ysub, Fte, yte, classes, src = v1.prepare(q, seed, N_TRAIN)
    return np.asarray(Fsub, float), np.asarray(ysub).astype(int), np.asarray(Fte, float), np.asarray(yte).astype(int)


def load_table():
    with open(os.path.join(HERE, 'calibration_line.csv')) as f:
        rows = list(csv.DictReader(f))
    return {'sx_error': [float(r['sx_error']) for r in rows],
            'cz_error': [float(r['cz_error']) for r in rows if r['cz_error'] != ''],
            'p_meas1_prep0': [float(r['p_meas1_prep0']) for r in rows],
            'p_meas0_prep1': [float(r['p_meas0_prep1']) for r in rows]}


def get_level(name, q, tab):
    return L.level(q) if name == 'noiseless' else L.level_from_table(tab, q, SCALE[name])


# ----------------------------------------------------------------------------- SVM helpers
def psd_clip(K):
    w, V = np.linalg.eigh(0.5 * (K + K.T))
    Kp = (V * np.clip(w, 0.0, None)) @ V.T
    return 0.5 * (Kp + Kp.T), float(w[0]), int((w < -1e-10).sum())


def sq_dists(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.clip(d, 0.0, None)


def _svc(C):
    from sklearn.svm import SVC
    return SVC(kernel='precomputed', C=C, class_weight='balanced', max_iter=MAX_ITER)


def cv_auc(K, y, folds, C):
    from sklearn.metrics import roc_auc_score
    s = []
    for tr, va in folds:
        clf = _svc(C).fit(K[np.ix_(tr, tr)], y[tr])
        s.append(roc_auc_score(y[va], clf.decision_function(K[np.ix_(va, tr)])))
    return float(np.mean(s))


def test_metrics(Ktr, y, Kte, yte, C):
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    clf = _svc(C).fit(Ktr, y)
    dec, pred = clf.decision_function(Kte), clf.predict(Kte)
    return {'test_auc': float(roc_auc_score(yte, dec)), 'test_f1': float(f1_score(yte, pred, zero_division=0)),
            'test_bacc': float(balanced_accuracy_score(yte, pred)), 'n_sv': int(clf.n_support_.sum())}


def tune(cands, y, folds):
    """cands: list of (hp dict, callable -> train kernel).  All C values for each.  First best wins."""
    best = (-1.0, None, None, None)
    for hp, kfun in cands:
        K = kfun()
        for C in C_GRID:
            s = cv_auc(K, y, folds, C)
            if s > best[0] + 1e-12:
                best = (s, hp, C, K)
    return best


# ----------------------------------------------------------------------------- one task
def run_task(task, smoke):
    d, rest = divmod(task, len(QS) * len(SEEDS))
    qi, seed = divmod(rest, len(SEEDS))
    q = QS[qi]
    tag = f'{DATASETS[d]}_q{q}_s{seed}'
    out_dir = os.path.join(WORK, 'smoke' if smoke else PARTS)
    dest_m, dest_k = os.path.join(out_dir, f'M_{tag}.csv'), os.path.join(out_dir, f'K_{tag}.csv')
    if os.path.exists(dest_m) and os.path.exists(dest_k):
        print(f'{tag}: parts present, skipping', flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    from sklearn.model_selection import StratifiedKFold
    t_start = time.time()
    n_rep = 1 if smoke else N_REP
    tab = load_table()
    Ftr, ytr, Fte, yte = load_unit(d, q, seed)
    if smoke:
        Fte, yte = Fte[:300], yte[:300]
    n, nte = len(ytr), len(yte)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(n), ytr))
    common = {'dataset': DATASETS[d], 'q': q, 'seed': seed, 'n_train': n, 'n_test': nte,
              'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()), 'shots': SHOTS}
    rows, krows = [], []
    off = ~np.eye(n, dtype=bool)
    iu = np.triu_indices(n)
    print(f'{tag}: n={n} n_test={nte} pos={int(ytr.sum())}/{int(yte.sum())} loaded in {time.time() - t_start:.0f}s', flush=True)

    def add(arm, level, mode, rep, cv, hp, C, met, extra=None):
        rows.append({**common, 'arm': arm, 'level': level, 'mode': mode, 'rep': rep, 'cv_auc': cv,
                     'beta': hp.get('beta', np.nan), 'gmult': hp.get('gmult', np.nan), 'C': C, **met, **(extra or {})})

    # ---- classical arms on the same q features, same folds
    D2tr, D2te = sq_dists(Ftr, Ftr), sq_dists(Fte, Ftr)
    g0 = 1.0 / (q * Ftr.var())
    s, hp, C, K = tune([({'gmult': m}, (lambda m=m: np.exp(-m * g0 * D2tr))) for m in RBF_GMULT], ytr, folds)
    add('rbf', 'classical', 'features', 0, s, hp, C, test_metrics(K, ytr, np.exp(-hp['gmult'] * g0 * D2te), yte, C))
    s, hp, C, K = tune([({}, lambda: Ftr @ Ftr.T)], ytr, folds)
    add('linear', 'classical', 'features', 0, s, hp, C, test_metrics(K, ytr, Fte @ Ftr.T, yte, C))
    print(f'{tag}: classical done, rbf AUC {rows[0]["test_auc"]:.4f} linear AUC {rows[1]["test_auc"]:.4f} '
          f'({time.time() - t_start:.0f}s)', flush=True)

    # ---- exact quantities per beta and level (train side for all beta; test side kept as probabilities)
    fid_tr, fid_te, loc_tr, loc_te = {}, {}, {}, {}
    t_fid = 0.0
    for bi, beta in enumerate(BETAS):
        Atr, Ate = beta * Ftr, beta * Fte
        for lv in LEVELS:
            lev = get_level(lv, q, tab)
            Ttr, Tte = L.state_chain(Atr, lev), L.state_chain(Ate, lev)
            t0 = time.time()
            Kf = L.fidelity_noisy(Ttr, Atr, lev)
            Ktr = np.zeros((n, n))
            Ktr[iu] = Kf[iu]                                     # circuit U^dagger(row j) U(row i), i <= j
            Ktr = Ktr + Ktr.T - np.diag(np.diag(Ktr))
            fid_tr[bi, lv] = Ktr
            fid_te[bi, lv] = L.fidelity_noisy(Tte, Atr, lev)
            t_fid += time.time() - t0
            loc_tr[bi, lv] = L.local_exact(Ttr, lev)
            loc_te[bi, lv] = L.local_exact(Tte, lev)
        # product circuit (no two-qubit gate), noiseless
        lev0 = L.level(q)
        Ttr, Tte = L.state_chain(Atr, lev0, entangle=False), L.state_chain(Ate, lev0, entangle=False)
        fid_tr[bi, 'prod'] = L.fidelity_noisy(Ttr, Atr, lev0, entangle=False)
        fid_te[bi, 'prod'] = L.fidelity_noisy(Tte, Atr, lev0, entangle=False)
        loc_tr[bi, 'prod'] = L.local_exact(Ttr, lev0)
        loc_te[bi, 'prod'] = L.local_exact(Tte, lev0)
    n_pairs = len(BETAS) * len(LEVELS) * (n * n + nte * n)
    print(f'{tag}: exact kernels and expectations done ({time.time() - t_start:.0f}s; inversion test '
          f'{1e6 * t_fid / n_pairs:.1f} microseconds per pair)', flush=True)

    # ---- kernel summaries (aggregates)
    for bi, beta in enumerate(BETAS):
        K0 = fid_tr[bi, 'noiseless']
        f0 = {k: L.features(*loc_tr[bi, 'noiseless'], k) for k in ('p1', 'p2')}
        for lv in LEVELS:
            K = fid_tr[bi, lv]
            E1, E2 = loc_tr[bi, lv]
            f2 = L.features(E1, E2, 'p2')
            one, conn = f2[:, :3 * q], f2[:, 3 * q:]
            se1 = np.sqrt(np.clip(1.0 - E1 ** 2, 0.0, None) / SHOTS)
            kr = {**common, 'beta': beta, 'level': lv,
                  'fid_offdiag_mean': float(K[off].mean()), 'fid_offdiag_sd': float(K[off].std()),
                  'fid_offdiag_median': float(np.median(K[off])), 'fid_diag_mean': float(np.diag(K).mean()),
                  'fid_share_below_one_count': float((K[off] < 1.0 / SHOTS).mean()),
                  'fid_shot_se_mean': float(np.sqrt(np.clip(K[off] * (1 - K[off]), 0, None) / SHOTS).mean()),
                  'one_body_sd_over_rows': float(one.std(axis=0).mean()),
                  'connected_sd_over_rows': float(conn.std(axis=0).mean()),
                  'connected_mean_abs': float(np.abs(conn).mean()),
                  'one_body_shot_se_mean': float(se1.mean())}
            if lv != 'noiseless':
                x, yv = K0[off], K[off]
                sl, ic = np.polyfit(x, yv, 1)
                kr.update({'fid_slope': float(sl), 'fid_intercept': float(ic),
                           'fid_r2': float(1.0 - np.sum((yv - (sl * x + ic)) ** 2) / np.sum((yv - yv.mean()) ** 2))})
                a0, a1 = f0['p2'][:, :3 * q].ravel(), one.ravel()
                kr['one_body_slope'] = float(a0 @ a1 / (a0 @ a0))
                c0, c1 = f0['p2'][:, 3 * q:].ravel(), conn.ravel()
                kr['connected_slope'] = float(c0 @ c1 / (c0 @ c0))
            krows.append(kr)

    # ---- quantum arms
    def rng_for(lv, rep, bi, code):
        return np.random.default_rng([RNG_ROOT, d, q, seed, LEVELS.index(lv), rep, bi, code])

    def local_draw(F, bi, lv, rep, code):
        lev = get_level(lv, q, tab)
        rng = rng_for(lv, rep, bi, code)
        E1, E2 = [], []
        for s0 in range(0, len(F), 256):
            e1, e2 = L.local_sample(L.state_chain(BETAS[bi] * F[s0:s0 + 256], lev), lev, SHOTS, rng)
            E1.append(e1)
            E2.append(e2)
        return np.concatenate(E1), np.concatenate(E2)

    def fid_cands(lv, mode, rep):
        store = {}

        def make(bi):
            def f():
                P = fid_tr[bi, lv]
                if mode == 'shots':
                    rng = rng_for(lv, rep, bi, 0)
                    Ks = np.zeros((n, n))
                    Ks[iu] = rng.binomial(SHOTS, np.clip(P[iu], 0.0, 1.0)) / float(SHOTS)
                    Ks = Ks + Ks.T - np.diag(np.diag(Ks))
                    if lv == 'noiseless':
                        np.fill_diagonal(Ks, 1.0)
                    P = Ks
                Kp, mn, nneg = psd_clip(P) if (mode == 'shots' or lv != 'noiseless') else (P, np.nan, 0)
                store[bi] = (mn, nneg)
                return Kp
            return f
        return [({'beta': BETAS[bi], 'bi': bi}, make(bi)) for bi in range(len(BETAS))], store

    def fid_test(lv, mode, rep, bi):
        P = fid_te[bi, lv]
        if mode == 'shots':
            return rng_for(lv, rep, bi, 1).binomial(SHOTS, np.clip(P, 0.0, 1.0)) / float(SHOTS)
        return P

    def proj_cands(kind, feats):
        c = []
        for bi in range(len(BETAS)):
            F = L.features(*feats[bi], kind)
            D2 = sq_dists(F, F)
            g = 1.0 / (F.shape[1] * F.var())
            for m in GMULT:
                c.append(({'beta': BETAS[bi], 'bi': bi, 'gmult': m, 'g': m * g}, (lambda D2=D2, gg=m * g: np.exp(-gg * D2))))
        return c

    def run_level(lv, mode, rep, key='ent'):
        t0 = time.time()
        src = lv if key == 'ent' else 'prod'
        suffix = '' if key == 'ent' else '_prod'
        # fidelity
        if key == 'ent':
            cands, store = fid_cands(lv, mode, rep)
        else:
            cands, store = [({'beta': BETAS[bi], 'bi': bi}, (lambda bi=bi: fid_tr[bi, 'prod'])) for bi in range(len(BETAS))], {}
        s, hp, C, K = tune(cands, ytr, folds)
        Kte = fid_test(lv, mode, rep, hp['bi']) if key == 'ent' else fid_te[hp['bi'], 'prod']
        mn, nneg = store.get(hp['bi'], (np.nan, 0))
        add('fid' + suffix, lv, mode, rep, s, hp, C, test_metrics(K, ytr, Kte, yte, C),
            {'min_eig': mn, 'n_neg_eig': nneg,
             'n_circuits': n * (n + 1) // 2 + n * nte if lv != 'noiseless' else n * (n - 1) // 2 + n * nte})
        # local observables
        if mode == 'shots':
            feats = {bi: local_draw(Ftr, bi, lv, rep, 2) for bi in range(len(BETAS))}
        else:
            feats = {bi: loc_tr[bi, src] for bi in range(len(BETAS))}
        te_cache = {}
        for kind in (('p1', 'p2') if key == 'ent' else ('p1',)):
            s, hp, C, K = tune(proj_cands(kind, feats), ytr, folds)
            bi = hp['bi']
            if bi not in te_cache:
                te_cache[bi] = local_draw(Fte, bi, lv, rep, 3) if mode == 'shots' else loc_te[bi, src]
            Kte = np.exp(-hp['g'] * sq_dists(L.features(*te_cache[bi], kind), L.features(*feats[bi], kind)))
            add(kind + suffix, lv, mode, rep, s, hp, C, test_metrics(K, ytr, Kte, yte, C), {'n_circuits': 3 * (n + nte)})
        got = {r['arm']: r['test_auc'] for r in rows[-(3 if key == 'ent' else 2):]}
        print(f'{tag} {lv} {mode} rep {rep} {key}: ' + ' '.join(f'{k} {v:.4f}' for k, v in got.items())
              + f' ({time.time() - t0:.0f}s)', flush=True)

    run_level('noiseless', 'exact', 0, key='prod')
    for lv in LEVELS:
        run_level(lv, 'exact', 0)
        for rep in range(n_rep):
            run_level(lv, 'shots', rep)

    for r in rows:
        r['total_sec'] = round(time.time() - t_start, 1)
    for df, dest in ((pd.DataFrame(krows), dest_k), (pd.DataFrame(rows), dest_m)):
        tmp = dest + f'.tmp{os.getpid()}'
        df.to_csv(tmp, index=False)
        os.replace(tmp, dest)
    print(f'{tag}: wrote {len(rows)} rows, total {time.time() - t_start:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    print(f'task={a.task} smoke={a.smoke} numpy={np.__version__} pid={os.getpid()}', flush=True)
    if not 0 <= a.task < len(DATASETS) * len(QS) * len(SEEDS):
        sys.exit(f'no task {a.task}')
    run_task(a.task, a.smoke)
