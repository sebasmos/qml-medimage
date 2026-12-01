#!/usr/bin/env python
"""
run_l56b.py -- row L56b of RUNBOOK.md (7 Nov 2026): the PLS arm of L56 rerun fairly. Design and reading are in RUNBOOK.md (written before any run).

  (a) the supervised projection is nested in every inner CV fold (fit on the inner-training rows only);
  (b) quantum and classical kernels get the identical (angle scale, multiplier) grid and the identical C grid;
  (c) --arm null: the projection is fitted on permuted training labels (everything else unchanged);
  (d) decision scores of the main methods go to ~/orcd/pool/data_private/l56b_scores/ (outside the repository), the aggregator bootstraps patients.

  python run_l56b.py compute --arm fair --model rad-dino --q 8 --seeds 0-3
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402  (installs the worktree data_prepare_cv and the medsiglip path)
import run_b as RB  # noqa: E402
from qml_exact import data, kernels  # noqa: E402
from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.metrics.pairwise import euclidean_distances  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

PRIVATE = os.environ.get('L56B_SCORES', os.path.expanduser('~/orcd/pool/data_private/l56b_scores'))
CS = (0.1, 1.0, 10.0, 100.0)
WORKERS = RB.WORKERS


def grids(q):
    rule = 1.0 / np.sqrt(q / 16.0)
    betas = [1.0, 0.5, 0.25, 0.125, rule]
    mults = list(s1.PQK_MULTS) + [0.0625, 0.125]
    if q >= RB.LARGE_Q:
        betas += [0.0625, 0.03125]
        mults += [8.0, 16.0]
    seen, uniq = set(), []
    for b in betas:                      # q = 64: the bandwidth rule 0.5 equals a grid value, kept once
        if round(b, 6) not in seen:
            seen.add(round(b, 6)); uniq.append(b)
    return rule, uniq, mults


def project(Xfit, ypls, others):
    """StandardScaler, PLS (q components) and MinMax[-1, 1], all fitted on the fit rows only; returns the transformed fit rows and each of `others`."""
    sc = StandardScaler().fit(Xfit)
    A = sc.transform(Xfit)
    pls = PLSRegression(n_components=Q['q'], scale=False).fit(A, np.asarray(ypls, float))
    Z = pls.transform(A)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(Z)
    out = [mm.transform(pls.transform(sc.transform(O))) for O in others]
    return np.asarray(mm.transform(Z), float), [np.asarray(o, float) for o in out]


Q = {}


def half_sq(A, B=None):
    return 0.5 * euclidean_distances(A, A if B is None else B, squared=True)


def med_off(D):
    return float(np.median(D[~np.eye(len(D), dtype=bool)]))


def fid_gram(F, beta, q):
    if q <= 12:
        p = kernels.statevectors_chunked(beta * F)
        K = kernels.gram_abs2(p, p)
    else:
        K = kernels.mps_kernel(beta * F, beta * F, workers=WORKERS, round8=False)
    np.fill_diagonal(K, 1.0)
    return K


class Fold:
    """Per-fold state: the fold-wise features of ALL training rows, Bloch features and fidelity Grams per angle scale, distances."""

    def __init__(self, Xtr, ypls, tr, va, q, betas):
        Ztr, (Zva,) = project(Xtr[tr], ypls[tr], [Xtr[va]])
        F = np.zeros((len(Xtr), q))
        F[tr], F[va] = Ztr, Zva
        self.F, self.q = F, q
        self.D1 = half_sq(F)
        self.m1 = med_off(self.D1)
        self.R, self.Dq, self.mq, self.KF = {}, {}, {}, {}
        for b in betas:
            R = RB.bsp_bloch(F, b, q)
            self.R[b] = R
            self.Dq[b] = half_sq(R)
            self.mq[b] = med_off(self.Dq[b])
            self.KF[b] = fid_gram(F, b, q)

    def gram(self, fam, cfg):
        if fam == 'fid':
            return self.KF[cfg]
        b, m = cfg
        if fam == 'pqk':
            return np.exp(-m * self.Dq[b] / self.mq[b])
        return np.exp(-m * b * b * self.D1 / self.m1)


def oof_dec(folds_idx, K_of, y, C):
    o = np.zeros(len(y))
    for k, (tr, va) in enumerate(folds_idx):
        K = K_of(k)
        o[va] = SVC(kernel='precomputed', C=C, class_weight='balanced').fit(K[np.ix_(tr, tr)], y[tr]).decision_function(K[np.ix_(va, tr)])
    return o


def stage1(states, folds_idx, y, fam, cfgs):
    """pooled out-of-fold AUC at C = 1 of every setting (settings in parallel threads)."""
    def one(cfg):
        o = np.zeros(len(y))
        for k, (tr, va) in enumerate(folds_idx):
            K = states[k].gram(fam, cfg)
            o[va] = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K[np.ix_(tr, tr)], y[tr]).decision_function(K[np.ix_(va, tr)])
        return float(roc_auc_score(y, o))
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        sc = list(ex.map(one, cfgs))
    i = int(np.argmax(sc))                      # first maximum (grid order) on ties
    return cfgs[i], sc[i], sc


def stage2(states, folds_idx, y, fam, cfg):
    sc = {}
    for C in CS:
        o = oof_dec(folds_idx, lambda k: states[k].gram(fam, cfg), y, C)
        sc[C] = float(roc_auc_score(y, o))
    best = None
    for C in CS:
        if best is None or sc[C] > best[0]:
            best = (sc[C], C)
    return best[1], best[0], sc[1.0]


def auc_at(Ktr, Kte, ytr, yte, C):
    d = SVC(kernel='precomputed', C=C, class_weight='balanced').fit(Ktr, ytr).decision_function(Kte)
    return float(roc_auc_score(yte, d)), d


def subjects_of(model, seed, ytr_len, yte):
    meta = pd.read_parquet(data.model_path(model, seed), columns=['subject_id', 'new_insurance_type'])
    ok = meta.new_insurance_type.notna().to_numpy()
    m = meta[ok].reset_index(drop=True)
    yall = (m.new_insurance_type.astype(str) == 'Private').astype(int).to_numpy()
    idx = np.arange(len(m))
    _, itmp, _, ytmp = train_test_split(idx, yall, test_size=0.2, stratify=yall, random_state=seed)
    _, ite, _, _ = train_test_split(itmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    assert len(ite) == len(yte) and (yall[ite] == yte).all(), 'test rows of the metadata do not match the run'
    return m.subject_id.to_numpy()[ite].astype(str)


def one_seed(arm, model, q, seed):
    t0 = time.time()
    Q['q'] = q
    X, y = RB.load_xy(model, seed, 'insurance')
    Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, seed)
    del X
    Xtr, Xte, ytr, yte = np.asarray(Xtr), np.asarray(Xte), np.asarray(ytr).astype(int), np.asarray(yte).astype(int)
    ypls = ytr if arm == 'fair' else np.random.RandomState(91000 + seed).permutation(ytr)
    rule, betas, mults = grids(q)
    folds_idx = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xtr, ytr))
    states = [Fold(Xtr, ypls, tr, va, q, betas) for tr, va in folds_idx]
    cfg_q = [(b, m) for b in betas for m in mults]
    chosen = {}
    for fam, cfgs in (('pqk', cfg_q), ('rbf', cfg_q), ('fid', betas)):
        cfg, s1_, _ = stage1(states, folds_idx, ytr, fam, cfgs)
        C, cvC, cv1 = stage2(states, folds_idx, ytr, fam, cfg)
        chosen[fam] = dict(cfg=cfg, C=C, cv_auc=cvC, cv_auc_c1=cv1, n_settings=len(cfgs))
    del states
    # ---- final fit: projection on all training rows, test rows transformed
    Ftr, (Fte,) = project(Xtr, ypls, [Xte])
    Dtr, Dte = half_sq(Ftr), half_sq(Fte, Ftr)
    m1 = med_off(Dtr)
    b, m = chosen['rbf']['cfg']
    rbf = (np.exp(-m * b * b * Dtr / m1), np.exp(-m * b * b * Dte / m1))
    Rtr, Rte = RB.bsp_bloch(Ftr, chosen['pqk']['cfg'][0], q), RB.bsp_bloch(Fte, chosen['pqk']['cfg'][0], q)
    pqk = s1.pqk_from_bloch(Rtr, Rte, chosen['pqk']['cfg'][1])[:2]
    fidk = RB.bsp_kernel(Ftr, Fte, chosen['fid']['cfg'], q)
    common = dict(arm=arm, model=model, q=q, seed=seed, label='insurance', ntrain=len(ytr), n_test=len(yte), test_pos=int(yte.sum()))
    rows, dec = [], {}
    for name, fam, K in (('pqk_cv', 'pqk', pqk), ('rbf_cv', 'rbf', rbf), ('fid_cv', 'fid', fidk)):
        ch = chosen[fam]
        a1, _ = auc_at(K[0], K[1], ytr, yte, 1.0)
        aC, d = auc_at(K[0], K[1], ytr, yte, ch['C'])
        dec[name] = d
        rows.append({**common, 'method': name, 'family': 'single', 'auc': a1, 'auc_Ccv': aC, 'C_chosen': ch['C'], 'cv_auc': ch['cv_auc'], 'cv_auc_c1': ch['cv_auc_c1'],
                     'detail': json.dumps({'cfg': list(ch['cfg']) if isinstance(ch['cfg'], tuple) else ch['cfg'], 'n_settings': ch['n_settings']})})
    # ---- hybrid sets (alignf weights on the training Gram, C = 1)
    KC = s1.classical_kernels(Ftr, Fte)
    fid1 = RB.bsp_kernel(Ftr, Fte, 1.0, q) if chosen['fid']['cfg'] != 1.0 else fidk
    fid_exp = s1.scale_pair(*RB.exp_footing(*fid1)[:2])
    Rr_tr, Rr_te = RB.bsp_bloch(Ftr, rule, q), RB.bsp_bloch(Fte, rule, q)
    pqk_rule = s1.scale_pair(*s1.pqk_from_bloch(Rr_tr, Rr_te, 1.0)[:2])
    HB = {'fid_cv': fidk, 'fid_exp': fid_exp, 'pqk_cv': pqk, 'pqk_rule': pqk_rule, 'rbf_g0.25': KC['rbf_g0.25'], 'rbf_g1': KC['rbf_g1'], 'rbf_g4': KC['rbf_g4']}
    C7t = {'rbf_cv': rbf, **{n: KC[n] for n in ['rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian']}}
    y_pm = np.where(ytr == 1, 1.0, -1.0)
    for sname, kset in (('HB', HB), ('C7t', C7t)):
        names = list(kset)
        w = RB.alignf_weights([kset[n][0] for n in names], y_pm)
        K = RB.mix([kset[n] for n in names], w)
        a1, d = auc_at(K[0], K[1], ytr, yte, 1.0)
        dec[f'{sname}_alignf'] = d
        rows.append({**common, 'method': f'{sname}_alignf', 'family': 'set', 'auc': a1, 'auc_Ccv': np.nan, 'C_chosen': 1.0, 'cv_auc': np.nan, 'cv_auc_c1': np.nan,
                     'detail': json.dumps({n: round(float(x), 3) for n, x in zip(names, w) if x > 0.02})})
    subj = subjects_of(model, seed, len(ytr), yte)
    os.makedirs(PRIVATE, exist_ok=True)
    np.savez_compressed(os.path.join(PRIVATE, f'{arm}_{model}_q{q}_s{seed}.npz'), y=yte, subject=subj, **{'dec_' + k: v for k, v in dec.items()})
    print(f'{arm} {model} q={q} seed={seed} | ' + ' '.join(f"{r['method']}={r['auc_Ccv'] if r['auc_Ccv'] == r['auc_Ccv'] else r['auc']:.3f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    out = a.out or os.path.join(HERE, f'parts_l56b_{a.arm}')
    os.makedirs(out, exist_ok=True)
    for s in seeds:
        path = os.path.join(out, f'res_{a.arm}_{a.model}_q{a.q}_s{s}.csv')
        if os.path.exists(path):
            print('already done', path, flush=True)
            continue
        rows = one_seed(a.arm, a.model, a.q, s)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
    print('done', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--arm', required=True, choices=['fair', 'null'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--out', default='')
    compute(ap.parse_args())
