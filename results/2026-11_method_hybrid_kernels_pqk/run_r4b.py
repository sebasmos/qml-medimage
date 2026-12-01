#!/usr/bin/env python
"""
run_r4b.py -- round 4b (8 Nov 2026) of issue #60: L57b, T07b, O08b (RUNBOOK rows of the same names, written before any run). Imports run_r4 (and through it run_b) unchanged.

  python run_r4b.py compute --mode l57b --model rad-dino --q 8 --seeds 0-3
Aggregates only in the repository; per-patient test scores of T07b go to ~/orcd/pool/data_private/r4_t07b/ (outside the repository; PhysioNet DUA).
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_r4 as R  # noqa: E402
import run_b as RB  # noqa: E402
import run as s1  # noqa: E402
from qml_exact import data, kernels  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
import pqk_mps  # noqa: E402

PRIV = os.path.expanduser('~/orcd/pool/data_private')


# ============================================================================ L57b: coordinate search by cross-validated F1
def f1_search(gram_fn, Fsub, ysub, folds_sub, q):
    """Coordinate search of the per-feature scales (start 1, candidate factors {0, 0.25, 0.5, 2} of the current value, two sweeps in feature order) maximising the 5-fold CV-F1 (balanced SVC, C = 1)
    of the Gram on the subsample; a change is kept if the CV-F1 rises by more than 1e-3."""
    s = np.ones(q)
    best = s1.cv_f1(gram_fn(Fsub, s), ysub, folds_sub)
    for _ in range(2):
        for i in range(q):
            if s[i] == 0.0:
                continue
            cur, bi = s[i], None
            for f in (0.0, 0.25, 0.5, 2.0):
                s2 = s.copy(); s2[i] = cur * f
                if not s2.any():
                    continue
                a = s1.cv_f1(gram_fn(Fsub, s2), ysub, folds_sub)
                if a > best + 1e-3 and (bi is None or a > bi[0]):
                    bi = (a, s2[i])
            if bi is not None:
                best, s[i] = bi
    return s, best


def l57b_seed(model, q, seed):
    t0 = time.time()
    Ftr, Fte, ytr, yte, folds = R.prep(model, seed, q)
    common = R.common_of(model, q, seed, ytr, yte)
    sub = R.sub_index(ytr, seed)
    ysub = ytr[sub]
    fsub = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr[sub], ysub))
    rows = []
    s, a_fit = f1_search(lambda F, s_: R.fid_gram_s(F, s_, q), Ftr[sub], ysub, fsub, q)
    best = None
    for g in (1.0, 0.5, 0.25, 0.125):
        Ptr = kernels.statevectors_chunked(Ftr * (g * s)); Pte = kernels.statevectors_chunked(Fte * (g * s))
        Ktr, Kte = kernels.gram_abs2(Ptr, Ptr), kernels.gram_abs2(Pte, Ptr)
        np.fill_diagonal(Ktr, 1.0)
        sc = RB.cv_auc(Ktr, ytr, folds)
        if best is None or sc > best[0]:
            best = (sc, g, Ktr, Kte)
    rows.append(R.mkrow(common, 'fid_ard', 'quantum', s1.scale_pair(best[2], best[3]), ytr, yte, folds, {'scales': [round(float(x), 3) for x in s], 'g': best[1], 'cvf1_sub': a_fit, 'off': int((s == 0).sum())}, cv=best[0]))
    s, a_fit = f1_search(lambda F, s_: R.pqk_gram(R.bloch_s(F, s_, q)), Ftr[sub], ysub, fsub, q)
    best = None
    for g in (1.0, 0.5, 0.25, 0.125):
        Rtr, Rte = R.bloch_s(Ftr, g * s, q), R.bloch_s(Fte, g * s, q)
        for m in s1.PQK_MULTS:
            a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
            sc = RB.cv_auc(a_, ytr, folds)
            if best is None or sc > best[0]:
                best = (sc, g, m, a_, b_)
    rows.append(R.mkrow(common, 'pqk_ard', 'quantum', s1.scale_pair(best[3], best[4]), ytr, yte, folds, {'scales': [round(float(x), 3) for x in s], 'g': best[1], 'mult': best[2], 'cvf1_sub': a_fit, 'off': int((s == 0).sum())}, cv=best[0]))

    def rbf_fn(F, s_):
        D = R.euclidean_distances(F * s_, squared=True)
        return np.exp(-D / max(R.median_off(D), 1e-12))
    s, a_fit = f1_search(rbf_fn, Ftr[sub], ysub, fsub, q)
    s = s / np.sqrt(np.mean(s ** 2))
    g_ = kernels.gamma_scale(Ftr)
    best = None
    for m in [1 / 16, 0.5, 0.25, 1.0, 2.0, 4.0, 16.0, 1 / 64, 1 / 256]:
        Ktr, Kte = kernels.rbf_kernels(Ftr * s, Fte * s, m * g_)
        sc = RB.cv_auc(Ktr, ytr, folds)
        if best is None or sc > best[0]:
            best = (sc, m, Ktr, Kte)
    rows.append(R.mkrow(common, 'rbf_ard', 'classical', s1.scale_pair(best[2], best[3]), ytr, yte, folds, {'scales': [round(float(x), 3) for x in s], 'mult': best[1], 'cvf1_sub': a_fit, 'off': int((s < 1e-9).sum())}, cv=best[0]))
    print(f'{model} q={q} seed={seed} l57b ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows, []


# ============================================================================ T07b: trainable circuit, reduced design at q = 64, parameter movement logged
def spsa2(obj, th0, rng, iters=60):
    """Identical to run_r4.spsa (same gains, perturbations and candidate rule) but also returns the objective of the start and of the kept iterate."""
    th = th0.copy()
    o0 = obj(th)
    cands = [(o0, th.copy())]
    for k in range(iters):
        ak, ck = 0.2 / (k + 1) ** 0.602, 0.1 / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], size=len(th))
        g = (obj(th + ck * d) - obj(th - ck * d)) / (2 * ck) * d
        th = th + ak * g
        if (k + 1) % 10 == 0:
            cands.append((obj(th), th.copy()))
    best = max(cands, key=lambda t: t[0])
    return best[1], float(o0), float(best[0])


def sim_tools_sym(q):
    """As run_r4.sim_tools; at q > 12 the training Gram uses the symmetric half of the matrix product state Gram (same values)."""
    if q <= 12:
        return R.sim_tools(q)
    import mps_general as MG

    def gram(A, B=None):
        Ta, w = MG.build(A, 'hwe', 2, 4)
        assert w < 1e-9
        if B is None:
            return MG.fidelity_gram(Ta, Ta, symmetric=True)
        Tb, w2 = MG.build(B, 'hwe', 2, 4)
        assert w2 < 1e-9
        return MG.fidelity_gram(Ta, Tb)

    def bl(A):
        Ta, w = MG.build(A, 'hwe', 2, 4)
        assert w < 1e-9
        return MG.bloch(Ta)
    return gram, bl


def subjects_of(model, seed, yte):
    meta = pd.read_parquet(data.model_path(model, seed), columns=['subject_id', 'new_insurance_type'])
    ok = meta.new_insurance_type.notna().to_numpy()
    m = meta[ok].reset_index(drop=True)
    yall = (m.new_insurance_type.astype(str) == 'Private').astype(int).to_numpy()
    idx = np.arange(len(m))
    _, itmp, _, ytmp = train_test_split(idx, yall, test_size=0.2, stratify=yall, random_state=seed)
    _, ite, _, _ = train_test_split(itmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    assert len(ite) == len(yte) and (yall[ite] == yte).all(), 'test rows of the metadata do not match the run'
    return m.subject_id.to_numpy()[ite].astype(str)


def t07b_seed(model, q, seed):
    t0 = time.time()
    Ftr, Fte, ytr, yte, folds = R.prep(model, seed, q)
    common = R.common_of(model, q, seed, ytr, yte)
    gram, blo = sim_tools_sym(q)
    ck = os.path.join(PRIV, 'r4_t07b_ckpt', f'{model}_q{q}_s{seed}')
    os.makedirs(ck, exist_ok=True)
    sub = R.sub_index(ytr, seed, 400)
    Yc, nY = R.label_gram(ytr[sub])

    def A_of(th, F, c=1.0):
        return c * (F * th[:q] + th[q:])

    def fid_obj(th):
        return R.align(gram(A_of(th, Ftr[sub])), Yc, nY)

    def pqk_obj(th):
        return R.align(R.pqk_gram(blo(A_of(th, Ftr[sub]))), Yc, nY)
    th0 = np.concatenate([np.ones(q), np.zeros(q)])
    mov = {}
    for tag, obj, sd in (('fid', fid_obj, 6100), ('pqk', pqk_obj, 6200)):
        f = os.path.join(ck, f'th_{tag}.npz')
        if os.path.exists(f):
            z = np.load(f); th, o0, o1 = z['th'], float(z['o0']), float(z['o1'])
        else:
            th, o0, o1 = spsa2(obj, th0, np.random.RandomState(sd + seed))
            np.savez(f, th=th, o0=o0, o1=o1)
        d = th - th0
        mov[tag] = dict(th=th, norm=float(np.linalg.norm(d)), norm_s=float(np.linalg.norm(d[:q])), norm_b=float(np.linalg.norm(d[q:])), max_abs=float(np.abs(d).max()), kta_start=o0, kta_end=o1)
    rows, scores = [], {}

    def done(name):
        return os.path.join(ck, f'row_{name}.json')

    def finish(name, row, dec):
        rows.append(row); scores[name] = dec
        json.dump(dict(row=row, dec=dec.tolist()), open(done(name), 'w'))

    def reuse(name):
        if os.path.exists(done(name)):
            z = json.load(open(done(name)))
            rows.append(z['row']); scores[name] = np.array(z['dec'])
            return True
        return False

    def dec_of(K):
        return SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K[0], ytr).decision_function(K[1])

    def tune_fid(th, name, key):
        if reuse(name):
            return
        best = None
        for c in (1.0, 0.5, 0.25, 0.125):
            Ktr = gram(A_of(th, Ftr, c))
            Kte = gram(A_of(th, Fte, c), A_of(th, Ftr, c))
            np.fill_diagonal(Ktr, 1.0)
            sc = RB.cv_auc(Ktr, ytr, folds)
            if best is None or sc > best[0]:
                best = (sc, c, Ktr, Kte)
        K = s1.scale_pair(best[2], best[3])
        det = {'c': best[1]}
        if key:
            det.update({k: v for k, v in mov[key].items() if k != 'th'})
        finish(name, R.mkrow(common, name, 'quantum', K, ytr, yte, folds, det, cv=best[0]), dec_of(K))

    def tune_pqk(th, name, key):
        if reuse(name):
            return
        best = None
        for c in (1.0, 0.5, 0.25, 0.125):
            Rtr, Rte = blo(A_of(th, Ftr, c)), blo(A_of(th, Fte, c))
            for m in s1.PQK_MULTS:
                a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
                sc = RB.cv_auc(a_, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, c, m, a_, b_)
        K = s1.scale_pair(best[3], best[4])
        det = {'c': best[1], 'mult': best[2]}
        if key:
            det.update({k: v for k, v in mov[key].items() if k != 'th'})
        finish(name, R.mkrow(common, name, 'quantum', K, ytr, yte, folds, det, cv=best[0]), dec_of(K))
    tune_pqk(mov['pqk']['th'], 'pqkT', 'pqk'); tune_pqk(th0, 'pqkU', None)
    tune_fid(mov['fid']['th'], 'fidT', 'fid'); tune_fid(th0, 'fidU', None)
    os.makedirs(os.path.join(PRIV, 'r4_t07b'), exist_ok=True)
    np.savez_compressed(os.path.join(PRIV, 'r4_t07b', f'{model}_q{q}_s{seed}.npz'), y=yte, subject=subjects_of(model, seed, yte), **{'dec_' + k: v for k, v in scores.items()})
    print(f'{model} q={q} seed={seed} t07b ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f" | move fid {mov['fid']['norm']:.3f} pqk {mov['pqk']['norm']:.3f} | {time.time() - t0:.0f}s", flush=True)
    return rows, []


# ============================================================================ O08b: three-local and random Pauli observables from the matrix product state (bond dimension 2)
PAU = R.PAU
MO = [np.array([O[t, r] for r in (0, 1) for t in (0, 1)]) for O in PAU]      # M_O[(r, t)] = O[t, r]


def bsp_T(F):
    """Site tensors T[s, i, l, sigma] of the paper's circuit (amplitude = prod_i T_i[b_{i-1}, b_i], b_{-1} = 0), as in pqk_mps.py. F: (S, n) angles."""
    half = F / 2.0
    c, s = np.cos(half), np.sin(half)
    em, ep = np.exp(-1j * half), np.exp(1j * half)
    p0 = (c * em - s * ep) / np.sqrt(2.0)
    p1 = (s * em + c * ep) / np.sqrt(2.0)
    T = np.empty(F.shape + (2, 2), dtype=np.complex128)
    T[..., 0, 0] = p0 * em
    T[..., 0, 1] = p1 * ep
    T[..., 1, 0] = p1 * em
    T[..., 1, 1] = p0 * ep
    return T


def transfer(T):
    """E[a][s, i] (4 x 4, index (l, l') -> (r, r')) for the Pauli a (0 = identity) at site i: T[l, r] conj(T[l', r']) O[r', r]; plus left and right identity environments."""
    S, n = T.shape[:2]
    Bm = np.einsum('snlr,snmt->snlmrt', T, T.conj()).reshape(S, n, 4, 4)
    E = [Bm * MO[a][None, None, None, :] for a in range(4)]
    L = np.zeros((S, n + 1, 4), dtype=np.complex128); L[:, 0, 0] = 1.0
    Rr = np.ones((S, n + 1, 4), dtype=np.complex128)
    for k in range(n):
        L[:, k + 1] = np.einsum('sa,sab->sb', L[:, k], E[0][:, k])
    for k in range(n - 1, -1, -1):
        Rr[:, k] = np.einsum('sab,sb->sa', E[0][:, k], Rr[:, k + 1])
    return E, L, Rr


def window_features_mps(E, L, Rr):
    """Same features and order as run_r4.window_features: all non-identity Paulis inside a window of three adjacent qubits, each once."""
    import itertools
    S, n = L.shape[0], L.shape[1] - 1
    seen, cols = set(), []
    pats = [p for p in itertools.product(range(4), repeat=3) if any(p)]
    for i in range(n - 2):
        v1 = [np.einsum('sa,sab->sb', L[:, i], E[a][:, i]) for a in range(4)]
        v2 = [[np.einsum('sa,sab->sb', v1[a], E[b][:, i + 1]) for b in range(4)] for a in range(4)]
        for p in pats:
            key = tuple((i + j, l) for j, l in enumerate(p) if l)
            if key in seen:
                continue
            seen.add(key)
            v3 = np.einsum('sa,sab->sb', v2[p[0]][p[1]], E[p[2]][:, i + 2])
            cols.append(np.einsum('sb,sb->s', v3, Rr[:, i + 3]).real)
    return np.column_stack(cols)


def random_features_mps(E, L, Rr, seed, M=200):
    """Same 200 random Pauli strings as run_r4.random_pauli_features (same generator calls)."""
    S, n = L.shape[0], L.shape[1] - 1
    rs = np.random.RandomState(91000 + seed)
    out = np.empty((S, M))
    for j in range(M):
        w = int(rs.choice([1, 2, 3]))
        sup = sorted(rs.choice(n, w, replace=False).tolist())
        let = dict(zip(sup, rs.randint(1, 4, size=w).tolist()))
        v = L[:, sup[0]]
        for k in range(sup[0], sup[-1] + 1):
            v = np.einsum('sa,sab->sb', v, E[let.get(k, 0)][:, k])
        out[:, j] = np.einsum('sb,sb->s', v, Rr[:, sup[-1] + 1]).real
    return out


def o08b_seed(model, q, seed):
    t0 = time.time()
    Ftr, Fte, ytr, yte, folds = R.prep(model, seed, q)
    common = R.common_of(model, q, seed, ytr, yte)
    rule = 1.0 / np.sqrt(q / 16.0)
    scales = [1.0, 0.5, 0.25, 0.125, rule, 0.0625, 0.03125]
    mults = list(s1.PQK_MULTS) + [0.0625, 0.125, 8.0, 16.0]
    best = {k: None for k in ('pqk1_cv', 'pqk3_cv', 'pqkR_cv')}
    for b in scales:
        feats = {}
        feats['pqk1_cv'] = (pqk_mps.pqk_bloch_mps(b * Ftr), pqk_mps.pqk_bloch_mps(b * Fte))
        parts = []
        for F in (Ftr, Fte):
            E, L, Rr = transfer(bsp_T(b * F))
            parts.append((window_features_mps(E, L, Rr), random_features_mps(E, L, Rr, seed)))
            del E
        feats['pqk3_cv'] = (parts[0][0], parts[1][0])
        feats['pqkR_cv'] = (parts[0][1], parts[1][1])
        for name, (Rtr, Rte) in feats.items():
            for m in mults:
                a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
                sc = RB.cv_auc(a_, ytr, folds)
                if best[name] is None or sc > best[name][0]:
                    best[name] = (sc, b, m, a_, b_, Rtr.shape[1])
    rows = [R.mkrow(common, nm, 'quantum', s1.scale_pair(bt[3], bt[4]), ytr, yte, folds, {'scale': bt[1], 'mult': bt[2], 'nfeat': bt[5]}, cv=bt[0]) for nm, bt in best.items()]
    print(f'{model} q={q} seed={seed} o08b ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows, []


# ============================================================================ driver
FUN = {'l57b': l57b_seed, 't07b': t07b_seed, 'o08b': o08b_seed}


def compute(a):
    sd = a.seeds.split('-')
    seeds = list(range(int(sd[0]), int(sd[-1]) + 1))
    out = os.path.join(HERE, 'parts_' + a.mode)
    os.makedirs(out, exist_ok=True)
    for s in seeds:
        tag = f'{a.model}_q{a.q}_insurance_none_n0_d0_s{s}'
        path = os.path.join(out, f'res_{tag}.csv')
        if os.path.exists(path):
            print('already done', tag, flush=True)
            continue
        rows, _ = FUN[a.mode](a.model, a.q, s)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
    print('done', flush=True)
    sys.stdout.flush()
    os._exit(0)      # skip interpreter teardown (a worker pool of the matrix product state code aborted at exit once in round 4 after all outputs were written)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute'])
    ap.add_argument('--mode', required=True, choices=list(FUN))
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0')
    compute(ap.parse_args())
