#!/usr/bin/env python
"""
run_pqk2.py -- follow-up C6 of issue #60: projected quantum kernels from TWO-LOCAL observables.
Features of the projected kernel: one-qubit Pauli expectations (3 per qubit) plus nearest-neighbour two-qubit Pauli correlators
<sigma_a(k) sigma_b(k+1)>, a, b in {X, Y, Z} (9 per bond), of the paper's BSP circuit; exact statevectors, q <= 12. Median-distance gamma (and CV over
multipliers), against the one-local projected kernel and the RBF on the same split.

  python run_pqk2.py compute --model rad-dino --q 8 --seeds 0-4 --out parts_p2
  python run_pqk2.py aggregate
Version 4 (3 Nov 2026): `pqk1_cvgrid` and `pqk2_cvgrid` are tuned over the same angle-scale grid as follow-up B (scales 1, rule, 1/2, 1/4, 1/8) times the gamma multipliers; versions 1 to 3 tuned over two scales only, which
made the projected kernels look about 0.015 AUC worse against the tuned RBF than in follow-up B.
Version 3 (3 Nov 2026, after an independent review): every tuned choice (RBF width, gamma multiplier, angle scale) is made by cross-validated AUC (run_b.cv_auc) instead of CV-F1, on wider grids
(RBF widths down to 1/256 and gamma multipliers down to 1/16 of the default: with CV-AUC the old grid edges were picked in more than half of the runs).
Aggregates only.
"""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
from qml_exact import data, kernels  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

PAULI = 'XYZ'


def pauli_expect(psi, n, ops):
    """<psi| prod_k sigma_{ops[k]}(k) |psi> for a Pauli string given as {qubit: 'X'|'Y'|'Z'} (qubit 0 = most significant bit); psi (S, 2**n)."""
    D = psi.shape[1]
    idx = np.arange(D)
    mask = 0
    phase = np.ones(D, dtype=np.complex128)
    for k, p in ops.items():
        bit = (idx >> (n - 1 - k)) & 1
        if p in 'XY':
            mask |= 1 << (n - 1 - k)
        if p == 'Z':
            phase = phase * (1 - 2 * bit)
        if p == 'Y':
            phase = phase * (1j * (1 - 2 * bit))
    src = idx ^ mask
    out = phase[src][None, :] * psi[:, src]
    return np.real(np.sum(np.conj(psi) * out, axis=1))


def two_local_features(psi, n):
    cols = []
    for k in range(n - 1):
        for a in PAULI:
            for b in PAULI:
                cols.append(pauli_expect(psi, n, {k: a, k + 1: b}))
    return np.stack(cols, axis=1)


def one_seed(model, q, seed):
    t0 = time.time()
    X, y = RB.load_xy(model, seed, 'insurance')
    Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
    del X
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
    y_pm = np.where(ytr == 1, 1.0, -1.0)
    rule = 1.0 / np.sqrt(q / 16.0)
    common = dict(model=model, q=q, seed=seed, n_test=len(yte))
    rows = []

    def emit(method, K, detail=''):
        r = RB.eval_full(K[0], ytr, K[1], yte, folds, thr=True, cgrid=False)
        rows.append({**common, 'method': method, 'detail': detail, **r})

    KC = s1.classical_kernels(Ftr, Fte)
    g_ = kernels.gamma_scale(Ftr)       # version 3: two wider RBF kernels (the CV pick sat at the widest of 7 widths in 52 percent of the runs)
    for nm_, m_ in (('rbf_g1/64', 1.0 / 64), ('rbf_g1/256', 1.0 / 256)):
        KC[nm_] = s1.scale_pair(*kernels.rbf_kernels(Ftr, Fte, m_ * g_))
    emit('rbf_scale', KC['rbf_g1'])
    cache = {'cka': {}, 'cv': {}}
    RBF7 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'rbf_g16', 'rbf_g1/64', 'rbf_g1/256']
    for n_ in RBF7:
        cache['cv'][n_] = RB.cv_auc(KC[n_][0], ytr, folds)
    Ktr_, Kte_, det = s1.combine({n_: KC[n_] for n_ in RBF7}, 'cv_select', ytr, y_pm, folds, cache)
    emit('rbf_cv', (Ktr_, Kte_), det)
    best_all = {'pqk1': None, 'pqk2': None}      # version 4: the same angle-scale grid as follow-up B for the tuned kernels (`*_cvgrid`)
    for tag, beta in (('b1', 1.0), ('rule', rule), ('s0.5', 0.5), ('s0.25', 0.25), ('s0.125', 0.125)):
        ptr, pte = kernels.statevectors_chunked(beta * Ftr), kernels.statevectors_chunked(beta * Fte)
        sim = kernels.Sim(q)
        R1 = (sim.bloch(ptr), sim.bloch(pte))
        R2 = (np.hstack([R1[0], two_local_features(ptr, q)]), np.hstack([R1[1], two_local_features(pte, q)]))
        for nm, R in (('pqk1', R1), ('pqk2', R2)):
            if tag in ('b1', 'rule'):
                K = s1.scale_pair(*s1.pqk_from_bloch(*R, 1.0)[:2])
                emit(f'{nm}_{tag}_med', K)
            best = None
            for m in list(s1.PQK_MULTS) + [0.0625, 0.125]:      # gamma multipliers 1/16 ... 4
                a_, b_, g_ = s1.pqk_from_bloch(*R, m)
                sc = RB.cv_auc(a_, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, m, a_, b_)
                if best_all[nm] is None or sc > best_all[nm][0]:
                    best_all[nm] = (sc, tag, m, a_, b_)
            if tag in ('b1', 'rule'):
                emit(f'{nm}_{tag}_cv', s1.scale_pair(best[2], best[3]), f'mult={best[1]}')
    for nm in ('pqk1', 'pqk2'):
        sc_, tag_, m_, a_, b_ = best_all[nm]
        emit(f'{nm}_cvgrid', s1.scale_pair(a_, b_), f'scale={tag_};mult={m_}')
    out = {r['method']: r['auc'] for r in rows}
    print(f'{model} q={q} seed={seed} AUC | ' + ' '.join(f'{k}={v:.3f}' for k, v in out.items() if k in ('rbf_cv', 'pqk1_cvgrid', 'pqk2_cvgrid', 'pqk2_rule_med')) + f' | {time.time() - t0:.0f}s', flush=True)
    return rows


def compute(a):
    sd = a.seeds.split('-')
    os.makedirs(a.out, exist_ok=True)
    for s in range(int(sd[0]), int(sd[-1]) + 1):
        f = os.path.join(a.out, f'p2_{a.model}_q{a.q}_s{s}.csv')
        if os.path.exists(f):
            continue
        pd.DataFrame(one_seed(a.model, a.q, s)).to_csv(f, index=False)


def aggregate(a):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.out, 'p2_*.csv')))], ignore_index=True)
    rng = np.random.RandomState(3)
    L = ['# Follow-up C6: projected kernels from two-local observables', '',
         'Nearest-neighbour Pauli correlators (9 per bond) added to the one-qubit Pauli expectations; BSP circuit, exact statevectors, q = 4, 8, 12, insurance label. Contrasts are per-seed means over the q cells, 90 percent bootstrap CI, exact sign-flip.', '']
    rows = []
    for model in sorted(res.model.unique()):
        g = res[res.model == model]
        for a_, b_ in (('pqk2_rule_med', 'pqk1_rule_med'), ('pqk2_b1_med', 'pqk1_b1_med'), ('pqk2_rule_cv', 'pqk1_rule_cv'), ('pqk2_cvgrid', 'pqk1_cvgrid'), ('pqk2_cvgrid', 'rbf_cv'), ('pqk1_cvgrid', 'rbf_cv'),
                   ('pqk2_rule_cv', 'rbf_cv'), ('pqk2_rule_med', 'rbf_cv'), ('pqk1_rule_cv', 'rbf_cv')):
            for metric in ('f1', 'auc', 'f1_cvthr'):
                d = {}
                for q, gq in g.groupby('q'):
                    piv = gq.pivot_table(index='seed', columns='method', values=metric)
                    for s, v in (piv[a_] - piv[b_]).dropna().items():
                        d.setdefault(s, []).append(v)
                dd = np.array([np.mean(v) for _, v in sorted(d.items())])
                if len(dd) < 3:
                    continue
                lo, hi = np.percentile(dd[rng.randint(0, len(dd), size=(5000, len(dd)))].mean(axis=1), [5, 95])
                m = len(dd); obs = abs(dd.mean()); hits = 0
                for st in range(0, 2 ** m, 2 ** 17):
                    idx = np.arange(st, min(st + 2 ** 17, 2 ** m))
                    sg = (((idx[:, None] >> np.arange(m)) & 1) * 2 - 1).astype(np.int8)
                    hits += int((np.abs((sg * dd).mean(axis=1)) >= obs - 1e-15).sum())
                rows.append(dict(model=model, a=a_, b=b_, metric=metric, n_seeds=m, mean_delta=dd.mean(), lo90=lo, hi90=hi, wins=int((dd > 0).sum()), p=hits / 2 ** m))
    t = pd.DataFrame(rows)
    order = np.argsort(t.p.values)
    adj, run = np.empty(len(t)), 0.0
    for rank, i in enumerate(order):                   # Holm over all contrasts of this table
        run = max(run, (len(t) - rank) * t.p.values[i]); adj[i] = min(run, 1.0)
    t['p_holm'] = adj
    t.to_csv(os.path.join(HERE, 'p2_contrasts.csv'), index=False)
    L += [f'p is the exact paired sign-flip p-value (smallest possible {2 / 2 ** 20:.1e} with 20 seeds); p_holm is Holm-adjusted over the {len(t)} contrasts of this table.', '']
    L += ['| a | b | metric | encoder | seeds | mean delta | 90% CI | wins | p | p_holm |', '|---|---|---|---|---|---|---|---|---|---|']
    L += [f'| {r.a} | {r.b} | {r.metric} | {r.model} | {r.n_seeds} | {r.mean_delta:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {r.wins}/{r.n_seeds} | {r.p:.4f} | {r.p_holm:.4f} |' for _, r in t.iterrows()]
    m = res.groupby(['model', 'q', 'method'])[['f1', 'auc', 'f1_cvthr']].mean().round(4).reset_index()
    L += ['', '## Mean metrics per cell', '', '| encoder | q | method | F1 | AUC | F1 at CV threshold |', '|---|---|---|---|---|---|']
    L += [f'| {r.model} | {r.q} | {r.method} | {r.f1:.4f} | {r.auc:.4f} | {r.f1_cvthr:.4f} |' for _, r in m.iterrows()]
    open(os.path.join(HERE, 'p2_summary.md'), 'w').write('\n'.join(L))
    print('wrote p2_summary.md,', len(res), 'rows')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seeds', default='0-1')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_p2'))
    a = ap.parse_args()
    compute(a) if a.cmd == 'compute' else aggregate(a)
