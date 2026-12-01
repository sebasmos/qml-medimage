#!/usr/bin/env python
"""
run.py -- results/2026-11_method_data_matched_entanglement (N6): entangling graph of the BSP circuit chosen from data.
Design: README.md (committed before any run).

  python run.py --index 0-59            one task = (encoder, q, seed); 2 encoders x 3 q x 10 seeds
  python run.py --model rad-dino --q 6 --seed 0 [--out parts]
  python run.py --aggregate             parts/*.csv -> all_results.csv, comparison.csv, summary.md
Only aggregates are written (no patient-level data; edge lists and metrics only).
"""
import argparse
import glob
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import rbf_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, stats, svm  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
MODEL_LIST = ['medsiglip-448-v2', 'rad-dino']
Q_LIST = [6, 8, 11]
SEEDS = list(range(10))
BETAS = [1.0, 0.5]
N_DRAWS = 5
LAMBDA_MAIN = 1e-2
FAMILIES = ['G0', 'G1', 'G2', 'G3', 'G4', 'G5']
NAMES = {'G0': 'chain', 'G1': 'data-matched tree', 'G2': 'label-matched', 'G3': 'random tree',
         'G4': 'all-to-all CX', 'G5': 'no entanglement'}


# ----------------------------------------------------------------------------- circuit
def graph_statevectors(F, cx, cz, rows=kernels.ROWS):
    """Statevectors of H; Rz(x) Ry(x); [CX list in order]; [CZ list]; Rz(x).  Same conventions as
    kernels.bsp_statevectors (qubit 0 = most significant index); only the entangling part differs."""
    S, n = F.shape
    D = 2 ** n
    idx = np.arange(D)
    bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int64)
    perm = idx.copy()
    for c, t in cx:                                    # psi' = psi[:, src] per gate -> composed permutation
        perm = perm[idx ^ (bits[:, c] << (n - 1 - t))]
    sign = np.ones(D)
    for a, b in cz:
        sign = sign * (1.0 - 2.0 * (bits[:, a] * bits[:, b]))
    out = np.empty((S, D), dtype=np.complex128)
    for a0 in range(0, S, rows):
        half = F[a0:a0 + rows] / 2.0
        c_, s_ = np.cos(half), np.sin(half)
        e_m, e_p = np.exp(-1j * half), np.exp(1j * half)
        phi0 = (c_ * e_m - s_ * e_p) / np.sqrt(2.0)
        phi1 = (s_ * e_m + c_ * e_p) / np.sqrt(2.0)
        psi = np.ones((half.shape[0], 1), dtype=np.complex128)
        for qi in range(n):
            psi = (psi[:, :, None] * np.stack([phi0[:, qi], phi1[:, qi]], axis=1)[:, None, :]).reshape(half.shape[0], -1)
        psi = psi[:, perm] * sign[None, :]
        phase = np.exp(1j * (half @ bits.T.astype(np.float64) * 2.0 - half.sum(axis=1, keepdims=True)))
        out[a0:a0 + rows] = psi * phase
    return out


# ----------------------------------------------------------------------------- graphs
def mutual_info_label(bi, bj, y):
    """Plug-in MI (nats) between y and the joint cell of two 4-bin features."""
    cell = bi * 4 + bj
    tab = np.zeros((16, 2))
    np.add.at(tab, (cell, y), 1.0)
    p = tab / tab.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (px @ py)[nz])))


def weights_g1(z, y):
    n = z.shape[1]
    rho = np.abs(np.atleast_2d(spearmanr(z ** 2).correlation))
    qs = np.quantile(z, [0.25, 0.5, 0.75], axis=0)
    B = np.stack([np.digitize(z[:, i], qs[:, i]) for i in range(n)], axis=1)
    W = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        W[i, j] = W[j, i] = rho[i, j] + mutual_info_label(B[:, i], B[:, j], y)
    return W


def weights_g2(z, y):
    n = z.shape[1]
    W = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        W[i, j] = W[j, i] = abs(np.corrcoef(z[:, i] * z[:, j], y)[0, 1])
    return W


def max_spanning_tree(W):
    """Prim; ties broken by lowest (tree node, new node) in scan order."""
    n = W.shape[0]
    in_t, edges = [0], []
    while len(in_t) < n:
        best, be = -np.inf, None
        for i in in_t:
            for j in range(n):
                if j not in in_t and W[i, j] > best + 1e-15:
                    best, be = W[i, j], (i, j)
        edges.append(be)
        in_t.append(be[1])
    return edges


def bfs_order(edges, n, root=0):
    """Edges of a tree as (parent, child) in breadth-first order from `root` (neighbours ascending)."""
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen, queue, out = {root}, [root], []
    while queue:
        u = queue.pop(0)
        for v in sorted(adj[u]):
            if v not in seen:
                seen.add(v)
                out.append((u, v))
                queue.append(v)
    return out


def random_tree(n, rng):
    """Uniform random labelled tree by a random Prufer sequence."""
    seq = rng.randint(0, n, n - 2)
    deg = np.ones(n, dtype=int)
    for s in seq:
        deg[s] += 1
    edges = []
    for s in seq:
        leaf = int(np.where(deg == 1)[0][0])
        edges.append((leaf, int(s)))
        deg[leaf] -= 1
        deg[s] -= 1
    rest = np.where(deg == 1)[0]
    edges.append((int(rest[0]), int(rest[1])))
    return edges


def make_graphs(F_tr, y_tr, q, seed):
    """[(family, draw, cx_list, cz_list)] -- weights from the TRAINING split only."""
    z = F_tr - F_tr.mean(axis=0)
    graphs = [('G0', 0, [(i, i + 1) for i in range(q - 1)], [])]
    graphs.append(('G1', 0, bfs_order(max_spanning_tree(weights_g1(z, y_tr)), q), []))
    W2 = weights_g2(z, y_tr)
    pairs = sorted(itertools.combinations(range(q), 2), key=lambda p: (-W2[p], p))[:q - 1]
    graphs.append(('G2', 0, [(int(i), int(j)) for i, j in pairs], []))
    for d in range(N_DRAWS):
        rng = np.random.RandomState(100 * seed + d)
        graphs.append(('G3', d, bfs_order(random_tree(q, rng), q), []))
    # G4: the pre-registered all-to-all CZ layer is a data-independent diagonal gate that commutes with the final Rz
    # and cancels in <psi(x)|psi(y)> (pilot: bit-identical to G5), so the maximum-entanglement control is all-to-all CX.
    graphs.append(('G4', 0, [(int(i), int(j)) for i, j in itertools.combinations(range(q), 2)], []))
    graphs.append(('G5', 0, [], []))
    return graphs


def eff_rank_from_w(w):
    w = np.clip(w, 0.0, None)
    p = w / w.sum()
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


# ----------------------------------------------------------------------------- one task
def run(model, q, seed, out_dir):
    t0 = time.time()
    X, y, classes, fname = data.load_xy_model(model, seed)
    F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
    del X
    N = len(y_tr)
    y_pm = (2 * y_tr - 1).astype(np.float64)
    lam = LAMBDA_MAIN * N

    # ---- sanity: G0 == paper circuit, G5 factorises
    for beta in BETAS:
        A = beta * F_tr[:64]
        d = np.abs(graph_statevectors(A, [(i, i + 1) for i in range(q - 1)], []) - kernels.bsp_statevectors(A)).max()
        assert d < 1e-12, f'G0 != bsp_statevectors: {d}'
    A = F_tr[:16]
    half = A / 2.0
    c_, s_ = np.cos(half), np.sin(half)
    e_m, e_p = np.exp(-1j * half), np.exp(1j * half)
    p0, p1 = (c_ * e_m - s_ * e_p) / np.sqrt(2.0) * e_m, (s_ * e_m + c_ * e_p) / np.sqrt(2.0) * e_p
    ov = np.ones((16, 16), dtype=np.complex128)
    for k in range(q):
        ov *= np.conj(p0[:, k])[:, None] * p0[:, k][None, :] + np.conj(p1[:, k])[:, None] * p1[:, k][None, :]
    psi5 = graph_statevectors(A, [], [])
    assert np.abs(np.abs(psi5.conj() @ psi5.T) ** 2 - np.abs(ov) ** 2).max() < 1e-10, 'G5 does not factorise'

    rows = []
    base = {'model': model, 'q': q, 'seed': seed, 'N': N, 'n_test': len(y_te), 'n_pos_train': int(y_tr.sum()),
            'n_pos_test': int(y_te.sum())}

    # ---- classical baselines on the same features
    gamma = 1.0 / (F_tr.shape[1] * F_tr.var())
    cls = {'lin_bal': (F_tr @ F_tr.T, F_te @ F_tr.T), 'rbf_bal': (rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma))}
    wR, VR = geometry.eigh_trace_normalised(cls['rbf_bal'][0])
    sR, _ = geometry.model_complexity(wR, VR, y_pm, lam)
    for name, (Ktr, Kte) in cls.items():
        r = svm.fit_svc(Ktr, y_tr, Kte, y_te, balanced=True)
        off = Ktr[~np.eye(N, dtype=bool)]
        rows.append({**base, 'graph': name, 'draw': 0, 'beta': np.nan, 'edges': '', 'f1': r['f1'], 'auc': r['auc'],
                     'collapse': r['collapse'], 'n_pred_pos': r['n_pred_pos'], 'offdiag_mean': float(off.mean()),
                     'eff_rank': geometry.eff_rank(Ktr), 's_rbf': sR})
    print(f'{model} q={q} seed={seed} N={N} baselines F1 lin/rbf={rows[0]["f1"]:.3f}/{rows[1]["f1"]:.3f} [{time.time()-t0:.0f}s]', flush=True)

    # ---- quantum graphs
    for fam, draw, cx, cz in make_graphs(F_tr, y_tr, q, seed):
        edges = ';'.join(f'{a}-{b}' for a, b in (cx if cx else cz)) if (cx or cz) else ''
        for beta in BETAS:
            psi_tr = graph_statevectors(beta * F_tr, cx, cz)
            psi_te = graph_statevectors(beta * F_te, cx, cz)
            Ktr = kernels.fidelity_kernel(psi_tr, psi_tr, unit_diag=True)
            Kte = kernels.fidelity_kernel(psi_te, psi_tr)
            del psi_tr, psi_te
            r = svm.fit_svc(Ktr, y_tr, Kte, y_te, balanced=True)
            wQ, VQ = geometry.eigh_trace_normalised(Ktr)
            g = geometry.geometric_difference(wR, VR, wQ, VQ, lam)
            sQ, _ = geometry.model_complexity(wQ, VQ, y_pm, lam)
            off = Ktr[~np.eye(N, dtype=bool)]
            rows.append({**base, 'graph': fam, 'draw': draw, 'beta': beta, 'edges': edges, 'f1': r['f1'], 'auc': r['auc'],
                         'collapse': r['collapse'], 'n_pred_pos': r['n_pred_pos'], 'offdiag_mean': float(off.mean()),
                         'eff_rank': eff_rank_from_w(wQ), 'g_rbf_to_q': g, 's_q': sQ, 's_rbf': sR,
                         's_ratio': sQ / sR if sR > 0 else np.nan})
            del Ktr, Kte, wQ, VQ
        print(f'  {fam} draw={draw} edges={edges} F1(b1,b.5)=' + '/'.join(f'{x["f1"]:.3f}' for x in rows[-2:]) +
              f' [{time.time()-t0:.0f}s]', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{model}_q{q}_seed{seed}.csv'), index=False)
    print(f'done {model} q={q} seed={seed} in {time.time()-t0:.0f}s', flush=True)


# ----------------------------------------------------------------------------- aggregate
def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * ps[i])
        adj[i] = min(1.0, run_max)
    return adj


def per_seed_f1(df):
    """(model, q, beta) -> {name: array over seeds 0-9}; G3 = mean over its draws; classical independent of beta."""
    out = {}
    for model in df.model.unique():
        for q in sorted(df.q.unique()):
            for beta in BETAS:
                d = df[(df.model == model) & (df.q == q)]
                t = {}
                for fam in FAMILIES:
                    s = d[(d.graph == fam) & (d.beta == beta)].groupby('seed').f1.mean()
                    t[fam] = s
                for c in ['lin_bal', 'rbf_bal']:
                    t[c] = d[d.graph == c].groupby('seed').f1.mean()
                out[(model, q, beta)] = pd.DataFrame(t)
    return out


def aggregate():
    parts = sorted(glob.glob(os.path.join(HERE, 'parts', '*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(os.path.join(HERE, 'all_results.csv'), index=False)
    tabs = per_seed_f1(df)
    comp = []
    for (model, q, beta), T in tabs.items():
        T = T.dropna()
        for ref in ['G0', 'G3', 'rbf_bal', 'lin_bal']:
            fams = [f for f in FAMILIES if f not in ('G0', ref)] if ref == 'G3' else [f for f in FAMILIES if f != 'G0'] if ref != 'G0' else [f for f in FAMILIES if f != 'G0']
            if ref == 'G0':
                fams = [f for f in FAMILIES if f != 'G0']
            res = []
            for f in fams:
                p1, p2 = stats.signflip_p(T[f], T[ref])
                w, t_, l = stats.paired_wins(T[f], T[ref])
                res.append({'model': model, 'q': q, 'beta': beta, 'family': f, 'reference': ref, 'n_seeds': len(T),
                            'mean_f1_family': T[f].mean(), 'mean_f1_ref': T[ref].mean(), 'delta': T[f].mean() - T[ref].mean(),
                            'wins': w, 'ties': t_, 'losses': l, 'p_one_sided': p1, 'p_two_sided': p2})
            for r, a in zip(res, holm([r['p_two_sided'] for r in res])):
                r['p_holm_two_sided'] = a
            comp += res
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(HERE, 'comparison.csv'), index=False)

    L = ['# N6 summary: data-matched entangling graph (aggregates only)', '',
         f'{len(parts)} task files, {len(df)} rows. Mean over data seeds 0-9 (G3: mean over 5 draws per seed). '
         'F1 = minority-class (Private) test F1, balanced SVC C=1 on raw kernels.', '']
    q_ = df[df.graph.isin(FAMILIES)]
    for beta in BETAS:
        L += [f'## Mean test F1, beta = {beta}', '', '| family | ' + ' | '.join(f'{m} q={q}' for m in MODEL_LIST for q in Q_LIST) + ' |',
              '|---|' + '---|' * (len(MODEL_LIST) * len(Q_LIST))]
        for fam in FAMILIES + ['rbf_bal', 'lin_bal']:
            cells = []
            for m in MODEL_LIST:
                for q in Q_LIST:
                    T = tabs.get((m, q, beta))
                    cells.append(f'{T[fam].mean():.3f}' if T is not None and fam in T and len(T) else 'NA')
            L.append(f'| {fam} {NAMES.get(fam, fam)} | ' + ' | '.join(cells) + ' |')
        L.append('')
    for beta in BETAS:
        L += [f'## g(RBF -> Q) / s_Q/s_RBF / effective rank / off-diagonal mean / AUC / collapses, beta = {beta}', '',
              '| family | encoder | q | g | s_Q/s_RBF | eff rank | offdiag mean | AUC | collapses |', '|---|---|---|---|---|---|---|---|---|']
        for fam in FAMILIES:
            for m in MODEL_LIST:
                for q in Q_LIST:
                    d = q_[(q_.model == m) & (q_.q == q) & (q_.graph == fam) & (q_.beta == beta)]
                    if len(d):
                        L.append(f'| {fam} | {m} | {q} | {d.g_rbf_to_q.mean():.3f} | {d.s_ratio.mean():.3f} | {d.eff_rank.mean():.1f} | '
                                 f'{d.offdiag_mean.mean():.4f} | {d.auc.mean():.3f} | {int(d.collapse.sum())}/{len(d)} |')
        L.append('')
    L += ['## Paired contrasts G1 and G2 (exact sign-flip, two-sided p; Holm over G1..G5 within reference)', '',
          '| encoder | q | beta | family | ref | mean F1 fam | mean F1 ref | delta | W/T/L | p one-sided | p two-sided | p Holm |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in comp[comp.family.isin(['G1', 'G2'])].iterrows():
        L.append(f'| {r.model} | {r.q} | {r.beta} | {r.family} | {r.reference} | {r.mean_f1_family:.4f} | {r.mean_f1_ref:.4f} | '
                 f'{r.delta:+.4f} | {r.wins}/{r.ties}/{r.losses} | {r.p_one_sided:.4f} | {r.p_two_sided:.4f} | {r.p_holm_two_sided:.4f} |')
    L += ['', '## Pre-registered criterion (G1 or G2 beats G0, G3, balanced RBF and balanced linear, Holm p < 0.05, both encoders, same q and beta)', '']
    met_any = False
    for q in Q_LIST:
        for beta in BETAS:
            for f in ['G1', 'G2']:
                ok = True
                for m in MODEL_LIST:
                    c = comp[(comp.model == m) & (comp.q == q) & (comp.beta == beta) & (comp.family == f) &
                             comp.reference.isin(['G0', 'G3', 'rbf_bal', 'lin_bal'])]
                    ok &= len(c) == 4 and bool(((c.delta > 0) & (c.p_holm_two_sided < 0.05)).all())
                met_any |= ok
                L.append(f'* q={q} beta={beta} {f}: {"MET" if ok else "not met"}')
    L += ['', f'**Overall: {"MET" if met_any else "NOT MET"}**', '']
    with open(os.path.join(HERE, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--index', type=int, help='0-59: model-major, then q, then seed')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
        sys.exit(0)
    if a.index is not None:
        per_model = len(Q_LIST) * len(SEEDS)
        a.model = MODEL_LIST[a.index // per_model]
        a.q = Q_LIST[(a.index % per_model) // len(SEEDS)]
        a.seed = SEEDS[a.index % len(SEEDS)]
    if a.model is None or a.q is None or a.seed is None:
        sys.exit('need --model --q --seed or --index')
    run(a.model, a.q, a.seed, a.out)
