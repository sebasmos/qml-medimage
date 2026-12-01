#!/usr/bin/env python
"""
run.py -- results/2026-11_method_reopen_dead_ends (idea N1, Table 14).
Re-opens experiments the draft repo closed as "no benefit" while the pipeline had a train/test kernel-scale
fault and an unweighted baseline: #8 bandwidth, #12 data re-uploading, #13 projected kernel (Z-only,
gamma grid), #16 3-DOF circuit; plus a NEW dense encoding (2 features per qubit).  All kernels RAW (unit
diagonal, no trace normalisation), SVC C=1 class_weight=balanced.  Through qml_exact.

  compute    python run.py compute --model medsiglip-448-v2 --q 4 --seeds 0-9 [--out parts]
  aggregate  python run.py aggregate
  check      python run.py check      (circuit validation against qiskit + bsp identity)

Variants (m = feature multiplier; PCA to m*q features; q = qubits):
  m=1: bsp_b1 (reference, step 4 qsvm_bal), bsp_b{0.25,0.5,1.5,2} (#8: angle scale beta), bsp_r2, bsp_r3 (#12),
       projZ_g{0.5,1,2,5,10} (#13: RBF over the q Pauli-Z expectations of the BSP state, gamma grid),
       projZ_cv (gamma picked by 5-fold CV F1 on the train split only).
  m=2: dense      Ry(x_2i) Rz(x_2i+1) per qubit, CX chain (NEW; no H, no trailing Rz).
  m=3: three_dof  H; Rz(x_i), Ry(x_{i+q}) ; CX chain ; Rz(x_{i+2q})  (qve/core.py::make_bsp_3dof; needs 3q features).
Each m also gets balanced linear SVC and balanced RBF SVC (gamma=scale), C=1, on the SAME m*q features.
Geometry (train rows): g(RBF->Q) at lambda = 1e-2 N, s_Q, s_RBF, effective rank.
"""
import argparse
import glob
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, stats, svm, geometry  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 8]
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

BETAS = [0.25, 0.5, 1.5, 2.0]
GAMMAS_OLD = [0.5, 1.0, 2.0, 5.0, 10.0]                       # grid of the closed plan.md #13
GAMMAS = GAMMAS_OLD + [20.0, 50.0, 100.0, 200.0]             # extended: Z features have small range
LAM_REL = 1e-2
EXPERIMENT = {'bsp_b1': 'ref', 'bsp_b0.25': '#8', 'bsp_b0.5': '#8', 'bsp_b1.5': '#8', 'bsp_b2': '#8',
              'bsp_r2': '#12', 'bsp_r3': '#12', 'projZ_cv': '#13', 'projZ_cv_old': '#13', 'proj_bloch_med': '#13', 'dense': 'N1-dense', 'three_dof': '#16'}
for _g in GAMMAS:
    EXPERIMENT[f'projZ_g{_g:g}'] = '#13'


# ----------------------------------------------------------------------------- circuits
def sv_custom(sim, A, kind, rows=kernels.ROWS):
    S, n = A.shape[0], sim.n
    psi_all = np.empty((S, sim.D), dtype=np.complex128)
    for a in range(0, S, rows):
        B = A[a:a + rows]
        psi = sim.zero(len(B))
        if kind == 'dense':
            for k in range(n):
                psi = sim.apply_1q(psi, k, sim.ry(B[:, 2 * k]))
                psi = sim.apply_1q(psi, k, sim.rz(B[:, 2 * k + 1]))
            for i in range(n - 1):
                psi = sim.cx(psi, i, i + 1)
        elif kind == 'three_dof':
            psi = sim.h_all(psi)
            for k in range(n):
                psi = sim.apply_1q(psi, k, sim.rz(B[:, k]))
                psi = sim.apply_1q(psi, k, sim.ry(B[:, k + n]))
            for i in range(n - 1):
                psi = sim.cx(psi, i, i + 1)
            for k in range(n):
                psi = sim.apply_1q(psi, k, sim.rz(B[:, k + 2 * n]))
        else:
            raise ValueError(kind)
        psi_all[a:a + rows] = psi
    return psi_all


def custom_kernels(kind, Ftr, Fte, q):
    sim = kernels.Sim(q)
    ptr, pte = sv_custom(sim, Ftr, kind), sv_custom(sim, Fte, kind)
    return kernels.fidelity_kernel(ptr, ptr, unit_diag=True), kernels.fidelity_kernel(pte, ptr)


def z_features(A):
    """Pauli-Z expectations of the BSP state (beta = 1), shape (S, q)."""
    n = A.shape[1]
    bits = ((np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.float64)
    out = []
    for a in range(0, len(A), kernels.ROWS):
        psi = kernels.bsp_statevectors(A[a:a + kernels.ROWS])
        out.append((np.abs(psi) ** 2) @ (1.0 - 2.0 * bits))
    return np.concatenate(out)


def rbf_pair(Ztr, Zte, gamma):
    from sklearn.metrics.pairwise import rbf_kernel
    Ktr = rbf_kernel(Ztr, gamma=gamma)
    np.fill_diagonal(Ktr, 1.0)
    return Ktr, rbf_kernel(Zte, Ztr, gamma=gamma)


# ----------------------------------------------------------------------------- evaluation
def feat_eval(kernel, Ftr, ytr, Fte, yte, seed):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.svm import SVC
    clf = SVC(kernel=kernel, C=1.0, gamma='scale', class_weight='balanced', random_state=seed).fit(Ftr, ytr)
    pred, dec = clf.predict(Fte), clf.decision_function(Fte)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_acc': float(accuracy_score(yte, pred)), 'test_auc': float(roc_auc_score(yte, dec)),
            'collapse': int(pred.sum() == 0 or f1 == 0.0), 'n_pred_pos': int(pred.sum())}


def geom(Ktr, eigR, ytr_pm):
    w, V = geometry.eigh_trace_normalised(Ktr)
    N = len(w)
    lam = LAM_REL * N
    wR, VR = eigR
    ww = np.clip(w, 0, None)
    p = ww / ww.sum()
    p = p[p > 1e-15]
    sQ, _ = geometry.model_complexity(w, V, ytr_pm, lam)
    sR, _ = geometry.model_complexity(wR, VR, ytr_pm, lam)
    return {'g_rbf_to_q': geometry.geometric_difference(wR, VR, w, V, lam), 's_q': sQ, 's_rbf': sR,
            'sq_over_srbf': sQ / sR if sR > 0 else np.nan, 'eff_rank': float(np.exp(-np.sum(p * np.log(p))))}


def proj_cv_gamma(Ztr, ytr, seed, grid=None):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    grid = grid or GAMMAS
    best, bestg = -1, grid[0]
    for g in grid:
        K, _ = rbf_pair(Ztr, Ztr[:1], g)
        sc = []
        for a, b in cv.split(Ztr, ytr):
            clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K[np.ix_(a, a)], ytr[a])
            sc.append(f1_score(ytr[b], clf.predict(K[np.ix_(b, a)]), pos_label=1, zero_division=0))
        if np.mean(sc) > best:
            best, bestg = float(np.mean(sc)), g
    return bestg


def run_cell(model, q, seeds, out_dir):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        for m in (1, 2, 3):
            nf = m * q
            Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, nf, seed)
            ytr_pm = 2.0 * ytr - 1.0
            common = {'model': model, 'q': q, 'n_feat': nf, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte)}
            Kr_tr, Kr_te = kernels.rbf_kernels(Ftr, Fte, kernels.gamma_scale(Ftr))
            eigR = geometry.eigh_trace_normalised(Kr_tr)
            for kn, kk in [('svm_linear_bal', 'linear'), ('svm_rbf_bal', 'rbf')]:
                rows.append({**common, 'variant': kn, 'experiment': 'baseline',
                             **feat_eval(kk, Ftr, ytr, Fte, yte, seed)})

            def add(name, Ktr, Kte, extra=None):
                r = svm.fit_eval_raw(Ktr, ytr, Kte, yte, 'balanced')
                keep = {k: r[k] for k in ('test_f1', 'test_acc', 'test_auc', 'collapse', 'n_pred_pos', 'n_sv', 'train_f1')}
                off = float((Ktr.sum() - np.trace(Ktr)) / (len(Ktr) * (len(Ktr) - 1)))
                rows.append({**common, 'variant': name, 'experiment': EXPERIMENT[name], **keep,
                             **geom(Ktr, eigR, ytr_pm), **(extra or {}), 'offdiag_mean': off})

            if m == 1:
                Ktr, Kte = kernels.quantum_kernels(Ftr, Fte, 1.0)
                add('bsp_b1', Ktr, Kte)
                for b in BETAS:
                    Ktr, Kte = kernels.quantum_kernels(Ftr, Fte, b)
                    add(f'bsp_b{b:g}', Ktr, Kte)
                for r_ in (2, 3):
                    Ktr, Kte, _ = kernels.featuremap_kernels(kernels.variant_by_name(f'bsp_r{r_}'), Ftr, Fte)
                    add(f'bsp_r{r_}', Ktr, Kte)
                Ztr, Zte = z_features(Ftr), z_features(Fte)
                for g in GAMMAS:
                    Ktr, Kte = rbf_pair(Ztr, Zte, g)
                    add(f'projZ_g{g:g}', Ktr, Kte, {'gamma': g})
                gcv = proj_cv_gamma(Ztr, ytr, seed)
                Ktr, Kte = rbf_pair(Ztr, Zte, gcv)
                add('projZ_cv', Ktr, Kte, {'gamma': gcv})
                gold = proj_cv_gamma(Ztr, ytr, seed, GAMMAS_OLD)
                Ktr, Kte = rbf_pair(Ztr, Zte, gold)
                add('projZ_cv_old', Ktr, Kte, {'gamma': gold})
                Ktr, Kte, ex = kernels.featuremap_kernels(kernels.variant_by_name('proj_bsp'), Ftr, Fte)
                add('proj_bloch_med', Ktr, Kte, {'gamma': ex['proj_gamma']})
            elif m == 2:
                Ktr, Kte = custom_kernels('dense', Ftr, Fte, q)
                add('dense', Ktr, Kte)
            else:
                Ktr, Kte = custom_kernels('three_dof', Ftr, Fte, q)
                add('three_dof', Ktr, Kte)
            del Ktr, Kte, Kr_tr, Kr_te, eigR
        del X
        got = {(r['variant'], r['n_feat']): r['test_f1'] for r in rows if r['seed'] == seed}
        print(f'{model} q={q} seed={seed} ' + ' '.join(f'{k[0]}@{k[1]}={v:.3f}' for k, v in got.items()) +
              f' | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    pd.DataFrame(rows).to_csv(dest, index=False)
    print('wrote', dest, len(rows), flush=True)


# ----------------------------------------------------------------------------- circuit check
def check():
    rng = np.random.RandomState(0)
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    for n in (3, 4):
        sim = kernels.Sim(n)
        A = rng.uniform(-1, 1, size=(5, 3 * n))
        T = np.tile(A[:, :n], 3)
        d = np.abs(sv_custom(sim, T, 'three_dof') - kernels.bsp_statevectors(A[:, :n])).max()
        print(f'n={n} 3dof(tied)==bsp max|d|={d:.2e}')
        for kind, na in (('dense', 2 * n), ('three_dof', 3 * n)):
            B = A[:, :na]
            mine = sv_custom(sim, B, kind)
            worst = 0
            for s in range(len(B)):
                qc = QuantumCircuit(n)
                if kind == 'dense':
                    for k in range(n):
                        qc.ry(B[s, 2 * k], k)
                        qc.rz(B[s, 2 * k + 1], k)
                    for i in range(n - 1):
                        qc.cx(i, i + 1)
                else:
                    qc.h(range(n))
                    for k in range(n):
                        qc.rz(B[s, k], k)
                        qc.ry(B[s, k + n], k)
                    for i in range(n - 1):
                        qc.cx(i, i + 1)
                    for k in range(n):
                        qc.rz(B[s, k + 2 * n], k)
                ref = np.asarray(Statevector(qc).data.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1))
                worst = max(worst, np.abs(ref - mine[s]).max())
            print(f'n={n} {kind} vs qiskit max|d|={worst:.2e}')


# ----------------------------------------------------------------------------- aggregate
def aggregate():
    parts = sorted(glob.glob(os.path.join(HERE, 'parts', '*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(os.path.join(HERE, 'all_results.csv'), index=False)
    out = []
    for (model, q), g in df.groupby(['model', 'q']):
        def piv(v, nf, col='test_f1'):
            return g[(g.variant == v) & (g.n_feat == nf)].sort_values('seed')[col].values
        for v in g.variant.unique():
            if v.startswith('svm_'):
                continue
            nf = int(g[g.variant == v].n_feat.iloc[0])
            a = piv(v, nf)
            lin, rbf, ref = piv('svm_linear_bal', nf), piv('svm_rbf_bal', nf), piv('bsp_b1', q)
            sub = g[g.variant == v].sort_values('seed')
            row = {'model': model, 'q': q, 'variant': v, 'experiment': EXPERIMENT.get(v), 'n_feat': nf,
                   'n_seeds': len(a), 'f1_mean': a.mean(), 'f1_sd': a.std(ddof=1), 'auc_mean': sub.test_auc.mean(),
                   'collapse_n': int(sub.collapse.sum()), 'f1_linear_same_feat': lin.mean(),
                   'f1_rbf_same_feat': rbf.mean(), 'g_rbf_to_q': sub.g_rbf_to_q.mean(),
                   'sq_over_srbf': sub.sq_over_srbf.mean(), 'eff_rank': sub.eff_rank.mean()}
            for tag, b in (('lin', lin), ('rbf', rbf), ('bspb1', ref)):
                if tag == 'bspb1' and v == 'bsp_b1':
                    continue
                s = stats.paired_summary(a, b)
                row.update({f'd_{tag}': s['delta_mean'], f'W_{tag}': f"{s['wins']}/{s['ties']}/{s['losses']}",
                            f'p_boot_{tag}': s['p_value'], f'p_flip_{tag}': s['p_signflip_one_sided'],
                            f'ci_{tag}': f"[{s['ci_low_95']:.3f},{s['ci_high_95']:.3f}]"})
            out.append(row)
    cmp_ = pd.DataFrame(out)
    cmp_.to_csv(os.path.join(HERE, 'comparison.csv'), index=False)
    cols = ['model', 'q', 'variant', 'n_feat', 'f1_mean', 'collapse_n', 'f1_linear_same_feat', 'f1_rbf_same_feat',
            'd_lin', 'W_lin', 'p_flip_lin', 'd_rbf', 'W_rbf', 'p_flip_rbf', 'd_bspb1', 'g_rbf_to_q',
            'sq_over_srbf', 'eff_rank']
    with open(os.path.join(HERE, 'summary.md'), 'w') as f:
        f.write('# Reopened dead ends (N1): balanced SVC C=1, raw kernels, seeds 0-9, '
                'one-sided sign-flip p (H1: variant > baseline). d_bspb1 = paired delta vs bsp_b1 at q features.\n\n')
        for ex in ['ref', '#8', '#12', '#13', '#16', 'N1-dense']:
            sub = cmp_[cmp_.experiment == ex]
            if len(sub) == 0:
                continue
            f.write(f'## {ex}\n\n' + sub[cols].round(4).to_markdown(index=False) + '\n\n')
    pd.set_option('display.width', 250)
    print(cmp_[cols].round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--model')
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.cmd == 'compute':
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out)
    elif a.cmd == 'check':
        check()
    else:
        aggregate()
