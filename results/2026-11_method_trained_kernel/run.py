#!/usr/bin/env python
"""
run.py -- results/2026-11_method_trained_kernel: Method S1 (issue #58), a trained quantum kernel.

The paper's BSP circuit (H; Rz(x) Ry(x); CX chain cx(i, i+1); Rz(x)) is parametrised by
  beta_i   per-feature bandwidth: every data angle is beta_i * x_i                          (q params)
  phz_i    trainable offset added to the Rz data angle of layer 1                           (q params)
  phy_i    trainable offset added to the Ry data angle of layer 1                           (q params)
  [--layer2] w1_i, w2_i: trainable data-independent Ry(w1_i), Rz(w2_i) after the CX chain, followed by a
             second CX chain, before the final data Rz                                      (2q params)
At beta = 1, phz = phy = 0 (and no layer 2) the circuit is exactly the paper's circuit.
A trainable offset on the FINAL Rz is omitted on purpose: Rz(beta x + phi) = Rz(phi) Rz(beta x) and the
data-independent Rz(phi) is a trailing unitary, which leaves every fidelity |<psi(x)|psi(y)>|^2 unchanged.
(For the same reason no trainable layer can be placed after the last data-dependent gate.)

theta is trained on the TRAINING split only, by maximising the centred kernel-target alignment
(Cortes et al. 2012) of K_theta(train subsample) with y y^T, y in {-1, +1}: Adam in torch (complex64 exact
statevectors, reimplemented from qml_exact.kernels.bsp_statevectors for autodiff), 300 steps, 500 random
training rows per step, learning rate chosen from {0.01, 0.03, 0.1} on the validation fold (the 10 % val
split of the paper's 80/10/10) by the best validation alignment, early stopping = the theta of the best
validation alignment (evaluated every 10 steps, patience 100 steps).  The final Gram is computed in
complex128 for all 1,896 training rows, raw (8 dp, unit diagonal on train, no normalisation), then the
balanced SVC (qml_exact.svm.fit_balanced_precomputed).

  compute   python run.py compute --model medsiglip-v2 --q 8 --seeds 0-9 [--null] [--layer2] [--out parts]
  validate  python run.py validate            torch kernel at theta = default vs qml_exact.kernels.quantum_kernel
  aggregate python run.py aggregate
"""
import argparse
import glob
import importlib.util
import os
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, stats, svm  # noqa: E402

data.MODELS['medsiglip-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
MODELS = ['medsiglip-v2', 'rad-dino']
QS = [4, 8, 11, 16]

# seeded PCA from THIS worktree's qve/process.py
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

BASELINE_CSV = os.path.join(_REPO, "results/2026-11_rerun_v2/all_results.csv")
BASE_CLF = ['qsvm_bal', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
LRS = [0.01, 0.03, 0.1]
STEPS, SUB, EVAL_EVERY, PATIENCE = 300, 500, 10, 100
LAMBDA_REL = 1e-2


# ----------------------------------------------------------------------------- features with a validation block
def prep3(X, y, q, seed):
    """Paper split and preprocessing (identical to data.split_and_prepare for train/test) plus the
    validation block transformed with the same fitted scalers (MinMax is fitted on train + test only,
    exactly as in qve/process.py::data_prepare_cv, so the validation rows never influence the features)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    Xtr, ytr, Xva, yva, Xte, yte = data.split_like_qsvm(X, y, seed)
    std = StandardScaler().fit(Xtr)
    A, B, C = std.transform(Xtr), std.transform(Xva), std.transform(Xte)
    pca = PCA(n_components=q, svd_solver='full', random_state=0).fit(A)
    A, B, C = pca.transform(A), pca.transform(B), pca.transform(C)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(A, C, axis=0))
    Ftr, Fva, Fte = (np.asarray(mm.transform(M), dtype=np.float64) for M in (A, B, C))
    Ftr0, Fte0, ytr0, yte0 = data.split_and_prepare(X, y, q, seed)
    assert np.allclose(Ftr, Ftr0, atol=1e-9) and np.allclose(Fte, Fte0, atol=1e-9)
    assert (np.asarray(ytr) == ytr0).all() and (np.asarray(yte) == yte0).all()
    return Ftr, Fva, Fte, np.asarray(ytr), np.asarray(yva), np.asarray(yte)


# ----------------------------------------------------------------------------- torch circuit
class Circuit:
    """Parametrised BSP statevectors, qubit 0 = most significant index (same as bsp_statevectors)."""

    def __init__(self, n, layer2=False):
        self.n, self.D, self.layer2 = n, 2 ** n, layer2
        idx = np.arange(self.D)
        bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int64)
        src_bits = bits.copy()
        src_bits[:, 1:] = bits[:, 1:] ^ bits[:, :-1]          # CX chain cx(i, i+1), i = 0..n-2 (prefix xor)
        self.src = torch.from_numpy((src_bits * (1 << (n - 1 - np.arange(n)))[None, :]).sum(axis=1))
        self.bits = torch.from_numpy(bits.astype(np.float64))

    def init_params(self, dtype=torch.float32):
        n = self.n
        p = {'beta': torch.ones(n, dtype=dtype), 'phz': torch.zeros(n, dtype=dtype), 'phy': torch.zeros(n, dtype=dtype)}
        if self.layer2:
            p['w1'] = torch.zeros(n, dtype=dtype)
            p['w2'] = torch.zeros(n, dtype=dtype)
        return p

    def _1q(self, psi, q, u):
        """psi (S, D); u (2, 2) complex matrix acting on qubit q."""
        S = psi.shape[0]
        p = psi.reshape(S, 2 ** q, 2, 2 ** (self.n - 1 - q))
        out = torch.einsum('ab,sxby->sxay', u, p)
        return out.reshape(S, self.D)

    def states(self, F, p, cdtype):
        fdtype = torch.float32 if cdtype == torch.complex64 else torch.float64
        a = F.to(fdtype) * p['beta'].to(fdtype)
        hz, hy, hf = (a + p['phz'].to(fdtype)) / 2.0, (a + p['phy'].to(fdtype)) / 2.0, a / 2.0
        c, s = torch.cos(hy), torch.sin(hy)
        e_m, e_p = torch.exp(-1j * hz.to(cdtype)), torch.exp(1j * hz.to(cdtype))
        r2 = 2.0 ** 0.5
        phi0 = (c * e_m - s * e_p) / r2
        phi1 = (s * e_m + c * e_p) / r2
        S = F.shape[0]
        psi = torch.ones((S, 1), dtype=cdtype)
        for qi in range(self.n):
            ph = torch.stack([phi0[:, qi], phi1[:, qi]], dim=1)
            psi = (psi[:, :, None] * ph[:, None, :]).reshape(S, -1)
        psi = psi[:, self.src]
        if self.layer2:
            for qi in range(self.n):
                w1, w2 = p['w1'][qi].to(fdtype), p['w2'][qi].to(fdtype)
                cy, sy = torch.cos(w1 / 2), torch.sin(w1 / 2)
                ry = torch.stack([torch.stack([cy, -sy]), torch.stack([sy, cy])]).to(cdtype)
                z = torch.zeros((), dtype=fdtype)
                rz = torch.stack([torch.stack([torch.exp(-0.5j * w2.to(cdtype)), z.to(cdtype)]),
                                  torch.stack([z.to(cdtype), torch.exp(0.5j * w2.to(cdtype))])])
                psi = self._1q(psi, qi, rz @ ry)
            psi = psi[:, self.src]
        bits = self.bits.to(fdtype)
        phase = torch.exp(1j * (hf @ bits.T * 2.0 - hf.sum(dim=1, keepdim=True)).to(cdtype))
        return psi * phase

    @staticmethod
    def gram(pa, pb):
        g = pa @ pb.conj().T
        return g.real ** 2 + g.imag ** 2


def centred_alignment_t(K, y):
    """Centred KTA (Cortes et al. 2012) of K with y y^T, y in {-1, +1} (torch, differentiable)."""
    yc = y - y.mean()
    Kc = K - K.mean(dim=0, keepdim=True) - K.mean(dim=1, keepdim=True) + K.mean()
    return (yc @ Kc @ yc) / (torch.linalg.matrix_norm(Kc) * (yc @ yc))


def centred_alignment_np(K, y_pm):
    """Same quantity in numpy (qml_exact.geometry.kta_and_label_variance's first output, without the eigh)."""
    yc = y_pm - y_pm.mean()
    Kc = geometry.centre(K)
    return float(yc @ Kc @ yc) / (np.linalg.norm(Kc) * float(yc @ yc))


def train_theta(circ, Ftr, y_tr_pm, Fva, y_va_pm, lr, seed):
    """Adam on -KTA of 500-row training subsamples; returns the best-validation theta and the history."""
    p = {k: v.clone().requires_grad_(True) for k, v in circ.init_params().items()}
    opt = torch.optim.Adam(list(p.values()), lr=lr)
    Ft = torch.from_numpy(Ftr).float()
    yt = torch.from_numpy(y_tr_pm).float()
    Fv = torch.from_numpy(Fva).float()
    yv = torch.from_numpy(y_va_pm).float()
    rng = np.random.RandomState(seed)               # same subsample sequence for every learning rate

    def val_align():
        with torch.no_grad():
            pv = circ.states(Fv, p, torch.complex64)
            return float(centred_alignment_t(circ.gram(pv, pv), yv))

    hist = [(0, np.nan, val_align())]
    best_v, best_step = hist[0][2], 0
    best_p = {k: v.detach().clone() for k, v in p.items()}
    t0 = time.time()
    last_improve = 0
    step = 0
    for step in range(1, STEPS + 1):
        idx = torch.from_numpy(np.sort(rng.choice(len(Ftr), size=SUB, replace=False)))
        opt.zero_grad()
        ps = circ.states(Ft[idx], p, torch.complex64)
        loss = -centred_alignment_t(circ.gram(ps, ps), yt[idx])
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0:
            v = val_align()
            hist.append((step, -float(loss), v))
            if step % 50 == 0 or step == EVAL_EVERY:
                print(f"    lr={lr} step {step} train-sub KTA {-float(loss):.4f} val KTA {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if v > best_v:
                best_v, best_step, last_improve = v, step, step
                best_p = {k: x.detach().clone() for k, x in p.items()}
            elif step - last_improve >= PATIENCE:
                break
    return best_p, best_v, best_step, step, hist, time.time() - t0


# ----------------------------------------------------------------------------- final kernels and diagnostics
def theta_f64(p):
    return {k: v.double() for k, v in p.items()}


def final_kernels(circ, p, Ftr, Fva, Fte):
    """complex128 train Gram (8 dp, unit diagonal), test x train (8 dp), val-val and test-test Grams (raw)."""
    p = theta_f64(p)
    with torch.no_grad():
        ptr = circ.states(torch.from_numpy(Ftr), p, torch.complex128)
        Ktr = np.round(circ.gram(ptr, ptr).numpy(), 8)
        np.fill_diagonal(Ktr, 1.0)
        pte = circ.states(torch.from_numpy(Fte), p, torch.complex128)
        Kte = np.round(circ.gram(pte, ptr).numpy(), 8)
        Ktt = circ.gram(pte, pte).numpy()
        del ptr, pte
        pva = circ.states(torch.from_numpy(Fva), p, torch.complex128)
        Kvv = circ.gram(pva, pva).numpy()
    return Ktr, Kte, Kvv, Ktt


def fit_all(Ktr, ytr, Kte, yte, seed):
    """qml_exact.svm.fit_balanced_precomputed (test metrics) + the training-set F1 of the same fitted model."""
    from sklearn.metrics import f1_score
    from sklearn.svm import SVC
    row = svm.fit_balanced_precomputed(Ktr, ytr, Kte, yte, seed)
    clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed).fit(Ktr, ytr)
    row['train_f1'] = float(f1_score(ytr, clf.predict(Ktr), pos_label=1, zero_division=0))
    return row


def kernel_block(Ktr, Kvv, Ktt, y_tr_pm, y_va_pm, y_te_pm, eigC, y_for_s, tag):
    """Diagnostics of one train Gram: centred KTA (train / val / test blocks), concentration, effective rank,
    g(RBF -> Q), g(linear -> Q) (and reverse) at lambda = 1e-2 N, s_Q, s_RBF, s_lin."""
    N = len(Ktr)
    lam = LAMBDA_REL * N
    wQ, VQ = geometry.eigh_trace_normalised(Ktr)
    out = {f'kta_train_{tag}': centred_alignment_np(Ktr, y_tr_pm),
           f'kta_val_{tag}': centred_alignment_np(Kvv, y_va_pm),
           f'kta_test_{tag}': centred_alignment_np(Ktt, y_te_pm)}
    conc = geometry.concentration(Ktr)
    out[f'offdiag_mean_{tag}'] = conc['offdiag_mean']
    out[f'offdiag_sd_{tag}'] = conc['offdiag_sd']
    out[f'eff_rank_{tag}'] = conc['eff_rank']
    for short, (wC, VC) in eigC.items():
        out[f'g_{short}_to_q_{tag}'] = geometry.geometric_difference(wC, VC, wQ, VQ, lam)
        out[f'g_q_to_{short}_{tag}'] = geometry.geometric_difference(wQ, VQ, wC, VC, lam)
    out[f's_q_{tag}'] = geometry.model_complexity(wQ, VQ, y_for_s, lam)[0]
    return out


def theta_stats(p):
    out = {}
    for k, v in p.items():
        a = v.double().numpy()
        out.update({f'{k}_mean': float(a.mean()), f'{k}_sd': float(a.std()), f'{k}_min': float(a.min()),
                    f'{k}_max': float(a.max()), f'{k}_absmean': float(np.abs(a).mean())})
    return out


# ----------------------------------------------------------------------------- one (model, q, seed) cell
def run_seed(model, q, seed, null, layer2, out_dir):
    tag = ('null' if null else 'main') + ('_l2' if layer2 else '')
    dest = os.path.join(out_dir, f'{tag}_{model}_q{q}_s{seed}.csv')
    if os.path.exists(dest):
        print(f'skip {dest}', flush=True)
        return
    t_all = time.time()
    X, y, classes, fname = data.load_xy_model(model, seed)
    Ftr, Fva, Fte, ytr, yva, yte = prep3(X, y, q, seed)
    del X
    ytr_use, yva_use = ytr, yva
    if null:                                       # permuted training AND validation labels; test labels true
        rng = np.random.RandomState(10_000 + seed)
        ytr_use, yva_use = rng.permutation(ytr), rng.permutation(yva)
    pm = lambda v: 2.0 * v.astype(np.float64) - 1.0
    circ = Circuit(q, layer2=layer2)

    # ---- learning-rate selection on the validation fold
    runs = {}
    for lr in LRS:
        bp, bv, bs, ns, hist, sec = train_theta(circ, Ftr, pm(ytr_use), Fva, pm(yva_use), lr, seed)
        runs[lr] = (bp, bv, bs, ns, hist, sec)
        print(f'  {model} q={q} s={seed} lr={lr}: best val KTA {bv:.4f} @ step {bs} (ran {ns}, {sec:.0f}s)', flush=True)
    lr_sel = max(LRS, key=lambda l: runs[l][1])
    p, best_val, best_step, steps_run, hist, _ = runs[lr_sel]
    train_sec = sum(r[5] for r in runs.values())
    val_kta_default = runs[lr_sel][4][0][2]

    # ---- kernels: untrained (theta = default) and trained, both from the torch circuit (complex128)
    p0 = {k: v.clone() for k, v in circ.init_params().items()}
    K0tr, K0te, K0vv, K0tt = final_kernels(circ, p0, Ftr, Fva, Fte)
    K1tr, K1te, K1vv, K1tt = final_kernels(circ, p, Ftr, Fva, Fte)
    r0 = fit_all(K0tr, ytr_use, K0te, yte, seed)
    r1 = fit_all(K1tr, ytr_use, K1te, yte, seed)

    # ---- classical kernels for g (RBF gamma = scale, linear), eigendecompositions once
    gam = kernels.gamma_scale(Ftr)
    Krbf = kernels.rbf_kernels(Ftr, Fte, gam)[0]
    Klin = Ftr @ Ftr.T
    eigC = {'rbf': geometry.eigh_trace_normalised(Krbf), 'lin': geometry.eigh_trace_normalised(Klin)}
    ypm_tr, ypm_va, ypm_te = pm(ytr_use), pm(yva_use), pm(yte)
    lam = LAMBDA_REL * len(ytr)
    diag = {}
    diag.update(kernel_block(K0tr, K0vv, K0tt, ypm_tr, ypm_va, ypm_te, eigC, ypm_tr, 'before'))
    diag.update(kernel_block(K1tr, K1vv, K1tt, ypm_tr, ypm_va, ypm_te, eigC, ypm_tr, 'after'))
    diag['s_rbf'] = geometry.model_complexity(*eigC['rbf'], ypm_tr, lam)[0]
    diag['s_lin'] = geometry.model_complexity(*eigC['lin'], ypm_tr, lam)[0]
    diag['gamma_scale'] = float(gam)

    # ---- validation of the torch kernel vs qml_exact on 300 training rows (default theta)
    sub = Ftr[:300]
    Kref = kernels.quantum_kernel(sub)
    c_paper = Circuit(q)
    with torch.no_grad():
        for nm, cd in [('c128', torch.complex128), ('c64', torch.complex64)]:
            ps = c_paper.states(torch.from_numpy(sub), c_paper.init_params(torch.float64), cd)
            Kt = c_paper.gram(ps, ps).numpy()
            np.fill_diagonal(Kt, 1.0)
            diag[f'maxdiff_vs_qml_exact_{nm}'] = float(np.abs(np.round(Kt, 8) - Kref).max()) if nm == 'c128' else float(np.abs(Kt - Kref).max())

    row = {'variant': tag, 'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_val': len(yva), 'n_test': len(yte),
           'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()), 'positive_class': classes[1], 'source_file': fname,
           'lr_selected': lr_sel, 'best_step': best_step, 'steps_run': steps_run,
           'val_kta_best_trainloop': best_val, 'val_kta_default_trainloop': val_kta_default,
           'train_sec_all_lrs': round(train_sec, 1),
           **{f'valkta_lr{l}': runs[l][1] for l in LRS},
           **{f'trained_{k}': v for k, v in r1.items()}, **{f'untrained_{k}': v for k, v in r0.items()},
           **diag, **theta_stats(p), 'total_sec': round(time.time() - t_all, 1)}
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([row]).to_csv(dest, index=False)
    print(f'{tag} {model} q={q} s={seed}: F1 untrained {r0["test_f1"]:.3f} -> trained {r1["test_f1"]:.3f} '
          f'(train F1 {r1["train_f1"]:.3f}) | KTA tr {diag["kta_train_before"]:.4f}->{diag["kta_train_after"]:.4f} '
          f'val {diag["kta_val_before"]:.4f}->{diag["kta_val_after"]:.4f} | g_rbf {diag["g_rbf_to_q_before"]:.2f}->{diag["g_rbf_to_q_after"]:.2f} '
          f'| lr {lr_sel} step {best_step} | {time.time() - t_all:.0f}s', flush=True)


def validate():
    """Torch kernel at theta = default vs qml_exact.kernels.quantum_kernel (unrounded and 8 dp)."""
    rng = np.random.RandomState(0)
    for n in [4, 8, 11]:
        F = rng.uniform(-1, 1, size=(120, n))
        Kref = kernels.quantum_kernel(F)
        circ = Circuit(n)
        for nm, cd in [('c128', torch.complex128), ('c64', torch.complex64)]:
            with torch.no_grad():
                ps = circ.states(torch.from_numpy(F), circ.init_params(torch.float64), cd)
                Kt = circ.gram(ps, ps).numpy().astype(np.float64)
            np.fill_diagonal(Kt, 1.0)
            print(f'q={n} {nm}: max|dK| vs qml_exact.quantum_kernel = {np.abs(Kt - Kref).max():.2e}', flush=True)
        # gradient sanity: finite difference of the alignment w.r.t. beta_0
        y = torch.from_numpy(np.where(rng.rand(120) > 0.5, 1.0, -1.0)).float()
        p = {k: v.clone().requires_grad_(True) for k, v in circ.init_params().items()}
        Ft = torch.from_numpy(F).float()
        ps = circ.states(Ft, p, torch.complex64)
        a = centred_alignment_t(circ.gram(ps, ps), y)
        a.backward()
        g_auto = float(p['beta'].grad[0])
        d = 1e-2
        vals = []
        for sgn in (+1, -1):
            pp = {k: v.detach().clone() for k, v in p.items()}
            pp['beta'][0] += sgn * d
            with torch.no_grad():
                pq = circ.states(torch.from_numpy(F), {k: v.double() for k, v in pp.items()}, torch.complex128)
                vals.append(float(centred_alignment_t(circ.gram(pq, pq), y.double())))
        print(f'q={n}: d align/d beta_0 autodiff {g_auto:.5f} vs central difference {(vals[0] - vals[1]) / (2 * d):.5f}', flush=True)


# ----------------------------------------------------------------------------- aggregate
def md_table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def load_parts(parts_dir, variant):
    fs = sorted(glob.glob(os.path.join(parts_dir, f'{variant}_*_q*_s*.csv')))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    return df[df.variant == variant].reset_index(drop=True) if len(df) else df  # main_* glob also matches main_l2_*


def aggregate(parts_dir, out_dir):
    main = load_parts(parts_dir, 'main')
    null = load_parts(parts_dir, 'null')
    l2 = load_parts(parts_dir, 'main_l2')
    base = pd.read_csv(BASELINE_CSV)
    base = base[base.model.isin(MODELS) & base.q.isin(QS) & base.classifier.isin(BASE_CLF)]
    # row-key check: same split sizes / class counts as the step-4 rows
    chk = base[base.classifier == 'svm_linear_bal'][['model', 'q', 'seed', 'n_train', 'n_test', 'train_pos', 'test_pos']]
    mk = main.merge(chk, on=['model', 'q', 'seed'], suffixes=('', '_base'))
    assert len(mk) == len(main), 'baseline rows missing for some cells'
    for c in ['n_train', 'n_test', 'train_pos', 'test_pos']:
        assert (mk[c] == mk[f'{c}_base']).all(), f'row key mismatch on {c}'
    # my untrained beta = 1 vs step-4 qsvm_bal
    qb = base[base.classifier == 'qsvm_bal'][['model', 'q', 'seed', 'test_f1']].rename(columns={'test_f1': 'f1_csv'})
    m2 = main.merge(qb, on=['model', 'q', 'seed'])
    untrained_check = float(np.abs(m2['untrained_test_f1'] - m2['f1_csv']).max())

    # ---- all_results.csv (long)
    def long_from(df, name_t, name_u):
        rows = []
        for r in df.itertuples():
            for nm, pre in [(name_t, 'trained'), (name_u, 'untrained')]:
                rows.append({'model': r.model, 'q': r.q, 'seed': r.seed, 'classifier': nm,
                             'test_f1': getattr(r, f'{pre}_test_f1'), 'test_accuracy': getattr(r, f'{pre}_test_accuracy'),
                             'test_auc': getattr(r, f'{pre}_auc_decision'), 'collapse': getattr(r, f'{pre}_collapse'),
                             'train_f1': getattr(r, f'{pre}_train_f1'), 'n_sv': getattr(r, f'{pre}_n_sv')})
        return pd.DataFrame(rows)
    allr = long_from(main, 'qsvm_trained', 'qsvm_untrained_b1_mine')
    b = base.rename(columns={'test_accuracy': 'test_accuracy'})[['model', 'q', 'seed', 'classifier', 'test_f1', 'test_accuracy', 'test_auc', 'collapse', 'train_f1', 'n_sv']]
    b = b.merge(main[['model', 'q', 'seed']], on=['model', 'q', 'seed'])        # only the seeds that were trained
    allr = pd.concat([allr, b], ignore_index=True).sort_values(['model', 'q', 'seed', 'classifier'])
    allr.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)

    # ---- comparison.csv: paired trained vs each reference, per (model, q) and pooled over cells
    comp = []
    refs = ['qsvm_untrained_b1_mine', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
    for (m, q), g in allr.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='classifier', values='test_f1')
        pivauc = g.pivot(index='seed', columns='classifier', values='test_auc')
        pivacc = g.pivot(index='seed', columns='classifier', values='test_accuracy')
        for rf in refs:
            a_, b_ = piv['qsvm_trained'].to_numpy(), piv[rf].to_numpy()
            s = stats.paired_summary(a_, b_)
            comp.append({'model': m, 'q': q, 'reference': rf, 'n_seeds': len(a_), 'trained_f1': a_.mean(), 'trained_sd': a_.std(ddof=1),
                         'ref_f1': b_.mean(), 'ref_sd': b_.std(ddof=1),
                         'delta_auc': float((pivauc['qsvm_trained'] - pivauc[rf]).mean()),
                         'delta_acc': float((pivacc['qsvm_trained'] - pivacc[rf]).mean()), **s})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, 'comparison.csv'), index=False)

    # ---- kernel_diagnostics.csv (wide, per seed) and per-cell means
    dcols = [c for c in main.columns if c.endswith(('_before', '_after')) or c in
             ('s_rbf', 's_lin', 'gamma_scale', 'lr_selected', 'best_step', 'steps_run', 'val_kta_best_trainloop',
              'train_sec_all_lrs', 'maxdiff_vs_qml_exact_c128', 'maxdiff_vs_qml_exact_c64') or c.startswith(('beta_', 'phz_', 'phy_', 'valkta_lr'))]
    kd = main[['model', 'q', 'seed'] + dcols]
    kd.to_csv(os.path.join(out_dir, 'kernel_diagnostics.csv'), index=False)
    if len(null):
        null.to_csv(os.path.join(out_dir, 'null_shuffled_labels.csv'), index=False)
    if len(l2):
        l2.to_csv(os.path.join(out_dir, 'ablation_layer2.csv'), index=False)
    write_summary(main, null, l2, allr, comp, untrained_check, out_dir)


def write_summary(main, null, l2, allr, comp, untrained_check, out_dir):
    L = ['# 2026-11_method_trained_kernel: summary (Method S1, issue #58)', '',
         f'{len(main)} (encoder, q, seed) runs, {main.groupby(["model", "q"]).ngroups} (encoder, q) cells. Test F1 = minority class (Private), '
         'balanced SVC C=1 on raw kernels. "trained" = alignment-trained BSP circuit; "untrained" = paper circuit (beta=1) computed here '
         f'(max |F1 - step-4 qsvm_bal| over all runs = {untrained_check:.2e}); other references from results/2026-11_rerun_v2/all_results.csv '
         '(same split and seeds, row keys checked).', '']
    cm = allr.groupby(['model', 'q', 'classifier']).agg(f1=('test_f1', 'mean'), acc=('test_accuracy', 'mean'), auc=('test_auc', 'mean'),
                                                       collapse=('collapse', 'mean'), train_f1=('train_f1', 'mean'), n=('seed', 'count')).reset_index()
    names = ['qsvm_trained', 'qsvm_untrained_b1_mine', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
    L += ['## Mean over cells', '']
    avg = cm.groupby('classifier').agg(f1=('f1', 'mean'), acc=('acc', 'mean'), auc=('auc', 'mean'), collapse=('collapse', 'mean'),
                                       train_f1=('train_f1', 'mean'), cells=('q', 'count'))
    L += [md_table(['classifier', 'F1', 'accuracy', 'AUC', 'collapse', 'train F1', 'cells'],
                   [[c, f'{avg.loc[c, "f1"]:.4f}', f'{avg.loc[c, "acc"]:.4f}', f'{avg.loc[c, "auc"]:.4f}', f'{avg.loc[c, "collapse"]:.3f}',
                     f'{avg.loc[c, "train_f1"]:.4f}', str(int(avg.loc[c, "cells"]))] for c in names if c in avg.index]), '']
    L += ['## Mean test F1 per encoder and q (accuracy, AUC in comparison.csv / all_results.csv)', '']
    rows = []
    for (m, q), g in cm.groupby(['model', 'q']):
        gi = g.set_index('classifier')
        rows.append([m, str(q), str(int(gi.loc['qsvm_trained', 'n']))] + [f'{gi.loc[c, "f1"]:.3f}' for c in names])
    L += [md_table(['encoder', 'q', 'seeds'] + names, rows), '']
    L += ['## Paired tests (trained minus reference, test F1; exact sign-flip p two-sided; wins/ties/losses over seeds)', '']
    rows = []
    for r in comp.itertuples():
        rows.append([r.model, str(r.q), r.reference, str(r.n_seeds), f'{r.delta_mean:+.3f}', f'[{r.ci_low_95:+.3f}, {r.ci_high_95:+.3f}]',
                     f'{r.wins}/{r.ties}/{r.losses}', f'{r.p_signflip_two_sided:.3f}', f'{r.delta_auc:+.3f}', f'{r.delta_acc:+.3f}'])
    L += [md_table(['encoder', 'q', 'reference', 'n', 'dF1', '95% CI', 'W/T/L', 'p', 'dAUC', 'dAcc'], rows), '']
    L += ['## Cells where trained beats / loses to the headline baselines at p < 0.05 (two-sided)', '']
    for rf in ['svm_linear_bal', 'svm_rbf_cv', 'svm_rbf_bal', 'qsvm_untrained_b1_mine', 'qsvm_bal_b0.25']:
        c = comp[comp.reference == rf]
        w = c[(c.p_signflip_two_sided < 0.05) & (c.delta_mean > 0)]
        lo = c[(c.p_signflip_two_sided < 0.05) & (c.delta_mean < 0)]
        L += [f'- vs {rf}: beats in {len(w)}/{len(c)} cells' + (' (' + ', '.join(f'{r.model} q={r.q} d={r.delta_mean:+.3f}' for r in w.itertuples()) + ')' if len(w) else '') +
              f'; loses in {len(lo)}/{len(c)}' + (' (' + ', '.join(f'{r.model} q={r.q} d={r.delta_mean:+.3f}' for r in lo.itertuples()) + ')' if len(lo) else '') +
              f'; mean delta {c.delta_mean.mean():+.4f}']
    L += ['']
    # diagnostics per cell
    L += ['## Kernel diagnostics before -> after training (mean over seeds)', '']
    g = main.groupby(['model', 'q']).mean(numeric_only=True)
    rows = []
    for (m, q), r in g.iterrows():
        rows.append([m, str(q), f'{r.g_rbf_to_q_before:.2f} -> {r.g_rbf_to_q_after:.2f}', f'{r.g_lin_to_q_before:.2f} -> {r.g_lin_to_q_after:.2f}',
                     f'{r.s_q_before / r.s_rbf:.2f} -> {r.s_q_after / r.s_rbf:.2f}', f'{r.eff_rank_before:.1f} -> {r.eff_rank_after:.1f}',
                     f'{r.offdiag_mean_before:.4f} -> {r.offdiag_mean_after:.4f}'])
    L += [md_table(['encoder', 'q', 'g(RBF->Q)', 'g(lin->Q)', 's_Q / s_RBF', 'effective rank', 'off-diag mean'], rows), '']
    L += ['## Centred KTA before -> after: train (1,896 rows), validation, test; train F1 of the SVM', '']
    rows = []
    for (m, q), r in g.iterrows():
        rows.append([m, str(q), f'{r.kta_train_before:.4f} -> {r.kta_train_after:.4f}', f'{r.kta_val_before:.4f} -> {r.kta_val_after:.4f}',
                     f'{r.kta_test_before:.4f} -> {r.kta_test_after:.4f}', f'{r.untrained_train_f1:.3f} -> {r.trained_train_f1:.3f}',
                     f'{r.best_step:.0f}', f'{r.train_sec_all_lrs:.0f}'])
    L += [md_table(['encoder', 'q', 'KTA train', 'KTA val', 'KTA test', 'train F1', 'mean best step', 'train s (3 lrs)'], rows), '']
    L += ['## Learned theta (summary over the seeds of each cell)', '']
    rows = []
    for (m, q), r in g.iterrows():
        rows.append([m, str(q), f'{r.beta_mean:.3f} (sd {r.beta_sd:.3f}, [{r.beta_min:.2f}, {r.beta_max:.2f}])',
                     f'{r.phz_absmean:.3f}', f'{r.phy_absmean:.3f}'])
    L += [md_table(['encoder', 'q', 'beta_i: mean (sd, range)', 'mean |phz|', 'mean |phy|'], rows), '']
    lr_counts = pd.crosstab([main.model, main.q], main.lr_selected).to_string()
    L += ['Selected learning rates per cell:', '```', lr_counts, '```', '']
    if len(null):
        L += ['## Shuffled-label null (training and validation labels permuted; test labels true)', '']
        pr = null.groupby(['model', 'q']).agg(f1_t=('trained_test_f1', 'mean'), f1_u=('untrained_test_f1', 'mean'), auc_t=('trained_auc_decision', 'mean'),
                                             auc_u=('untrained_auc_decision', 'mean'), ktr_b=('kta_train_before', 'mean'), ktr_a=('kta_train_after', 'mean'),
                                             kva_b=('kta_val_before', 'mean'), kva_a=('kta_val_after', 'mean'), trf1=('trained_train_f1', 'mean'),
                                             test_pos=('test_pos', 'mean'), n_test=('n_test', 'mean'), n=('seed', 'count'))
        rows = []
        for (m, q), r in pr.iterrows():
            prev = r.test_pos / r.n_test
            sub = null[(null.model == m) & (null.q == q)]
            s = stats.paired_summary(sub.trained_test_f1.to_numpy(), sub.untrained_test_f1.to_numpy())
            rows.append([m, str(q), str(int(r.n)), f'{r.f1_t:.3f}', f'{r.f1_u:.3f}', f'{2 * prev / (1 + prev):.3f}', f'{r.auc_t:.3f}', f'{r.auc_u:.3f}',
                         f'{r.ktr_b:.4f} -> {r.ktr_a:.4f}', f'{r.kva_b:.4f} -> {r.kva_a:.4f}', f'{r.trf1:.3f}', f'{s["delta_mean"]:+.3f} (p {s["p_signflip_two_sided"]:.3f})'])
        L += [md_table(['encoder', 'q', 'seeds', 'F1 trained', 'F1 untrained', 'F1 all-positive', 'AUC trained', 'AUC untrained', 'KTA train', 'KTA val', 'train F1', 'dF1 trained-untrained'], rows), '',
              'Chance references: AUC 0.5; "F1 all-positive" = 2p/(1+p), the F1 of predicting every row Private.', '']
    if len(l2):
        L += ['## Ablation: layer 2 (trainable Ry/Rz + second CX chain)', '']
        L += [md_table(['encoder', 'q', 'seeds', 'F1 layer2', 'F1 main', 'KTA val layer2'], [
            [m, str(q), str(len(g2)), f'{g2.trained_test_f1.mean():.3f}',
             f'{main[(main.model == m) & (main.q == q) & main.seed.isin(g2.seed)].trained_test_f1.mean():.3f}', f'{g2.kta_val_after.mean():.4f}']
            for (m, q), g2 in l2.groupby(['model', 'q'])]), '']
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('summary.md written', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['compute', 'validate', 'aggregate'])
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--null', action='store_true')
    ap.add_argument('--layer2', action='store_true')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    if a.mode == 'validate':
        validate()
    elif a.mode == 'aggregate':
        aggregate(a.out, HERE)
    else:
        if a.model is None or a.q is None:
            sys.exit('need --model and --q')
        for s in data.parse_seeds(a.seeds):
            run_seed(a.model, a.q, s, a.null, a.layer2, a.out)
