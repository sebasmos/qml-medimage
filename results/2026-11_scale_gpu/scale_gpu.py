#!/usr/bin/env python
"""
scale_gpu.py -- experiment K-GPU: the basis paper's own method (Lin et al.,
MLST 2024, cuTN-QSVM: cuQuantum cuTensorNet contraction of the kernel circuit
U(y) U^dagger(x), amplitude <0...0|.|0...0>) at qubit counts where exact
statevectors are impossible, on one GPU per task.

Pipeline per (encoder, seed, q, beta)
  * data: load_xy (results/2026-11_kernel_geometry) -> paper split 80/10/10
    stratified, random_state=seed -> StandardScaler, PCA-q, MinMax to [-1, 1]
    fitted on train+test (qve.process.data_prepare_cv, fix_leakage=False);
    q == 'full' skips PCA.  Angles multiplied by beta before encoding.
  * rows: 500 training rows, stratified on the label (train_test_split on the
    training indices, train_size=500, random_state=seed; same rows for all q
    and beta within a seed; saved in rows/), plus the paper's full test split.
  * kernel: qve.core.make_bsp -> build_qsvm_qc -> CircuitToEinsum.amplitude
    -> Network.contract_path + autotune(20) -> per pair renew_operand +
    reset_operands + contract -> |amp|^2 (exactly the repo's GPU path in
    scripts/qsvm_cuda_embeddings_insurance.py), rounded to 8 dp, unit
    diagonal, K + K^T + I on the Gram (qve.core.get_kernel_matrix).  Train
    and test kernels are both RAW (no trace normalisation).
  * pairs are processed in blocks of --block pairs; each block's amplitudes
    are written to kernels/<model>/seed<s>/q<q>_beta<b>/blocks/ and skipped
    on restart (preemption-safe).
  * metrics: concentration of the train Gram, balanced and unweighted QSVM
    (SVC precomputed, C=1), balanced linear and RBF SVM (C=1, gamma=scale) on
    the same features and rows.
Only aggregates (kernel matrices, metrics) are written -- PhysioNet DUA.
"""
import argparse
import importlib.util
import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

REPO = '/orcd/pool/005/sebasmos/code/QML-MedImage'  # real path: ~/orcd did not resolve on node2900
OUT_ROOT = os.path.join(REPO, 'results/2026-11_scale_gpu')
SAVED_KERNELS = os.path.join(REPO, 'tests/save_kernels')
MODELS = {'medsiglip-448': 1152, 'rad-dino': 768}
Q_LIST = [16, 32, 64, 128, 256, 'full']
BETAS = {'1': 1.0, '1/4': 0.25}
N_SUB = 500


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEPS = os.path.join(OUT_ROOT, '_deps')  # verbatim copies of results/2026-11_effrank/_original/effrank_multiseed.py and
#   results/2026-11_kernel_geometry/_original/kernel_geometry_multiseed.py (moved by the 2026-10-31 consolidation)
_eff = load_module('effrank_multiseed', os.path.join(DEPS, 'effrank_multiseed.py'))
_kg = load_module('kernel_geometry_multiseed', os.path.join(DEPS, 'kernel_geometry_multiseed.py'))
eff_rank = _eff.eff_rank
data_prepare_cv = _eff.data_prepare_cv
load_xy = _kg.load_xy


def beta_tag(b):
    return b.replace('/', 'over')


def q_int(model, q):
    return MODELS[model] if q == 'full' else int(q)


def task_dir(model, seed, q, beta):
    return os.path.join(OUT_ROOT, 'kernels', model, f'seed{seed}', f'q{q}_beta{beta_tag(beta)}')


# ------------------------------------------------------------------ features
def split_and_prepare(X, y, q, seed):
    """Paper split + data_prepare_cv(q); q == 'full' -> StandardScaler + MinMax only."""
    idx = np.arange(len(X))
    X_tr, X_tmp, y_tr, y_tmp, _, _ = train_test_split(X, y, idx, test_size=0.2, stratify=y, random_state=seed)
    _, X_te, _, y_te, _, _ = train_test_split(X_tmp, y_tmp, np.arange(len(X_tmp)), test_size=0.5,
                                              stratify=y_tmp, random_state=seed)
    if q == 'full':
        std = StandardScaler().fit(X_tr)
        F_tr, F_te = std.transform(X_tr), std.transform(X_te)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(F_tr, F_te, axis=0))
        F_tr, F_te = mm.transform(F_tr), mm.transform(F_te)
    else:
        F_tr, F_te = data_prepare_cv(int(q), X_tr, X_te, fix_leakage=False, pi_angles=False)
    return (np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64),
            np.asarray(y_tr), np.asarray(y_te))


def subsample_rows(y_tr, seed, n=N_SUB):
    """Stratified 500 of the training split; indices into the training split, sorted."""
    sub, _ = train_test_split(np.arange(len(y_tr)), train_size=n, stratify=y_tr, random_state=seed)
    return np.sort(sub)


def prepare(model, seed, q):
    X, y, classes, fname = load_xy(model, seed)
    F_tr, F_te, y_tr, y_te = split_and_prepare(X, y, q, seed)
    sub = subsample_rows(y_tr, seed)
    rows_dir = os.path.join(OUT_ROOT, 'rows')
    os.makedirs(rows_dir, exist_ok=True)
    rows_file = os.path.join(rows_dir, f'{model}_seed{seed}_train_rows.npy')
    if os.path.exists(rows_file):
        assert np.array_equal(np.load(rows_file), sub), 'subsample changed between runs'
    else:
        np.save(rows_file, sub)
        with open(os.path.join(rows_dir, f'{model}_seed{seed}_split.json'), 'w') as fh:
            json.dump({'model': model, 'seed': seed, 'file': fname, 'classes': classes,
                       'n_total': int(len(y)), 'n_train': int(len(y_tr)), 'n_test': int(len(y_te)),
                       'n_sub': int(len(sub)), 'sub_pos': int(y_tr[sub].sum()), 'test_pos': int(y_te.sum()),
                       'positive_label': classes[1]}, fh, indent=1)
    return F_tr[sub], F_te, y_tr[sub], y_te, sub, classes


# ------------------------------------------------------------------ independent O(q) check
def overlap_recurrence(A, B):
    """<psi(a_i)|psi(b_i)> for paired rows of A and B (independent derivation, O(q) per pair).
    Pre-CX product state phi_c(t) = <c|Ry(t)Rz(t)H|0>; CX chain b_q = b'_q xor b'_{q-1}; final Rz phase."""
    def parts(F):
        h = F / 2.0
        c, s = np.cos(h), np.sin(h)
        em, ep = np.exp(-1j * h), np.exp(1j * h)
        return (c * em - s * ep) / np.sqrt(2), (s * em + c * ep) / np.sqrt(2), em
    a0, a1, za = parts(A)
    b0, b1, zb = parts(B)
    v0 = np.ones(A.shape[0], dtype=np.complex128)
    v1 = np.zeros(A.shape[0], dtype=np.complex128)
    for q in range(A.shape[1]):
        w0 = np.conj(a0[:, q]) * b0[:, q]
        w1 = np.conj(a1[:, q]) * b1[:, q]
        u0 = np.conj(za[:, q]) * zb[:, q]
        t0 = v0 * w0 + v1 * w1
        t1 = v0 * w1 + v1 * w0
        v0, v1 = u0 * t0, np.conj(u0) * t1
    return v0 + v1


# ------------------------------------------------------------------ GPU kernel (repo path)
class TNKernel:
    def __init__(self, n, x0, device_id=0, autotune=20):
        import cupy as cp
        from cuquantum import CircuitToEinsum, Network, NetworkOptions
        sys.path.insert(0, REPO)
        from qve.core import build_qsvm_qc, make_bsp, renew_operand
        self.cp, self.n, self.renew = cp, n, renew_operand
        self.gpu = cp.cuda.runtime.getDeviceProperties(device_id)['name'].decode()
        t0 = time.time()
        bsp = make_bsp(n)
        kernel_qc = build_qsvm_qc(bsp, n, x0, x0)
        conv = CircuitToEinsum(kernel_qc, dtype='complex128', backend='cupy')
        self.exp, self.oper = conv.amplitude('0' * n)
        self.circuit_time = time.time() - t0
        t0 = time.time()
        self.net = Network(self.exp, *self.oper, options=NetworkOptions(blocking='auto', device_id=device_id))
        self.path, self.info = self.net.contract_path()
        self.path_time = time.time() - t0
        t0 = time.time()
        self.net.autotune(iterations=autotune)
        self.autotune_time = time.time() - t0
        self.n_operands = len(self.oper)

    def amplitudes(self, A, B, pairs):
        out = np.empty(len(pairs), dtype=np.float64)
        for k, (i, j) in enumerate(pairs):
            op = self.renew(self.n, self.oper, A[i], B[j])
            self.net.reset_operands(*op)
            out[k] = float(abs(self.net.contract()) ** 2)
        return out


def pair_lists(n_tr, n_te):
    tr = [(i, j) for i in range(n_tr) for j in range(i + 1, n_tr)]
    te = [(t, i) for t in range(n_te) for i in range(n_tr)]
    return tr, te


def assemble(n_tr, n_te, amp_tr, amp_te, tr_pairs, te_pairs):
    K_tr = np.zeros((n_tr, n_tr))
    for (i, j), a in zip(tr_pairs, amp_tr):
        K_tr[i, j] = np.round(a, 8)                       # qve.core.get_kernel_matrix
    K_tr = K_tr + K_tr.T + np.eye(n_tr)
    K_te = np.zeros((n_te, n_tr))
    for (t, i), a in zip(te_pairs, amp_te):
        K_te[t, i] = np.round(a, 8)
    return K_tr, K_te


# ------------------------------------------------------------------ metrics
def fit_eval(Ktr, ytr, Kte, yte, cw):
    clf = SVC(kernel='precomputed', C=1.0, class_weight=cw)
    clf.fit(Ktr, ytr)
    pred, dec, pred_tr = clf.predict(Kte), clf.decision_function(Kte), clf.predict(Ktr)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_acc': float(accuracy_score(yte, pred)),
            'test_auc': float(roc_auc_score(yte, dec)),
            'collapse': int(len(np.unique(pred)) == 1 or f1 == 0.0), 'n_pred_pos': int(pred.sum()),
            'n_sv': int(clf.n_support_.sum()),
            'train_f1': float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0)),
            'train_acc': float(accuracy_score(ytr, pred_tr))}


def concentration(K):
    off = ~np.eye(K.shape[0], dtype=bool)
    o = K[off]
    w = np.linalg.eigvalsh(K)
    return {'offdiag_mean': float(o.mean()), 'offdiag_median': float(np.median(o)), 'offdiag_std': float(o.std()),
            'offdiag_max': float(o.max()), 'frac_below_1e-3': float((o < 1e-3).mean()),
            'frac_above_0.5': float((o > 0.5).mean()),
            'eff_rank': float(eff_rank(K)), 'eig_min': float(w.min()), 'eig_max': float(w.max())}


def classical(F_tr, y_tr, F_te, y_te):
    out = {}
    K_lin_tr, K_lin_te = F_tr @ F_tr.T, F_te @ F_tr.T
    gamma = 1.0 / (F_tr.shape[1] * F_tr.var())
    K_rbf_tr, K_rbf_te = rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma)
    for name, Ktr, Kte in [('linear', K_lin_tr, K_lin_te), ('rbf', K_rbf_tr, K_rbf_te)]:
        for cw_name, cw in [('balanced', 'balanced'), ('unweighted', None)]:
            r = fit_eval(Ktr, y_tr, Kte, y_te, cw)
            out.update({f'{name}_{cw_name}_{k}': v for k, v in r.items()})
    out['rbf_gamma_scale'] = float(gamma)
    return out


def compare_saved(model, seed, q, sub, K_tr, K_te):
    """q = 16 overlap with the stored exact (paper) kernels, if present for this model/seed."""
    d = os.path.join(SAVED_KERNELS, model, 'data_type9', f'q{q}', f'seed_{seed}', 'kernels')
    out = {}
    for name, K, fn in [('train', K_tr, 'K_quantum_train_full.npy'), ('test', K_te, 'K_quantum_test.npy')]:
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            continue
        R = np.load(p)
        Rs = R[np.ix_(sub, sub)] if name == 'train' else R[:, sub]
        if Rs.shape == K.shape:
            out[f'saved_{name}_maxabsdiff'] = float(np.abs(Rs - K).max())
            out[f'saved_{name}_meanabsdiff'] = float(np.abs(Rs - K).mean())
        else:
            out[f'saved_{name}_shape'] = str(R.shape)
    return out


# ------------------------------------------------------------------ run one task
def run_task(model, seed, q, beta, block, device_id=0, check_pairs=32):
    n = q_int(model, q)
    b = BETAS[beta]
    tdir = task_dir(model, seed, q, beta)
    bdir = os.path.join(tdir, 'blocks')
    os.makedirs(bdir, exist_ok=True)
    job = os.environ.get('SLURM_JOB_ID', 'login')
    host = socket.gethostname()
    log = lambda *a: print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)

    if os.path.exists(os.path.join(tdir, 'done.json')):
        log(f'{model} seed{seed} q{q} beta{beta}: already done')
        return

    F_tr, F_te, y_tr, y_te, sub, classes = prepare(model, seed, q)
    A_tr, A_te = F_tr * b, F_te * b                        # angles actually encoded
    n_tr, n_te = len(y_tr), len(y_te)
    tr_pairs, te_pairs = pair_lists(n_tr, n_te)
    log(f'{model} seed{seed} q={q} (n={n}) beta={beta}: {n_tr} train rows ({int(y_tr.sum())} pos), '
        f'{n_te} test rows ({int(y_te.sum())} pos), {len(tr_pairs)} + {len(te_pairs)} pairs, job {job} on {host}')

    tn = TNKernel(n, A_tr[0], device_id)
    log(f'GPU {tn.gpu}: {tn.n_operands} operands, circuit {tn.circuit_time:.1f}s, '
        f'path {tn.path_time:.1f}s, autotune {tn.autotune_time:.1f}s')

    timing_rows = []
    all_pairs = [('train', k, tr_pairs[s:s + block]) for k, s in enumerate(range(0, len(tr_pairs), block))] + \
                [('test', k, te_pairs[s:s + block]) for k, s in enumerate(range(0, len(te_pairs), block))]
    for kind, k, pairs in all_pairs:
        f = os.path.join(bdir, f'{kind}_{k:04d}.npy')
        if os.path.exists(f):
            continue
        A, B = (A_tr, A_tr) if kind == 'train' else (A_te, A_tr)
        t0 = time.time()
        amp = tn.amplitudes(A, B, pairs)
        dt = time.time() - t0
        np.save(f + '.tmp.npy', amp)
        os.replace(f + '.tmp.npy', f)
        timing_rows.append({'model': model, 'seed': seed, 'q': q, 'n_qubits': n, 'beta': beta, 'kind': kind,
                            'block': k, 'n_pairs': len(pairs), 'seconds': dt, 'ms_per_pair': 1e3 * dt / len(pairs),
                            'gpu': tn.gpu, 'job': job, 'host': host,
                            'path_time_s': tn.path_time, 'autotune_time_s': tn.autotune_time,
                            'circuit_time_s': tn.circuit_time})
        if kind == 'train' and k == 0:                     # independent check of the first pairs
            idx = np.array(pairs[:check_pairs])
            ref = np.abs(overlap_recurrence(A[idx[:, 0]], B[idx[:, 1]])) ** 2
            diff = float(np.abs(ref - amp[:check_pairs]).max())
            log(f'  check vs O(q) recurrence on {check_pairs} pairs: max abs diff {diff:.2e}')
            with open(os.path.join(tdir, 'check_recurrence.json'), 'w') as fh:
                json.dump({'n_pairs': check_pairs, 'max_abs_diff': diff}, fh)
        log(f'  {kind} block {k}: {len(pairs)} pairs in {dt:.1f}s ({1e3 * dt / len(pairs):.2f} ms/pair)')
        pd.DataFrame([timing_rows[-1]]).to_csv(os.path.join(tdir, 'timing_blocks.csv'), mode='a',
                                               header=not os.path.exists(os.path.join(tdir, 'timing_blocks.csv')),
                                               index=False)

    amp_tr = np.concatenate([np.load(os.path.join(bdir, f'train_{k:04d}.npy'))
                             for k in range((len(tr_pairs) + block - 1) // block)])
    amp_te = np.concatenate([np.load(os.path.join(bdir, f'test_{k:04d}.npy'))
                             for k in range((len(te_pairs) + block - 1) // block)])
    assert len(amp_tr) == len(tr_pairs) and len(amp_te) == len(te_pairs)
    K_tr, K_te = assemble(n_tr, n_te, amp_tr, amp_te, tr_pairs, te_pairs)
    np.save(os.path.join(tdir, 'K_train.npy'), K_tr)
    np.save(os.path.join(tdir, 'K_test.npy'), K_te)
    np.save(os.path.join(tdir, 'y_train.npy'), y_tr)
    np.save(os.path.join(tdir, 'y_test.npy'), y_te)

    row = {'model': model, 'seed': seed, 'q': q, 'n_qubits': n, 'beta': beta, 'n_train': n_tr, 'n_test': n_te,
           'train_pos': int(y_tr.sum()), 'test_pos': int(y_te.sum()), 'gpu': tn.gpu, 'job': job,
           'path_time_s': tn.path_time, 'autotune_time_s': tn.autotune_time, 'circuit_time_s': tn.circuit_time}
    row.update(concentration(K_tr))
    row['test_mean'] = float(K_te.mean())
    row['test_frac_below_1e-3'] = float((K_te < 1e-3).mean())
    for cw_name, cw in [('balanced', 'balanced'), ('unweighted', None)]:
        row.update({f'qsvm_{cw_name}_{k}': v for k, v in fit_eval(K_tr, y_tr, K_te, y_te, cw).items()})
    row.update(classical(F_tr, y_tr, F_te, y_te))
    if beta == '1':                                      # stored paper kernels are beta = 1 only
        row.update(compare_saved(model, seed, n, sub, K_tr, K_te))
    tb = pd.read_csv(os.path.join(tdir, 'timing_blocks.csv'))
    row['ms_per_pair_mean'] = float(1e3 * tb.seconds.sum() / tb.n_pairs.sum())
    row['kernel_seconds_total'] = float(tb.seconds.sum())
    row['gpus_seen'] = ';'.join(sorted(tb.gpu.unique()))
    row['jobs_seen'] = ';'.join(str(j) for j in sorted(tb.job.astype(str).unique()))
    mdir = os.path.join(OUT_ROOT, 'metrics')
    os.makedirs(mdir, exist_ok=True)
    pd.DataFrame([row]).to_csv(os.path.join(mdir, f'{model}_seed{seed}_q{q}_beta{beta_tag(beta)}.csv'), index=False)
    with open(os.path.join(tdir, 'done.json'), 'w') as fh:
        json.dump({'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'job': job, 'gpu': tn.gpu}, fh)
    log(f'done: QSVM bal F1 {row["qsvm_balanced_test_f1"]:.3f} (train {row["qsvm_balanced_train_f1"]:.3f}), '
        f'offdiag mean {row["offdiag_mean"]:.4f}, eff rank {row["eff_rank"]:.1f}, '
        f'{row["ms_per_pair_mean"]:.2f} ms/pair, ' + ', '.join(f'{k}={v}' for k, v in row.items() if k.startswith('saved_')))


# ------------------------------------------------------------------ timing / budget
def run_timing(model, qs, n_pairs, device_id=0):
    seed = 0
    rows = []
    for q in qs:
        n = q_int(model, q)
        F_tr, F_te, y_tr, y_te, sub, _ = prepare(model, seed, q)
        t0 = time.time()
        tn = TNKernel(n, F_tr[0], device_id)
        setup = time.time() - t0
        tr_pairs, _ = pair_lists(len(y_tr), len(y_te))
        pairs = tr_pairs[:n_pairs]
        t0 = time.time()
        amp = tn.amplitudes(F_tr, F_tr, pairs)
        dt = time.time() - t0
        idx = np.array(pairs[:32])
        ref = np.abs(overlap_recurrence(F_tr[idx[:, 0]], F_tr[idx[:, 1]])) ** 2
        n_total = len(tr_pairs) + len(y_te) * len(y_tr)
        r = {'model': model, 'q': q, 'n_qubits': n, 'gpu': tn.gpu, 'n_operands': tn.n_operands,
             'circuit_s': tn.circuit_time, 'path_s': tn.path_time, 'autotune_s': tn.autotune_time, 'setup_s': setup,
             'n_pairs': len(pairs), 'seconds': dt, 'ms_per_pair': 1e3 * dt / len(pairs),
             'n_pairs_task': n_total, 'extrap_task_hours': (setup + dt / len(pairs) * n_total) / 3600,
             'check_maxabsdiff_32': float(np.abs(ref - amp[:32]).max()),
             'job': os.environ.get('SLURM_JOB_ID', 'login'), 'host': socket.gethostname()}
        rows.append(r)
        print(r, flush=True)
        del tn
    tdir = os.path.join(OUT_ROOT, 'timing')
    os.makedirs(tdir, exist_ok=True)
    out = os.path.join(tdir, f'timing_{model}_{rows[0]["gpu"].replace(" ", "_")}_{rows[0]["job"]}.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# ------------------------------------------------------------------ aggregate
def aggregate():
    import glob
    mdir = os.path.join(OUT_ROOT, 'metrics')
    files = sorted(glob.glob(os.path.join(mdir, '*.csv')))
    if not files:
        print('no metrics yet')
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df['q_order'] = df.n_qubits
    df = df.sort_values(['model', 'beta', 'q_order', 'seed'])
    df.to_csv(os.path.join(OUT_ROOT, 'metrics_all.csv'), index=False)
    tb = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT_ROOT, 'kernels', '*', '*', '*', 'timing_blocks.csv'))],
                   ignore_index=True)
    tb.to_csv(os.path.join(OUT_ROOT, 'timing_blocks_all.csv'), index=False)
    tsum = (tb.groupby(['model', 'q', 'n_qubits', 'gpu']).apply(
        lambda g: pd.Series({'ms_per_pair': 1e3 * g.seconds.sum() / g.n_pairs.sum(), 'n_pairs': g.n_pairs.sum(),
                             'n_blocks': len(g), 'n_jobs': g.job.nunique()})).reset_index()
            .sort_values(['model', 'n_qubits', 'gpu']))
    tsum.to_csv(os.path.join(OUT_ROOT, 'timing_summary.csv'), index=False)
    cols = ['offdiag_mean', 'offdiag_median', 'offdiag_std', 'frac_below_1e-3', 'eff_rank', 'eig_min', 'eig_max',
            'qsvm_balanced_test_f1', 'qsvm_balanced_train_f1', 'qsvm_balanced_test_acc', 'qsvm_balanced_test_auc',
            'qsvm_balanced_collapse', 'qsvm_balanced_n_sv',
            'qsvm_unweighted_test_f1', 'qsvm_unweighted_train_f1', 'qsvm_unweighted_test_auc', 'qsvm_unweighted_collapse',
            'linear_balanced_test_f1', 'linear_balanced_train_f1', 'rbf_balanced_test_f1', 'rbf_balanced_train_f1',
            'ms_per_pair_mean']
    g = df.groupby(['model', 'beta', 'q', 'n_qubits'])
    summ = g[cols].mean().round(4)
    summ['n_seeds'] = g.size()
    summ['f1_sd'] = g['qsvm_balanced_test_f1'].std().round(4)
    summ = summ.reset_index().sort_values(['model', 'beta', 'n_qubits'])
    summ.to_csv(os.path.join(OUT_ROOT, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(summ[['model', 'beta', 'q', 'n_seeds', 'offdiag_mean', 'offdiag_std', 'frac_below_1e-3', 'eff_rank',
                'qsvm_balanced_test_f1', 'f1_sd', 'qsvm_balanced_train_f1', 'qsvm_unweighted_test_f1',
                'linear_balanced_test_f1', 'rbf_balanced_test_f1', 'ms_per_pair_mean']].to_string(index=False))
    print(tsum.to_string(index=False))
    sv = [c for c in df.columns if c.startswith('saved_')]
    if sv:
        df.loc[df.beta.astype(str) != '1', sv] = np.nan            # comparison is only meaningful at beta = 1
        df.to_csv(os.path.join(OUT_ROOT, 'metrics_all.csv'), index=False)
        print(df.loc[df[sv].notna().any(axis=1), ['model', 'seed', 'q', 'beta'] + sv].to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--q', default='16')
    ap.add_argument('--beta', default='1', choices=list(BETAS))
    ap.add_argument('--block', type=int, default=2500)
    ap.add_argument('--timing', action='store_true', help='time --n_pairs pairs for each q in --q (comma list)')
    ap.add_argument('--n_pairs', type=int, default=2000)
    ap.add_argument('--task', type=int, help='row of tasks.csv to run')
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
    elif a.timing:
        qs = [x if x == 'full' else int(x) for x in a.q.split(',')]
        run_timing(a.model, qs, a.n_pairs)
    elif a.task is not None:
        t = pd.read_csv(os.path.join(OUT_ROOT, 'tasks.csv')).iloc[a.task]
        q = t.q if t.q == 'full' else int(t.q)
        run_task(t.model, int(t.seed), q, str(t.beta), a.block)
    else:
        q = a.q if a.q == 'full' else int(a.q)
        run_task(a.model, a.seed, q, a.beta, a.block)
