#!/usr/bin/env python
"""
noise_qsvm.py -- Noise-model experiment (N) for the QML-MedImage paper.

MedSigLIP-448 / DT9, label new_insurance_type (Private = positive class 1), q in {4, 6}, seeds 0-2.
Three kernels on the SAME rows (stratified subsample of 400 training rows + the paper's full test split):

  exact  : |<psi(x)|psi(y)>|^2 of qve.core.make_bsp as an exact statevector
           (results/2026-11_balanced_qsvm/balanced_qsvm_multiseed.py::quantum_kernels,
            rounded to 8 dp, unit diagonal, as qve/core.py::get_kernel_matrix)
  shots  : the same circuit U^dagger(y) U(x) |0>, measured, 4096 shots, NO noise;
           kernel entry = empirical frequency of the all-zero outcome
  noisy  : same, under the qiskit_aer noise model
             depolarizing_error(0.001, 1) on every single-qubit gate (h, rz, ry),
             depolarizing_error(0.01, 2) on cx,
             ReadoutError([[0.98, 0.02], [0.02, 0.98]]) on every qubit,
           AerSimulator(method="density_matrix"): the final (noisy) distribution of each
           circuit is computed once and 4096 shots are sampled from it.

Pipeline per seed (identical to the balanced_qsvm / effrank scripts and the paper):
  scripts/classical_baselines_multiseed.py::load_xy / split_like_qsvm (80/10/10 stratified, random_state=seed)
  qve/process.py::data_prepare_cv(q, X_train, X_test, fix_leakage=False, pi_angles=False)
      StandardScaler -> PCA-q -> MinMaxScaler[-1, 1] fitted on train+test (legacy), fitted on the FULL
      training split (1,896 rows); THEN 400 training rows are drawn with
      train_test_split(train_size=400, stratify=y_train, random_state=seed).
  Test split: all 238 (237) rows of the paper's test split.

Pairs per (q, seed, variant): train upper triangle incl. diagonal 400*401/2 = 80,200 + test 238*400 = 95,200.
One transpiled parametric kernel circuit per q, parameters bound in batches via parameter_binds.

Modes:
  time      : time 1,000 noisy + 1,000 shots pairs on this node, check Aer noiseless probabilities vs exact
  kernel    : compute one chunk of pairs for (q, seed, variant) -> parts/q{q}_s{seed}_{variant}_k{k}.npy
  assemble  : assemble the chunks, build the three kernels, stats + balanced SVMs -> parts/*_q{q}_s{seed}.csv
  aggregate : concatenate -> noise_kernels_stats.csv, noise_qsvm_all.csv, noise_comparison.csv
Outputs are aggregates (kernel values, metrics); no patient-level data is written.
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
OUT = os.path.join(REPO, 'results/2026-11_noise')
PARTS = os.path.join(OUT, 'parts')
MODEL = 'medsiglip-448'
N_SUB = 400
SHOTS = 4096
P1, P2, RO = 0.001, 0.01, 0.02
ONE_Q_GATES = ['h', 'rz', 'ry']
VARIANTS = ['shots', 'noisy']


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cb = load_module('classical_baselines_multiseed', 'scripts/classical_baselines_multiseed.py')
_er = load_module('effrank_multiseed', 'results/2026-11_effrank/effrank_multiseed.py')
_bq = load_module('balanced_qsvm_multiseed', 'results/2026-11_balanced_qsvm/balanced_qsvm_multiseed.py')
eff_rank = _er.eff_rank
quantum_kernels = _bq.quantum_kernels      # exact: K_train (8 dp, unit diag), K_test (8 dp)
gram_abs2 = _bq.gram_abs2


# ----------------------------------------------------------------------------- data
def prepare(q, seed, n_sub=N_SUB):
    base_dir, data_filter = _cb.MODELS[MODEL]
    path = _cb.find_input_file(os.path.join(base_dir, f'seed_{seed}'), data_filter)
    X, y, classes = _cb.load_xy(path)
    X_train, y_train, X_val, y_val, X_test, y_test = _cb.split_like_qsvm(X, y, seed)
    Ftr, Fte = _er.data_prepare_cv(q, X_train, X_test, fix_leakage=False, pi_angles=False)
    Ftr = np.asarray(Ftr, dtype=np.float64)
    Fte = np.asarray(Fte, dtype=np.float64)
    sub, _ = train_test_split(np.arange(len(y_train)), train_size=n_sub, stratify=y_train, random_state=seed)
    sub = np.sort(sub)
    return Ftr[sub], np.asarray(y_train)[sub], Fte, np.asarray(y_test), classes, os.path.basename(path)


def pair_list(n_tr, n_te):
    """Rows (a, b): circuit U^dagger(F_sub[b]) U(F_all[a]), F_all = vstack(F_sub, F_te).
    First the train upper triangle incl. diagonal (row-major), then test x train (row-major)."""
    iu, ju = np.triu_indices(n_tr)
    tr = np.stack([iu, ju], axis=1)
    t, i = np.meshgrid(np.arange(n_te), np.arange(n_tr), indexing='ij')
    te = np.stack([t.ravel() + n_tr, i.ravel()], axis=1)
    return np.concatenate([tr, te]), len(tr)


# ----------------------------------------------------------------------------- circuits
def make_bsp_params(n_dim, param):
    """qve.core.make_bsp with an explicit ParameterVector (qve.core imports cuquantum, not importable on CPU)."""
    from qiskit import QuantumCircuit
    bsp_qc = QuantumCircuit(n_dim)
    bsp_qc.h(list(range(n_dim)))
    for q in range(n_dim):
        bsp_qc.rz(param[q], [q])
        bsp_qc.ry(param[q], [q])
    for i in range(n_dim - 1):
        bsp_qc.cx(i, i + 1)
    for q in range(n_dim):
        bsp_qc.rz(param[q], [q])
    return bsp_qc


def kernel_circuit(q, measure=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    px, py = ParameterVector('x', q), ParameterVector('y', q)
    qc = QuantumCircuit(q)
    qc.compose(make_bsp_params(q, px), inplace=True)             # U(x)
    qc.compose(make_bsp_params(q, py).inverse(), inplace=True)   # U^dagger(y)
    if measure:
        qc.measure_all()
    else:
        import qiskit_aer  # noqa: F401  (attaches save_probabilities to QuantumCircuit)
        qc.save_probabilities()
    return qc, px, py


def noise_model():
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    nm = NoiseModel(basis_gates=ONE_Q_GATES + ['cx'])
    nm.add_all_qubit_quantum_error(depolarizing_error(P1, 1), ONE_Q_GATES)
    nm.add_all_qubit_quantum_error(depolarizing_error(P2, 2), ['cx'])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - RO, RO], [RO, 1 - RO]]))
    return nm


def make_sim(variant, nthreads, device='CPU', method='density_matrix'):
    from qiskit_aer import AerSimulator
    kw = dict(method=method, device=device, max_parallel_threads=nthreads,
              max_parallel_experiments=nthreads, max_parallel_shots=1)
    if variant == 'noisy':
        kw['noise_model'] = noise_model()
    return AerSimulator(**kw)


def transpile_once(qc, sim):
    from qiskit import transpile
    tqc = transpile(qc, sim, optimization_level=0)       # simulator target holds h, rz, ry, cx; gates kept as-is
    ops = set(tqc.count_ops()) - {'measure', 'barrier', 'save_probabilities'}
    assert ops <= set(ONE_Q_GATES + ['cx']), ops
    return tqc


def zero_freqs(sim, tqc, px, py, XA, YB, shots, seed_sim, batch):
    """Frequency of the all-zero outcome for rows (XA[i], YB[i])."""
    q = XA.shape[1]
    out = np.empty(len(XA))
    for s in range(0, len(XA), batch):
        xa, yb = XA[s:s + batch], YB[s:s + batch]
        binds = {px[j]: xa[:, j].tolist() for j in range(q)}
        binds.update({py[j]: yb[:, j].tolist() for j in range(q)})
        res = sim.run(tqc, shots=shots, parameter_binds=[binds], seed_simulator=seed_sim + s).result()
        for i in range(len(xa)):
            c = res.results[i].data.counts
            out[s + i] = c.get('0x0', 0) / shots
    return out


def run_chunk(q, seed, variant, k, n_chunks, nthreads, batch, device):
    t0 = time.time()
    Fsub, ysub, Fte, yte, classes, src = prepare(q, seed)
    F_all = np.vstack([Fsub, Fte])
    pairs, n_tri = pair_list(len(Fsub), len(Fte))
    bounds = np.linspace(0, len(pairs), n_chunks + 1).astype(int)
    mine = pairs[bounds[k]:bounds[k + 1]]
    qc, px, py = kernel_circuit(q)
    sim = make_sim(variant, nthreads, device=device)
    tqc = transpile_once(qc, sim)
    seed_sim = 7_000_003 * (1 + VARIANTS.index(variant)) + 100_003 * seed + 1_009 * q + 1_000_003 * k
    vals = zero_freqs(sim, tqc, px, py, F_all[mine[:, 0]], Fsub[mine[:, 1]], SHOTS, seed_sim, batch)
    os.makedirs(PARTS, exist_ok=True)
    dest = os.path.join(PARTS, f'q{q}_s{seed}_{variant}_k{k:03d}.npy')
    np.save(dest, vals)
    el = time.time() - t0
    print(f'q={q} seed={seed} variant={variant} chunk={k}/{n_chunks} pairs={len(mine)} '
          f'[{bounds[k]}:{bounds[k + 1]}] of {len(pairs)} device={device} threads={nthreads} '
          f'{el:.0f}s ({1000 * el / max(len(mine), 1):.1f} s/1000 pairs) -> {dest}', flush=True)


def timing(q, seed, n_pairs, nthreads, batch, device):
    Fsub, ysub, Fte, yte, classes, src = prepare(q, seed)
    F_all = np.vstack([Fsub, Fte])
    pairs, n_tri = pair_list(len(Fsub), len(Fte))
    rng = np.random.default_rng(0)
    sel = pairs[rng.choice(len(pairs), n_pairs, replace=False)]
    XA, YB = F_all[sel[:, 0]], Fsub[sel[:, 1]]
    # exact entries for the same pairs (unrounded)
    psi_a = _er.bsp_statevectors(XA)
    psi_b = _er.bsp_statevectors(YB)
    exact = np.abs(np.einsum('id,id->i', psi_a, psi_b.conj())) ** 2
    print(f'q={q} seed={seed} device={device} threads={nthreads} batch={batch} n_pairs={n_pairs}', flush=True)
    # 1) Aer noiseless probabilities of the kernel circuit vs exact statevector formula (circuit check)
    qc0, px0, py0 = kernel_circuit(q, measure=False)
    sim0 = make_sim('shots', nthreads, device=device, method='statevector')
    tq0 = transpile_once(qc0, sim0)
    binds = {px0[j]: XA[:, j].tolist() for j in range(q)}
    binds.update({py0[j]: YB[:, j].tolist() for j in range(q)})
    res = sim0.run(tq0, shots=1, parameter_binds=[binds]).result()
    p0 = np.array([res.data(i)['probabilities'][0] for i in range(n_pairs)])
    print(f'  circuit check: max|P_aer(0..0) - exact| = {np.abs(p0 - exact).max():.3e}', flush=True)
    qc, px, py = kernel_circuit(q)
    for variant in VARIANTS:
        sim = make_sim(variant, nthreads, device=device)
        t0 = time.time()
        tqc = transpile_once(qc, sim)
        t_tr = time.time() - t0
        t0 = time.time()
        v = zero_freqs(sim, tqc, px, py, XA, YB, SHOTS, 12345, batch)
        el = time.time() - t0
        print(f'  {variant:6s}: transpile {t_tr:.2f}s, {n_pairs} pairs in {el:.1f}s '
              f'({1000 * el / n_pairs:.1f} s/1000 pairs); mean|v - exact| = {np.abs(v - exact).mean():.4f}, '
              f'max = {np.abs(v - exact).max():.4f}; gates = {dict(tqc.count_ops())}', flush=True)


# ----------------------------------------------------------------------------- assemble / eval
def metrics(y_true, y_pred, decision):
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return {
        'test_accuracy':  float(accuracy_score(y_true, y_pred)),
        'test_precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'test_recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'test_f1':        f1,
        'auc_decision':   float(roc_auc_score(y_true, decision)),
        'n_pred_pos':     int(np.sum(y_pred == 1)),
        'collapse':       int(np.sum(y_pred == 1) == 0 or f1 == 0.0),
    }


def fit_precomputed(Ktr, ytr, Kte, yte, seed):
    svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed)
    svc.fit(Ktr, ytr)
    row = metrics(yte, svc.predict(Kte), svc.decision_function(Kte))
    row['n_sv'] = int(svc.n_support_.sum())
    return row


def fit_features(kernel, Ftr, ytr, Fte, yte, seed):
    svc = SVC(kernel=kernel, C=1.0, gamma='scale', class_weight='balanced', random_state=seed)
    svc.fit(Ftr, ytr)
    row = metrics(yte, svc.predict(Fte), svc.decision_function(Fte))
    row['n_sv'] = int(svc.n_support_.sum())
    return row


def assemble(q, seed, n_chunks):
    Fsub, ysub, Fte, yte, classes, src = prepare(q, seed)
    n, nte = len(Fsub), len(Fte)
    pairs, n_tri = pair_list(n, nte)
    iu, ju = np.triu_indices(n)
    K_ex_tr, K_ex_te = quantum_kernels(Fsub, Fte)
    kernels = {'exact': (K_ex_tr, K_ex_te)}
    for variant in VARIANTS:
        vals = np.concatenate([np.load(os.path.join(PARTS, f'q{q}_s{seed}_{variant}_k{k:03d}.npy'))
                               for k in range(n_chunks)])
        assert len(vals) == len(pairs), (len(vals), len(pairs))
        Ktr = np.zeros((n, n))
        Ktr[iu, ju] = vals[:n_tri]
        Ktr = Ktr + Ktr.T - np.diag(np.diag(Ktr))
        Kte = vals[n_tri:].reshape(nte, n)
        kernels[variant] = (Ktr, Kte)
    os.makedirs(os.path.join(OUT, 'kernels'), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'kernels', f'q{q}_seed{seed}.npz'),
                        **{f'K_{k}_{p}': M for k, (A, B) in kernels.items() for p, M in [('train', A), ('test', B)]},
                        y_train=ysub, y_test=yte)
    off = ~np.eye(n, dtype=bool)
    common = {'model': MODEL, 'q': q, 'seed': seed, 'n_train': n, 'n_test': nte, 'train_pos': int(ysub.sum()),
              'test_pos': int(yte.sum()), 'positive_class': classes[1], 'shots': SHOTS, 'source_file': src}
    stats = []
    for name, (Ktr, Kte) in kernels.items():
        stats.append({**common, 'row': 'kernel', 'kernel': name, 'ref': '',
                      'train_offdiag_mean': float(Ktr[off].mean()), 'train_diag_mean': float(np.diag(Ktr).mean()),
                      'test_mean': float(Kte.mean()), 'eff_rank_train': float(eff_rank(Ktr))})
    for a, b in [('noisy', 'exact'), ('shots', 'exact'), ('noisy', 'shots')]:
        Dtr = kernels[a][0] - kernels[b][0]
        Dte = kernels[a][1] - kernels[b][1]
        stats.append({**common, 'row': 'diff', 'kernel': a, 'ref': b,
                      'train_max_abs': float(np.abs(Dtr).max()), 'train_mean_abs': float(np.abs(Dtr).mean()),
                      'train_offdiag_max_abs': float(np.abs(Dtr[off]).max()),
                      'train_offdiag_mean_abs': float(np.abs(Dtr[off]).mean()),
                      'train_diag_max_abs': float(np.abs(np.diag(Dtr)).max()),
                      'train_mean_signed': float(Dtr[off].mean()),
                      'test_max_abs': float(np.abs(Dte).max()), 'test_mean_abs': float(np.abs(Dte).mean()),
                      'test_mean_signed': float(Dte.mean())})
    qsvm = []
    for name, (Ktr, Kte) in kernels.items():
        qsvm.append({**common, 'method': f'qsvm_bal_{name}', **fit_precomputed(Ktr, ysub, Kte, yte, seed)})
    qsvm.append({**common, 'method': 'svm_linear_bal', **fit_features('linear', Fsub, ysub, Fte, yte, seed)})
    qsvm.append({**common, 'method': 'svm_rbf_bal', **fit_features('rbf', Fsub, ysub, Fte, yte, seed)})
    os.makedirs(PARTS, exist_ok=True)
    pd.DataFrame(stats).to_csv(os.path.join(PARTS, f'stats_q{q}_s{seed}.csv'), index=False)
    pd.DataFrame(qsvm).to_csv(os.path.join(PARTS, f'qsvm_q{q}_s{seed}.csv'), index=False)
    for r in qsvm:
        print(f'q={q} seed={seed} {r["method"]:18s} f1={r["test_f1"]:.4f} acc={r["test_accuracy"]:.4f} '
              f'auc_d={r["auc_decision"]:.4f} npos={r["n_pred_pos"]} collapse={r["collapse"]}', flush=True)
    for r in stats:
        if r['row'] == 'diff':
            print(f'q={q} seed={seed} {r["kernel"]}-{r["ref"]}: train max|d|={r["train_max_abs"]:.4f} '
                  f'mean|d|={r["train_mean_abs"]:.4f} test max|d|={r["test_max_abs"]:.4f} '
                  f'mean|d|={r["test_mean_abs"]:.4f}', flush=True)


def aggregate(qs, seeds):
    st = pd.concat([pd.read_csv(os.path.join(PARTS, f'stats_q{q}_s{s}.csv')) for q in qs for s in seeds],
                   ignore_index=True)
    qs_df = pd.concat([pd.read_csv(os.path.join(PARTS, f'qsvm_q{q}_s{s}.csv')) for q in qs for s in seeds],
                      ignore_index=True)
    st.to_csv(os.path.join(OUT, 'noise_kernels_stats.csv'), index=False)
    qs_df.to_csv(os.path.join(OUT, 'noise_qsvm_all.csv'), index=False)
    piv = qs_df.pivot_table(index=['q', 'seed'], columns='method',
                            values=['test_f1', 'test_accuracy', 'auc_decision', 'collapse'])
    rows = []
    for (q, s), r in piv.iterrows():
        for other in ['qsvm_bal_exact', 'svm_rbf_bal', 'qsvm_bal_shots']:
            rows.append({'q': q, 'seed': s, 'comparison': f'qsvm_bal_noisy_vs_{other}',
                         'f1_noisy': r[('test_f1', 'qsvm_bal_noisy')], 'f1_other': r[('test_f1', other)],
                         'delta_f1': r[('test_f1', 'qsvm_bal_noisy')] - r[('test_f1', other)],
                         'acc_noisy': r[('test_accuracy', 'qsvm_bal_noisy')], 'acc_other': r[('test_accuracy', other)],
                         'delta_acc': r[('test_accuracy', 'qsvm_bal_noisy')] - r[('test_accuracy', other)],
                         'auc_noisy': r[('auc_decision', 'qsvm_bal_noisy')], 'auc_other': r[('auc_decision', other)],
                         'delta_auc': r[('auc_decision', 'qsvm_bal_noisy')] - r[('auc_decision', other)],
                         'collapse_noisy': int(r[('collapse', 'qsvm_bal_noisy')]),
                         'collapse_other': int(r[('collapse', other)])})
    cmp_df = pd.DataFrame(rows)
    summ = (cmp_df.groupby(['q', 'comparison'])
            .agg(n_seeds=('seed', 'count'), delta_f1_mean=('delta_f1', 'mean'), delta_f1_min=('delta_f1', 'min'),
                 delta_f1_max=('delta_f1', 'max'), noisy_wins=('delta_f1', lambda d: int((d > 0).sum())),
                 ties=('delta_f1', lambda d: int((d == 0).sum())), noisy_losses=('delta_f1', lambda d: int((d < 0).sum())),
                 delta_acc_mean=('delta_acc', 'mean'), delta_auc_mean=('delta_auc', 'mean')).reset_index())
    summ.insert(1, 'seed', 'mean_0-2')
    out = pd.concat([cmp_df, summ], ignore_index=True)
    out.to_csv(os.path.join(OUT, 'noise_comparison.csv'), index=False)
    print(qs_df.pivot_table(index=['q', 'seed'], columns='method', values='test_f1').round(4).to_string())
    print(summ.round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['time', 'kernel', 'assemble', 'aggregate'])
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', choices=VARIANTS)
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--n-chunks', type=int, default=1)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    ap.add_argument('--batch', type=int, default=2000)
    ap.add_argument('--device', default='CPU')
    ap.add_argument('--n-pairs', type=int, default=1000)
    ap.add_argument('--qs', default='4,6')
    ap.add_argument('--seeds', default='0,1,2')
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.mode == 'time':
        timing(a.q, a.seed, a.n_pairs, a.threads, a.batch, a.device)
    elif a.mode == 'kernel':
        run_chunk(a.q, a.seed, a.variant, a.chunk, a.n_chunks, a.threads, a.batch, a.device)
    elif a.mode == 'assemble':
        assemble(a.q, a.seed, a.n_chunks)
    else:
        aggregate([int(x) for x in a.qs.split(',')], [int(x) for x in a.seeds.split(',')])
