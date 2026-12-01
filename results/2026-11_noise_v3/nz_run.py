#!/usr/bin/env python
"""
nz_run.py -- results/2026-11_noise_v3: noise-model coverage of the fidelity kernel (two encoders, q 4, 6, 8,
seeds 0 to 9, three depolarising levels plus noiseless, exact expectation and 4,096 shots).
Design, arms, statistics and the fixed readings: RUNBOOK.md in this folder (committed before any run).

Data, split, features, 400-row training subsample, pair order and the kernel circuit are those of the pilot
(results/2026-11_noise/run.py, loaded from its file: prepare, pair_list, kernel_circuit, transpile_once).
New here: the Aer density-matrix simulation returns the exact outcome distribution under gate noise
(save_probabilities, no sampling); the symmetric readout error is applied to that distribution in closed
form; the 4,096-shot arm is a binomial draw from the resulting all-zero probability.

  task      python nz_run.py --task T          T = 30 * encoder + 10 * q index + seed
                                               encoder 0 rad-dino, 1 medsiglip-448 (clean v2 folder); q index 0..2 = 4, 6, 8
            writes WORK/parts/M_<tag>.csv (test metrics per arm and replicate) and WORK/parts/K_<tag>.csv
            (kernel summaries per level); per-pair probabilities go to WORK/chunks (per row, never in git)
  smoke     python nz_run.py --task T --smoke  2 replicates, output in WORK/smoke (chunks in WORK/smoke/chunks)
  validate  python nz_run.py --validate --q Q  closed-form readout + binomial against Aer's own sampled
                                               measurement with the full noise model, noiseless check against
                                               the statevector kernel, timing; prints aggregates only
A finished task is skipped; finished chunks are reused, so a requeued task resumes.
"""
import argparse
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
sys.path.insert(0, REPO)
from qml_exact import kernels, svm  # noqa: E402

_spec = importlib.util.spec_from_file_location('noise_v1', os.path.join(RES, '2026-11_noise', 'run.py'))
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

WORK = os.environ.get('QNZ_WORK', '/orcd/pool/005/sebasmos/qnz_noise_v3_work')
ENCODERS = ['rad-dino', 'medsiglip-448']
QS = [4, 6, 8]
SEEDS = list(range(10))
N_SUB = 400
SHOTS = 4096
N_REP = 20
# level -> (p1 one-qubit depolarising, p2 two-qubit depolarising, symmetric readout error)
LEVELS = {'half': (0.0005, 0.005, 0.01), 'base': (0.001, 0.01, 0.02), 'double': (0.002, 0.02, 0.04)}
LEVEL_ORDER = ['noiseless', 'half', 'base', 'double']
N_CHUNKS = 8
RNG_ROOT = 20261114
RAW_MAX_ITER = 2_000_000
ONE_Q = ['h', 'rz', 'ry']


# ----------------------------------------------------------------------------- noise simulation
def gate_noise(p1, p2):
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel(basis_gates=ONE_Q + ['cx'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ONE_Q)
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    return nm


def full_noise(p1, p2, ro):
    from qiskit_aer.noise import ReadoutError
    nm = gate_noise(p1, p2)
    nm.add_all_qubit_readout_error(ReadoutError([[1 - ro, ro], [ro, 1 - ro]]))
    return nm


def readout_weights(q, ro):
    """w[b] = P(all-zero is read | true outcome b) = ro^popcount(b) * (1 - ro)^(q - popcount(b))."""
    pc = np.array([bin(b).count('1') for b in range(2 ** q)])
    return ro ** pc * (1.0 - ro) ** (q - pc)


def make_sim(nm, threads):
    from qiskit_aer import AerSimulator
    kw = dict(method='density_matrix', device='CPU', max_parallel_threads=threads,
              max_parallel_experiments=threads, max_parallel_shots=1)
    if nm is not None:
        kw['noise_model'] = nm
    return AerSimulator(**kw)


def outcome_probs(sim, tqc, px, py, XA, YB, batch):
    """Exact outcome distribution (2^q) of U^dagger(YB[i]) U(XA[i]) under the simulator's gate noise."""
    q = XA.shape[1]
    out = np.empty((len(XA), 2 ** q))
    for s in range(0, len(XA), batch):
        xa, yb = XA[s:s + batch], YB[s:s + batch]
        binds = {px[j]: xa[:, j].tolist() for j in range(q)}
        binds.update({py[j]: yb[:, j].tolist() for j in range(q)})
        res = sim.run(tqc, shots=1, parameter_binds=[binds]).result()
        if not res.success:
            raise RuntimeError(f'Aer run failed: {res.status}')
        for i in range(len(xa)):
            out[s + i] = np.asarray(res.data(i)['probabilities'], dtype=float)
    return out


def level_values(q, level, F_all, Fsub, pairs, chunk_dir, tag, threads, batch):
    """Per pair: column 0 = all-zero probability under gate noise and readout error (the kernel entry a
    device with this noise would estimate), column 1 = under gate noise only.  Chunked and resumable."""
    p1, p2, ro = LEVELS[level]
    w = readout_weights(q, ro)
    bounds = np.linspace(0, len(pairs), N_CHUNKS + 1).astype(int)
    sim = tqc = None
    parts, t_sim, n_sim = [], 0.0, 0
    for k in range(N_CHUNKS):
        dest = os.path.join(chunk_dir, f'{tag}_{level}_k{k:02d}.npy')
        if os.path.exists(dest):
            v = np.load(dest)
            if len(v) == bounds[k + 1] - bounds[k]:
                parts.append(v)
                continue
        if sim is None:
            qc, px, py = v1.kernel_circuit(q, measure=False)
            sim = make_sim(gate_noise(p1, p2), threads)
            tqc = v1.transpile_once(qc, sim)
        mine = pairs[bounds[k]:bounds[k + 1]]
        t0 = time.time()
        pr = outcome_probs(sim, tqc, px, py, F_all[mine[:, 0]], Fsub[mine[:, 1]], batch)
        t_sim += time.time() - t0
        n_sim += len(mine)
        v = np.stack([pr @ w, pr[:, 0]], axis=1)
        tmp = dest + f'.tmp{os.getpid()}.npy'
        np.save(tmp, v)
        os.replace(tmp, dest)
        parts.append(v)
        print(f'{tag} {level} chunk {k + 1}/{N_CHUNKS}: {len(mine)} pairs in {time.time() - t0:.0f}s', flush=True)
    return np.concatenate(parts), t_sim, n_sim


def to_matrices(vals, n, n_te, n_tri):
    iu, ju = np.triu_indices(n)
    Ktr = np.zeros((n, n))
    Ktr[iu, ju] = vals[:n_tri]
    Ktr = Ktr + Ktr.T - np.diag(np.diag(Ktr))
    return Ktr, vals[n_tri:].reshape(n_te, n)


def sample(Ktr_p, Kte_p, shots, rng, diag_known):
    """Binomial estimate of every measured entry.  Train: one draw per unordered pair, mirrored; the
    diagonal is drawn as well under noise (a device measures it) and is 1 for the noiseless arm."""
    n = Ktr_p.shape[0]
    iu, ju = np.triu_indices(n)
    p = np.clip(Ktr_p[iu, ju], 0.0, 1.0)
    Ks = np.zeros((n, n))
    Ks[iu, ju] = rng.binomial(shots, p) / float(shots)
    Ks = Ks + Ks.T - np.diag(np.diag(Ks))
    if diag_known:
        np.fill_diagonal(Ks, 1.0)
    Kt = rng.binomial(shots, np.clip(Kte_p, 0.0, 1.0)) / float(shots)
    return Ks, Kt


def psd_clip(K):
    w, V = np.linalg.eigh(0.5 * (K + K.T))
    Kp = (V * np.clip(w, 0.0, None)) @ V.T
    return 0.5 * (Kp + Kp.T), float(w[0]), int((w < -1e-10).sum())


# ----------------------------------------------------------------------------- fits
def _met(y_te, pred, dec, y_tr, pred_tr, n_sv, conv):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_auc': float(roc_auc_score(y_te, dec)),
            'test_precision': float(precision_score(y_te, pred, pos_label=1, zero_division=0)),
            'test_recall': float(recall_score(y_te, pred, pos_label=1, zero_division=0)),
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0), 'n_sv': int(n_sv),
            'train_f1': float(f1_score(y_tr, pred_tr, pos_label=1, zero_division=0)), 'conv_warn': conv}


def fit_kernel(K_tr, y_tr, K_te, y_te, seed, max_iter=-1):
    """SVC(precomputed, C=1, class_weight='balanced', random_state=seed): the quantum SVM of the pilot."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import SVC
    clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        clf.fit(K_tr, y_tr)
        conv = int(any(issubclass(x.category, ConvergenceWarning) for x in w))
    return _met(y_te, clf.predict(K_te), clf.decision_function(K_te), y_tr, clf.predict(K_tr),
                clf.n_support_.sum(), conv)


def classical_rows(F_tr, y_tr, F_te, y_te, seed, n_jobs):
    """rbf_cv: the tuned RBF (class-weighted, C and gamma from qml_exact.svm.RBF_GRID by 5-fold stratified
    CV on the 400 training rows, scoring F1); rbf_bal and linear_bal: C = 1, gamma = scale (pilot arms)."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC

    def met(clf):
        return _met(y_te, clf.predict(F_te), clf.decision_function(F_te), y_tr, clf.predict(F_tr),
                    clf.n_support_.sum(), 0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                      scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
    gs.fit(F_tr, y_tr)
    out = [{'arm': 'rbf_cv', 'hyperparams': f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']}",
            **met(gs.best_estimator_)}]
    for name, kern in [('rbf_bal', 'rbf'), ('linear_bal', 'linear')]:
        clf = SVC(kernel=kern, C=1.0, gamma='scale', class_weight='balanced', random_state=seed).fit(F_tr, y_tr)
        out.append({'arm': name, 'hyperparams': 'C=1;gamma=scale', **met(clf)})
    return out


def write_atomic(df, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + f'.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


# ----------------------------------------------------------------------------- one task
def run_task(task, threads, batch, smoke):
    e, rest = divmod(task, len(QS) * len(SEEDS))
    qi, seed = divmod(rest, len(SEEDS))
    model, q = ENCODERS[e], QS[qi]
    tag = f'{model}_q{q}_s{seed}'
    out_dir = os.path.join(WORK, 'smoke' if smoke else 'parts')
    chunk_dir = os.path.join(WORK, 'smoke', 'chunks') if smoke else os.path.join(WORK, 'chunks')
    dest_m, dest_k = os.path.join(out_dir, f'M_{tag}.csv'), os.path.join(out_dir, f'K_{tag}.csv')
    if os.path.exists(dest_m) and os.path.exists(dest_k):
        print(f'{tag}: parts present, skipping', flush=True)
        return
    os.makedirs(chunk_dir, exist_ok=True)
    n_rep = 2 if smoke else N_REP
    t0 = time.time()
    v1.MODEL = model
    Fsub, ysub, Fte, yte, classes, src = v1.prepare(q, seed, N_SUB)
    n, n_te = len(Fsub), len(Fte)
    F_all = np.vstack([Fsub, Fte])
    pairs, n_tri = v1.pair_list(n, n_te)
    common = {'model': model, 'q': q, 'seed': seed, 'n_train': n, 'n_test': n_te, 'train_pos': int(ysub.sum()),
              'test_pos': int(yte.sum()), 'positive_class': classes[1], 'shots': SHOTS}
    blank = {'rep': 0, 'min_eig': np.nan, 'n_neg_eig': np.nan, 'hyperparams': ''}
    rows, krows = [], []
    off = ~np.eye(n, dtype=bool)

    # noiseless: exact kernel in its reported form (8 dp, unit diagonal), and the pilot's gate rows
    K_ex_tr, K_ex_te = kernels.quantum_kernels(Fsub, Fte)
    rows.append({**common, **blank, 'arm': 'q', 'level': 'noiseless', 'mode': 'exp', 'proj': 'raw',
                 'hyperparams': 'C=1;class_weight=balanced', **fit_kernel(K_ex_tr, ysub, K_ex_te, yte, seed)})
    for r in classical_rows(Fsub, ysub, Fte, yte, seed, threads):
        rows.append({**common, **blank, 'level': 'classical', 'mode': 'features', 'proj': 'none', **r})
    for name, r in [('gate_qsvm_bal_exact', svm.fit_balanced_precomputed(K_ex_tr, ysub, K_ex_te, yte, seed)),
                    ('gate_svm_rbf_bal', svm.fit_balanced_features('rbf', Fsub, ysub, Fte, yte, seed)),
                    ('gate_svm_linear_bal', svm.fit_balanced_features('linear', Fsub, ysub, Fte, yte, seed))]:
        rows.append({**common, **blank, 'arm': name, 'level': 'gate', 'mode': 'pilot_code', 'proj': 'none',
                     'test_f1': r['test_f1'], 'test_auc': r['auc_decision'], 'n_pred_pos': r['n_pred_pos'],
                     'collapse': r['collapse'], 'n_sv': r['n_sv']})
    w_ex = np.linalg.eigvalsh(K_ex_tr)
    krows.append({**common, 'level': 'noiseless', 'p1': 0.0, 'p2': 0.0, 'readout': 0.0,
                  'train_offdiag_mean': float(K_ex_tr[off].mean()), 'train_diag_mean': 1.0,
                  'test_mean': float(K_ex_te.mean()), 'min_eig_exp': float(w_ex[0]),
                  'eff_rank_exp': float(np.exp(-np.sum((w_ex[w_ex > 0] / w_ex[w_ex > 0].sum())
                                                       * np.log(w_ex[w_ex > 0] / w_ex[w_ex > 0].sum()))))})

    def shot_arms(level, e_idx, Ktr_p, Kte_p, diag_known):
        li = LEVEL_ORDER.index(level)
        mc = []
        for rep in range(n_rep):
            rng = np.random.default_rng([RNG_ROOT, e_idx, qi, seed, li, rep])
            Ks, Kt = sample(Ktr_p, Kte_p, SHOTS, rng, diag_known)
            Kp, min_eig, n_neg = psd_clip(Ks)
            d = {'rep': rep, 'min_eig': min_eig, 'n_neg_eig': n_neg, 'hyperparams': ''}
            rows.append({**common, **d, 'arm': 'q', 'level': level, 'mode': 'shots', 'proj': 'psd',
                         **fit_kernel(Kp, ysub, Kt, yte, seed)})
            rows.append({**common, **d, 'arm': 'q', 'level': level, 'mode': 'shots', 'proj': 'raw',
                         **fit_kernel(Ks, ysub, Kt, yte, seed, max_iter=RAW_MAX_ITER)})
            mc.append(float(np.abs(Ks - Ktr_p)[off].mean()))
        return float(np.mean(mc))

    samp_err = shot_arms('noiseless', e, K_ex_tr, K_ex_te, True)
    krows[0]['shots_mean_abs_err_offdiag'] = samp_err

    for level in LEVELS:
        vals, t_sim, n_sim = level_values(q, level, F_all, Fsub, pairs, chunk_dir, tag, threads, batch)
        Ktr, Kte = to_matrices(vals[:, 0], n, n_te, n_tri)
        Ktr_g, _ = to_matrices(vals[:, 1], n, n_te, n_tri)
        Kp, min_eig, n_neg = psd_clip(Ktr)
        d = {'rep': 0, 'min_eig': min_eig, 'n_neg_eig': n_neg, 'hyperparams': ''}
        rows.append({**common, **d, 'arm': 'q', 'level': level, 'mode': 'exp', 'proj': 'psd',
                     **fit_kernel(Kp, ysub, Kte, yte, seed)})
        rows.append({**common, **d, 'arm': 'q', 'level': level, 'mode': 'exp', 'proj': 'raw',
                     **fit_kernel(Ktr, ysub, Kte, yte, seed, max_iter=RAW_MAX_ITER)})
        samp_err = shot_arms(level, e, Ktr, Kte, False)
        x, yv = K_ex_tr[off], Ktr[off]
        slope, icpt = np.polyfit(x, yv, 1)
        r2 = float(1.0 - np.sum((yv - (slope * x + icpt)) ** 2) / np.sum((yv - yv.mean()) ** 2))
        p1, p2, ro = LEVELS[level]
        wn = np.linalg.eigvalsh(0.5 * (Kp + Kp.T))
        wn = wn[wn > 1e-12]
        krows.append({**common, 'level': level, 'p1': p1, 'p2': p2, 'readout': ro,
                      'train_offdiag_mean': float(Ktr[off].mean()), 'train_diag_mean': float(np.diag(Ktr).mean()),
                      'test_mean': float(Kte.mean()), 'min_eig_exp': min_eig, 'n_neg_eig_exp': n_neg,
                      'eff_rank_exp': float(np.exp(-np.sum((wn / wn.sum()) * np.log(wn / wn.sum())))),
                      'train_offdiag_mean_abs_diff': float(np.abs(Ktr - K_ex_tr)[off].mean()),
                      'train_offdiag_max_abs_diff': float(np.abs(Ktr - K_ex_tr)[off].max()),
                      'train_offdiag_mean_signed_diff': float((Ktr - K_ex_tr)[off].mean()),
                      'test_mean_abs_diff': float(np.abs(Kte - K_ex_te).mean()),
                      'test_mean_signed_diff': float((Kte - K_ex_te).mean()),
                      'gate_only_train_offdiag_mean_abs_diff': float(np.abs(Ktr_g - K_ex_tr)[off].mean()),
                      'gate_only_train_diag_mean': float(np.diag(Ktr_g).mean()),
                      'affine_slope': float(slope), 'affine_intercept': float(icpt), 'affine_r2': r2,
                      'shots_mean_abs_err_offdiag': samp_err,
                      'sim_sec_per_1000_pairs': round(1000 * t_sim / n_sim, 3) if n_sim else np.nan,
                      'threads': threads})
        got = [r for r in rows if r['level'] == level and r['mode'] == 'shots' and r['proj'] == 'psd']
        print(f'{tag} {level}: exp F1 {rows[-2 * n_rep - 2]["test_f1"]:.4f} | shots psd F1 '
              f'{np.mean([r["test_f1"] for r in got]):.4f} AUC {np.mean([r["test_auc"] for r in got]):.4f} | '
              f'mean|dK| {krows[-1]["train_offdiag_mean_abs_diff"]:.4f} slope {slope:.3f} r2 {r2:.4f} '
              f'min eig {min_eig:.2e}', flush=True)
    print(f'{tag}: noiseless F1 {rows[0]["test_f1"]:.4f} AUC {rows[0]["test_auc"]:.4f} | rbf_cv F1 '
          f'{rows[1]["test_f1"]:.4f} | total {time.time() - t0:.0f}s', flush=True)
    write_atomic(pd.DataFrame(krows), dest_k)
    write_atomic(pd.DataFrame(rows), dest_m)
    print(f'wrote {os.path.basename(dest_m)} ({len(rows)} rows)', flush=True)


# ----------------------------------------------------------------------------- validation of the shot model
def validate(q, threads, n_pairs=300, big_shots=200_000, n_time=2000):
    """Aggregates only.  (1) noiseless Aer probability against the statevector kernel; (2) per level, the
    closed-form readout probability against Aer's own sampled measurement under the full noise model
    (big_shots shots per pair): z scores of the frequency; (3) asymmetry of the noisy kernel; (4) timing."""
    v1.MODEL = 'medsiglip-448'
    Fsub, ysub, Fte, yte, classes, src = v1.prepare(q, 0, N_SUB)
    F_all = np.vstack([Fsub, Fte])
    pairs, n_tri = v1.pair_list(len(Fsub), len(Fte))
    rng = np.random.default_rng(1)
    sel = pairs[rng.choice(len(pairs), n_time, replace=False)]
    XA, YB = F_all[sel[:, 0]], Fsub[sel[:, 1]]
    psi_a, psi_b = kernels.bsp_statevectors(XA), kernels.bsp_statevectors(YB)
    exact = np.abs(np.einsum('id,id->i', psi_a, psi_b.conj())) ** 2
    qc, px, py = v1.kernel_circuit(q, measure=False)
    sim0 = make_sim(None, threads)
    pr0 = outcome_probs(sim0, v1.transpile_once(qc, sim0), px, py, XA, YB, 2000)
    print(f'q={q} threads={threads} noiseless: max|P_aer(0..0) - statevector| = {np.abs(pr0[:, 0] - exact).max():.3e}; '
          f'max|sum p - 1| = {np.abs(pr0.sum(1) - 1).max():.2e}', flush=True)
    qcm, pxm, pym = v1.kernel_circuit(q, measure=True)
    for level, (p1, p2, ro) in LEVELS.items():
        sim = make_sim(gate_noise(p1, p2), threads)
        tqc = v1.transpile_once(qc, sim)
        t0 = time.time()
        pr = outcome_probs(sim, tqc, px, py, XA, YB, 2000)
        el = time.time() - t0
        p_ro = pr @ readout_weights(q, ro)
        prs = outcome_probs(sim, tqc, px, py, YB[:n_pairs], XA[:n_pairs], 2000)   # arguments swapped
        asym = np.abs(prs @ readout_weights(q, ro) - p_ro[:n_pairs])
        simf = make_sim(full_noise(p1, p2, ro), threads)
        tqm = v1.transpile_once(qcm, simf)
        freq = v1.zero_freqs(simf, tqm, pxm, pym, XA[:n_pairs], YB[:n_pairs], big_shots, 4242, 2000)
        p = p_ro[:n_pairs]
        z = (freq - p) / np.sqrt(np.clip(p * (1 - p), 1e-12, None) / big_shots)
        print(f'q={q} level={level} (p1={p1}, p2={p2}, ro={ro}): {n_time} pairs exact distribution in {el:.1f}s '
              f'({1000 * el / n_time:.2f} s/1000 pairs); mean|p_ro - exact| = {np.abs(p_ro - exact).mean():.4f}; '
              f'closed form vs Aer sampling at {big_shots} shots on {n_pairs} pairs: max|diff| = '
              f'{np.abs(freq - p).max():.5f}, mean z = {z.mean():+.3f}, sd z = {z.std(ddof=1):.3f}, '
              f'max|z| = {np.abs(z).max():.2f}; asymmetry K(x,y)-K(y,x): mean {asym.mean():.2e} max {asym.max():.2e}',
              flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    ap.add_argument('--batch', type=int, default=2000)
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    print(f'task={a.task} smoke={a.smoke} validate={a.validate} threads={a.threads} numpy={np.__version__} '
          f'pid={os.getpid()}', flush=True)
    if a.validate:
        validate(a.q, a.threads)
    elif a.task is not None and 0 <= a.task < len(ENCODERS) * len(QS) * len(SEEDS):
        run_task(a.task, a.threads, a.batch, a.smoke)
    else:
        sys.exit(f'no task {a.task}')
