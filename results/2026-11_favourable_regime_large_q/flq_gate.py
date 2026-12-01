#!/usr/bin/env python
"""
flq_gate.py -- results/2026-11_favourable_regime_large_q: the gates of RUNBOOK section 4 on the matrix product state
routine, before any production job.

  python flq_gate.py --gate exact --model rad-dino --q 16      (q = 16, 20, 24)
      The matrix product state kernel (bond dimension 4) against exact state vectors: on all pairs among 64 rows
      drawn at random from the unit (2,016 pairs), and on the full kernel of the unit where --full is given
      (q = 16: the stored state-vector code; q = 20: the new state-vector code).
  python flq_gate.py --gate bond --model rad-dino --q 28       (q = 28, 32; also run at 16, 20, 24)
      Convergence in the bond dimension: bond dimension 8 against 4 on the same sample of pairs and, with --full,
      on the full kernel; bond dimension 2 is run as a control that must fail.
  python flq_gate.py --gate sv28 --model rad-dino --q 28 --rows 16
      Extra check: exact state vectors at 28 qubits on all pairs among a few random rows.

Units: seed 0 of each encoder, rows and features by the stored path.  Output: one JSON of aggregates per gate, encoder
and q under /orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/gate (no rows, kernels or identifiers).
"""
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import flq_kernels as K  # noqa: E402
import flq_run as R  # noqa: E402

TOL = R.TOL_K
OUT = os.path.join(R.SCR, 'gate')
N_SAMPLE = 64


def features(model, q, seed):
    R.load_code()
    X, y_ins, _, _ = R.data.load_xy_model(model, seed)
    X_tr, _, _, _, X_te, _ = R.data.split_like_qsvm(X, y_ins, seed)
    del X
    F_tr, F_te = R.data.prepare_features(q, X_tr, X_te)
    return np.vstack([F_tr, F_te])


def offmax(A, B):
    """Largest |difference| over the pairs i < j, and over the diagonal."""
    d = np.abs(np.asarray(A) - np.asarray(B))
    iu = np.triu_indices(len(d), 1)
    return float(d[iu].max()), float(np.diag(d).max())


def exact_gram(F, q, a, backend, stored=False):
    if stored:
        psi = R.kernels.statevectors(R.kernels.Sim(q), F, 'bsp', 2)
        return R.kernels.gram_abs2(psi, psi), 'stored state-vector code (qml_exact.kernels, CPU)'
    if backend == 'cupy':
        return K.sv_gram(F, log=R.log)[0], 'new state-vector code, GPU ' + R.gpu_name()
    return K.sv_gram_cpu(F, threads=a.n_jobs, mem_bytes=a.mem_gb * 1e9, log=R.log)[0], 'new state-vector code, CPU'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', choices=['exact', 'bond', 'sv28'], required=True)
    ap.add_argument('--model', choices=R.MODEL_LIST, required=True)
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rows', type=int, default=N_SAMPLE)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--mem_gb', type=float, default=40.0)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    name = f'{a.gate}_{R.MODEL_LABEL[a.model]}_q{a.q}_s{a.seed}' + ('_full' if a.full else '')
    dest = os.path.join(OUT, name + '.json')
    if os.path.exists(dest):
        R.log(f'skip (done): {name}')
        return
    t0 = time.time()
    xp, backend = K.get_xp(not a.cpu)
    F_u = features(a.model, a.q, a.seed)
    rng = np.random.RandomState(20261120 + a.q)
    rows = np.sort(rng.choice(len(F_u), size=a.rows, replace=False))
    Fs = F_u[rows]
    out = {'gate': a.gate, 'model': R.MODEL_LABEL[a.model], 'q': a.q, 'seed': a.seed, 'n_rows_unit': int(len(F_u)), 'n_rows_sample': int(a.rows),
           'n_pairs_sample': int(a.rows * (a.rows - 1) // 2), 'tolerance': TOL, 'backend': backend, 'full_kernel': int(a.full)}
    T4, d4 = K.mps_svd_states(Fs, 4)
    K4 = K.mps_gram(T4, T4, 'first', xp=xp)
    Km = K.mps_gram(K.mpo_tensors(Fs), K.mpo_tensors(Fs), 'sum', xp=xp)
    out.update({'discarded_weight_chi4_max': float(d4.max()), 'sample_max_abs_chi4_vs_circuit_tensor_network': offmax(K4, Km)[0],
                'sample_max_abs_diag_minus_1_chi4': float(np.abs(np.diag(K4) - 1.0).max())})
    if a.gate == 'exact':
        Ke, how = exact_gram(Fs, a.q, a, backend)
        out['exact_by'] = how
        out['sample_max_abs_chi4_vs_exact'], out['sample_max_abs_chi4_vs_exact_diagonal'] = offmax(K4, Ke)
        out['sample_max_abs_circuit_tensor_network_vs_exact'] = offmax(Km, Ke)[0]
        out['sample_n_rounded_entries_differ_chi4_vs_exact'] = int((K.as_stored(K4) != K.as_stored(Ke)).sum())
        if a.q in R.Q_STORED:
            Ks, _ = exact_gram(Fs, a.q, a, backend, stored=True)
            out['sample_max_abs_new_state_vector_vs_stored_code'] = offmax(Ke, Ks)[0]
            out['sample_max_abs_chi4_vs_stored_code'] = offmax(K4, Ks)[0]
        ok = [out['sample_max_abs_chi4_vs_exact'], out['sample_max_abs_chi4_vs_exact_diagonal']]
        if a.full:
            Kf, i4 = K.mps_svd_gram(F_u, 4, xp=xp)
            Ke_f, how_f = exact_gram(F_u, a.q, a, backend, stored=(a.q in R.Q_STORED))
            out['full_exact_by'] = how_f
            out['full_n_pairs'] = int(len(F_u) * (len(F_u) - 1) // 2)
            out['full_max_abs_chi4_vs_exact'], out['full_max_abs_chi4_vs_exact_diagonal'] = offmax(Kf, Ke_f)
            out['full_discarded_weight_chi4_max'] = i4['mps_discarded_weight_max']
            out['full_n_rounded_entries_differ_chi4_vs_exact'] = int((K.as_stored(Kf) != K.as_stored(Ke_f)).sum())
            ok += [out['full_max_abs_chi4_vs_exact'], out['full_max_abs_chi4_vs_exact_diagonal']]
        out['passed'] = int(max(ok) <= TOL)
    elif a.gate == 'bond':
        T8, d8 = K.mps_svd_states(Fs, 8)
        K8 = K.mps_gram(T8, T8, 'first', xp=xp)
        T2, d2 = K.mps_svd_states(Fs, 2)
        K2 = K.mps_gram(T2, T2, 'first', xp=xp)
        out.update({'discarded_weight_chi8_max': float(d8.max()), 'discarded_weight_chi2_max': float(d2.max()),
                    'sample_max_abs_chi8_vs_chi4': max(offmax(K8, K4)), 'sample_max_abs_chi2_vs_chi4': max(offmax(K2, K4))})
        ok = [out['sample_max_abs_chi8_vs_chi4']]
        if a.full:
            Kf4, i4 = K.mps_svd_gram(F_u, 4, xp=xp)
            Kf8, i8 = K.mps_svd_gram(F_u, 8, xp=xp)
            Kfm, _ = K.mpo_gram(F_u, xp=xp)
            out.update({'full_n_pairs': int(len(F_u) * (len(F_u) - 1) // 2), 'full_max_abs_chi8_vs_chi4': max(offmax(Kf8, Kf4)),
                        'full_max_abs_chi4_vs_circuit_tensor_network': max(offmax(Kf4, Kfm)),
                        'full_discarded_weight_chi4_max': i4['mps_discarded_weight_max'], 'full_discarded_weight_chi8_max': i8['mps_discarded_weight_max'],
                        'full_n_rounded_entries_differ_chi8_vs_chi4': int((K.as_stored(Kf8) != K.as_stored(Kf4)).sum())})
            ok.append(out['full_max_abs_chi8_vs_chi4'])
        out['passed'] = int(max(ok) <= TOL)
        out['control_chi2_differs'] = int(out['sample_max_abs_chi2_vs_chi4'] > TOL)
    else:
        Ke, how = exact_gram(Fs, a.q, a, backend)
        out['exact_by'] = how
        out['sample_max_abs_chi4_vs_exact'], out['sample_max_abs_chi4_vs_exact_diagonal'] = offmax(K4, Ke)
        out['sample_max_abs_circuit_tensor_network_vs_exact'] = offmax(Km, Ke)[0]
        out['passed'] = int(max(out['sample_max_abs_chi4_vs_exact'], out['sample_max_abs_chi4_vs_exact_diagonal']) <= TOL)
    out.update(R.provenance(t0))
    R.write_json(dest, out)
    R.log(f'{name}: ' + '; '.join(f'{k}={v:.2e}' if isinstance(v, float) else f'{k}={v}' for k, v in out.items()
                                  if k.startswith(('sample_', 'full_', 'discarded', 'passed', 'control'))) + f' [{out["sec"]:.0f}s, {backend}]')


if __name__ == '__main__':
    main()
