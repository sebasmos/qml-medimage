#!/usr/bin/env python
"""fdp_s20_run.py: Item D Tier 2b comparator controls (< 500 CPU hours each) with training-only
MinMax rescaling (fix_leakage=True) on the 20 original subsets (seeds 0..19, bsp_r2, 200 units).

Clears the transductive caveat in supp_leads.tex:71 side by side with the 18 patient-disjoint groups.
Imports fdp_ctrl_run.py and stored comparator scripts directly without editing any stored file.
Writes one atomic aggregate CSV per (model, q, seed) under parts/s20_t2b_*.csv (or smoke/ when --smoke).
Zero patient IDs, row indices, embeddings, labels, kernels, or per-row predictions are written or printed.
"""
import argparse
import gc
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
QCP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp')

sys.path.insert(0, REPO)
sys.path.insert(0, QCP_DIR)
sys.path.insert(0, HERE)
_pp = os.environ.get('PYTHONPATH', '')
os.environ['PYTHONPATH'] = ':'.join(x for x in (HERE, QCP_DIR, REPO, _pp) if x)

warnings.filterwarnings('ignore', category=ConvergenceWarning)

import fdp_ctrl_run as CTRL
wg2, cmp, G, qcp = CTRL.wg2, CTRL.cmp, CTRL.G, CTRL.qcp
VARIANT = 'bsp_r2'
N_SEEDS = 20


def run_one_s20(model, q, seed, n_jobs, out_dir, verify_stored=False):
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f's20_t2b_{wg2.MODEL_LABEL[model]}_{VARIANT}_q{int(q)}_s{int(seed):02d}.csv')
    if os.path.exists(dest):
        print(f'skip (done): {os.path.basename(dest)}', flush=True)
        return

    t0 = time.time()
    s = int(seed)
    X, y_ins, _, _ = wg2.data.load_xy_model(model, s)
    X_tr, _, _, _, X_te, _ = wg2.data.split_like_qsvm(X, y_ins, s)
    del X
    F_tr, F_te = wg2.data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    test_out = int((np.abs(F_te) > 1.0 + 1e-12).any(axis=1).sum())
    max_te_ang = float(np.abs(F_te).max())
    sc = StandardScaler().fit(X_tr)
    G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
    del X_tr, X_te

    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    Kq_u, _, _ = wg2.kernels.featuremap_kernels(wg2.kernels.variant_by_name(VARIANT), F_u, F_u[:1])
    s_pca = wg2.kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = wg2.geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    del Kr_u
    y01 = wg2.canonical(syn['huang'])
    y_tr, y_te = y01[:N], y01[N:]
    t_k = time.time() - t0

    row = {
        'cohort': 'seeds20', 'prep': 'train_only', 'model': wg2.MODEL_LABEL[model], 'variant': VARIANT,
        'q': int(q), 'seed': s, 'label': 'huang',
        'n_train': N, 'n_test': n_te,
        'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
        'test_rows_outside_range': test_out, 'max_abs_test_angle': max_te_ang,
        'rbf_gamma_scale': float(s_pca), 'full_gamma_scale': float(1.0 / (G_tr.shape[1] * G_tr.var())),
        'cap_q': wg2.CAP_Q, 'cap_rbf': wg2.CAP_RBF, 'cap_full': wg2.CAP_FULL,
        'host': os.uname().nodename,
    }
    ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and
          min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
    row['degenerate'] = int(not ok)

    if ok:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=s).split(np.zeros(N), y_tr))
        row.update(CTRL.arm_quantum_with_nocap(Kq_u[:N, :N], y_tr, Kq_u[N:, :N], y_te, folds, s, n_jobs))
        row.update(cmp.arm_krr('krr_q', [('quantum', float('nan'), lambda: Kq_u)], y_tr, y_te, s))
        del Kq_u

        row.update(CTRL.arm_rbf_with_nocap(F_tr, y_tr, F_te, y_te, folds, s_pca, s, n_jobs))
        row.update(wg2.arm_classical('lin', 'lin', F_tr, y_tr, F_te, y_te, s, n_jobs))
        row.update(wg2.arm_classical('pca_logreg', 'logreg', F_tr, y_tr, F_te, y_te, s, n_jobs))
        row.update(wg2.arm_classical('full_rbf', 'rbf', G_tr, y_tr, G_te, y_te, s, n_jobs,
                                     s=row['full_gamma_scale'], cap=wg2.CAP_FULL))
        row.update(wg2.arm_classical('full_logreg', 'logreg', G_tr, y_tr, G_te, y_te, s, n_jobs))

        grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g)))
                 for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
        row.update(cmp.arm_krr('krr_rbf', grams, y_tr, y_te, s))
        row.update(cmp.arm_grid('pca_hgb_rt', 'hgb', F_tr, y_tr, F_te, y_te, s, n_jobs))
        row.update(CTRL.run_mlp_stages('pca', F_tr, y_tr, F_te, y_te, folds, [0, 1], s, n_jobs, do_check_path=False))
        row.update(CTRL.run_mlp_stages('full', G_tr, y_tr, G_te, y_te, folds, [0], s, n_jobs, do_check_path=False))

        if verify_stored:
            fto_p = os.path.join(RESULTS, '2026-11_favourable_regime_train_only', 'parts',
                                 f'{wg2.MODEL_LABEL[model]}_{VARIANT}_q{int(q)}_s{s}.csv')
            ref = pd.read_csv(fto_p)
            ref_h = ref[ref.label == 'huang'].iloc[0]
            assert abs(row['pos_frac_train'] - float(ref_h['pos_frac_train'])) < 1e-12
            assert abs(row['test_rows_outside_range'] - int(ref_h['test_rows_outside_range'])) == 0
            assert abs(row['k0_q_acc'] - float(ref_h['q_tuned_acc'])) < 1e-12
            print(f's20 smoke verify vs stored fto ({wg2.MODEL_LABEL[model]} q={q} s={s}): '
                  f'k0_q_acc={row["k0_q_acc"]:.6f} == stored {float(ref_h["q_tuned_acc"]):.6f} PASS', flush=True)

    row['sec_kernels'] = round(t_k, 1)
    row['sec_total'] = round(time.time() - t0, 1)
    tmp = dest + f'.tmp{os.getpid()}'
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    if ok:
        print(f"s20_t2b {row['model']} q={q} s={s:02d} (out={test_out}) | q5={row['k5_q_acc']:.3f} rbf5={row['k5_rbf_acc']:.3f} "
              f"rbf5nc={row['k5_rbf_nocap_acc']:.3f}(cap50m={row['rbf_k5_cv_capped_50m']}) "
              f"krr_q={row['krr_q_acc']:.3f} krr_r={row['krr_rbf_acc']:.3f} "
              f"mlp0={row['pca_mlp_s0_acc']:.3f} mlp1={row['pca_mlp_s1_acc']:.3f} "
              f"hgb={row['pca_hgb_rt_acc']:.3f} [{row['sec_kernels']:.0f}s kern, {row['sec_total']:.0f}s tot]",
              flush=True)
    gc.collect()


def all_units():
    """All 200 bsp_r2 units on the 20 original subsets ordered by (q, model, seed)."""
    return [(m, q, s) for q in wg2.Q_LIST for m in wg2.MODEL_LIST for s in range(N_SEEDS)]


def run_task(task_id, n_jobs, out_dir):
    assert 0 <= task_id < 50, f'task_id out of range: {task_id}'
    units = all_units()[task_id::50]
    print(f's20_t2b task={task_id} n_units={len(units)} units={units} n_jobs={n_jobs} host={os.uname().nodename}', flush=True)
    for model, q, s in units:
        run_one_s20(model, q, s, n_jobs, out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--task', type=int)
    ap.add_argument('--model', choices=wg2.MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    a = ap.parse_args()

    if a.smoke:
        run_one_s20('rad-dino', 4, 0, a.n_jobs, os.path.join(HERE, 'smoke'), verify_stored=True)
    elif a.task is not None:
        run_task(a.task, a.n_jobs, a.out)
    elif a.seed is not None:
        models = [a.model] if a.model else wg2.MODEL_LIST
        qs = [a.q] if a.q else wg2.Q_LIST
        for model in models:
            for q in qs:
                run_one_s20(model, q, a.seed, a.n_jobs, a.out)
    else:
        sys.exit('specify --smoke, --task <0..49>, or --seed <0..19>')
    print('fdp_s20_run finished', flush=True)


if __name__ == '__main__':
    main()
