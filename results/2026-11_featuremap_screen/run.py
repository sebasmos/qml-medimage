#!/usr/bin/env python
"""
run.py -- results/2026-11_featuremap_screen (experiment H: 12 feature maps, geometry, synthetic labels),
through qml_exact.  Originals: _original/featuremap_screen.py, _original/aggregate_screen.py,
_original/validate_sim.py (needs qiskit; validates qml_exact.kernels.Sim against qiskit Statevector).

  python run.py --model medsiglip-448 --variant bsp_b1 --q 4 --seeds 0-2 [--out parts]   (or --index 0-119)
  python run.py --aggregate                                                               (_original/aggregate_screen.py)
Writes <model>_<variant>_q<q>.csv and <model>_<variant>_q<q>_synthetic.csv with the original columns.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, svm  # noqa: E402

Q_LIST = [4, 6, 8, 11, 16]
MODEL_LIST = ['medsiglip-448', 'rad-dino']
VARIANTS, VARIANT_NAMES = kernels.VARIANTS, kernels.VARIANT_NAMES
LAMBDA_MAIN = 1e-2
LAMBDA_EXTRA = 1e-3


def run(model, variant_name, q, seeds, out_dir):
    variant = kernels.variant_by_name(variant_name)
    rows, syn_rows = [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, q, seed)
        del X
        N = len(y_tr)
        y_pm = (2 * y_tr - 1).astype(np.float64)
        gamma = 1.0 / (F_tr.shape[1] * F_tr.var())
        kern = {'linear': (F_tr @ F_tr.T, F_te @ F_tr.T),
                'rbf_scale': (rbf_kernel(F_tr, gamma=gamma), rbf_kernel(F_te, F_tr, gamma=gamma))}
        Kq_tr, Kq_te, extra = kernels.featuremap_kernels(variant, F_tr, F_te)
        kern['quantum'] = (Kq_tr, Kq_te)
        t_k = time.time() - t0
        note = kernels.validate_vs_saved(model, q, seed, Kq_tr, Kq_te) if variant_name == 'bsp_b1' else ''

        row = {'model': model, 'variant': variant_name, 'family': variant[1], 'beta': variant[2]['beta'],
               'reps': variant[2]['reps'], 'q': q, 'seed': seed, 'N': N, 'n_test': len(y_te),
               'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()), 'rbf_gamma': gamma}
        row.update(extra)
        row.update(geometry.concentration(Kq_tr))
        cr = geometry.concentration(kern['rbf_scale'][0])
        row.update({'rbf_offdiag_mean': cr['offdiag_mean'], 'rbf_eff_rank': cr['eff_rank'],
                    'lin_eff_rank': geometry.eff_rank(kern['linear'][0])})
        row['test_offdiag_mean'] = float(Kq_te.mean())

        eig = {k: geometry.eigh_trace_normalised(kern[k][0]) for k in kern}
        row.update(geometry.geometry_block(eig, y_pm, LAMBDA_MAIN * N, ''))
        row.update(geometry.geometry_block(eig, y_pm, LAMBDA_EXTRA * N, '_lam1e-3'))
        for k, short in [('quantum', 'q'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
            row[f'kta_{short}'] = geometry.kta_and_label_variance(kern[k][0], y_pm)[0]
        t_g = time.time() - t0 - t_k

        for k, short in [('quantum', 'qsvm'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
            r = svm.fit_svc(kern[k][0], y_tr, kern[k][1], y_te, balanced=True)
            row.update({f'{short}_bal_{m}': v for m, v in r.items()})
        r = svm.fit_svc(Kq_tr, y_tr, Kq_te, y_te, balanced=False)
        row.update({f'qsvm_unbal_{m}': v for m, v in r.items()})
        t_s = time.time() - t0 - t_k - t_g

        syn = geometry.synthetic_labels(Kq_tr, kern['rbf_scale'][0], LAMBDA_MAIN)
        row['g_centred_rbf_to_q'] = syn['g_centred_rbf_to_q']
        for lab in ['huang', 'top1']:
            ys = syn[lab]
            y01 = (ys > 0).astype(int)
            sr = {'model': model, 'variant': variant_name, 'q': q, 'seed': seed, 'label': lab, 'N': N,
                  'pos_frac': float(y01.mean()), 'huang_top_eig': syn['huang_top_eig'] if lab == 'huang' else np.nan,
                  'g_rbf_to_q': row['g_rbf_to_q'], 'g_centred_rbf_to_q': syn['g_centred_rbf_to_q'],
                  'agree_insurance': float(max((y01 == y_tr).mean(), 1 - (y01 == y_tr).mean()))}
            for k, short in [('quantum', 'q'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
                sr[f's_{short}'] = geometry.model_complexity(*eig[k], ys, LAMBDA_MAIN * N)[0]
            sr['ratio_rbf'] = sr['s_rbf'] / (row['g_rbf_to_q'] ** 2 * sr['s_q']) if sr['s_q'] > 0 else np.nan
            if 0 < y01.sum() < N - 5 and y01.sum() >= 5:
                for k, short in [('quantum', 'qsvm'), ('rbf_scale', 'rbf'), ('linear', 'lin')]:
                    f1, acc, auc = svm.cv_svc(kern[k][0], y01, seed=seed)
                    sr.update({f'{short}_cv_f1': f1, f'{short}_cv_acc': acc, f'{short}_cv_auc': auc})
            syn_rows.append(sr)
        t_y = time.time() - t0 - t_k - t_g - t_s
        row.update({'note': note, 'sec_kernels': round(t_k, 1), 'sec_geometry': round(t_g, 1),
                    'sec_svm': round(t_s, 1), 'sec_synthetic': round(t_y, 1)})
        rows.append(row)
        sh = [s for s in syn_rows if s['seed'] == seed and s['label'] == 'huang'][0]
        print(f'{model} {variant_name} q={q} seed={seed} N={N} offdiag={row["offdiag_mean"]:.4f} '
              f'ER={row["eff_rank"]:.1f} g(rbf->Q)={row["g_rbf_to_q"]:.3f} g(Q->rbf)={row["g_q_to_rbf"]:.3f} '
              f'g(lin->Q)={row["g_lin_to_q"]:.3f} ratio_rbf={row["ratio_rbf"]:.3f} KTA_q={row["kta_q"]:.4f} '
              f'F1 qsvm_bal/rbf_bal/lin_bal={row["qsvm_bal_f1"]:.3f}/{row["rbf_bal_f1"]:.3f}/{row["lin_bal_f1"]:.3f} '
              f'| huang-label pos={sh["pos_frac"]:.2f} ratio={sh["ratio_rbf"]:.2f} '
              f'cvF1 q/rbf={sh.get("qsvm_cv_f1", np.nan):.3f}/{sh.get("rbf_cv_f1", np.nan):.3f} '
              f'{note} [{t_k:.0f}s/{t_g:.0f}s/{t_s:.0f}s/{t_y:.0f}s]', flush=True)
        del kern, eig, Kq_tr, Kq_te

    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_{variant_name}_q{q}'
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{tag}.csv'), index=False)
    pd.DataFrame(syn_rows).to_csv(os.path.join(out_dir, f'{tag}_synthetic.csv'), index=False)
    print(f'wrote {tag}.csv, {tag}_synthetic.csv to {out_dir}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--variant', choices=VARIANT_NAMES)
    ap.add_argument('--q', type=int)
    ap.add_argument('--index', type=int, help='SLURM array index: model-major, then variant, then q; 60 per model')
    ap.add_argument('--seeds', default='0-2')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        spec = importlib.util.spec_from_file_location('aggregate_screen', os.path.join(HERE, '_original', 'aggregate_screen.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.HERE, mod.PARTS = HERE, os.path.join(HERE, 'parts')
        mod.main()
        sys.exit(0)
    if a.index is not None:
        per_model = len(VARIANTS) * len(Q_LIST)
        a.model = MODEL_LIST[a.index // per_model]
        rem = a.index % per_model
        a.variant = VARIANT_NAMES[rem // len(Q_LIST)]
        a.q = Q_LIST[rem % len(Q_LIST)]
    if a.model is None or a.variant is None or a.q is None:
        sys.exit('need --model, --variant and --q, or --index')
    run(a.model, a.variant, a.q, data.parse_seeds(a.seeds), a.out)
