#!/usr/bin/env python
"""
labels_multiseed.py -- Experiment G: pre-registered other labels (README section "G: pre-registration").
One (model, q, label), seeds inside the task.

Per seed: label from t3_common.LABELS (positive = pre-specified minority), rows with a missing label
dropped; split_like_qsvm stratified on that label (random_state=seed); data_prepare_cv(q, train, test);
raw kernels quantum (beta = 1), linear F F^T, rbf gamma = 'scale'; SVC(precomputed, C=1, balanced) on
each; test F1 of the positive class, accuracy, AUC of decision_function, n_pred_pos, collapse.
Huang model complexity s_K / s_simple with lam = 1e-2 N on trace-normalised copies of the three train
kernels (y in {-1, +1}). Outputs <out>/<model>_q<q>_<label>.csv and
<out>/<model>_q<q>_<label>_complexity.csv. Aggregates only.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t3_common as T  # noqa: E402

MODEL_LIST = ['medsiglip-448', 'rad-dino']
Q_LIST = [4, 8, 16]
LAMBDA_REL = 1e-2
C_FIXED = 1.0
BETA = 1.0


def run(model, q, label, seeds, out_dir):
    rows, crows = [], []
    for seed in seeds:
        t0 = time.time()
        X, meta, fname = T.load_embeddings(model, seed)
        meta, meta_src = T.attach_metadata(model, seed, meta)
        y_all, ok = T.make_label(meta, label)
        X, y = X[ok], y_all[ok]
        n_dropped = int((~ok).sum())
        X_tr, y_tr, _, _, X_te, y_te = T.split_like_qsvm(X, y, seed)
        del X
        Ftr, Fte = T.data_prepare_cv(q, X_tr, X_te, fix_leakage=False, pi_angles=False)
        Ftr = np.asarray(Ftr, dtype=np.float64)
        Fte = np.asarray(Fte, dtype=np.float64)
        N = len(y_tr)
        gam = T.gamma_scale(Ftr)
        Kq_tr, Kq_te = T.quantum_kernels(Ftr, Fte, beta=BETA)
        Kr_tr, Kr_te = T.rbf_kernels(Ftr, Fte, gam)
        kernels = {'qsvm_bal': (Kq_tr, Kq_te), 'linear_bal': (Ftr @ Ftr.T, Fte @ Ftr.T), 'rbf_bal': (Kr_tr, Kr_te)}
        common = {'model': model, 'q': q, 'label': label, 'seed': seed, 'n_rows': len(y), 'n_dropped_na': n_dropped,
                  'n_train': N, 'n_test': len(y_te), 'train_pos': int(y_tr.sum()), 'test_pos': int(y_te.sum()),
                  'pos_frac': float(y.mean()), 'positive': T.LABELS[label][2], 'meta_source': meta_src,
                  'gamma_scale': gam, 'source_file': fname}
        res = {}
        for name, (Ktr, Kte) in kernels.items():
            r = T.fit_precomputed(Ktr, y_tr, Kte, y_te, C_FIXED, seed)
            r['method'] = name
            rows.append({**common, **r})
            res[name] = r
        # Huang complexity on trace-normalised train kernels
        y_pm = (2 * y_tr - 1).astype(np.float64)
        lam = LAMBDA_REL * N
        s = {}
        for name, kname in [('qsvm_bal', 'quantum'), ('linear_bal', 'linear'), ('rbf_bal', 'rbf_scale')]:
            w, V = sla.eigh(T.trace_normalise(kernels[name][0]))
            s_K, s_simple = T.model_complexity(w, V, y_pm, lam)
            s[kname] = s_K
            crows.append({**{k: common[k] for k in ['model', 'q', 'label', 'seed', 'n_train', 'train_pos', 'pos_frac']},
                          'kernel': kname, 'lambda_rel': LAMBDA_REL, 'lambda': lam, 's_K': s_K, 's_simple': s_simple, 'N': N})
        print(f'{model} q={q} label={label} seed={seed} meta={meta_src} n={len(y)} pos_frac={y.mean():.3f} '
              f'n_train={N} test_pos={int(y_te.sum())} | f1 q/lin/rbf='
              f'{res["qsvm_bal"]["test_f1"]:.4f}/{res["linear_bal"]["test_f1"]:.4f}/{res["rbf_bal"]["test_f1"]:.4f} '
              f'npos={res["qsvm_bal"]["n_pred_pos"]}/{res["linear_bal"]["n_pred_pos"]}/{res["rbf_bal"]["n_pred_pos"]} '
              f'| s_Q={s["quantum"]:.1f} s_lin={s["linear"]:.1f} s_RBF={s["rbf_scale"]:.1f} ({time.time() - t0:.0f}s)', flush=True)
        del kernels, Kq_tr, Kq_te, Kr_tr, Kr_te
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_q{q}_{label}'
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{tag}.csv'), index=False)
    pd.DataFrame(crows).to_csv(os.path.join(out_dir, f'{tag}_complexity.csv'), index=False)
    print(f'wrote {tag}.csv and {tag}_complexity.csv to {out_dir}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODEL_LIST)
    ap.add_argument('--q', type=int)
    ap.add_argument('--label', choices=T.LABEL_LIST)
    ap.add_argument('--index', type=int, help='array index 0-29 -> (model, q, label), model-major then q then label')
    ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--out', default=os.path.join(T.REPO, 'results/2026-11_tier3_labels/parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.index is not None:
        nl, nq = len(T.LABEL_LIST), len(Q_LIST)
        a.model = MODEL_LIST[a.index // (nq * nl)]
        a.q = Q_LIST[(a.index // nl) % nq]
        a.label = T.LABEL_LIST[a.index % nl]
    if a.model is None or a.q is None or a.label is None:
        sys.exit('need --model, --q and --label, or --index')
    run(a.model, a.q, a.label, T.parse_seeds(a.seeds), a.out)
