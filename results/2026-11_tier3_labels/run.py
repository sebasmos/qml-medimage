#!/usr/bin/env python
"""
run.py -- results/2026-11_tier3_labels, through qml_exact.  Originals: _original/{t3_common,tier3_multiseed,
labels_multiseed,aggregate_tier3_labels}.py.

  C  python run.py tier3  --model medsiglip-448 --q 4 --seeds 0-9 [--n_jobs 8] [--out parts]   (or --index 0-14)
     CV-tuned balanced QSVM (beta x C) vs CV-tuned balanced RBF / linear / logistic regression, same folds.
  G  python run.py labels --model medsiglip-448 --q 4 --label sex_F --seeds 0-4 [--out parts] (or --index 0-29)
     pre-registered other labels (sex_F, age_ge65, view_PA, race_nonwhite, mortality), raw kernels,
     SVC(precomputed, C=1, balanced); Huang s_K on trace-normalised copies.  MedSigLIP/ViT seeds >= 1 take the
     demographics from the RAD-DINO parquet of the same seed, joined on dicom_id (qml_exact.data.attach_metadata).
  python run.py aggregate [args of _original/aggregate_tier3_labels.py]
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, svm  # noqa: E402

# C
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]
BETA_GRID = [0.25, 0.5, 1.0, 2.0]
GAMMA_FACTORS = [0.1, 0.3, 1, 3, 10]
MODEL_LIST_C = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
Q_LIST_C = [4, 6, 8, 11, 16]
# G
MODEL_LIST_G = ['medsiglip-448', 'rad-dino']
Q_LIST_G = [4, 8, 16]
LAMBDA_REL = 1e-2
C_FIXED = 1.0
BETA = 1.0


def hp_str(d):
    return ';'.join(f'{k}={v}' for k, v in d.items())


def run_classical(name, est, grid, Ftr, y_tr, Fte, y_te, cv, n_jobs):
    t0 = time.time()
    gs = GridSearchCV(est, grid, scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
    gs.fit(Ftr, y_tr)
    best = gs.best_estimator_
    row = svm.test_metrics(y_te, best.predict(Fte), best.decision_function(Fte))
    row.update({'method': name, 'hyperparams': hp_str(gs.best_params_), 'cv_f1': float(gs.best_score_),
                'fit_sec': round(time.time() - t0, 3), 'n_sv': int(best.n_support_.sum()) if hasattr(best, 'n_support_') else -1})
    return row


def run_tier3(model, q, seeds, out_dir, n_jobs):
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_insurance(model, seed)
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
        del X
        Ftr, Fte = data.prepare_features(q, X_tr, X_te)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(cv.split(Ftr, y_tr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(y_tr), 'n_test': len(y_te),
                  'train_pos': int(y_tr.sum()), 'test_pos': int(y_te.sum()), 'positive_class': classes[1],
                  'source_file': fname}

        # ---- QSVM: one kernel per beta, CV over C on sub-blocks
        t1 = time.time()
        cv_table, kern = {}, {}
        for beta in BETA_GRID:
            K_tr, K_te = kernels.quantum_kernels(Ftr, Fte, beta=beta)
            kern[beta] = (K_tr, K_te)
            for C, s in svm.cv_f1_precomputed(K_tr, y_tr, folds, C_GRID).items():
                cv_table[(beta, C)] = s
        best_key = max(cv_table, key=lambda k: (cv_table[k], -BETA_GRID.index(k[0]), -C_GRID.index(k[1])))
        beta_b, C_b = best_key
        K_tr, K_te = kern[beta_b]
        rq = svm.fit_precomputed(K_tr, y_tr, K_te, y_te, C_b, seed)
        rq.update({'method': 'qsvm_tuned', 'hyperparams': hp_str({'beta': beta_b, 'C': C_b}),
                   'cv_f1': cv_table[best_key],
                   'cv_f1_beta1_C1': cv_table[(1.0, 1)],
                   'cv_table': '|'.join(f'{b}:{C}:{s:.4f}' for (b, C), s in cv_table.items()),
                   'fit_sec': round(time.time() - t1, 3)})
        rows.append({**common, **rq})
        del kern, K_tr, K_te

        # ---- classical, same folds
        gs = kernels.gamma_scale(Ftr)
        rr = run_classical('rbf_tuned', SVC(kernel='rbf', class_weight='balanced', random_state=seed),
                           {'C': C_GRID, 'gamma': [f * gs for f in GAMMA_FACTORS]}, Ftr, y_tr, Fte, y_te, cv, n_jobs)
        gam = float(rr['hyperparams'].split('gamma=')[1])
        rr['hyperparams'] += f';gamma_factor={gam / gs:.4g};gamma_scale={gs:.6g}'
        rows.append({**common, **rr})
        rl = run_classical('linear_tuned', SVC(kernel='linear', class_weight='balanced', random_state=seed),
                           {'C': C_GRID}, Ftr, y_tr, Fte, y_te, cv, n_jobs)
        rows.append({**common, **rl})
        rg = run_classical('logreg_tuned', LogisticRegression(class_weight='balanced', max_iter=5000),
                           {'C': C_GRID}, Ftr, y_tr, Fte, y_te, cv, n_jobs)
        rows.append({**common, **rg})
        print(f'{model} q={q} seed={seed} n_train={len(y_tr)} n_test={len(y_te)} test_pos={int(y_te.sum())} '
              f'| qsvm beta={beta_b} C={C_b} cv={cv_table[best_key]:.4f} f1={rq["test_f1"]:.4f} '
              f'| rbf {rr["hyperparams"].split(";gamma_scale")[0]} f1={rr["test_f1"]:.4f} '
              f'| lin {rl["hyperparams"]} f1={rl["test_f1"]:.4f} | logreg {rg["hyperparams"]} f1={rg["test_f1"]:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)


def run_labels(model, q, label, seeds, out_dir):
    rows, crows = [], []
    for seed in seeds:
        t0 = time.time()
        X, meta, fname = data.load_embeddings(model, seed)
        meta, meta_src = data.attach_metadata(model, seed, meta)
        y_all, ok = data.make_label(meta, label)
        X, y = X[ok], y_all[ok]
        n_dropped = int((~ok).sum())
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
        del X
        Ftr, Fte = data.prepare_features(q, X_tr, X_te)
        N = len(y_tr)
        gam = kernels.gamma_scale(Ftr)
        Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=BETA)
        Kr_tr, Kr_te = kernels.rbf_kernels(Ftr, Fte, gam)
        kern = {'qsvm_bal': (Kq_tr, Kq_te), 'linear_bal': (Ftr @ Ftr.T, Fte @ Ftr.T), 'rbf_bal': (Kr_tr, Kr_te)}
        common = {'model': model, 'q': q, 'label': label, 'seed': seed, 'n_rows': len(y), 'n_dropped_na': n_dropped,
                  'n_train': N, 'n_test': len(y_te), 'train_pos': int(y_tr.sum()), 'test_pos': int(y_te.sum()),
                  'pos_frac': float(y.mean()), 'positive': data.LABELS[label][2], 'meta_source': meta_src,
                  'gamma_scale': gam, 'source_file': fname}
        res = {}
        for name, (Ktr, Kte) in kern.items():
            r = svm.fit_precomputed(Ktr, y_tr, Kte, y_te, C_FIXED, seed)
            r['method'] = name
            rows.append({**common, **r})
            res[name] = r
        y_pm = (2 * y_tr - 1).astype(np.float64)
        lam = LAMBDA_REL * N
        s = {}
        for name, kname in [('qsvm_bal', 'quantum'), ('linear_bal', 'linear'), ('rbf_bal', 'rbf_scale')]:
            w, V = geometry.eigh_trace_normalised(kern[name][0])
            s_K, s_simple = geometry.model_complexity(w, V, y_pm, lam)
            s[kname] = s_K
            crows.append({**{k: common[k] for k in ['model', 'q', 'label', 'seed', 'n_train', 'train_pos', 'pos_frac']},
                          'kernel': kname, 'lambda_rel': LAMBDA_REL, 'lambda': lam, 's_K': s_K, 's_simple': s_simple, 'N': N})
        print(f'{model} q={q} label={label} seed={seed} meta={meta_src} n={len(y)} pos_frac={y.mean():.3f} '
              f'n_train={N} test_pos={int(y_te.sum())} | f1 q/lin/rbf='
              f'{res["qsvm_bal"]["test_f1"]:.4f}/{res["linear_bal"]["test_f1"]:.4f}/{res["rbf_bal"]["test_f1"]:.4f} '
              f'| s_Q={s["quantum"]:.1f} s_lin={s["linear"]:.1f} s_RBF={s["rbf_scale"]:.1f} ({time.time() - t0:.0f}s)', flush=True)
        del kern, Kq_tr, Kq_te, Kr_tr, Kr_te
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{model}_q{q}_{label}'
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{tag}.csv'), index=False)
    pd.DataFrame(crows).to_csv(os.path.join(out_dir, f'{tag}_complexity.csv'), index=False)
    print(f'wrote {tag}.csv and {tag}_complexity.csv to {out_dir}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['tier3', 'labels', 'aggregate'])
    ap.add_argument('--model')
    ap.add_argument('--q', type=int)
    ap.add_argument('--label', choices=data.LABEL_LIST)
    ap.add_argument('--index', type=int)
    ap.add_argument('--seeds')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    a, rest = ap.parse_known_args()
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    warnings.filterwarnings('ignore')
    if a.mode == 'aggregate':
        spec = importlib.util.spec_from_file_location('aggregate_tier3_labels', os.path.join(HERE, '_original', 'aggregate_tier3_labels.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.argv = ['aggregate_tier3_labels.py'] + rest
        mod.main()
        sys.exit(0)
    if a.mode == 'tier3':
        if a.index is not None:
            a.model = MODEL_LIST_C[a.index // len(Q_LIST_C)]
            a.q = Q_LIST_C[a.index % len(Q_LIST_C)]
        if a.model is None or a.q is None:
            sys.exit('need --model and --q, or --index')
        run_tier3(a.model, a.q, data.parse_seeds(a.seeds or '0-9'), a.out, a.n_jobs)
    else:
        if a.index is not None:
            nl, nq = len(data.LABEL_LIST), len(Q_LIST_G)
            a.model = MODEL_LIST_G[a.index // (nq * nl)]
            a.q = Q_LIST_G[(a.index // nl) % nq]
            a.label = data.LABEL_LIST[a.index % nl]
        if a.model is None or a.q is None or a.label is None:
            sys.exit('need --model, --q and --label, or --index')
        run_labels(a.model, a.q, a.label, data.parse_seeds(a.seeds or '0-4'), a.out)
