#!/usr/bin/env python
"""dp_run.py: Bands A, B, C and tuned quantum arm on 18 patient-disjoint pool subsets.

Design and fixed rules: RUNBOOK.md of this folder.
Imports stored band scripts directly without modifying them:
  - results/2026-11_rerun_v2/run.py
  - results/2026-11_method_best_classical/run.py
  - results/2026-11_bands_tuned_quantum/run.py

Outputs: aggregate metrics per (prep, model, q, subset, classifier) only in parts/ (or smoke/ when --smoke).
Zero patient IDs, row indices, embeddings, labels, kernels, or per-row predictions are written or printed.
Resumable: completed unit CSVs are skipped cleanly on --requeue.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import warnings

N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
POOL_DIR = os.path.join(REPO, 'work', 's5_scale')
META = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'

SHUFFLE_SEED = 20261125
N_POOL = 42837
N_SUB = 2370
K_SUBSETS = N_POOL // N_SUB  # 18

MODELS = ['medsiglip-v2', 'rad-dino']
POOL_FILES = {'medsiglip-v2': 'pool_medsiglip.npz', 'rad-dino': 'pool_rad-dino.npz'}
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
QS_SMALL = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]
PREPS = ['train_only', 'transductive']

CELL_CLASSIFIERS = [
    'qsvm_unbal', 'q_C1_b1', 'q_C1_b0.25', 'q_tuned_base', 'q_tuned_ext',
    'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal',
    'rbf_tuned_base', 'rbf_tuned_ext',
    'pca:logreg', 'pca:svm_rbf', 'pca:rf', 'pca:hgb', 'pca:mlp',
]


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')
B = load_script('best_classical_run', '2026-11_method_best_classical/run.py')
TQ = load_script('tq_run', '2026-11_bands_tuned_quantum/run.py')
data, kernels, svm = R.data, R.kernels, R.svm


def make_subsets(n_pool=N_POOL):
    rng = np.random.RandomState(SHUFFLE_SEED)
    perm = rng.permutation(n_pool)
    return [np.sort(perm[k * N_SUB:(k + 1) * N_SUB]) for k in range(K_SUBSETS)]


def load_pool(model):
    path = os.path.join(POOL_DIR, POOL_FILES[model])
    p = np.load(path)
    X = p['X'].astype(np.float64)
    y = p['y'].astype(np.int64)
    assert len(X) == N_POOL and len(y) == N_POOL, (model, X.shape, y.shape)
    return X, y


def check_partition(out_json=None):
    p_ms = np.load(os.path.join(POOL_DIR, POOL_FILES['medsiglip-v2']))
    p_rd = np.load(os.path.join(POOL_DIR, POOL_FILES['rad-dino']))
    assert len(p_ms['y']) == N_POOL and len(p_rd['y']) == N_POOL
    assert np.array_equal(p_ms['y'], p_rd['y']), 'pool labels differ between encoders'
    assert np.array_equal(p_ms['dicom_id'], p_rd['dicom_id']), 'pool dicom_id order differs between encoders'
    meta = pd.read_csv(META, usecols=['dicom_id', 'subject_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub_ids = meta.loc[p_ms['dicom_id'], 'subject_id']
    assert int(sub_ids.isna().sum()) == 0, 'missing subject_id in metadata lookup'
    sub_arr = sub_ids.to_numpy(np.int64)
    n_unique_pool = int(len(np.unique(sub_arr)))
    assert n_unique_pool == N_POOL, f'expected {N_POOL} unique patients, got {n_unique_pool}'

    subsets = make_subsets(N_POOL)
    sub_sets = [set(sub_arr[idx].tolist()) for idx in subsets]
    max_ov, tot_ov = 0, 0
    for i in range(K_SUBSETS):
        assert len(sub_sets[i]) == N_SUB
        for j in range(i + 1, K_SUBSETS):
            ov = len(sub_sets[i].intersection(sub_sets[j]))
            if ov > max_ov:
                max_ov = ov
            tot_ov += ov
    union_n = len(set().union(*sub_sets))
    assert max_ov == 0 and tot_ov == 0 and union_n == K_SUBSETS * N_SUB

    y = p_ms['y'].astype(np.int64)
    prevs = [float(y[idx].mean()) for idx in subsets]
    res = {
        'shuffle_seed': SHUFFLE_SEED,
        'pool_rows': N_POOL,
        'pool_unique_patients': n_unique_pool,
        'pool_pos_count': int(y.sum()),
        'pool_pos_rate': round(float(y.mean()), 6),
        'n_subsets': K_SUBSETS,
        'subset_size': N_SUB,
        'assigned_patients': int(union_n),
        'unused_patients': int(N_POOL - union_n),
        'pairwise_pairs_checked': int(K_SUBSETS * (K_SUBSETS - 1) // 2),
        'max_pairwise_patient_overlap': int(max_ov),
        'total_pairwise_patient_overlap': int(tot_ov),
        'subset_pos_rate_min': round(float(min(prevs)), 6),
        'subset_pos_rate_mean': round(float(np.mean(prevs)), 6),
        'subset_pos_rate_max': round(float(max(prevs)), 6),
        'encoders': MODELS,
        'medsiglip_dim': int(p_ms['X'].shape[1]),
        'raddino_dim': int(p_rd['X'].shape[1]),
    }
    target = out_json or os.path.join(HERE, 'step0_partition_check.json')
    tmp = target + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, target)
    print(f'partition check PASS: pool={N_POOL} unique_patients={n_unique_pool} K={K_SUBSETS}x{N_SUB}={union_n} max_overlap={max_ov} total_overlap={tot_ov}', flush=True)
    return res


def atomic_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_cell(model, qs, subset_ids, preps, n_jobs, out_dir):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC

    subsets = make_subsets(N_POOL)
    X_pool, y_pool = None, None
    host, cpu = platform.node(), TQ.cpu_model()

    for k in subset_ids:
        needed = []
        for q in qs:
            for prep in preps:
                out_path = os.path.join(out_dir, f'cell_{prep}_{model}_q{q}_k{k:02d}.csv')
                if not os.path.exists(out_path):
                    needed.append((q, prep, out_path))
        if not needed:
            print(f'{model} k={k:02d} qs={qs}: done, skipped', flush=True)
            continue

        if X_pool is None:
            X_pool, y_pool = load_pool(model)
        emb_dim = int(X_pool.shape[1])
        idx = subsets[k]
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X_pool[idx], y_pool[idx], seed=k)
        ytr, yte = np.asarray(y_tr), np.asarray(y_te)
        folds = list(StratifiedKFold(n_splits=TQ.N_FOLDS, shuffle=True, random_state=k).split(np.zeros(len(ytr)), ytr))
        h = hashlib.sha256()
        for _, va in folds:
            h.update(np.asarray(va, np.int64).tobytes())
        fold_sig = h.hexdigest()[:16]

        for q, prep, out_path in needed:
            t0 = time.time()
            Ftr, Fte = TQ.prepare(q, X_tr, X_te, prep)
            if prep == 'transductive':
                G_tr, G_te = data.prepare_features(q, X_tr, X_te)
                assert np.array_equal(Ftr, G_tr) and np.array_equal(Fte, G_te)
                del G_tr, G_te
            gscale = float(kernels.gamma_scale(Ftr))
            common = {
                'prep': prep, 'model': model, 'q': int(q), 'subset': int(k),
                'n_train': int(len(ytr)), 'n_test': int(len(yte)),
                'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
                'emb_dim': emb_dim, 'gamma_scale': gscale,
                'test_abs_angle_max': float(np.abs(Fte).max()),
                'test_frac_outside_unit': float((np.abs(Fte) > 1.0).mean()),
                'fold_sig': fold_sig, 'host': host, 'cpu': cpu,
            }
            rows = []

            def add(cname, pred, score, hp):
                rows.append({**common, 'classifier': cname, **TQ.metrics(yte, pred, score), **hp})

            # 1. Quantum arm (balanced untuned + 20-pt base + 30-pt ext)
            pts, base, ext, t_k = TQ.quantum_arm(Ftr, Fte, ytr, yte, folds, n_jobs)
            for tag, cand in (('base', base), ('ext', ext)):
                C, b = cand[TQ.first_argmax([pts[key]['cv_f1'] for key in cand])]
                d = pts[(C, b)]
                add(f'q_tuned_{tag}', d['pred'], d['score'], {
                    'C': float(C), 'bw': float(b), 'bw_label': str(b),
                    'cv_f1': float(d['cv_f1']), 'n_sv': int(d['n_sv']), 'kernel_sec': round(t_k, 1),
                })
            for cname, key in (('q_C1_b1', (1, 1.0)), ('q_C1_b0.25', (1, 0.25))):
                d = pts[key]
                add(cname, d['pred'], d['score'], {
                    'C': 1.0, 'bw': float(key[1]), 'bw_label': str(key[1]),
                    'cv_f1': float(d['cv_f1']), 'n_sv': int(d['n_sv']),
                    'offdiag_mean': float(d['offdiag_mean']),
                })

            # 2. Band A unweighted quantum SVM (C=1, beta=1.0)
            with threadpool_limits(limits=N_THREADS):
                Ktr1, Kte1 = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
            clf_qu = SVC(kernel='precomputed', C=1.0).fit(Ktr1, ytr)
            add('qsvm_unbal', np.asarray(clf_qu.predict(Kte1)), np.asarray(clf_qu.decision_function(Kte1)), {
                'C': 1.0, 'bw': 1.0, 'bw_label': '1.0', 'n_sv': int(clf_qu.n_support_.sum()),
            })
            del Ktr1, Kte1
            t_q = time.time() - t0

            # 3. Untuned Band A/B classical SVMs on PCA-q
            t1 = time.time()
            untuned_specs = [
                ('svm_linear_unbal', SVC(kernel='linear', C=1.0, random_state=k), np.nan, ''),
                ('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=k), np.nan, ''),
                ('svm_rbf_unbal', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=k), gscale, 'scale'),
                ('svm_rbf_bal', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=k), gscale, 'scale'),
            ]
            for cname, clf, bw_val, bw_lbl in untuned_specs:
                clf.fit(Ftr, ytr)
                add(cname, np.asarray(clf.predict(Fte)), np.asarray(clf.decision_function(Fte)), {
                    'C': 1.0, 'bw': bw_val, 'bw_label': bw_lbl, 'n_sv': int(clf.n_support_.sum()),
                })

            # 4. Tuned RBF arm (svm_rbf_cv = rbf_tuned_base = pca:svm_rbf, plus rbf_tuned_ext)
            rb, _ = TQ.rbf_arm(Ftr, Fte, ytr, yte, k, n_jobs)
            for tag in ('base', 'ext'):
                d = rb[tag]
                bw_val = gscale if d['gamma'] == 'scale' else float(d['gamma'])
                add(f'rbf_tuned_{tag}', d['pred'], d['score'], {
                    'C': float(d['C']), 'bw': bw_val, 'bw_label': str(d['gamma']),
                    'cv_f1': float(d['cv_f1']), 'n_sv': int(d['n_sv']),
                })
            t_r = time.time() - t1

            # 5. Band C PCA candidates (reuse rbf_tuned_base for pca:svm_rbf)
            t2 = time.time()
            brow, bstore = TQ.band_c_candidates(TQ.BC_OTHERS, Ftr, ytr, Fte, yte, k, n_jobs)
            for r in brow:
                cname = 'pca:' + r['classifier']
                m = TQ.metrics(yte, bstore[r['classifier']]['pred'], bstore[r['classifier']]['score'])
                assert abs(m['test_f1'] - r['test_f1']) < 1e-12
                rows.append({**common, 'classifier': cname, **m, 'cv_f1': float(r['cv_f1']), 'hyperparams': r['hyperparams']})
            d = rb['base']
            bw_val = gscale if d['gamma'] == 'scale' else float(d['gamma'])
            add('pca:svm_rbf', d['pred'], d['score'], {
                'C': float(d['C']), 'bw': bw_val, 'bw_label': str(d['gamma']), 'cv_f1': float(d['cv_f1']),
            })
            t_b = time.time() - t2

            assert sorted(r['classifier'] for r in rows) == sorted(CELL_CLASSIFIERS)
            atomic_csv(pd.DataFrame(rows), out_path)
            got = {r['classifier']: r['test_f1'] for r in rows}
            print(f'{prep} {model} q={q} k={k:02d} | qu={got["qsvm_unbal"]:.3f} qb={got["q_C1_b1"]:.3f} qt={got["q_tuned_ext"]:.3f} rbf={got["rbf_tuned_base"]:.3f} | q={t_q:.0f}s r={t_r:.0f}s bc={t_b:.0f}s', flush=True)


def run_full(model, subset_ids, n_jobs, out_dir):
    from sklearn.preprocessing import StandardScaler

    subsets = make_subsets(N_POOL)
    X_pool, y_pool = None, None
    host, cpu = platform.node(), TQ.cpu_model()

    for k in subset_ids:
        out_path = os.path.join(out_dir, f'full_{model}_k{k:02d}.csv')
        if os.path.exists(out_path):
            print(f'full {model} k={k:02d}: done, skipped', flush=True)
            continue
        if X_pool is None:
            X_pool, y_pool = load_pool(model)
        t0 = time.time()
        idx = subsets[k]
        X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X_pool[idx], y_pool[idx], seed=k)
        ytr, yte = np.asarray(y_tr), np.asarray(y_te)
        sc = StandardScaler().fit(X_tr)
        Ftr = sc.transform(X_tr).astype(np.float64)
        Fte = sc.transform(X_te).astype(np.float64)
        common = {
            'prep': 'full', 'model': model, 'q': 'full', 'subset': int(k),
            'n_train': int(len(ytr)), 'n_test': int(len(yte)),
            'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
            'emb_dim': int(X_pool.shape[1]), 'host': host, 'cpu': cpu,
        }
        brow, bstore = TQ.band_c_candidates(B.CLASSIFIERS, Ftr, ytr, Fte, yte, k, n_jobs)
        rows = []
        for r in brow:
            cname = 'full:' + r['classifier']
            m = TQ.metrics(yte, bstore[r['classifier']]['pred'], bstore[r['classifier']]['score'])
            assert abs(m['test_f1'] - r['test_f1']) < 1e-12
            rows.append({**common, 'classifier': cname, **m, 'cv_f1': float(r['cv_f1']), 'hyperparams': r['hyperparams']})
        atomic_csv(pd.DataFrame(rows), out_path)
        print(f'full {model} k={k:02d} | ' + ' '.join(f"{r['classifier']}={r['test_f1']:.3f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)


def run_task(task_id, n_jobs, out_dir):
    assert 0 <= task_id < 60, f'task_id out of range: {task_id}'
    if task_id < 12:
        enc_idx = task_id // 6
        chunk = task_id % 6
        subset_ids = list(range(chunk * 3, (chunk + 1) * 3))
        run_cell(MODELS[enc_idx], QS_SMALL, subset_ids, PREPS, n_jobs, out_dir)
    elif task_id < 48:
        idx = task_id - 12
        enc_idx = idx // K_SUBSETS
        k = idx % K_SUBSETS
        run_cell(MODELS[enc_idx], [16], [k], PREPS, n_jobs, out_dir)
    else:
        idx = task_id - 48
        enc_idx = idx // 6
        chunk = idx % 6
        subset_ids = list(range(chunk * 3, (chunk + 1) * 3))
        run_full(MODELS[enc_idx], subset_ids, n_jobs, out_dir)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-partition', action='store_true')
    ap.add_argument('--task', type=int)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()

    print(f'dp_run host={platform.node()} cpu={TQ.cpu_model()} n_jobs={a.n_jobs} n_threads={N_THREADS}', flush=True)
    if a.check_partition:
        check_partition()
    if a.smoke:
        check_partition()
        smoke_dir = os.path.join(HERE, 'smoke')
        run_cell('rad-dino', [4, 8], [0], PREPS, a.n_jobs, smoke_dir)
        run_full('rad-dino', [0], a.n_jobs, smoke_dir)
    elif a.task is not None:
        parts_dir = os.path.join(HERE, 'parts')
        run_task(a.task, a.n_jobs, parts_dir)
    elif not a.check_partition:
        sys.exit('specify --check-partition, --smoke, or --task <0..59>')
    print('dp_run finished', flush=True)
