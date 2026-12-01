#!/usr/bin/env python
"""refit.py: refit of the band cells that keeps per-row test predictions on the cluster (RUNBOOK section 2).

The fitting code is NOT copied: the reported scripts results/2026-11_rerun_v2/run.py and
results/2026-11_method_best_classical/run.py are imported and their own run_cell is called one seed at a
time. Thin wrappers record the test predictions of every fitted model. Two outputs per (cell, seed):
  per-seed aggregate rows  -> <out>/<name>_s<seed>.csv              (same columns as the reported parts)
  per-row test predictions -> <store>/<arm>/<kind>/<name>_s<seed>.npz (cluster only, outside git)

  python refit.py rerun  --model rad-dino --q 4 --seeds 0-9 --arm disc
  python refit.py bestcl --model rad-dino --fs full --seeds 10-19 --arm holdout
Resumable: a (cell, seed) whose CSV exists is skipped.
"""
import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
STORE = '/orcd/pool/005/sebasmos/data_private/bands_x3'
OUT = {('disc', 'rerun'): os.path.join(HERE, 'refit_rerun_v2', 'parts'),
       ('disc', 'bestcl'): os.path.join(HERE, 'refit_best_classical', 'parts'),
       ('holdout', 'rerun'): os.path.join(RESULTS, '2026-11_bands_holdout', 'rerun_v2_holdout', 'parts'),
       ('holdout', 'bestcl'): os.path.join(RESULTS, '2026-11_bands_holdout', 'best_classical_holdout', 'parts')}


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_subjects(data, model, seed):
    """subject_id of the test rows, in the order the classifiers see them (same filter and split as
    qml_exact.data.load_xy and split_like_qsvm). Returns (subject ids, test labels)."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    df = pd.read_parquet(data.model_path(model, seed))
    col = next(c for c in data.INSURANCE_COLS if c in df.columns)
    df = df[[col, 'embedding', 'subject_id']].dropna(subset=[col, 'embedding'])
    y = LabelEncoder().fit_transform(df[col].astype(str).values)
    idx = np.arange(len(df))
    _, tmp, _, ytmp = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=seed)
    _, te, _, yte = train_test_split(tmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return df['subject_id'].to_numpy()[te], np.asarray(yte)


def f1(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def save(kind, arm, name, seed, df, store, sub, yte, out_dir):
    for c, d in store.items():
        assert np.array_equal(d['y'], yte), f'{name} seed {seed} {c}: test labels differ from the recomputed split'
        want = float(df.loc[df.classifier == c, 'test_f1'].iloc[0])
        assert abs(f1(yte, d['pred']) - want) < 1e-12, f'{name} seed {seed} {c}: stored predictions do not give the reported F1'
    assert set(store) == set(df.classifier), (sorted(store), sorted(df.classifier))
    arrs = {'subject': sub.astype(np.int64), 'y': yte.astype(np.int8)}
    for c, d in store.items():
        arrs['pred_' + c] = d['pred'].astype(np.int8)
        arrs['score_' + c] = d['score'].astype(np.float64)
    sdir = os.path.join(STORE, arm, kind)
    os.makedirs(sdir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(sdir, f'.{name}_s{seed}.tmp.npz')
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(sdir, f'{name}_s{seed}.npz'))
    tmpc = os.path.join(out_dir, f'.{name}_s{seed}.tmp')
    df.to_csv(tmpc, index=False)
    os.replace(tmpc, os.path.join(out_dir, f'{name}_s{seed}.csv'))      # the CSV is the done marker, written last


def do_rerun(a):
    R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')
    calls = []
    orig_rm, orig_fr = R.row_metrics, R.fit_row

    def row_metrics(clf, Xtr, ytr, Xte, yte):
        r = orig_rm(clf, Xtr, ytr, Xte, yte)
        calls.append({'name': 'svm_rbf_cv', 'pred': np.asarray(clf.predict(Xte)), 'score': np.asarray(clf.decision_function(Xte)),
                      'y': np.asarray(yte)})                      # the only direct call in run_cell is the CV-tuned RBF
        return r

    def fit_row(name, clf, *args, **kw):
        r = orig_fr(name, clf, *args, **kw)
        calls[-1]['name'] = name
        return r

    R.row_metrics, R.fit_row = row_metrics, fit_row
    out_dir = a.out or OUT[(a.arm, 'rerun')]
    name = f'{a.model}_q{a.q}'
    print(f'refit rerun {name} arm={a.arm} seeds={a.seeds} out={out_dir} data_prepare_cv from {R.PROCESS_FILE}', flush=True)
    for seed in R.data.parse_seeds(a.seeds):
        if os.path.exists(os.path.join(out_dir, f'{name}_s{seed}.csv')):
            print(f'{name} seed {seed}: done, skipped', flush=True)
            continue
        calls.clear()
        tmpd = tempfile.mkdtemp(prefix='qba_')
        df = R.run_cell(a.model, a.q, [seed], tmpd, a.n_jobs)
        shutil.rmtree(tmpd, ignore_errors=True)
        store = {c['name']: c for c in calls}
        assert len(store) == len(calls), 'duplicate classifier name in one seed'
        sub, yte = test_subjects(R.data, a.model, seed)
        save('rerun', a.arm, name, seed, df, store, sub, yte, out_dir)


def do_bestcl(a):
    import sklearn.model_selection as ms
    fitted = []

    class RecordingGridSearchCV(ms.GridSearchCV):
        def fit(self, *args, **kw):
            out = super().fit(*args, **kw)
            fitted.append(self)
            return out

    B = load_script('best_classical_run', '2026-11_method_best_classical/run.py')
    ms.GridSearchCV = RecordingGridSearchCV          # run_one imports GridSearchCV from sklearn.model_selection when called
    calls = []
    orig = B.run_one

    def run_one(name, est, grid, Ftr, ytr, Fte, yte, seed, n_jobs):
        n0 = len(fitted)
        r = orig(name, est, grid, Ftr, ytr, Fte, yte, seed, n_jobs)
        assert len(fitted) == n0 + 1
        best = fitted[-1].best_estimator_
        calls.append({'name': name, 'pred': np.asarray(best.predict(Fte)), 'score': np.asarray(B.score_vec(best, Fte)), 'y': np.asarray(yte)})
        return r

    B.run_one = run_one
    out_dir = a.out or OUT[(a.arm, 'bestcl')]
    name = f'{a.model}_fs{a.fs}'
    print(f'refit bestcl {name} arm={a.arm} seeds={a.seeds} out={out_dir}', flush=True)
    for seed in B.data.parse_seeds(a.seeds):
        if os.path.exists(os.path.join(out_dir, f'{name}_s{seed}.csv')):
            print(f'{name} seed {seed}: done, skipped', flush=True)
            continue
        calls.clear()
        del fitted[:]
        tmpd = tempfile.mkdtemp(prefix='qba_')
        B.run_cell(a.model, a.fs, [seed], tmpd, a.n_jobs)
        df = pd.read_csv(os.path.join(tmpd, f'{name}.csv'))
        shutil.rmtree(tmpd, ignore_errors=True)
        store = {c['name']: c for c in calls}
        sub, yte = test_subjects(B.data, a.model, seed)
        save('bestcl', a.arm, name, seed, df, store, sub, yte, out_dir)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['rerun', 'bestcl'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--q', type=int)
    ap.add_argument('--fs')
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--arm', required=True, choices=['disc', 'holdout', 'smoke'])
    ap.add_argument('--out')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = ap.parse_args()
    if a.arm == 'smoke' and not a.out:
        sys.exit('smoke needs --out')
    do_rerun(a) if a.kind == 'rerun' else do_bestcl(a)
    print('refit finished', flush=True)
