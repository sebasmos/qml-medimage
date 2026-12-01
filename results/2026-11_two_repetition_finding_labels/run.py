#!/usr/bin/env python
"""run.py: the two-repetition feature map on the six chest finding labels (design and fixed rules: RUNBOOK.md).

One unit = (label, encoder, q, seed). The fits of a unit are those of the insurance run
results/2026-11_bands_two_repetition, by calling its run_cell unchanged: band-table features (StandardScaler and
PCA-q fitted on the training rows, scaling to [-1, 1] fitted on training plus test rows), inner folds
StratifiedKFold(5, shuffle=True, random_state=seed) on the training split, and per unit, all class-weighted:
  r1_C1, r2_C1, r2_tuned (30-point grid), r2_tuned_base (20-point grid), svm_linear_bal, svm_rbf_bal, svm_rbf_cv
Only the label is exchanged. For a finding label the two functions through which the stored script reads the label
and the patient ids (qml_exact.data.load_xy_model, and split_ids of results/2026-11_bands_tuned_quantum/run.py) are
replaced by the stored join of results/2026-11_method_chexpert_labels/run.py (its load_label, called unchanged).
With --label insurance nothing is replaced: that is the reproduction path of the smoke test.

The ten classical candidates of the best-classical arm are fitted here too, with the stored functions:
  pca   logistic regression, random forest, gradient boosting and MLP on the PCA features of the unit
        (band_c_candidates of results/2026-11_bands_tuned_quantum/run.py); the fifth PCA candidate is the tuned RBF
        SVM of the unit (svm_rbf_cv), as in the stored runs
  full  the five candidates on the standardised full embedding (run_full of the same script), one unit per
        (label, encoder, seed)

  python run.py counts                                   label counts of seeds 0 to 19, the checks, counts_check.json
  python run.py item   --label Atelectasis --model rad-dino --seeds 0,1 [--qs 4,8] [--no_full]
  python run.py worker --index 3 --of 80                 static share of the 240 (label, encoder, seed) items
  python run.py smoke_compare                            smoke units against stored unit rows (aggregates only)

Outputs, all outside git, under QFL_D1_ROOT (default /orcd/pool/005/sebasmos/qfl_two_rep/d1):
  work/<label>/units/<encoder>_q<q>_s<seed>.csv, work/<label>/grid/...          per-unit aggregate rows
  work/<label>/units_pca/<encoder>_q<q>_s<seed>.csv, work/<label>/units/full/<encoder>_s<seed>.csv
  private/<label>/...npz                                  per-row test predictions (cluster only, never printed)
Resumable: a unit whose CSV exists is skipped (the CSV is written last).
The log prints test metrics for seeds 0 to 9 only; for seeds 10 to 19 it prints the inner-CV picks and the timing.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import platform
import sys
import time
import warnings

# as the stored scripts: one thread per fit process, set before numpy is imported; kernels use the parent pool
N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_D1_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d1')
WORK, STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')

LABELS = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
ENCODERS = ['medsiglip-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
N_SEEDS = 20
STORED_NAME = {'medsiglip-v2': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}     # name in the stored finding-label run
# clause for a label with too few positives (RUNBOOK section 7), fixed before any count of seeds 10 to 19 was made
MIN_TEST_POS, MIN_TRAIN_POS, MIN_MEAN_TEST_POS = 10, 50, 30
# verification of the join of seeds 10 to 19 against seeds 0 to 9 (RUNBOOK section 7)
MAX_NOMATCH_SHARE, SHARE_MARGIN, MIN_ROWS_RATIO = 0.01, 0.03, 0.90


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


QR2 = load_script('qr2_run', '2026-11_bands_two_repetition/run.py')            # the insurance run, called unchanged
TQ, data = QR2.TQ, QR2.data
CX = load_script('chexpert_run', '2026-11_method_chexpert_labels/run.py')      # the stored join
assert json.load(open(CX.TESTABLE))['testable'] == LABELS, 'the six testable labels of the stored run changed'
assert QR2.QS == QS and set(ENCODERS) <= set(QR2.MODELS)
assert data.MODELS['medsiglip-v2'] == data.MODELS['medsiglip-448-v2'], 'the two MedSigLIP keys must name one folder'
ORIG_LOAD, ORIG_SPLIT = data.load_xy_model, TQ.split_ids
LABEL = None


def slug(label):
    return label.replace(' ', '_')


# ----------------------------------------------------------------------------- the label
def finding_rows(model, seed, label):
    """X, y, patient ids of the kept rows and the counts of one finding label. X, y and the counts come from the
    stored join (load_label of results/2026-11_method_chexpert_labels/run.py, unchanged). That function does not
    return the patient ids, so the mask of kept rows is computed again here and asserted to give the same rows."""
    X, y, info = CX.load_label(model, seed, label)
    Xall, sid, subj, _ = CX._raw(model, seed)
    assert len(np.unique(sid)) == len(sid), 'a study appears twice in the seed file'
    ch = CX._chex()
    pos = ch.index.get_indexer(sid)
    matched = pos >= 0
    v = np.full(len(sid), np.nan)
    v[matched] = ch[label].to_numpy()[pos[matched]]
    keep = matched & ~(v == -1.0)
    assert int(keep.sum()) == len(y) == info['n_rows'] and np.array_equal((v[keep] == 1.0).astype(int), y)
    assert np.array_equal(Xall[keep], X)
    return X, y, subj[keep], info


def _load_xy_finding(model, seed):
    X, y, _, info = finding_rows(model, seed, LABEL)
    return X, y, ['0', '1'], info['source_file']


def split_rows(y, seed):
    """Train and test row indices and the test labels: the two calls of qml_exact.data.split_like_qsvm on the row
    index (the recipe of split_ids of results/2026-11_bands_tuned_quantum/run.py)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, tmp, _, ytmp = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=seed)
    _, te, _, yte = train_test_split(tmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return tr, te, np.asarray(yte)


def _split_ids_finding(model, seed):
    X, y, sub, _ = finding_rows(model, seed, LABEL)
    tr, te, yte = split_rows(y, seed)
    Xs = data.split_like_qsvm(X, y, seed)
    assert np.array_equal(Xs[0], X[tr]) and np.array_equal(Xs[4], X[te]), 'row indices differ from the split of the features'
    return sub, tr, te, yte


def set_label(label):
    """Point the stored scripts at the folders of one label and at its label reader."""
    global LABEL
    LABEL = label
    for mod in (QR2, TQ):
        mod.WORK, mod.STORE = os.path.join(WORK, slug(label)), os.path.join(STORE, slug(label))
    if label == 'insurance':
        data.load_xy_model, TQ.split_ids = ORIG_LOAD, ORIG_SPLIT
    else:
        assert label in LABELS, label
        data.load_xy_model, TQ.split_ids = _load_xy_finding, _split_ids_finding


# ----------------------------------------------------------------------------- counts and checks (no model fitted)
def run_counts():
    from sklearn.model_selection import StratifiedKFold
    rows = []
    for model in ENCODERS:
        for seed in range(N_SEEDS):
            for label in LABELS:
                X, y, sub, info = finding_rows(model, seed, label)
                tr, te, yte = split_rows(y, seed)
                ytr = y[tr]
                folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr)
                rows.append({'model': model, 'seed': seed, 'label': label, **{k: v for k, v in info.items() if k != 'source_file'},
                             'n_train': len(tr), 'n_test': len(te), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
                             'min_inner_fold_pos': min(int(ytr[va].sum()) for _, va in folds),
                             'train_rows_repeated_patient': int(len(tr) - len(np.unique(sub[tr]))),
                             'test_patients_also_in_train': int(np.isin(sub[te], sub[tr]).sum())})
        print(model, 'counts done', flush=True)
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(HERE, 'label_counts.csv'), index=False)
    C['seed_set'] = np.where(C.seed < 10, 's0_9', 's10_19')
    checks = {}

    # a. the stored counts of seeds 0 to 4 (label_counts.csv) and of seeds 0 to 9 (unit rows) must be reproduced exactly
    S = pd.read_csv(os.path.join(RESULTS, '2026-11_method_chexpert_labels', 'label_counts.csv'))
    S = S[S.model.isin(STORED_NAME.values()) & S.label.isin(LABELS)].replace({'model': {v: k for k, v in STORED_NAME.items()}})
    m = C.merge(S, on=['model', 'seed', 'label'], suffixes=('', '_stored'))
    cols = ['n_parquet', 'n_nomatch', 'n_uncertain', 'n_rows', 'n_pos', 'train_pos', 'test_pos']
    bad = (m[cols].to_numpy() != m[[c + '_stored' for c in cols]].to_numpy()).any(axis=1)
    checks['stored_label_counts_seeds_0_4'] = {'rows_compared': int(len(m)), 'rows_expected': 60, 'rows_differing': int(bad.sum())}
    A = pd.read_csv(os.path.join(RESULTS, '2026-11_method_chexpert_labels', 'all_results.csv'))
    A = A[(A.q == 4) & (A.classifier == 'qsvm_bal') & (A['null'] == 0) & A.model.isin(STORED_NAME.values())].replace({'model': {v: k for k, v in STORED_NAME.items()}})
    m = C.merge(A, on=['model', 'seed', 'label'], suffixes=('', '_stored'))
    cols = ['n_parquet', 'n_nomatch', 'n_uncertain', 'n_rows', 'n_pos', 'n_train', 'n_test', 'train_pos', 'test_pos']
    bad = (m[cols].to_numpy() != m[[c + '_stored' for c in cols]].to_numpy()).any(axis=1)
    checks['stored_unit_counts_seeds_0_9'] = {'rows_compared': int(len(m)), 'rows_expected': 120, 'rows_differing': int(bad.sum())}

    # b. the join of seeds 10 to 19 against seeds 0 to 9, per (label, encoder)
    jrows = []
    for (label, model), g in C.groupby(['label', 'model']):
        a, b = g[g.seed < 10], g[g.seed >= 10]
        jrows.append({'label': label, 'model': model,
                      'max_nomatch_share_s10_19': float((b.n_nomatch / b.n_parquet).max()),
                      'pos_share_min_s0_9': float(a.pos_frac.min()), 'pos_share_max_s0_9': float(a.pos_frac.max()),
                      'pos_share_min_s10_19': float(b.pos_frac.min()), 'pos_share_max_s10_19': float(b.pos_frac.max()),
                      'rows_min_s0_9': int(a.n_rows.min()), 'rows_min_s10_19': int(b.n_rows.min()),
                      'ok_nomatch': bool((b.n_nomatch / b.n_parquet).max() <= MAX_NOMATCH_SHARE),
                      'ok_share': bool(b.pos_frac.min() >= a.pos_frac.min() - SHARE_MARGIN and b.pos_frac.max() <= a.pos_frac.max() + SHARE_MARGIN),
                      'ok_rows': bool(b.n_rows.min() >= MIN_ROWS_RATIO * a.n_rows.min())})
    J = pd.DataFrame(jrows)
    checks['join_seeds_10_19'] = {'groups': int(len(J)), 'groups_failing_nomatch': int((~J.ok_nomatch).sum()),
                                  'groups_failing_class_share': int((~J.ok_share).sum()), 'groups_failing_rows': int((~J.ok_rows).sum())}
    checks['repeated_patients'] = {'max_train_rows_repeated_patient': int(C.train_rows_repeated_patient.max()),
                                   'max_test_patients_also_in_train': int(C.test_patients_also_in_train.max())}
    e = C.pivot_table(index=['label', 'seed'], columns='model', values=['n_rows', 'n_pos'])
    same = (e[('n_rows', ENCODERS[0])] == e[('n_rows', ENCODERS[1])]) & (e[('n_pos', ENCODERS[0])] == e[('n_pos', ENCODERS[1])])
    checks['encoder_files_agree_on_rows_and_positives'] = {'label_seed_pairs': int(len(same)), 'pairs_equal': int(same.sum())}
    passed = (checks['stored_label_counts_seeds_0_4']['rows_differing'] == 0 and checks['stored_label_counts_seeds_0_4']['rows_compared'] == 60 and
              checks['stored_unit_counts_seeds_0_9']['rows_differing'] == 0 and checks['stored_unit_counts_seeds_0_9']['rows_compared'] == 120 and
              bool(J.ok_nomatch.all() and J.ok_share.all() and J.ok_rows.all()) and
              checks['repeated_patients']['max_train_rows_repeated_patient'] == 0 and checks['repeated_patients']['max_test_patients_also_in_train'] == 0)

    # c. the clause for few positives, per label and seed set
    C['unit_ok'] = ((C.test_pos >= MIN_TEST_POS) & (C.train_pos >= MIN_TRAIN_POS) & (C.n_test - C.test_pos >= MIN_TEST_POS) &
                    (C.n_train - C.train_pos >= MIN_TRAIN_POS))
    T = C.groupby(['seed_set', 'label']).agg(units=('unit_ok', 'size'), units_ok=('unit_ok', 'sum'), mean_rows=('n_rows', 'mean'),
                                             mean_pos_share=('pos_frac', 'mean'), mean_test_pos=('test_pos', 'mean'), min_test_pos=('test_pos', 'min'),
                                             min_train_pos=('train_pos', 'min'), min_inner_fold_pos=('min_inner_fold_pos', 'min'),
                                             mean_uncertain=('n_uncertain', 'mean'), max_nomatch=('n_nomatch', 'max')).reset_index()
    T['testable'] = (T.units_ok == T.units) & (T.mean_test_pos >= MIN_MEAN_TEST_POS)
    T.to_csv(os.path.join(HERE, 'label_counts_summary.csv'), index=False)
    J.to_csv(os.path.join(HERE, 'join_check.csv'), index=False)
    out = {'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'verification_passed': bool(passed), 'checks': checks,
           'clause': {'min_test_pos': MIN_TEST_POS, 'min_train_pos': MIN_TRAIN_POS, 'min_mean_test_pos': MIN_MEAN_TEST_POS},
           'testable': {ss: [l for l in LABELS if bool(T[(T.seed_set == ss) & (T.label == l)].testable.iloc[0])] for ss in ('s0_9', 's10_19')}}
    with open(os.path.join(HERE, 'counts_check.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(T.round(4).to_string())
    print(J.round(4).to_string())
    print(json.dumps(out, indent=1))


def gate(label, seed):
    """A finding-label unit is fitted only if the counts were verified and the label is testable in the seed set."""
    if label == 'insurance':
        return True
    J = json.load(open(os.path.join(HERE, 'counts_check.json')))
    return bool(J['verification_passed']) and label in J['testable']['s0_9' if seed < 10 else 's10_19']


# ----------------------------------------------------------------------------- one item
def run_pca_candidates(label, model, q, seed, n_jobs):
    """The four classical candidates on the PCA features of the unit, and the tuned RBF SVM of the unit as the fifth."""
    name = f'{model}_q{q}'
    udir, sdir = os.path.join(QR2.WORK, 'units_pca'), os.path.join(QR2.STORE, 'pca')
    dest = os.path.join(udir, f'{name}_s{seed}.csv')
    if os.path.exists(dest):
        print(f'pca {label} {name} seed {seed}: done, skipped', flush=True)
        return
    t0 = time.time()
    u = QR2.prepare_unit(model, q, seed)
    Ftr, Fte, ytr, yte = u['Ftr'], u['Fte'], u['ytr'], u['yte']
    brow, bstore = TQ.band_c_candidates(TQ.BC_OTHERS, Ftr, ytr, Fte, yte, seed, n_jobs)
    unit = pd.read_csv(os.path.join(QR2.WORK, 'units', f'{name}_s{seed}.csv'))
    z = np.load(os.path.join(QR2.STORE, f'{name}_s{seed}.npz'))
    assert np.array_equal(z['subject'], u['sub_te']) and np.array_equal(z['y'], yte) and (unit.fold_sig == u['fold_sig']).all()
    common = {'label': label, 'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()),
              'test_pos': int(yte.sum()), 'fold_sig': u['fold_sig'], 'host': platform.node(), 'cpu': TQ.cpu_model()}
    rows, preds = [], {}
    for r in brow:
        cname = 'pca:' + r['classifier']
        preds[cname] = bstore[r['classifier']]
        m = TQ.metrics(yte, preds[cname]['pred'], preds[cname]['score'])
        assert abs(m['test_f1'] - r['test_f1']) < 1e-12
        rows.append({**common, 'classifier': cname, **m, 'cv_f1': r['cv_f1'], 'hyperparams': r['hyperparams']})
    r = unit[unit.classifier == 'svm_rbf_cv'].iloc[0]
    preds['pca:svm_rbf'] = {'pred': z['pred_svm_rbf_cv'], 'score': z['score_svm_rbf_cv']}
    m = TQ.metrics(yte, z['pred_svm_rbf_cv'], z['score_svm_rbf_cv'])
    assert abs(m['test_f1'] - float(r.test_f1)) < 1e-12
    rows.append({**common, 'classifier': 'pca:svm_rbf', **m, 'cv_f1': float(r.cv_f1), 'hyperparams': f'C={r.C};gamma={r.bw_label}'})
    arrs = {'subject': u['sub_te'].astype(np.int64), 'y': yte.astype(np.int8)}
    for c, d in preds.items():
        arrs['pred_' + c] = np.asarray(d['pred']).astype(np.int8)
        arrs['score_' + c] = np.asarray(d['score']).astype(np.float64)
    for d in (udir, sdir):
        os.makedirs(d, exist_ok=True)
    tag = f'.{name}_s{seed}.{os.getpid()}.tmp'
    np.savez_compressed(os.path.join(sdir, tag + '.npz'), **arrs)
    os.replace(os.path.join(sdir, tag + '.npz'), os.path.join(sdir, f'{name}_s{seed}.npz'))
    pd.DataFrame(rows).to_csv(os.path.join(udir, tag), index=False)
    os.replace(os.path.join(udir, tag), dest)                                   # done marker, written last
    shown = ' '.join(f"{x['classifier']}={x['test_f1']:.3f}" for x in rows) if seed < QR2.HOLDOUT_FROM else 'hold-out seed, test metrics not printed'
    print(f'pca {label} {name} seed={seed} | {shown} | {time.time() - t0:.0f}s', flush=True)


def run_full(label, model, seed, n_jobs):
    """The five candidates on the standardised full embedding: run_full of the stored script, unchanged."""
    if os.path.exists(os.path.join(TQ.WORK, 'units', 'full', f'{model}_s{seed}.csv')):
        print(f'full {label} {model} seed {seed}: done, skipped', flush=True)
        return
    t0 = time.time()
    if seed >= QR2.HOLDOUT_FROM:                                                # the stored function prints test F1: not shown for these seeds
        with contextlib.redirect_stdout(io.StringIO()):
            TQ.run_full(model, [seed], n_jobs)
        print(f'full {label} {model} seed={seed} | hold-out seed, test metrics not printed | {time.time() - t0:.0f}s', flush=True)
    else:
        TQ.run_full(model, [seed], n_jobs)


def run_item(label, model, seed, n_jobs, qs=QS, full=True):
    if not gate(label, seed):
        print(f'{label} {model} seed {seed}: not fitted (counts not verified or label not testable in this seed set)', flush=True)
        return
    set_label(label)
    t0 = time.time()
    for q in qs:
        print(f'label={label}', end=' ', flush=True)
        QR2.run_cell(model, q, [seed], n_jobs)
        run_pca_candidates(label, model, q, seed, n_jobs)
    if full:
        run_full(label, model, seed, n_jobs)
    print(f'item {label} {model} seed={seed} finished, {time.time() - t0:.0f}s', flush=True)


def items():
    """The 240 (label, encoder, seed) items; a static share i % W holds every label and both seed sets."""
    return [(lab, m, s) for s in range(N_SEEDS) for lab in LABELS for m in ENCODERS]


# ----------------------------------------------------------------------------- smoke comparison (aggregates only)
def smoke_compare():
    """Units under QFL_D1_ROOT against stored unit rows: the insurance units against results/2026-11_bands_two_repetition
    (its per-unit files) and against the classical candidates of results/2026-11_bands_tuned_quantum; the finding-label
    units against the tracked rows of results/2026-11_method_chexpert_labels. One line per reference and model."""
    import glob
    rec = []

    def cmp(ref, label, mine, theirs, key):
        j = mine.merge(theirs, on=key, suffixes=('', '_stored'))
        for a, g in j.groupby('classifier'):
            r = {'reference': ref, 'label': label, 'this_run': a, 'stored': a, 'units': int(len(g)),
                 'rows_differing_f1': int(((g.test_f1 - g.test_f1_stored).abs() > 1e-12).sum()), 'max_abs_diff_f1': float((g.test_f1 - g.test_f1_stored).abs().max()),
                 'max_abs_diff_auc': float((g.test_auc - g.test_auc_stored).abs().max())}
            if 'cv_f1_stored' in g and g.cv_f1.notna().any():
                r['max_abs_diff_cv_f1'] = float((g.cv_f1 - g.cv_f1_stored).abs().max())
            if 'C_stored' in g and a in ('r2_tuned', 'r2_tuned_base', 'svm_rbf_cv'):          # a pick exists for the tuned models only
                r['picks_differing'] = int((~(np.isclose(g.C.astype(float), g.C_stored.astype(float)) & (g.bw_label.astype(str) == g.bw_label_stored.astype(str)))).sum())
            rec.append(r)

    def read(pattern):
        fs = sorted(glob.glob(pattern))
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None

    w = os.path.join(WORK, 'insurance')
    U = read(os.path.join(w, 'units', '*_q*_s*.csv'))
    if U is not None:
        S = pd.concat([pd.read_csv(os.path.join('/orcd/pool/005/sebasmos/qr2_bands/units', f'{m}_q{q}_s{s}.csv'))
                       for m, q, s in U[['model', 'q', 'seed']].drop_duplicates().itertuples(index=False)], ignore_index=True)
        cmp('results/2026-11_bands_two_repetition (per-unit files)', 'insurance', U, S, ['model', 'q', 'seed', 'classifier'])
    P = read(os.path.join(w, 'units_pca', '*_q*_s*.csv'))
    if P is not None:
        S = pd.concat([pd.read_csv(os.path.join('/orcd/pool/005/sebasmos/qtq_bands_tuned/units/transductive', f'{m}_q{q}_s{s}.csv'))
                       for m, q, s in P[['model', 'q', 'seed']].drop_duplicates().itertuples(index=False)], ignore_index=True)
        cmp('results/2026-11_bands_tuned_quantum (PCA candidates, band-table preprocessing)', 'insurance', P, S[S.classifier.str.startswith('pca:')],
            ['model', 'q', 'seed', 'classifier'])
    F = read(os.path.join(w, 'units', 'full', '*_s*.csv'))
    if F is not None:
        S = pd.concat([pd.read_csv(os.path.join('/orcd/pool/005/sebasmos/qtq_bands_tuned/units/full', f'{m}_s{s}.csv'))
                       for m, s in F[['model', 'seed']].drop_duplicates().itertuples(index=False)], ignore_index=True)
        cmp('results/2026-11_bands_tuned_quantum (full-embedding candidates)', 'insurance', F, S, ['model', 'seed', 'classifier'])
    A = pd.read_csv(os.path.join(RESULTS, '2026-11_method_chexpert_labels', 'all_results.csv'))
    A = A[(A['null'] == 0) & A.model.isin(STORED_NAME.values())].replace({'model': {v: k for k, v in STORED_NAME.items()}})
    pair = {'r1_C1': 'qsvm_bal', 'svm_linear_bal': 'svm_linear_bal', 'svm_rbf_bal': 'svm_rbf_bal', 'svm_rbf_cv': 'svm_rbf_cv'}
    for label in LABELS:
        U = read(os.path.join(WORK, slug(label), 'units', '*_q*_s*.csv'))
        if U is None:
            continue
        U = U[U.classifier.isin(pair)].copy()
        U['stored_name'] = U.classifier.map(pair)
        S = A[A.label == label][['model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc']].rename(columns={'classifier': 'stored_name'})
        j = U.merge(S, on=['model', 'q', 'seed', 'stored_name'], suffixes=('', '_stored'))
        for a, g in j.groupby('classifier'):
            rec.append({'reference': 'results/2026-11_method_chexpert_labels (tracked unit rows)', 'label': label, 'this_run': a, 'stored': pair[a], 'units': int(len(g)),
                        'rows_differing_f1': int(((g.test_f1 - g.test_f1_stored).abs() > 1e-12).sum()), 'max_abs_diff_f1': float((g.test_f1 - g.test_f1_stored).abs().max()),
                        'max_abs_diff_auc': float((g.test_auc - g.test_auc_stored).abs().max())})
    R = pd.DataFrame(rec)
    R.to_csv(os.path.join(HERE, 'smoke_check.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 60)
    print(R.to_string())


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['counts', 'item', 'worker', 'smoke_compare'])
    ap.add_argument('--label')
    ap.add_argument('--model', choices=QR2.MODELS)
    ap.add_argument('--seeds')
    ap.add_argument('--qs', default=','.join(str(q) for q in QS))
    ap.add_argument('--no_full', action='store_true')
    ap.add_argument('--index', type=int)
    ap.add_argument('--of', type=int)
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()
    print(f'run {a.kind} root={ROOT} host={platform.node()} cpu={TQ.cpu_model()}', flush=True)
    if a.kind == 'counts':
        run_counts()
    elif a.kind == 'smoke_compare':
        smoke_compare()
    elif a.kind == 'item':
        for s in data.parse_seeds(a.seeds):
            run_item(a.label, a.model, s, a.n_jobs, [int(x) for x in a.qs.split(',')], not a.no_full)
    else:
        mine = [it for i, it in enumerate(items()) if i % a.of == a.index]
        print(f'worker {a.index} of {a.of}: {len(mine)} items', flush=True)
        for lab, m, s in mine:
            run_item(lab, m, s, a.n_jobs)
    print('run finished', flush=True)
