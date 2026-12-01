#!/usr/bin/env python
"""
run.py -- results/2026-11_method_comorbidity_labels (N3): composite CheXpert labels (pre-registered in README.md);
adapted from G2 run.py (same classifiers, split, geometry, tests). Modes: counts, compute --label Cn, aggregate.

  counts     python run.py counts                    label counts per (encoder, seed); testable.json (no model fitted)
  compute    python run.py compute --model rad-dino --q 8 --group 0 [--null] [--out parts]
             all testable labels with index % 2 == group, seeds 0-4; one part per (model, q, label)
  s1         python run.py s1 --model rad-dino --label Edema [--q 8] [--seeds 0-4]   (S1 trained kernel, unchanged call)
  aggregate  python run.py aggregate                 parts -> all_results.csv, comparison.csv, label_geometry.csv, summary.md

Encoders: medsiglip-448-v2 (medsiglip-448-embeddings-v2), rad-dino, xraysiglip (type-9 parquets, 20-seeds).
Aggregates only are written; identifiers are used in memory for the join and never saved.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, geometry, kernels, stats, svm  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
data.MODELS['xraysiglip'] = (f'{data.BASE}/xraysiglip-embeddings/20-seeds', 'data_type9')
# rad-dino is already data.MODELS['rad-dino'] (rad-dino-embeddings/20-seeds, data_type9)
ENCODERS = ['medsiglip-448-v2', 'rad-dino', 'xraysiglip']
QS = [4, 8, 16]
SEEDS = list(range(10))

# seeded PCA from THIS worktree's qve/process.py
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

CHEX = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz'
# composite id -> (components, rule)
COMPOSITES = {
    'C1': (['Cardiomegaly', 'Pleural Effusion'], 'and'),
    'C2': (['Edema', 'Pleural Effusion'], 'or'),
    'C3': (['Atelectasis', 'Pleural Effusion'], 'xor'),
    'C4': (['Atelectasis', 'Cardiomegaly', 'Edema', 'Lung Opacity', 'Pleural Effusion'], 'count2'),
    'C5': (['Support Devices', 'Pleural Effusion'], 'and'),
    'C6': (['Lung Opacity', 'Cardiomegaly'], 'xor'),
}
FINDINGS = list(COMPOSITES)
MIN_TEST_POS = 40
LAMBDA_REL = 1e-2
MAIN_CLF = ['qsvm_bal', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
NULL_CLF = ['qsvm_bal', 'svm_linear_bal', 'svm_rbf_bal']
BASELINES = ['svm_linear_bal', 'svm_rbf_bal']
QSVMS = ['qsvm_bal', 'qsvm_bal_b0.25']
TESTABLE = os.path.join(HERE, 'testable.json')


def slug(label):
    return label.replace(' ', '_')


# ----------------------------------------------------------------------------- data
_RAW, _CH = {}, {}


def _chex():
    if 'df' not in _CH:
        df = pd.read_csv(CHEX)
        assert df.study_id.is_unique, 'study_id not unique in CheXpert file'
        _CH['df'] = df.set_index('study_id', drop=False)
    return _CH['df']


def _raw(model, seed):
    if (model, seed) not in _RAW:
        path = data.model_path(model, seed)
        df = pd.read_parquet(path, columns=['study_id', 'subject_id', 'embedding'])
        X = np.stack([np.asarray(e, dtype=np.float32) for e in df['embedding'].values]).reshape(len(df), -1)
        _RAW[(model, seed)] = (X, df['study_id'].to_numpy().astype(np.int64), df['subject_id'].to_numpy().astype(np.int64),
                               os.path.basename(path))
        _RAW.pop(next(iter(_RAW)) if len(_RAW) > 6 else None, None)
    return _RAW[(model, seed)]


def load_label(model, seed, label):
    """X, y (composite positive = 1), info (counts only).  Components: positive 1.0; negative 0.0 or blank; a row is dropped
    if ANY component is -1.0 (uncertain) or the study has no CheXpert match.  subject_id must agree on every matched row."""
    X, sid, subj, fname = _raw(model, seed)
    ch = _chex()
    pos = ch.index.get_indexer(sid)
    matched = pos >= 0
    assert (ch['subject_id'].to_numpy()[pos[matched]].astype(np.int64) == subj[matched]).all(), 'subject_id mismatch'
    comps, rule = COMPOSITES[label]
    V = []
    for c in comps:
        v = np.full(len(sid), np.nan)
        v[matched] = ch[c].to_numpy()[pos[matched]]
        V.append(v)
    V = np.stack(V)
    uncertain = matched & (V == -1.0).any(axis=0)
    keep = matched & ~uncertain
    P = (V == 1.0)
    if rule == 'and':
        y = P.all(axis=0)
    elif rule == 'or':
        y = P.any(axis=0)
    elif rule == 'xor':
        y = P.sum(axis=0) == 1
    elif rule == 'count2':
        y = P.sum(axis=0) >= 2
    y = y.astype(int)
    info = {'n_parquet': len(sid), 'n_nomatch': int((~matched).sum()), 'n_uncertain': int(uncertain.sum()),
            'n_rows': int(keep.sum()), 'n_pos': int(y[keep].sum()), 'pos_frac': float(y[keep].mean()),
            'source_file': fname}
    return X[keep], y[keep], info


# ----------------------------------------------------------------------------- counts
def run_counts():
    rows = []
    for model in ENCODERS:
        for seed in SEEDS:
            for label in FINDINGS:
                X, y, info = load_label(model, seed, label)
                try:
                    _, y_tr, _, _, _, y_te = data.split_like_qsvm(np.arange(len(y))[:, None], y, seed)
                    trp, tep, ok = int(y_tr.sum()), int(y_te.sum()), 1
                except ValueError:
                    trp, tep, ok = 0, 0, 0
                rows.append({'model': model, 'seed': seed, 'label': label, **{k: v for k, v in info.items() if k != 'source_file'},
                             'train_pos': trp, 'test_pos': tep, 'split_ok': ok})
        print(model, 'counts done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, 'label_counts.csv'), index=False)
    m = df.groupby('label').agg(mean_test_pos=('test_pos', 'mean'), mean_pos_frac=('pos_frac', 'mean'),
                                mean_rows=('n_rows', 'mean'), mean_uncertain=('n_uncertain', 'mean'))
    testable = [l for l in FINDINGS if m.loc[l, 'mean_test_pos'] >= MIN_TEST_POS]
    json.dump({'min_test_pos': MIN_TEST_POS, 'testable': testable,
               'not_testable': [l for l in FINDINGS if l not in testable],
               'mean_test_pos': {l: float(m.loc[l, 'mean_test_pos']) for l in FINDINGS}},
              open(TESTABLE, 'w'), indent=1)
    print(m.round(3).to_string())
    print('testable:', testable)


# ----------------------------------------------------------------------------- metrics
def row_metrics(clf, Xtr, ytr, Xte, yte):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    pred, dec, pred_tr = clf.predict(Xte), clf.decision_function(Xte), clf.predict(Xtr)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1,
            'test_precision': float(precision_score(yte, pred, pos_label=1, zero_division=0)),
            'test_recall': float(recall_score(yte, pred, pos_label=1, zero_division=0)),
            'test_accuracy': float(accuracy_score(yte, pred)),
            'test_auc': float(roc_auc_score(yte, dec)) if len(np.unique(yte)) == 2 else np.nan,
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
            'n_sv': int(clf.n_support_.sum()), 'train_f1': float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0))}


def fit_row(name, clf, Xtr, ytr, Xte, yte, hp=''):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    r = row_metrics(clf, Xtr, ytr, Xte, yte)
    r.update({'classifier': name, 'fit_sec': round(time.time() - t0, 3), 'hyperparams': hp})
    return r


# ----------------------------------------------------------------------------- one (model, q, label)
def run_label(model, q, label, out_dir, null, n_jobs):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC
    tag = ('null_' if null else '') + f'{model}_q{q}_{slug(label)}'
    dest = os.path.join(out_dir, tag + '.csv')
    if os.path.exists(dest):
        print('skip', dest, flush=True)
        return
    rows, grows = [], []
    for seed in SEEDS:
        t0 = time.time()
        X, y, info = load_label(model, seed, label)
        if null:
            y = np.random.RandomState(20000 + seed).permutation(y)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        common = {'model': model, 'q': q, 'label': label, 'seed': seed, 'null': int(null), 'n_train': len(ytr),
                  'n_test': len(yte), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
                  **{k: v for k, v in info.items() if k != 'source_file'}}
        t1 = time.time()
        Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
        k1 = time.time() - t1
        rows.append({**common, **fit_row('qsvm_bal', SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed),
                                         Kq_tr, ytr, Kq_te, yte, 'C=1;beta=1;raw;balanced'), 'kernel_sec': round(k1, 1)})
        gam = kernels.gamma_scale(Ftr)
        rows.append({**common, **fit_row('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed),
                                         Ftr, ytr, Fte, yte, 'C=1;balanced')})
        rows.append({**common, **fit_row('svm_rbf_bal', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed),
                                         Ftr, ytr, Fte, yte, f'C=1;gamma=scale({gam:.4g});balanced')})
        if not null:
            t1 = time.time()
            Kb_tr, Kb_te = kernels.quantum_kernels(Ftr, Fte, beta=0.25)
            rows.append({**common, **fit_row('qsvm_bal_b0.25', SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed),
                                             Kb_tr, ytr, Kb_te, yte, 'C=1;beta=0.25;raw;balanced'), 'kernel_sec': round(time.time() - t1, 1)})
            del Kb_tr, Kb_te
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                              scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
            gs.fit(Ftr, ytr)
            r = row_metrics(gs.best_estimator_, Ftr, ytr, Fte, yte)
            r.update({'classifier': 'svm_rbf_cv', 'fit_sec': 0.0,
                      'hyperparams': f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']};cv_f1={gs.best_score_:.4f}"})
            rows.append({**common, **r})
            # ---- geometry on trace-normalised copies, lambda = 1e-2 N
            N = len(ytr)
            lam = LAMBDA_REL * N
            ypm = 2.0 * ytr.astype(np.float64) - 1.0
            Kr_tr = kernels.rbf_kernels(Ftr, Fte, gam)[0]
            wQ, VQ = geometry.eigh_trace_normalised(Kq_tr)
            wR, VR = geometry.eigh_trace_normalised(Kr_tr)
            g_rq = geometry.geometric_difference(wR, VR, wQ, VQ, lam)
            g_qr = geometry.geometric_difference(wQ, VQ, wR, VR, lam)
            sQ = geometry.model_complexity(wQ, VQ, ypm, lam)[0]
            sR = geometry.model_complexity(wR, VR, ypm, lam)[0]
            ktaQ = geometry.kta_and_label_variance(Kq_tr, ypm, topk=1)[0]
            ktaR = geometry.kta_and_label_variance(Kr_tr, ypm, topk=1)[0]
            grows.append({**common, 'g_rbf_to_q': g_rq, 'g_q_to_rbf': g_qr, 's_Q': sQ, 's_RBF': sR,
                          'kta_Q': ktaQ, 'kta_RBF': ktaR, 'r_ratio': sR / (g_rq ** 2 * sQ), 'gamma_scale': float(gam)})
        got = {r['classifier']: r['test_f1'] for r in rows if r['seed'] == seed}
        print(f'{tag} seed={seed} ntr={len(ytr)} nte={len(yte)} tpos={int(yte.sum())} | ' +
              ' '.join(f'{k}={v:.3f}' for k, v in got.items()) +
              (f' | g={grows[-1]["g_rbf_to_q"]:.2f} sQ={grows[-1]["s_Q"]:.1f} sR={grows[-1]["s_RBF"]:.1f}' if grows else '') +
              f' | {time.time() - t0:.0f}s', flush=True)
        del Kq_tr, Kq_te
    os.makedirs(out_dir, exist_ok=True)
    if grows:
        pd.DataFrame(grows).to_csv(os.path.join(out_dir, 'geo_' + tag + '.csv'), index=False)
    pd.DataFrame(rows).to_csv(dest, index=False)
    print('wrote', dest, flush=True)


def run_compute(model, q, label, out_dir, null, n_jobs):
    if label not in json.load(open(TESTABLE))['testable']:
        print('label', label, 'not testable, nothing to do', flush=True)
        return
    run_label(model, q, label, out_dir, null, n_jobs)


# ----------------------------------------------------------------------------- aggregate
def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        adj[idx] = run
    return adj


def compare(df, qsvms, baselines, labels):
    """Paired summaries per (model, q, label, qsvm, baseline) with Holm over `labels` (per model, q, qsvm, baseline)."""
    out = []
    for (model, q), g in df.groupby(['model', 'q']):
        piv = g.pivot_table(index=['label', 'seed'], columns='classifier', values='test_f1')
        for a in qsvms:
            for b in baselines:
                rec = []
                for label in labels:
                    if (label,) not in [(l,) for l in piv.index.get_level_values(0).unique()]:
                        continue
                    pa, pb = piv.loc[label][a].to_numpy(), piv.loc[label][b].to_numpy()
                    s = stats.paired_summary(pa, pb)
                    rec.append({'model': model, 'q': q, 'label': label, 'qsvm': a, 'baseline': b, 'n_seeds': len(pa),
                                'qsvm_mean': pa.mean(), 'base_mean': pb.mean(), **s})
                if rec:
                    r = pd.DataFrame(rec)
                    r['p_sf_holm'] = holm(r.p_signflip_one_sided)
                    r['p_boot_holm'] = holm(r.p_value)
                    r['sig'] = ((r.p_sf_holm < 0.05) & (r.p_boot_holm < 0.05) & (r.delta_mean > 0)).astype(int)
                    r['all5'] = (r.wins == r.n_seeds).astype(int)
                    out += r.to_dict('records')
    return pd.DataFrame(out)


def favourable(comp, qsvm):
    """label, q -> number of encoders where qsvm is significant vs BOTH baselines; favourable if >= 2."""
    c = comp[(comp.qsvm == qsvm) & comp.baseline.isin(BASELINES)]
    both = c.groupby(['model', 'q', 'label']).agg(sig=('sig', 'min'), n=('sig', 'count'), all5=('all5', 'min')).reset_index()
    both = both[both.n == len(BASELINES)]
    f = both.groupby(['q', 'label']).agg(n_enc_sig=('sig', 'sum'), n_enc_all5=('all5', 'sum')).reset_index()
    f['favourable'] = (f.n_enc_sig >= 2).astype(int)
    return f


def md(cols, rows):
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def aggregate(parts, out_dir):
    meta = json.load(open(TESTABLE))
    labels = meta['testable']
    dirs = [parts]
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, '*_q*.csv')) if not os.path.basename(f).startswith(('geo_', 'null_')))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)
    geo = pd.concat([pd.read_csv(f) for f in sorted(f for d in dirs for f in glob.glob(os.path.join(d, 'geo_*.csv')))], ignore_index=True)
    comp = compare(df, QSVMS, BASELINES + ['svm_rbf_cv'], labels)
    comp.to_csv(os.path.join(out_dir, 'comparison.csv'), index=False)
    cell = df.groupby(['model', 'q', 'label', 'classifier']).test_f1.mean().unstack('classifier')
    cell.reset_index().to_csv(os.path.join(out_dir, 'cell_means.csv'), index=False)

    lg = geo.groupby(['label', 'model', 'q']).agg(
        pos_frac=('pos_frac', 'mean'), test_pos=('test_pos', 'mean'), g_rbf_to_q=('g_rbf_to_q', 'mean'),
        g_q_to_rbf=('g_q_to_rbf', 'mean'), s_Q=('s_Q', 'mean'), s_RBF=('s_RBF', 'mean'), kta_Q=('kta_Q', 'mean'),
        kta_RBF=('kta_RBF', 'mean'), r_ratio=('r_ratio', 'mean'), n_seeds=('seed', 'count')).reset_index()
    lg['sQ_over_sRBF'] = lg.s_Q / lg.s_RBF
    lg.to_csv(os.path.join(out_dir, 'label_geometry.csv'), index=False)
    r8 = geo[geo.q == 8].groupby('label').r_ratio.mean().sort_values(ascending=False)
    top3 = list(r8.index[:3])
    json.dump({'r_mean_q8': r8.to_dict(), 'top3': top3}, open(os.path.join(out_dir, 'top3.json'), 'w'), indent=1)

    L = ['# N3 summary: composite CheXpert labels', '',
         f'{len(df)} rows in all_results.csv; testable labels ({len(labels)}): {", ".join(labels)}. '
         f'Not testable (mean test positives < {MIN_TEST_POS}): {", ".join(meta["not_testable"]) or "none"}. '
         'Seeds 0-9. Positive class = finding. F1 = test F1 of the positive class, mean over seeds. '
         'p = Holm-adjusted one-sided exact sign-flip / bootstrap p of QSVM(beta=1) > baseline (family = testable labels).', '']
    cnt = pd.read_csv(os.path.join(HERE, 'label_counts.csv')).groupby('label').agg(
        rows=('n_rows', 'mean'), uncertain=('n_uncertain', 'mean'), prev=('pos_frac', 'mean'), test_pos=('test_pos', 'mean'),
        train_pos=('train_pos', 'mean')).reindex(meta['mean_test_pos'].keys())
    L += ['## Labels: prevalence and rows (mean over 3 encoders x 10 seeds)', '',
          md(['label', 'rows kept', 'uncertain dropped', 'prevalence', 'train pos', 'test pos', 'testable'],
             [[l, f'{r.rows:.0f}', f'{r.uncertain:.0f}', f'{r.prev:.3f}', f'{r.train_pos:.0f}', f'{r.test_pos:.1f}', 'yes' if l in labels else 'no']
              for l, r in cnt.iterrows()]), '']
    L += ['## Mean F1 and paired p, per label, encoder, q', '',
          md(['label', 'encoder', 'q', 'QSVM b1', 'QSVM b0.25', 'linear', 'RBF', 'CV-RBF', 'p_sf vs lin', 'p_sf vs RBF', 'p_boot vs lin', 'p_boot vs RBF', 'wins vs lin/RBF'],
             [[l, m, q] + [f'{cell.loc[(m, q, l), c]:.3f}' for c in MAIN_CLF] +
              [f'{comp[(comp.model == m) & (comp.q == q) & (comp.label == l) & (comp.qsvm == "qsvm_bal") & (comp.baseline == b)][col].iloc[0]:.3f}'
               for col in ['p_sf_holm', 'p_boot_holm'] for b in BASELINES] +
              ['/'.join(str(int(comp[(comp.model == m) & (comp.q == q) & (comp.label == l) & (comp.qsvm == "qsvm_bal") & (comp.baseline == b)].wins.iloc[0])) for b in BASELINES)]
              for l in labels for m in ENCODERS for q in QS if (m, q, l) in cell.index]), '']
    f1s = favourable(comp, 'qsvm_bal')
    f2s = favourable(comp, 'qsvm_bal_b0.25')
    L += ['## Pre-registered rule: quantum-favourable labels', '',
          f'QSVM beta=1 significant (both Holm-adjusted p < 0.05) against BOTH linear and RBF in >= 2 of 3 encoders at the same q: '
          f'**{int(f1s.favourable.sum())}** (label, q) combinations.',
          '', md(['q', 'label', 'encoders significant', 'encoders with 5/5 wins vs both', 'favourable'],
                 [[r.q, r.label, r.n_enc_sig, r.n_enc_all5, r.favourable] for r in f1s.itertuples() if r.n_enc_sig > 0 or r.n_enc_all5 > 0]) or '', '',
          f'Secondary, beta=0.25: favourable combinations **{int(f2s.favourable.sum())}**.', '']
    nsig = comp.groupby(['qsvm', 'baseline']).agg(sig=('sig', 'sum'), all5=('all5', 'sum'), cells=('sig', 'count'),
                                                  mean_delta=('delta_mean', 'mean')).reset_index()
    rawc = comp.groupby(['qsvm', 'baseline']).agg(cells=('sig', 'count'), raw_sf=('p_signflip_one_sided', lambda x: int((x < 0.05).sum())),
                                                  raw_boot=('p_value', lambda x: int((x < 0.05).sum()))).reset_index()
    L += ['## Raw (uncorrected) one-sided p < 0.05 cells, real labels; expected by chance = 0.05 x cells', '',
          md(['qsvm', 'baseline', 'cells', 'raw sign-flip p<0.05', 'raw bootstrap p<0.05', 'expected'],
             [[r.qsvm, r.baseline, r.cells, r.raw_sf, r.raw_boot, f'{0.05 * r.cells:.1f}'] for r in rawc.itertuples()]), '']
    L += ['## Significant / all-seeds-win cells by comparison', '',
          md(['qsvm', 'baseline', 'cells', 'Holm-significant', '5/5 wins (uncorrected, p=1/32)', 'mean delta F1'],
             [[r.qsvm, r.baseline, r.cells, r.sig, r.all5, f'{r.mean_delta:+.4f}'] for r in nsig.itertuples()]), '']
    L += ['## Geometry per label (mean over seeds)', '',
          md(['label', 'encoder', 'q', 'g(RBF to Q)', 's_Q', 's_RBF', 's_Q/s_RBF', 'KTA_Q', 'KTA_RBF', 'r = s_RBF/(g^2 s_Q)'],
             [[r.label, r.model, r.q, f'{r.g_rbf_to_q:.2f}', f'{r.s_Q:.1f}', f'{r.s_RBF:.1f}', f'{r.sQ_over_sRBF:.2f}',
               f'{r.kta_Q:.4f}', f'{r.kta_RBF:.4f}', f'{r.r_ratio:.3f}'] for r in lg.itertuples()]), '',
          f'Top-3 labels by mean r at q = 8 (over encoders and seeds): {", ".join(top3)}.', '',
          md(['label', 'mean r (q=8)'], [[l, f'{v:.3f}'] for l, v in r8.items()]), '']


    # ---- interaction order vs single-finding components (G2, read-only per-seed F1 copy; different splits: descriptive)
    g2f = os.path.join(HERE, 'g2_component_f1.csv')
    if os.path.exists(g2f):
        g2 = pd.read_csv(g2f)
        gp = g2.pivot_table(index=['model', 'q', 'label', 'seed'], columns='classifier', values='test_f1')
        gap2 = (gp['qsvm_bal'] - gp['svm_rbf_bal']).groupby(['model', 'q', 'label']).mean()
        gap2l = (gp['qsvm_bal'] - gp['svm_linear_bal']).groupby(['model', 'q', 'label']).mean()
        cp = df.pivot_table(index=['model', 'q', 'label', 'seed'], columns='classifier', values='test_f1')
        gapc = (cp['qsvm_bal'] - cp['svm_rbf_bal']).groupby(['model', 'q', 'label']).mean()
        gapcl = (cp['qsvm_bal'] - cp['svm_linear_bal']).groupby(['model', 'q', 'label']).mean()
        irows, omitted = [], set()
        for l in labels:
            comps = COMPOSITES[l][0]
            have = [c for c in comps if (c in set(g2.label))]
            omitted |= {c for c in comps if c not in have}
            for m in ENCODERS:
                for q in QS:
                    if (m, q, l) not in gapc.index or not have:
                        continue
                    ga = float(np.mean([gap2.loc[(m, q, c)] for c in have if (m, q, c) in gap2.index]))
                    gb = float(np.mean([gap2l.loc[(m, q, c)] for c in have if (m, q, c) in gap2l.index]))
                    irows.append({'label': l, 'order': len(comps), 'n_components_used': len(have), 'model': m, 'q': q,
                                  'gap_rbf_composite': gapc.loc[(m, q, l)], 'gap_rbf_components': ga,
                                  'diff_rbf': gapc.loc[(m, q, l)] - ga, 'gap_lin_composite': gapcl.loc[(m, q, l)],
                                  'gap_lin_components': gb, 'diff_lin': gapcl.loc[(m, q, l)] - gb})
        ir = pd.DataFrame(irows)
        ir.to_csv(os.path.join(out_dir, 'interaction_order.csv'), index=False)
        irq = ir.groupby(['label', 'order', 'q']).agg(gap_comp=('gap_rbf_composite', 'mean'), gap_parts=('gap_rbf_components', 'mean'),
                                                       diff=('diff_rbf', 'mean'), diff_lin=('diff_lin', 'mean')).reset_index()
        byord = ir.groupby('order').agg(gap_comp_rbf=('gap_rbf_composite', 'mean'), gap_parts_rbf=('gap_rbf_components', 'mean'),
                                         diff_rbf=('diff_rbf', 'mean'), gap_comp_lin=('gap_lin_composite', 'mean'),
                                         diff_lin=('diff_lin', 'mean'), cells=('diff_rbf', 'count')).reset_index()
        L += ['## Interaction order: QSVM(b1) minus RBF F1 gap, composite vs mean of its single-finding components (G2)', '',
              'Components not available in G2 (not testable there) and omitted: ' + (', '.join(sorted(omitted)) or 'none') + '. '
              'Splits differ, so descriptive only. diff = composite gap minus components gap (positive = gap larger for the composite).', '',
              md(['label', 'order', 'q', 'gap composite (vs RBF)', 'gap components', 'diff vs RBF', 'diff vs linear'],
                 [[r.label, r.order, r.q, f'{r.gap_comp:+.4f}', f'{r.gap_parts:+.4f}', f'{r.diff:+.4f}', f'{r.diff_lin:+.4f}'] for r in irq.itertuples()]), '',
              md(['order', 'cells', 'gap composite vs RBF', 'gap composite vs linear', 'diff vs RBF', 'diff vs linear'],
                 [[r.order, r.cells, f'{r.gap_comp_rbf:+.4f}', f'{r.gap_comp_lin:+.4f}', f'{r.diff_rbf:+.4f}', f'{r.diff_lin:+.4f}'] for r in byord.itertuples()]), '']

    # ---- null
    nfiles = sorted(f for d in [parts + '_null'] for f in glob.glob(os.path.join(d, 'null_*_q*.csv')))
    if nfiles:
        nd = pd.concat([pd.read_csv(f) for f in nfiles], ignore_index=True)
        nd.to_csv(os.path.join(out_dir, 'null_results.csv'), index=False)
        nc = compare(nd, ['qsvm_bal'], BASELINES, labels)
        nc.to_csv(os.path.join(out_dir, 'null_comparison.csv'), index=False)
        nf = favourable(nc, 'qsvm_bal')
        rc = comp[(comp.qsvm == 'qsvm_bal') & comp.baseline.isin(BASELINES)]
        def both_all5(c):
            g = c.groupby(['model', 'q', 'label']).all5.min()
            return int((g == 1).sum()), len(g)
        ra, rn = both_all5(rc)
        na, nn = both_all5(nc)
        nraw = nc.groupby('baseline').agg(cells=('sig', 'count'), raw_sf=('p_signflip_one_sided', lambda x: int((x < 0.05).sum())),
                                          raw_boot=('p_value', lambda x: int((x < 0.05).sum())), two=('p_signflip_two_sided', lambda x: int((x < 0.05).sum())))
        L += ['## Permuted-label null (qsvm_bal, linear, RBF)', '',
              'Raw one-sided p < 0.05 on permuted labels (sign-flip / bootstrap / two-sided sign-flip) per baseline: ' +
              '; '.join(f'{b}: {r.raw_sf}/{r.raw_boot}/{r.two} of {r.cells}' for b, r in nraw.iterrows()), '',
              f'Rows: {len(nd)}. Favourable (label, q) combinations on permuted labels: {int(nf.favourable.sum())}. '
              f'Holm-significant comparisons: {int(nc.sig.sum())} of {len(nc)}.',
              f'Cells (label, encoder, q) with 5/5 wins over BOTH baselines: real labels {ra} / {rn}; permuted labels {na} / {nn}.',
              f'Mean delta F1 QSVM minus linear / RBF, real: {rc[rc.baseline == "svm_linear_bal"].delta_mean.mean():+.4f} / '
              f'{rc[rc.baseline == "svm_rbf_bal"].delta_mean.mean():+.4f}; permuted: {nc[nc.baseline == "svm_linear_bal"].delta_mean.mean():+.4f} / '
              f'{nc[nc.baseline == "svm_rbf_bal"].delta_mean.mean():+.4f}.', '']

    open(os.path.join(out_dir, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('summary.md written; top3 =', top3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['counts', 'compute', 'aggregate'])
    ap.add_argument('--model', choices=ENCODERS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--label', choices=FINDINGS)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--null', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    SEEDS[:] = data.parse_seeds(a.seeds)
    if a.mode == 'counts':
        run_counts()
    elif a.mode == 'compute':
        out = a.out or os.path.join(HERE, 'parts_null' if a.null else 'parts')
        os.makedirs(out, exist_ok=True)
        run_compute(a.model, a.q, a.label, out, a.null, a.n_jobs)
    else:
        aggregate(a.out or os.path.join(HERE, 'parts'), HERE)
