#!/usr/bin/env python
"""
run.py -- results/2026-11_rerun_v2: the paper's full comparison grid recomputed on the clean
embeddings with RAW kernels (unit diagonal, no trace normalisation, train and test alike) and
class weighting on both sides.  Table 11, step 4 of the Nov 2026 audit.  Through qml_exact.

  compute    python run.py compute --model medsiglip-v2 --q 4 --seeds 0-9 [--out parts]
             one CSV per (model, q): 10 seeds x all classifiers, one row per classifier.
  aggregate  python run.py aggregate
             parts/*.csv -> all_results.csv, comparison.csv, summary.md, tier1_v2.tex

Encoders (label -> folder, type-9 parquet):
  medsiglip-v2  medsiglip-448-embeddings-v2/20-seeds   (all 20 seeds real MedSigLIP)
  rad-dino      rad-dino-embeddings/20-seeds
  vit-b32-timm  vit-base-patch32-224-embeddings/20-seeds, cls_embedding file
                (timm augreg_in21k_ft_in1k weights; labelled vit-b32-timm in all outputs)
The first and last are not in qml_exact.data.MODELS; they are added to that dict at import time
below (qml_exact itself is not edited).

Split and features: qml_exact.data.split_and_prepare = paper 80/10/10 stratified split, StandardScaler
(train), PCA-q (train; svd_solver='full', random_state=0 since fix/kernel-scaling-2026-11), MinMax[-1, 1]
(train + test).  data_prepare_cv is loaded from THIS worktree's qve/process.py so the seeded PCA is used
whatever branch the reference clone ~/orcd/pool/code/QML-MedImage is on.

Classifiers, same features and rows per (model, q, seed):
  qsvm_unbal       SVC(precomputed, C=1)                      raw BSP fidelity kernel, beta = 1
  qsvm_bal         SVC(precomputed, C=1, balanced)            raw, beta = 1
  qsvm_bal_b0.25   SVC(precomputed, C=1, balanced)            raw, angles x 0.25
  svm_linear_unbal SVC(linear, C=1)
  svm_linear_bal   SVC(linear, C=1, balanced)
  svm_rbf_unbal    SVC(rbf, gamma=scale, C=1)
  svm_rbf_bal      SVC(rbf, gamma=scale, C=1, balanced)
  svm_rbf_cv       GridSearchCV(SVC(rbf, balanced), qml_exact.svm.RBF_GRID, 5-fold stratified, f1)
  logreg_bal       LogisticRegression(C=1, balanced, max_iter=5000)
  medsiglip-v2 only, the stored pipeline of the paper (main before fix/kernel-scaling-2026-11):
  qsvm_paper_unbal SVC(precomputed, C=1, probability=True, random_state=seed) on K_train / trace(K_train),
  qsvm_paper_bal   scored on the RAW K_test (see paper_path_kernels below), unweighted and balanced.
Metrics: test f1 / precision / recall / accuracy (positive = 1 = Private), auc from decision_function,
collapse (no positive prediction or F1 == 0), n_sv, train_f1 (training-set F1 of the fitted model).
"""
import argparse
import glob
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, stats, svm  # noqa: E402

# --- encoders of this rerun (added to qml_exact.data.MODELS at import, qml_exact not edited)
data.MODELS['medsiglip-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
data.MODELS['vit-b32-timm'] = (f'{data.BASE}/vit-base-patch32-224-embeddings/20-seeds', 'data_type9+cls_embedding')
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]

# --- seeded PCA from this worktree's qve/process.py (qml_exact.data loads it from the reference clone)
PROCESS_FILE = os.path.join(REPO, 'qve', 'process.py')
_spec = importlib.util.spec_from_file_location('qve_process_wt', PROCESS_FILE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

QSVM_VARIANTS = ['qsvm_unbal', 'qsvm_bal', 'qsvm_bal_b0.25']
PAPER_VARIANTS = ['qsvm_paper_unbal', 'qsvm_paper_bal']
CLASSICAL = ['svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal', 'svm_rbf_cv', 'logreg_bal']
ORDER = QSVM_VARIANTS + PAPER_VARIANTS + CLASSICAL
PAPER_PATH_MODEL = 'medsiglip-v2'


# ----------------------------------------------------------------------------- metrics
def row_metrics(clf, Xtr, ytr, Xte, yte):
    """Test metrics from predict / decision_function, train F1 from predict on the training input."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    pred = clf.predict(Xte)
    dec = clf.decision_function(Xte)
    pred_tr = clf.predict(Xtr)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    r = {
        'test_f1': f1,
        'test_precision': float(precision_score(yte, pred, pos_label=1, zero_division=0)),
        'test_recall': float(recall_score(yte, pred, pos_label=1, zero_division=0)),
        'test_accuracy': float(accuracy_score(yte, pred)),
        'test_auc': float(roc_auc_score(yte, dec)),
        'n_pred_pos': int(pred.sum()),
        'collapse': int(pred.sum() == 0 or f1 == 0.0),
        'n_sv': int(clf.n_support_.sum()) if hasattr(clf, 'n_support_') else -1,
        'train_f1': float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0)),
        'train_accuracy': float(accuracy_score(ytr, pred_tr)),
    }
    if hasattr(clf, 'predict_proba'):
        r['test_auc_proba'] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    return r


def fit_row(name, clf, Xtr, ytr, Xte, yte, hp=''):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    r = row_metrics(clf, Xtr, ytr, Xte, yte)
    r.update({'classifier': name, 'fit_sec': round(time.time() - t0, 3), 'hyperparams': hp})
    return r


def paper_path_kernels(K_train, K_test):
    """The STORED pipeline of the paper (qve/core.py::normalize_kernel_trace as it was on main from
    1e3c163b, 8 Feb 2026, until fix/kernel-scaling-2026-11): the square training Gram was divided by
    its trace, the rectangular test kernel was returned UNCHANGED.  The SVC was therefore fitted on
    K_train / trace(K_train) (entries ~ 1/n_train) and scored on the raw K_test (entries in [0, 1]).
    Reproduced here on purpose, explicitly, so the paper's Tier-1 table can be shown next to the
    corrected one; the patched normalize_kernel_trace (which now raises on a bare rectangular call)
    is NOT used."""
    tr = float(np.trace(K_train))
    return K_train / tr, K_test, tr


# ----------------------------------------------------------------------------- one cell
def run_cell(model, q, seeds, out_dir, n_jobs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte),
                  'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()), 'positive_class': classes[1],
                  'emb_dim': X.shape[1], 'source_file': fname}
        del X

        # quantum kernels, beta = 1 (paper circuit) and beta = 0.25; raw, unit diagonal on train
        t1 = time.time()
        Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
        k1_s = time.time() - t1
        common['trace_train'] = float(np.trace(Kq_tr))
        common['kq_offdiag_mean_train'] = float((Kq_tr.sum() - np.trace(Kq_tr)) / (Kq_tr.shape[0] * (Kq_tr.shape[0] - 1)))
        common['kq_mean_test'] = float(Kq_te.mean())
        rows.append({**common, **fit_row('qsvm_unbal', SVC(kernel='precomputed', C=1.0), Kq_tr, ytr, Kq_te, yte,
                                         'C=1;beta=1;scaling=raw'), 'kernel_sec': round(k1_s, 1)})
        rows.append({**common, **fit_row('qsvm_bal', SVC(kernel='precomputed', C=1.0, class_weight='balanced'),
                                         Kq_tr, ytr, Kq_te, yte, 'C=1;beta=1;scaling=raw;class_weight=balanced'),
                     'kernel_sec': round(k1_s, 1)})
        if model == PAPER_PATH_MODEL:
            Kp_tr, Kp_te, tr = paper_path_kernels(Kq_tr, Kq_te)
            for name, cw in [('qsvm_paper_unbal', None), ('qsvm_paper_bal', 'balanced')]:
                rows.append({**common, **fit_row(name, SVC(kernel='precomputed', C=1.0, probability=True,
                                                           random_state=seed, class_weight=cw),
                                                 Kp_tr, ytr, Kp_te, yte,
                                                 f'C=1;beta=1;scaling=paper(train/trace={tr:.1f},test raw);class_weight={cw}'),
                             'kernel_sec': round(k1_s, 1)})
            del Kp_tr, Kp_te
        del Kq_tr, Kq_te

        t1 = time.time()
        Kb_tr, Kb_te = kernels.quantum_kernels(Ftr, Fte, beta=0.25)
        kb_s = time.time() - t1
        common['trace_train_b0.25'] = float(np.trace(Kb_tr))
        common['kq_offdiag_mean_train_b0.25'] = float((Kb_tr.sum() - np.trace(Kb_tr)) / (Kb_tr.shape[0] * (Kb_tr.shape[0] - 1)))
        rows.append({**common, **fit_row('qsvm_bal_b0.25', SVC(kernel='precomputed', C=1.0, class_weight='balanced'),
                                         Kb_tr, ytr, Kb_te, yte, 'C=1;beta=0.25;scaling=raw;class_weight=balanced'),
                     'kernel_sec': round(kb_s, 1)})
        del Kb_tr, Kb_te

        # classical, same features
        gamma = kernels.gamma_scale(Ftr)
        rows.append({**common, **fit_row('svm_linear_unbal', SVC(kernel='linear', C=1.0, random_state=seed),
                                         Ftr, ytr, Fte, yte, 'C=1')})
        rows.append({**common, **fit_row('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed),
                                         Ftr, ytr, Fte, yte, 'C=1;class_weight=balanced')})
        rows.append({**common, **fit_row('svm_rbf_unbal', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=seed),
                                         Ftr, ytr, Fte, yte, f'C=1;gamma=scale({gamma:.4g})')})
        rows.append({**common, **fit_row('svm_rbf_bal', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed),
                                         Ftr, ytr, Fte, yte, f'C=1;gamma=scale({gamma:.4g});class_weight=balanced')})
        t1 = time.time()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                          scoring='f1', cv=cv, n_jobs=n_jobs, refit=True)
        gs.fit(Ftr, ytr)  # train split only
        r = row_metrics(gs.best_estimator_, Ftr, ytr, Fte, yte)
        r.update({'classifier': 'svm_rbf_cv', 'fit_sec': round(time.time() - t1, 3),
                  'hyperparams': f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']};cv_f1={gs.best_score_:.4f};class_weight=balanced"})
        rows.append({**common, **r})
        rows.append({**common, **fit_row('logreg_bal', LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000),
                                         Ftr, ytr, Fte, yte, 'C=1;class_weight=balanced')})
        got = {r['classifier']: r for r in rows if r['seed'] == seed and r['q'] == q}
        print(f'{model} q={q} seed={seed} ntr={len(ytr)} nte={len(yte)} | ' +
              ' '.join(f"{k}={got[k]['test_f1']:.3f}(tr{got[k]['train_f1']:.2f})" for k in ORDER if k in got) +
              f' | kernels {k1_s:.0f}s+{kb_s:.0f}s total {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)
    return df


# ----------------------------------------------------------------------------- aggregate
def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def aggregate(parts_dir, out_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, '*_q*.csv')))
    if not files:
        sys.exit(f'no parts in {parts_dir}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df['classifier'] = pd.Categorical(df['classifier'], ORDER, ordered=True)
    df = df.sort_values(['model', 'q', 'seed', 'classifier']).reset_index(drop=True)
    df['classifier'] = df['classifier'].astype(str)
    df.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)
    print(f'all_results.csv: {len(df)} rows, {df.groupby(["model", "q"]).ngroups} cells')

    # per-cell means
    cell = df.groupby(['model', 'q', 'classifier']).agg(
        f1_mean=('test_f1', 'mean'), f1_sd=('test_f1', lambda s: s.std(ddof=1)),
        prec_mean=('test_precision', 'mean'), rec_mean=('test_recall', 'mean'),
        acc_mean=('test_accuracy', 'mean'), auc_mean=('test_auc', 'mean'),
        collapse_frac=('collapse', 'mean'), n_sv_mean=('n_sv', 'mean'),
        train_f1_mean=('train_f1', 'mean'), n_seeds=('seed', 'count')).reset_index()
    cell.to_csv(os.path.join(out_dir, 'cell_means.csv'), index=False)

    # paired comparisons
    comp = []
    for (model, q), g in df.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='classifier', values='test_f1')
        qv = [v for v in QSVM_VARIANTS + PAPER_VARIANTS if v in piv.columns]
        for a in qv:
            for b in CLASSICAL + ([v for v in QSVM_VARIANTS if v != a] if a in QSVM_VARIANTS else ['qsvm_bal', 'qsvm_unbal']):
                if b not in piv.columns:
                    continue
                pa, pb = piv[a].to_numpy(), piv[b].to_numpy()
                s = stats.paired_summary(pa, pb)
                comp.append({'model': model, 'q': q, 'qsvm': a, 'baseline': b, 'n_seeds': len(pa),
                             'qsvm_mean': pa.mean(), 'qsvm_sd': pa.std(ddof=1),
                             'base_mean': pb.mean(), 'base_sd': pb.std(ddof=1), **s})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, 'comparison.csv'), index=False)
    print(f'comparison.csv: {len(comp)} rows')

    write_summary(df, cell, comp, out_dir)
    write_tex(cell, comp, out_dir)


def md_table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        out.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(out)


def write_summary(df, cell, comp, out_dir):
    L = ['# 2026-11_rerun_v2: summary', '',
         f'{len(df)} rows, {df.groupby(["model", "q"]).ngroups} (encoder, q) cells, seeds {sorted(int(s) for s in df.seed.unique())}. '
         'Raw kernels (unit diagonal, no trace normalisation) on both train and test; features: paper split, '
         'StandardScaler, seeded PCA-q, MinMax[-1, 1]. Positive class = Private. Mean over seeds unless stated.', '']
    models = [m for m in MODELS if m in set(df.model)]
    present = [c for c in ORDER if c in set(df.classifier)]

    # 33-cell averages
    L += ['## Averages over all (encoder, q) cells', '']
    avg = cell.groupby('classifier').agg(f1=('f1_mean', 'mean'), prec=('prec_mean', 'mean'), rec=('rec_mean', 'mean'),
                                         acc=('acc_mean', 'mean'), auc=('auc_mean', 'mean'),
                                         collapse=('collapse_frac', 'mean'), train_f1=('train_f1_mean', 'mean'),
                                         n_cells=('q', 'count'))
    rows = [[c, f'{avg.loc[c, "f1"]:.4f}', f'{avg.loc[c, "prec"]:.4f}', f'{avg.loc[c, "rec"]:.4f}',
             f'{avg.loc[c, "acc"]:.4f}', f'{avg.loc[c, "auc"]:.4f}', f'{avg.loc[c, "collapse"]:.3f}',
             f'{avg.loc[c, "train_f1"]:.4f}', str(int(avg.loc[c, "n_cells"]))] for c in present]
    L += [md_table(['classifier', 'F1', 'precision', 'recall', 'accuracy', 'AUC', 'collapse frac', 'train F1', 'cells'], rows), '']
    L += ['(qsvm_paper_* exist for medsiglip-v2 only: 11 cells.)', '']

    # per-model averages
    L += ['## Averages per encoder (over its 11 q cells)', '']
    pm = cell.groupby(['model', 'classifier']).agg(f1=('f1_mean', 'mean'), collapse=('collapse_frac', 'mean'),
                                                   train_f1=('train_f1_mean', 'mean'))
    rows = []
    for m in models:
        for c in present:
            if (m, c) in pm.index:
                rows.append([m, c, f'{pm.loc[(m, c), "f1"]:.4f}', f'{pm.loc[(m, c), "collapse"]:.3f}', f'{pm.loc[(m, c), "train_f1"]:.4f}'])
    L += [md_table(['encoder', 'classifier', 'mean F1', 'collapse frac', 'train F1'], rows), '']

    # per-model mean F1 per q
    for m in models:
        L += [f'## {m}: mean test F1 per q (sd in cell_means.csv)', '']
        cm = cell[cell.model == m]
        cols_c = [c for c in present if c in set(cm.classifier)]
        rows = []
        for q in QS:
            cq = cm[cm.q == q].set_index('classifier')
            if cq.empty:
                continue
            rows.append([str(q)] + [f'{cq.loc[c, "f1_mean"]:.3f}' if c in cq.index else '' for c in cols_c])
        L += [md_table(['q'] + cols_c, rows), '']
        L += [f'### {m}: collapse fraction per q', '']
        rows = []
        for q in QS:
            cq = cm[cm.q == q].set_index('classifier')
            if cq.empty:
                continue
            rows.append([str(q)] + [f'{cq.loc[c, "collapse_frac"]:.1f}' if c in cq.index else '' for c in cols_c])
        L += [md_table(['q'] + cols_c, rows), '']
        L += [f'### {m}: training-set F1 per q (QSVM variants)', '']
        qcols = [c for c in QSVM_VARIANTS + PAPER_VARIANTS if c in cols_c]
        rows = []
        for q in QS:
            cq = cm[cm.q == q].set_index('classifier')
            if cq.empty:
                continue
            rows.append([str(q)] + [f'{cq.loc[c, "train_f1_mean"]:.3f}' if c in cq.index else '' for c in qcols])
        L += [md_table(['q'] + qcols, rows), '']

    # significant cells
    L += ['## Paired tests (test F1 over seeds, two-sided sign-flip p < 0.05)', '']
    sig = comp[(comp.p_signflip_two_sided < 0.05) & comp.baseline.isin(CLASSICAL)]
    for a in QSVM_VARIANTS + PAPER_VARIANTS:
        sa = sig[sig.qsvm == a]
        if a not in set(comp.qsvm):
            continue
        wins = sa[sa.delta_mean > 0]
        loss = sa[sa.delta_mean < 0]
        L += [f'### {a}', '',
              f'- cells where {a} beats a classical baseline at p < 0.05: {len(wins)}' +
              (': ' + '; '.join(f'{r.model} q={r.q} vs {r.baseline} (d={r.delta_mean:+.3f}, p={fmt_p(r.p_signflip_two_sided)})' for r in wins.itertuples()) if len(wins) else ''),
              f'- cells where {a} loses to a classical baseline at p < 0.05: {len(loss)} of {len(comp[(comp.qsvm == a) & comp.baseline.isin(CLASSICAL)])}',
              '']
        # against the two headline baselines
        for b in ['svm_linear_bal', 'svm_rbf_cv']:
            cb = comp[(comp.qsvm == a) & (comp.baseline == b)]
            if cb.empty:
                continue
            w = cb[(cb.p_signflip_two_sided < 0.05) & (cb.delta_mean > 0)]
            lo = cb[(cb.p_signflip_two_sided < 0.05) & (cb.delta_mean < 0)]
            L += [f'  - vs {b}: wins at p<0.05 in {len(w)} / {len(cb)} cells' +
                  (' (' + ', '.join(f'{r.model} q={r.q}' for r in w.itertuples()) + ')' if len(w) else '') +
                  f'; losses at p<0.05 in {len(lo)} / {len(cb)} cells' +
                  (' (' + ', '.join(f'{r.model} q={r.q}' for r in lo.itertuples()) + ')' if len(lo) else '') +
                  f'; mean delta over cells {cb.delta_mean.mean():+.4f}; paired wins/ties/losses summed {int(cb.wins.sum())}/{int(cb.ties.sum())}/{int(cb.losses.sum())}']
        L += ['']

    # paper path vs corrected, medsiglip-v2
    pp = cell[(cell.model == PAPER_PATH_MODEL) & cell.classifier.isin(PAPER_VARIANTS + ['qsvm_unbal', 'qsvm_bal'])]
    if not pp.empty:
        L += [f'## {PAPER_PATH_MODEL}: stored pipeline (train / trace, test raw) next to the corrected raw kernels', '']
        rows = []
        for q in QS:
            cq = pp[pp.q == q].set_index('classifier')
            rows.append([str(q)] + [f'{cq.loc[c, "f1_mean"]:.3f} (tr {cq.loc[c, "train_f1_mean"]:.2f}, col {cq.loc[c, "collapse_frac"]:.1f})' if c in cq.index else ''
                                    for c in ['qsvm_paper_unbal', 'qsvm_unbal', 'qsvm_paper_bal', 'qsvm_bal']])
        L += [md_table(['q', 'paper unbal', 'raw unbal', 'paper bal', 'raw bal'], rows), '']

    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('summary.md written')


TEX_NAMES = {'medsiglip-v2': 'MedSigLIP (v2)', 'rad-dino': 'RAD-DINO', 'vit-b32-timm': 'ViT-B/32 (timm)'}


def tex_table(cell, comp, a, b, caption, label):
    """Per encoder and q: a vs b, mean +- sd, wins/10, two-sided sign-flip p."""
    L = [r'\begin{table}[t]', r'\centering', r'\small',
         r'\caption{' + caption + '}', r'\label{' + label + '}',
         r'\begin{tabular}{llcccrc}', r'\toprule',
         r'Encoder & $q$ & QSVM F1 & Baseline F1 & $\Delta$ [95\% CI] & W/T/L & $p$ \\', r'\midrule']
    for m in MODELS:
        cm = comp[(comp.model == m) & (comp.qsvm == a) & (comp.baseline == b)].sort_values('q')
        if cm.empty:
            continue
        first = True
        for r in cm.itertuples():
            name = r'\multirow{' + str(len(cm)) + '}{*}{' + TEX_NAMES.get(m, m) + '}' if first else ''
            first = False
            bold = r.p_signflip_two_sided < 0.05
            d = f'{r.delta_mean:+.3f} [{r.ci_low_95:+.3f}, {r.ci_high_95:+.3f}]'
            p = fmt_p(r.p_signflip_two_sided)
            if bold:
                d, p = r'\textbf{' + d + '}', r'\textbf{' + p + '}'
            L.append(f'{name} & {r.q} & ${r.qsvm_mean:.3f} \\pm {r.qsvm_sd:.3f}$ & ${r.base_mean:.3f} \\pm {r.base_sd:.3f}$ & {d} & {r.wins}/{r.ties}/{r.losses} & {p} \\\\')
        L.append(r'\midrule')
    # overall
    ca = comp[(comp.qsvm == a) & (comp.baseline == b)]
    L.append(r'\multicolumn{2}{l}{All cells (' + str(len(ca)) + ')} & ' +
             f'${ca.qsvm_mean.mean():.3f}$ & ${ca.base_mean.mean():.3f}$ & ${ca.delta_mean.mean():+.3f}$ & '
             f'{int(ca.wins.sum())}/{int(ca.ties.sum())}/{int(ca.losses.sum())} & '
             f'{int((ca.p_signflip_two_sided < 0.05).sum())} cells $p<0.05$ \\\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(L)


def write_tex(cell, comp, out_dir):
    hdr = ('% results/2026-11_rerun_v2/tier1_v2.tex -- generated by run.py aggregate. Test F1 (positive = Private),\n'
           '% mean +- sd over seeds 0-9, paired per seed; W/T/L = seeds where QSVM > / = / < baseline; p = exact\n'
           '% two-sided sign-flip test on the mean paired difference; CI = 10,000-resample paired bootstrap.\n'
           '% Raw fidelity kernels (unit diagonal, no trace normalisation) on train and test; the same PCA-q features\n'
           '% for every classifier. Requires booktabs and multirow.\n\n')
    t1 = tex_table(cell, comp, 'qsvm_bal', 'svm_linear_bal',
                   'Class-balanced QSVM (raw BSP fidelity kernel, $C=1$) vs class-balanced linear SVM ($C=1$) on the '
                   'same PCA-$q$ features; test F1 over seeds 0--9 (mean $\\pm$ sd), paired difference with bootstrap '
                   '95\\% CI, wins/ties/losses and two-sided sign-flip $p$. Bold: $p<0.05$.', 'tab:tier1_v2_balanced')
    t2 = tex_table(cell, comp, 'qsvm_unbal', 'svm_linear_unbal',
                   "The paper's original design with corrected kernel scaling: unweighted QSVM (raw kernel, $C=1$) vs "
                   'unweighted linear SVM ($C=1$), same features and seeds, same statistics as Table~\\ref{tab:tier1_v2_balanced}.',
                   'tab:tier1_v2_unweighted')
    t3 = tex_table(cell, comp, 'qsvm_bal_b0.25', 'svm_linear_bal',
                   'Class-balanced QSVM with bandwidth $\\beta=0.25$ (angles scaled by 0.25, raw kernel, $C=1$) vs '
                   'class-balanced linear SVM ($C=1$).', 'tab:tier1_v2_beta025')
    t4 = tex_table(cell, comp, 'qsvm_bal', 'svm_rbf_cv',
                   'Class-balanced QSVM (raw kernel, $C=1$) vs class-balanced RBF SVM with $C$ and $\\gamma$ tuned by '
                   '5-fold CV on the training split.', 'tab:tier1_v2_rbfcv')
    with open(os.path.join(out_dir, 'tier1_v2.tex'), 'w') as f:
        f.write(hdr + t1 + '\n' + t2 + '\n' + t3 + '\n' + t4)
    print('tier1_v2.tex written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['compute', 'aggregate'])
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.mode == 'aggregate':
        aggregate(a.out, HERE)
    else:
        if a.model is None or a.q is None:
            sys.exit('need --model and --q')
        print(f'data_prepare_cv from {PROCESS_FILE}', flush=True)
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out, a.n_jobs)
