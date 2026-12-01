#!/usr/bin/env python
"""
run.py -- results/2026-11_method_best_classical (R1): tuned classical models vs the QSVM.
Design: README.md (committed first).

  compute    python run.py compute --model medsiglip-448-v2 --fs 4 --seeds 0-9 [--out parts] [--n_jobs 8]
             fs in {4, 8, 16, full}; one CSV per (model, fs): 10 seeds x 5 classifiers.
  aggregate  python run.py aggregate
             parts/*.csv + rerun_v2 QSVM rows -> all_results.csv, comparison.csv, summary.md
"""
import argparse
import glob
import importlib.util
import os
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, stats  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
MODELS = ['medsiglip-448-v2', 'rad-dino']
RERUN_NAME = {'medsiglip-448-v2': 'medsiglip-v2', 'rad-dino': 'rad-dino'}
RERUN_CSV = os.path.join(_REPO, "results/2026-11_rerun_v2/all_results.csv")
QS = [4, 8, 16]
CLASSIFIERS = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
QSVM_VARIANTS = ['qsvm_bal', 'qsvm_bal_b0.25']

# seeded PCA from this worktree's qve/process.py
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402


class OversampleMLP(BaseEstimator, ClassifierMixin):
    """MLPClassifier fitted after random oversampling of the minority class to parity (sklearn 1.6 MLP has
    no sample_weight).  Oversampling happens inside fit, so inside every CV training fold."""

    def __init__(self, hidden_layer_sizes=(64,), alpha=1e-4, random_state=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        small, big = (pos, neg) if len(pos) < len(neg) else (neg, pos)
        extra = rng.choice(small, size=len(big) - len(small), replace=True)
        idx = rng.permutation(np.concatenate([np.arange(len(y)), extra]))
        self.mlp_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha, early_stopping=True,
                                  max_iter=500, random_state=self.random_state).fit(X[idx], y[idx])
        self.classes_ = self.mlp_.classes_
        return self

    def predict(self, X):
        return self.mlp_.predict(X)

    def predict_proba(self, X):
        return self.mlp_.predict_proba(X)


def candidates(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from qml_exact import svm
    return {
        'logreg': (LogisticRegression(class_weight='balanced', max_iter=5000),
                   {'C': [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]}),
        'svm_rbf': (SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID),
        'rf': (RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=1),
               {'n_estimators': [200, 500], 'max_depth': [None, 8], 'min_samples_leaf': [1, 5]}),
        'hgb': (HistGradientBoostingClassifier(random_state=seed),
                {'learning_rate': [0.03, 0.1], 'max_depth': [3, 6], 'max_iter': [100, 300]}),
        'mlp': (OversampleMLP(random_state=seed),
                {'hidden_layer_sizes': [(64,), (128, 64)], 'alpha': [1e-4, 1e-2, 1.0]}),
    }


def score_vec(clf, X):
    return clf.decision_function(X) if hasattr(clf, 'decision_function') else clf.predict_proba(X)[:, 1]


def run_one(name, est, grid, Ftr, ytr, Fte, yte, seed, n_jobs):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight
    t0 = time.time()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(est, grid, scoring='f1', cv=cv, n_jobs=n_jobs, refit=True, error_score='raise')
    if name == 'hgb':
        gs.fit(Ftr, ytr, sample_weight=compute_sample_weight('balanced', ytr))
    else:
        gs.fit(Ftr, ytr)
    best = gs.best_estimator_
    pred = best.predict(Fte)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {
        'classifier': name, 'cv_f1': float(gs.best_score_), 'test_f1': f1,
        'test_precision': float(precision_score(yte, pred, pos_label=1, zero_division=0)),
        'test_recall': float(recall_score(yte, pred, pos_label=1, zero_division=0)),
        'test_accuracy': float(accuracy_score(yte, pred)),
        'test_auc': float(roc_auc_score(yte, score_vec(best, Fte))),
        'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
        'hyperparams': ';'.join(f'{k}={v}' for k, v in sorted(gs.best_params_.items())),
        'fit_sec': round(time.time() - t0, 1),
    }


def run_cell(model, fs, seeds, out_dir, n_jobs):
    from sklearn.preprocessing import StandardScaler
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        if fs == 'full':
            Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, seed)
            sc = StandardScaler().fit(Xtr)
            Ftr, Fte = sc.transform(Xtr).astype(np.float64), sc.transform(Xte).astype(np.float64)
            ytr, yte = np.asarray(ytr), np.asarray(yte)
        else:
            Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, int(fs), seed)
        common = {'model': model, 'featureset': 'full' if fs == 'full' else 'pca', 'q': fs, 'seed': seed,
                  'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
                  'emb_dim': X.shape[1], 'feat_dim': Ftr.shape[1], 'source_file': fname}
        del X
        out = []
        for name, (est, grid) in candidates(seed).items():
            r = run_one(name, est, grid, Ftr, ytr, Fte, yte, seed, n_jobs)
            rows.append({**common, **r})
            print(f'  {name}: test_f1={r["test_f1"]:.3f} cv={r["cv_f1"]:.3f} {r["fit_sec"]}s', flush=True)
            out.append(f"{name}={r['test_f1']:.3f}(cv{r['cv_f1']:.2f},{r['fit_sec']:.0f}s)")
        print(f'{model} fs={fs} seed={seed} ntr={len(ytr)} nte={len(yte)} | ' + ' '.join(out) +
              f' | total {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_fs{fs}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)


# ----------------------------------------------------------------------------- aggregate
def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def select(g, how):
    """g: rows of ONE (model, q, seed) candidate set, already in tie-break order.
    how = cv: argmax cv_f1 (first on ties); oracle: argmax test_f1."""
    g = g.reset_index(drop=True)
    return g.loc[g['cv_f1'].idxmax() if how == 'cv' else g['test_f1'].idxmax()]


def aggregate(parts_dir, out_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, '*_fs*.csv')))
    if not files:
        sys.exit(f'no parts in {parts_dir}')
    cl = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cl['q'] = cl['q'].astype(str)
    cl['cls_order'] = cl['classifier'].map({c: i for i, c in enumerate(CLASSIFIERS)})
    rr = pd.read_csv(RERUN_CSV)
    inv = {v: k for k, v in RERUN_NAME.items()}
    rr = rr[rr.classifier.isin(QSVM_VARIANTS) & rr.model.isin(inv) & rr.q.isin(QS) & (rr.seed <= 9)].copy()
    rr['model'] = rr['model'].map(inv)
    rr['featureset'] = 'qsvm'
    rr['q'] = rr['q'].astype(str)
    keep = ['model', 'featureset', 'q', 'seed', 'classifier', 'test_f1', 'test_precision', 'test_recall',
            'test_accuracy', 'test_auc', 'n_pred_pos', 'collapse', 'hyperparams']
    allr = pd.concat([cl.drop(columns=['cls_order']), rr[keep]], ignore_index=True)
    allr.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)
    print(f'all_results.csv: {len(allr)} rows ({len(cl)} classical, {len(rr)} qsvm)')

    comp = []
    for model in MODELS:
        for q in QS:
            qs = str(q)
            pca = cl[(cl.model == model) & (cl.featureset == 'pca') & (cl.q == qs)]
            full = cl[(cl.model == model) & (cl.featureset == 'full')]
            sets = {'pca': pca, 'full': full, 'pooled': pd.concat([pca, full])}
            for sname, S in sets.items():
                if S.empty:
                    continue
                for how in ['cv', 'oracle']:
                    rows = []
                    for seed, g in S.groupby('seed'):
                        g = g.sort_values(['featureset', 'cls_order'])  # pca before full, then classifier order
                        b = select(g, how)
                        rows.append({'seed': seed, 'best_f1': b['test_f1'], 'best_auc': b['test_auc'],
                                     'pick': f"{b['featureset']}:{b['classifier']}"})
                    B = pd.DataFrame(rows).set_index('seed')
                    pc = B['pick'].value_counts().to_dict()
                    picks = ' '.join(f'{k}={v}' for k, v in sorted(pc.items(), key=lambda kv: -kv[1]))
                    for qv in QSVM_VARIANTS:
                        Q = rr[(rr.model == model) & (rr.q == qs) & (rr.classifier == qv)].set_index('seed')
                        idx = B.index.intersection(Q.index)
                        a, bb = Q.loc[idx, 'test_f1'].to_numpy(), B.loc[idx, 'best_f1'].to_numpy()
                        s = stats.paired_summary(a, bb)
                        comp.append({'model': model, 'q': q, 'candset': sname, 'selection': how, 'qsvm': qv,
                                     'n_seeds': len(idx), 'qsvm_f1': a.mean(), 'best_classical_f1': bb.mean(),
                                     'delta_mean': a.mean() - bb.mean(), 'wins': s['wins'], 'ties': s['ties'],
                                     'losses': s['losses'], 'ci_low_95': s['ci_low_95'], 'ci_high_95': s['ci_high_95'],
                                     'p_signflip_one_sided': s['p_signflip_one_sided'],
                                     'p_signflip_two_sided': s['p_signflip_two_sided'],
                                     'best_classical_auc': B['best_auc'].mean(),
                                     'qsvm_auc': Q.loc[idx, 'test_auc'].mean(), 'picks': picks})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, 'comparison.csv'), index=False)
    print(f'comparison.csv: {len(comp)} rows')
    write_summary(cl, rr, comp, out_dir)


def md_table(cols, rows):
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] +
                     ['| ' + ' | '.join(r) + ' |' for r in rows])


def write_summary(cl, rr, comp, out_dir):
    L = ['# 2026-11_method_best_classical: summary (aggregates only)', '',
         f'{len(cl)} classical rows, seeds {sorted(int(s) for s in cl.seed.unique())}. Test F1 of class 1 (Private). '
         'Classical models tuned by 5-fold CV F1 on the train split; QSVM untuned (C = 1), from rerun_v2. '
         'Best classical chosen by CV F1 (never by test); `oracle` = best by test, optimistic.', '',
         '## Mean test F1 (sd) per classifier and feature set; AUC in the second table', '']
    rows, rows_auc = [], []
    for model in MODELS:
        for fsn, label in [(str(q), f'pca q={q}') for q in QS] + [('full', 'full embedding')]:
            sub = cl[(cl.model == model) & (cl.q == fsn)]
            if sub.empty:
                continue
            cells, ac = [], []
            for c in CLASSIFIERS:
                s = sub[sub.classifier == c]
                cells.append(f"{s.test_f1.mean():.3f} ({s.test_f1.std(ddof=1):.3f})" + (f" c{int(s.collapse.sum())}" if s.collapse.sum() else ''))
                ac.append(f"{s.test_auc.mean():.3f}")
            rows.append([model, label] + cells)
            rows_auc.append([model, label] + ac)
    L.append(md_table(['encoder', 'features'] + CLASSIFIERS, rows))
    L += ['', '(cN = N collapsed seeds of 10.)', '', md_table(['encoder', 'features (AUC)'] + CLASSIFIERS, rows_auc), '',
          '## QSVM reference (rerun_v2, mean test F1, sd)', '']
    rows = []
    for model in MODELS:
        for q in QS:
            r = [model, str(q)]
            for qv in QSVM_VARIANTS:
                s = rr[(rr.model == model) & (rr.q == str(q)) & (rr.classifier == qv)]
                r.append(f"{s.test_f1.mean():.3f} ({s.test_f1.std(ddof=1):.3f})")
            rows.append(r)
    L.append(md_table(['encoder', 'q'] + QSVM_VARIANTS, rows))
    for how in ['cv', 'oracle']:
        for sname in ['pooled', 'pca', 'full']:
            c = comp[(comp.selection == how) & (comp.candset == sname)]
            title = f'## QSVM vs best classical, candset={sname}, selection={how}' + (' (ORACLE: best by test)' if how == 'oracle' else '')
            L += ['', title, '', 'delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.', '']
            rows = []
            for _, r in c.iterrows():
                rows.append([r.model, str(r.q), r.qsvm, f'{r.qsvm_f1:.3f}', f'{r.best_classical_f1:.3f}', f'{r.delta_mean:+.3f}',
                             f'{int(r.wins)}/{int(r.ties)}/{int(r.losses)}', fmt_p(r.p_signflip_one_sided),
                             fmt_p(r.p_signflip_two_sided), r.picks])
            L.append(md_table(['encoder', 'q', 'qsvm', 'QSVM F1', 'best classical F1', 'delta', 'W/T/L', 'p1', 'p2', 'picks'], rows))
    L += ['', f'Collapsed classical fits: {int(cl.collapse.sum())} of {len(cl)}.']
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('summary.md written')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('compute')
    c.add_argument('--model', required=True, choices=MODELS)
    c.add_argument('--fs', required=True, choices=['4', '8', '16', 'full'])
    c.add_argument('--seeds', default='0-9')
    c.add_argument('--out', default=os.path.join(HERE, 'parts'))
    c.add_argument('--n_jobs', type=int, default=8)
    a = sp.add_parser('aggregate')
    a.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    a.add_argument('--out', default=HERE)
    args = ap.parse_args()
    if args.cmd == 'compute':
        run_cell(args.model, args.fs, data.parse_seeds(args.seeds), args.out, args.n_jobs)
    else:
        aggregate(args.parts, args.out)
