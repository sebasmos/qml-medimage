#!/usr/bin/env python
"""
run.py -- results/2026-11_method_stacking_diversity (idea N2, Table 14). See README.md for the design.

  compute    python run.py compute --model medsiglip-448-v2 --q 4 --seeds 0-9 [--out parts]
  aggregate  python run.py aggregate
Aggregates only are written (no per-patient values; PhysioNet DUA).
"""
import argparse
import glob
import importlib.util
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, stats  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 11, 16]

_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

BASES = ['qsvm_b1', 'qsvm_b025', 'svm_linear', 'svm_rbf', 'logreg', 'svm_rbf4']
STACKS = {'stack_cl': ['svm_linear', 'svm_rbf', 'logreg'],
          'stack_q1': ['svm_linear', 'svm_rbf', 'logreg', 'qsvm_b1'],
          'stack_q025': ['svm_linear', 'svm_rbf', 'logreg', 'qsvm_b025'],
          'stack_rbf4': ['svm_linear', 'svm_rbf', 'logreg', 'svm_rbf4']}
CONTRASTS = [('stack_q1', 'stack_cl'), ('stack_q025', 'stack_cl'), ('stack_rbf4', 'stack_cl')]


def metrics(y, dec, pred):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    return {'test_f1': float(f1_score(y, pred, pos_label=1, zero_division=0)),
            'test_precision': float(precision_score(y, pred, pos_label=1, zero_division=0)),
            'test_recall': float(recall_score(y, pred, pos_label=1, zero_division=0)),
            'test_accuracy': float(accuracy_score(y, pred)),
            'test_auc': float(roc_auc_score(y, dec)), 'n_pred_pos': int(pred.sum())}


def safe_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def pair_row(da, db, pa, pb, y):
    from sklearn.metrics import cohen_kappa_score
    ea, eb = (pa != y).astype(float), (pb != y).astype(float)
    return {'pearson_scores': safe_corr(da, db), 'pearson_errors': safe_corr(ea, eb),
            'kappa': float(cohen_kappa_score(pa, pb)), 'disagreement': float((pa != pb).mean()),
            'double_fault': float(((pa != y) & (pb != y)).mean()),
            'err_a': float(ea.mean()), 'err_b': float(eb.mean())}


def run_cell(model, q, seeds, out_dir):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    res, div = [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte),
                  'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum())}
        K = {}
        K['qsvm_b1'] = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
        K['qsvm_b025'] = kernels.quantum_kernels(Ftr, Fte, beta=0.25)
        K['svm_linear'] = kernels.linear_kernels(Ftr, Fte)
        g = kernels.gamma_scale(Ftr)
        K['svm_rbf'] = kernels.rbf_kernels(Ftr, Fte, g)
        K['svm_rbf4'] = kernels.rbf_kernels(Ftr, Fte, 4 * g)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(skf.split(Ftr, ytr))
        oof = {b: np.zeros(len(ytr)) for b in BASES}
        te = {}
        for b in BASES:
            if b == 'logreg':
                mk = lambda: LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000)
                for tr, va in folds:
                    oof[b][va] = mk().fit(Ftr[tr], ytr[tr]).decision_function(Ftr[va])
                te[b] = mk().fit(Ftr, ytr).decision_function(Fte)
            else:
                Ktr, Kte = K[b]
                mk = lambda: SVC(kernel='precomputed', C=1.0, class_weight='balanced')
                for tr, va in folds:
                    oof[b][va] = mk().fit(Ktr[np.ix_(tr, tr)], ytr[tr]).decision_function(Ktr[np.ix_(va, tr)])
                te[b] = mk().fit(Ktr, ytr).decision_function(Kte)
        del K
        pred = {b: (te[b] > 0).astype(int) for b in BASES}
        for b in BASES:
            res.append({**common, 'method': b, 'kind': 'base', **metrics(yte, te[b], pred[b]),
                        'oof_f1': float(__import__('sklearn.metrics', fromlist=['f1_score']).f1_score(ytr, (oof[b] > 0).astype(int), zero_division=0))})
        for a, b in itertools.combinations(BASES, 2):
            div.append({**common, 'a': a, 'b': b, **pair_row(te[a], te[b], pred[a], pred[b], yte)})
        for s, members in STACKS.items():
            Z_tr = np.column_stack([oof[m] for m in members])
            Z_te = np.column_stack([te[m] for m in members])
            sc = StandardScaler().fit(Z_tr)
            meta = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000).fit(sc.transform(Z_tr), ytr)
            d = meta.decision_function(sc.transform(Z_te))
            p = (d > 0).astype(int)
            res.append({**common, 'method': s, 'kind': 'stack', **metrics(yte, d, p), 'oof_f1': float('nan')})
        r = {x['method']: x['test_f1'] for x in res if x['seed'] == seed and x['q'] == q}
        print(f'{model} q={q} seed={seed} ntr={len(ytr)} | ' + ' '.join(f'{k}={v:.3f}' for k, v in r.items()) +
              f' | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(res).to_csv(os.path.join(out_dir, f'res_{model}_q{q}.csv'), index=False)
    pd.DataFrame(div).to_csv(os.path.join(out_dir, f'div_{model}_q{q}.csv'), index=False)
    print('wrote parts', flush=True)


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def md_table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def aggregate(parts_dir, out_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'res_*.csv')))], ignore_index=True)
    div = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'div_*.csv')))], ignore_index=True)
    res.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)
    div['pair'] = div.a + '|' + div.b
    div.to_csv(os.path.join(out_dir, 'diversity.csv'), index=False)
    comp = []
    for (m, q), g in res.groupby(['model', 'q']):
        for metric in ['test_f1', 'test_auc']:
            piv = g.pivot(index='seed', columns='method', values=metric)
            for a, b in CONTRASTS:
                s = stats.paired_summary(piv[a].to_numpy(), piv[b].to_numpy())
                comp.append({'model': m, 'q': q, 'kind': 'stack', 'metric': metric, 'a': a, 'b': b, 'n_seeds': len(piv),
                             'a_mean': piv[a].mean(), 'b_mean': piv[b].mean(), **s})
    def dpair(g, x, y):
        r = g[((g.a == x) & (g.b == y)) | ((g.a == y) & (g.b == x))].set_index('seed')
        return r
    for (m, q), g in div.groupby(['model', 'q']):
        ref = dpair(g, 'svm_rbf', 'svm_linear')
        for x, y in [('qsvm_b1', 'svm_rbf'), ('qsvm_b1', 'svm_linear'), ('qsvm_b025', 'svm_rbf'), ('qsvm_b025', 'svm_linear'),
                     ('svm_rbf4', 'svm_rbf'), ('svm_rbf4', 'svm_linear')]:
            cur = dpair(g, x, y)
            for metric in ['pearson_scores', 'pearson_errors', 'kappa', 'disagreement', 'double_fault']:
                a, b = cur[metric].reindex(ref.index).to_numpy(), ref[metric].to_numpy()
                ok = ~(np.isnan(a) | np.isnan(b))
                if ok.sum() < 3:
                    continue
                s = stats.paired_summary(a[ok], b[ok])
                comp.append({'model': m, 'q': q, 'kind': 'diversity', 'metric': metric, 'a': f'{x}|{y}', 'b': 'svm_rbf|svm_linear',
                             'n_seeds': int(ok.sum()), 'a_mean': a[ok].mean(), 'b_mean': b[ok].mean(), **s})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, 'comparison.csv'), index=False)

    L = ['# 2026-11_method_stacking_diversity: summary', '',
         f'{len(res)} result rows, {res.groupby(["model", "q"]).ngroups} cells, seeds {sorted(int(s) for s in res.seed.unique())}. '
         'Test split, positive = Private, all means over seeds; p = two-sided exact sign-flip (nominal, no multiplicity correction).', '']
    cm = res.groupby(['model', 'q', 'method']).agg(f1=('test_f1', 'mean'), sd=('test_f1', lambda s: s.std(ddof=1)), auc=('test_auc', 'mean')).reset_index()
    L += ['## Mean test F1 (AUC) per cell: base models and stacks', '']
    meths = BASES + list(STACKS)
    rows = []
    for (m, q), g in cm.groupby(['model', 'q']):
        g = g.set_index('method')
        rows.append([m, str(q)] + [f'{g.loc[x, "f1"]:.3f} ({g.loc[x, "auc"]:.3f})' for x in meths])
    L += [md_table(['encoder', 'q'] + meths, rows), '']
    L += ['## Stacking contrasts (paired over seeds)', '']
    st = comp[comp.kind == 'stack']
    for metric in ['test_f1', 'test_auc']:
        L += [f'### {metric}', '']
        rows = []
        for r in st[st.metric == metric].itertuples():
            rows.append([r.model, str(r.q), r.a, f'{r.a_mean:.4f}', f'{r.b_mean:.4f}', f'{r.delta_mean:+.4f} [{r.ci_low_95:+.4f}, {r.ci_high_95:+.4f}]',
                         f'{r.wins}/{r.ties}/{r.losses}', fmt_p(r.p_signflip_two_sided)])
        L += [md_table(['encoder', 'q', 'stack vs stack_cl', 'stack', 'stack_cl', 'delta [95% CI]', 'W/T/L', 'p'], rows), '']
        for a, _ in CONTRASTS:
            s = st[(st.metric == metric) & (st.a == a)]
            n_pos = int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean > 0)).sum())
            n_neg = int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean < 0)).sum())
            L += [f'- {a} vs stack_cl, {metric}: better at p<0.05 in {n_pos} / {len(s)} cells, worse in {n_neg}; mean delta {s.delta_mean.mean():+.4f}']
        L += ['']
    L += ['## Diversity: mean over seeds per cell (test split)', '']
    for metric in ['pearson_scores', 'pearson_errors', 'kappa', 'disagreement', 'double_fault']:
        L += [f'### {metric}', '']
        pairs = ['qsvm_b1|svm_rbf', 'qsvm_b1|svm_linear', 'qsvm_b025|svm_rbf', 'qsvm_b025|svm_linear', 'svm_rbf|svm_rbf4', 'svm_linear|svm_rbf', 'svm_linear|logreg', 'svm_rbf|logreg', 'qsvm_b1|logreg', 'qsvm_b1|qsvm_b025']
        gm = div.groupby(['model', 'q', 'pair'])[metric].mean()
        rows = []
        for (m, q) in sorted(set(zip(div.model, div.q))):
            rows.append([m, str(q)] + [f'{gm.get((m, q, p), np.nan):.3f}' for p in pairs])
        L += [md_table(["encoder", "q"] + [p.replace("|", " vs ") for p in pairs], rows), '']
        dc = comp[(comp.kind == 'diversity') & (comp.metric == metric)]
        for x in ['qsvm_b1|svm_rbf', 'qsvm_b1|svm_linear', 'qsvm_b025|svm_rbf', 'qsvm_b025|svm_linear', 'svm_rbf4|svm_rbf', 'svm_rbf4|svm_linear']:
            s = dc[dc.a == x]
            L += [f'- {x} minus rbf|linear: mean delta over cells {s.delta_mean.mean():+.4f}; cells p<0.05 with delta>0: {int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean > 0)).sum())}, delta<0: {int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean < 0)).sum())} of {len(s)}']
        L += ['']
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('aggregate done', len(res), len(div), len(comp))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['compute', 'aggregate'])
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.mode == 'aggregate':
        aggregate(a.out, HERE)
    else:
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out)
