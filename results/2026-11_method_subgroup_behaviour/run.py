#!/usr/bin/env python
"""
run.py -- results/2026-11_method_subgroup_behaviour (N4, Table 14). Design in README.md (committed before any run).

  compute    python run.py compute --model medsiglip-v2 --q 4 --seeds 0-9 [--out parts]
  aggregate  python run.py aggregate
Aggregates only are written: per (encoder, q, seed, model, subgroup cell) metrics; cells with < 15 positives or
< 15 negatives carry survives = 0 and NaN metrics. No ids, no rows, no per-patient values are saved or printed.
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
from qml_exact import data, kernels, stats, svm  # noqa: E402

data.MODELS['medsiglip-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
ENCODERS = ['medsiglip-v2', 'rad-dino']
QS = [4, 8, 16]
MIN_CELL = 15

# seeded PCA from this worktree
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

MODELS = ['qsvm_b1', 'qsvm_b0.25', 'linear', 'rbf', 'rbf_cv', 'rbf_x4']
VARS = {  # variable -> (column, series -> group label array (object, None where missing))
    'sex': ('gender', lambda s: s.astype(str).map({'F': 'F', 'M': 'M'})),
    'age': ('age_at_study', lambda s: pd.Series(np.where(s.astype(float) >= 65.0, 'ge65', 'lt65'), index=s.index).where(s.notna())),
    'race': ('race', lambda s: pd.Series(np.where(s.astype(str).str.split(' - ').str[0].str.strip() != 'WHITE', 'nonwhite', 'white'), index=s.index).where(s.notna())),
    'view': ('ViewPosition', lambda s: s.astype(str).map({'AP': 'AP', 'PA': 'PA'})),
}
VAR_LIST = list(VARS)
METRICS = ['auc', 'f1', 'tpr', 'fpr', 'ece']


# ----------------------------------------------------------------------------- metrics
def ece_score(y, p, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def cell_metrics(y, dec, prob):
    from sklearn.metrics import f1_score, roc_auc_score
    pred = (dec > 0).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {'auc': float(roc_auc_score(y, dec)), 'f1': float(f1_score(y, pred, pos_label=1, zero_division=0)),
            'tpr': tp / max(tp + fn, 1), 'fpr': fp / max(fp + tn, 1), 'ece': ece_score(y, prob)}


def rows_for_model(common, name, dec_tr, ytr, dec_te, yte, groups):
    from sklearn.linear_model import LogisticRegression
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(dec_tr[:, None], ytr)  # training split only
    prob = platt.predict_proba(dec_te[:, None])[:, 1]
    out = []
    cells = [('all', 'all', np.ones(len(yte), bool))] + [(v, g, groups[v] == g) for v in VAR_LIST for g in sorted(set(groups[v][groups[v] != 'NA']))]
    for var, grp, m in cells:
        yy = yte[m]
        npos, nneg = int(yy.sum()), int((yy == 0).sum())
        ok = npos >= MIN_CELL and nneg >= MIN_CELL
        r = {**common, 'model': name, 'var': var, 'group': grp, 'n': int(m.sum()), 'n_pos': npos, 'n_neg': nneg, 'survives': int(ok)}
        r.update(cell_metrics(yy, dec_te[m], prob[m]) if ok else {k: np.nan for k in METRICS})
        out.append(r)
    return out


# ----------------------------------------------------------------------------- compute
def run_cell(model, q, seeds, out_dir, n_jobs):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC
    rows = []
    for seed in seeds:
        t0 = time.time()
        X, meta, fname = data.load_embeddings(model, seed)
        ok = meta['new_insurance_type'].notna().to_numpy()
        ystr = meta.loc[ok, 'new_insurance_type'].astype(str).to_numpy()
        assert sorted(set(ystr)) == ['Medicaid_Medicare', 'Private']
        X, meta = X[ok], meta[ok].reset_index(drop=True)
        y = (ystr == 'Private').astype(int)
        idx = np.arange(len(y))[:, None]
        itr, _, _, _, ite, _ = data.split_like_qsvm(idx, y, seed)  # same call as split_and_prepare -> aligned indices
        itr, ite = itr[:, 0], ite[:, 0]
        Ftr, Fte = data.prepare_features(q, X[itr], X[ite])
        ytr, yte = y[itr], y[ite]
        mt = meta.iloc[ite].reset_index(drop=True)
        groups = {}
        for v, (col, fn) in VARS.items():
            g = fn(mt[col])
            groups[v] = g.astype(object).where(g.notna(), 'NA').to_numpy().astype(str)
        del X
        common = {'encoder': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte)}

        def dec_pair(clf, A, B):
            return clf.decision_function(A), clf.decision_function(B)

        Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
        c = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Kq_tr, ytr)
        d_tr, d_te = dec_pair(c, Kq_tr, Kq_te)
        rows += rows_for_model(common, 'qsvm_b1', d_tr, ytr, d_te, yte, groups)
        del Kq_tr, Kq_te
        Kb_tr, Kb_te = kernels.quantum_kernels(Ftr, Fte, beta=0.25)
        c = SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(Kb_tr, ytr)
        d_tr, d_te = dec_pair(c, Kb_tr, Kb_te)
        rows += rows_for_model(common, 'qsvm_b0.25', d_tr, ytr, d_te, yte, groups)
        del Kb_tr, Kb_te
        gamma = kernels.gamma_scale(Ftr)
        feats = {
            'linear': SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed),
            'rbf': SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed),
            'rbf_x4': SVC(kernel='rbf', C=1.0, gamma=4.0 * gamma, class_weight='balanced', random_state=seed),
        }
        for name, clf in feats.items():
            clf.fit(Ftr, ytr)
            d_tr, d_te = dec_pair(clf, Ftr, Fte)
            rows += rows_for_model(common, name, d_tr, ytr, d_te, yte, groups)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID,
                          scoring='f1', cv=cv, n_jobs=n_jobs, refit=True).fit(Ftr, ytr)
        d_tr, d_te = dec_pair(gs.best_estimator_, Ftr, Fte)
        rows += rows_for_model(common, 'rbf_cv', d_tr, ytr, d_te, yte, groups)
        allr = {r['model']: r for r in rows if r['seed'] == seed and r['var'] == 'all'}
        print(f'{model} q={q} seed={seed} n_test={len(yte)} overall F1 ' +
              ' '.join(f"{k}={allr[k]['f1']:.3f}" for k in MODELS) + f' | {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f'{model}_q{q}.csv')
    df.to_csv(dest, index=False)
    print(f'wrote {dest} ({len(df)} rows)', flush=True)


# ----------------------------------------------------------------------------- aggregate
def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        out[i] = min(1.0, run)
    return out


def per_seed_stats(df):
    """One row per (encoder, q, seed, model, var): macro metrics and worst-group gaps over surviving cells.
    var in VAR_LIST (two groups, both must survive) or 'pooled' (all surviving cells of the four variables)."""
    d = df[(df['var'] != 'all') & (df.survives == 1)]
    recs = []
    for (enc, q, seed, mod), g in d.groupby(['encoder', 'q', 'seed', 'model']):
        for v in VAR_LIST + ['pooled']:
            gg = g if v == 'pooled' else g[g['var'] == v]
            if (v != 'pooled' and len(gg) < 2) or (v == 'pooled' and len(gg) < 2):
                continue
            r = {'encoder': enc, 'q': q, 'seed': seed, 'model': mod, 'var': v, 'n_cells': len(gg)}
            for m in METRICS:
                r[f'{m}_macro'] = gg[m].mean()
                r[f'{m}_gap'] = gg[m].max() - gg[m].min()
            recs.append(r)
    return pd.DataFrame(recs)


COMPS = [('qsvm_b1', 'rbf'), ('qsvm_b1', 'linear'), ('qsvm_b0.25', 'rbf'), ('qsvm_b0.25', 'linear'),
         ('qsvm_b1', 'rbf_cv'), ('rbf_x4', 'rbf')]


def compare(ps):
    recs = []
    for (enc, q), g in ps.groupby(['encoder', 'q']):
        for a, b in COMPS:
            for v in VAR_LIST + ['pooled']:
                A = g[(g.model == a) & (g['var'] == v)].set_index('seed')
                B = g[(g.model == b) & (g['var'] == v)].set_index('seed')
                seeds = sorted(set(A.index) & set(B.index))
                if len(seeds) < 3:
                    continue
                for m in [f'{k}_{t}' for k in METRICS for t in ('macro', 'gap')]:
                    xa, xb = A.loc[seeds, m].to_numpy(), B.loc[seeds, m].to_numpy()
                    p_a_gt_b, p2 = stats.signflip_p(xa, xb)
                    p_a_lt_b, _ = stats.signflip_p(xb, xa)
                    recs.append({'encoder': enc, 'q': q, 'a': a, 'b': b, 'var': v, 'metric': m, 'n_seeds': len(seeds),
                                 'a_mean': xa.mean(), 'b_mean': xb.mean(), 'delta_mean': (xa - xb).mean(),
                                 'p_two_sided': p2, 'p_a_less': p_a_lt_b, 'p_a_greater': p_a_gt_b})
    c = pd.DataFrame(recs)
    for col in ['p_two_sided', 'p_a_less', 'p_a_greater']:
        c[f'{col}_holm'] = np.nan
    for _, idx in c[c['var'].isin(VAR_LIST)].groupby(['encoder', 'q', 'a', 'b', 'metric']).groups.items():
        for col in ['p_two_sided', 'p_a_less', 'p_a_greater']:
            c.loc[idx, f'{col}_holm'] = holm(c.loc[idx, col].to_numpy())
    return c


def md(cols, rows):
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def fp(p):
    return 'nan' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')


def aggregate(parts_dir, out_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, '*_q*.csv')))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)
    ps = per_seed_stats(df)
    comp = compare(ps)
    comp.to_csv(os.path.join(out_dir, 'subgroup_comparison.csv'), index=False)
    L = ['# 2026-11_method_subgroup_behaviour: summary (N4, Table 14)', '',
         f'{len(df)} rows, {df.groupby(["encoder", "q"]).ngroups} (encoder, q) cells, seeds {sorted(int(s) for s in df.seed.unique())}. '
         'Aggregates only. Mean over seeds and surviving subgroup cells (>= 15 pos and >= 15 neg).', '']
    L += ['**Note (applied rule, not a deviation):** the age >= 65 group has < 15 Private (positive) test rows in almost every seed '
          '(Medicare patients are mostly Medicaid_Medicare), so the age variable has no valid comparison (fewer than 3 seeds with both groups). '
          'It is excluded from every paired test; Holm is therefore over the 3 variables that remain (sex, race, view), and the 3 age cells of the '
          'pre-registered 12 cannot meet the question. Calibration of Platt scaling uses in-sample training decision values.', '']
    surv = df[(df.model == 'rbf') & (df.q == df.q.min()) & (df['var'] != 'all')].groupby(['encoder', 'var', 'group']).survives.sum().reset_index()
    L += ['## Surviving seeds per cell (of 10)', '', md(['encoder', 'variable', 'group', 'seeds surviving'], surv.values.tolist()), '']
    # descriptive
    L += ['## Mean subgroup metrics per encoder, q, model (mean over surviving cells of sex, age, race, view; all-test F1 and AUC for reference)', '']
    d = df[(df['var'] != 'all') & (df.survives == 1)]
    allt = df[df['var'] == 'all'].groupby(['encoder', 'q', 'model'])[['f1', 'auc']].mean()
    rows = []
    for (enc, q, mod), g in d.groupby(['encoder', 'q', 'model']):
        rows.append([enc, q, mod] + [f'{g[m].mean():.3f}' for m in METRICS] + [f'{allt.loc[(enc, q, mod), "f1"]:.3f}', f'{allt.loc[(enc, q, mod), "auc"]:.3f}'])
    rows.sort(key=lambda r: (r[0], r[1], MODELS.index(r[2])))
    L += [md(['encoder', 'q', 'model', 'AUC', 'F1', 'TPR', 'FPR', 'ECE', 'overall F1', 'overall AUC'], rows), '']
    L += ['## Mean worst-group gaps (AUC / F1 / TPR / FPR / ECE) per encoder, q, model, variable', '']
    rows = []
    for (enc, q, mod, v), g in ps.groupby(['encoder', 'q', 'model', 'var']):
        rows.append([enc, q, mod, v, g.seed.nunique()] + [f'{g[f"{m}_gap"].mean():.3f}' for m in METRICS])
    rows.sort(key=lambda r: (r[0], r[1], r[3], MODELS.index(r[2])))
    L += [md(['encoder', 'q', 'model', 'variable', 'seeds', 'AUC gap', 'F1 gap', 'TPR gap', 'FPR gap', 'ECE gap'], rows), '']
    # paired
    def table(metric, pcol, hcol, title, pairs):
        out = [f'## {title}', '']
        rows = []
        c = comp[(comp.metric == metric) & comp.apply(lambda r: (r.a, r.b) in pairs, axis=1)].sort_values(['encoder', 'q', 'a', 'b', 'var'])
        for r in c.itertuples():
            rows.append([r.encoder, r.q, f'{r.a} - {r.b}', r.var, r.n_seeds, f'{r.a_mean:.4f}', f'{r.b_mean:.4f}', f'{r.delta_mean:+.4f}',
                         fp(getattr(r, pcol)), fp(getattr(r, hcol)) if r.var != 'pooled' else 'n/a'])
        return out + [md(['encoder', 'q', 'comparison', 'variable', 'seeds', 'a', 'b', 'a - b', 'p', 'p Holm'], rows), '']
    main = [('qsvm_b1', 'rbf'), ('qsvm_b1', 'linear')]
    L += table('auc_gap', 'p_a_less', 'p_a_less_holm', 'Pre-registered: AUC worst-group gap, QSVM(b1) minus classical (p one-sided: QSVM gap smaller; Holm over 4 variables)', main)
    L += table('auc_macro', 'p_two_sided', 'p_two_sided_holm', 'Macro AUC (mean of the two groups), QSVM(b1) minus classical (two-sided; Holm over 4 variables)', main)
    L += table('ece_gap', 'p_two_sided', 'p_two_sided_holm', 'ECE gap, QSVM(b1) minus classical (secondary, two-sided)', main)
    L += table('f1_gap', 'p_two_sided', 'p_two_sided_holm', 'F1 gap, QSVM(b1) minus classical (secondary, two-sided)', main)
    ctl = [('rbf_x4', 'rbf')]
    L += table('auc_gap', 'p_two_sided', 'p_two_sided_holm', 'Control: rbf_x4 minus rbf, AUC gap (two-sided)', ctl)
    L += table('auc_macro', 'p_two_sided', 'p_two_sided_holm', 'Control: rbf_x4 minus rbf, macro AUC (two-sided)', ctl)
    L += table('ece_gap', 'p_two_sided', 'p_two_sided_holm', 'Control: rbf_x4 minus rbf, ECE gap (two-sided)', ctl)
    L += table('auc_gap', 'p_a_less', 'p_a_less_holm', 'Descriptive: other QSVM comparisons, AUC gap (QSVM b0.25 vs rbf/linear, QSVM b1 vs rbf_cv)',
               [('qsvm_b0.25', 'rbf'), ('qsvm_b0.25', 'linear'), ('qsvm_b1', 'rbf_cv')])
    # pre-registered decision
    L += ['## Pre-registered decision', '',
          'A (q, variable) cell meets the question iff Holm p (one-sided, QSVM b1 AUC gap < classical) < 0.05 against BOTH linear and RBF in BOTH encoders.', '']
    rows, nmeet = [], 0
    for q in QS:
        for v in VAR_LIST:
            flags, det = [], []
            for enc in ENCODERS:
                for b in ['rbf', 'linear']:
                    r = comp[(comp.encoder == enc) & (comp.q == q) & (comp.a == 'qsvm_b1') & (comp.b == b) & (comp['var'] == v) & (comp.metric == 'auc_gap')]
                    if r.empty:
                        flags.append(False); det.append('n/a'); continue
                    r = r.iloc[0]
                    flags.append(bool(r.p_a_less_holm < 0.05 and r.delta_mean < 0))
                    det.append(f'{r.delta_mean:+.3f} (p {fp(r.p_a_less_holm)})')
            meet = all(flags)
            nmeet += meet
            rows.append([q, v, *det, 'YES' if meet else 'no'])
    L += [md(['q', 'variable'] + [f'{e} vs {b}' for e in ENCODERS for b in ['rbf', 'linear']] + ['meets'], rows), '',
          f'**Cells meeting the pre-registered question: {nmeet} of {len(QS) * len(VAR_LIST)}.**', '']
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print(f'all_results.csv {len(df)} rows; subgroup_comparison.csv {len(comp)} rows; summary.md written; cells meeting: {nmeet}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['compute', 'aggregate'])
    ap.add_argument('--model', choices=ENCODERS)
    ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.mode == 'aggregate':
        aggregate(a.out, HERE)
    else:
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out, a.n_jobs)
