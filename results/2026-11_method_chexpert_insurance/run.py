#!/usr/bin/env python
"""
run.py -- results/2026-11_method_chexpert_insurance (R4): the corrected quantum-vs-classical comparison of
results/2026-11_rerun_v2 on a second chest X-ray dataset (CheXpert ExcludeSD test part, 615 images), insurance label.
Design and pre-registered questions: README.md.  Embeddings are read from ORCD (never copied here); only aggregates are written.

  compute    python run.py compute --model medsiglip --q 4 [--seeds 0-9] [--out parts]
  aggregate  python run.py aggregate

Splits: 10 seeds, 80/10/10, GROUPED BY PATIENT and stratified on the (patient-constant) label: patients are split with two
train_test_split calls (0.2, then 0.5; random_state = seed), rows follow their patient; the validation part is discarded as in the
MIMIC pipeline.  Features: qml_exact.data.prepare_features (StandardScaler train, seeded PCA-q train, MinMax[-1, 1] train+test).
Classifiers as in rerun_v2 minus the stored-pipeline variants.  Positive class = 1 = Private Insurance.
"""
import argparse, glob, importlib.util, json, os, sys, time, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, stats, svm, geometry  # noqa: E402

# seeded PCA from THIS worktree's qve/process.py (the reference clone may be on another branch)
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

EMB = os.path.expanduser('~/orcd/pool/005/sebasmos/r4_chexpert/embeddings')
MODELS = ['medsiglip', 'rad-dino', 'xraysiglip', 'vit-b32-timm']
QS = [4, 8, 11, 16]
BAND_A = {'qsvm': ['qsvm_unbal'], 'base': ['svm_linear_unbal', 'svm_rbf_unbal']}
BAND_B = {'qsvm': ['qsvm_bal', 'qsvm_bal_b0.25'], 'base': ['svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv', 'logreg_bal']}
ORDER = ['qsvm_unbal', 'svm_linear_unbal', 'svm_rbf_unbal', 'qsvm_bal', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv', 'logreg_bal']
BAND = {c: ('A' if c in BAND_A['qsvm'] + BAND_A['base'] else 'B') for c in ORDER}
LAM_REL = 1e-2


def load(model):
    m = np.load(f'{EMB}/meta.npz')
    return np.load(f'{EMB}/{model}.npz')['E'].astype(np.float32), m['y'].astype(int), m['patient'].astype(int)


def grouped_split(y, pid, seed):
    """80/10/10 by patient, stratified on the patient label.  Returns train and test row indices."""
    from sklearn.model_selection import train_test_split
    pats = np.unique(pid)
    plab = np.array([y[pid == p][0] for p in pats])
    assert all(len(set(y[pid == p])) == 1 for p in pats), 'label not constant within patient'
    p_tr, p_tmp, l_tr, l_tmp = train_test_split(pats, plab, test_size=0.2, stratify=plab, random_state=seed)
    p_va, p_te = train_test_split(p_tmp, test_size=0.5, stratify=l_tmp, random_state=seed)
    tr, te = np.where(np.isin(pid, p_tr))[0], np.where(np.isin(pid, p_te))[0]
    assert not set(pid[tr]) & set(pid[te]), 'patient in train and test'
    return tr, te


def row_metrics(clf, Xtr, ytr, Xte, yte):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    pred, dec, pred_tr = clf.predict(Xte), clf.decision_function(Xte), clf.predict(Xtr)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_f1_neg': float(f1_score(yte, pred, pos_label=0, zero_division=0)),
            'test_precision': float(precision_score(yte, pred, pos_label=1, zero_division=0)),
            'test_recall': float(recall_score(yte, pred, pos_label=1, zero_division=0)),
            'test_accuracy': float(accuracy_score(yte, pred)), 'test_auc': float(roc_auc_score(yte, dec)),
            'n_pred_pos': int(pred.sum()), 'collapse': int(pred.sum() == 0 or f1 == 0.0),
            'n_sv': int(clf.n_support_.sum()) if hasattr(clf, 'n_support_') else -1,
            'train_f1': float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0))}


def fit_row(name, clf, Xtr, ytr, Xte, yte, hp=''):
    t0 = time.time(); clf.fit(Xtr, ytr)
    r = row_metrics(clf, Xtr, ytr, Xte, yte); r.update({'classifier': name, 'fit_sec': round(time.time() - t0, 3), 'hyperparams': hp})
    return r


def run_cell(model, q, seeds, out_dir, n_jobs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC
    X, y, pid = load(model)
    rows, grows = [], []
    for seed in seeds:
        t0 = time.time()
        tr, te = grouped_split(y, pid, seed)
        Ftr, Fte = data.prepare_features(q, X[tr], X[te]); ytr, yte = y[tr], y[te]
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()),
                  'test_pos': int(yte.sum()), 'n_test_patients': int(len(set(pid[te]))), 'emb_dim': X.shape[1]}
        Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)
        rows.append({**common, **fit_row('qsvm_unbal', SVC(kernel='precomputed', C=1.0), Kq_tr, ytr, Kq_te, yte, 'C=1;beta=1;raw')})
        rows.append({**common, **fit_row('qsvm_bal', SVC(kernel='precomputed', C=1.0, class_weight='balanced'), Kq_tr, ytr, Kq_te, yte, 'C=1;beta=1;raw;balanced')})
        # geometry on the beta = 1 train Gram (unit diagonal), seed-wise
        gamma = kernels.gamma_scale(Ftr)
        Kr_tr = kernels.rbf_kernels(Ftr, Fte, gamma)[0]; Kl_tr = Ftr @ Ftr.T
        eig = {k: geometry.eigh_trace_normalised(K) for k, K in [('quantum', Kq_tr), ('rbf_scale', Kr_tr), ('linear', Kl_tr)]}
        N = len(ytr); y_pm = (2 * ytr - 1).astype(float)
        g = geometry.geometry_block(eig, y_pm, LAM_REL * N)
        conc = geometry.concentration(Kq_tr)
        grows.append({**{k: common[k] for k in ('model', 'q', 'seed')}, **g, 's_q_over_s_rbf': g['s_q'] / g['s_rbf'],
                      'eff_rank_q': conc['eff_rank'], 'eff_rank_rbf': geometry.eff_rank(Kr_tr), 'eff_rank_lin': geometry.eff_rank(Kl_tr),
                      'q_offdiag_mean': conc['offdiag_mean'], 'q_offdiag_sd': conc['offdiag_sd'],
                      'q_frac_lt_0p01': conc['offdiag_frac_lt_1e-2'], 'gamma_scale': gamma})
        del Kq_tr, Kq_te, Kr_tr, Kl_tr, eig
        Kb_tr, Kb_te = kernels.quantum_kernels(Ftr, Fte, beta=0.25)
        rows.append({**common, **fit_row('qsvm_bal_b0.25', SVC(kernel='precomputed', C=1.0, class_weight='balanced'), Kb_tr, ytr, Kb_te, yte, 'C=1;beta=0.25;raw;balanced')})
        del Kb_tr, Kb_te
        rows.append({**common, **fit_row('svm_linear_unbal', SVC(kernel='linear', C=1.0, random_state=seed), Ftr, ytr, Fte, yte, 'C=1')})
        rows.append({**common, **fit_row('svm_linear_bal', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=seed), Ftr, ytr, Fte, yte, 'C=1;balanced')})
        rows.append({**common, **fit_row('svm_rbf_unbal', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=seed), Ftr, ytr, Fte, yte, f'C=1;gamma=scale({gamma:.4g})')})
        rows.append({**common, **fit_row('svm_rbf_bal', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed), Ftr, ytr, Fte, yte, f'C=1;gamma=scale({gamma:.4g});balanced')})
        t1 = time.time()
        gs = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', random_state=seed), svm.RBF_GRID, scoring='f1',
                          cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed), n_jobs=n_jobs, refit=True).fit(Ftr, ytr)
        r = row_metrics(gs.best_estimator_, Ftr, ytr, Fte, yte)
        r.update({'classifier': 'svm_rbf_cv', 'fit_sec': round(time.time() - t1, 3),
                  'hyperparams': f"C={gs.best_params_['C']};gamma={gs.best_params_['gamma']};cv_f1={gs.best_score_:.4f};balanced"})
        rows.append({**common, **r})
        rows.append({**common, **fit_row('logreg_bal', LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000), Ftr, ytr, Fte, yte, 'C=1;balanced')})
        got = {r['classifier']: r for r in rows if r['seed'] == seed}
        print(f'{model} q={q} seed={seed} ntr={len(ytr)} nte={len(yte)} te_pos={int(yte.sum())} | ' +
              ' '.join(f"{k}={got[k]['test_f1']:.3f}" for k in ORDER if k in got) + f' | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{out_dir}/{model}_q{q}.csv', index=False)
    pd.DataFrame(grows).to_csv(f'{out_dir}/geom_{model}_q{q}.csv', index=False)
    print(f'wrote {model}_q{q}', flush=True)


# ----------------------------------------------------------------------------- aggregate
def paired_rows(df, metric):
    comp = []
    for (model, q), g in df.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='classifier', values=metric)
        for band in (BAND_A, BAND_B):
            for a in band['qsvm']:
                for b in band['base']:
                    comp.append(dict(model=model, q=q, metric=metric, band=BAND[a], qsvm=a, baseline=b, n_seeds=len(piv),
                                     qsvm_mean=piv[a].mean(), qsvm_sd=piv[a].std(ddof=1), base_mean=piv[b].mean(), base_sd=piv[b].std(ddof=1),
                                     **stats.paired_summary(piv[a].to_numpy(), piv[b].to_numpy())))
    # pooled over the cells of all encoders and q (per-seed mean over cells); cells are strongly dependent
    pv = df.pivot_table(index=['model', 'q', 'seed'], columns='classifier', values=metric)
    pooled = pv.groupby('seed').mean()
    for band in (BAND_A, BAND_B):
        for a in band['qsvm']:
            for b in band['base']:
                comp.append(dict(model='ALL', q=0, metric=metric, band=BAND[a], qsvm=a, baseline=b, n_seeds=len(pooled),
                                 qsvm_mean=pooled[a].mean(), qsvm_sd=pooled[a].std(ddof=1), base_mean=pooled[b].mean(), base_sd=pooled[b].std(ddof=1),
                                 **stats.paired_summary(pooled[a].to_numpy(), pooled[b].to_numpy())))
    return comp


def md(cols, rows):
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def aggregate(parts, out):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{parts}/*_q*.csv')) if not os.path.basename(f).startswith('geom_')], ignore_index=True)
    df['classifier'] = pd.Categorical(df['classifier'], ORDER, ordered=True)
    df = df.sort_values(['model', 'q', 'seed', 'classifier']).reset_index(drop=True); df['classifier'] = df['classifier'].astype(str)
    df.to_csv(f'{out}/all_results.csv', index=False)
    geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{parts}/geom_*.csv'))], ignore_index=True)
    gm = geo.drop(columns=['seed']).groupby(['model', 'q']).agg(['mean', 'std']); gm.columns = ['_'.join(c) for c in gm.columns]
    gm = gm.reset_index(); gm.to_csv(f'{out}/geometry.csv', index=False)
    comp = pd.DataFrame(paired_rows(df, 'test_f1') + paired_rows(df, 'test_auc'))
    comp['wins_plus_ties_split'] = comp.wins.astype(str) + '/' + comp.ties.astype(str) + '/' + comp.losses.astype(str)
    comp.to_csv(f'{out}/comparison.csv', index=False)
    cell = df.groupby(['model', 'q', 'classifier']).agg(f1=('test_f1', 'mean'), f1_sd=('test_f1', lambda s: s.std(ddof=1)), f1neg=('test_f1_neg', 'mean'),
                                                        prec=('test_precision', 'mean'), rec=('test_recall', 'mean'), acc=('test_accuracy', 'mean'),
                                                        auc=('test_auc', 'mean'), collapse=('collapse', 'mean'), train_f1=('train_f1', 'mean')).reset_index()
    cell.to_csv(f'{out}/cell_means.csv', index=False)
    summary(df, cell, comp, gm, out)
    print('aggregate done', len(df), 'rows', df.groupby(['model', 'q']).ngroups, 'cells')


def summary(df, cell, comp, gm, out):
    models = [m for m in MODELS if m in set(df.model)]
    L = ['# 2026-11_method_chexpert_insurance: summary', '',
         f'{len(df)} rows, {df.groupby(["model", "q"]).ngroups} (encoder, q) cells, 10 patient-grouped splits (seeds 0-9). Positive class = Private Insurance. Aggregates only.', '']
    s = df.drop_duplicates(['seed']).sort_values('seed')
    L += ['## Splits', '', md(['seed', 'n_train', 'n_test', 'train_pos', 'test_pos', 'test patients'],
                              [[r.seed, r.n_train, r.n_test, r.train_pos, r.test_pos, r.n_test_patients] for r in s.itertuples()]), '']
    nt = s.n_test; L += [f'Test rows per split: min {nt.min()}, median {nt.median():.0f}, max {nt.max()}; test positives min {s.test_pos.min()}, max {s.test_pos.max()}.', '']
    pe = []
    for m in models:
        p = os.path.join(EMB, f'{m}_provenance.json')
        if os.path.exists(p):
            j = json.load(open(p)); pe.append([m, j['checkpoint'], j['revision'][:8], j['dim'], f"{j['norm_mean']:.3f}", f"{j['norm_sd']:.3f}", j.get('job', '')])
    L += ['## Embeddings', '', md(['encoder', 'checkpoint', 'revision', 'dim', 'norm mean', 'norm sd', 'job'], pe), '']
    present = [c for c in ORDER if c in set(df.classifier)]
    L += ['## Mean test F1 (positive = Private) per classifier, per encoder, averaged over q and the 10 splits', '']
    pm = cell.pivot_table(index='classifier', columns='model', values='f1').reindex(present)[models]; pm['ALL'] = cell.groupby('classifier').f1.mean().reindex(present)
    L += [md(['classifier', 'band'] + models + ['ALL'], [[c, BAND[c]] + [f'{pm.loc[c, m]:.3f}' for m in models + ['ALL']] for c in present]), '']
    for nm, col in [('F1 of the other class', 'f1neg'), ('AUC', 'auc'), ('recall', 'rec'), ('accuracy', 'acc'), ('training F1', 'train_f1'), ('collapse fraction', 'collapse')]:
        a = cell.groupby('classifier')[col].mean().reindex(present)
        L += [f'Mean {nm} over all cells: ' + '; '.join(f'{c} {a[c]:.3f}' for c in present), '']
    for m in models:
        L += [f'### {m}: mean test F1 per q (sd in cell_means.csv)', '']
        cm = cell[cell.model == m].pivot(index='q', columns='classifier', values='f1')[present]
        L += [md(['q'] + present, [[q] + [f'{cm.loc[q, c]:.3f}' for c in present] for q in cm.index]), '']
    cf = comp[(comp.metric == 'test_f1') & (comp.model != 'ALL')]
    L += ['## QSVM versus classical, F1, paired over the 10 splits (cell = encoder x q)', '']
    rows = []
    for band, spec in (('A', BAND_A), ('B', BAND_B)):
        for a in spec['qsvm']:
            for b in spec['base']:
                c = cf[(cf.qsvm == a) & (cf.baseline == b)]
                rows.append([band, a, b, len(c), f'{c.qsvm_mean.mean():.3f}', f'{c.base_mean.mean():.3f}', f'{c.delta_mean.mean():+.4f}',
                             int((c.delta_mean > 0).sum()), int((c.delta_mean == 0).sum()), int((c.delta_mean < 0).sum()),
                             int(((c.p_signflip_two_sided < 0.05) & (c.delta_mean > 0)).sum()), int(((c.p_signflip_two_sided < 0.05) & (c.delta_mean < 0)).sum()),
                             int(c.wins.sum()), int(c.ties.sum()), int(c.losses.sum())])
    L += [md(['band', 'QSVM', 'baseline', 'cells', 'QSVM F1', 'base F1', 'mean delta', 'cells QSVM ahead', 'cells equal', 'cells QSVM behind',
              'ahead at p<0.05', 'behind at p<0.05', 'split W', 'T', 'L'], rows), '']
    po = comp[(comp.metric == 'test_f1') & (comp.model == 'ALL')]
    L += ['### Pooled over all cells (per-split mean over the cells; cells are strongly dependent, so this p is optimistic)', '',
          md(['band', 'QSVM', 'baseline', 'QSVM F1', 'base F1', 'delta [95% CI]', 'W/T/L splits', 'p two-sided sign-flip'],
             [[r.band, r.qsvm, r.baseline, f'{r.qsvm_mean:.3f}', f'{r.base_mean:.3f}', f'{r.delta_mean:+.4f} [{r.ci_low_95:+.4f}, {r.ci_high_95:+.4f}]', r.wins_plus_ties_split, f'{r.p_signflip_two_sided:.3f}'] for r in po.itertuples()]), '']
    ca = comp[(comp.metric == 'test_auc') & (comp.model != 'ALL')]
    L += ['### Same comparison with AUC (decision_function)', '', md(['band', 'QSVM', 'baseline', 'mean delta AUC', 'cells ahead', 'cells behind', 'ahead p<0.05', 'behind p<0.05'],
          [[r.band.iloc[0], a, b, f'{r.delta_mean.mean():+.4f}', int((r.delta_mean > 0).sum()), int((r.delta_mean < 0).sum()),
            int(((r.p_signflip_two_sided < 0.05) & (r.delta_mean > 0)).sum()), int(((r.p_signflip_two_sided < 0.05) & (r.delta_mean < 0)).sum())]
           for (a, b), r in ((k, ca[(ca.qsvm == k[0]) & (ca.baseline == k[1])]) for k in [(a, b) for sp in (BAND_A, BAND_B) for a in sp['qsvm'] for b in sp['base']])]), '']
    L += ['## Per-cell: qsvm_unbal vs svm_linear_unbal and qsvm_bal vs svm_linear_bal (F1)', '']
    rows = []
    for m in models:
        for q in QS:
            r = []
            for a, b in (('qsvm_unbal', 'svm_linear_unbal'), ('qsvm_unbal', 'svm_rbf_unbal'), ('qsvm_bal', 'svm_linear_bal'), ('qsvm_bal', 'svm_rbf_cv')):
                x = cf[(cf.model == m) & (cf.q == q) & (cf.qsvm == a) & (cf.baseline == b)]
                if len(x):
                    x = x.iloc[0]; r.append(f'{x.delta_mean:+.3f} [{x.ci_low_95:+.3f},{x.ci_high_95:+.3f}] {x.wins_plus_ties_split} p={x.p_signflip_two_sided:.3f}')
                else:
                    r.append('')
            rows.append([m, q] + r)
    L += [md(['encoder', 'q', 'A: Q-lin', 'A: Q-rbf', 'B: Qbal-linbal', 'B: Qbal-rbfcv'], rows), '']
    # power
    mde = []
    for band, spec in (('A', BAND_A), ('B', BAND_B)):
        for a in spec['qsvm']:
            for b in spec['base']:
                c = cf[(cf.qsvm == a) & (cf.baseline == b)]
                mde.append([band, a, b, f'{c.delta_std.median():.3f}', f'{3.15 * c.delta_std.median() / np.sqrt(10):.3f}', f'{3.15 * c.delta_std.max() / np.sqrt(10):.3f}'])
    allm = [3.15 * x / np.sqrt(10) for x in cf.delta_std]
    L += ['## Power: minimum detectable paired F1 difference', '',
          'MDE = 3.15 * sd(paired per-split difference) / sqrt(10) (two-sided alpha 0.05, 80% power, t with 9 df), treating the 10 splits as independent: a LOWER bound, the splits share images. '
          f'Median over all comparison cells {np.median(allm):.3f}, range {min(allm):.3f} to {max(allm):.3f}. Test sets: median {nt.median():.0f} images, test positives {s.test_pos.min()} to {s.test_pos.max()}.', '',
          md(['band', 'QSVM', 'baseline', 'median sd of paired diff', 'MDE (median cell)', 'MDE (worst cell)'], mde), '']
    L += ['## Geometry (train Gram of the beta = 1 BSP kernel, lambda = 0.01 N, mean over the 10 splits)', '',
          md(['encoder', 'q', 'g(RBF->Q)', 'g(Q->RBF)', 's_Q', 's_RBF', 's_Q/s_RBF', 'eff rank Q', 'eff rank RBF', 'eff rank lin', 'Q offdiag mean', 'Q offdiag sd', 'Q frac<0.01'],
             [[r.model, r.q, f'{r.g_rbf_to_q_mean:.2f}', f'{r.g_q_to_rbf_mean:.2f}', f'{r.s_q_mean:.2f}', f'{r.s_rbf_mean:.2f}', f'{r.s_q_over_s_rbf_mean:.2f}',
               f'{r.eff_rank_q_mean:.1f}', f'{r.eff_rank_rbf_mean:.1f}', f'{r.eff_rank_lin_mean:.1f}', f'{r.q_offdiag_mean_mean:.3f}', f'{r.q_offdiag_sd_mean:.3f}', f'{r.q_frac_lt_0p01_mean:.3f}'] for r in gm.itertuples()]), '']
    with open(f'{out}/summary.md', 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['compute', 'aggregate'])
    ap.add_argument('--model', choices=MODELS); ap.add_argument('--q', type=int, choices=QS)
    ap.add_argument('--seeds', default='0-9'); ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args(); warnings.filterwarnings('ignore')
    if a.mode == 'aggregate':
        aggregate(a.out, HERE)
    else:
        run_cell(a.model, a.q, data.parse_seeds(a.seeds), a.out, a.n_jobs)
