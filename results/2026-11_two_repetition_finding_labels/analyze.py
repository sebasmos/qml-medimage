#!/usr/bin/env python
"""analyze.py: statistics of the finding-label run (RUNBOOK sections 4 to 9). Aggregates only are written and
printed. Per-row predictions are read from the private store on the cluster and written nowhere else.

  python analyze.py replay     the statistics of this file on the STORED insurance units, compared with the tracked
                               tables of results/2026-11_bands_two_repetition (replay_check.csv); no new result
  python analyze.py disc       seeds 0 to 9: all tables (no prefix)
  python analyze.py freeze     checksums of the tables of seeds 0 to 9 -> freeze.json (commit and push before the rest)
  python analyze.py holdout    seeds 10 to 19, same tables (prefix holdout_); needs freeze.json
  python analyze.py pooled20   the 20 seeds pooled, secondary (prefix pooled20_); needs freeze.json
  python analyze.py compare    both seed sets against the decision rule (replication.csv, answer.csv); needs freeze.json

Files of seeds 10 to 19 are opened by the modes holdout and pooled20 only. The small statistics (exact sign-flip p,
Holm, t-test p, Nadeau-Bengio bound, table printer) and the weighted AUC are imported from
results/2026-11_bands_two_repetition/analyze.py (which imports them from results/2026-11_bands_holm/analyze.py). The
patient-cluster bootstrap follows the class Boot of that file (same draws: RandomState(0), one multinomial draw of
patient weights for all labels, encoders, cells and seeds of the seed set, seeds resampled inside each draw); the
change is that a model is found by (label, encoder, q) in the stores of this run.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_D1_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d1')
WORK, STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')
OUT = os.environ.get('QFL_D1_OUT', HERE)
PARTIAL = os.environ.get('QFL_D1_PARTIAL', '')     # test of the code only: 'labels;encoders;qs;seeds A;seeds B' (| between labels)

LABELS = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
ENCODERS = ['medsiglip-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
STORED_NAME = {'medsiglip-v2': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
METRICS = ['f1', 'auc']
MINE = ['r1_C1', 'r2_C1', 'r2_tuned', 'r2_tuned_base', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
SEEDS = {'disc': list(range(10)), 'holdout': list(range(10, 20)), 'pooled20': list(range(20))}
SET_KEY = {'disc': 's0_9', 'holdout': 's10_19'}
if PARTIAL:
    _l, _e, _q, _a, _b = PARTIAL.split(';')
    LABELS, ENCODERS, QS = _l.split('|'), _e.split(','), [int(x) for x in _q.split(',')]
    _a, _b = [int(x) for x in _a.split(',')], [int(x) for x in _b.split(',')]
    SEEDS = {'disc': _a, 'holdout': _b, 'pooled20': sorted(set(_a + _b))}
PREFIX = {'disc': '', 'holdout': 'holdout_', 'pooled20': 'pooled20_'}
# contrast, first model, second model (difference = first minus second), role
CONTRASTS = [('T-rbf', 'r2_tuned', 'svm_rbf_cv', 'primary'), ('T-best', 'r2_tuned', 'best:pool', 'primary'),
             ('C1-rbf', 'r2_C1', 'svm_rbf_cv', 'secondary'), ('C1-best', 'r2_C1', 'best:pool', 'secondary'),
             ('T-lin', 'r2_tuned', 'svm_linear_bal', 'secondary'), ('T-rbf1', 'r2_tuned', 'svm_rbf_bal', 'secondary'),
             ('T-best-pca', 'r2_tuned', 'best:pca', 'secondary'), ('T-best-full', 'r2_tuned', 'best:full', 'secondary'),
             ('R-C1', 'r2_C1', 'r1_C1', 'secondary'),
             ('Tb-rbf', 'r2_tuned_base', 'svm_rbf_cv', 'sensitivity'), ('Tb-best', 'r2_tuned_base', 'best:pool', 'sensitivity'),
             ('O-rbf', 'r1_C1', 'svm_rbf_cv', 'reference'), ('O-best', 'r1_C1', 'best:pool', 'reference')]
ROLE = {c: r for c, _, _, r in CONTRASTS}
PRIMARY = [c for c, _, _, r in CONTRASTS if r == 'primary']
COMPARATOR = {'T-rbf': 'tuned RBF SVM, same PCA features', 'T-best': 'best classical model (ten tuned candidates)'}
# family of the stored insurance run that each contrast corresponds to (used by the replay)
STORED_FAMILY = {'T-rbf': 'B6', 'T-best': 'Ct-pooled', 'C1-rbf': 'B3', 'C1-best': 'C1-pooled', 'T-lin': 'B4', 'T-rbf1': 'B5', 'T-best-pca': 'Ct-pca',
                 'T-best-full': 'Ct-full', 'R-C1': 'R-C1', 'Tb-rbf': 'S-B6-base', 'Tb-best': 'S-Ct-pooled-base', 'O-rbf': 'O-B3', 'O-best': 'O-C1-pooled'}
R_BOOT, ALPHA, LEVEL = 2000, 0.05, 0.01
C_GRID = [0.01, 0.1, 1, 10, 100]
BETA = {'r2_tuned': [0.0625, 2.0], 'r2_tuned_base': [0.25, 2.0]}
GAMMA_EDGE = [0.01, 1.0]
FREEZE_FILES = ['all_results.csv', 'cells.csv', 'label_encoder_level.csv', 'label_level.csv', 'overall_level.csv', 'q_level.csv', 'counts.csv',
                'edge_shares.csv', 'tuning_summary.csv', 'fold_check.csv', 'repro_check.csv']


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A2 = load_script('qr2_analyze', '2026-11_bands_two_repetition/analyze.py')
signflip_two, holm, t_p, nadeau_bengio, md, weighted_auc = A2.signflip_two, A2.holm, A2.t_p, A2.nadeau_bengio, A2.md, A2.weighted_auc


def out(name):
    return os.path.join(OUT, name)


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def layout(label):
    """Folders of the per-unit rows and of the per-row stores of one label."""
    if label == 'insurance_stored':                 # replay only: the stored units of the insurance run and of its classical candidates
        b, p = '/orcd/pool/005/sebasmos', '/orcd/pool/005/sebasmos/data_private'
        return dict(units=f'{b}/qr2_bands/units', grid=f'{b}/qr2_bands/grid', npz=f'{p}/bands_r2', pca_units=f'{b}/qtq_bands_tuned/units/transductive',
                    pca_npz=f'{p}/bands_tunedq/transductive', full_units=f'{b}/qtq_bands_tuned/units/full', full_npz=f'{p}/bands_tunedq/full')
    w, p = os.path.join(WORK, label.replace(' ', '_')), os.path.join(STORE, label.replace(' ', '_'))
    return dict(units=os.path.join(w, 'units'), grid=os.path.join(w, 'grid'), npz=p, pca_units=os.path.join(w, 'units_pca'),
                pca_npz=os.path.join(p, 'pca'), full_units=os.path.join(w, 'units', 'full'), full_npz=os.path.join(p, 'full'))


# ----------------------------------------------------------------------------- per-unit aggregate rows
def load(labels, models, qs, seeds):
    """Unit rows (seven models), grid rows, PCA candidates and full-embedding candidates of the given seeds only."""
    U, G, P, F = [], [], [], []
    for lab in labels:
        L = layout(lab)
        for m in models:
            for s in seeds:
                f = pd.read_csv(os.path.join(L['full_units'], f'{m}_s{s}.csv'))
                f = f[f.classifier.astype(str).str.startswith('full:')].copy()
                f['label'] = lab
                F.append(f)
                for q in qs:
                    u = pd.read_csv(os.path.join(L['units'], f'{m}_q{q}_s{s}.csv'))
                    g = pd.read_csv(os.path.join(L['grid'], f'{m}_q{q}_s{s}.csv'))
                    p = pd.read_csv(os.path.join(L['pca_units'], f'{m}_q{q}_s{s}.csv'))
                    p = p[p.classifier.astype(str).str.startswith('pca:')].copy()
                    for d in (u, g, p):
                        d['label'] = lab
                    U.append(u); G.append(g); P.append(p)
    U, G, P, F = (pd.concat(x, ignore_index=True) for x in (U, G, P, F))
    n = len(labels) * len(models) * len(qs) * len(seeds)
    assert len(U) == n * len(MINE) and U.groupby(['label', 'model', 'q', 'seed']).classifier.apply(lambda s: sorted(s) == sorted(MINE)).all(), 'a unit lacks a model row'
    assert len(G) == n * 30 and len(P) == n * 5 and len(F) == len(labels) * len(models) * len(seeds) * 5, 'a grid point or a classical candidate is missing'
    assert P.groupby(['label', 'model', 'q', 'seed']).classifier.apply(lambda s: sorted(s) == sorted('pca:' + c for c in BC)).all()
    assert F.groupby(['label', 'model', 'seed']).classifier.apply(lambda s: sorted(s) == sorted('full:' + c for c in BC)).all()
    return U, G, P, F


def fold_check(U, P, tag):
    """One signature of the test rows and the five inner folds per (label, encoder, seed) over all q, files and nodes."""
    a = pd.concat([U[['label', 'model', 'seed', 'fold_sig']], P[['label', 'model', 'seed', 'fold_sig']]], ignore_index=True)
    sig = a.groupby(['label', 'model', 'seed']).fold_sig.nunique().rename('sigs').reset_index()
    u = U.groupby(['label', 'model', 'seed']).agg(model_rows=('fold_sig', 'size'), cpu_types=('cpu', 'nunique'), hosts=('host', 'nunique'),
                                                  rep=('train_rows_repeated_patient', 'max')).reset_index().merge(sig, on=['label', 'model', 'seed'])
    s = u.groupby(['label', 'model']).agg(seeds=('seed', 'nunique'), model_rows=('model_rows', 'sum'), max_fold_signatures_per_seed=('sigs', 'max'),
                                          max_cpu_types_per_seed=('cpu_types', 'max'), max_hosts_per_seed=('hosts', 'max'), max_repeated_patient_rows=('rep', 'max')).reset_index()
    s.insert(0, 'seeds_set', tag)
    s['cpu_types_overall'] = U.cpu.nunique()
    assert (u.sigs == 1).all(), 'the test rows or the inner folds differ between files of one (label, encoder, seed)'
    assert (u.rep == 0).all(), 'a training split holds two rows of one patient'
    return s


def edge_shares(U, tag):
    """Share of inner-CV picks on each edge of each grid. For the RBF arm `scale` counts with its number in that unit
    (the rule of results/2026-11_bands_tuned_quantum_widegrid)."""
    rows = []
    for lab, Ul in [('all labels', U)] + [(l, g) for l, g in U.groupby('label', sort=False)]:
        for clf, grid_points in (('r2_tuned', 30), ('r2_tuned_base', 20), ('svm_rbf_cv', 20)):
            g = Ul[Ul.classifier == clf]
            C, bw = g.C.to_numpy(float), g.bw.to_numpy(float)
            if clf == 'svm_rbf_cv':
                gs = g.gamma_scale.to_numpy(float)
                lo, hi, lo_name, hi_name = np.minimum(gs, GAMMA_EDGE[0]), np.maximum(gs, GAMMA_EDGE[1]), 'min(scale, 0.01)', 'max(scale, 1)'
            else:
                lo, hi = np.full(len(g), BETA[clf][0]), np.full(len(g), BETA[clf][1])
                lo_name, hi_name = f'{BETA[clf][0]:g}', f'{BETA[clf][1]:g}'
            for axis, side, hit, val in (('C', 'low', np.isclose(C, min(C_GRID)), f'{min(C_GRID):g}'), ('C', 'high', np.isclose(C, max(C_GRID)), f'{max(C_GRID):g}'),
                                         ('bandwidth', 'low', np.isclose(bw, lo, rtol=1e-12, atol=0), lo_name), ('bandwidth', 'high', np.isclose(bw, hi, rtol=1e-12, atol=0), hi_name)):
                rows.append(dict(seeds_set=tag, label=lab, classifier=clf, grid_points=grid_points, axis=axis, side=side, edge_value=val, units=len(g),
                                 picks_on_edge=int(hit.sum()), share=float(hit.mean()), above_0_5=bool(hit.mean() > 0.5)))
    return pd.DataFrame(rows)


def tuning_summary(U, G, P, F, best, tag):
    rows = []
    for lab, Ul in [('all labels', U)] + [(l, g) for l, g in U.groupby('label', sort=False)]:
        for clf in ('r2_tuned', 'r2_tuned_base', 'svm_rbf_cv'):
            g = Ul[Ul.classifier == clf]
            base = dict(seeds_set=tag, label=lab, classifier=clf, units=len(g))
            for v, c in g.C.value_counts().sort_index().items():
                rows.append(dict(**base, item='pick_C', value=f'{v:g}', count=int(c), share=c / len(g)))
            for v, c in g.bw_label.astype(str).value_counts().items():
                rows.append(dict(**base, item='pick_bandwidth', value=v, count=int(c), share=c / len(g)))
            rows.append(dict(**base, item='mean_cv_f1', value=f'{g.cv_f1.mean():.4f}'))
            rows.append(dict(**base, item='mean_test_f1', value=f'{g.test_f1.mean():.4f}'))
            rows.append(dict(**base, item='cv_minus_test_f1', value=f'{(g.cv_f1 - g.test_f1).mean():.4f}'))
        for clf in MINE:
            g = Ul[Ul.classifier == clf]
            rows.append(dict(seeds_set=tag, label=lab, classifier=clf, units=len(g), item='fits_with_no_positive_prediction_or_f1_zero', value=str(int(g.collapse.sum())),
                             count=int(g.collapse.sum()), share=float(g.collapse.mean())))
            rows.append(dict(seeds_set=tag, label=lab, classifier=clf, units=len(g), item='mean_test_f1_all_cells', value=f'{g.test_f1.mean():.4f}'))
            rows.append(dict(seeds_set=tag, label=lab, classifier=clf, units=len(g), item='mean_test_auc_all_cells', value=f'{g.test_auc.mean():.4f}'))
        for name, T in (('pca candidates', P), ('full-embedding candidates', F)):
            g = T if lab == 'all labels' else T[T.label == lab]
            rows.append(dict(seeds_set=tag, label=lab, classifier=name, units=len(g), item='fits_with_no_positive_prediction_or_f1_zero', value=str(int(g.collapse.sum())),
                             count=int(g.collapse.sum()), share=float(g.collapse.mean())))
        bl = [k for (kind, l, m, q, s), k in best.items() if kind == 'pool' and (lab == 'all labels' or l == lab)]
        for v, c in pd.Series([k[2] for k in bl]).value_counts().items():
            rows.append(dict(seeds_set=tag, label=lab, classifier='best classical of ten', units=len(bl), item='pick_candidate', value=v, count=int(c), share=c / len(bl)))
        gl = G if lab == 'all labels' else G[G.label == lab]
        b = gl.groupby(['label', 'model', 'q', 'seed']).test_f1.max()                # descriptive, never used for selection
        picked = Ul[Ul.classifier == 'r2_tuned'].set_index(['label', 'model', 'q', 'seed']).test_f1
        rows.append(dict(seeds_set=tag, label=lab, classifier='r2_tuned', units=len(b), item='mean_test_f1_lost_to_the_best_grid_point_in_hindsight',
                         value=f'{(b.to_numpy() - picked.loc[b.index].to_numpy()).mean():.4f}'))
    return pd.DataFrame(rows)


def repro_check(U, tag):
    """The one-repetition reference and the classical SVMs against the tracked rows of the stored finding-label run
    (q in {4, 8, 16}, seeds 0 to 9), per (label, encoder, q, seed)."""
    A = pd.read_csv(os.path.join(RESULTS, '2026-11_method_chexpert_labels', 'all_results.csv'))
    A = A[(A['null'] == 0) & A.model.isin(STORED_NAME.values())].replace({'model': {v: k for k, v in STORED_NAME.items()}})
    rows = []
    for mine, theirs in (('r1_C1', 'qsvm_bal'), ('svm_linear_bal', 'svm_linear_bal'), ('svm_rbf_bal', 'svm_rbf_bal'), ('svm_rbf_cv', 'svm_rbf_cv')):
        for metric in METRICS:
            a = U[U.classifier == mine].set_index(['label', 'model', 'q', 'seed'])['test_' + metric]
            b = A[A.classifier == theirs].set_index(['label', 'model', 'q', 'seed'])['test_' + metric]
            idx = a.index.intersection(b.index)
            d = (a.loc[idx] - b.loc[idx]).abs()
            cell = (a.loc[idx] - b.loc[idx]).groupby(level=['label', 'model', 'q']).mean().abs()
            rows.append(dict(seeds_set=tag, reference='tracked unit rows of results/2026-11_method_chexpert_labels', this_run=mine, stored=theirs, metric=metric,
                             rows_this_run=len(a), rows_compared=len(idx), rows_differing=int((d > 1e-12).sum()), max_abs_diff=float(d.max()) if len(idx) else np.nan,
                             max_abs_diff_of_a_cell_mean=float(cell.max()) if len(idx) else np.nan,
                             mean_this_run=float(a.loc[idx].mean()) if len(idx) else np.nan, mean_stored=float(b.loc[idx].mean()) if len(idx) else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- contrasts
def best_candidates(P, F, labels, models, qs, seeds):
    """Best classical candidate per unit by inner-CV F1: of the five on the PCA features, of the five on the full
    embedding, and of the ten (PCA before full, then the classifier order; the first maximum wins)."""
    pv = P.set_index(['label', 'model', 'q', 'seed', 'classifier']).cv_f1
    fv = F.set_index(['label', 'model', 'seed', 'classifier']).cv_f1
    best = {}
    for lab in labels:
        for m in models:
            for q in qs:
                for s in seeds:
                    cand = {'pca': [(float(pv.loc[(lab, m, q, s, 'pca:' + c)]), ('pca', (lab, m, q), 'pca:' + c)) for c in BC],
                            'full': [(float(fv.loc[(lab, m, s, 'full:' + c)]), ('full', (lab, m), 'full:' + c)) for c in BC]}
                    cand['pool'] = cand['pca'] + cand['full']
                    for k, lst in cand.items():
                        best[(k, lab, m, q, s)] = lst[int(np.argmax([c[0] for c in lst]))][1]
    return best


def build_cells(U, P, F, best, labels, models, qs, seeds, metric):
    col = 'test_' + metric
    uv = U.set_index(['label', 'model', 'q', 'seed', 'classifier'])[col].to_dict()
    pv = P.set_index(['label', 'model', 'q', 'seed', 'classifier'])[col].to_dict()
    fv = F.set_index(['label', 'model', 'seed', 'classifier'])[col].to_dict()

    def value(k, s):
        kind, name, clf = k
        return float(fv[(name[0], name[1], s, clf)]) if kind == 'full' else float((pv if kind == 'pca' else uv)[(name[0], name[1], name[2], s, clf)])

    cells = []
    for con, a, b, role in CONTRASTS:
        for lab in labels:
            for m in models:
                for q in qs:
                    ka = [best[(a[5:], lab, m, q, s)] if a.startswith('best:') else ('unit', (lab, m, q), a) for s in seeds]
                    kb = [best[(b[5:], lab, m, q, s)] if b.startswith('best:') else ('unit', (lab, m, q), b) for s in seeds]
                    pk = ''
                    if b.startswith('best:'):
                        pk = ' '.join(f'{k}={n}' for k, n in pd.Series([k[2] for k in kb]).value_counts().items())
                    cells.append(dict(contrast=con, role=role, label=lab, model=m, q=q, first=a, second=b, ka=ka, kb=kb, picks=pk,
                                      a=np.array([value(k, s) for k, s in zip(ka, seeds)]), b=np.array([value(k, s) for k, s in zip(kb, seeds)])))
    return cells


# ----------------------------------------------------------------------------- patient-cluster bootstrap (F1 and AUC)
class Boot:
    def __init__(self, labels, models, qs, seeds):
        self.seeds = seeds
        self.npz, self.W, self.S = {}, {}, {}
        subj = set()
        for lab in labels:
            L = layout(lab)
            for m in models:
                for s in seeds:
                    subj.update(np.load(os.path.join(L['npz'], f'{m}_q{qs[0]}_s{s}.npz'))['subject'].tolist())
        self.subj = np.array(sorted(subj))
        rng = np.random.RandomState(0)
        n = len(self.subj)
        self.C = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(np.float32)
        self.G = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))

    def path(self, key, seed):
        kind, name, _ = key
        L = layout(name[0])
        if kind == 'full':
            return os.path.join(L['full_npz'], f'{name[1]}_s{seed}.npz')
        return os.path.join(L['pca_npz' if kind == 'pca' else 'npz'], f'{name[1]}_q{name[2]}_s{seed}.npz')

    def load(self, key, seed):
        k = (key[0], key[1], seed)
        if k not in self.npz:
            self.npz[k] = dict(np.load(self.path(key, seed)))
        return self.npz[k]

    def weights(self, key, seed, sub, y):
        """One set of weights per (label, encoder, seed); every store must hold the same test rows and labels in the same order."""
        k = (key[1][0], key[1][1], seed)
        if k not in self.W:
            pos = np.searchsorted(self.subj, sub)
            assert np.array_equal(self.subj[pos], sub)
            self.W[k] = (sub, y, self.C[:, pos])
        s0, y0, W = self.W[k]
        assert np.array_equal(s0, sub) and np.array_equal(y0, y), f'{key} seed {seed}: test rows or labels differ between stores'
        return W

    def stat(self, key, seed, metric):
        """(point value, value per bootstrap draw) of one fitted model of one seed."""
        k = (key, seed, metric)
        if k not in self.S:
            d = self.load(key, seed)
            W = self.weights(key, seed, d['subject'], d['y'])
            yb = d['y'].astype(bool)
            if metric == 'f1':
                p = d['pred_' + key[2]].astype(bool)
                tp, fp, fn = (yb & p), (~yb & p), (yb & ~p)
                den = 2 * tp.sum() + fp.sum() + fn.sum()
                pt = 0.0 if den == 0 else 2 * tp.sum() / den
                TP, FP, FN = W[:, tp].sum(1, dtype=np.float64), W[:, fp].sum(1, dtype=np.float64), W[:, fn].sum(1, dtype=np.float64)
                D = 2 * TP + FP + FN
                self.S[k] = (float(pt), np.where(D > 0, 2 * TP / np.where(D > 0, D, 1), 0.0))
            else:
                s = d['score_' + key[2]]
                self.S[k] = (float(weighted_auc(yb, s, np.ones((1, len(s))))[0]), weighted_auc(yb, s, W))
        return self.S[k]

    def cell(self, c, metric):
        D = []
        tol = 1e-12 if metric == 'f1' else 1e-9
        for j, s in enumerate(self.seeds):
            pa, fa = self.stat(c['ka'][j], s, metric)
            pb, fb = self.stat(c['kb'][j], s, metric)
            assert abs(pa - c['a'][j]) < tol and abs(pb - c['b'][j]) < tol, f"store and unit rows disagree: {c['contrast']} {c['label']} {c['model']} q{c['q']} seed {s} {metric}"
            D.append(fa - fb)
        return np.array(D)

    def intervals(self, D):
        clu = D.mean(0)
        two = D[self.G, np.arange(R_BOOT)[:, None]].mean(1)
        return dict(clu_lo90=float(np.percentile(clu, 5)), clu_hi90=float(np.percentile(clu, 95)),
                    two_lo90=float(np.percentile(two, 5)), two_hi90=float(np.percentile(two, 95)))


def word(p_adj, lo, hi, metric):
    """Verdict of a group of cells in one seed set (RUNBOOK section 5)."""
    if p_adj < ALPHA and lo > 0:
        return 'ahead'
    if p_adj < ALPHA and hi < 0:
        return 'behind'
    if metric != 'f1':
        return 'not separated'
    return 'level' if (lo > -LEVEL and hi < LEVEL) else 'not settled'


def cell_word(p_adj, delta, lo, hi, metric):
    """Verdict of one cell: adjusted p and sign (the cell rule of the insurance run), the rest split by the interval."""
    if p_adj < ALPHA and delta > 0:
        return 'ahead'
    if p_adj < ALPHA and delta < 0:
        return 'behind'
    if metric != 'f1':
        return 'not separated'
    return 'level' if (lo > -LEVEL and hi < LEVEL) else 'not settled'


def group_rows(boot, T, Dmap, Pmap, groups, ratio, metric):
    """Rows for groups of cells: per seed the contrast is averaged over the cells of the group."""
    rows = []
    for key, idx in groups.items():
        d = np.mean([Pmap[i] for i in idx], axis=0)
        lo, hi, _ = nadeau_bengio(d, ratio)
        g = T.loc[idx]
        rows.append(dict(**dict(key), metric=metric, role=g.role.iloc[0], first=g['first'].iloc[0], second=g['second'].iloc[0], n_cells=len(idx), n_seeds=len(d),
                         mean_first=g.first_mean.mean(), mean_second=g.second_mean.mean(), mean_delta=d.mean(), sd_over_seeds=d.std(ddof=1),
                         wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                         **boot.intervals(np.mean([Dmap[i] for i in idx], axis=0)), nb_lo90=lo, nb_hi90=hi))
    return pd.DataFrame(rows)


def tables(labels, models, qs, seeds, U, P, F, best, boot):
    """Cell, label and encoder, label, all-label and qubit-count tables for both metrics."""
    ratio = float(U.n_test.mean() / U.n_train.mean())
    Ts, LEs, LLs, OVs, QLs, CNTs = [], [], [], [], [], []
    for metric in METRICS:
        cells = build_cells(U, P, F, best, labels, models, qs, seeds, metric)
        rows, Dmap, Pmap = [], {}, {}
        for i, c in enumerate(cells):
            d = c['a'] - c['b']
            D = boot.cell(c, metric)
            Dmap[i], Pmap[i] = D, d
            lo, hi, _ = nadeau_bengio(d, ratio)
            rows.append(dict(metric=metric, contrast=c['contrast'], role=c['role'], label=c['label'], model=c['model'], q=c['q'], first=c['first'], second=c['second'],
                             n_seeds=len(d), first_mean=c['a'].mean(), second_mean=c['b'].mean(), delta_mean=d.mean(), delta_sd=d.std(ddof=1),
                             wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                             p_signflip_two_sided=signflip_two(d), p_t=t_p(d), **boot.intervals(D), nb_lo90=lo, nb_hi90=hi, picks=c['picks']))
        T = pd.DataFrame(rows)
        T['p_holm_family'] = T.groupby(['contrast', 'label']).p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
        T['verdict_raw'] = [cell_word(p, d, lo, hi, metric) for p, d, lo, hi in zip(T.p_signflip_two_sided, T.delta_mean, T.two_lo90, T.two_hi90)]
        T['verdict'] = [cell_word(p, d, lo, hi, metric) for p, d, lo, hi in zip(T.p_holm_family, T.delta_mean, T.two_lo90, T.two_hi90)]
        Ts.append(T)
        # label and encoder: Holm over the groups of the contrast
        LE = group_rows(boot, T, Dmap, Pmap, {(('contrast', c), ('label', l), ('model', m)): list(g.index) for (c, l, m), g in T.groupby(['contrast', 'label', 'model'], sort=False)}, ratio, metric)
        LE['p_holm'] = LE.groupby('contrast').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
        LE['verdict'] = [word(p, lo, hi, metric) for p, lo, hi in zip(LE.p_holm, LE.two_lo90, LE.two_hi90)]
        # label: Holm over the labels of the contrast (binding level)
        LL = group_rows(boot, T, Dmap, Pmap, {(('contrast', c), ('label', l)): list(g.index) for (c, l), g in T.groupby(['contrast', 'label'], sort=False)}, ratio, metric)
        LL['p_holm'] = LL.groupby('contrast').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
        LL['verdict'] = [word(p, lo, hi, metric) for p, lo, hi in zip(LL.p_holm, LL.two_lo90, LL.two_hi90)]
        npos = LE[LE.mean_delta > 0].groupby(['contrast', 'label']).size()
        LL['encoders'] = len(models)
        LL['encoders_positive'] = [int(npos.get((c, l), 0)) for c, l in zip(LL.contrast, LL.label)]
        # all labels together: Holm over the primary contrasts; the other contrasts carry no adjusted p and no verdict
        OV = group_rows(boot, T, Dmap, Pmap, {(('contrast', c),): list(g.index) for c, g in T.groupby('contrast', sort=False)}, ratio, metric)
        OV['p_holm'] = np.nan
        prim = OV.contrast.isin(PRIMARY)
        OV.loc[prim, 'p_holm'] = holm(OV.loc[prim, 'p_signflip_two_sided'].to_numpy())
        OV['verdict'] = [word(p, lo, hi, metric) if c in PRIMARY else '' for c, p, lo, hi in zip(OV.contrast, OV.p_holm, OV.two_lo90, OV.two_hi90)]
        OV['labels'] = len(labels)
        # each qubit count, per label and for all labels (descriptive: no correction, no verdict)
        QL = pd.concat([group_rows(boot, T, Dmap, Pmap, {(('contrast', c), ('label', l), ('q', int(q))): list(g.index) for (c, l, q), g in T.groupby(['contrast', 'label', 'q'], sort=False)}, ratio, metric),
                        group_rows(boot, T, Dmap, Pmap, {(('contrast', c), ('label', 'all labels'), ('q', int(q))): list(g.index) for (c, q), g in T.groupby(['contrast', 'q'], sort=False)}, ratio, metric)],
                       ignore_index=True)
        for (con, lab), g in [((c, 'all labels'), g) for c, g in T.groupby('contrast', sort=False)] + list(T.groupby(['contrast', 'label'], sort=False)):
            f1 = metric == 'f1'
            CNTs.append(dict(metric=metric, contrast=con, role=ROLE[con], label=lab, n_cells=len(g), mean_delta=g.delta_mean.mean(), positive=int((g.delta_mean > 0).sum()),
                             negative=int((g.delta_mean < 0).sum()), zero=int((g.delta_mean == 0).sum()),
                             cells_ahead=int((g.verdict == 'ahead').sum()), cells_level=int((g.verdict == 'level').sum()) if f1 else np.nan,
                             cells_behind=int((g.verdict == 'behind').sum()), cells_not_settled=int((g.verdict == 'not settled').sum()) if f1 else np.nan,
                             cells_not_separated=np.nan if f1 else int((g.verdict == 'not separated').sum()),
                             ahead_raw=int((g.verdict_raw == 'ahead').sum()), behind_raw=int((g.verdict_raw == 'behind').sum()),
                             two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()), min_p_raw=g.p_signflip_two_sided.min(),
                             min_p_holm_family=g.p_holm_family.min(), floor_p_holm_family=min(1.0, len(models) * len(qs) * 2.0 / 2 ** len(seeds))))
        LEs.append(LE); LLs.append(LL); OVs.append(OV); QLs.append(QL)
        boot.S.clear()
    return (pd.concat(Ts, ignore_index=True), pd.concat(LEs, ignore_index=True), pd.concat(LLs, ignore_index=True), pd.concat(OVs, ignore_index=True),
            pd.concat(QLs, ignore_index=True), pd.DataFrame(CNTs))


def testable(arm):
    """Labels fitted in the seed set (clause of RUNBOOK section 7, decided by run.py counts from counts alone)."""
    if PARTIAL:
        return LABELS
    J = json.load(open(os.path.join(HERE, 'counts_check.json')))
    assert J['verification_passed'], 'the counts were not verified'
    if arm == 'pooled20':
        return [l for l in LABELS if l in J['testable']['s0_9'] and l in J['testable']['s10_19']]
    return [l for l in LABELS if l in J['testable'][SET_KEY[arm]]]


def analyse(arm):
    t0 = time.time()
    seeds, pre = SEEDS[arm], PREFIX[arm]
    labels = testable(arm)
    U, G, P, F = load(labels, ENCODERS, QS, seeds)
    best = best_candidates(P, F, labels, ENCODERS, QS, seeds)
    keep = ['label', 'model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc', 'test_precision', 'test_recall', 'test_accuracy', 'n_pred_pos', 'collapse', 'cv_f1', 'C', 'bw',
            'bw_label', 'n_sv', 'offdiag_mean', 'gamma_scale', 'hyperparams', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig']
    Fq = F.copy()
    Fq['q'] = 'full'
    allr = pd.concat([U, P, Fq], ignore_index=True)
    allr['q'] = allr.q.astype(str)
    allr[[c for c in keep if c in allr.columns]].sort_values(['label', 'model', 'q', 'seed', 'classifier']).to_csv(out(pre + 'all_results.csv'), index=False)
    edge_shares(U, arm).to_csv(out(pre + 'edge_shares.csv'), index=False)
    tuning_summary(U, G, P, F, best, arm).to_csv(out(pre + 'tuning_summary.csv'), index=False)
    fold_check(U, P, arm).to_csv(out(pre + 'fold_check.csv'), index=False)
    if arm == 'disc':
        repro_check(U, arm).to_csv(out(pre + 'repro_check.csv'), index=False)
    boot = Boot(labels, ENCODERS, QS, seeds)
    T, LE, LL, OV, QL, CNT = tables(labels, ENCODERS, QS, seeds, U, P, F, best, boot)
    for name, tab in (('cells', T), ('label_encoder_level', LE), ('label_level', LL), ('overall_level', OV), ('q_level', QL), ('counts', CNT)):
        tab.insert(0, 'seeds_set', arm)
        tab.to_csv(out(pre + name + '.csv'), index=False)
    write_summary(arm, labels, LL, LE, OV, CNT, len(boot.subj))
    print(f'{arm}: done, {len(labels)} labels, {len(boot.subj)} test patients resampled, {time.time() - t0:.0f}s', flush=True)


def write_summary(arm, labels, LL, LE, OV, CNT, n_subj):
    f4, fp = '{:+.4f}', '{:.4f}'
    num = {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'two_lo90': f4, 'two_hi90': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'nb_lo90': f4, 'nb_hi90': f4}
    L = [f'# Two-repetition feature map on the chest finding labels: {arm}, seeds {SEEDS[arm][0]} to {SEEDS[arm][-1]} (generated by analyze.py, aggregates only)', '',
         f'Labels in this seed set: {", ".join(labels)}. Test patients resampled: {n_subj}. Difference = first model minus second, paired by seed, averaged over the cells of the group. '
         f'Interval = two-level patient-cluster bootstrap, 90 percent, {R_BOOT} resamples. Holm per contrast: over the labels (label level), over the label and encoder groups, '
         'over the two primary contrasts (all labels together). Verdict: ahead or behind if the adjusted p is below 0.05 and the interval excludes zero on that side; '
         'otherwise level if the interval lies inside plus or minus 0.01 F1, else not settled.', '']
    for metric in METRICS:
        L += [f'## Primary contrasts, all labels together, {metric}', '']
        L += md(OV[(OV.metric == metric) & OV.contrast.isin(PRIMARY)], ['contrast', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90',
                                                                         'wins', 'losses', 'p_signflip_two_sided', 'p_holm', 'verdict'], num)
        L += ['', f'## Primary contrasts by label, {metric}', '']
        L += md(LL[(LL.metric == metric) & LL.contrast.isin(PRIMARY)], ['contrast', 'label', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses',
                                                                         'p_signflip_two_sided', 'p_holm', 'verdict', 'encoders_positive'], num)
        L += ['', f'## Primary contrasts by label and encoder, {metric}', '']
        L += md(LE[(LE.metric == metric) & LE.contrast.isin(PRIMARY)], ['contrast', 'label', 'model', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins',
                                                                         'losses', 'p_signflip_two_sided', 'p_holm', 'verdict'], num)
        L += ['', f'## Other contrasts by label, {metric} (secondary, sensitivity and reference: no reading)', '']
        L += md(LL[(LL.metric == metric) & ~LL.contrast.isin(PRIMARY)], ['contrast', 'role', 'label', 'first', 'second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses', 'p_holm', 'verdict'], num)
        L += ['', f'## Other contrasts, all labels together, {metric} (no adjustment, no verdict)', '']
        L += md(OV[(OV.metric == metric) & ~OV.contrast.isin(PRIMARY)], ['contrast', 'role', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90',
                                                                          'wins', 'losses', 'p_signflip_two_sided'], num)
        L += ['', f'## Counts of cells, {metric}', '']
        c = CNT[(CNT.metric == metric) & CNT.contrast.isin(PRIMARY)]
        cols = ['contrast', 'label', 'n_cells', 'mean_delta', 'positive', 'negative', 'cells_ahead', 'cells_level', 'cells_behind', 'cells_not_settled'] if metric == 'f1' else \
               ['contrast', 'label', 'n_cells', 'mean_delta', 'positive', 'negative', 'cells_ahead', 'cells_behind', 'cells_not_separated']
        L += md(c, cols + ['ahead_raw', 'behind_raw', 'two90_above', 'two90_below'], {'mean_delta': f4, 'cells_level': '{:.0f}', 'cells_not_settled': '{:.0f}', 'cells_not_separated': '{:.0f}'})
        L += ['']
    with open(out(PREFIX[arm] + 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:16]))


# ----------------------------------------------------------------------------- freeze, replication
def freeze():
    fr = {'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': 'checksums of the tables of seeds 0 to 9; the modes holdout, pooled20 and compare refuse to run if a file differs',
          'files': {f: md5(out(f)) for f in FREEZE_FILES}}
    with open(out('freeze.json'), 'w') as f:
        json.dump(fr, f, indent=1)
    print(json.dumps(fr, indent=1))


def check_freeze():
    assert os.path.exists(out('freeze.json')), 'no freeze.json: the tables of seeds 0 to 9 must be frozen (and committed) before seeds 10 to 19 are read'
    fr = json.load(open(out('freeze.json')))
    for f, h in fr['files'].items():
        assert md5(out(f)) == h, f'{f} differs from the frozen file'


def rep_word(a, b, metric):
    """Word of the decision rule from the verdicts of the two seed sets (RUNBOOK section 6)."""
    if a == b and a in ('ahead', 'behind', 'level'):
        return a
    if metric != 'f1' and a == b:
        return a
    return 'not settled'


def compare():
    rows = []
    for level, name, keys in (('label', 'label_level', ['metric', 'contrast', 'label']), ('label and encoder', 'label_encoder_level', ['metric', 'contrast', 'label', 'model']),
                              ('all labels together', 'overall_level', ['metric', 'contrast'])):
        A, H = pd.read_csv(out(name + '.csv')), pd.read_csv(out('holdout_' + name + '.csv'))
        M = A.merge(H, on=keys, how='outer', suffixes=('_disc', '_hold'))
        for _, r in M.iterrows():
            va = r.verdict_disc if isinstance(r.verdict_disc, str) else ('not testable' if level != 'all labels together' or r.contrast in PRIMARY else '')
            vb = r.verdict_hold if isinstance(r.verdict_hold, str) else ('not testable' if level != 'all labels together' or r.contrast in PRIMARY else '')
            w = rep_word(va, vb, r.metric) if (va or vb) else ''
            d = dict(level=level, metric=r.metric, contrast=r.contrast, role=ROLE[r.contrast], label=r.get('label', 'all labels'), model=r.get('model', 'both encoders'),
                     verdict_disc=va, verdict_hold=vb, word=w)
            for s in ('disc', 'hold'):
                for c in ('n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm'):
                    d[f'{c}_{s}'] = r[f'{c}_{s}']
                if level == 'label':
                    d[f'encoders_positive_{s}'] = r[f'encoders_positive_{s}']
            if level == 'label':
                both = bool(r.encoders_positive_disc == r.encoders_disc and r.encoders_positive_hold == r.encoders_hold) if w == 'ahead' else False
                d['ahead_in_both_seed_sets'] = bool(w == 'ahead')
                d['positive_in_both_encoders_in_both_seed_sets'] = both if w == 'ahead' else ''
                d['lead'] = bool(r.metric == 'f1' and r.contrast == 'T-best' and w == 'ahead' and both)
                d['word_detail'] = ('ahead on average, not in both encoders' if (w == 'ahead' and not both) else w) if w != 'not settled' else f'not settled: {va} on seeds 0 to 9, {vb} on seeds 10 to 19'
            rows.append(d)
    REP = pd.DataFrame(rows)
    # cell-level agreement between the seed sets (reported, not binding)
    A, H = pd.read_csv(out('cells.csv')), pd.read_csv(out('holdout_cells.csv'))
    M = A.merge(H, on=['metric', 'contrast', 'label', 'model', 'q'], suffixes=('_disc', '_hold'))
    ag = []
    for (metric, con, lab), g in M.groupby(['metric', 'contrast', 'label'], sort=False):
        ag.append(dict(metric=metric, contrast=con, label=lab, cells_in_both_seed_sets=len(g), cells_same_verdict=int((g.verdict_disc == g.verdict_hold).sum()),
                       cells_ahead_in_one_behind_in_other=int((((g.verdict_disc == 'ahead') & (g.verdict_hold == 'behind')) | ((g.verdict_disc == 'behind') & (g.verdict_hold == 'ahead'))).sum()),
                       cells_same_sign=int((np.sign(g.delta_mean_disc) == np.sign(g.delta_mean_hold)).sum()),
                       cells_ahead_both=int(((g.verdict_disc == 'ahead') & (g.verdict_hold == 'ahead')).sum()), cells_behind_both=int(((g.verdict_disc == 'behind') & (g.verdict_hold == 'behind')).sum()),
                       cells_level_both=int(((g.verdict_disc == 'level') & (g.verdict_hold == 'level')).sum()),
                       pearson_r_cell_deltas=float(np.corrcoef(g.delta_mean_disc, g.delta_mean_hold)[0, 1]) if len(g) > 2 else np.nan))
    AG = pd.DataFrame(ag)
    REP = REP.merge(AG, on=['metric', 'contrast', 'label'], how='left')
    REP.to_csv(out('replication.csv'), index=False)
    # the answer: primary contrasts, F1, label level, with the counts of labels by word
    AN = REP[(REP.metric == 'f1') & REP.contrast.isin(PRIMARY) & REP.level.isin(['label', 'all labels together'])].copy()
    AN.insert(0, 'comparator', AN.contrast.map(COMPARATOR))
    AN.to_csv(out('answer.csv'), index=False)
    cnt = []
    for metric in METRICS:
        for con in PRIMARY:
            g = REP[(REP.level == 'label') & (REP.metric == metric) & (REP.contrast == con)]
            d = dict(metric=metric, contrast=con, comparator=COMPARATOR[con], labels=len(g))
            for w in ('ahead', 'level', 'behind', 'not settled') if metric == 'f1' else ('ahead', 'not separated', 'behind', 'not settled'):
                d['labels_' + w.replace(' ', '_')] = int((g.word == w).sum())
                for s in ('disc', 'hold'):
                    d[f'labels_{w.replace(" ", "_")}_{s}'] = int((g[f'verdict_{s}'] == w).sum())
            d['labels_lead'] = int(g.lead.sum())
            cnt.append(d)
    CN = pd.DataFrame(cnt)
    CN.to_csv(out('answer_counts.csv'), index=False)
    lead = REP[(REP.level == 'label') & (REP.lead == True)]                       # noqa: E712
    print(AN[['comparator', 'level', 'label', 'verdict_disc', 'verdict_hold', 'word', 'mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc', 'p_holm_disc',
              'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_hold']].to_string())
    print(CN.to_string())
    print('labels with a lead (ahead of the best classical model in both seed sets, positive in both encoders):', list(lead.label) if len(lead) else 'none')


# ----------------------------------------------------------------------------- replay on the stored insurance units
def replay():
    """The statistics of this file on the stored units of results/2026-11_bands_two_repetition (insurance label, three
    encoders, seeds 0 to 9), compared with its tracked tables. One label, so the label family is the stored family of
    15 cells; the label and encoder groups are the stored encoder groups. Adjusted p values across labels do not exist
    in the stored run and are not compared."""
    t0 = time.time()
    models, qs, seeds, labels = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm'], [4, 6, 8, 11, 16], list(range(10)), ['insurance_stored']
    U, G, P, F = load(labels, models, qs, seeds)
    best = best_candidates(P, F, labels, models, qs, seeds)
    boot = Boot(labels, models, qs, seeds)
    T, LE, LL, OV, QL, CNT = tables(labels, models, qs, seeds, U, P, F, best, boot)
    S = os.path.join(RESULTS, '2026-11_bands_two_repetition')
    fam = {v: k for k, v in STORED_FAMILY.items()}
    rows = []

    def cmp(table, mine, stored, keys, pairs):
        st = stored[stored.family.isin(fam)].copy()
        st['contrast'] = st.family.map(fam)
        j = mine.merge(st, on=keys, suffixes=('', '_stored'))
        assert len(j) == len(mine) == len(st), (table, len(j), len(mine), len(st))
        for (metric, con), g in j.groupby(['metric', 'contrast'], sort=False):
            r = dict(table=table, metric=metric, contrast=con, stored_family=STORED_FAMILY[con], rows_compared=len(g))
            for a, b in pairs:
                r['max_abs_diff_' + a] = float((g[a] - g[b + '_stored' if b + '_stored' in g else b]).abs().max())
            if 'verdict' in g and table == 'cells':
                r['cell_verdicts_differing'] = int((g.verdict.replace({'level': 'not separated', 'not settled': 'not separated'}) != g.verdict_holm).sum())
            rows.append(r)

    cmp('cells', T, pd.read_csv(os.path.join(S, 'cells.csv')), ['metric', 'contrast', 'model', 'q'],
        [('first_mean', 'first_mean'), ('second_mean', 'second_mean'), ('delta_mean', 'delta_mean'), ('p_signflip_two_sided', 'p_signflip_two_sided'), ('p_holm_family', 'p_holm_family'),
         ('two_lo90', 'two_lo90'), ('two_hi90', 'two_hi90'), ('nb_lo90', 'nb_lo90'), ('nb_hi90', 'nb_hi90')])
    cmp('family level', LL, pd.read_csv(os.path.join(S, 'family_level.csv')), ['metric', 'contrast'],
        [('mean_delta', 'mean_delta'), ('p_signflip_two_sided', 'p_signflip_two_sided'), ('two_lo90', 'two_lo90'), ('two_hi90', 'two_hi90'), ('clu_lo90', 'clu_lo90'), ('clu_hi90', 'clu_hi90')])
    cmp('encoder level', LE, pd.read_csv(os.path.join(S, 'encoder_level.csv')), ['metric', 'contrast', 'model'],
        [('mean_delta', 'mean_delta'), ('p_signflip_two_sided', 'p_signflip_two_sided'), ('two_lo90', 'two_lo90'), ('two_hi90', 'two_hi90')])
    R = pd.DataFrame(rows)
    R.to_csv(out('replay_check.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(R.to_string())
    worst = float(R[[c for c in R.columns if c.startswith('max_abs_diff_')]].max().max())
    print(f'replay: {len(boot.subj)} test patients resampled, largest absolute difference over all compared numbers {worst:.3g}, {time.time() - t0:.0f}s')
    assert worst < 1e-9, 'the statistics of this file do not reproduce the tracked tables of the stored insurance run'


if __name__ == '__main__':
    mode = sys.argv[1]
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    os.makedirs(OUT, exist_ok=True)
    if mode == 'replay':
        replay()
    elif mode == 'disc':
        analyse('disc')
    elif mode == 'freeze':
        freeze()
    elif mode in ('holdout', 'pooled20'):
        check_freeze()
        analyse(mode)
    elif mode == 'compare':
        check_freeze()
        compare()
    else:
        sys.exit('unknown mode')
    print(f'analyze {mode} finished')
