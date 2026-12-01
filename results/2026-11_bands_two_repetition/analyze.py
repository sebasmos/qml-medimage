#!/usr/bin/env python
"""analyze.py: statistics of the two-repetition band experiment (RUNBOOK sections 4 to 8). Aggregates only are
written and printed. Per-row predictions are read from the private stores on the cluster and written nowhere else.

  python analyze.py disc       seeds 0 to 9: all_results, cells / counts / family / encoder / q level, reading, checks
  python analyze.py freeze     checksums of the discovery files -> freeze.json (commit and push before the next modes)
  python analyze.py holdout    seeds 10 to 19, same tables (prefix holdout_), clean subset; needs freeze.json
  python analyze.py pooled20   20 seeds pooled, secondary (prefix pooled20_); needs freeze.json
  python analyze.py compare    replication table and the answer; needs freeze.json

The small statistics (exact sign-flip p, Holm, verdict, t-test p, Nadeau-Bengio bound) are imported from
results/2026-11_bands_holm/analyze.py. The patient-cluster bootstrap (class Boot, weighted_auc) is copied from
results/2026-11_bands_tuned_quantum/analyze.py (same draws: RandomState(0), one multinomial draw of patient weights
for all seeds, encoders and cells, seeds resampled inside each draw); the only change is that a model is read from
one of three per-row stores: this experiment, the stored cell units of the tuned-quantum experiment (band-table
preprocessing), or its stored full-embedding units.
"""
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
WORK = os.environ.get('QR2_WORK', '/orcd/pool/005/sebasmos/qr2_bands')
STORE = os.environ.get('QR2_STORE', '/orcd/pool/005/sebasmos/data_private/bands_r2')
OUT = os.environ.get('QR2_OUT', HERE)
PARTIAL = os.environ.get('QR2_PARTIAL', '')            # smoke only: 'a,b;c,d' = discovery seeds ; hold-out seeds
TQ_DIR = os.path.join(RESULTS, '2026-11_bands_tuned_quantum')
TQ_STORE = '/orcd/pool/005/sebasmos/data_private/bands_tunedq'
TQ_PREP = 'transductive'                               # the band-table preprocessing arm of the stored experiment

METRICS = ['f1', 'auc']
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [4, 6, 8, 11, 16]
C_GRID = [0.01, 0.1, 1, 10, 100]
BETA = {'base': [0.25, 0.5, 1.0, 2.0], 'ext': [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]}
MINE = ['r1_C1', 'r2_C1', 'r2_tuned', 'r2_tuned_base', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
SEEDS = {'disc': list(range(10)), 'holdout': list(range(10, 20)), 'pooled20': list(range(20))}
if PARTIAL:
    _a, _b = [[int(x) for x in s.split(',')] for s in PARTIAL.split(';')]
    SEEDS = {'disc': _a, 'holdout': _b, 'pooled20': _a + _b}
PREFIX = {'disc': '', 'holdout': 'holdout_', 'pooled20': 'pooled20_'}
# band, family, first model, second model (difference = first minus second). Models without a prefix are fitted by
# run.py of this folder; 'tq:' = stored model of the tuned-quantum experiment; 'best:' = best stored Band C candidate.
FAMS = [('B', 'B1', 'r2_C1', 'svm_linear_bal'), ('B', 'B2', 'r2_C1', 'svm_rbf_bal'), ('B', 'B3', 'r2_C1', 'svm_rbf_cv'),
        ('B', 'B4', 'r2_tuned', 'svm_linear_bal'), ('B', 'B5', 'r2_tuned', 'svm_rbf_bal'), ('B', 'B6', 'r2_tuned', 'svm_rbf_cv'),
        ('C', 'C1-pca', 'r2_C1', 'best:pca'), ('C', 'C1-full', 'r2_C1', 'best:full'), ('C', 'C1-pooled', 'r2_C1', 'best:pool'),
        ('C', 'Ct-pca', 'r2_tuned', 'best:pca'), ('C', 'Ct-full', 'r2_tuned', 'best:full'), ('C', 'Ct-pooled', 'r2_tuned', 'best:pool'),
        ('R', 'R-C1', 'r2_C1', 'r1_C1'), ('R', 'R-tuned', 'r2_tuned', 'tq:q_tuned_ext'),
        ('O', 'O-B3', 'r1_C1', 'svm_rbf_cv'), ('O', 'O-B6', 'tq:q_tuned_ext', 'svm_rbf_cv'),
        ('O', 'O-C1-pooled', 'r1_C1', 'best:pool'), ('O', 'O-Ct-pooled', 'tq:q_tuned_ext', 'best:pool'),
        ('S', 'S-B6-base', 'r2_tuned_base', 'svm_rbf_cv'), ('S', 'S-Ct-pooled-base', 'r2_tuned_base', 'best:pool'),
        ('S', 'S-R-tuned-base', 'r2_tuned_base', 'tq:q_tuned_base')]
BAND_OF = {f: b for b, f, _, _ in FAMS}
HEADLINE = ['B3', 'B6', 'C1-pooled', 'Ct-pooled', 'R-C1', 'R-tuned']
READ = [('tuned RBF SVM, same PCA features', 'B3', 'B6'),
        ('best classical model (10 tuned candidates: PCA features and full embedding)', 'C1-pooled', 'Ct-pooled'),
        ('one-repetition quantum SVM, same protocol', 'R-C1', 'R-tuned')]
R_BOOT = 2000
ALPHA = 0.05
LEVEL = 0.01
FREEZE_FILES = ['all_results.csv', 'cells.csv', 'counts.csv', 'family_level.csv', 'encoder_level.csv', 'q_level.csv', 'reading.csv',
                'edge_shares.csv', 'fold_check.csv', 'repro_check.csv']


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BH = load_script('bands_holm_analyze', '2026-11_bands_holm/analyze.py')
signflip_two, holm, verdict, t_p, nadeau_bengio, md = BH.signflip_two, BH.holm, BH.verdict, BH.t_p, BH.nadeau_bengio, BH.md


def out(name):
    return os.path.join(OUT, name)


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


# ----------------------------------------------------------------------------- per-unit aggregate rows
def load_units(seeds):
    """Unit rows of this experiment for the given seeds only (files of other seeds are not opened)."""
    rows, grid = [], []
    for f in sorted(glob.glob(os.path.join(WORK, 'units', '*_q*_s*.csv'))):
        if int(re.search(r'_s(\d+)\.csv$', f).group(1)) in seeds:
            rows.append(pd.read_csv(f))
            grid.append(pd.read_csv(os.path.join(WORK, 'grid', os.path.basename(f))))
    U, G = pd.concat(rows, ignore_index=True), pd.concat(grid, ignore_index=True)
    assert not U.duplicated(['model', 'q', 'seed', 'classifier']).any()
    if not PARTIAL:
        n = U.groupby(['model', 'q']).seed.nunique()
        assert len(n) == len(MODELS) * len(QS) and (n == len(seeds)).all(), f'cell units incomplete: {len(n)} cells, seeds per cell {sorted(set(n))}'
        assert (U.groupby(['model', 'q', 'seed']).classifier.apply(lambda s: sorted(s) == sorted(MINE))).all(), 'a unit lacks a model row'
    return U, G


def load_stored(seeds):
    """Stored aggregate rows of results/2026-11_bands_tuned_quantum for the given seeds: cell rows of the band-table
    preprocessing arm and full-embedding rows. The file of seeds 10 to 19 is opened only if such a seed is asked for."""
    files = (['all_results.csv'] if any(s < 10 for s in seeds) else []) + (['holdout_all_results.csv'] if any(s >= 10 for s in seeds) else [])
    A = pd.concat([pd.read_csv(os.path.join(TQ_DIR, f), dtype={'q': str}) for f in files], ignore_index=True)
    A = A[A.seed.isin(seeds)]
    T = A[A.prep == TQ_PREP].copy()
    T['q'] = T.q.astype(int)
    T = T[T.q.isin(QS)]
    F = A[A.prep == 'full'].copy()
    assert not T.duplicated(['model', 'q', 'seed', 'classifier']).any() and not F.duplicated(['model', 'seed', 'classifier']).any()
    return T, F


def cells_present(U, T, F, seeds):
    if not PARTIAL:
        return [(m, q) for m in MODELS for q in QS]
    keep = []
    for (m, q), g in U.groupby(['model', 'q']):
        if set(seeds) <= set(g.seed) and set(seeds) <= set(T[(T.model == m) & (T.q == q)].seed) and set(seeds) <= set(F[F.model == m].seed):
            keep.append((m, int(q)))
    return keep


def fold_check(U, T, tag):
    """One signature of the test rows and the five inner folds per (encoder, seed) over all q and nodes of this run,
    and the same signature as the stored tuned-quantum units (whose Band C candidates and tuned arm are reused)."""
    fc = U.groupby(['model', 'seed']).agg(model_rows=('fold_sig', 'size'), fold_signatures=('fold_sig', 'nunique'), sig=('fold_sig', 'first'),
                                          cpu_types=('cpu', 'nunique'), hosts=('host', 'nunique'),
                                          repeated_patient_rows=('train_rows_repeated_patient', 'max')).reset_index()
    st = T.groupby(['model', 'seed']).fold_sig.agg(stored_signatures='nunique', stored_sig='first').reset_index()
    fc = fc.merge(st, on=['model', 'seed'], how='left')
    fc['same_as_stored'] = fc.sig == fc.stored_sig
    s = fc.groupby('model').agg(seeds=('seed', 'nunique'), model_rows=('model_rows', 'sum'), max_fold_signatures_per_seed=('fold_signatures', 'max'),
                                seeds_with_the_stored_signature=('same_as_stored', 'sum'), max_cpu_types_per_seed=('cpu_types', 'max'),
                                max_hosts_per_seed=('hosts', 'max'), max_repeated_patient_rows=('repeated_patient_rows', 'max')).reset_index()
    s.insert(0, 'seeds_set', tag)
    s['cpu_types_overall'] = U.cpu.nunique()
    assert (fc.fold_signatures == 1).all(), 'the outer test rows or the inner folds differ between units of one (encoder, seed)'
    assert (fc.stored_signatures == 1).all() and fc.same_as_stored.all(), 'the folds of this run differ from the folds of the stored tuned-quantum units'
    assert (fc.repeated_patient_rows == 0).all(), 'a training split holds two rows of one patient: the inner folds would need grouping'
    return s


def edge_shares(U, tag):
    rows = []
    for grid, clf in (('ext', 'r2_tuned'), ('base', 'r2_tuned_base')):
        g = U[U.classifier == clf]
        C, bw = g.C.to_numpy(float), g.bw.to_numpy(float)
        for axis, side, hit, val in (('C', 'low', np.isclose(C, min(C_GRID)), min(C_GRID)), ('C', 'high', np.isclose(C, max(C_GRID)), max(C_GRID)),
                                     ('beta', 'low', np.isclose(bw, min(BETA[grid])), min(BETA[grid])), ('beta', 'high', np.isclose(bw, max(BETA[grid])), max(BETA[grid]))):
            rows.append(dict(seeds_set=tag, classifier=clf, grid=grid, grid_points=len(C_GRID) * len(BETA[grid]), axis=axis, side=side, edge_value=val,
                             units=len(g), picks_on_edge=int(hit.sum()), share=float(hit.mean())))
    return pd.DataFrame(rows)


def tuning_summary(U, G, tag):
    rows = []
    for clf in ('r2_tuned', 'r2_tuned_base', 'svm_rbf_cv'):
        g = U[U.classifier == clf]
        base = dict(seeds_set=tag, classifier=clf, units=len(g))
        for v, c in g.C.value_counts().sort_index().items():
            rows.append(dict(**base, item='pick_C', value=f'{v:g}', count=int(c), share=c / len(g)))
        for v, c in g.bw_label.astype(str).value_counts().items():
            rows.append(dict(**base, item='pick_bandwidth', value=v, count=int(c), share=c / len(g)))
        rows.append(dict(**base, item='mean_cv_f1', value=f'{g.cv_f1.mean():.4f}'))
        rows.append(dict(**base, item='mean_test_f1', value=f'{g.test_f1.mean():.4f}'))
        rows.append(dict(**base, item='cv_minus_test_f1', value=f'{(g.cv_f1 - g.test_f1).mean():.4f}'))
        rows.append(dict(**base, item='collapsed_fits', value=str(int(g.collapse.sum()))))
    for clf in ('r1_C1', 'r2_C1'):
        g = U[U.classifier == clf]
        rows.append(dict(seeds_set=tag, classifier=clf, units=len(g), item='collapsed_fits', value=str(int(g.collapse.sum()))))
        for q, gq in g.groupby('q'):
            rows.append(dict(seeds_set=tag, classifier=clf, units=len(gq), item=f'mean_train_offdiagonal_kernel_q{q}', value=f'{gq.offdiag_mean.mean():.4f}'))
    b = G.groupby(['model', 'q', 'seed']).test_f1.max()                     # descriptive, never used for selection
    picked = U[U.classifier == 'r2_tuned'].set_index(['model', 'q', 'seed']).test_f1
    rows.append(dict(seeds_set=tag, classifier='r2_tuned', units=len(b), item='mean_test_f1_lost_to_the_best_grid_point_in_hindsight',
                     value=f'{(b.to_numpy() - picked.loc[b.index].to_numpy()).mean():.4f}'))
    return pd.DataFrame(rows)


def grid_surface(G, tag):
    g = G.copy()
    g['bw_label'] = g.bw_label.astype(str)
    s = g.groupby(['model', 'q', 'in_base', 'C', 'bw_label']).agg(seeds=('seed', 'nunique'), mean_cv_f1=('cv_f1', 'mean'), mean_test_f1=('test_f1', 'mean'),
                                                                 mean_test_auc=('test_auc', 'mean'), collapsed_fits=('collapse', 'sum'),
                                                                 mean_train_offdiagonal_kernel=('offdiag_mean', 'mean')).reset_index()
    s.insert(0, 'seeds_set', tag)
    return s


def repro_check(U, T, tag, seeds):
    """The one-repetition reference and the classical SVMs of this run against the tracked refit of the band tables
    and against the stored tuned-quantum units (band-table preprocessing), per (encoder, q, seed) row."""
    rows = []
    src = '2026-11_bands_holm/refit_rerun_v2/all_results.csv' if all(s < 10 for s in seeds) else '2026-11_bands_holdout/rerun_v2_holdout/all_results.csv'
    rr = pd.read_csv(os.path.join(RESULTS, src))
    rr = rr[rr.seed.isin(seeds)]
    for ref, tab, pairs in (('tracked band refit, results/' + src, rr, (('r1_C1', 'qsvm_bal'), ('svm_linear_bal', 'svm_linear_bal'), ('svm_rbf_bal', 'svm_rbf_bal'), ('svm_rbf_cv', 'svm_rbf_cv'))),
                            ('stored units of results/2026-11_bands_tuned_quantum, band-table preprocessing', T, (('r1_C1', 'q_C1_b1'), ('svm_rbf_cv', 'rbf_tuned_base')))):
        for mine, theirs in pairs:
            for metric in METRICS:
                a = U[U.classifier == mine].set_index(['model', 'q', 'seed'])['test_' + metric]
                b = tab[tab.classifier == theirs].set_index(['model', 'q', 'seed'])['test_' + metric]
                idx = a.index.intersection(b.index)
                d = (a.loc[idx] - b.loc[idx]).abs()
                cell = (a.loc[idx] - b.loc[idx]).groupby(level=['model', 'q']).mean().abs()
                rows.append(dict(seeds_set=tag, reference=ref, this_run=mine, stored=theirs, metric=metric, rows_this_run=len(a), rows_compared=len(idx),
                                 rows_differing=int((d > 1e-12).sum()), max_abs_diff=float(d.max()) if len(idx) else np.nan,
                                 max_abs_diff_of_a_cell_mean=float(cell.max()) if len(idx) else np.nan,
                                 mean_this_run=float(a.loc[idx].mean()) if len(idx) else np.nan, mean_stored=float(b.loc[idx].mean()) if len(idx) else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- contrasts
def build_cells(U, T, F, seeds, metric, cells_ok):
    col = 'test_' + metric
    val = U.set_index(['model', 'q', 'seed', 'classifier'])[[col]].sort_index()
    tval = T.set_index(['model', 'q', 'seed', 'classifier'])[[col, 'cv_f1']].sort_index()
    fval = F.set_index(['model', 'seed', 'classifier'])[[col, 'cv_f1']].sort_index()
    best = {}
    for (m, q) in cells_ok:
        for s in seeds:
            cand = {'pca': [(float(tval.loc[(m, q, s, 'pca:' + c), 'cv_f1']), ('tq', f'{m}_q{q}', 'pca:' + c)) for c in BC],
                    'full': [(float(fval.loc[(m, s, 'full:' + c), 'cv_f1']), ('full', m, 'full:' + c)) for c in BC]}
            cand['pool'] = cand['pca'] + cand['full']                       # PCA before full, then the classifier order
            for k, lst in cand.items():
                best[(k, m, q, s)] = lst[int(np.argmax([c[0] for c in lst]))][1]
    cells = []
    for band, fam, a, b in FAMS:
        for (m, q) in cells_ok:
            ka, kb = [], []
            for s in seeds:
                for spec, kk in ((a, ka), (b, kb)):
                    kk.append(best[(spec[5:], m, q, s)] if spec.startswith('best:') else ('tq', f'{m}_q{q}', spec[3:]) if spec.startswith('tq:') else ('mine', f'{m}_q{q}', spec))

            def v(k, s):
                if k[0] == 'full':
                    return float(fval.loc[(k[1], s, k[2]), col])
                return float((tval if k[0] == 'tq' else val).loc[(m, q, s, k[2]), col])
            pk = ''
            if b.startswith('best:'):
                pc = pd.Series([k[2] for k in kb]).value_counts()
                pk = ' '.join(f'{k}={n}' for k, n in pc.items())
            cells.append(dict(band=band, family=fam, model=m, q=q, first=a, second=b, ka=ka, kb=kb, picks=pk,
                              a=np.array([v(k, s) for k, s in zip(ka, seeds)]), b=np.array([v(k, s) for k, s in zip(kb, seeds)])))
    return cells


# ----------------------------------------------------------------------------- patient-cluster bootstrap (F1 and AUC)
def weighted_auc(y, s, W):
    order = np.argsort(s, kind='stable')
    y, s, W = y[order], s[order], W[:, order].astype(np.float64)
    start = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]                    # groups of tied scores
    Pg = np.add.reduceat(W * y, start, axis=1)
    Ng = np.add.reduceat(W * (~y), start, axis=1)
    below = np.cumsum(Ng, axis=1) - Ng
    num, den = (Pg * (below + 0.5 * Ng)).sum(1), Pg.sum(1) * Ng.sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.5)


class Boot:
    def __init__(self, seeds, cells_ok, clean_exclude=None):
        self.seeds = seeds
        self.npz, self.W, self.S = {}, {}, {}
        subj = set()
        for m in sorted({m for m, _ in cells_ok}):
            q = [q for mm, q in cells_ok if mm == m][0]
            for s in seeds:
                subj.update(np.load(os.path.join(STORE, f'{m}_q{q}_s{s}.npz'))['subject'].tolist())
        self.subj = np.array(sorted(subj))
        rng = np.random.RandomState(0)
        n = len(self.subj)
        self.C = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(np.float32)
        self.G = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))
        self.clean_exclude = clean_exclude
        self.n_clean_rows, self.n_rows = 0, 0

    def path(self, key, seed):
        kind, name, _ = key
        return os.path.join(STORE, f'{name}_s{seed}.npz') if kind == 'mine' else os.path.join(TQ_STORE, 'full' if kind == 'full' else TQ_PREP, f'{name}_s{seed}.npz')

    def load(self, key, seed):
        k = (key[0], key[1], seed)
        if k not in self.npz:
            self.npz[k] = dict(np.load(self.path(key, seed)))
        return self.npz[k]

    def weights(self, key, seed, sub, y):
        """One set of weights per (encoder, seed); every store must hold the same test rows and labels in the same order."""
        enc = key[1] if key[0] == 'full' else key[1].rsplit('_q', 1)[0]
        k = (enc, seed)
        if k not in self.W:
            pos = np.searchsorted(self.subj, sub)
            assert np.array_equal(self.subj[pos], sub)
            keep = np.ones(len(sub), bool) if self.clean_exclude is None else ~np.isin(sub, self.clean_exclude)
            self.W[k] = (sub, y, self.C[:, pos], keep)
            self.n_rows += len(sub); self.n_clean_rows += int(keep.sum())
        s0, y0, W, keep = self.W[k]
        assert np.array_equal(s0, sub) and np.array_equal(y0, y), f'{key} seed {seed}: test rows or labels differ between stores'
        return W, keep

    def stat(self, key, seed, metric):
        """(point value, value per bootstrap draw) of one fitted model of one seed; clean rows only if set."""
        k = (key, seed, metric)
        if k not in self.S:
            d = self.load(key, seed)
            W, keep = self.weights(key, seed, d['subject'], d['y'])
            yb = d['y'].astype(bool)
            if metric == 'f1':
                y, yn, p = yb & keep, ~yb & keep, d['pred_' + key[2]].astype(bool)
                tp, fp, fn = (y & p), (yn & p), (y & ~p)
                den = 2 * tp.sum() + fp.sum() + fn.sum()
                pt = 0.0 if den == 0 else 2 * tp.sum() / den
                TP, FP, FN = W[:, tp].sum(1, dtype=np.float64), W[:, fp].sum(1, dtype=np.float64), W[:, fn].sum(1, dtype=np.float64)
                D = 2 * TP + FP + FN
                self.S[k] = (float(pt), np.where(D > 0, 2 * TP / np.where(D > 0, D, 1), 0.0))
            else:
                s = d['score_' + key[2]][keep]
                pt = float(weighted_auc(yb[keep], s, np.ones((1, int(keep.sum()))))[0])
                self.S[k] = (pt, weighted_auc(yb[keep], s, W[:, keep]))
        return self.S[k]

    def cell(self, c, metric):
        D, pts = [], []
        for j, s in enumerate(self.seeds):
            pa, fa = self.stat(c['ka'][j], s, metric)
            pb, fb = self.stat(c['kb'][j], s, metric)
            if self.clean_exclude is None:
                tol = 1e-12 if metric == 'f1' else 1e-9
                assert abs(pa - c['a'][j]) < tol and abs(pb - c['b'][j]) < tol, f"store and unit rows disagree: {c['family']} {c['model']} q{c['q']} seed {s} {metric}"
            D.append(fa - fb); pts.append(pa - pb)
        return np.array(D), np.array(pts)

    def intervals(self, D):
        clu = D.mean(0)
        two = D[self.G, np.arange(R_BOOT)[:, None]].mean(1)
        return dict(clu_lo90=float(np.percentile(clu, 5)), clu_hi90=float(np.percentile(clu, 95)),
                    two_lo90=float(np.percentile(two, 5)), two_hi90=float(np.percentile(two, 95)))


def fam_verdict(p, lo, hi):
    return 'ahead' if (p < ALPHA and lo > 0) else 'behind' if (p < ALPHA and hi < 0) else 'not separated'


def group_rows(boot, T, Dmap, Pmap, keys, ratio, metric, extra):
    """Rows for groups of cells (a family, a family within one encoder, a family at one q): per seed the contrast is
    averaged over the cells of the group."""
    rows = []
    for key in keys:
        idx = keys[key]
        d = np.mean([Pmap[i] for i in idx], axis=0)
        lo, hi, _ = nadeau_bengio(d, ratio)
        g = T.loc[idx]
        rows.append(dict(**extra(key), metric=metric, first=g['first'].iloc[0], second=g['second'].iloc[0], n_cells=len(idx), n_seeds=len(d),
                         mean_first=g.first_mean.mean(), mean_second=g.second_mean.mean(), mean_delta=d.mean(), sd_over_seeds=d.std(ddof=1),
                         wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                         **boot.intervals(np.mean([Dmap[i] for i in idx], axis=0)), nb_lo90=lo, nb_hi90=hi))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables
def analyse(arm):
    t00 = time.time()
    seeds = SEEDS[arm]
    U, G = load_units(seeds)
    T0, F = load_stored(seeds)
    cells_ok = cells_present(U, T0, F, seeds)
    pre = PREFIX[arm]
    ratio = float(U.n_test.mean() / U.n_train.mean())
    if arm != 'pooled20':
        keep = ['model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc', 'test_precision', 'test_recall', 'test_accuracy', 'n_pred_pos', 'collapse',
                'cv_f1', 'C', 'bw', 'bw_label', 'n_sv', 'offdiag_mean', 'gamma_scale', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig']
        U[[c for c in keep if c in U.columns]].sort_values(['model', 'q', 'seed', 'classifier']).to_csv(out(pre + 'all_results.csv'), index=False)
        edge_shares(U, arm).to_csv(out(pre + 'edge_shares.csv'), index=False)
        tuning_summary(U, G, arm).to_csv(out(pre + 'tuning_summary.csv'), index=False)
        grid_surface(G, arm).to_csv(out(pre + 'grid_surface.csv'), index=False)
        fold_check(U, T0, arm).to_csv(out(pre + 'fold_check.csv'), index=False)
        repro_check(U, T0, arm, seeds).to_csv(out(pre + 'repro_check.csv'), index=False)
    boot = Boot(seeds, cells_ok)
    bclean = None
    if arm == 'holdout':
        R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')
        seen = set()
        for m in MODELS:
            for s in SEEDS['disc']:
                seen.update(pd.read_parquet(R.data.model_path(m, s), columns=['subject_id']).subject_id.tolist())
        bclean = Boot(seeds, cells_ok, clean_exclude=np.array(sorted(seen)))
    Ts, CNTs, FLs, ELs, QLs, RDs, CLs = [], [], [], [], [], [], []
    for metric in METRICS:
        cells = build_cells(U, T0, F, seeds, metric, cells_ok)
        rows, Dmap, Pmap, Cmap = [], {}, {}, {}
        for i, c in enumerate(cells):
            d = c['a'] - c['b']
            D, pts = boot.cell(c, metric)
            Dmap[i], Pmap[i] = D, d
            if bclean is not None and metric == 'f1':
                Cmap[i] = bclean.cell(c, metric)
            lo, hi, _ = nadeau_bengio(d, ratio)
            rows.append(dict(metric=metric, band=c['band'], family=c['family'], headline=c['family'] in HEADLINE, model=c['model'], q=c['q'], first=c['first'], second=c['second'],
                             n_seeds=len(d), first_mean=c['a'].mean(), second_mean=c['b'].mean(), delta_mean=d.mean(), delta_sd=d.std(ddof=1),
                             wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                             p_signflip_two_sided=signflip_two(d), p_t=t_p(d), **boot.intervals(D), nb_lo90=lo, nb_hi90=hi, picks=c['picks']))
        T = pd.DataFrame(rows)
        T['p_holm_family'] = T.groupby('family').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
        T['p_t_holm_family'] = T.groupby('family').p_t.transform(lambda s: holm(s.to_numpy()))
        T['verdict_raw'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
        T['verdict_holm'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_family)]
        T['verdict_t_holm'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_t_holm_family)]
        Ts.append(T)
        for fam, g in T.groupby('family', sort=False):
            r = dict(metric=metric, band=BAND_OF[fam], family=fam, headline=fam in HEADLINE, n_cells=len(g), n_seeds=len(seeds), mean_first=g.first_mean.mean(), mean_second=g.second_mean.mean(),
                     mean_delta=g.delta_mean.mean(), positive=int((g.delta_mean > 0).sum()), negative=int((g.delta_mean < 0).sum()), zero=int((g.delta_mean == 0).sum()))
            for colv, tag in (('verdict_raw', 'raw'), ('verdict_holm', 'holm_family'), ('verdict_t_holm', 't_holm_family')):
                r[f'ahead_{tag}'] = int((g[colv] == 'ahead').sum()); r[f'behind_{tag}'] = int((g[colv] == 'behind').sum())
            r.update(two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()), min_p_raw=g.p_signflip_two_sided.min(),
                     min_p_holm_family=g.p_holm_family.min(), floor_p_holm_family=min(1.0, len(g) * 2.0 / 2 ** len(seeds)))
            CNTs.append(r)
        # family level: the test with power (per seed the contrast is averaged over the cells of the family)
        fam_idx = {fam: list(g.index) for fam, g in T.groupby('family', sort=False)}
        FL = group_rows(boot, T, Dmap, Pmap, fam_idx, ratio, metric, lambda fam: dict(band=BAND_OF[fam], family=fam, headline=fam in HEADLINE))
        FL['p_holm'] = FL.groupby('band').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
        FL['verdict'] = [fam_verdict(p, lo, hi) for p, lo, hi in zip(FL.p_holm, FL.two_lo90, FL.two_hi90)]
        FL['level_within_0.01'] = [bool((v == 'not separated') and lo > -LEVEL and hi < LEVEL) if metric == 'f1' else '' for v, lo, hi in zip(FL.verdict, FL.two_lo90, FL.two_hi90)]
        # the same family within each encoder (a lead needs every encoder), Holm over the families of the band inside the encoder
        enc_idx = {(fam, m): list(g.index) for (fam, m), g in T.groupby(['family', 'model'], sort=False)}
        EL = group_rows(boot, T, Dmap, Pmap, enc_idx, ratio, metric, lambda k: dict(band=BAND_OF[k[0]], family=k[0], headline=k[0] in HEADLINE, model=k[1]))
        EL['p_holm'] = EL.groupby(['band', 'model']).p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
        EL['verdict'] = [fam_verdict(p, lo, hi) for p, lo, hi in zip(EL.p_holm, EL.two_lo90, EL.two_hi90)]
        # the same family at each qubit count (descriptive: no correction, no verdict)
        q_idx = {(fam, int(q)): list(g.index) for (fam, q), g in T.groupby(['family', 'q'], sort=False)}
        QL = group_rows(boot, T, Dmap, Pmap, q_idx, ratio, metric, lambda k: dict(band=BAND_OF[k[0]], family=k[0], headline=k[0] in HEADLINE, q=k[1]))
        npos = EL[EL.mean_delta > 0].groupby('family').size()
        nneg = EL[EL.mean_delta < 0].groupby('family').size()
        FL['encoders'] = [int(EL[EL.family == f].shape[0]) for f in FL.family]
        FL['encoders_positive'] = [int(npos.get(f, 0)) for f in FL.family]
        FL['encoders_negative'] = [int(nneg.get(f, 0)) for f in FL.family]
        FLs.append(FL); ELs.append(EL); QLs.append(QL)
        V = FL.set_index('family')
        for comparator, f_c1, f_t in READ:
            for fam, qm in ((f_c1, 'two repetitions, C = 1, beta = 1'), (f_t, 'two repetitions, C and beta by inner CV')):
                r = V.loc[fam]
                every = bool(r.encoders_positive == r.encoders)
                word = ('lead' if every else 'ahead on average, not in every encoder') if r.verdict == 'ahead' else 'trail' if r.verdict == 'behind' else 'tie'
                RDs.append(dict(seeds_set=arm, metric=metric, comparator=comparator, two_repetition_model=qm, family=fam, n_cells=r.n_cells,
                                mean_two_repetition=r.mean_first, mean_comparator=r.mean_second, mean_delta=r.mean_delta, two_lo90=r.two_lo90, two_hi90=r.two_hi90,
                                wins=r.wins, losses=r.losses, p_signflip_two_sided=r.p_signflip_two_sided, p_holm=r.p_holm, verdict=r.verdict,
                                level_within_0_01=r['level_within_0.01'], encoders_positive=r.encoders_positive, encoders_negative=r.encoders_negative, word=word,
                                role=('primary' if metric == 'f1' else 'secondary (AUC)') if arm != 'pooled20' else 'pooled, secondary'))
        if Cmap:
            for fam, idx in fam_idx.items():
                d = np.mean([Cmap[i][1] for i in idx], axis=0)
                CLs.append(dict(metric=metric, band=BAND_OF[fam], family=fam, headline=fam in HEADLINE, n_cells=len(idx), mean_delta_clean=d.mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                **bclean.intervals(np.mean([Cmap[i][0] for i in idx], axis=0)), mean_delta_all_rows=float(V.loc[fam, 'mean_delta']),
                                clean_test_rows=bclean.n_clean_rows, all_test_rows=bclean.n_rows))
        print(f'{arm} {metric}: done, {len(boot.subj)} test patients resampled, {time.time() - t00:.0f}s', flush=True)
    T, CNT, FL, EL, QL, RD = pd.concat(Ts, ignore_index=True), pd.DataFrame(CNTs), pd.concat(FLs, ignore_index=True), pd.concat(ELs, ignore_index=True), pd.concat(QLs, ignore_index=True), pd.DataFrame(RDs)
    T.to_csv(out(pre + 'cells.csv'), index=False)
    CNT.to_csv(out(pre + 'counts.csv'), index=False)
    FL.to_csv(out(pre + 'family_level.csv'), index=False)
    EL.to_csv(out(pre + 'encoder_level.csv'), index=False)
    QL.to_csv(out(pre + 'q_level.csv'), index=False)
    RD.to_csv(out(pre + 'reading.csv'), index=False)
    if CLs:
        pd.DataFrame(CLs).to_csv(out('clean_subset.csv'), index=False)
    write_summary(arm, FL, EL, QL, CNT, RD)


def write_summary(arm, FL, EL, QL, CNT, RD):
    f4, fp = '{:+.4f}', '{:.4f}'
    L = [f'# Two-repetition feature map on the band cells: {arm}, seeds {SEEDS[arm][0]} to {SEEDS[arm][-1]} (generated by analyze.py, aggregates only)', '',
         f'Difference = first model minus second, paired by seed, averaged over the cells. Interval = two-level patient-cluster bootstrap, 90 percent, {R_BOOT} resamples. '
         'Holm over the families of a band (B: 6, C: 6, R: 2, O: 4, S: 3). Verdict: Holm-adjusted p below 0.05 and the interval excluding zero on the same side.', '',
         '## Reading (RUNBOOK section 6)', '']
    L += md(RD, ['metric', 'comparator', 'two_repetition_model', 'family', 'mean_two_repetition', 'mean_comparator', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses', 'p_holm', 'verdict',
                 'level_within_0_01', 'encoders_positive', 'word', 'role'],
            {'mean_two_repetition': fp, 'mean_comparator': fp, 'mean_delta': f4, 'two_lo90': f4, 'two_hi90': f4, 'p_holm': fp})
    for metric in METRICS:
        L += ['', f'## Family level, {metric}', '']
        L += md(FL[FL.metric == metric], ['band', 'family', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm',
                                          'two_lo90', 'two_hi90', 'nb_lo90', 'nb_hi90', 'verdict', 'level_within_0.01', 'encoders_positive', 'encoders_negative'],
                {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'two_lo90': f4, 'two_hi90': f4, 'nb_lo90': f4, 'nb_hi90': f4})
        L += ['', f'### Headline families within each encoder, {metric}', '']
        L += md(EL[(EL.metric == metric) & EL.headline], ['family', 'model', 'n_cells', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm', 'two_lo90', 'two_hi90', 'verdict'],
                {'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'two_lo90': f4, 'two_hi90': f4})
        L += ['', f'### Headline families at each qubit count, {metric} (descriptive: no correction, no verdict)', '']
        L += md(QL[(QL.metric == metric) & QL.headline], ['family', 'q', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'two_lo90', 'two_hi90'],
                {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'two_lo90': f4, 'two_hi90': f4})
        L += ['', f'### Cell counts, {metric}', '']
        L += md(CNT[CNT.metric == metric], ['family', 'n_cells', 'mean_delta', 'positive', 'negative', 'ahead_raw', 'behind_raw', 'ahead_holm_family', 'behind_holm_family',
                                            'ahead_t_holm_family', 'behind_t_holm_family', 'two90_above', 'two90_below', 'min_p_holm_family', 'floor_p_holm_family'],
                {'mean_delta': f4, 'min_p_holm_family': fp, 'floor_p_holm_family': fp})
    with open(out(PREFIX[arm] + 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:14]))


def freeze():
    fr = {'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': 'checksums of the discovery files; the hold-out, pooled and replication modes refuse to run if a file differs',
          'files': {f: md5(out(f)) for f in FREEZE_FILES}}
    with open(out('freeze.json'), 'w') as f:
        json.dump(fr, f, indent=1)
    print(json.dumps(fr, indent=1))


def check_freeze():
    assert os.path.exists(out('freeze.json')), 'no freeze.json: the discovery tables must be frozen (and committed) before the hold-out is read'
    fr = json.load(open(out('freeze.json')))
    for f, h in fr['files'].items():
        assert md5(out(f)) == h, f'{f} differs from the frozen discovery file'


def compare():
    A, H = pd.read_csv(out('cells.csv')), pd.read_csv(out('holdout_cells.csv'))
    FA, FH = pd.read_csv(out('family_level.csv')), pd.read_csv(out('holdout_family_level.csv'))
    keys = ['metric', 'family', 'model', 'q']
    M = A.merge(H, on=keys, suffixes=('_disc', '_hold'))
    assert len(M) == len(A) == len(H)
    rows = []
    for (metric, fam), g in M.groupby(['metric', 'family'], sort=False):
        n = len(g)
        need = int(np.ceil(27 / 33 * n))
        agree = int((g.verdict_holm_disc == g.verdict_holm_hold).sum())
        flips = int((((g.verdict_holm_disc == 'ahead') & (g.verdict_holm_hold == 'behind')) | ((g.verdict_holm_disc == 'behind') & (g.verdict_holm_hold == 'ahead'))).sum())
        fa = FA[(FA.metric == metric) & (FA.family == fam)].iloc[0]
        fh = FH[(FH.metric == metric) & (FH.family == fam)].iloc[0]
        r1, r2 = bool(agree >= need and flips == 0), bool(fa.verdict == fh.verdict)
        every = bool(fa.encoders_positive == fa.encoders and fh.encoders_positive == fh.encoders)
        if not (r1 and r2):
            word = f'not replicated: {fa.verdict} on seeds 0 to 9, {fh.verdict} on seeds 10 to 19'
        elif fa.verdict == 'ahead':
            word = 'lead' if every else 'ahead on average in both seed sets, not in every encoder'
        elif fa.verdict == 'behind':
            word = 'trail'
        else:
            word = 'tie'
        rows.append(dict(metric=metric, band=BAND_OF[fam], family=fam, headline=fam in HEADLINE, first=fa['first'], second=fa['second'], n_cells=n, holm_verdict_agree=agree, needed=need, flips=flips, R1=r1,
                         family_verdict_disc=fa.verdict, family_verdict_hold=fh.verdict, R2=r2, replicates=bool(r1 and r2), word=word,
                         mean_delta_disc=fa.mean_delta, two_lo90_disc=fa.two_lo90, two_hi90_disc=fa.two_hi90, p_holm_disc=fa.p_holm,
                         mean_delta_hold=fh.mean_delta, two_lo90_hold=fh.two_lo90, two_hi90_hold=fh.two_hi90, p_holm_hold=fh.p_holm,
                         level_within_0_01_disc=fa['level_within_0.01'], level_within_0_01_hold=fh['level_within_0.01'],
                         encoders_positive_disc=fa.encoders_positive, encoders_positive_hold=fh.encoders_positive,
                         same_sign_cells=int((np.sign(g.delta_mean_disc) == np.sign(g.delta_mean_hold)).sum()),
                         pearson_r_cell_deltas=float(np.corrcoef(g.delta_mean_disc, g.delta_mean_hold)[0, 1]) if n > 2 else np.nan,
                         ahead_raw_disc=int((g.verdict_raw_disc == 'ahead').sum()), ahead_raw_hold=int((g.verdict_raw_hold == 'ahead').sum()),
                         ahead_raw_both=int(((g.verdict_raw_disc == 'ahead') & (g.verdict_raw_hold == 'ahead')).sum()),
                         behind_raw_disc=int((g.verdict_raw_disc == 'behind').sum()), behind_raw_hold=int((g.verdict_raw_hold == 'behind').sum()),
                         behind_raw_both=int(((g.verdict_raw_disc == 'behind') & (g.verdict_raw_hold == 'behind')).sum())))
    REP = pd.DataFrame(rows)
    REP.to_csv(out('replication.csv'), index=False)
    AN = REP[REP.headline][['metric', 'family', 'first', 'second', 'family_verdict_disc', 'family_verdict_hold', 'R1', 'R2', 'replicates', 'word',
                            'mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc', 'p_holm_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_hold',
                            'level_within_0_01_disc', 'level_within_0_01_hold', 'encoders_positive_disc', 'encoders_positive_hold']].copy()
    AN.insert(1, 'role', np.where(AN.metric == 'f1', 'primary', 'secondary (AUC)'))
    AN.to_csv(out('answer.csv'), index=False)
    f4, fp = '{:+.4f}', '{:.4f}'
    num = {c: f4 for c in ['mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold']} | {'p_holm_disc': fp, 'p_holm_hold': fp}
    L = ['# Replication on seeds 10 to 19 (generated by analyze.py compare, aggregates only)', '', '## Answer (headline families)', '']
    L += md(AN, ['metric', 'role', 'family', 'first', 'second', 'mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc', 'p_holm_disc', 'family_verdict_disc',
                 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_hold', 'family_verdict_hold', 'replicates', 'word'], num)
    L += ['', '## All families', '']
    L += md(REP, ['metric', 'band', 'family', 'n_cells', 'holm_verdict_agree', 'needed', 'flips', 'R1', 'family_verdict_disc', 'family_verdict_hold', 'R2', 'replicates', 'word', 'mean_delta_disc',
                  'two_lo90_disc', 'two_hi90_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_disc', 'p_holm_hold', 'same_sign_cells', 'pearson_r_cell_deltas'],
            num | {'pearson_r_cell_deltas': '{:.3f}'})
    with open(out('replication.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:16]))


if __name__ == '__main__':
    mode = sys.argv[1]
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    os.makedirs(OUT, exist_ok=True)
    if mode == 'disc':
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
