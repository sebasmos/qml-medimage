#!/usr/bin/env python
"""analyze.py: statistics of the tuned-quantum band experiment (RUNBOOK sections 2 to 7). Aggregates only are
written and printed. Per-row predictions are read from the private store on the cluster and written nowhere else.

  python analyze.py edge       seeds 0 to 9, train_only, base grids, inner-CV picks only: grid_decision.json
  python analyze.py disc       seeds 0 to 9: all_results, grid surface, edge shares, cells / counts / family / reading
  python analyze.py freeze     checksums of the discovery files -> freeze.json (commit and push before the next modes)
  python analyze.py holdout    seeds 10 to 19, same tables (prefix holdout_), clean subset, needs freeze.json
  python analyze.py pooled20   20 seeds pooled, secondary (prefix pooled20_), needs freeze.json
  python analyze.py compare    replication table, needs freeze.json

The small statistics (exact sign-flip p, Holm, verdict, t-test p, Nadeau-Bengio bound) are imported from
results/2026-11_bands_holm/analyze.py. The patient-cluster bootstrap follows the class Boot of that file (same
draws: RandomState(0), one multinomial draw of patient weights for all seeds, encoders and cells, seeds resampled
inside each draw); it is rewritten here only because the per-row store of this experiment has another layout and
because AUC is added.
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
WORK = os.environ.get('QTQ_WORK', '/orcd/pool/005/sebasmos/qtq_bands_tuned')
STORE = os.environ.get('QTQ_STORE', '/orcd/pool/005/sebasmos/data_private/bands_tunedq')
OUT = os.environ.get('QTQ_OUT', HERE)
PARTIAL = os.environ.get('QTQ_PARTIAL', '')            # smoke only: 'a,b;c,d' = discovery seeds ; hold-out seeds

PREPS = ['train_only', 'transductive']
METRICS = ['f1', 'auc']
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
C_GRID = [0.01, 0.1, 1, 10, 100]
BETA = {'base': [0.25, 0.5, 1.0, 2.0], 'ext': [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]}
GAMMA_FIXED = {'base': [0.01, 0.1, 1.0], 'ext': [0.0001, 0.001, 0.01, 0.1, 1.0]}     # plus 'scale', a number per unit
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
CELL_CLF = ['q_tuned_base', 'q_tuned_ext', 'q_C1_b1', 'q_C1_b0.25', 'rbf_tuned_base', 'rbf_tuned_ext'] + ['pca:' + c for c in BC]
SEEDS = {'disc': list(range(10)), 'holdout': list(range(10, 20)), 'pooled20': list(range(20))}
if PARTIAL:
    _a, _b = [[int(x) for x in s.split(',')] for s in PARTIAL.split(';')]
    SEEDS = {'disc': _a, 'holdout': _b, 'pooled20': _a + _b}
PREFIX = {'disc': '', 'holdout': 'holdout_', 'pooled20': 'pooled20_'}
BC6 = [(m, q) for m in ('medsiglip-v2', 'rad-dino') for q in (4, 8, 16)]
HEADLINE = ['T-rbf', 'T-pool', 'D-b1']
R_BOOT = 2000
ALPHA = 0.05
LEVEL = 0.01
FREEZE_FILES = ['grid_decision.json', 'all_results.csv', 'edge_shares.csv', 'cells.csv', 'counts.csv', 'family_level.csv', 'reading.csv']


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
    """Unit rows of the given seeds only (files of other seeds are not opened)."""
    rows, full, grid = [], [], []
    for prep in PREPS:
        for f in sorted(glob.glob(os.path.join(WORK, 'units', prep, '*_q*_s*.csv'))):
            if int(re.search(r'_s(\d+)\.csv$', f).group(1)) in seeds:
                rows.append(pd.read_csv(f))
                grid.append(pd.read_csv(f.replace(os.sep + 'units' + os.sep, os.sep + 'grid' + os.sep)))
    for f in sorted(glob.glob(os.path.join(WORK, 'units', 'full', '*_s*.csv'))):
        if int(re.search(r'_s(\d+)\.csv$', f).group(1)) in seeds:
            full.append(pd.read_csv(f))
    U, F, G = pd.concat(rows, ignore_index=True), pd.concat(full, ignore_index=True), pd.concat(grid, ignore_index=True)
    assert not U.duplicated(['prep', 'model', 'q', 'seed', 'classifier']).any() and not F.duplicated(['model', 'seed', 'classifier']).any()
    if not PARTIAL:
        for prep in PREPS:
            n = U[U.prep == prep].groupby(['model', 'q']).seed.nunique()
            assert len(n) == 33 and (n == len(seeds)).all(), f'{prep}: cell units incomplete: {len(n)} cells, seeds per cell {sorted(set(n))}'
        assert (U.groupby(['prep', 'model', 'q', 'seed']).classifier.apply(lambda s: sorted(s) == sorted(CELL_CLF))).all(), 'a unit lacks a model row'
        n = F.groupby('model').seed.nunique()
        assert len(n) == 3 and (n == len(seeds)).all(), f'full-embedding units incomplete: {dict(n)}'
        assert (F.groupby(['model', 'seed']).classifier.count() == 5).all()
    return U, F, G


def cells_present(U, F, seeds):
    """(model, q) cells to analyse: all 33, or in a smoke run those with every seed in both arms and full rows."""
    if not PARTIAL:
        return [(m, q) for m in MODELS for q in QS]
    keep = []
    for (m, q), g in U.groupby(['model', 'q']):
        ok = all(set(seeds) <= set(g[g.prep == p].seed) for p in PREPS) and set(seeds) <= set(F[F.model == m].seed)
        if ok:
            keep.append((m, int(q)))
    return keep


def fold_check(U, tag):
    g = U.groupby(['model', 'seed'])
    fc = g.agg(model_rows=('fold_sig', 'size'), fold_signatures=('fold_sig', 'nunique'), cpu_types=('cpu', 'nunique'), hosts=('host', 'nunique'),
               repeated_patient_rows=('train_rows_repeated_patient', 'max')).reset_index()
    s = fc.groupby('model').agg(seeds=('seed', 'nunique'), model_rows=('model_rows', 'sum'), max_fold_signatures_per_seed=('fold_signatures', 'max'),
                                max_cpu_types_per_seed=('cpu_types', 'max'), max_hosts_per_seed=('hosts', 'max'),
                                max_repeated_patient_rows=('repeated_patient_rows', 'max')).reset_index()
    s.insert(0, 'seeds_set', tag)
    s['cpu_types_overall'] = U.cpu.nunique()
    assert (fc.fold_signatures == 1).all(), 'the outer test rows or the inner folds differ between units of one (encoder, seed)'
    assert (fc.repeated_patient_rows == 0).all(), 'a training split holds two rows of one patient: the inner folds would need grouping'
    return s


# ----------------------------------------------------------------------------- edge shares and the grid decision
def edge_shares(U, tag):
    rows = []
    for prep in PREPS:
        for grid in ('base', 'ext'):
            for arm, clf in (('quantum', f'q_tuned_{grid}'), ('rbf', f'rbf_tuned_{grid}')):
                g = U[(U.prep == prep) & (U.classifier == clf)]
                n = len(g)
                C, bw = g.C.to_numpy(float), g.bw.to_numpy(float)
                if arm == 'quantum':
                    lo, hi = np.full(n, min(BETA[grid])), np.full(n, max(BETA[grid]))
                else:
                    gs = g.gamma_scale.to_numpy(float)
                    lo, hi = np.minimum(gs, min(GAMMA_FIXED[grid])), np.maximum(gs, max(GAMMA_FIXED[grid]))
                for axis, side, hit, val in (('C', 'low', np.isclose(C, min(C_GRID)), str(min(C_GRID))), ('C', 'high', np.isclose(C, max(C_GRID)), str(max(C_GRID))),
                                             ('bandwidth', 'low', np.isclose(bw, lo, rtol=1e-12, atol=0), f'{lo.min():g}' if arm == 'quantum' else f'min(scale, {min(GAMMA_FIXED[grid]):g})'),
                                             ('bandwidth', 'high', np.isclose(bw, hi, rtol=1e-12, atol=0), f'{hi.max():g}' if arm == 'quantum' else f'max(scale, {max(GAMMA_FIXED[grid]):g})')):
                    rows.append(dict(seeds_set=tag, prep=prep, arm=arm, grid=grid, grid_points=len(C_GRID) * (len(BETA[grid]) if arm == 'quantum' else len(GAMMA_FIXED[grid]) + 1),
                                     axis=axis, side=side, edge_value=val, units=n, picks_on_edge=int(hit.sum()), share=float(hit.mean())))
    return pd.DataFrame(rows)


def decide(U):
    """RUNBOOK section 2: decided on seeds 0 to 9, train_only, base grids, from inner-CV picks only."""
    E = edge_shares(U, 'disc')
    e = E[(E.prep == 'train_only') & (E.grid == 'base')]
    dec = {'decided_on': 'seeds 0 to 9, train_only, base grids, inner-CV picks only (no test metric, no hold-out file)', 'threshold': 0.5}
    stage2 = []
    for arm in ('quantum', 'rbf'):
        ea = e[e.arm == arm]
        fired = [(r.axis, r.side) for r in ea.itertuples() if r.share > 0.5]
        dec[arm] = {'shares': {f'{r.axis}_{r.side}': round(r.share, 4) for r in ea.itertuples()}, 'units': int(ea.units.iloc[0]),
                    'fired': [f'{a}_{s}' for a, s in fired], 'grid': 'ext' if ('bandwidth', 'low') in fired else 'base'}
        stage2 += [f'{arm}:{a}_{s}' for a, s in fired if (a, s) != ('bandwidth', 'low')]
    dec['second_pass_needed'] = stage2
    return dec, E


def load_decision():
    with open(out('grid_decision.json')) as f:
        dec = json.load(f)
    assert PARTIAL or not dec['second_pass_needed'], f'the edge rule fired on a side that is not precomputed: {dec["second_pass_needed"]}'
    return dec


def tuning_summary(U, G, tag):
    rows = []
    for prep in PREPS:
        for clf in ('q_tuned_base', 'q_tuned_ext', 'rbf_tuned_base', 'rbf_tuned_ext'):
            g = U[(U.prep == prep) & (U.classifier == clf)]
            base = dict(seeds_set=tag, prep=prep, classifier=clf, units=len(g))
            for v, c in g.C.value_counts().sort_index().items():
                rows.append(dict(**base, item='pick_C', value=f'{v:g}', count=int(c), share=c / len(g)))
            for v, c in g.bw_label.astype(str).value_counts().items():
                rows.append(dict(**base, item='pick_bandwidth', value=v, count=int(c), share=c / len(g)))
            rows.append(dict(**base, item='mean_cv_f1', value=f'{g.cv_f1.mean():.4f}'))
            rows.append(dict(**base, item='mean_test_f1', value=f'{g.test_f1.mean():.4f}'))
            rows.append(dict(**base, item='cv_minus_test_f1', value=f'{(g.cv_f1 - g.test_f1).mean():.4f}'))
            rows.append(dict(**base, item='collapsed_fits', value=str(int(g.collapse.sum()))))
            if clf.endswith('_ext'):
                b = U[(U.prep == prep) & (U.classifier == clf.replace('_ext', '_base'))].set_index(['model', 'q', 'seed'])
                e = g.set_index(['model', 'q', 'seed']).loc[b.index]
                diff = ~(np.isclose(e.C, b.C) & np.isclose(e.bw, b.bw))
                rows.append(dict(**base, item='units_where_the_extension_changes_the_pick', value=str(int(diff.sum())), count=int(diff.sum()), share=float(diff.mean())))
        # where the test-optimal grid point lies (quantum arm; descriptive, never used for selection)
        q = G[(G.prep == prep) & (G.arm == 'quantum') & (G.in_base == 1)]
        if len(q):
            best = q.groupby(['model', 'q', 'seed']).test_f1.max()
            picked = U[(U.prep == prep) & (U.classifier == 'q_tuned_base')].set_index(['model', 'q', 'seed']).test_f1
            reg = best.to_numpy() - picked.loc[best.index].to_numpy()
            rows.append(dict(seeds_set=tag, prep=prep, classifier='q_tuned_base', units=len(best), item='mean_test_f1_lost_to_the_best_grid_point_in_hindsight', value=f'{reg.mean():.4f}'))
    return pd.DataFrame(rows)


def grid_surface(G, tag):
    g = G.copy()
    g['bw_label'] = g.bw_label.astype(str)
    s = g.groupby(['prep', 'model', 'q', 'arm', 'in_base', 'C', 'bw_label']).agg(seeds=('seed', 'nunique'), mean_bw=('bw', 'mean'), mean_cv_f1=('cv_f1', 'mean'),
                                                                               mean_test_f1=('test_f1', 'mean'), mean_test_auc=('test_auc', 'mean')).reset_index()
    s.insert(0, 'seeds_set', tag)
    return s


# ----------------------------------------------------------------------------- contrasts
def family_defs(QT, RT):
    all33 = None
    return [('T-rbf', QT, RT, all33), ('T-pool', QT, 'best:pool', all33), ('D-b1', QT, 'q_C1_b1', all33),
            ('T-pca', QT, 'best:pca', all33), ('T-full', QT, 'best:full', all33), ('D-b025', QT, 'q_C1_b0.25', all33),
            ('U-rbf', 'q_C1_b1', RT, all33), ('U-pool', 'q_C1_b1', 'best:pool', all33),
            ('U025-rbf', 'q_C1_b0.25', RT, all33), ('U025-pool', 'q_C1_b0.25', 'best:pool', all33),
            ('Tb-rbf', 'q_tuned_base', 'rbf_tuned_base', all33),
            ('T-pool-6', QT, 'best:pool', BC6), ('U-pool-6', 'q_C1_b1', 'best:pool', BC6)]


def build_cells(U, F, seeds, prep, metric, fams, cells_ok):
    col = 'test_' + metric
    Up = U[U.prep == prep]
    val = Up.set_index(['model', 'q', 'seed', 'classifier'])[[col, 'cv_f1']].sort_index()
    fval = F.set_index(['model', 'seed', 'classifier'])[[col, 'cv_f1']].sort_index()
    best, picks = {}, {}
    for (m, q) in cells_ok:
        for s in seeds:
            cand = {'pca': [(float(val.loc[(m, q, s, 'pca:' + c), 'cv_f1']), ('cell', f'{m}_q{q}', 'pca:' + c)) for c in BC],
                    'full': [(float(fval.loc[(m, s, 'full:' + c), 'cv_f1']), ('full', m, 'full:' + c)) for c in BC]}
            cand['pool'] = cand['pca'] + cand['full']                       # PCA before full, then the classifier order
            for k, lst in cand.items():
                best[(k, m, q, s)] = lst[int(np.argmax([c[0] for c in lst]))][1]
    cells = []
    for fam, a, b, subset in fams:
        for (m, q) in cells_ok:
            if subset is not None and (m, q) not in subset:
                continue
            ka, kb = [], []
            for s in seeds:
                for spec, kk in ((a, ka), (b, kb)):
                    kk.append(best[(spec[5:], m, q, s)] if spec.startswith('best:') else ('cell', f'{m}_q{q}', spec))

            def v(k, s):
                return float(fval.loc[(k[1], s, k[2]), col]) if k[0] == 'full' else float(val.loc[(m, q, s, k[2]), col])
            pk = ''
            if b.startswith('best:'):
                pc = pd.Series([k[2] for k in kb]).value_counts()
                pk = ' '.join(f'{k}={n}' for k, n in pc.items())
            cells.append(dict(family=fam, model=m, q=q, first=a, second=b, ka=ka, kb=kb, picks=pk,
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
    def __init__(self, seeds, prep, cells_ok, clean_exclude=None):
        self.seeds, self.prep = seeds, prep
        self.npz, self.W, self.S = {}, {}, {}
        subj = set()
        for m in sorted({m for m, _ in cells_ok}):
            q = [q for mm, q in cells_ok if mm == m][0]
            for s in seeds:
                subj.update(np.load(os.path.join(STORE, prep, f'{m}_q{q}_s{s}.npz'))['subject'].tolist())
        self.subj = np.array(sorted(subj))
        rng = np.random.RandomState(0)
        n = len(self.subj)
        self.C = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(np.float32)
        self.G = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))
        self.clean_exclude = clean_exclude
        self.n_clean_rows, self.n_rows = 0, 0

    def load(self, key, seed):
        kind, name, _ = key
        k = (kind, name, seed)
        if k not in self.npz:
            self.npz[k] = dict(np.load(os.path.join(STORE, 'full' if kind == 'full' else self.prep, f'{name}_s{seed}.npz')))
        return self.npz[k]

    def weights(self, key, seed, sub):
        enc = key[1] if key[0] == 'full' else key[1].rsplit('_q', 1)[0]
        k = (enc, seed)
        if k not in self.W:
            pos = np.searchsorted(self.subj, sub)
            assert np.array_equal(self.subj[pos], sub)
            keep = np.ones(len(sub), bool) if self.clean_exclude is None else ~np.isin(sub, self.clean_exclude)
            self.W[k] = (sub, self.C[:, pos], keep)
            self.n_rows += len(sub); self.n_clean_rows += int(keep.sum())
        s0, W, keep = self.W[k]
        assert np.array_equal(s0, sub), f'{key} seed {seed}: test rows differ between stores'
        return W, keep

    def stat(self, key, seed, metric):
        """(point value, value per bootstrap draw) of one fitted model of one seed; clean rows only if set."""
        k = (key, seed, metric)
        if k not in self.S:
            d = self.load(key, seed)
            W, keep = self.weights(key, seed, d['subject'])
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


def reading_label(vu, vt, vd):
    if vt == 'ahead':
        return 'tuning opens a lead' if vu != 'ahead' else 'lead, already there without tuning'
    if vt == 'not separated':
        return {'behind': 'tuning closes the gap', 'not separated': 'tuning changes nothing: level before and after', 'ahead': 'tuning loses a lead'}[vu]
    if vu == 'behind':
        return 'gap stays open' + (' (narrowed)' if vd == 'ahead' else '')
    return 'tuned quantum arm behind where the untuned one was not'


# ----------------------------------------------------------------------------- tables
def analyse(arm):
    t00 = time.time()
    seeds = SEEDS[arm]
    U, F, G = load_units(seeds)
    dec = load_decision()
    QT, RT = f"q_tuned_{dec['quantum']['grid']}", f"rbf_tuned_{dec['rbf']['grid']}"
    fams = family_defs(QT, RT)
    cells_ok = cells_present(U, F, seeds)
    pre = PREFIX[arm]
    ratio = float(U.n_test.mean() / U.n_train.mean())
    if arm != 'pooled20':
        keep = ['prep', 'model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc', 'test_precision', 'test_recall', 'test_accuracy', 'n_pred_pos', 'collapse',
                'cv_f1', 'C', 'bw', 'bw_label', 'hyperparams', 'n_sv', 'gamma_scale', 'test_abs_angle_max', 'test_frac_outside_unit', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig']
        A = pd.concat([U[[c for c in keep if c in U.columns]], F[[c for c in keep if c in F.columns]]], ignore_index=True)
        A.sort_values(['prep', 'model', 'q', 'seed', 'classifier']).to_csv(out(pre + 'all_results.csv'), index=False)
        edge_shares(U, arm).to_csv(out(pre + 'edge_shares.csv'), index=False)
        tuning_summary(U, G, arm).to_csv(out(pre + 'tuning_summary.csv'), index=False)
        grid_surface(G, arm).to_csv(out(pre + 'grid_surface.csv'), index=False)
        fc = fold_check(U, arm)
        fc.to_csv(out(pre + 'fold_check.csv'), index=False)
        repro_check(U, F, arm).to_csv(out(pre + 'repro_check.csv'), index=False)
    Ts, CNTs, FLs, RDs, CLs = [], [], [], [], []
    for prep in PREPS:
        boot = Boot(seeds, prep, cells_ok)
        bclean = None
        if arm == 'holdout':
            R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')
            seen = set()
            for m in MODELS:
                for s in range(10):
                    seen.update(pd.read_parquet(R.data.model_path(m, s), columns=['subject_id']).subject_id.tolist())
            bclean = Boot(seeds, prep, cells_ok, clean_exclude=np.array(sorted(seen)))
        for metric in METRICS:
            cells = build_cells(U, F, seeds, prep, metric, fams, cells_ok)
            rows, Dfam, Pfam, Cfam = [], {}, {}, {}
            for c in cells:
                d = c['a'] - c['b']
                D, pts = boot.cell(c, metric)
                Dfam.setdefault(c['family'], []).append(D); Pfam.setdefault(c['family'], []).append(d)
                if bclean is not None and metric == 'f1':
                    Cfam.setdefault(c['family'], []).append(bclean.cell(c, metric))
                lo, hi, pnb = nadeau_bengio(d, ratio)
                rows.append(dict(prep=prep, metric=metric, family=c['family'], headline=c['family'] in HEADLINE, model=c['model'], q=c['q'], first=c['first'], second=c['second'],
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
                r = dict(prep=prep, metric=metric, family=fam, headline=fam in HEADLINE, n_cells=len(g), n_seeds=len(seeds), mean_first=g.first_mean.mean(), mean_second=g.second_mean.mean(),
                         mean_delta=g.delta_mean.mean(), positive=int((g.delta_mean > 0).sum()), negative=int((g.delta_mean < 0).sum()), zero=int((g.delta_mean == 0).sum()))
                for colv, tag in (('verdict_raw', 'raw'), ('verdict_holm', 'holm_family'), ('verdict_t_holm', 't_holm_family')):
                    r[f'ahead_{tag}'] = int((g[colv] == 'ahead').sum()); r[f'behind_{tag}'] = int((g[colv] == 'behind').sum())
                r.update(two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()), min_p_raw=g.p_signflip_two_sided.min(),
                         min_p_holm_family=g.p_holm_family.min(), floor_p_holm_family=min(1.0, len(g) * 2.0 / 2 ** len(seeds)))
                CNTs.append(r)
            fl = []
            for fam in Dfam:
                d = np.mean(Pfam[fam], axis=0)
                lo, hi, pnb = nadeau_bengio(d, ratio)
                g = T[T.family == fam]
                fl.append(dict(prep=prep, metric=metric, family=fam, headline=fam in HEADLINE, first=g['first'].iloc[0], second=g['second'].iloc[0], n_cells=len(g), n_seeds=len(d),
                               mean_first=g.first_mean.mean(), mean_second=g.second_mean.mean(), mean_delta=d.mean(), sd_over_seeds=d.std(ddof=1),
                               wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                               **boot.intervals(np.mean(Dfam[fam], axis=0)), nb_lo90=lo, nb_hi90=hi))
            FL = pd.DataFrame(fl)
            FL['p_holm'] = FL.groupby('headline').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
            FL['verdict'] = ['ahead' if (p < ALPHA and lo > 0) else 'behind' if (p < ALPHA and hi < 0) else 'not separated' for p, lo, hi in zip(FL.p_holm, FL.two_lo90, FL.two_hi90)]
            FL['level_within_0.01'] = [(v == 'not separated') and lo > -LEVEL and hi < LEVEL if metric == 'f1' else '' for v, lo, hi in zip(FL.verdict, FL.two_lo90, FL.two_hi90)]
            FLs.append(FL)
            V = FL.set_index('family')
            for ref, dfam, pfx in (('q_C1_b1', 'D-b1', 'U'), ('q_C1_b0.25', 'D-b025', 'U025')):
                for K, kname in (('rbf', 'tuned RBF SVM, same PCA features'), ('pool', 'best classical, pooled (10 tuned candidates)')):
                    u, t, dd = V.loc[f'{pfx}-{K}'], V.loc[f'T-{K}'], V.loc[dfam]
                    RDs.append(dict(seeds_set=arm, prep=prep, metric=metric, untuned_reference=ref, comparator=kname,
                                    untuned_minus_comparator=u.mean_delta, untuned_lo90=u.two_lo90, untuned_hi90=u.two_hi90, untuned_verdict=u.verdict,
                                    tuned_minus_comparator=t.mean_delta, tuned_lo90=t.two_lo90, tuned_hi90=t.two_hi90, tuned_p_holm=t.p_holm, tuned_verdict=t.verdict,
                                    tuned_level_within_0_01=t['level_within_0.01'],
                                    tuned_minus_untuned=dd.mean_delta, tuning_lo90=dd.two_lo90, tuning_hi90=dd.two_hi90, tuning_p_holm=dd.p_holm, tuning_verdict=dd.verdict,
                                    reading=reading_label(u.verdict, t.verdict, dd.verdict),
                                    role=('primary' if (prep == 'train_only' and metric == 'f1' and ref == 'q_C1_b1') else 'sensitivity') if arm != 'pooled20' else 'pooled, secondary'))
            if Cfam:
                for fam, lst in Cfam.items():
                    d = np.mean([p for _, p in lst], axis=0)
                    CLs.append(dict(prep=prep, metric=metric, family=fam, headline=fam in HEADLINE, n_cells=len(lst), mean_delta_clean=d.mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                    **bclean.intervals(np.mean([D for D, _ in lst], axis=0)), mean_delta_all_rows=float(V.loc[fam, 'mean_delta']),
                                    clean_test_rows=bclean.n_clean_rows, all_test_rows=bclean.n_rows))
        print(f'{arm} {prep}: done, {len(boot.subj)} test patients resampled, {time.time() - t00:.0f}s', flush=True)
    T, CNT, FL, RD = pd.concat(Ts, ignore_index=True), pd.DataFrame(CNTs), pd.concat(FLs, ignore_index=True), pd.DataFrame(RDs)
    T.to_csv(out(pre + 'cells.csv'), index=False)
    CNT.to_csv(out(pre + 'counts.csv'), index=False)
    FL.to_csv(out(pre + 'family_level.csv'), index=False)
    RD.to_csv(out(pre + 'reading.csv'), index=False)
    if CLs:
        pd.DataFrame(CLs).to_csv(out('clean_subset.csv'), index=False)
    write_summary(arm, dec, FL, CNT, RD)


def repro_check(U, F, arm):
    """Transductive arm against the refit parts of the band folders (band-table models, same seeds)."""
    rows = []
    src = {'disc': ('2026-11_bands_holm/refit_rerun_v2/all_results.csv', '2026-11_bands_holm/refit_best_classical/all_results.csv'),
           'holdout': ('2026-11_bands_holdout/rerun_v2_holdout/all_results.csv', '2026-11_bands_holdout/best_classical_holdout/all_results_classical.csv')}[arm]
    rr = pd.read_csv(os.path.join(RESULTS, src[0]))
    cl = pd.read_csv(os.path.join(RESULTS, src[1]))
    Ut = U[U.prep == 'transductive']
    for mine, theirs in (('q_C1_b1', 'qsvm_bal'), ('q_C1_b0.25', 'qsvm_bal_b0.25'), ('rbf_tuned_base', 'svm_rbf_cv')):
        a = Ut[Ut.classifier == mine].set_index(['model', 'q', 'seed']).test_f1
        b = rr[rr.classifier == theirs].set_index(['model', 'q', 'seed']).test_f1
        idx = a.index.intersection(b.index)
        d = (a.loc[idx] - b.loc[idx]).abs()
        rows.append(dict(seeds_set=arm, this_run=mine, band_refit=theirs, rows_compared=len(idx), rows_differing=int((d > 1e-12).sum()), max_abs_diff_f1=float(d.max()) if len(idx) else np.nan,
                         mean_this_run=float(a.loc[idx].mean()) if len(idx) else np.nan, mean_band_refit=float(b.loc[idx].mean()) if len(idx) else np.nan))
    cl = cl[cl.featureset.isin(['pca', 'full'])].copy()
    cl['model'] = cl.model.replace({'medsiglip-448-v2': 'medsiglip-v2'})
    for fs in ('pca', 'full'):
        for c in BC:
            if fs == 'pca':
                a = Ut[Ut.classifier == 'pca:' + c].assign(q=lambda x: x.q.astype(str)).set_index(['model', 'q', 'seed']).test_f1
                b = cl[(cl.featureset == 'pca') & (cl.classifier == c)].assign(q=lambda x: x.q.astype(str)).set_index(['model', 'q', 'seed']).test_f1
            else:
                a = F[F.classifier == 'full:' + c].set_index(['model', 'seed']).test_f1
                b = cl[(cl.featureset == 'full') & (cl.classifier == c)].set_index(['model', 'seed']).test_f1
            idx = a.index.intersection(b.index)
            d = (a.loc[idx] - b.loc[idx]).abs()
            rows.append(dict(seeds_set=arm, this_run=f'{fs}:{c}', band_refit=f'best classical {fs}:{c}', rows_compared=len(idx), rows_differing=int((d > 1e-12).sum()),
                             max_abs_diff_f1=float(d.max()) if len(idx) else np.nan, mean_this_run=float(a.loc[idx].mean()) if len(idx) else np.nan,
                             mean_band_refit=float(b.loc[idx].mean()) if len(idx) else np.nan))
    return pd.DataFrame(rows)


def write_summary(arm, dec, FL, CNT, RD):
    f4, fp = '{:+.4f}', '{:.4f}'
    L = [f'# Tuned quantum arm on the band cells: {arm}, seeds {SEEDS[arm][0]} to {SEEDS[arm][-1]} (generated by analyze.py, aggregates only)', '',
         f"Grids used: quantum `{dec['quantum']['grid']}`, RBF `{dec['rbf']['grid']}` (edge shares on seeds 0 to 9, train_only, base grids: "
         f"quantum {dec['quantum']['shares']}, RBF {dec['rbf']['shares']}). Difference = first model minus second. Interval = two-level patient-cluster bootstrap, 90 percent, {R_BOOT} resamples.", '',
         '## Reading (RUNBOOK section 5)', '']
    L += md(RD, ['prep', 'metric', 'untuned_reference', 'comparator', 'untuned_minus_comparator', 'untuned_verdict', 'tuned_minus_comparator', 'tuned_lo90', 'tuned_hi90', 'tuned_verdict',
                 'tuned_minus_untuned', 'tuning_lo90', 'tuning_hi90', 'tuning_verdict', 'reading', 'role'],
            {c: f4 for c in ['untuned_minus_comparator', 'tuned_minus_comparator', 'tuned_lo90', 'tuned_hi90', 'tuned_minus_untuned', 'tuning_lo90', 'tuning_hi90']})
    for prep in PREPS:
        for metric in METRICS:
            L += ['', f'## Family level, {prep}, {metric}', '']
            L += md(FL[(FL.prep == prep) & (FL.metric == metric)], ['family', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm',
                                                                     'two_lo90', 'two_hi90', 'nb_lo90', 'nb_hi90', 'verdict', 'level_within_0.01'],
                    {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'two_lo90': f4, 'two_hi90': f4, 'nb_lo90': f4, 'nb_hi90': f4})
            L += ['', f'### Cell counts, {prep}, {metric}', '']
            L += md(CNT[(CNT.prep == prep) & (CNT.metric == metric)], ['family', 'n_cells', 'mean_delta', 'positive', 'negative', 'ahead_raw', 'behind_raw', 'ahead_holm_family', 'behind_holm_family',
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
    RA, RH = pd.read_csv(out('reading.csv')), pd.read_csv(out('holdout_reading.csv'))
    keys = ['prep', 'metric', 'family', 'model', 'q']
    M = A.merge(H, on=keys, suffixes=('_disc', '_hold'))
    assert len(M) == len(A) == len(H)
    rows = []
    for (prep, metric, fam), g in M.groupby(['prep', 'metric', 'family'], sort=False):
        n = len(g)
        need = int(np.ceil(27 / 33 * n))
        agree = int((g.verdict_holm_disc == g.verdict_holm_hold).sum())
        flips = int((((g.verdict_holm_disc == 'ahead') & (g.verdict_holm_hold == 'behind')) | ((g.verdict_holm_disc == 'behind') & (g.verdict_holm_hold == 'ahead'))).sum())
        fa = FA[(FA.prep == prep) & (FA.metric == metric) & (FA.family == fam)].iloc[0]
        fh = FH[(FH.prep == prep) & (FH.metric == metric) & (FH.family == fam)].iloc[0]
        r1, r2 = bool(agree >= need and flips == 0), bool(fa.verdict == fh.verdict)
        rows.append(dict(prep=prep, metric=metric, family=fam, headline=fam in HEADLINE, n_cells=n, holm_verdict_agree=agree, needed=need, flips=flips, R1=r1,
                         family_verdict_disc=fa.verdict, family_verdict_hold=fh.verdict, R2=r2, replicates=bool(r1 and r2),
                         mean_delta_disc=fa.mean_delta, two_lo90_disc=fa.two_lo90, two_hi90_disc=fa.two_hi90, p_holm_disc=fa.p_holm,
                         mean_delta_hold=fh.mean_delta, two_lo90_hold=fh.two_lo90, two_hi90_hold=fh.two_hi90, p_holm_hold=fh.p_holm,
                         same_sign_cells=int((np.sign(g.delta_mean_disc) == np.sign(g.delta_mean_hold)).sum()),
                         pearson_r_cell_deltas=float(np.corrcoef(g.delta_mean_disc, g.delta_mean_hold)[0, 1]) if n > 2 else np.nan,
                         ahead_raw_disc=int((g.verdict_raw_disc == 'ahead').sum()), ahead_raw_hold=int((g.verdict_raw_hold == 'ahead').sum()),
                         ahead_raw_both=int(((g.verdict_raw_disc == 'ahead') & (g.verdict_raw_hold == 'ahead')).sum()),
                         behind_raw_disc=int((g.verdict_raw_disc == 'behind').sum()), behind_raw_hold=int((g.verdict_raw_hold == 'behind').sum()),
                         behind_raw_both=int(((g.verdict_raw_disc == 'behind') & (g.verdict_raw_hold == 'behind')).sum())))
    REP = pd.DataFrame(rows)
    REP.to_csv(out('replication.csv'), index=False)
    k = ['prep', 'metric', 'untuned_reference', 'comparator']
    RR = RA.merge(RH, on=k, suffixes=('_disc', '_hold'))[k + ['reading_disc', 'reading_hold', 'tuned_verdict_disc', 'tuned_verdict_hold', 'tuning_verdict_disc', 'tuning_verdict_hold', 'role_disc']]
    RR['same_reading'] = RR.reading_disc == RR.reading_hold
    ans = []
    for (prep, metric), g in REP[REP.headline].groupby(['prep', 'metric'], sort=False):
        ans.append(dict(prep=prep, metric=metric, headline_families=' '.join(g.family), R1_all=bool(g.R1.all()), R2_all=bool(g.R2.all()), answer_replicates=bool(g.replicates.all()),
                        verdicts_disc=' | '.join(g.family_verdict_disc), verdicts_hold=' | '.join(g.family_verdict_hold)))
    AN = pd.DataFrame(ans)
    AN.to_csv(out('replication_answer.csv'), index=False)
    RR.to_csv(out('replication_reading.csv'), index=False)
    f4, fp = '{:+.4f}', '{:.4f}'
    L = ['# Replication on seeds 10 to 19 (generated by analyze.py compare, aggregates only)', '', '## Answer (headline families T-rbf, T-pool, D-b1)', '']
    L += md(AN, list(AN.columns))
    L += ['', '## Readings side by side', '']
    L += md(RR, list(RR.columns))
    L += ['', '## Families', '']
    L += md(REP, ['prep', 'metric', 'family', 'n_cells', 'holm_verdict_agree', 'needed', 'flips', 'R1', 'family_verdict_disc', 'family_verdict_hold', 'R2', 'replicates', 'mean_delta_disc', 'two_lo90_disc',
                  'two_hi90_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_disc', 'p_holm_hold', 'same_sign_cells', 'pearson_r_cell_deltas'],
            {c: f4 for c in ['mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold']} | {'p_holm_disc': fp, 'p_holm_hold': fp, 'pearson_r_cell_deltas': '{:.3f}'})
    with open(out('replication.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:20]))


if __name__ == '__main__':
    mode = sys.argv[1]
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    os.makedirs(OUT, exist_ok=True)
    if mode == 'edge':
        U, F, G = load_units(SEEDS['disc'])
        fold_check(U, 'disc')
        dec, E = decide(U)
        with open(out('grid_decision.json'), 'w') as f:
            json.dump(dec, f, indent=1)
        print(json.dumps(dec, indent=1))
        if dec['second_pass_needed'] and not PARTIAL:
            print('SECOND PASS NEEDED before any confirmatory table (RUNBOOK section 2)')
            sys.exit(3)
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
