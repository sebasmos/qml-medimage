#!/usr/bin/env python
"""analyze.py: statistics of the wide-grid band experiment (RUNBOOK sections 3 to 5). Aggregates only are written
and printed. Per-row predictions are read from the private stores on the cluster and written nowhere else.

  python analyze.py          all tables for seeds 0 to 9, seeds 10 to 19 and the 20 pooled seeds, then summary.md

Small statistics (exact sign-flip p, Holm, t-test p) and the weighted AUC are imported from
results/2026-11_bands_tuned_quantum/analyze.py (which imports them from results/2026-11_bands_holm/analyze.py).
The patient-cluster bootstrap follows the class Boot of that file (same draws: RandomState(0), one multinomial
draw of patient weights for all seeds, encoders and cells, seeds resampled inside each draw).
"""
import glob
import importlib.util
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
WORK = os.environ.get('QE6_WORK', '/orcd/pool/005/sebasmos/qe6_bands_widegrid')
STORE = os.environ.get('QE6_STORE', '/orcd/pool/005/sebasmos/data_private/bands_tunedq_wide')
REP_STORE = '/orcd/pool/005/sebasmos/data_private/bands_tunedq'         # reported experiment, classical candidates
OUT = os.environ.get('QE6_OUT', HERE)
PARTIAL = os.environ.get('QE6_PARTIAL', '')                              # smoke only: 'model:q;disc seeds;hold seeds'

PREPS = ['train_only', 'transductive']
METRICS = ['f1', 'auc']
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
SEEDS = {'s0_9': list(range(10)), 's10_19': list(range(10, 20)), 'pooled20': list(range(20))}
CELLS = [(m, q) for m in MODELS for q in QS]
if PARTIAL:
    _c, _a, _b = PARTIAL.split(';')
    CELLS = [(_c.split(':')[0], int(_c.split(':')[1]))]
    _a, _b = [int(x) for x in _a.split(',')], [int(x) for x in _b.split(',')]
    SEEDS = {'s0_9': _a, 's10_19': _b, 'pooled20': _a + _b}
R_BOOT, ALPHA, LEVEL, EDGE_MAX, FLAT = 2000, 0.05, 0.01, 0.10, 0.001
TUNED = ['q_wide', 'q_rep', 'q_base', 'rbf_wide', 'rbf_ext', 'rbf_rep']
FIXED = ['qsvm_bal', 'qsvm_bal_b0.25', 'qsvm_unbal', 'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal', 'logreg_bal']

# (Holm group, family, first, second)
FAMS = [('wide headline', 'W-rbf', 'q_wide', 'rbf_wide'), ('wide headline', 'DW-q', 'q_wide', 'q_rep'), ('wide headline', 'DW-rbf', 'rbf_wide', 'rbf_rep'),
        ('wide secondary', 'R-rbf', 'q_rep', 'rbf_rep'), ('wide secondary', 'Wq-rep', 'q_wide', 'rbf_rep'), ('wide secondary', 'U-rbfw', 'qsvm_bal', 'rbf_wide'),
        ('wide secondary', 'U025-rbfw', 'qsvm_bal_b0.25', 'rbf_wide'), ('wide secondary', 'W-pool', 'q_wide', 'best:pool'),
        ('band A', 'A', 'qsvm_unbal', 'svm_linear_unbal'), ('band A-rbf', 'A-rbf', 'qsvm_unbal', 'svm_rbf_unbal'),
        ('band B', 'B1', 'qsvm_bal', 'svm_linear_bal'), ('band B', 'B2', 'qsvm_bal', 'svm_rbf_bal'), ('band B', 'B3', 'qsvm_bal', 'rbf_rep'),
        ('band B', 'B4', 'qsvm_bal_b0.25', 'svm_linear_bal'), ('band B', 'B5', 'qsvm_bal_b0.25', 'svm_rbf_bal'), ('band B', 'B6', 'qsvm_bal_b0.25', 'rbf_rep')]
BAND_FAMS = ['A', 'A-rbf', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']
RULE_P_FAMS = ['A', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TQ = load_script('tq_analyze', '2026-11_bands_tuned_quantum/analyze.py')
signflip_two, holm, t_p, md, weighted_auc = TQ.signflip_two, TQ.holm, TQ.t_p, TQ.md, TQ.weighted_auc
RUN = load_script('qe6_run', '2026-11_bands_tuned_quantum_widegrid/run.py')      # grids and candidate orders


def out(name):
    return os.path.join(OUT, name)


# ----------------------------------------------------------------------------- loading
def load_units():
    rows, grid = [], []
    seeds = set(SEEDS['pooled20'])
    for prep in PREPS:
        for f in sorted(glob.glob(os.path.join(WORK, 'units', prep, '*_q*_s*.csv'))):
            m = re.search(r'([^/]+)_q(\d+)_s(\d+)\.csv$', f)
            if int(m.group(3)) in seeds and (m.group(1), int(m.group(2))) in CELLS:
                rows.append(pd.read_csv(f))
                grid.append(pd.read_csv(f.replace(os.sep + 'units' + os.sep, os.sep + 'grid' + os.sep)))
    U, G = pd.concat(rows, ignore_index=True), pd.concat(grid, ignore_index=True)
    G['bw_label'] = G.bw_label.astype(str)
    U['bw_label'] = U.bw_label.astype(str)
    assert not U.duplicated(['prep', 'model', 'q', 'seed', 'classifier']).any()
    if not PARTIAL:
        for prep in PREPS:
            n = U[U.prep == prep].groupby(['model', 'q']).seed.nunique()
            assert len(n) == 33 and (n == 20).all(), f'{prep}: units incomplete: {len(n)} cells, seeds per cell {sorted(set(n))}'
        assert (U.groupby(['prep', 'model', 'q', 'seed']).classifier.apply(lambda s: sorted(s) == sorted(TUNED + FIXED))).all(), 'a unit lacks a model row'
        assert (G.groupby(['prep', 'model', 'q', 'seed', 'arm']).size().unstack().to_numpy() == [42, 49]).all(), 'a unit lacks a grid point'
    return U, G


def load_reported():
    """Tracked unit rows of the reported experiment (aggregates): classical candidates, picks, fold signatures."""
    d = os.path.join(RESULTS, '2026-11_bands_tuned_quantum')
    R = pd.concat([pd.read_csv(os.path.join(d, f), dtype={'q': str}) for f in ('all_results.csv', 'holdout_all_results.csv')], ignore_index=True)
    return R


def fold_check(U, R):
    mine = U.groupby(['model', 'seed']).agg(sigs=('fold_sig', 'nunique'), sig=('fold_sig', 'first'), cpus=('cpu', 'nunique'), hosts=('host', 'nunique'),
                                            rep=('train_rows_repeated_patient', 'max')).reset_index()
    theirs = R[R.prep != 'full'].groupby(['model', 'seed']).fold_sig.agg(['nunique', 'first']).reset_index()
    assert (theirs['nunique'] == 1).all()
    m = mine.merge(theirs, on=['model', 'seed'], how='left')
    m['equal'] = m.sig == m['first']
    fc = m.groupby('model').agg(seeds=('seed', 'nunique'), max_fold_signatures_per_seed=('sigs', 'max'), seeds_with_the_reported_signature=('equal', 'sum'),
                                max_cpu_types_per_seed=('cpus', 'max'), max_hosts_per_seed=('hosts', 'max'), max_repeated_patient_rows=('rep', 'max')).reset_index()
    fc['cpu_types_overall'] = U.cpu.nunique()
    assert (m.sigs == 1).all(), 'the test rows or the inner folds differ between units of one (encoder, seed)'
    assert m.equal.all(), 'a fold signature differs from the reported experiment'
    assert (m.rep == 0).all(), 'a training split holds two rows of one patient'
    return fc


# ----------------------------------------------------------------------------- descriptive tables
def edge_and_plateau(U, G):
    """Rule E. Edge shares of the picks on the reported and the wide grids; plateau check from inner-CV values."""
    grids = {'quantum': {'rep': ('q_rep', RUN.C_REP, [0.0625, 2.0]), 'wide': ('q_wide', RUN.C_WIDE, [0.0625, 2.0])},
             'rbf': {'rep': ('rbf_rep', RUN.C_REP, [0.01, 1.0]), 'wide': ('rbf_wide', RUN.C_WIDE, [1e-05, 1.0])}}
    near = {('quantum', 'C', 'low'): [0.01, 0.1, 1], ('quantum', 'C', 'high'): [10000, 1000, 100], ('rbf', 'C', 'low'): [0.01, 0.1, 1], ('rbf', 'C', 'high'): [10000, 1000, 100],
            ('quantum', 'bandwidth', 'low'): ['0.0625', '0.125', '0.25'], ('quantum', 'bandwidth', 'high'): ['2.0', '1.0', '0.5'],
            ('rbf', 'bandwidth', 'low'): ['1e-05', '0.0001', '0.001'], ('rbf', 'bandwidth', 'high'): ['1', '0.1', '0.01']}
    E, P = [], []
    for tag, seeds in SEEDS.items():
        for prep in PREPS:
            Us, Gs = U[(U.prep == prep) & U.seed.isin(seeds)], G[(G.prep == prep) & G.seed.isin(seeds)]
            for arm in ('quantum', 'rbf'):
                ga = Gs[Gs.arm == arm]
                plat = {}
                for axis, col in (('C', 'C'), ('bandwidth', 'bw_label')):
                    best = ga.groupby(['model', 'q', 'seed', col]).cv_f1.max().groupby(col).mean()
                    plat[axis] = best
                    for v, x in best.items():
                        P.append(dict(seeds_set=tag, prep=prep, arm=arm, axis=axis, value=str(v), units=ga.groupby(['model', 'q', 'seed']).ngroups,
                                      mean_best_cv_f1=float(x)))
                for grid, (clf, cs, bws) in grids[arm].items():
                    g = Us[Us.classifier == clf]
                    n = len(g)
                    C, bw = g.C.to_numpy(float), g.bw.to_numpy(float)
                    if arm == 'quantum':
                        lo, hi = np.full(n, bws[0]), np.full(n, bws[1])
                    else:
                        gs = g.gamma_scale.to_numpy(float)
                        lo, hi = np.minimum(gs, bws[0]), np.maximum(gs, bws[1])
                    for axis, side, hit, val in (('C', 'low', np.isclose(C, min(cs)), f'{min(cs):g}'), ('C', 'high', np.isclose(C, max(cs)), f'{max(cs):g}'),
                                                 ('bandwidth', 'low', np.isclose(bw, lo, rtol=1e-12, atol=0), f'{bws[0]:g}' if arm == 'quantum' else f'min(scale, {bws[0]:g})'),
                                                 ('bandwidth', 'high', np.isclose(bw, hi, rtol=1e-12, atol=0), f'{bws[1]:g}' if arm == 'quantum' else f'max(scale, {bws[1]:g})')):
                        r = dict(seeds_set=tag, prep=prep, arm=arm, grid=grid, grid_points=len(RUN.Q_REP if clf == 'q_rep' else RUN.Q_WIDE if clf == 'q_wide' else RUN.R_REP if clf == 'rbf_rep' else RUN.R_WIDE),
                                 axis=axis, side=side, edge_value=val, units=n, picks_on_edge=int(hit.sum()), share=float(hit.mean()))
                        if grid == 'wide':
                            vals = near[(arm, axis, side)]
                            x = plat[axis]
                            x.index = [str(i) if axis == 'bandwidth' else float(i) for i in x.index]
                            three = [float(x.loc[v if axis == 'bandwidth' else float(v)]) for v in vals]
                            rng = max(three) - min(three)
                            r.update(within_0_10=bool(hit.mean() <= EDGE_MAX), plateau_values=' '.join(str(v) for v in vals),
                                     plateau_mean_best_cv_f1=' '.join(f'{t:.4f}' for t in three), plateau_range=rng,
                                     plateau_reading='' if hit.mean() <= EDGE_MAX else ('flat' if rng < FLAT else 'still moving'))
                        E.append(r)
    return pd.DataFrame(E), pd.DataFrame(P)


def cap_summary(U, G):
    rows = []
    for tag, seeds in SEEDS.items():
        for prep in PREPS:
            Gs, Us = G[(G.prep == prep) & G.seed.isin(seeds)], U[(U.prep == prep) & U.seed.isin(seeds)]
            for arm, pick in (('quantum', 'q_wide'), ('rbf', 'rbf_wide')):
                ga = Gs[Gs.arm == arm]
                for C, g in list(ga.groupby('C')) + [('all', ga), ('reported grid', ga[ga.in_rep == 1])]:
                    rows.append(dict(seeds_set=tag, prep=prep, arm=arm, C=C if isinstance(C, str) else f'{C:g}', grid_points=len(g), fold_fits=5 * len(g),
                                     fold_fits_capped=int(g.cv_folds_capped.sum()), share_fold_fits_capped=float(g.cv_folds_capped.sum() / (5 * len(g))),
                                     points_with_a_capped_fold=int((g.cv_folds_capped > 0).sum()), refits_capped=int(g.full_capped.sum()),
                                     share_refits_capped=float(g.full_capped.mean()), max_iterations=int(max(g.cv_max_iter.max(), g.full_n_iter.max())),
                                     mean_refit_seconds=float(g.full_sec.mean())))
                p = Us[Us.classifier == pick]
                rows.append(dict(seeds_set=tag, prep=prep, arm=arm, C='picks of the wide grid', grid_points=len(p), points_with_a_capped_fold=int(p.pick_capped.sum()),
                                 share_refits_capped=float(p.pick_capped.mean())))
    return pd.DataFrame(rows)


def tuning_summary(U):
    rows = []
    for tag, seeds in SEEDS.items():
        for prep in PREPS:
            Us = U[(U.prep == prep) & U.seed.isin(seeds)]
            for clf in TUNED:
                g = Us[Us.classifier == clf]
                base = dict(seeds_set=tag, prep=prep, classifier=clf, units=len(g))
                for v, c in g.C.value_counts().sort_index().items():
                    rows.append(dict(**base, item='pick_C', value=f'{v:g}', count=int(c), share=c / len(g)))
                for v, c in g.bw_label.value_counts().items():
                    rows.append(dict(**base, item='pick_bandwidth', value=v, count=int(c), share=c / len(g)))
                for item, v in (('mean_cv_f1', g.cv_f1.mean()), ('mean_test_f1', g.test_f1.mean()), ('cv_minus_test_f1', (g.cv_f1 - g.test_f1).mean())):
                    rows.append(dict(**base, item=item, value=f'{v:.4f}'))
                rows.append(dict(**base, item='collapsed_fits', value=str(int(g.collapse.sum()))))
            for wide, rep in (('q_wide', 'q_rep'), ('rbf_wide', 'rbf_rep')):
                a = Us[Us.classifier == wide].set_index(['model', 'q', 'seed'])
                b = Us[Us.classifier == rep].set_index(['model', 'q', 'seed']).loc[a.index]
                diff = ~(np.isclose(a.C, b.C) & (a.bw_label == b.bw_label))
                rows.append(dict(seeds_set=tag, prep=prep, classifier=wide, units=len(a), item='units_where_the_wide_grid_changes_the_pick', value=str(int(diff.sum())),
                                 count=int(diff.sum()), share=float(diff.mean())))
    return pd.DataFrame(rows)


def model_means(U):
    rows = []
    for tag, seeds in SEEDS.items():
        g = U[U.seed.isin(seeds)].groupby(['prep', 'classifier']).agg(units=('test_f1', 'size'), mean_test_f1=('test_f1', 'mean'), mean_test_auc=('test_auc', 'mean'),
                                                                     share_no_positive_prediction=('collapse', 'mean')).reset_index()
        g.insert(0, 'seeds_set', tag)
        rows.append(g)
    M = pd.concat(rows, ignore_index=True)
    W = M.pivot_table(index=['seeds_set', 'classifier'], columns='prep', values=['mean_test_f1', 'mean_test_auc', 'share_no_positive_prediction'])
    W.columns = [f'{a}_{b}' for a, b in W.columns]
    W = W.reset_index()
    W['f1_train_only_minus_transductive'] = W.mean_test_f1_train_only - W.mean_test_f1_transductive
    W['auc_train_only_minus_transductive'] = W.mean_test_auc_train_only - W.mean_test_auc_transductive
    return W


def grid_surface(G):
    rows = []
    for tag, seeds in SEEDS.items():
        if tag == 'pooled20':
            continue
        s = G[G.seed.isin(seeds)].groupby(['prep', 'model', 'q', 'arm', 'in_rep', 'C', 'bw_label']).agg(
            seeds=('seed', 'nunique'), mean_bw=('bw', 'mean'), mean_cv_f1=('cv_f1', 'mean'), mean_test_f1=('test_f1', 'mean'), mean_test_auc=('test_auc', 'mean'),
            fold_fits_capped=('cv_folds_capped', 'sum'), refits_capped=('full_capped', 'sum')).reset_index()
        s.insert(0, 'seeds_set', tag)
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def nocap_sensitivity(U, G):
    """The selection repeated among candidates without any capped fit; unit aggregates only, no bootstrap."""
    order = {'quantum': [(C, str(b)) for C, b in RUN.Q_WIDE], 'rbf': [(C, str(g)) for C, g in RUN.R_WIDE]}
    rec = []
    for (prep, model, q, seed, arm), g in G.groupby(['prep', 'model', 'q', 'seed', 'arm']):
        g = g.set_index([g.C.astype(float), g.bw_label])
        cand = [k for k in order[arm] if g.loc[k, 'cv_folds_capped'] == 0 and g.loc[k, 'full_capped'] == 0]
        allc = order[arm]
        k = cand[int(np.argmax([g.loc[c, 'cv_f1'] for c in cand]))]
        k0 = allc[int(np.argmax([g.loc[c, 'cv_f1'] for c in allc]))]
        rec.append(dict(prep=prep, model=model, q=q, seed=seed, arm=arm, f1_nocap=float(g.loc[k, 'test_f1']), f1_all=float(g.loc[k0, 'test_f1']), changed=int(k != k0)))
    Rr = pd.DataFrame(rec)
    rows = []
    for tag, seeds in SEEDS.items():
        for prep in PREPS:
            r = Rr[(Rr.prep == prep) & Rr.seed.isin(seeds)]
            piv = r.pivot_table(index=['model', 'q', 'seed'], columns='arm', values=['f1_nocap', 'f1_all', 'changed'])
            d_nc = (piv[('f1_nocap', 'quantum')] - piv[('f1_nocap', 'rbf')]).groupby('seed').mean().to_numpy()
            d_all = (piv[('f1_all', 'quantum')] - piv[('f1_all', 'rbf')]).groupby('seed').mean().to_numpy()
            rows.append(dict(seeds_set=tag, prep=prep, units=len(piv), quantum_picks_changed=int(piv[('changed', 'quantum')].sum()), rbf_picks_changed=int(piv[('changed', 'rbf')].sum()),
                             quantum_mean_f1_without_capped=float(piv[('f1_nocap', 'quantum')].mean()), rbf_mean_f1_without_capped=float(piv[('f1_nocap', 'rbf')].mean()),
                             quantum_minus_rbf_without_capped=float(d_nc.mean()), wins=int((d_nc > 0).sum()), losses=int((d_nc < 0).sum()),
                             p_signflip_two_sided=float(signflip_two(d_nc)) if len(d_nc) > 1 else np.nan, quantum_minus_rbf_all_candidates=float(d_all.mean())))
    return pd.DataFrame(rows)


def repro_check(U, R):
    rows = []
    Rk = R.copy()
    for prep in PREPS:
        for mine, theirs in (('q_rep', 'q_tuned_ext'), ('rbf_rep', 'rbf_tuned_base'), ('rbf_ext', 'rbf_tuned_ext'), ('q_base', 'q_tuned_base'), ('qsvm_bal', 'q_C1_b1'), ('qsvm_bal_b0.25', 'q_C1_b0.25')):
            a = U[(U.prep == prep) & (U.classifier == mine)].assign(q=lambda x: x.q.astype(str)).set_index(['model', 'q', 'seed'])
            b = Rk[(Rk.prep == prep) & (Rk.classifier == theirs)].set_index(['model', 'q', 'seed'])
            idx = a.index.intersection(b.index)
            a, b = a.loc[idx], b.loc[idx]
            d = (a.test_f1 - b.test_f1).abs()
            pick = ~(np.isclose(a.C.astype(float), b.C.astype(float)) & np.isclose(a.bw.astype(float), b.bw.astype(float), rtol=1e-9))
            rows.append(dict(reference='results/2026-11_bands_tuned_quantum', prep=prep, this_run=mine, reference_model=theirs, rows_compared=len(idx), rows_differing_f1=int((d > 1e-12).sum()),
                             max_abs_diff_f1=float(d.max()), picks_differing=int(pick.sum()), mean_this_run=float(a.test_f1.mean()), mean_reference=float(b.test_f1.mean())))
    Ut = U[U.prep == 'transductive']
    for tag, src in (('seeds 0 to 9', '2026-11_bands_holm/refit_rerun_v2/all_results.csv'), ('seeds 10 to 19', '2026-11_bands_holdout/rerun_v2_holdout/all_results.csv')):
        rr = pd.read_csv(os.path.join(RESULTS, src))
        for mine, theirs in [(c, c) for c in ('qsvm_unbal', 'qsvm_bal', 'qsvm_bal_b0.25', 'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal', 'logreg_bal')] + [('rbf_rep', 'svm_rbf_cv')]:
            a = Ut[Ut.classifier == mine].set_index(['model', 'q', 'seed']).test_f1
            b = rr[rr.classifier == theirs].set_index(['model', 'q', 'seed']).test_f1
            idx = a.index.intersection(b.index)
            d = (a.loc[idx] - b.loc[idx]).abs()
            rows.append(dict(reference=src + ', ' + tag, prep='transductive', this_run=mine, reference_model=theirs, rows_compared=len(idx), rows_differing_f1=int((d > 1e-12).sum()),
                             max_abs_diff_f1=float(d.max()) if len(idx) else np.nan, mean_this_run=float(a.loc[idx].mean()) if len(idx) else np.nan,
                             mean_reference=float(b.loc[idx].mean()) if len(idx) else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- patient-cluster bootstrap
class Boot:
    def __init__(self, seeds, prep):
        self.seeds, self.prep = seeds, prep
        self.npz, self.W, self.S = {}, {}, {}
        subj = set()
        for m in sorted({m for m, _ in CELLS}):
            q = [q for mm, q in CELLS if mm == m][0]
            for s in seeds:
                subj.update(np.load(os.path.join(STORE, prep, f'{m}_q{q}_s{s}.npz'))['subject'].tolist())
        self.subj = np.array(sorted(subj))
        rng = np.random.RandomState(0)
        n = len(self.subj)
        self.C = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(np.float32)
        self.G = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))

    def load(self, key, seed):
        src, name, _ = key
        k = (src, name, seed)
        if k not in self.npz:
            root = {'mine': os.path.join(STORE, self.prep), 'rep': os.path.join(REP_STORE, self.prep), 'repfull': os.path.join(REP_STORE, 'full')}[src]
            self.npz[k] = dict(np.load(os.path.join(root, f'{name}_s{seed}.npz')))
        return self.npz[k]

    def weights(self, key, seed, sub):
        enc = key[1] if key[0] == 'repfull' else key[1].rsplit('_q', 1)[0]
        k = (enc, seed)
        if k not in self.W:
            pos = np.searchsorted(self.subj, sub)
            assert np.array_equal(self.subj[pos], sub)
            self.W[k] = (sub, self.C[:, pos])
        s0, W = self.W[k]
        assert np.array_equal(s0, sub), f'{key} seed {seed}: test rows differ between stores'
        return W

    def stat(self, key, seed, metric):
        k = (key, seed, metric)
        if k not in self.S:
            d = self.load(key, seed)
            W = self.weights(key, seed, d['subject'])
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

    def intervals(self, D):
        two = D[self.G, np.arange(R_BOOT)[:, None]].mean(1)
        return dict(two_lo90=float(np.percentile(two, 5)), two_hi90=float(np.percentile(two, 95)))


def best_classical(R, prep, m, q, s):
    """Best of the ten tuned classical candidates of the reported experiment by inner-CV F1 (PCA before full, then the classifier order)."""
    cand = []
    for c in BC:
        r = R.loc[(prep, m, str(q), s, 'pca:' + c)]
        cand.append((float(r.cv_f1), ('rep', f'{m}_q{q}', 'pca:' + c), r))
    for c in BC:
        r = R.loc[('full', m, 'full', s, 'full:' + c)]
        cand.append((float(r.cv_f1), ('repfull', m, 'full:' + c), r))
    i = int(np.argmax([c[0] for c in cand]))
    return cand[i][1], cand[i][2]


def analyse(tag, U, Rrep):
    seeds = SEEDS[tag]
    Ri = Rrep.set_index(['prep', 'model', 'q', 'seed', 'classifier']).sort_index()
    cells_rows, fam_rows, cnt_rows = [], [], []
    for prep in PREPS:
        boot = Boot(seeds, prep)
        val = U[U.prep == prep].set_index(['model', 'q', 'seed', 'classifier']).sort_index()
        for metric in METRICS:
            col = 'test_' + metric
            tol = 1e-12 if metric == 'f1' else 1e-9
            Dfam, Pfam, T = {}, {}, []
            for grp, fam, a, b in FAMS:
                for (m, q) in CELLS:
                    D, pa_, pb_, picks = [], [], [], []
                    for s in seeds:
                        vals = []
                        for spec in (a, b):
                            if spec == 'best:pool':
                                key, r = best_classical(Ri, prep, m, q, s)
                                ref = float(r[col])
                                picks.append(key[2])
                            else:
                                key = ('mine', f'{m}_q{q}', spec)
                                ref = float(val.loc[(m, q, s, spec), col])
                            pt, bv = boot.stat(key, s, metric)
                            assert abs(pt - ref) < tol, f'store and unit rows disagree: {fam} {m} q{q} seed {s} {metric} {spec}'
                            vals.append((pt, bv))
                        pa_.append(vals[0][0]); pb_.append(vals[1][0]); D.append(vals[0][1] - vals[1][1])
                    pa_, pb_, D = np.array(pa_), np.array(pb_), np.array(D)
                    d = pa_ - pb_
                    Dfam.setdefault(fam, []).append(D); Pfam.setdefault(fam, []).append(d)
                    pk = ' '.join(f'{k}={n}' for k, n in pd.Series(picks).value_counts().items()) if picks else ''
                    T.append(dict(seeds_set=tag, prep=prep, metric=metric, group=grp, family=fam, model=m, q=q, first=a, second=b, n_seeds=len(d), first_mean=pa_.mean(), second_mean=pb_.mean(),
                                  delta_mean=d.mean(), delta_sd=d.std(ddof=1) if len(d) > 1 else np.nan, wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                                  p_signflip_two_sided=signflip_two(d), **boot.intervals(D), picks=pk))
                boot.S.clear()
            T = pd.DataFrame(T)
            T['p_holm_family'] = T.groupby('family').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
            T['verdict_raw'] = ['ahead' if (p < ALPHA and d > 0) else 'behind' if (p < ALPHA and d < 0) else 'not separated' for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
            T['verdict_holm'] = ['ahead' if (p < ALPHA and d > 0) else 'behind' if (p < ALPHA and d < 0) else 'not separated' for d, p in zip(T.delta_mean, T.p_holm_family)]
            cells_rows.append(T)
            fl = []
            for grp, fam, a, b in FAMS:
                d = np.mean(Pfam[fam], axis=0)
                g = T[T.family == fam]
                fl.append(dict(seeds_set=tag, prep=prep, metric=metric, group=grp, family=fam, first=a, second=b, n_cells=len(g), n_seeds=len(d), mean_first=g.first_mean.mean(),
                               mean_second=g.second_mean.mean(), mean_delta=d.mean(), sd_over_seeds=d.std(ddof=1) if len(d) > 1 else np.nan, wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                               losses=int((d < 0).sum()), p_signflip_two_sided=signflip_two(d), p_t=t_p(d) if len(d) > 1 else np.nan, **boot.intervals(np.mean(Dfam[fam], axis=0))))
                cnt_rows.append(dict(seeds_set=tag, prep=prep, metric=metric, family=fam, n_cells=len(g), mean_delta=g.delta_mean.mean(), positive=int((g.delta_mean > 0).sum()),
                                     negative=int((g.delta_mean < 0).sum()), ahead_raw=int((g.verdict_raw == 'ahead').sum()), behind_raw=int((g.verdict_raw == 'behind').sum()),
                                     ahead_holm=int((g.verdict_holm == 'ahead').sum()), behind_holm=int((g.verdict_holm == 'behind').sum()),
                                     two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()), min_p_holm_family=g.p_holm_family.min(),
                                     floor_p_holm_family=min(1.0, len(g) * 2.0 / 2 ** len(seeds))))
            FL = pd.DataFrame(fl)
            FL['p_holm'] = FL.groupby('group').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
            FL['verdict'] = ['ahead' if (p < ALPHA and lo > 0) else 'behind' if (p < ALPHA and hi < 0) else 'not separated' for p, lo, hi in zip(FL.p_holm, FL.two_lo90, FL.two_hi90)]
            FL['level_within_0.01'] = [bool((v == 'not separated') and lo > -LEVEL and hi < LEVEL) if metric == 'f1' else '' for v, lo, hi in zip(FL.verdict, FL.two_lo90, FL.two_hi90)]
            fam_rows.append(FL)
        print(f'{tag} {prep}: done, {len(boot.subj)} test patients resampled, {time.time() - T0:.0f}s', flush=True)
    return pd.concat(cells_rows, ignore_index=True), pd.concat(fam_rows, ignore_index=True), pd.DataFrame(cnt_rows)


def readings(FL, E):
    rows = []
    for prep in PREPS:
        for metric in METRICS:
            f = FL[(FL.prep == prep) & (FL.metric == metric)].set_index(['seeds_set', 'family'])
            role = 'primary' if (prep == 'train_only' and metric == 'f1') else 'sensitivity'
            a, b = f.loc[('s0_9', 'W-rbf')], f.loc[('s10_19', 'W-rbf')]
            if a.verdict == b.verdict:
                txt = {'ahead': 'gain: the tuned quantum arm leads the tuned RBF SVM on the wide grids in both seed sets',
                       'behind': 'loss: the tuned quantum arm is behind the tuned RBF SVM on the wide grids in both seed sets',
                       'not separated': 'tie: no lead and no deficit on the wide grids in both seed sets'}[a.verdict]
                if a.verdict == 'not separated' and metric == 'f1':
                    txt += '; level within 0.01 in both' if (a['level_within_0.01'] and b['level_within_0.01']) else '; not both intervals inside plus or minus 0.01'
            else:
                txt = f'not replicated: {a.verdict} on seeds 0 to 9, {b.verdict} on seeds 10 to 19; no lead'
            lead = (a.verdict == 'ahead' and b.verdict == 'ahead')
            rows.append(dict(rule='L', prep=prep, metric=metric, role=role, item='W-rbf', seeds_0_9=f'{a.mean_delta:+.4f} ({a.two_lo90:+.4f}, {a.two_hi90:+.4f}) p_holm {a.p_holm:.4f} {a.verdict}',
                             seeds_10_19=f'{b.mean_delta:+.4f} ({b.two_lo90:+.4f}, {b.two_hi90:+.4f}) p_holm {b.p_holm:.4f} {b.verdict}',
                             reading=txt + ('; the reported reading (tuning does not open a lead) does not stand' if lead else '; the reported reading (tuning does not open a lead) stands')))
            for fam, arm in (('DW-q', 'quantum arm'), ('DW-rbf', 'RBF arm')):
                a, b = f.loc[('s0_9', fam)], f.loc[('s10_19', fam)]
                lab = {'ahead': 'the wider grid raises the test score', 'not separated': 'no measurable change', 'behind': 'the wider grid selects worse settings'}
                rows.append(dict(rule='D', prep=prep, metric=metric, role=role, item=f'{fam} ({arm})', seeds_0_9=f'{a.mean_delta:+.4f} ({a.two_lo90:+.4f}, {a.two_hi90:+.4f}) p_holm {a.p_holm:.4f} {a.verdict}',
                                 seeds_10_19=f'{b.mean_delta:+.4f} ({b.two_lo90:+.4f}, {b.two_hi90:+.4f}) p_holm {b.p_holm:.4f} {b.verdict}',
                                 reading=f'seeds 0 to 9: {lab[a.verdict]}; seeds 10 to 19: {lab[b.verdict]}'))
    for prep in PREPS:
        e = E[(E.prep == prep) & (E.grid == 'wide') & (E.seeds_set != 'pooled20')]
        for arm in ('quantum', 'rbf'):
            ea = e[e.arm == arm]
            over = ea[~ea.within_0_10.astype(bool)]
            det = '; '.join(f'{r.axis} {r.side} ({r.edge_value}) {r.seeds_set} share {r.share:.3f}, plateau range {r.plateau_range:.4f}: {r.plateau_reading}' for r in over.itertuples())
            rows.append(dict(rule='E', prep=prep, metric='inner-CV F1', role='primary' if prep == 'train_only' else 'sensitivity', item=f'{arm} arm, wide grid',
                             seeds_0_9=' '.join(f'{r.axis}_{r.side}={r.share:.3f}' for r in ea[ea.seeds_set == 's0_9'].itertuples()),
                             seeds_10_19=' '.join(f'{r.axis}_{r.side}={r.share:.3f}' for r in ea[ea.seeds_set == 's10_19'].itertuples()),
                             reading='criterion met: every edge share at most 0.10' if not len(over) else 'criterion not met: ' + det))
    for metric in METRICS:
        f = FL[(FL.metric == metric) & FL.family.isin(RULE_P_FAMS) & (FL.seeds_set != 'pooled20')]
        p = f.pivot_table(index=['seeds_set', 'family'], columns='prep', values='verdict', aggfunc='first')
        diff = p[p.train_only != p.transductive]
        rows.append(dict(rule='P', prep='both', metric=metric, role='primary' if metric == 'f1' else 'sensitivity', item='families A, B1 to B6',
                         seeds_0_9=f"{int((p.loc['s0_9'].train_only == p.loc['s0_9'].transductive).sum())} of {len(p.loc['s0_9'])} family verdicts equal",
                         seeds_10_19=f"{int((p.loc['s10_19'].train_only == p.loc['s10_19'].transductive).sum())} of {len(p.loc['s10_19'])} family verdicts equal",
                         reading='band reading unchanged by the preprocessing variant' if not len(diff) else
                         'verdict differs in: ' + '; '.join(f'{fam} {ss} (train_only {r.train_only}, transductive {r.transductive})' for (ss, fam), r in diff.iterrows())))
    return pd.DataFrame(rows)


def preprocessing_shift(FL):
    k = ['seeds_set', 'metric', 'group', 'family', 'first', 'second']
    a = FL[FL.prep == 'train_only'][k + ['mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'p_holm', 'verdict']]
    b = FL[FL.prep == 'transductive'][k + ['mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'p_holm', 'verdict']]
    S = a.merge(b, on=k, suffixes=('_train_only', '_transductive'))
    S['shift_train_only_minus_transductive'] = S.mean_delta_train_only - S.mean_delta_transductive
    S['same_verdict'] = S.verdict_train_only == S.verdict_transductive
    return S


def write_summary(FL, RD, E, CAP, NC, S, MM, RC):
    f4, fp = '{:+.4f}', '{:.4f}'
    L = ['# Wide grids and both preprocessing variants on the band cells (generated by analyze.py, aggregates only)', '',
         f'Difference = first model minus second. Interval = two-level patient-cluster bootstrap, 90 percent, {R_BOOT} resamples. Dated post hoc sensitivity analysis.', '',
         '## Readings (RUNBOOK section 4)', '']
    L += md(RD, list(RD.columns))
    for tag in SEEDS:
        for prep in PREPS:
            for metric in METRICS:
                L += ['', f'## Family level, {tag}, {prep}, {metric}', '']
                L += md(FL[(FL.seeds_set == tag) & (FL.prep == prep) & (FL.metric == metric)],
                        ['group', 'family', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm', 'two_lo90', 'two_hi90', 'verdict', 'level_within_0.01'],
                        {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'two_lo90': f4, 'two_hi90': f4})
    L += ['', '## Edge shares of the picks, train_only', '']
    L += md(E[E.prep == 'train_only'], ['seeds_set', 'arm', 'grid', 'grid_points', 'axis', 'side', 'edge_value', 'units', 'picks_on_edge', 'share', 'within_0_10', 'plateau_mean_best_cv_f1', 'plateau_range', 'plateau_reading'],
            {'share': '{:.3f}', 'plateau_range': '{:.4f}'})
    L += ['', '## Fits stopped at the iteration cap, train_only', '']
    L += md(CAP[CAP.prep == 'train_only'], ['seeds_set', 'arm', 'C', 'grid_points', 'fold_fits_capped', 'share_fold_fits_capped', 'points_with_a_capped_fold', 'refits_capped', 'share_refits_capped', 'max_iterations', 'mean_refit_seconds'],
            {'share_fold_fits_capped': '{:.4f}', 'share_refits_capped': '{:.4f}', 'mean_refit_seconds': '{:.2f}'})
    L += ['', '## Selection without capped candidates', '']
    L += md(NC, list(NC.columns), {c: f4 for c in ['quantum_minus_rbf_without_capped', 'quantum_minus_rbf_all_candidates']} | {c: fp for c in ['quantum_mean_f1_without_capped', 'rbf_mean_f1_without_capped', 'p_signflip_two_sided']})
    L += ['', '## Band families under both preprocessing variants, F1', '']
    L += md(S[(S.metric == 'f1') & S.family.isin(BAND_FAMS)], ['seeds_set', 'family', 'mean_delta_train_only', 'two_lo90_train_only', 'two_hi90_train_only', 'verdict_train_only', 'mean_delta_transductive',
                                                               'two_lo90_transductive', 'two_hi90_transductive', 'verdict_transductive', 'shift_train_only_minus_transductive', 'same_verdict'],
            {c: f4 for c in ['mean_delta_train_only', 'two_lo90_train_only', 'two_hi90_train_only', 'mean_delta_transductive', 'two_lo90_transductive', 'two_hi90_transductive', 'shift_train_only_minus_transductive']})
    L += ['', '## Mean test F1 and AUC of every model under both variants', '']
    L += md(MM, list(MM.columns), {c: fp for c in MM.columns if c.startswith('mean_') or c.startswith('share_')} | {'f1_train_only_minus_transductive': f4, 'auc_train_only_minus_transductive': f4})
    L += ['', '## Reproduction of reported values', '']
    L += md(RC, list(RC.columns), {'max_abs_diff_f1': '{:.4f}', 'mean_this_run': fp, 'mean_reference': fp})
    with open(out('summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    T0 = time.time()
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    os.makedirs(OUT, exist_ok=True)
    U, G = load_units()
    Rrep = load_reported()
    fold_check(U, Rrep).to_csv(out('fold_check.csv'), index=False)
    keep = ['prep', 'model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc', 'test_precision', 'test_recall', 'test_accuracy', 'n_pred_pos', 'collapse', 'cv_f1', 'C', 'bw', 'bw_label',
            'pick_capped', 'n_sv', 'gamma_scale', 'test_frac_outside_unit', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig']
    U[keep].sort_values(['prep', 'model', 'q', 'seed', 'classifier']).to_csv(out('all_results.csv'), index=False)
    E, P = edge_and_plateau(U, G)
    E.to_csv(out('edge_shares.csv'), index=False); P.to_csv(out('plateau.csv'), index=False)
    CAP = cap_summary(U, G); CAP.to_csv(out('cap_summary.csv'), index=False)
    tuning_summary(U).to_csv(out('tuning_summary.csv'), index=False)
    MM = model_means(U); MM.to_csv(out('model_means.csv'), index=False)
    grid_surface(G).to_csv(out('grid_surface.csv'), index=False)
    NC = nocap_sensitivity(U, G); NC.to_csv(out('nocap_sensitivity.csv'), index=False)
    RC = repro_check(U, Rrep); RC.to_csv(out('repro_check.csv'), index=False)
    print(f'descriptive tables written, {time.time() - T0:.0f}s', flush=True)
    Ts, FLs, CNTs = [], [], []
    for tag in SEEDS:
        t, f, c = analyse(tag, U, Rrep)
        Ts.append(t); FLs.append(f); CNTs.append(c)
    T, FL, CNT = pd.concat(Ts, ignore_index=True), pd.concat(FLs, ignore_index=True), pd.concat(CNTs, ignore_index=True)
    wide = ~T.family.isin(BAND_FAMS)
    T[wide].to_csv(out('cells.csv'), index=False); T[~wide].to_csv(out('bands_cells.csv'), index=False)
    FL[~FL.family.isin(BAND_FAMS)].to_csv(out('family_level.csv'), index=False); FL[FL.family.isin(BAND_FAMS)].to_csv(out('bands_family_level.csv'), index=False)
    CNT.to_csv(out('counts.csv'), index=False)
    S = preprocessing_shift(FL); S.to_csv(out('preprocessing_shift.csv'), index=False)
    RD = readings(FL, E); RD.to_csv(out('reading.csv'), index=False)
    write_summary(FL, RD, E, CAP, NC, S, MM, RC)
    print(RD.to_string())
    print(f'analyze finished, {time.time() - T0:.0f}s')
