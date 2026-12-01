#!/usr/bin/env python
"""analyze.py: statistics of the wide-grid refit of the two-repetition band cells (RUNBOOK sections 3 to 6).
Aggregates only are written and printed. Per-row predictions are read from the private stores on the cluster and
written nowhere else.

  python analyze.py          all tables for seeds 0 to 9, seeds 10 to 19 and the 20 pooled seeds, then summary.md

The statistics are those of results/2026-11_bands_tuned_quantum_widegrid/analyze.py, imported and called on the units
of this run: edge shares and the plateau check, capped fits, tuning summary, model means, grid surface, selection
without capped candidates, fold check, the bootstrap class and the small statistics. Its function `analyse` is copied
below with one change: the best classical model can also be the best of the five PCA candidates or of the five
full-embedding candidates alone (the stored function knows the best of ten only), which the Band C families of the
stored insurance run need. The per-unit files carry the model names of the stored run script (q_wide, q_rep,
qsvm_bal, ...), which here mean the two-repetition map; every table written by this file renames them (RENAME).
"""
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_D2_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d2')
OUT = os.environ.get('QFL_D2_OUT', HERE)
PARTIAL = os.environ.get('QFL_D2_PARTIAL', '')          # test of the code only: 'encoder:q;seeds A;seeds B'

MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [4, 6, 8, 11, 16]
RENAME = {'q_wide': 'r2_wide', 'q_rep': 'r2_rep', 'q_base': 'r2_base', 'qsvm_bal': 'r2_C1', 'qsvm_bal_b0.25': 'r2_C1_b0.25', 'qsvm_unbal': 'r2_C1_unweighted'}
# (Holm group, family, first, second), names as in the unit files
FAMS = [('wide headline', 'W-rbf', 'q_wide', 'rbf_wide'), ('wide headline', 'DW-q', 'q_wide', 'q_rep'), ('wide headline', 'DW-rbf', 'rbf_wide', 'rbf_rep'),
        ('wide secondary', 'R-rbf', 'q_rep', 'rbf_rep'), ('wide secondary', 'Wq-rep', 'q_wide', 'rbf_rep'), ('wide secondary', 'U-rbfw', 'qsvm_bal', 'rbf_wide'),
        ('wide secondary', 'U025-rbfw', 'qsvm_bal_b0.25', 'rbf_wide'), ('wide secondary', 'W-pool', 'q_wide', 'best:pool'),
        ('band B', 'B1', 'qsvm_bal', 'svm_linear_bal'), ('band B', 'B2', 'qsvm_bal', 'svm_rbf_bal'), ('band B', 'B3', 'qsvm_bal', 'rbf_rep'),
        ('band B', 'B4', 'q_rep', 'svm_linear_bal'), ('band B', 'B5', 'q_rep', 'svm_rbf_bal'), ('band B', 'B6', 'q_rep', 'rbf_rep'),
        ('band C', 'C1-pca', 'qsvm_bal', 'best:pca'), ('band C', 'C1-full', 'qsvm_bal', 'best:full'), ('band C', 'C1-pooled', 'qsvm_bal', 'best:pool'),
        ('band C', 'Ct-pca', 'q_rep', 'best:pca'), ('band C', 'Ct-full', 'q_rep', 'best:full'), ('band C', 'Ct-pooled', 'q_rep', 'best:pool')]
STORED_FAMS = [f for g, f, _, _ in FAMS if g.startswith('band')]          # the twelve families of the stored insurance run on its stored grids
LEAD_FAMS = [('W-rbf', 'the tuned RBF SVM (wide grid)'), ('W-pool', 'the best classical model (ten tuned candidates)')]
STORED_TABLES = {'s0_9': 'family_level.csv', 's10_19': 'holdout_family_level.csv', 'pooled20': 'pooled20_family_level.csv'}


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


WA = load_script('qe6_analyze', '2026-11_bands_tuned_quantum_widegrid/analyze.py')      # the statistics of the wide-grid rerun
WA.WORK, WA.STORE, WA.OUT = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private'), OUT
WA.MODELS, WA.QS, WA.CELLS = MODELS, QS, [(m, q) for m in MODELS for q in QS]
if PARTIAL:
    _c, _a, _b = PARTIAL.split(';')
    WA.CELLS = [(_c.split(':')[0], int(_c.split(':')[1]))]
    _a, _b = [int(x) for x in _a.split(',')], [int(x) for x in _b.split(',')]
    WA.SEEDS = {'s0_9': _a, 's10_19': _b, 'pooled20': _a + _b}
PREPS, METRICS, SEEDS, CELLS, BC = WA.PREPS, WA.METRICS, WA.SEEDS, WA.CELLS, WA.BC
R_BOOT, ALPHA, LEVEL = WA.R_BOOT, WA.ALPHA, WA.LEVEL
signflip_two, holm, t_p, md = WA.signflip_two, WA.holm, WA.t_p, WA.md
assert WA.TUNED == ['q_wide', 'q_rep', 'q_base', 'rbf_wide', 'rbf_ext', 'rbf_rep']


def out(name):
    return os.path.join(OUT, name)


def renamed(df):
    """Two-repetition names in every tracked table."""
    df = df.copy()
    for c in ('classifier', 'first', 'second', 'this_run'):
        if c in df.columns:
            df[c] = df[c].replace(RENAME)
    return df


def save(df, name):
    renamed(df).to_csv(out(name), index=False)


# ----------------------------------------------------------------------------- loading
def load_units():
    rows, grid = [], []
    for prep in PREPS:
        for (m, q) in CELLS:
            for s in SEEDS['pooled20']:
                rows.append(pd.read_csv(os.path.join(WA.WORK, 'units', prep, f'{m}_q{q}_s{s}.csv')))
                grid.append(pd.read_csv(os.path.join(WA.WORK, 'grid', prep, f'{m}_q{q}_s{s}.csv')))
    U, G = pd.concat(rows, ignore_index=True), pd.concat(grid, ignore_index=True)
    G['bw_label'] = G.bw_label.astype(str)
    U['bw_label'] = U.bw_label.astype(str)
    assert not U.duplicated(['prep', 'model', 'q', 'seed', 'classifier']).any()
    assert (U.groupby(['prep', 'model', 'q', 'seed']).classifier.apply(lambda s: sorted(s) == sorted(WA.TUNED + WA.FIXED))).all(), 'a unit lacks a model row'
    assert (G.groupby(['prep', 'model', 'q', 'seed', 'arm']).size().unstack().to_numpy() == [42, 49]).all(), 'a unit lacks a grid point'
    return U, G


def repro_check(U):
    """Rows of this run against stored rows that the same fit must reproduce: the stored-grid rows of the transductive
    arm against the stored insurance run (two-repetition models and the classical SVMs), and the RBF arm and the fixed
    classical models of both arms against the wide-grid rerun of the one-repetition circuit (same code, same features)."""
    rows = []
    S = os.path.join(RESULTS, '2026-11_bands_two_repetition')
    R2 = pd.concat([pd.read_csv(os.path.join(S, f)) for f in ('all_results.csv', 'holdout_all_results.csv')], ignore_index=True)
    WG = pd.read_csv(os.path.join(RESULTS, '2026-11_bands_tuned_quantum_widegrid', 'all_results.csv'))
    jobs = [('results/2026-11_bands_two_repetition', 'transductive', R2, [('q_rep', 'r2_tuned'), ('q_base', 'r2_tuned_base'), ('qsvm_bal', 'r2_C1'), ('rbf_rep', 'svm_rbf_cv'),
                                                                           ('svm_linear_bal', 'svm_linear_bal'), ('svm_rbf_bal', 'svm_rbf_bal')])]
    for prep in PREPS:
        jobs.append(('results/2026-11_bands_tuned_quantum_widegrid', prep, WG[WG.prep == prep],
                     [(c, c) for c in ('rbf_wide', 'rbf_rep', 'rbf_ext', 'svm_linear_bal', 'svm_rbf_bal', 'svm_linear_unbal', 'svm_rbf_unbal', 'logreg_bal')]))
    for ref, prep, tab, pairs in jobs:
        for mine, theirs in pairs:
            a = U[(U.prep == prep) & (U.classifier == mine)].set_index(['model', 'q', 'seed'])
            b = tab[tab.classifier == theirs].set_index(['model', 'q', 'seed'])
            idx = a.index.intersection(b.index)
            a, b = a.loc[idx], b.loc[idx]
            d, da = (a.test_f1 - b.test_f1).abs(), (a.test_auc - b.test_auc).abs()
            r = dict(reference=ref, prep=prep, this_run=mine, reference_model=theirs, rows_this_run=int(((U.prep == prep) & (U.classifier == mine)).sum()), rows_compared=len(idx),
                     rows_differing_f1=int((d > 1e-12).sum()), max_abs_diff_f1=float(d.max()), rows_differing_auc=int((da > 1e-12).sum()), max_abs_diff_auc=float(da.max()),
                     mean_this_run=float(a.test_f1.mean()), mean_reference=float(b.test_f1.mean()))
            if mine in WA.TUNED:
                r['picks_differing'] = int((~(np.isclose(a.C.astype(float), b.C.astype(float)) & np.isclose(a.bw.astype(float), b.bw.astype(float), rtol=1e-9))).sum())
                r['max_abs_diff_cv_f1'] = float((a.cv_f1 - b.cv_f1).abs().max())
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- families
def best_classical(R, prep, m, q, s, which):
    """Best tuned classical candidate of the reported experiment by inner-CV F1: of the five on the PCA features, of the
    five on the full embedding, or of the ten (PCA before full, then the classifier order). The rule of best_classical
    of the wide-grid rerun, with the two sub-sets added."""
    cand = []
    if which in ('pca', 'pool'):
        for c in BC:
            r = R.loc[(prep, m, str(q), s, 'pca:' + c)]
            cand.append((float(r.cv_f1), ('rep', f'{m}_q{q}', 'pca:' + c), r))
    if which in ('full', 'pool'):
        for c in BC:
            r = R.loc[('full', m, 'full', s, 'full:' + c)]
            cand.append((float(r.cv_f1), ('repfull', m, 'full:' + c), r))
    i = int(np.argmax([c[0] for c in cand]))
    return cand[i][1], cand[i][2]


def analyse(tag, U, Rrep):
    """Copy of `analyse` of the wide-grid rerun; the only change is `best:pca` and `best:full` beside `best:pool`."""
    seeds = SEEDS[tag]
    Ri = Rrep.set_index(['prep', 'model', 'q', 'seed', 'classifier']).sort_index()
    cells_rows, fam_rows = [], []
    for prep in PREPS:
        boot = WA.Boot(seeds, prep)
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
                            if spec.startswith('best:'):
                                key, r = best_classical(Ri, prep, m, q, s, spec[5:])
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
            FL = pd.DataFrame(fl)
            FL['p_holm'] = FL.groupby('group').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
            FL['verdict'] = ['ahead' if (p < ALPHA and lo > 0) else 'behind' if (p < ALPHA and hi < 0) else 'not separated' for p, lo, hi in zip(FL.p_holm, FL.two_lo90, FL.two_hi90)]
            FL['level_within_0.01'] = [bool((v == 'not separated') and lo > -LEVEL and hi < LEVEL) if metric == 'f1' else '' for v, lo, hi in zip(FL.verdict, FL.two_lo90, FL.two_hi90)]
            fam_rows.append(FL)
        print(f'{tag} {prep}: done, {len(boot.subj)} test patients resampled, {time.time() - T0:.0f}s', flush=True)
    return pd.concat(cells_rows, ignore_index=True), pd.concat(fam_rows, ignore_index=True)


def four(verdict, level, metric='f1'):
    """The four words of RUNBOOK section 4 from the stored verdict and its level flag."""
    if verdict in ('ahead', 'behind'):
        return verdict
    if metric != 'f1':
        return 'not separated'
    return 'level' if (level is True or str(level) == 'True') else 'not settled'


def add_words(T, FL):
    FL = FL.copy()
    FL['word'] = [four(v, l, m) for v, l, m in zip(FL.verdict, FL['level_within_0.01'], FL.metric)]
    T = T.copy()
    T['word'] = [v if v in ('ahead', 'behind') else ('not separated' if m != 'f1' else ('level' if (lo > -LEVEL and hi < LEVEL) else 'not settled'))
                 for v, m, lo, hi in zip(T.verdict_holm, T.metric, T.two_lo90, T.two_hi90)]
    return T, FL


def counts(T):
    rows = []
    for (tag, prep, metric, fam), g in T.groupby(['seeds_set', 'prep', 'metric', 'family'], sort=False):
        f1 = metric == 'f1'
        rows.append(dict(seeds_set=tag, prep=prep, metric=metric, family=fam, n_cells=len(g), mean_delta=g.delta_mean.mean(), positive=int((g.delta_mean > 0).sum()),
                         negative=int((g.delta_mean < 0).sum()), cells_ahead=int((g.word == 'ahead').sum()), cells_level=int((g.word == 'level').sum()) if f1 else np.nan,
                         cells_behind=int((g.word == 'behind').sum()), cells_not_settled=int((g.word == 'not settled').sum()) if f1 else np.nan,
                         cells_not_separated=np.nan if f1 else int((g.word == 'not separated').sum()),
                         ahead_raw=int((g.verdict_raw == 'ahead').sum()), behind_raw=int((g.verdict_raw == 'behind').sum()),
                         two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()), min_p_holm_family=g.p_holm_family.min(),
                         floor_p_holm_family=min(1.0, len(g) * 2.0 / 2 ** g.n_seeds.iloc[0])))
    return pd.DataFrame(rows)


def lead_word(a, b):
    """Rule L from the words of the two seed sets."""
    if a == b and a in ('ahead', 'behind', 'level'):
        return a
    if {a, b} <= {'level', 'not settled'}:
        return 'not settled (no difference detected)'
    return 'not settled (not replicated)'


def readings(FL, E):
    rows = []

    def num(r):
        return f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f}, {r.two_hi90:+.4f}) p_holm {r.p_holm:.4f} {r.word}'

    for prep in PREPS:
        for metric in METRICS:
            f = FL[(FL.prep == prep) & (FL.metric == metric)].set_index(['seeds_set', 'family'])
            role = 'primary' if (prep == 'train_only' and metric == 'f1') else 'sensitivity'
            for fam, k in LEAD_FAMS:
                a, b = f.loc[('s0_9', fam)], f.loc[('s10_19', fam)]
                w = lead_word(a.word, b.word) if metric == 'f1' else (a.word if a.word == b.word else 'not settled (not replicated)')
                txt = {'ahead': f'the tuned two-repetition quantum SVM is ahead of {k} in both seed sets; the stored reading must change',
                       'behind': f'the tuned two-repetition quantum SVM is behind {k} in both seed sets',
                       'level': f'the tuned two-repetition quantum SVM is level with {k}: both 90 percent intervals inside plus or minus 0.01 F1',
                       'not separated': f'no difference detected against {k} in both seed sets',
                       'not settled (no difference detected)': f'no difference detected against {k}; not both intervals inside plus or minus 0.01 F1, not a claim of equivalence',
                       'not settled (not replicated)': f'the two seed sets disagree against {k}: {a.word} on seeds 0 to 9, {b.word} on seeds 10 to 19; neither a lead nor a loss'}[w]
                rows.append(dict(rule='L', prep=prep, metric=metric, role=role, item=fam, seeds_0_9=num(a), seeds_10_19=num(b), word=w, reading=txt))
            for fam, arm in (('DW-q', 'quantum arm'), ('DW-rbf', 'RBF arm')):
                a, b = f.loc[('s0_9', fam)], f.loc[('s10_19', fam)]
                lab = {'ahead': 'the wider grid raises the test score', 'not separated': 'no measurable change', 'behind': 'the wider grid selects worse settings'}
                rows.append(dict(rule='D', prep=prep, metric=metric, role=role, item=f'{fam} ({arm})', seeds_0_9=num(a), seeds_10_19=num(b), word='',
                                 reading=f'seeds 0 to 9: {lab[a.verdict]}; seeds 10 to 19: {lab[b.verdict]}'))
            for fam in ('B3', 'B6', 'C1-pooled', 'Ct-pooled'):
                a, b = f.loc[('s0_9', fam)], f.loc[('s10_19', fam)]
                w = lead_word(a.word, b.word) if metric == 'f1' else (a.word if a.word == b.word else 'not settled (not replicated)')
                rows.append(dict(rule='stored family', prep=prep, metric=metric, role=role, item=fam, seeds_0_9=num(a), seeds_10_19=num(b), word=w,
                                 reading='family of the stored insurance run on its stored grids, refitted with this preprocessing arm'))
    for prep in PREPS:                                           # Rule E, as in the wide-grid rerun
        e = E[(E.prep == prep) & (E.grid == 'wide') & (E.seeds_set != 'pooled20')]
        for arm in ('quantum', 'rbf'):
            ea = e[e.arm == arm]
            over = ea[~ea.within_0_10.astype(bool)]
            det = '; '.join(f'{r.axis} {r.side} ({r.edge_value}) {r.seeds_set} share {r.share:.3f}, plateau range {r.plateau_range:.4f}: {r.plateau_reading}' for r in over.itertuples())
            rows.append(dict(rule='E', prep=prep, metric='inner-CV F1', role='primary' if prep == 'train_only' else 'sensitivity', item=f'{arm} arm, wide grid',
                             seeds_0_9=' '.join(f'{r.axis}_{r.side}={r.share:.3f}' for r in ea[ea.seeds_set == 's0_9'].itertuples()),
                             seeds_10_19=' '.join(f'{r.axis}_{r.side}={r.share:.3f}' for r in ea[ea.seeds_set == 's10_19'].itertuples()),
                             word='criterion met' if not len(over) else 'criterion not met',
                             reading='every edge share at most 0.10' if not len(over) else det))
    for metric in METRICS:                                       # Rule P on the twelve stored families
        f = FL[(FL.metric == metric) & FL.family.isin(STORED_FAMS) & (FL.seeds_set != 'pooled20')]
        p = f.pivot_table(index=['seeds_set', 'family'], columns='prep', values='verdict', aggfunc='first')
        diff = p[p.train_only != p.transductive]
        rows.append(dict(rule='P', prep='both', metric=metric, role='primary' if metric == 'f1' else 'sensitivity', item='the twelve families of the stored run (B1 to B6, C1 and Ct on PCA, full, pooled)',
                         seeds_0_9=f"{int((p.loc['s0_9'].train_only == p.loc['s0_9'].transductive).sum())} of {len(p.loc['s0_9'])} family verdicts equal",
                         seeds_10_19=f"{int((p.loc['s10_19'].train_only == p.loc['s10_19'].transductive).sum())} of {len(p.loc['s10_19'])} family verdicts equal",
                         word='unchanged' if not len(diff) else 'changed',
                         reading='stored reading unchanged by the preprocessing variant' if not len(diff) else
                         'verdict differs in: ' + '; '.join(f'{fam} {ss} (train_only {r.train_only}, transductive {r.transductive})' for (ss, fam), r in diff.iterrows())))
    return pd.DataFrame(rows)


def family_repro_check(FL):
    """The twelve stored-grid families of the transductive arm against the tracked family tables of the stored run."""
    S = os.path.join(RESULTS, '2026-11_bands_two_repetition')
    rows = []
    for tag, fname in STORED_TABLES.items():
        st = pd.read_csv(os.path.join(S, fname))
        for metric in METRICS:
            for fam in STORED_FAMS:
                a = FL[(FL.seeds_set == tag) & (FL.prep == 'transductive') & (FL.metric == metric) & (FL.family == fam)].iloc[0]
                b = st[(st.metric == metric) & (st.family == fam)].iloc[0]
                rows.append(dict(seeds_set=tag, metric=metric, family=fam, mean_delta_this_run=a.mean_delta, mean_delta_stored=b.mean_delta, abs_diff_mean_delta=abs(a.mean_delta - b.mean_delta),
                                 abs_diff_p_signflip=abs(a.p_signflip_two_sided - b.p_signflip_two_sided), abs_diff_p_holm=abs(a.p_holm - b.p_holm),
                                 abs_diff_two_lo90=abs(a.two_lo90 - b.two_lo90), abs_diff_two_hi90=abs(a.two_hi90 - b.two_hi90),
                                 verdict_this_run=a.verdict, verdict_stored=b.verdict, same_verdict=bool(a.verdict == b.verdict)))
    return pd.DataFrame(rows)


def write_summary(FL, RD, E, CAP, NC, S, MM, RC, FR):
    f4, fp = '{:+.4f}', '{:.4f}'
    FL, S, RC = renamed(FL), renamed(S), renamed(RC)
    L = ['# Two-repetition band cells on wide grids, both preprocessing variants (generated by analyze.py, aggregates only)', '',
         f'Difference = first model minus second. Interval = two-level patient-cluster bootstrap, 90 percent, {R_BOOT} resamples. Post hoc sensitivity analysis. '
         'Names r2_* are the two-repetition map.', '', '## Readings (RUNBOOK section 4)', '']
    L += md(RD, list(RD.columns))
    for tag in SEEDS:
        for prep in PREPS:
            for metric in METRICS:
                L += ['', f'## Family level, {tag}, {prep}, {metric}', '']
                L += md(FL[(FL.seeds_set == tag) & (FL.prep == prep) & (FL.metric == metric)],
                        ['group', 'family', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm', 'two_lo90', 'two_hi90', 'verdict', 'word'],
                        {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'two_lo90': f4, 'two_hi90': f4})
    for prep in PREPS:
        L += ['', f'## Edge shares of the picks, {prep}', '']
        L += md(E[E.prep == prep], ['seeds_set', 'arm', 'grid', 'grid_points', 'axis', 'side', 'edge_value', 'units', 'picks_on_edge', 'share', 'within_0_10', 'plateau_mean_best_cv_f1', 'plateau_range', 'plateau_reading'],
                {'share': '{:.3f}', 'plateau_range': '{:.4f}'})
    L += ['', '## Fits stopped at the iteration cap, train_only', '']
    L += md(CAP[CAP.prep == 'train_only'], ['seeds_set', 'arm', 'C', 'grid_points', 'fold_fits_capped', 'share_fold_fits_capped', 'points_with_a_capped_fold', 'refits_capped', 'share_refits_capped', 'max_iterations', 'mean_refit_seconds'],
            {'share_fold_fits_capped': '{:.4f}', 'share_refits_capped': '{:.4f}', 'mean_refit_seconds': '{:.2f}'})
    L += ['', '## Selection without capped candidates', '']
    L += md(NC, list(NC.columns), {c: f4 for c in ['quantum_minus_rbf_without_capped', 'quantum_minus_rbf_all_candidates']} | {c: fp for c in ['quantum_mean_f1_without_capped', 'rbf_mean_f1_without_capped', 'p_signflip_two_sided']})
    L += ['', '## The families of the stored run under both preprocessing variants, F1', '']
    L += md(S[(S.metric == 'f1') & S.family.isin(STORED_FAMS)], ['seeds_set', 'family', 'mean_delta_train_only', 'two_lo90_train_only', 'two_hi90_train_only', 'verdict_train_only', 'mean_delta_transductive',
                                                                'two_lo90_transductive', 'two_hi90_transductive', 'verdict_transductive', 'shift_train_only_minus_transductive', 'same_verdict'],
            {c: f4 for c in ['mean_delta_train_only', 'two_lo90_train_only', 'two_hi90_train_only', 'mean_delta_transductive', 'two_lo90_transductive', 'two_hi90_transductive', 'shift_train_only_minus_transductive']})
    L += ['', '## Mean test F1 and AUC of every model under both variants', '']
    L += md(MM, list(MM.columns), {c: fp for c in MM.columns if c.startswith('mean_') or c.startswith('share_')} | {'f1_train_only_minus_transductive': f4, 'auc_train_only_minus_transductive': f4})
    L += ['', '## Reproduction of stored unit rows', '']
    L += md(RC, list(RC.columns), {'max_abs_diff_f1': '{:.6f}', 'max_abs_diff_auc': '{:.6f}', 'mean_this_run': fp, 'mean_reference': fp, 'max_abs_diff_cv_f1': '{:.2g}', 'picks_differing': '{:.0f}'})
    L += ['', '## Reproduction of the stored families (transductive arm, stored grids)', '']
    L += md(FR, list(FR.columns), {c: '{:.2g}' for c in FR.columns if c.startswith('abs_diff')} | {'mean_delta_this_run': f4, 'mean_delta_stored': f4})
    with open(out('summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    T0 = time.time()
    WA.T0 = T0
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    os.makedirs(OUT, exist_ok=True)
    U, G = load_units()
    Rrep = WA.load_reported()
    WA.fold_check(U, Rrep).to_csv(out('fold_check.csv'), index=False)
    keep = ['prep', 'model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc', 'test_precision', 'test_recall', 'test_accuracy', 'n_pred_pos', 'collapse', 'cv_f1', 'C', 'bw', 'bw_label',
            'pick_capped', 'n_sv', 'gamma_scale', 'test_frac_outside_unit', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig']
    save(U[keep].sort_values(['prep', 'model', 'q', 'seed', 'classifier']), 'all_results.csv')
    E, P = WA.edge_and_plateau(U, G)
    E.to_csv(out('edge_shares.csv'), index=False); P.to_csv(out('plateau.csv'), index=False)
    CAP = WA.cap_summary(U, G); CAP.to_csv(out('cap_summary.csv'), index=False)
    save(WA.tuning_summary(U), 'tuning_summary.csv')
    MM = renamed(WA.model_means(U)); MM.to_csv(out('model_means.csv'), index=False)
    WA.grid_surface(G).to_csv(out('grid_surface.csv'), index=False)
    NC = WA.nocap_sensitivity(U, G); NC.to_csv(out('nocap_sensitivity.csv'), index=False)
    RC = repro_check(U); save(RC, 'repro_check.csv')
    print(f'descriptive tables written, {time.time() - T0:.0f}s', flush=True)
    Ts, FLs = [], []
    for tag in SEEDS:
        t, f = analyse(tag, U, Rrep)
        Ts.append(t); FLs.append(f)
    T, FL = add_words(pd.concat(Ts, ignore_index=True), pd.concat(FLs, ignore_index=True))
    stored = T.family.isin(STORED_FAMS)
    save(T[~stored], 'cells.csv'); save(T[stored], 'stored_families_cells.csv')
    save(FL[~FL.family.isin(STORED_FAMS)], 'family_level.csv'); save(FL[FL.family.isin(STORED_FAMS)], 'stored_families_level.csv')
    counts(T).to_csv(out('counts.csv'), index=False)
    S = WA.preprocessing_shift(FL); save(S, 'preprocessing_shift.csv')
    RD = readings(FL, E); RD.to_csv(out('reading.csv'), index=False)
    FR = family_repro_check(FL) if not PARTIAL else pd.DataFrame([dict(note='not computed on a partial set')])
    FR.to_csv(out('family_repro_check.csv'), index=False)
    write_summary(FL, RD, E, CAP, NC, S, MM, RC, FR)
    print(RD.to_string())
    print(f'analyze finished, {time.time() - T0:.0f}s')
