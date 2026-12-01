#!/usr/bin/env python
"""analyze.py: band statistics of RUNBOOK sections 3, 4 and 6. Aggregates only are written and printed.

  python analyze.py disc       seeds 0 to 9: refit aggregates, reproduction check, cells / counts / family tables
  python analyze.py holdout    seeds 10 to 19: same tables, plus the clean-subset check
  python analyze.py pooled20   all 20 seeds pooled (secondary), written to the hold-out folder
  python analyze.py compare    replication table from the two arms (needs disc and holdout)
Per-row predictions are read from the private store on the cluster and never written anywhere else.
"""
import glob
import hashlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
HOLD = os.path.join(RESULTS, '2026-11_bands_holdout')
STORE = '/orcd/pool/005/sebasmos/data_private/bands_x3'
PARTS = {('disc', 'rerun'): os.path.join(HERE, 'refit_rerun_v2', 'parts'),
         ('disc', 'bestcl'): os.path.join(HERE, 'refit_best_classical', 'parts'),
         ('holdout', 'rerun'): os.path.join(HOLD, 'rerun_v2_holdout', 'parts'),
         ('holdout', 'bestcl'): os.path.join(HOLD, 'best_classical_holdout', 'parts')}
SEEDS = {'disc': list(range(10)), 'holdout': list(range(10, 20)), 'pooled20': list(range(20))}
OUTDIR = {'disc': HERE, 'holdout': HOLD, 'pooled20': HOLD}
PREFIX = {'disc': '', 'holdout': '', 'pooled20': 'pooled20_'}
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
BC_MODELS = {'medsiglip-448-v2': 'medsiglip-v2', 'rad-dino': 'rad-dino'}       # best_classical name -> rerun name
BC_QS = [4, 8, 16]
BC_CLASSIFIERS = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
FAM_AB = [('A', 'A', 'qsvm_unbal', 'svm_linear_unbal'),
          ('B', 'B1', 'qsvm_bal', 'svm_linear_bal'), ('B', 'B2', 'qsvm_bal', 'svm_rbf_bal'), ('B', 'B3', 'qsvm_bal', 'svm_rbf_cv'),
          ('B', 'B4', 'qsvm_bal_b0.25', 'svm_linear_bal'), ('B', 'B5', 'qsvm_bal_b0.25', 'svm_rbf_bal'), ('B', 'B6', 'qsvm_bal_b0.25', 'svm_rbf_cv')]
HEADLINE = ['A', 'B1', 'B2', 'B3', 'C-pooled']
R_BOOT = 2000
ALPHA = 0.05


def arm_of(seed):
    return 'disc' if seed < 10 else 'holdout'


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- small statistics
def signflip_two(d):
    """Exact two-sided paired sign-flip p on the mean, all 2^n assignments (same convention as qml_exact.stats.signflip_p)."""
    d = np.asarray(d, float)
    n = len(d)
    codes = np.arange(2 ** n, dtype=np.int64)
    null = np.zeros(2 ** n)
    for i in range(n):
        null += (((codes >> i) & 1) * 2.0 - 1.0) * d[i]
    null /= n
    return float(np.mean(np.abs(null) >= abs(d.mean()) - 1e-12))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    adj, run, m = np.empty(len(p)), 0.0, len(p)
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def verdict(delta, p):
    if p < ALPHA and delta > 0:
        return 'ahead'
    if p < ALPHA and delta < 0:
        return 'behind'
    return 'not separated'


def t_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, d[0]):
        return 1.0 if abs(d[0]) < 1e-15 else 0.0
    return float(sps.ttest_1samp(d, 0.0).pvalue)


def nadeau_bengio(d, ratio):
    d = np.asarray(d, float)
    J = len(d)
    se = float(np.sqrt((1.0 / J + ratio) * d.var(ddof=1)))
    h = float(sps.t.ppf(0.95, J - 1)) * se
    p = 1.0 if se == 0 else float(2 * sps.t.sf(abs(d.mean()) / se, J - 1))
    return d.mean() - h, d.mean() + h, p


# ----------------------------------------------------------------------------- per-seed aggregate rows
def load_parts(arm):
    rr, cl = [], []
    for s_arm in sorted({arm_of(s) for s in SEEDS[arm]}):
        rr += [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PARTS[(s_arm, 'rerun')], '*_q*_s*.csv')))]
        cl += [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PARTS[(s_arm, 'bestcl')], '*_fs*_s*.csv')))]
    rr, cl = pd.concat(rr, ignore_index=True), pd.concat(cl, ignore_index=True)
    cl['q'] = cl['q'].astype(str)
    seeds = SEEDS[arm]
    rr, cl = rr[rr.seed.isin(seeds)], cl[cl.seed.isin(seeds)]
    n_rr = rr.groupby(['model', 'q']).seed.nunique()
    n_cl = cl.groupby(['model', 'q']).seed.nunique()
    assert len(n_rr) == 33 and (n_rr == len(seeds)).all(), f'rerun parts incomplete: {len(n_rr)} cells, seeds per cell {sorted(set(n_rr))}'
    assert len(n_cl) == 8 and (n_cl == len(seeds)).all(), f'best-classical parts incomplete: {len(n_cl)} cells, seeds per cell {sorted(set(n_cl))}'
    assert not rr.duplicated(['model', 'q', 'seed', 'classifier']).any() and not cl.duplicated(['model', 'q', 'seed', 'classifier']).any()
    return rr, cl


def build_cells(rr, cl, seeds):
    """List of cells: band, family, model, q, quantum, comparator, a, b (per-seed F1 in seed order) and, per seed, the store keys."""
    cells = []
    piv = {k: g.set_index(['seed', 'classifier']).test_f1 for k, g in rr.groupby(['model', 'q'])}
    for band, fam, qa, cb in FAM_AB:
        for m in MODELS:
            for q in QS:
                p = piv[(m, q)]
                cells.append(dict(band=band, family=fam, model=m, q=q, quantum=qa, comparator=cb, candset='', selection='',
                                  a=np.array([p[(s, qa)] for s in seeds]), b=np.array([p[(s, cb)] for s in seeds]),
                                  ka=[('rerun', f'{m}_q{q}', qa)] * len(seeds), kb=[('rerun', f'{m}_q{q}', cb)] * len(seeds), picks=''))
    B = load_script('best_classical_run', '2026-11_method_best_classical/run.py')
    cl = cl.copy()
    cl['cls_order'] = cl['classifier'].map({c: i for i, c in enumerate(BC_CLASSIFIERS)})
    for how in ['cv', 'oracle']:
        for sname in ['pca', 'full', 'pooled']:
            fam = f'C-{sname}' + ('-oracle' if how == 'oracle' else '')
            for mb, mr in BC_MODELS.items():
                for q in BC_QS:
                    pca = cl[(cl.model == mb) & (cl.featureset == 'pca') & (cl.q == str(q))]
                    full = cl[(cl.model == mb) & (cl.featureset == 'full')]
                    S = {'pca': pca, 'full': full, 'pooled': pd.concat([pca, full])}[sname]
                    best = {}
                    for seed, g in S.groupby('seed'):
                        g = g.sort_values(['featureset', 'cls_order'])            # exactly as the reported aggregate()
                        best[seed] = B.select(g, how)
                    pc = pd.Series([f"{best[s]['featureset']}:{best[s]['classifier']}" for s in seeds]).value_counts().to_dict()
                    picks = ' '.join(f'{k}={v}' for k, v in sorted(pc.items(), key=lambda kv: -kv[1]))
                    for qa in ['qsvm_bal', 'qsvm_bal_b0.25']:
                        p = piv[(mr, q)]
                        kb = [('bestcl', f"{mb}_fs{q if best[s]['featureset'] == 'pca' else 'full'}", best[s]['classifier']) for s in seeds]
                        cells.append(dict(band='C' if how == 'cv' else 'C-oracle', family=fam, model=mr, q=q, quantum=qa,
                                          comparator=f'best classical ({sname}, {how})', candset=sname, selection=how,
                                          a=np.array([p[(s, qa)] for s in seeds]), b=np.array([float(best[s]['test_f1']) for s in seeds]),
                                          ka=[('rerun', f'{mr}_q{q}', qa)] * len(seeds), kb=kb, picks=picks))
    return cells


# ----------------------------------------------------------------------------- patient-cluster bootstrap
class Boot:
    def __init__(self, seeds, clean_exclude=None):
        self.seeds = seeds
        self.npz, self.W, self.F = {}, {}, {}
        subj = set()
        for s in seeds:
            for f in glob.glob(os.path.join(STORE, arm_of(s), 'rerun', f'*_s{s}.npz')):
                subj.update(np.load(f)['subject'].tolist())
        self.subj = np.array(sorted(subj))
        rng = np.random.RandomState(0)
        n = len(self.subj)
        self.C = rng.multinomial(n, np.ones(n) / n, size=R_BOOT).astype(np.float32)
        self.G = rng.randint(0, len(seeds), size=(R_BOOT, len(seeds)))
        self.clean_exclude = clean_exclude
        self.n_clean_rows, self.n_rows = 0, 0

    def load(self, kind, name, seed):
        k = (kind, name, seed)
        if k not in self.npz:
            self.npz[k] = dict(np.load(os.path.join(STORE, arm_of(seed), kind, f'{name}_s{seed}.npz')))
        return self.npz[k]

    def weights(self, name, seed, sub):
        enc = name.rsplit('_', 1)[0].replace('medsiglip-448-v2', 'medsiglip-v2')
        k = (enc, seed)
        if k not in self.W:
            W = self.C[:, np.searchsorted(self.subj, sub)]
            keep = np.ones(len(sub), bool) if self.clean_exclude is None else ~np.isin(sub, self.clean_exclude)
            self.W[k] = (sub, W, keep)
            self.n_rows += len(sub); self.n_clean_rows += int(keep.sum())
        s0, W, keep = self.W[k]
        assert np.array_equal(s0, sub), f'{name} seed {seed}: test rows differ between stores'
        return W, keep

    def f1(self, key, seed):
        """(point F1, weighted F1 per bootstrap draw) for one fitted model of one seed; restricted to the clean rows if set."""
        kind, name, clf = key
        k = (kind, name, clf, seed)
        if k not in self.F:
            d = self.load(kind, name, seed)
            W, keep = self.weights(name, seed, d['subject'])
            y, p = d['y'].astype(bool) & keep, d['pred_' + clf].astype(bool)
            yn = ~d['y'].astype(bool) & keep
            tp, fp, fn = (y & p), (yn & p), (y & ~p)
            den = 2 * tp.sum() + fp.sum() + fn.sum()
            pt = 0.0 if den == 0 else 2 * tp.sum() / den
            TP, FP, FN = W[:, tp].sum(1, dtype=np.float64), W[:, fp].sum(1, dtype=np.float64), W[:, fn].sum(1, dtype=np.float64)
            D = 2 * TP + FP + FN
            self.F[k] = (float(pt), np.where(D > 0, 2 * TP / np.where(D > 0, D, 1), 0.0))
        return self.F[k]

    def cell(self, c):
        """Per-seed bootstrap matrix (J x R) of the paired difference and the per-seed point differences."""
        D, pts = [], []
        for j, s in enumerate(self.seeds):
            pa, fa = self.f1(c['ka'][j], s)
            pb, fb = self.f1(c['kb'][j], s)
            if self.clean_exclude is None:
                assert abs(pa - c['a'][j]) < 1e-12 and abs(pb - c['b'][j]) < 1e-12, f"store and parts disagree: {c['family']} {c['model']} q{c['q']} seed {s}"
            D.append(fa - fb); pts.append(pa - pb)
        return np.array(D), np.array(pts)

    def intervals(self, D):
        clu = D.mean(0)
        two = D[self.G, np.arange(R_BOOT)[:, None]].mean(1)
        return dict(clu_lo90=float(np.percentile(clu, 5)), clu_hi90=float(np.percentile(clu, 95)),
                    two_lo90=float(np.percentile(two, 5)), two_hi90=float(np.percentile(two, 95)),
                    p_two_boot=float(min(1.0, 2 * min(np.mean(two <= 0), np.mean(two >= 0)))))


# ----------------------------------------------------------------------------- tables
def analyse(arm):
    from_stats = load_script('qml_stats', '../qml_exact/stats.py')
    seeds = SEEDS[arm]
    rr, cl = load_parts(arm)
    ratio = float(rr.n_test.mean() / rr.n_train.mean())
    cells = build_cells(rr, cl, seeds)
    boot = Boot(seeds)
    chk = np.array([0.03, -0.01, 0.02, 0.0, 0.05, -0.02, 0.01, 0.04, -0.03, 0.02])
    assert abs(signflip_two(chk) - from_stats.signflip_p(chk, np.zeros(10))[1]) < 1e-15
    rows, Dfam, Pfam = [], {}, {}
    for c in cells:
        d = c['a'] - c['b']
        D, pts = boot.cell(c)
        Dfam.setdefault(c['family'], []).append(D); Pfam.setdefault(c['family'], []).append(d)
        ps = from_stats.paired_summary(c['a'], c['b']) if len(seeds) == 10 else None
        p2 = ps['p_signflip_two_sided'] if ps else signflip_two(d)
        lo, hi, pnb = nadeau_bengio(d, ratio)
        rows.append(dict(band=c['band'], family=c['family'], model=c['model'], q=c['q'], quantum=c['quantum'], comparator=c['comparator'],
                         n_seeds=len(d), quantum_f1=c['a'].mean(), comparator_f1=c['b'].mean(), delta_mean=d.mean(), delta_sd=d.std(ddof=1),
                         wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                         ci_low_95=ps['ci_low_95'] if ps else np.nan, ci_high_95=ps['ci_high_95'] if ps else np.nan,
                         p_signflip_two_sided=p2, p_t=t_p(d), **boot.intervals(D), nb_lo90=lo, nb_hi90=hi, p_nb=pnb, picks=c['picks']))
    T = pd.DataFrame(rows)
    T['p_holm_family'] = T.groupby('family').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
    T['p_holm_band'] = T.groupby('band').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
    T['p_t_holm_family'] = T.groupby('family').p_t.transform(lambda s: holm(s.to_numpy()))
    T['verdict_raw'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
    T['verdict_holm'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_family)]
    T['verdict_holm_band'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_band)]
    T['verdict_t_holm'] = [verdict(d, p) for d, p in zip(T.delta_mean, T.p_t_holm_family)]
    out, pre = OUTDIR[arm], PREFIX[arm]
    T.to_csv(os.path.join(out, pre + 'cells.csv'), index=False)

    cnt = []
    for fam, g in T.groupby('family', sort=False):
        r = dict(band=g.band.iloc[0], family=fam, headline=fam in HEADLINE, n_cells=len(g), n_seeds=len(seeds),
                 mean_quantum_f1=g.quantum_f1.mean(), mean_comparator_f1=g.comparator_f1.mean(), mean_delta=g.delta_mean.mean(),
                 positive=int((g.delta_mean > 0).sum()), negative=int((g.delta_mean < 0).sum()), zero=int((g.delta_mean == 0).sum()))
        for col, tag in (('verdict_raw', 'raw'), ('verdict_holm', 'holm_family'), ('verdict_holm_band', 'holm_band'), ('verdict_t_holm', 't_holm_family')):
            r[f'ahead_{tag}'] = int((g[col] == 'ahead').sum()); r[f'behind_{tag}'] = int((g[col] == 'behind').sum())
        r.update(two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()),
                 clu90_above=int((g.clu_lo90 > 0).sum()), clu90_below=int((g.clu_hi90 < 0).sum()),
                 nb90_above=int((g.nb_lo90 > 0).sum()), nb90_below=int((g.nb_hi90 < 0).sum()),
                 min_p_raw=g.p_signflip_two_sided.min(), min_p_holm_family=g.p_holm_family.min(),
                 floor_p_holm_family=min(1.0, len(g) * 2.0 / 2 ** len(seeds)))
        cnt.append(r)
    CNT = pd.DataFrame(cnt)
    CNT.to_csv(os.path.join(out, pre + 'counts.csv'), index=False)

    fl = []
    for fam in Dfam:
        d = np.mean(Pfam[fam], axis=0)                      # per-seed mean over the cells of the family
        lo, hi, pnb = nadeau_bengio(d, ratio)
        g = T[T.family == fam]
        fl.append(dict(band=g.band.iloc[0], family=fam, headline=fam in HEADLINE, n_cells=len(g), n_seeds=len(d), mean_delta=d.mean(), sd_over_seeds=d.std(ddof=1),
                       wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                       **boot.intervals(np.mean(Dfam[fam], axis=0)), nb_lo90=lo, nb_hi90=hi))
    FL = pd.DataFrame(fl)
    FL['p_holm_band'] = FL.groupby('band').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
    FL['verdict'] = ['ahead' if (p < ALPHA and lo > 0) else 'behind' if (p < ALPHA and hi < 0) else 'not separated'
                     for p, lo, hi in zip(FL.p_holm_band, FL.two_lo90, FL.two_hi90)]
    FL.to_csv(os.path.join(out, pre + 'family_level.csv'), index=False)
    info = dict(arm=arm, n_test_patients_resampled=len(boot.subj), n_test_over_n_train=ratio)

    CL = None
    if arm == 'holdout':                                    # clean subset: hold-out test rows whose patient is in no seed file 0 to 9
        data = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py').data
        seen = set()
        for m in MODELS:
            for s in range(10):
                seen.update(pd.read_parquet(data.model_path(m, s), columns=['subject_id']).subject_id.tolist())
        bc = Boot(seeds, clean_exclude=np.array(sorted(seen)))
        rowsc = []
        fams = {}
        for c in cells:
            if c['band'] != 'C-oracle':
                D, pts = bc.cell(c)
                fams.setdefault(c['family'], []).append((D, pts))
        for fam, lst in fams.items():
            d = np.mean([p for _, p in lst], axis=0)
            rowsc.append(dict(family=fam, headline=fam in HEADLINE, n_cells=len(lst), mean_delta_clean=d.mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                              p_signflip_two_sided=signflip_two(d), **bc.intervals(np.mean([D for D, _ in lst], axis=0)),
                              mean_delta_all_rows=float(FL.loc[FL.family == fam, 'mean_delta'].iloc[0])))
        CL = pd.DataFrame(rowsc)
        CL.to_csv(os.path.join(out, 'clean_subset.csv'), index=False)
        info.update(clean_test_rows=bc.n_clean_rows, all_test_rows=bc.n_rows)
    write_summary(arm, T, CNT, FL, CL, info)
    return T, CNT, FL


def md(df, cols, fmt=None):
    fmt = fmt or {}
    L = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        L.append('| ' + ' | '.join((fmt.get(c, '{}').format(r[c]) if not isinstance(r[c], str) else r[c]) for c in cols) + ' |')
    return L


def write_summary(arm, T, CNT, FL, CL, info):
    f4, fp = '{:+.4f}', '{:.4f}'
    L = [f'# Bands A, B, C: {arm} arm, seeds {SEEDS[arm][0]} to {SEEDS[arm][-1]} (generated by analyze.py, aggregates only)', '',
         f'Test patients resampled in the cluster bootstrap: {info["n_test_patients_resampled"]}. n_test / n_train = {info["n_test_over_n_train"]:.4f}. '
         f'{R_BOOT} resamples. Difference = quantum minus comparator, test F1 of the positive class.', '',
         '## Counts per family (cells)', '']
    L += md(CNT, ['family', 'n_cells', 'mean_delta', 'positive', 'negative', 'ahead_raw', 'behind_raw', 'ahead_holm_family', 'behind_holm_family',
                  'ahead_holm_band', 'behind_holm_band', 'ahead_t_holm_family', 'behind_t_holm_family', 'two90_above', 'two90_below', 'nb90_above', 'nb90_below', 'min_p_holm_family', 'floor_p_holm_family'],
            {'mean_delta': f4, 'min_p_holm_family': fp, 'floor_p_holm_family': fp})
    L += ['', 'raw: uncorrected exact sign-flip p below 0.05. holm_family: Holm inside the family (the rule of the runbook). holm_band: Holm over the whole band. '
          't_holm_family: Holm on the paired t-test p (sensitivity). two90: cells whose two-level patient-cluster 90 percent interval excludes zero. '
          'nb90: same for the Nadeau-Bengio conservative bound. floor: smallest adjusted p the exact test can reach in that family.', '',
          '## Family level (per seed, the difference is averaged over the cells of the family)', '']
    L += md(FL, ['family', 'n_cells', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm_band', 'two_lo90', 'two_hi90', 'clu_lo90', 'clu_hi90', 'nb_lo90', 'nb_hi90', 'verdict'],
            {'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm_band': fp, 'two_lo90': f4, 'two_hi90': f4, 'clu_lo90': f4, 'clu_hi90': f4, 'nb_lo90': f4, 'nb_hi90': f4})
    L += ['', 'two: seeds and patients resampled (quoted interval). clu: patients only. nb: Nadeau-Bengio conservative bound. '
          'Verdict: Holm-adjusted p below 0.05 and the two-level interval excluding zero on the same side.', '']
    if CL is not None:
        L += [f'## Clean subset: hold-out test rows whose patient is in no seed file 0 to 9 ({info["clean_test_rows"]} of {info["all_test_rows"]} test rows over the encoders and seeds)', '']
        L += md(CL, ['family', 'n_cells', 'mean_delta_all_rows', 'mean_delta_clean', 'wins', 'losses', 'p_signflip_two_sided', 'two_lo90', 'two_hi90'],
                {'mean_delta_all_rows': f4, 'mean_delta_clean': f4, 'p_signflip_two_sided': fp, 'two_lo90': f4, 'two_hi90': f4})
        L += ['']
    C = T[T.band == 'C']
    L += ['## Band C cells (CV selection)', '']
    L += md(C, ['family', 'model', 'q', 'quantum', 'quantum_f1', 'comparator_f1', 'delta_mean', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm_family', 'two_lo90', 'two_hi90', 'verdict_raw', 'verdict_holm', 'picks'],
            {'quantum_f1': fp, 'comparator_f1': fp, 'delta_mean': f4, 'p_signflip_two_sided': fp, 'p_holm_family': fp, 'two_lo90': f4, 'two_hi90': f4})
    with open(os.path.join(OUTDIR[arm], PREFIX[arm] + 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:60]))


# ----------------------------------------------------------------------------- refit aggregates and reproduction check
def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def numdiff(new, old, keys, skip=()):
    for k in keys:
        new[k], old[k] = new[k].astype(str), old[k].astype(str)
    m = new.merge(old, on=keys, how='outer', suffixes=('_new', '_old'), indicator=True)
    both = m[m._merge == 'both']
    out = dict(rows_new=len(new), rows_reported=len(old), rows_matched=len(both), rows_unmatched=int((m._merge != 'both').sum()))
    worst = {}
    for c in [c for c in new.columns if c not in keys and c not in skip and c in old.columns]:
        a, b = both[c + '_new'], both[c + '_old']
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            worst[c] = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float)))) if len(both) else np.nan
            assert (a.isna() == b.isna()).all(), c
        else:
            worst[c] = float((a.astype(str) != b.astype(str)).sum())       # count of differing strings
    for c, tag in (('test_f1', 'rows_differing_test_f1'), ('delta_mean', 'rows_differing_delta')):
        if c + '_new' in both:
            out[tag] = int((np.abs(both[c + '_new'] - both[c + '_old']) > 1e-12).sum())
    if 'p_signflip_two_sided_new' in both and 'delta_mean_new' in both:
        vn = [verdict(d, p) for d, p in zip(both.delta_mean_new, both.p_signflip_two_sided_new)]
        vo = [verdict(d, p) for d, p in zip(both.delta_mean_old, both.p_signflip_two_sided_old)]
        out['raw_verdicts_changed'] = int(sum(a != b for a, b in zip(vn, vo)))
    return out, worst


def refit_aggregates(arm):
    R = load_script('rerun_v2_run', '2026-11_rerun_v2/run.py')
    out_r = os.path.dirname(PARTS[(arm, 'rerun')])
    R.aggregate(PARTS[(arm, 'rerun')], out_r)
    out_b = os.path.dirname(PARTS[(arm, 'bestcl')])
    if arm == 'holdout':
        os.remove(os.path.join(out_r, 'tier1_v2.tex'))         # its caption hard-codes seeds 0 to 9
        cl = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PARTS[(arm, 'bestcl')], '*_fs*_s*.csv')))], ignore_index=True)
        cl.sort_values(['model', 'q', 'seed']).to_csv(os.path.join(out_b, 'all_results_classical.csv'), index=False)
        return
    B = load_script('best_classical_run', '2026-11_method_best_classical/run.py')
    B.RERUN_CSV = os.path.join(out_r, 'all_results.csv')
    B.aggregate(PARTS[(arm, 'bestcl')], out_b)
    rows = []
    for label, new, old, keys, skip in [
            ('rerun_v2/all_results.csv', os.path.join(out_r, 'all_results.csv'), os.path.join(RESULTS, '2026-11_rerun_v2/all_results.csv'), ['model', 'q', 'seed', 'classifier'], ('fit_sec', 'kernel_sec')),
            ('rerun_v2/cell_means.csv', os.path.join(out_r, 'cell_means.csv'), os.path.join(RESULTS, '2026-11_rerun_v2/cell_means.csv'), ['model', 'q', 'classifier'], ()),
            ('rerun_v2/comparison.csv', os.path.join(out_r, 'comparison.csv'), os.path.join(RESULTS, '2026-11_rerun_v2/comparison.csv'), ['model', 'q', 'qsvm', 'baseline'], ()),
            ('best_classical/all_results.csv', os.path.join(out_b, 'all_results.csv'), os.path.join(RESULTS, '2026-11_method_best_classical/all_results.csv'), ['model', 'featureset', 'q', 'seed', 'classifier'], ('fit_sec',)),
            ('best_classical/comparison.csv', os.path.join(out_b, 'comparison.csv'), os.path.join(RESULTS, '2026-11_method_best_classical/comparison.csv'), ['model', 'q', 'candset', 'selection', 'qsvm'], ())]:
        o, worst = numdiff(pd.read_csv(new), pd.read_csv(old), keys, skip)
        num = {c: v for c, v in worst.items() if c not in ('hyperparams', 'picks', 'source_file', 'positive_class')}
        wc = max(num, key=lambda c: (0 if np.isnan(num[c]) else num[c]))
        rows.append(dict(file=label, **o, max_abs_diff=num[wc], column_of_max=wc,
                         max_abs_diff_test_f1=worst.get('test_f1', worst.get('f1_mean', worst.get('delta_mean', np.nan))),
                         differing_strings=int(sum(v for c, v in worst.items() if c in ('hyperparams', 'picks', 'source_file', 'positive_class'))),
                         byte_identical=md5(new) == md5(old)))
    for label, new, old in [('rerun_v2/summary.md', os.path.join(out_r, 'summary.md'), os.path.join(RESULTS, '2026-11_rerun_v2/summary.md')),
                            ('rerun_v2/tier1_v2.tex', os.path.join(out_r, 'tier1_v2.tex'), os.path.join(RESULTS, '2026-11_rerun_v2/tier1_v2.tex')),
                            ('best_classical/summary.md', os.path.join(out_b, 'summary.md'), os.path.join(RESULTS, '2026-11_method_best_classical/summary.md'))]:
        rows.append(dict(file=label, byte_identical=md5(new) == md5(old)))
    RC = pd.DataFrame(rows)
    RC.to_csv(os.path.join(HERE, 'repro_check.csv'), index=False)
    print(RC.to_string())


def check_bandc_against_reported(T):
    """The Band C cells of this script against the comparison.csv written by the reported aggregate() on the refit parts."""
    comp = pd.read_csv(os.path.join(HERE, 'refit_best_classical', 'comparison.csv'))
    inv = {v: k for k, v in BC_MODELS.items()}
    C = T[T.band.isin(['C', 'C-oracle'])].copy()
    C['model_bc'] = C.model.map(inv)
    C['candset'] = C.family.str.replace('C-', '', n=1).str.replace('-oracle', '')
    C['selection'] = np.where(C.band == 'C', 'cv', 'oracle')
    m = C.merge(comp, left_on=['model_bc', 'q', 'candset', 'selection', 'quantum'], right_on=['model', 'q', 'candset', 'selection', 'qsvm'], suffixes=('', '_rep'))
    assert len(m) == len(comp) == 72, (len(m), len(comp))
    d = max(float(np.abs(m.delta_mean - m.delta_mean_rep).max()), float(np.abs(m.p_signflip_two_sided - m.p_signflip_two_sided_rep).max()))
    assert (m.picks == m.picks_rep).all()
    print(f'Band C cells of analyze.py against the reported aggregate(): max abs difference in delta and p = {d:.3g}, picks identical')
    assert d < 1e-12


# ----------------------------------------------------------------------------- replication
def compare():
    A, H = pd.read_csv(os.path.join(HERE, 'cells.csv')), pd.read_csv(os.path.join(HOLD, 'cells.csv'))
    FA, FH = pd.read_csv(os.path.join(HERE, 'family_level.csv')), pd.read_csv(os.path.join(HOLD, 'family_level.csv'))
    keys = ['family', 'model', 'q', 'quantum']
    M = A.merge(H, on=keys, suffixes=('_disc', '_hold'))
    assert len(M) == len(A) == len(H)
    rows = []
    for fam, g in M.groupby('family', sort=False):
        n = len(g)
        need = 27 if n == 33 else int(np.ceil(27 / 33 * n))
        agree = int((g.verdict_holm_disc == g.verdict_holm_hold).sum())
        flips = int((((g.verdict_holm_disc == 'ahead') & (g.verdict_holm_hold == 'behind')) | ((g.verdict_holm_disc == 'behind') & (g.verdict_holm_hold == 'ahead'))).sum())
        fa, fh = FA[FA.family == fam].iloc[0], FH[FH.family == fam].iloc[0]
        r1, r2 = bool(agree >= need and flips == 0), bool(fa.verdict == fh.verdict)
        rows.append(dict(band=g.band_disc.iloc[0], family=fam, headline=fam in HEADLINE, n_cells=n, holm_verdict_agree=agree, needed=need, flips=flips, R1=r1,
                         family_verdict_disc=fa.verdict, family_verdict_hold=fh.verdict, R2=r2, replicates=bool(r1 and r2),
                         mean_delta_disc=fa.mean_delta, two_lo90_disc=fa.two_lo90, two_hi90_disc=fa.two_hi90, p_holm_disc=fa.p_holm_band,
                         mean_delta_hold=fh.mean_delta, two_lo90_hold=fh.two_lo90, two_hi90_hold=fh.two_hi90, p_holm_hold=fh.p_holm_band,
                         same_sign_cells=int((np.sign(g.delta_mean_disc) == np.sign(g.delta_mean_hold)).sum()),
                         pearson_r_cell_deltas=float(np.corrcoef(g.delta_mean_disc, g.delta_mean_hold)[0, 1]),
                         raw_verdict_agree=int((g.verdict_raw_disc == g.verdict_raw_hold).sum()),
                         ahead_raw_disc=int((g.verdict_raw_disc == 'ahead').sum()), ahead_raw_hold=int((g.verdict_raw_hold == 'ahead').sum()),
                         ahead_raw_both=int(((g.verdict_raw_disc == 'ahead') & (g.verdict_raw_hold == 'ahead')).sum()),
                         behind_raw_disc=int((g.verdict_raw_disc == 'behind').sum()), behind_raw_hold=int((g.verdict_raw_hold == 'behind').sum()),
                         behind_raw_both=int(((g.verdict_raw_disc == 'behind') & (g.verdict_raw_hold == 'behind')).sum())))
    REP = pd.DataFrame(rows)
    REP.to_csv(os.path.join(HOLD, 'replication.csv'), index=False)
    bands = []
    for band, fams in (('A', ['A']), ('B', ['B1', 'B2', 'B3']), ('C', ['C-pooled'])):
        g = REP[REP.family.isin(fams)]
        bands.append(dict(band=band, headline_families=' '.join(fams), R1_all=bool(g.R1.all()), R2_all=bool(g.R2.all()), replicates=bool(g.replicates.all()),
                          family_verdicts_disc=' '.join(g.family_verdict_disc), family_verdicts_hold=' '.join(g.family_verdict_hold)))
    BR = pd.DataFrame(bands)
    BR.to_csv(os.path.join(HOLD, 'replication_bands.csv'), index=False)
    f4, fp = '{:+.4f}', '{:.4f}'
    L = ['# Replication of the bands on seeds 10 to 19 (generated by analyze.py compare, aggregates only)', '', '## Bands', '']
    L += md(BR, list(BR.columns))
    L += ['', '## Families', '']
    L += md(REP, ['family', 'n_cells', 'holm_verdict_agree', 'needed', 'flips', 'R1', 'family_verdict_disc', 'family_verdict_hold', 'R2', 'replicates', 'mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc',
                  'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_disc', 'p_holm_hold'],
            {c: f4 for c in ['mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold']} | {'p_holm_disc': fp, 'p_holm_hold': fp})
    L += ['', '## Descriptive agreement of cells', '']
    L += md(REP, ['family', 'n_cells', 'same_sign_cells', 'pearson_r_cell_deltas', 'raw_verdict_agree', 'ahead_raw_disc', 'ahead_raw_hold', 'ahead_raw_both', 'behind_raw_disc', 'behind_raw_hold', 'behind_raw_both'],
            {'pearson_r_cell_deltas': '{:.3f}'})
    with open(os.path.join(HOLD, 'replication.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    mode = sys.argv[1]
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    if mode == 'compare':
        compare()
    else:
        if mode in ('disc', 'holdout'):
            refit_aggregates(mode)
        T, CNT, FL = analyse(mode)
        if mode == 'disc':
            check_bandc_against_reported(T)
    print(f'analyze {mode} finished')
