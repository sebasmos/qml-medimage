#!/usr/bin/env python
"""bands_auc.py: bands A, B, C by test AUC next to test F1, with the two-level patient-cluster bootstrap,
and the unweighted quantum SVM against the unweighted RBF SVM in both metrics (RUNBOOK.md of this folder).

  python bands_auc.py                    all three seed sets (disc 0 to 9, holdout 10 to 19, pooled20), writes into this folder
  python bands_auc.py --smoke --out DIR  disc only, one encoder and one q, writes into DIR (outside the result folders)

Nothing is fitted. The per-row test predictions and decision scores stored by the band refit
(/orcd/pool/005/sebasmos/data_private/bands_x3, cluster only) are read; only aggregates are written or printed.
The statistics code is imported from results/2026-11_bands_holm/analyze.py, which is not edited: the same
patient and seed resamples (RandomState(0), 2,000 draws) are used, so the F1 rows here must equal the tracked
F1 tables of the band folders; that equality is checked and written to f1_check.csv.
"""
import argparse
import glob
import hashlib
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
BH = os.path.join(RESULTS, '2026-11_bands_holm')
spec = importlib.util.spec_from_file_location('bands_analyze', os.path.join(BH, 'analyze.py'))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

ARMS = ['disc', 'holdout', 'pooled20']
METRICS = ['f1', 'auc']
DESCRIPTIVE = ['A-rbf']                       # added after results were seen; no confirmatory verdict
HEADLINE = A.HEADLINE
TRACKED = {'disc': (os.path.join(BH, 'cells.csv'), os.path.join(BH, 'family_level.csv')),
           'holdout': (os.path.join(A.HOLD, 'cells.csv'), os.path.join(A.HOLD, 'family_level.csv')),
           'pooled20': (os.path.join(A.HOLD, 'pooled20_cells.csv'), os.path.join(A.HOLD, 'pooled20_family_level.csv'))}


class Boot(A.Boot):
    """analyze.Boot plus the AUC of the stored decision scores under the same patient weights."""
    n_degenerate = 0

    def auc(self, key, seed):
        kind, name, clf = key
        k = ('auc', kind, name, clf, seed)
        if k not in self.F:
            d = self.load(kind, name, seed)
            W, _ = self.weights(name, seed, d['subject'])
            y, s = d['y'].astype(bool), d['score_' + clf].astype(np.float64)
            assert np.isfinite(s).all() and y.any() and (~y).any()
            sp, sn = s[y], s[~y]
            M = (sp[:, None] > sn[None, :]).astype(np.float64) + 0.5 * (sp[:, None] == sn[None, :])   # positives x negatives
            Wp, Wn = W[:, y].astype(np.float64), W[:, ~y].astype(np.float64)
            num, den = ((Wp @ M) * Wn).sum(1), Wp.sum(1) * Wn.sum(1)
            bad = den <= 0
            Boot.n_degenerate += int(bad.sum())
            self.F[k] = (float(M.mean()), np.where(bad, 0.5, num / np.where(bad, 1.0, den)))
        return self.F[k]


def reported(arm):
    """Reported per-fit test F1 and AUC of the refit part files, keyed like the private store."""
    rep = {}
    for s_arm in sorted({A.arm_of(s) for s in A.SEEDS[arm]}):
        for kind, pat in (('rerun', '*_q*_s*.csv'), ('bestcl', '*_fs*_s*.csv')):
            for f in sorted(glob.glob(os.path.join(A.PARTS[(s_arm, kind)], pat))):
                name = os.path.basename(f).rsplit('_s', 1)[0]
                for r in pd.read_csv(f).itertuples():
                    rep[(kind, name, r.classifier, int(r.seed))] = (float(r.test_f1), float(r.test_auc))
    return rep


def t_int(d):
    d = np.asarray(d, float)
    h = float(sps.t.ppf(0.95, len(d) - 1)) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def analyse(arm, smoke=False):
    seeds = A.SEEDS[arm]
    rr, cl = A.load_parts(arm)
    cells = [c for c in A.build_cells(rr, cl, seeds) if c['band'] != 'C-oracle']
    piv = {k: g.set_index(['seed', 'classifier']).test_f1 for k, g in rr.groupby(['model', 'q'])}
    for m in A.MODELS:                                           # descriptive family, outside the frozen ones
        for q in A.QS:
            p = piv[(m, q)]
            cells.append(dict(band='A-rbf', family='A-rbf', model=m, q=q, quantum='qsvm_unbal', comparator='svm_rbf_unbal',
                              a=np.array([p[(s, 'qsvm_unbal')] for s in seeds]), b=np.array([p[(s, 'svm_rbf_unbal')] for s in seeds]),
                              ka=[('rerun', f'{m}_q{q}', 'qsvm_unbal')] * len(seeds), kb=[('rerun', f'{m}_q{q}', 'svm_rbf_unbal')] * len(seeds), picks=''))
    if smoke:
        cells = [c for c in cells if c['model'] == 'rad-dino' and c['q'] == 4]
    rep = reported(arm)
    boot = Boot(seeds)
    rows, Dfam, Pfam, Lfam = [], {}, {}, {}
    worst = {'f1': 0.0, 'auc': 0.0}
    for c in cells:
        for met in METRICS:
            fn = boot.f1 if met == 'f1' else boot.auc
            D, pa, pb = [], [], []
            for j, s in enumerate(seeds):
                xa, fa = fn(c['ka'][j], s)
                xb, fb = fn(c['kb'][j], s)
                for key, x in ((c['ka'][j], xa), (c['kb'][j], xb)):
                    worst[met] = max(worst[met], abs(x - rep[key + (s,)][0 if met == 'f1' else 1]))
                D.append(fa - fb); pa.append(xa); pb.append(xb)
            D, pa, pb = np.array(D), np.array(pa), np.array(pb)
            d = pa - pb
            k = (met, c['family'])
            Dfam.setdefault(k, []).append(D); Pfam.setdefault(k, []).append(d); Lfam.setdefault(k, []).append((pa, pb))
            rows.append(dict(arm=arm, metric=met, band=c['band'], family=c['family'], model=c['model'], q=c['q'], quantum=c['quantum'],
                             comparator=c['comparator'], n_seeds=len(d), quantum_mean=pa.mean(), comparator_mean=pb.mean(),
                             delta_mean=d.mean(), delta_sd=d.std(ddof=1), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                             losses=int((d < 0).sum()), p_signflip_two_sided=A.signflip_two(d), p_t=A.t_p(d), **boot.intervals(D), picks=c['picks']))
    assert worst['f1'] < 1e-12, f"stored predictions and part files disagree in F1 by {worst['f1']}"
    assert worst['auc'] < 1e-9, f"stored scores and part files disagree in AUC by {worst['auc']}"
    T = pd.DataFrame(rows)
    T['p_holm_family'] = T.groupby(['metric', 'family']).p_signflip_two_sided.transform(lambda s: A.holm(s.to_numpy()))
    T['p_holm_band'] = T.groupby(['metric', 'band']).p_signflip_two_sided.transform(lambda s: A.holm(s.to_numpy()))
    T['verdict_raw'] = [A.verdict(d, p) for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
    T['verdict_holm'] = [A.verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_family)]

    fl = []
    for (met, fam), Ds in Dfam.items():
        d = np.mean(Pfam[(met, fam)], axis=0)
        g = T[(T.metric == met) & (T.family == fam)]
        lo, hi = t_int(d)
        fl.append(dict(arm=arm, metric=met, band=g.band.iloc[0], family=fam, headline=fam in HEADLINE, descriptive=fam in DESCRIPTIVE,
                       quantum=' / '.join(sorted(set(g.quantum))), comparator=' / '.join(sorted(set(g.comparator))), n_cells=len(g), n_seeds=len(d),
                       mean_quantum=float(np.mean([a for a, _ in Lfam[(met, fam)]])), mean_comparator=float(np.mean([b for _, b in Lfam[(met, fam)]])),
                       mean_delta=d.mean(), sd_over_seeds=d.std(ddof=1), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                       p_signflip_two_sided=A.signflip_two(d), p_t=A.t_p(d), t_lo90=lo, t_hi90=hi, **boot.intervals(np.mean(Ds, axis=0))))
    FL = pd.DataFrame(fl)
    FL['p_holm_band'] = FL.groupby(['metric', 'band']).p_signflip_two_sided.transform(lambda s: A.holm(s.to_numpy()))
    FL['verdict'] = ['ahead' if (p < A.ALPHA and lo > 0) else 'behind' if (p < A.ALPHA and hi < 0) else 'not separated'
                     for p, lo, hi in zip(FL.p_holm_band, FL.two_lo90, FL.two_hi90)]

    cnt = []
    for (met, fam), g in T.groupby(['metric', 'family'], sort=False):
        cnt.append(dict(arm=arm, metric=met, band=g.band.iloc[0], family=fam, n_cells=len(g), n_seeds=len(seeds), mean_delta=g.delta_mean.mean(),
                        positive=int((g.delta_mean > 0).sum()), negative=int((g.delta_mean < 0).sum()), zero=int((g.delta_mean == 0).sum()),
                        ahead_raw=int((g.verdict_raw == 'ahead').sum()), behind_raw=int((g.verdict_raw == 'behind').sum()),
                        ahead_holm_family=int((g.verdict_holm == 'ahead').sum()), behind_holm_family=int((g.verdict_holm == 'behind').sum()),
                        two90_above=int((g.two_lo90 > 0).sum()), two90_below=int((g.two_hi90 < 0).sum()),
                        floor_p_holm_family=min(1.0, len(g) * 2.0 / 2 ** len(seeds))))
    CNT = pd.DataFrame(cnt)

    lv = rr[rr.classifier.isin(['qsvm_unbal', 'svm_linear_unbal', 'svm_rbf_unbal', 'qsvm_bal', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv', 'logreg_bal'])]
    if smoke:
        lv = lv[(lv.model == 'rad-dino') & (lv.q == 4)]
    LV = lv.groupby('classifier', sort=False).agg(n_fits=('test_f1', 'size'), mean_test_f1=('test_f1', 'mean'), mean_test_auc=('test_auc', 'mean'),
                                                  share_no_positive_prediction=('n_pred_pos', lambda s: float((s == 0).mean()))).reset_index()
    LV.insert(0, 'arm', arm)

    chk = []
    if not smoke or arm == 'disc':
        tc, tf = pd.read_csv(TRACKED[arm][0]), pd.read_csv(TRACKED[arm][1])
        mine = T[(T.metric == 'f1') & ~T.family.isin(DESCRIPTIVE)]
        m = mine.merge(tc, on=['family', 'model', 'q', 'quantum'], suffixes=('', '_tracked'))
        assert len(m) == len(mine), (len(m), len(mine))
        cols = ['delta_mean', 'two_lo90', 'two_hi90', 'clu_lo90', 'clu_hi90', 'p_signflip_two_sided'] + ([] if smoke else ['p_holm_family', 'p_holm_band'])
        for col in cols:
            chk.append(dict(arm=arm, table='cells', column=col, rows=len(m), max_abs_diff=float(np.abs(m[col] - m[col + '_tracked']).max())))
        if not smoke:
            chk.append(dict(arm=arm, table='cells', column='verdict_holm', rows=len(m), max_abs_diff=float((m.verdict_holm != m.verdict_holm_tracked).sum())))
            mf = FL[(FL.metric == 'f1') & ~FL.family.isin(DESCRIPTIVE)].merge(tf, on='family', suffixes=('', '_tracked'))
            assert len(mf) == 10, len(mf)
            for col in ['mean_delta', 'two_lo90', 'two_hi90', 'p_signflip_two_sided', 'p_holm_band']:
                chk.append(dict(arm=arm, table='family_level', column=col, rows=len(mf), max_abs_diff=float(np.abs(mf[col] - mf[col + '_tracked']).max())))
            chk.append(dict(arm=arm, table='family_level', column='verdict', rows=len(mf), max_abs_diff=float((mf.verdict != mf.verdict_tracked).sum())))
    chk.append(dict(arm=arm, table='store against part files', column='test_f1', rows=len(T) // 2, max_abs_diff=worst['f1']))
    chk.append(dict(arm=arm, table='store against part files', column='test_auc', rows=len(T) // 2, max_abs_diff=worst['auc']))
    CHK = pd.DataFrame(chk)
    assert CHK.max_abs_diff.max() < 1e-9, CHK.to_string()
    info = dict(arm=arm, n_test_patients_resampled=len(boot.subj), degenerate_auc_resamples=Boot.n_degenerate)
    return T, FL, CNT, LV, CHK, info


def md(df, cols, fmt):
    L = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        L.append('| ' + ' | '.join((fmt.get(c, '{}').format(r[c]) if not isinstance(r[c], str) else r[c]) for c in cols) + ' |')
    return L


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    if a.smoke and os.path.abspath(a.out).startswith(RESULTS):
        raise SystemExit('smoke output must go outside the result folders')
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    Ts, FLs, CNTs, LVs, CHKs, infos = [], [], [], [], [], []
    for arm in (['disc'] if a.smoke else ARMS):
        Boot.n_degenerate = 0
        T, FL, CNT, LV, CHK, info = analyse(arm, a.smoke)
        Ts.append(T); FLs.append(FL); CNTs.append(CNT); LVs.append(LV); CHKs.append(CHK); infos.append(info)
        print(f'arm {arm}: {len(T)} cell rows, {len(FL)} family rows, {info}', flush=True)
    T, FL, CNT, LV, CHK = (pd.concat(x, ignore_index=True) for x in (Ts, FLs, CNTs, LVs, CHKs))
    T.to_csv(os.path.join(a.out, 'cells.csv'), index=False)
    FL.to_csv(os.path.join(a.out, 'family_level.csv'), index=False)
    CNT.to_csv(os.path.join(a.out, 'counts.csv'), index=False)
    LV.to_csv(os.path.join(a.out, 'levels.csv'), index=False)
    CHK.to_csv(os.path.join(a.out, 'f1_check.csv'), index=False)
    rep = []
    if not a.smoke:
        for (met, fam), g in FL[FL.arm.isin(['disc', 'holdout'])].groupby(['metric', 'family'], sort=False):
            d_, h_ = g[g.arm == 'disc'].iloc[0], g[g.arm == 'holdout'].iloc[0]
            p_ = FL[(FL.arm == 'pooled20') & (FL.metric == met) & (FL.family == fam)].iloc[0]
            rep.append(dict(metric=met, band=d_.band, family=fam, headline=bool(d_.headline), descriptive=bool(d_.descriptive),
                            mean_delta_disc=d_.mean_delta, two_lo90_disc=d_.two_lo90, two_hi90_disc=d_.two_hi90, p_holm_disc=d_.p_holm_band, verdict_disc=d_.verdict,
                            mean_delta_hold=h_.mean_delta, two_lo90_hold=h_.two_lo90, two_hi90_hold=h_.two_hi90, p_holm_hold=h_.p_holm_band, verdict_hold=h_.verdict,
                            same_family_verdict=bool(d_.verdict == h_.verdict),
                            mean_delta_pooled20=p_.mean_delta, two_lo90_pooled20=p_.two_lo90, two_hi90_pooled20=p_.two_hi90, p_holm_pooled20=p_.p_holm_band, verdict_pooled20=p_.verdict))
        REP = pd.DataFrame(rep)
        REP.to_csv(os.path.join(a.out, 'replication.csv'), index=False)
    f4, fp = '{:+.4f}', '{:.4f}'
    L = ['# Bands A, B, C by AUC next to F1 (generated by bands_auc.py, aggregates only)', '',
         'Difference = quantum minus comparator, paired by seed. Interval = two-level 90 percent (patients and seeds resampled, 2,000 draws). '
         'Family A-rbf is descriptive (added after results were seen).', '']
    for i in infos:
        L.append(f"Arm {i['arm']}: {i['n_test_patients_resampled']} test patients resampled; AUC resamples without a positive or a negative weight: {i['degenerate_auc_resamples']}.")
    L += ['', '## Family level', '']
    L += md(FL, ['arm', 'metric', 'family', 'n_cells', 'mean_quantum', 'mean_comparator', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm_band',
                 'two_lo90', 'two_hi90', 't_lo90', 't_hi90', 'verdict'],
            {'mean_quantum': fp, 'mean_comparator': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm_band': fp, 'two_lo90': f4, 'two_hi90': f4, 't_lo90': f4, 't_hi90': f4})
    L += ['', '## Counts of cells', '']
    L += md(CNT, ['arm', 'metric', 'family', 'n_cells', 'mean_delta', 'positive', 'negative', 'zero', 'ahead_raw', 'behind_raw', 'ahead_holm_family', 'behind_holm_family',
                  'two90_above', 'two90_below', 'floor_p_holm_family'], {'mean_delta': f4, 'floor_p_holm_family': fp})
    L += ['', '## Mean level per classifier over the 33 cells of bands A and B', '']
    L += md(LV, ['arm', 'classifier', 'n_fits', 'mean_test_f1', 'mean_test_auc', 'share_no_positive_prediction'],
            {'mean_test_f1': fp, 'mean_test_auc': fp, 'share_no_positive_prediction': '{:.3f}'})
    L += ['', '## Checks (largest absolute difference; verdict rows count differing verdicts)', '']
    L += md(CHK, ['arm', 'table', 'column', 'rows', 'max_abs_diff'], {'max_abs_diff': '{:.3g}'})
    with open(os.path.join(a.out, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('md5 of analyze.py used:', hashlib.md5(open(os.path.join(BH, 'analyze.py'), 'rb').read()).hexdigest())
    print('bands_auc finished')
