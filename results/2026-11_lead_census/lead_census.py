#!/usr/bin/env python
"""lead_census.py: the census of stored quantum-against-classical contrasts in three nested versions
(RUNBOOK.md of this folder).

  python lead_census.py                 writes into this folder
  python lead_census.py --out DIR       writes into DIR (smoke test, outside the result folders)

Reads ONE tracked aggregate file, results/2026-11_favourable_regime/advantages_cells.csv (written by
fv_advantages.py on 11 Nov 2026; not regenerated, not edited). No per-row file, no refit, seconds on a login node.

Versions (nested):
  V1  all stored contrasts
  V2  V1 without the arms with the mis-scaled kernel and without the mixed-weight contrasts
  V3  V2 without the experiments run on the earlier embedding files
  V3r sensitivity: V2 without only the rows computed on the mixed MedSigLIP files (families shrink, Holm recomputed)
Holm is recomputed inside each family from the rows that remain in the version.
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
SRC = os.path.join(RES, '2026-11_favourable_regime', 'advantages_cells.csv')
SRC_MD5 = '8f7e3657b4139067cee6ef90819b7cc4'            # as listed in results/2026-11_favourable_regime/checksums.md5
ALPHA = 0.05
FAM = ['source_file', 'protocol', 'quantum_arm', 'comparator', 'metric']
STRONG = ['tuned or matched classical', 'best tuned classical set']
MIS_SCALED = ['qsvm_paper_unbal', 'qsvm_paper_bal']     # training kernel divided by its trace, test kernel raw
WEIGHT_NAMED = ['2026-11_rerun_v2/comparison.csv', '2026-11_method_chexpert_insurance/comparison.csv']   # weighting is in the model names
EARLIER = '2026-11_tier3_labels/'                       # the folder run on the earlier embedding files
MIXED_ENCODER = 'medsiglip-448'                         # its MedSigLIP rows used the mixed files
FULL_SIZE_MIMIC = {                                     # the five full-size experiments of a pure quantum kernel against tuned or best classical models
    'bands A and B, tuned RBF rows': lambda d: (d.source_file == '2026-11_rerun_v2/comparison.csv') & (d.comparator == 'svm_rbf_cv'),
    'band C': lambda d: d.source_file == '2026-11_method_best_classical/comparison.csv',
    'six finding labels, tuned RBF rows': lambda d: (d.source_file == '2026-11_method_chexpert_labels/comparison.csv') & (d.comparator == 'svm_rbf_cv'),
    'three composite labels, tuned RBF rows': lambda d: (d.source_file == '2026-11_method_comorbidity_labels/comparison.csv') & (d.comparator == 'svm_rbf_cv'),
    'tuned quantum SVM, earlier files': lambda d: d.source_file == '2026-11_tier3_labels/tier3_comparison.csv',
}


def holm(p):                                            # same function as fv_advantages.py
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    order = ok[np.argsort(p[ok], kind='stable')]
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def weighted(name):
    return 'unbal' not in str(name)


def with_holm(d):
    d = d.copy()
    d['family_size_v'] = d.groupby(FAM)['p_two_sided'].transform(lambda s: int(s.notna().sum()))
    d['p_holm_v'] = d.groupby(FAM)['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
    return d


def count(d):
    x, p, h = d.delta_quantum_minus_comparator, d.p_two_sided, d.p_holm_v
    nop = p.isna()
    ah = (x > 0) & (h < ALPHA)
    return dict(contrasts=len(d), families=d.groupby(FAM).ngroups, contrasts_with_p=int((~nop).sum()),
                ahead_on_mean=int((x > 0).sum()), behind_on_mean=int((x < 0).sum()), equal_on_mean=int((x == 0).sum()), no_mean_stored=int(x.isna().sum()),
                ahead_raw_p_lt_0_05=int(((x > 0) & (p < ALPHA)).sum()), behind_raw_p_lt_0_05=int(((x < 0) & (p < ALPHA)).sum()),
                ahead_after_holm=int(ah.sum()), behind_after_holm=int(((x < 0) & (h < ALPHA)).sum()),
                ahead_after_holm_and_stored_holm=int((ah & (d.holm_stored_in_source.isna() | (d.holm_stored_in_source < ALPHA))).sum()),
                interval_above_0_no_p=int((nop & (x > 0) & (d.interval_lo > 0)).sum()), interval_below_0_no_p=int((nop & (x < 0) & (d.interval_hi < 0)).sum()))


def main(OUT):
    md5 = hashlib.md5(open(SRC, 'rb').read()).hexdigest()
    assert md5 == SRC_MD5, f'input changed: {md5}'
    d = pd.read_csv(SRC)
    d['protocol'] = d['protocol'].fillna('')
    d['note'] = d['note'].fillna('')
    # ---- flags
    d['mis_scaled_kernel'] = d.quantum_arm.isin(MIS_SCALED).astype(int)
    named = d.source_file.isin(WEIGHT_NAMED)
    d['quantum_weighted'] = np.where(named, d.quantum_arm.map(weighted), np.nan)
    d['comparator_weighted'] = np.where(named, d.comparator.map(weighted), np.nan)
    d['mixed_weight'] = (named & (d.quantum_arm.map(weighted) != d.comparator.map(weighted))).astype(int)
    d['earlier_files_experiment'] = d.source_file.str.startswith(EARLIER).astype(int)
    d['mixed_files_row'] = ((d.earlier_files_experiment == 1) & (d.encoder == MIXED_ENCODER)).astype(int)
    d['planted_signal'] = d.experiment.str.contains('planted-signal').astype(int)
    d['kernel_kind'] = np.where(d.quantum_arm.str.startswith(('HB_', 'H7_')), 'hybrid', 'pure quantum')
    assert d.loc[d.source_file == WEIGHT_NAMED[1], 'mixed_weight'].sum() == 0
    assert not d.note[d.earlier_files_experiment == 0].str.contains('legacy').any()
    assert d.note[d.earlier_files_experiment == 1].str.contains('legacy').all()
    # ---- V1 must reproduce the stored columns
    v1 = with_holm(d)
    assert np.allclose(v1.p_holm_v.to_numpy(), v1.p_holm_family.to_numpy(), equal_nan=True, rtol=0, atol=1e-12)
    c1 = count(v1)
    assert c1['ahead_on_mean'] == int(d.nominally_ahead.sum()) and c1['ahead_after_holm'] == int(d.ahead_after_holm.sum())
    assert c1['behind_after_holm'] == int(d.behind_after_holm.sum()) and c1['ahead_after_holm_and_stored_holm'] == int(d.ahead_after_both_holm.sum())
    keep2 = (d.mis_scaled_kernel == 0) & (d.mixed_weight == 0)
    V = {'V1 all stored contrasts': v1,
         'V2 without the mis-scaled kernel arms and the mixed-weight contrasts': with_holm(d[keep2]),
         'V3 additionally without the experiments on the earlier embedding files': with_holm(d[keep2 & (d.earlier_files_experiment == 0)]),
         'V3r sensitivity: V2 without only the rows on the mixed MedSigLIP files': with_holm(d[keep2 & (d.mixed_files_row == 0)])}
    for k in list(V)[1:3]:                                 # whole families leave in V2 and V3, so no remaining Holm value may move
        assert np.allclose(V[k].p_holm_v.to_numpy(), V[k].p_holm_family.to_numpy(), equal_nan=True, rtol=0, atol=1e-12), k

    tot, cls, exp, head, full = [], [], [], [], []
    for name, x in V.items():
        tot.append(dict(version=name, **count(x)))
        for c in ['untuned, unweighted', 'untuned', 'tuned or matched classical', 'best tuned classical set']:
            cls.append(dict(version=name, comparator_class=c, **count(x[x.comparator_class == c])))
        for (e, c), g in x.groupby(['experiment', 'comparator_class'], sort=False):
            exp.append(dict(version=name, experiment=e, comparator_class=c, **count(g)))
        real = x[x.comparator_class.isin(STRONG) & (x.planted_signal == 0)]
        for kk in ['pure quantum', 'hybrid']:
            head.append(dict(version=name, subset=f'real labels, tuned, matched or best classical comparator, {kk} kernel', **count(real[real.kernel_kind == kk])))
        pl = x[x.comparator_class.isin(STRONG) & (x.planted_signal == 1)]
        head.append(dict(version=name, subset='planted-signal controls, tuned or matched classical comparator', **count(pl)))
        mn = x[x.source_file.str.contains('mnist_fmnist')]
        head.append(dict(version=name, subset='MNIST and Fashion-MNIST, tuned comparator', **count(mn[mn.comparator_class.isin(STRONG)])))
        head.append(dict(version=name, subset='MNIST and Fashion-MNIST, untuned comparator', **count(mn[~mn.comparator_class.isin(STRONG)])))
        allm = np.zeros(len(x), bool)
        for label, f in FULL_SIZE_MIMIC.items():
            m = f(x).to_numpy()
            allm |= m
            full.append(dict(version=name, experiment=label, **count(x[m])))
        full.append(dict(version=name, experiment='all five', **count(x[allm])))
    TOT, CLS, EXP, HEAD, FULL = (pd.DataFrame(t) for t in (tot, cls, exp, head, full))
    TOT.to_csv(os.path.join(OUT, 'census_versions.csv'), index=False)
    CLS.to_csv(os.path.join(OUT, 'census_by_comparator_class.csv'), index=False)
    EXP.to_csv(os.path.join(OUT, 'census_by_experiment.csv'), index=False)
    HEAD.to_csv(os.path.join(OUT, 'census_subsets.csv'), index=False)
    FULL.to_csv(os.path.join(OUT, 'census_full_size_mimic.csv'), index=False)

    # ---- what each exclusion removes (rows of V1, with the V1 Holm values)
    rem = []
    groups = [('mis-scaled kernel arm', v1.mis_scaled_kernel == 1), ('mixed-weight contrast', v1.mixed_weight == 1),
              ('both mis-scaled and mixed-weight', (v1.mis_scaled_kernel == 1) & (v1.mixed_weight == 1)),
              ('removed in V2 (either)', (v1.mis_scaled_kernel == 1) | (v1.mixed_weight == 1)),
              ('experiments on the earlier embedding files', v1.earlier_files_experiment == 1),
              ('of these, rows on the mixed MedSigLIP files', v1.mixed_files_row == 1)]
    for label, m in groups:
        rem.append(dict(exclusion=label, source_file='all', quantum_arm='all', comparator='all', **count(v1[m])))
    for label, m in [groups[3], groups[4]]:
        for (s, qa, cb), g in v1[m].groupby(['source_file', 'quantum_arm', 'comparator'], sort=False):
            rem.append(dict(exclusion=label, source_file=s, quantum_arm=qa, comparator=cb, **count(g)))
    REM = pd.DataFrame(rem)
    REM.to_csv(os.path.join(OUT, 'census_removed.csv'), index=False)
    flags = ['mis_scaled_kernel', 'mixed_weight', 'earlier_files_experiment', 'planted_signal', 'kernel_kind']
    fam = v1.groupby(FAM + ['experiment', 'comparator_class'] + flags, sort=False).agg(
        cells=('cell', 'size'), cells_on_mixed_files=('mixed_files_row', 'sum'), ahead_on_mean=('nominally_ahead', 'sum'), ahead_after_holm=('ahead_after_holm', 'sum'),
        behind_after_holm=('behind_after_holm', 'sum')).reset_index()
    for i, name in enumerate(V):
        keys = set(map(tuple, V[name][FAM + flags].drop_duplicates().itertuples(index=False)))
        fam['in_' + name.split(' ')[0]] = [int(tuple(r) in keys) for r in fam[FAM + flags].itertuples(index=False)]
    fam.to_csv(os.path.join(OUT, 'census_families_flags.csv'), index=False)

    cols = ['contrasts', 'families', 'ahead_on_mean', 'behind_on_mean', 'equal_on_mean', 'ahead_raw_p_lt_0_05', 'behind_raw_p_lt_0_05',
            'ahead_after_holm', 'behind_after_holm', 'ahead_after_holm_and_stored_holm']

    def md(df, first):
        L = ['| ' + ' | '.join(first + cols) + ' |', '|' + '---|' * (len(first) + len(cols))]
        for r in df.to_dict('records'):
            L.append('| ' + ' | '.join(str(r[c]) for c in first + cols) + ' |')
        return L
    L = ['# Census of stored contrasts in three nested versions (generated by lead_census.py)', '',
         f'Input: results/2026-11_favourable_regime/advantages_cells.csv (md5 {md5}), {len(d)} contrasts. Holm inside each family, two-sided stored p, alpha 0.05.', '',
         '## Totals', ''] + md(TOT, ['version'])
    L += ['', '## By comparator class', ''] + md(CLS, ['version', 'comparator_class'])
    L += ['', '## Subsets used in the text', ''] + md(HEAD, ['version', 'subset'])
    L += ['', '## Pure quantum kernel against tuned or best classical models on MIMIC-CXR at full size', ''] + md(FULL, ['version', 'experiment'])
    L += ['', '## What each exclusion removes (counts with the Holm values of V1)', ''] + md(REM[REM.source_file == 'all'], ['exclusion'])
    L += ['', 'By source, arm and comparator: census_removed.csv. By experiment: census_by_experiment.csv. Every family with its flags: census_families_flags.csv.', '']
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(L))
    print('\n'.join(L))
    print('lead_census finished')


if __name__ == '__main__':
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else HERE
    os.makedirs(out, exist_ok=True)
    main(out)
