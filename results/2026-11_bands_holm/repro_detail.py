#!/usr/bin/env python
"""repro_detail.py: reproduction check of RUNBOOK section 2 broken down by band family (aggregates only).

Reads the refit aggregates of this folder and the reported aggregates of 2026-11_rerun_v2 and
2026-11_method_best_classical; writes repro_check_families.csv (one row per family: reported and refit raw
counts, largest change of a cell mean difference, raw verdicts changed) and repro_check_changed_cells.csv
(the cells whose raw verdict changed, and every comparison row whose mean difference moved by 0.005 F1 or more).
Added 12 Nov 2026 for the README; it changes no rule and no result file of analyze.py.
  python repro_detail.py
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
FAM_AB = [('A', 'qsvm_unbal', 'svm_linear_unbal'), ('B1', 'qsvm_bal', 'svm_linear_bal'), ('B2', 'qsvm_bal', 'svm_rbf_bal'),
          ('B3', 'qsvm_bal', 'svm_rbf_cv'), ('B4', 'qsvm_bal_b0.25', 'svm_linear_bal'), ('B5', 'qsvm_bal_b0.25', 'svm_rbf_bal'),
          ('B6', 'qsvm_bal_b0.25', 'svm_rbf_cv')]


def verdict(d, p):
    return 'ahead' if (p < 0.05 and d > 0) else 'behind' if (p < 0.05 and d < 0) else 'not separated'


def merged(new, old, keys):
    a, b = pd.read_csv(new), pd.read_csv(old)
    for k in keys:
        a[k], b[k] = a[k].astype(str), b[k].astype(str)
    m = a.merge(b, on=keys, suffixes=('_refit', '_reported'))
    assert len(m) == len(a) == len(b)
    m['verdict_raw_refit'] = [verdict(d, p) for d, p in zip(m.delta_mean_refit, m.p_signflip_two_sided_refit)]
    m['verdict_raw_reported'] = [verdict(d, p) for d, p in zip(m.delta_mean_reported, m.p_signflip_two_sided_reported)]
    m['abs_change_delta'] = (m.delta_mean_refit - m.delta_mean_reported).abs()
    return m


def row(fam, g):
    return dict(family=fam, n_cells=len(g),
                ahead_raw_reported=int((g.verdict_raw_reported == 'ahead').sum()), behind_raw_reported=int((g.verdict_raw_reported == 'behind').sum()),
                ahead_raw_refit=int((g.verdict_raw_refit == 'ahead').sum()), behind_raw_refit=int((g.verdict_raw_refit == 'behind').sum()),
                mean_delta_reported=g.delta_mean_reported.mean(), mean_delta_refit=g.delta_mean_refit.mean(),
                cells_with_changed_delta=int((g.abs_change_delta > 1e-12).sum()), max_abs_change_delta=g.abs_change_delta.max(),
                raw_verdicts_changed=int((g.verdict_raw_refit != g.verdict_raw_reported).sum()))


R = merged(os.path.join(HERE, 'refit_rerun_v2', 'comparison.csv'), os.path.join(RES, '2026-11_rerun_v2', 'comparison.csv'), ['model', 'q', 'qsvm', 'baseline'])
B = merged(os.path.join(HERE, 'refit_best_classical', 'comparison.csv'), os.path.join(RES, '2026-11_method_best_classical', 'comparison.csv'),
           ['model', 'q', 'candset', 'selection', 'qsvm'])
rows, band = [], []
for fam, qa, cb in FAM_AB:
    g = R[(R.qsvm == qa) & (R.baseline == cb)]
    assert len(g) == 33
    rows.append(row(fam, g)); band.append(g.assign(family=fam))
for sel in ['cv', 'oracle']:
    for cs in ['pca', 'full', 'pooled']:
        fam = f'C-{cs}' + ('-oracle' if sel == 'oracle' else '')
        g = B[(B.candset == cs) & (B.selection == sel)]
        assert len(g) == 12
        rows.append(row(fam, g)); band.append(g.assign(family=fam, baseline=f'best classical ({cs}, {sel})'))
inband = pd.concat(band, ignore_index=True)
other = R[~R.index.isin(pd.concat(band[:7]).index)]
rows.append(row('rerun_v2 rows outside the band families', other))
F = pd.DataFrame(rows)
F.to_csv(os.path.join(HERE, 'repro_check_families.csv'), index=False)
cols = ['family', 'model', 'q', 'qsvm', 'baseline', 'delta_mean_reported', 'delta_mean_refit', 'abs_change_delta',
        'p_signflip_two_sided_reported', 'p_signflip_two_sided_refit', 'verdict_raw_reported', 'verdict_raw_refit']
allc = pd.concat([inband, other.assign(family='outside the band families')], ignore_index=True)
ch = allc[(allc.verdict_raw_refit != allc.verdict_raw_reported) | (allc.abs_change_delta >= 0.005)][cols]
ch.to_csv(os.path.join(HERE, 'repro_check_changed_cells.csv'), index=False)
pd.set_option('display.width', 250, 'display.max_columns', 40)
print(F.to_string()); print(ch.to_string())
