#!/usr/bin/env python3
"""Follow-up aggregates of results/2026-11_noise_v3 (infrastructure amendment 2 of 14 Nov 2026).

No reported file is read for writing and none is changed: the script reads the tracked files
all_replicates.csv, per_seed.csv, cell_summary.csv and contrasts.csv of this folder and writes three new files.

  followup_single_draw.csv       what one 4,096-shot kernel does, as opposed to the mean over the 20 draws per
                                 seed that the reported shot arm uses: absolute change of the test metric of one
                                 split against the noiseless exact kernel of the same split, per level, and the
                                 fixed rule N1 applied to one draw per seed (20 draw indices).
  followup_linear_contrasts.csv  quantum kernel SVM minus the class-weighted linear SVM (C = 1), the classical
                                 arm that is in cell_summary.csv but in no reading: same paired statistics and
                                 Holm correction over the six cells as contrasts.csv.
  followup_facts.csv             single numbers quoted in the run notes: test prevalence and the F1 of labelling
                                 every row positive, the range of the arm means, the grid position of the tuned
                                 RBF SVM, and ranges over all quantum arms of the contrast with the tuned RBF SVM.

    ~/.conda/envs/qml-medimage/bin/python results/2026-11_noise_v3/nz_followup.py

The readings N1 to N3 of RUNBOOK.md are not touched; none of the numbers written here enters a reading.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nz_aggregate as A  # noqa: E402  (paired_row, holm, n1_label: the statistics of the reported files)
from qml_exact import svm  # noqa: E402

REF = A.REF
SHOT_LEVELS = ['noiseless', 'half', 'base', 'double']


def main():
    rep = pd.read_csv(os.path.join(HERE, 'all_replicates.csv'))
    ps = pd.read_csv(os.path.join(HERE, 'per_seed.csv'))
    cs = pd.read_csv(os.path.join(HERE, 'cell_summary.csv'))
    con = pd.read_csv(os.path.join(HERE, 'contrasts.csv'))
    cells = [(m, q) for m in A.ENCODERS for q in A.QS]

    def seeds_of(key, m, q, metric):
        d = ps[(ps.model == m) & (ps.q == q) & (ps.key == key)]
        return d.set_index('seed')[metric].sort_index()

    # ---------------- one draw instead of the mean over 20 draws
    rows = []
    for metric in A.METRICS:
        for lv in SHOT_LEVELS:
            d = rep[(rep.arm == 'q') & (rep.level == lv) & (rep['mode'] == 'shots') & (rep.proj == 'psd')]
            diffs, per_index = [], []
            for (m, q) in cells:
                ref = seeds_of(REF, m, q, metric)
                g = d[(d.model == m) & (d.q == q)]
                diffs.append((g[metric].to_numpy() - ref.reindex(g.seed).to_numpy()))
            diffs = np.concatenate(diffs)
            for r in sorted(d.rep.unique()):
                fam = []
                for (m, q) in cells:
                    ref = seeds_of(REF, m, q, metric)
                    a = d[(d.model == m) & (d.q == q) & (d.rep == r)].set_index('seed')[metric].sort_index()
                    idx = a.index.intersection(ref.index)
                    fam.append(A.paired_row(a[idx], ref[idx]))
                ph = A.holm([f['p_signflip'] for f in fam])
                per_index.append([A.n1_label({**f, 'p_holm': p}) for f, p in zip(fam, ph)])
            lab = [x for row in per_index for x in row]
            rows.append({'metric': metric, 'level': lv, 'mode': 'shots', 'proj': 'psd', 'n_cells': len(cells),
                         'n_seed_draws': int(len(diffs)), 'mean_abs_change': float(np.abs(diffs).mean()),
                         'sd_change': float(diffs.std(ddof=1)), 'max_abs_change': float(np.abs(diffs).max()),
                         'share_abs_change_above_002': float((np.abs(diffs) > A.MARGIN).mean()),
                         'n_draw_indices': len(per_index),
                         'n_draw_indices_all_cells_unchanged': int(sum(all(x == 'unchanged within 0.02' for x in row) for row in per_index)),
                         'cell_readings_unchanged': int(sum(x == 'unchanged within 0.02' for x in lab)),
                         'cell_readings_not_resolved': int(sum(x == 'not resolved' for x in lab)),
                         'cell_readings_degraded': int(sum(x == 'degraded' for x in lab)),
                         'cell_readings_improved': int(sum(x == 'improved' for x in lab))})
    sd = pd.DataFrame(rows)
    assert (sd.cell_readings_unchanged + sd.cell_readings_not_resolved + sd.cell_readings_degraded + sd.cell_readings_improved
            == sd.n_draw_indices * sd.n_cells).all()
    sd.to_csv(os.path.join(HERE, 'followup_single_draw.csv'), index=False, float_format='%.8g')

    # ---------------- quantum minus linear SVM (C = 1)
    qkeys = [('noiseless', 'exp', 'raw')] + [(lv, mode, 'psd') for lv in A.LEVELS for mode in ('exp', 'shots')]
    lin = []
    for metric in A.METRICS:
        for (lv, mode, proj) in qkeys:
            fam = []
            for (m, q) in cells:
                a, b = seeds_of(f'q|{lv}|{mode}|{proj}', m, q, metric), seeds_of('linear_bal', m, q, metric)
                idx = a.index.intersection(b.index)
                fam.append({'metric': metric, 'model': m, 'q': q, 'contrast': 'q_minus_linear_bal', 'level': lv, 'mode': mode,
                            'proj': proj, **A.paired_row(a[idx], b[idx])})
            ph = A.holm([f['p_signflip'] for f in fam])
            for f, p in zip(fam, ph):
                f['p_holm'], f['family_size'] = float(p), len(fam)
            lin += fam
    lin = pd.DataFrame(lin)
    lin.to_csv(os.path.join(HERE, 'followup_linear_contrasts.csv'), index=False, float_format='%.8g')

    # ---------------- single facts
    F = []

    def fact(key, value, note):
        F.append({'key': key, 'value': value, 'note': note})

    t = rep.drop_duplicates(['model', 'q', 'seed'])
    assert len(t) == 60
    prev = t.test_pos / t.n_test
    fact('n_tasks', len(t), 'tasks (encoder, q, seed)')
    fact('test_rows_min', int(t.n_test.min()), 'test rows per task, smallest')
    fact('test_rows_max', int(t.n_test.max()), 'test rows per task, largest')
    fact('test_prevalence_mean', float(prev.mean()), 'share of the positive class among the test rows, mean over tasks')
    fact('f1_all_positive_mean', float((2 * prev / (1 + prev)).mean()), 'F1 of labelling every test row positive, 2p/(1+p), mean over tasks')
    arms = cs[~cs.key.str.startswith('gate_')]
    fact('arm_f1_mean_min', float(arms.f1_mean.min()), 'smallest cell mean of test F1 over all arms of cell_summary.csv')
    fact('arm_f1_mean_max', float(arms.f1_mean.max()), 'largest cell mean of test F1 over all arms')
    fact('arm_auc_mean_min', float(arms.auc_mean.min()), 'smallest cell mean of test AUC over all arms')
    fact('arm_auc_mean_max', float(arms.auc_mean.max()), 'largest cell mean of test AUC over all arms')
    fact('f1_sd_seeds_min', float(arms.f1_sd_seeds.min()), 'smallest standard deviation of test F1 between seeds, over arms and cells')
    fact('f1_sd_seeds_max', float(arms.f1_sd_seeds.max()), 'largest standard deviation of test F1 between seeds')
    # grid position of the tuned RBF SVM
    grid = svm.RBF_GRID if isinstance(svm.RBF_GRID, dict) else svm.RBF_GRID[0]
    Cs = sorted(float(c) for c in grid['C'])
    gs = sorted(float(g) for g in grid['gamma'] if not isinstance(g, str))
    h = rep[rep.arm == 'rbf_cv'].drop_duplicates(['model', 'q', 'seed']).hyperparams
    assert len(h) == 60
    hp = [dict(kv.split('=') for kv in s.split(';')) for s in h]
    c = np.array([float(x['C']) for x in hp])
    g = np.array([float(x['gamma']) if x['gamma'] not in ('scale', 'auto') else np.nan for x in hp])
    fact('rbf_gamma_not_numeric', int(np.isnan(g).sum()), 'tasks of 60 that select a gamma given by name (scale)')
    fact('rbf_grid_C', ' '.join('%g' % x for x in Cs), 'grid of C of the tuned RBF SVM (qml_exact.svm.RBF_GRID)')
    fact('rbf_grid_gamma', ' '.join(str(x) for x in grid['gamma']), 'grid of gamma of the tuned RBF SVM')
    fact('rbf_C_at_upper_edge', int((c == Cs[-1]).sum()), 'tasks of 60 that select the largest C')
    fact('rbf_C_at_lower_edge', int((c == Cs[0]).sum()), 'tasks of 60 that select the smallest C')
    fact('rbf_gamma_at_lower_edge', int((g == gs[0]).sum()), 'tasks of 60 that select the smallest numeric gamma')
    fact('rbf_gamma_at_upper_edge', int((g == gs[-1]).sum()), 'tasks of 60 that select the largest numeric gamma')
    fact('rbf_corner_largest_C_smallest_gamma', int(((c == Cs[-1]) & (g == gs[0])).sum()), 'tasks of 60 at that corner of the grid')
    fact('rbf_any_edge', int(((c == Cs[-1]) | (c == Cs[0]) | (g == gs[0]) | (g == gs[-1])).sum()), 'tasks of 60 with C or gamma at an edge of the grid')
    # tuned RBF against the two C = 1 classical arms, by cell mean
    for (m, q) in cells:
        r = cs[(cs.model == m) & (cs.q == q)].set_index('key')
        fact(f'f1_mean_{m}_q{q}_rbf_cv', float(r.loc['rbf_cv', 'f1_mean']), 'cell mean of test F1, tuned RBF SVM')
        fact(f'f1_mean_{m}_q{q}_rbf_bal', float(r.loc['rbf_bal', 'f1_mean']), 'cell mean of test F1, RBF SVM with C = 1')
        fact(f'f1_mean_{m}_q{q}_linear_bal', float(r.loc['linear_bal', 'f1_mean']), 'cell mean of test F1, linear SVM with C = 1')
    # ranges over all quantum arms of contrasts.csv, quantum minus tuned RBF
    rb = con[con.contrast == 'q_minus_rbfcv']
    m8 = rb[(rb.metric == 'test_f1') & (rb.model == 'medsiglip-448') & (rb.q == 8)]
    fact('medsiglip_q8_minus_rbfcv_f1_arms', len(m8), 'quantum arms (noiseless exact, noiseless shots and three levels, psd and raw)')
    fact('medsiglip_q8_minus_rbfcv_f1_min', float(m8.delta_mean.min()), 'most negative mean difference over those arms')
    fact('medsiglip_q8_minus_rbfcv_f1_max', float(m8.delta_mean.max()), 'least negative mean difference over those arms')
    fact('medsiglip_q8_minus_rbfcv_f1_p_min', float(m8.p_signflip.min()), 'smallest uncorrected p over those arms')
    fact('medsiglip_q8_minus_rbfcv_f1_p_max', float(m8.p_signflip.max()), 'largest uncorrected p over those arms')
    fact('medsiglip_q8_minus_rbfcv_f1_holm_min', float(m8.p_holm.min()), 'smallest Holm-adjusted p over those arms')
    for metric in A.METRICS:
        x = rb[rb.metric == metric]
        fact(f'q_minus_rbfcv_{metric}_t90_edge_max_all_arms', float(np.maximum(x.t90_low.abs(), x.t90_high.abs()).max()),
             'largest absolute edge of the Student t 90 percent interval, all cells and all quantum arms')
        y = x[((x.level == 'noiseless') & (x['mode'] == 'exp')) | ((x.level == 'base') & (x['mode'] == 'shots') & (x.proj == 'psd'))]
        fact(f'q_minus_rbfcv_{metric}_t90_edge_max_reading_arms', float(np.maximum(y.t90_low.abs(), y.t90_high.abs()).max()),
             'the same for the two arms of reading N2 (noiseless exact; base level, 4,096 shots, psd)')
        fact(f'q_minus_rbfcv_{metric}_holm_min_all_arms', float(x.p_holm.min()), 'smallest Holm-adjusted p, all cells and all quantum arms')
    nn = con[con.contrast == 'q_minus_noiseless']
    for metric in A.METRICS:
        for mode in ('exp', 'shots'):
            for lv in A.LEVELS:
                x = nn[(nn.metric == metric) & (nn['mode'] == mode) & (nn.level == lv) & (nn.proj == 'psd')]
                fact(f'q_minus_noiseless_{metric}_{mode}_{lv}_t90_edge_max', float(np.maximum(x.t90_low.abs(), x.t90_high.abs()).max()),
                     'largest absolute edge of the Student t 90 percent interval of the change against the noiseless kernel, six cells, psd')
    pd.DataFrame(F).to_csv(os.path.join(HERE, 'followup_facts.csv'), index=False)
    print(sd.to_string(index=False))
    b = lin[(lin.level == 'base') & (lin['mode'] == 'shots')]
    print(b[['metric', 'model', 'q', 'delta_mean', 't90_low', 't90_high', 'p_signflip', 'p_holm']].to_string(index=False))
    print(pd.DataFrame(F).to_string(index=False))


if __name__ == '__main__':
    main()
