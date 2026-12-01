#!/usr/bin/env python
"""
nza_followup_single_replicate.py -- results/2026-11_noise_v3_all_rows: follow-up tables ADDED AFTER THE RESULTS
WERE SEEN (20 Nov 2026).  No new simulation: it reads the tracked all_replicates.csv and contrasts.csv of this
folder only.

Question.  In the readings the 4,096-shot arm is, per seed, the mean over 20 Monte Carlo replicates, while the
noiseless exact kernel and the tuned RBF are one fit per seed.  On AUC, MedSigLIP reads behind the tuned RBF at
4,096 shots without gate noise.  Does a verdict of this kind depend on averaging the replicates?

What is computed, for test F1 and test AUC, for the 4,096-shot psd arm at every level present (noiseless, base)
and for both contrasts of the readings (quantum minus tuned RBF, labels of N2; quantum minus the noiseless exact
kernel, labels of N1), with the statistics of the readings (paired over 10 seeds, exact two-sided sign-flip p,
Holm over the 2 cells; paired_row, holm, n1_label and n2_label are imported from the stored nz_aggregate.py):
  - the label with the mean of 20 replicates (must equal contrasts.csv);
  - the label when the shot arm uses ONE replicate per seed, for each replicate index 0 to 19 in turn: how many
    of the 20 runs give each label, per cell, and the range over the 20 runs of the number of cells behind;
  - mean difference and standard deviation over seeds of the paired difference for the mean of 20 and for a
    single replicate (average over the 20); the exact-kernel contrast against the tuned RBF beside them.
The mean difference of a single replicate, averaged over the 20 replicates, equals that of the mean of 20.

Writes followup_single_replicate_cells.csv, followup_single_replicate_counts.csv and replaces (or appends) the
section "Added after the results were seen" at the end of README.md.  Descriptive; it enters no reading.

  python nza_followup_single_replicate.py
"""
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_noise_v3', 'nz_aggregate.py')
_spec = importlib.util.spec_from_file_location('nz_aggregate_stored', STORED)
na = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(na)
paired_row, holm, n1_label, n2_label, md_table, fp = na.paired_row, na.holm, na.n1_label, na.n2_label, na.md_table, na.fp

ENCODERS = ['rad-dino', 'medsiglip-448']
NAME = {'rad-dino': 'RAD-DINO q 8', 'medsiglip-448': 'MedSigLIP q 8'}
METRICS = ['test_f1', 'test_auc']
MNAME = {'test_f1': 'F1', 'test_auc': 'AUC'}
N_REP = 20
N1L = ['degraded', 'improved', 'unchanged within 0.02', 'not resolved']
N2L = ['behind', 'ahead', 'no detectable difference']
MARK = '## Added after the results were seen (20 Nov 2026): one replicate per seed against the mean of 20'


def labelled(rows, fn):
    adj = holm(np.asarray([r['p_signflip'] for r in rows], float))
    out = []
    for r, a in zip(rows, adj):
        r = dict(r)
        r['p_holm'] = float(a)
        r['reading'] = fn(r)
        out.append(r)
    return out


def main():
    rep = pd.read_csv(os.path.join(HERE, 'all_replicates.csv'))
    con = pd.read_csv(os.path.join(HERE, 'contrasts.csv'))
    seeds = sorted(rep.seed.unique())
    assert len(seeds) == 10
    levels = [lv for lv in ['noiseless', 'half', 'base', 'double']
              if len(rep[(rep.arm == 'q') & (rep.level == lv) & (rep['mode'] == 'shots') & (rep.proj == 'psd')])]
    cells, counts = [], []
    for metric in METRICS:
        ref = {m: rep[(rep.model == m) & (rep.key == 'q|noiseless|exp|raw')].set_index('seed')[metric].reindex(seeds).to_numpy() for m in ENCODERS}
        rbf = {m: rep[(rep.model == m) & (rep.arm == 'rbf_cv')].set_index('seed')[metric].reindex(seeds).to_numpy() for m in ENCODERS}
        ex = labelled([paired_row(ref[m], rbf[m]) for m in ENCODERS], n2_label)
        for lv in levels:
            samp = {}
            for m in ENCODERS:
                d = rep[(rep.model == m) & (rep.arm == 'q') & (rep.level == lv) & (rep['mode'] == 'shots') & (rep.proj == 'psd')]
                d = d.pivot(index='seed', columns='rep', values=metric).reindex(seeds)
                assert d.shape == (10, N_REP) and d.notna().all().all(), (m, lv, d.shape)
                samp[m] = d.to_numpy()
            for contrast, base, fn, labs in [('q_minus_rbfcv', rbf, n2_label, N2L), ('q_minus_noiseless', ref, n1_label, N1L)]:
                m20 = labelled([paired_row(samp[m].mean(axis=1), base[m]) for m in ENCODERS], fn)
                single = [labelled([paired_row(samp[m][:, r], base[m]) for m in ENCODERS], fn) for r in range(N_REP)]
                first = labs[0]                      # 'behind' for N2, 'degraded' for N1
                per_run = [sum(1 for x in run if x['reading'] == first) for run in single]
                counts.append({'metric': metric, 'contrast': contrast, 'level': lv, 'n_cells': len(ENCODERS), 'label_counted': first,
                               'cells_with_label_mean_of_20': sum(1 for x in m20 if x['reading'] == first),
                               'cells_with_label_single_replicate_min': int(np.min(per_run)), 'cells_with_label_single_replicate_median': float(np.median(per_run)),
                               'cells_with_label_single_replicate_max': int(np.max(per_run)), 'cells_with_label_single_replicate_counts': ' '.join(str(x) for x in per_run),
                               'cells_behind_exact_kernel_vs_rbf': sum(1 for x in ex if x['reading'] == 'behind')})
                for i, m in enumerate(ENCODERS):
                    t = con[(con.metric == metric) & (con.model == m) & (con.contrast == contrast) & (con.level == lv) & (con['mode'] == 'shots') & (con.proj == 'psd')].iloc[0]
                    assert abs(t.delta_mean - m20[i]['delta_mean']) < 1e-7 and t.reading == m20[i]['reading'], (metric, m, contrast, lv)
                    gaps = [run[i]['delta_mean'] for run in single]
                    assert abs(np.mean(gaps) - m20[i]['delta_mean']) < 1e-12
                    row = {'metric': metric, 'contrast': contrast, 'level': lv, 'model': m,
                           'mean_of_20_delta': m20[i]['delta_mean'], 'mean_of_20_t90_low': m20[i]['t90_low'], 'mean_of_20_t90_high': m20[i]['t90_high'],
                           'mean_of_20_sd_diff': m20[i]['delta_sd'], 'mean_of_20_p_holm': m20[i]['p_holm'], 'mean_of_20_reading': m20[i]['reading'],
                           'single_replicate_delta_min': float(np.min(gaps)), 'single_replicate_delta_max': float(np.max(gaps)),
                           'single_replicate_sd_diff_mean': float(np.mean([run[i]['delta_sd'] for run in single])),
                           'single_replicate_p_holm_min': float(np.min([run[i]['p_holm'] for run in single])),
                           'single_replicate_p_holm_median': float(np.median([run[i]['p_holm'] for run in single]))}
                    for lab in labs:
                        row['single_replicate_runs_' + lab.replace(' ', '_').replace('.', '')] = sum(1 for run in single if run[i]['reading'] == lab)
                    if contrast == 'q_minus_rbfcv':
                        row.update({'exact_kernel_delta': ex[i]['delta_mean'], 'exact_kernel_sd_diff': ex[i]['delta_sd'],
                                    'exact_kernel_p_holm': ex[i]['p_holm'], 'exact_kernel_reading': ex[i]['reading']})
                    cells.append(row)
    cel = pd.DataFrame(cells)
    cnt = pd.DataFrame(counts)
    cel.to_csv(os.path.join(HERE, 'followup_single_replicate_cells.csv'), index=False, float_format='%.6g')
    cnt.to_csv(os.path.join(HERE, 'followup_single_replicate_counts.csv'), index=False, float_format='%.6g')

    # ---- README section
    n2 = cel[cel.contrast == 'q_minus_rbfcv']
    rows = [[MNAME[r.metric], NAME[r.model], r.level if r.level != 'noiseless' else 'no gate noise',
             f'{r.exact_kernel_delta:+.4f} (Holm p {fp(r.exact_kernel_p_holm)}): {r.exact_kernel_reading}',
             f'{r.mean_of_20_delta:+.4f} [{r.mean_of_20_t90_low:+.4f}, {r.mean_of_20_t90_high:+.4f}] (Holm p {fp(r.mean_of_20_p_holm)}): {r.mean_of_20_reading}',
             f'{int(r.single_replicate_runs_behind)} / {int(r.single_replicate_runs_ahead)} / {int(r.single_replicate_runs_no_detectable_difference)}',
             f'{r.single_replicate_delta_min:+.4f} to {r.single_replicate_delta_max:+.4f}',
             f'{r.exact_kernel_sd_diff:.4f} / {r.mean_of_20_sd_diff:.4f} / {r.single_replicate_sd_diff_mean:.4f}'] for _, r in n2.iterrows()]
    n1 = cel[cel.contrast == 'q_minus_noiseless']
    rows1 = [[MNAME[r.metric], NAME[r.model], r.level if r.level != 'noiseless' else 'no gate noise',
              f'{r.mean_of_20_delta:+.4f} [{r.mean_of_20_t90_low:+.4f}, {r.mean_of_20_t90_high:+.4f}] (Holm p {fp(r.mean_of_20_p_holm)}): {r.mean_of_20_reading}',
              f'{int(r.single_replicate_runs_degraded)} / {int(r.single_replicate_runs_improved)} / {int(r.single_replicate_runs_unchanged_within_002)} / {int(r.single_replicate_runs_not_resolved)}',
              f'{r.single_replicate_p_holm_min:.3f} / {r.single_replicate_p_holm_median:.3f}',
              f'{r.mean_of_20_sd_diff:.4f} / {r.single_replicate_sd_diff_mean:.4f}'] for _, r in n1.iterrows()]
    b20 = n2[n2.mean_of_20_reading == 'behind']
    if len(b20) == 0:
        reading = 'With the mean of 20 replicates no cell is behind the tuned RBF on either metric; with one replicate per seed the counts are in the table.'
    else:
        parts = []
        for _, r in b20.iterrows():
            k = int(r.single_replicate_runs_behind)
            where = f'{MNAME[r.metric]}, {NAME[r.model]}, {"no gate noise" if r.level == "noiseless" else r.level + " level"}'
            if k <= 2:
                parts.append(f'{where}: behind with the mean of 20 and in {k} of the 20 single-replicate runs, so this verdict depends on averaging the replicates '
                             f'(same mean difference {r.mean_of_20_delta:+.4f}, smaller spread: {r.mean_of_20_sd_diff:.4f} against {r.single_replicate_sd_diff_mean:.4f} for one replicate)')
            elif k >= 18:
                parts.append(f'{where}: behind with the mean of 20 and in {k} of the 20 single-replicate runs, so this verdict does not depend on averaging the replicates')
            else:
                parts.append(f'{where}: behind with the mean of 20 and in {k} of the 20 single-replicate runs, so this verdict depends in part on averaging the replicates '
                             f'(same mean difference {r.mean_of_20_delta:+.4f}; spread {r.mean_of_20_sd_diff:.4f} with the mean of 20 against {r.single_replicate_sd_diff_mean:.4f} for one replicate)')
        reading = 'Cells behind the tuned RBF with the mean of 20 replicates. ' + '. '.join(parts) + '.'
    L = [MARK, '',
         'This section and the two tables `followup_single_replicate_cells.csv` and `followup_single_replicate_counts.csv` were added after the results above were seen, by '
         '`nza_followup_single_replicate.py`, from the tracked `all_replicates.csv` only (no new simulation). They are descriptive and enter no reading. '
         'Running `nza_aggregate.py` again rewrites this file without the section; run the follow-up script after it.', '',
         'Question: the 4,096-shot arm of the readings is the mean over 20 replicates per seed, while the tuned RBF and the noiseless exact kernel are one fit per seed. '
         'The tests of N2 and N1 (paired over 10 seeds, sign-flip p, Holm over the 2 cells) were repeated with ONE replicate per seed in the shot arm, for each of the 20 replicates in turn.', '',
         'Quantum minus tuned RBF (labels of N2), 4,096 shots, psd:', '',
         md_table(['metric', 'cell', 'level', 'exact kernel (one fit per seed)', 'mean of 20 replicates', 'single-replicate runs: behind / ahead / no detectable difference (of 20)',
                   'mean difference of a single replicate, range', 'sd over seeds of the paired difference: exact / mean of 20 / one replicate'], rows), '',
         reading, '',
         'Quantum minus the noiseless exact kernel (labels of N1), 4,096 shots, psd:', '',
         md_table(['metric', 'cell', 'level', 'mean of 20 replicates', 'single-replicate runs: degraded / improved / unchanged within 0.02 / not resolved (of 20)',
                   'Holm p of a single replicate: smallest / median', 'sd over seeds of the paired difference: mean of 20 / one replicate'], rows1), '',
         'Limits of this check: the 20 single-replicate runs share the seeds, the tuned RBF and the noiseless kernel, so they are not independent; with 10 seeds and 2 cells '
         'the smallest Holm-adjusted p is 0.0039; "no detectable difference" is not a shown equivalence.']
    p = os.path.join(HERE, 'README.md')
    txt = open(p).read()
    if MARK in txt:                                   # replace this script's own section only
        i = txt.index(MARK)
        j = txt.find('\n## Added after the results were seen', i + len(MARK))
        txt = txt[:i].rstrip('\n') + '\n' + (('\n' + txt[j:].lstrip('\n')) if j != -1 else '')
    with open(p, 'w') as f:
        f.write(txt.rstrip('\n') + '\n\n' + '\n'.join(L) + '\n')
    print(cnt.drop(columns=['cells_with_label_single_replicate_counts']).to_string(index=False))
    print(n2[['metric', 'model', 'level', 'exact_kernel_delta', 'exact_kernel_reading', 'mean_of_20_delta', 'mean_of_20_p_holm', 'mean_of_20_reading',
              'single_replicate_runs_behind', 'single_replicate_runs_ahead', 'mean_of_20_sd_diff', 'single_replicate_sd_diff_mean']].to_string(index=False))
    print(reading)


if __name__ == '__main__':
    main()
