#!/usr/bin/env python
"""
fsl_followup_single_replicate.py -- results/2026-11_finite_shot_large_q: follow-up table ADDED AFTER THE RESULTS
WERE SEEN (20 Nov 2026).  No new simulation: it reads the tracked all_replicates.csv of this folder only.

Question.  Reading R2 counts 8 of 10 cells behind the tuned RBF at 4,096 shots against 0 with exact kernels.
In R2 the sampled arm is, per seed, the mean over 20 Monte Carlo replicates, while the exact arm is one fit per
seed.  Does the count come from that averaging (smaller variance of the paired difference, same mean) or from
a shift of the mean?

What is computed, per shot count (psd arm, test F1, the 10 cells of the run, same statistics as R2: paired over
10 seeds, exact two-sided sign-flip p, Holm over the 10 cells, behind = adjusted p below 0.05 and negative mean;
paired_row and holm are imported from the stored fs_aggregate.py):
  - the count with the mean of 20 replicates (must equal reading_R2_parity.csv);
  - the count when the sampled arm uses ONE replicate per seed, for each replicate index 0 to 19 in turn
    (20 counts: minimum, median, maximum);
  - per cell: mean gap and standard deviation over seeds of the paired difference for the exact arm, the mean of
    20 and a single replicate (average over the 20), and in how many of the 20 single-replicate runs the cell is
    behind.
The mean gap of a single replicate, averaged over the 20 replicates, equals the gap of the mean of 20 exactly.

Writes followup_single_replicate_levels.csv, followup_single_replicate_cells.csv and replaces (or appends) the
section "Added after the results were seen" at the end of README.md.  Descriptive; it enters no reading.

  python fsl_followup_single_replicate.py
"""
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_finite_shot', 'fs_aggregate.py')
_spec = importlib.util.spec_from_file_location('fs_aggregate_stored', STORED)
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)
paired_row, holm = fa.paired_row, fa.holm

SHOTS = [64, 256, 1024, 4096, 16384]
ENCODERS = ['rad-dino', 'medsiglip-v2']
ENC_NAME = {'rad-dino': 'RAD-DINO', 'medsiglip-v2': 'MedSigLIP v2'}
QL = ['96', '128', '256', '512', 'full']
N_REP = 20
MARK = '## Added after the results were seen (20 Nov 2026): one replicate per seed against the mean of 20'


def behind(p_list, means):
    adj = holm(np.asarray(p_list, float))
    return [bool(a < 0.05 and m < 0) for a, m in zip(adj, means)], adj


def main():
    rep = pd.read_csv(os.path.join(HERE, 'all_replicates.csv'), dtype={'q': str, 'beta_name': str})
    cells = [(m, q) for m in ENCODERS for q in QL]
    seeds = sorted(rep.seed.unique())
    assert len(seeds) == 10

    def one(arm, m, q, shots=0):
        d = rep[(rep.arm == arm) & (rep.model == m) & (rep.q == q) & (rep.shots == shots)]
        return d

    exact = {c: one('q_exact', *c).set_index('seed').test_f1.reindex(seeds).to_numpy() for c in cells}
    rbf = {c: one('rbf_cv', *c).set_index('seed').test_f1.reindex(seeds).to_numpy() for c in cells}
    ex_rows = {c: paired_row(exact[c], rbf[c]) for c in cells}
    ex_behind, ex_adj = behind([ex_rows[c]['p_signflip'] for c in cells], [ex_rows[c]['delta_mean'] for c in cells])
    lev_rows, cell_rows = [], []
    for S in SHOTS:
        samp = {}
        for c in cells:
            d = one('q_shots_psd', *c, shots=S).pivot(index='seed', columns='rep', values='test_f1').reindex(seeds)
            assert d.shape == (10, N_REP) and d.notna().all().all(), (c, S, d.shape)
            samp[c] = d.to_numpy()
        m20 = {c: paired_row(samp[c].mean(axis=1), rbf[c]) for c in cells}
        b20, adj20 = behind([m20[c]['p_signflip'] for c in cells], [m20[c]['delta_mean'] for c in cells])
        counts, raw_counts = [], []
        cell_behind = {c: 0 for c in cells}
        sd_single = {c: [] for c in cells}
        gap_single = {c: [] for c in cells}
        for r in range(N_REP):
            rows = {c: paired_row(samp[c][:, r], rbf[c]) for c in cells}
            b, _ = behind([rows[c]['p_signflip'] for c in cells], [rows[c]['delta_mean'] for c in cells])
            counts.append(int(sum(b)))
            raw_counts.append(int(sum(rows[c]['p_signflip'] < 0.05 and rows[c]['delta_mean'] < 0 for c in cells)))
            for c, bb in zip(cells, b):
                cell_behind[c] += int(bb)
                sd_single[c].append(rows[c]['delta_sd'])
                gap_single[c].append(rows[c]['delta_mean'])
        for i, c in enumerate(cells):
            assert abs(np.mean(gap_single[c]) - m20[c]['delta_mean']) < 1e-12
            cell_rows.append({'shots': S, 'model': c[0], 'q': c[1],
                              'gap_exact': ex_rows[c]['delta_mean'], 'sd_diff_exact': ex_rows[c]['delta_sd'],
                              'p_holm_exact': float(ex_adj[i]), 'behind_exact': ex_behind[i],
                              'gap_mean_of_20': m20[c]['delta_mean'], 'sd_diff_mean_of_20': m20[c]['delta_sd'],
                              'p_holm_mean_of_20': float(adj20[i]), 'behind_mean_of_20': b20[i],
                              'shift_of_mean_sampled_minus_exact': m20[c]['delta_mean'] - ex_rows[c]['delta_mean'],
                              'sd_diff_single_replicate_mean': float(np.mean(sd_single[c])),
                              'gap_single_replicate_min': float(np.min(gap_single[c])),
                              'gap_single_replicate_max': float(np.max(gap_single[c])),
                              'n_single_replicate_runs_behind_of_20': cell_behind[c]})
        lev_rows.append({'shots': S, 'n_cells': len(cells), 'behind_exact_kernels': int(sum(ex_behind)),
                         'behind_mean_of_20': int(sum(b20)),
                         'behind_single_replicate_min': int(np.min(counts)), 'behind_single_replicate_median': float(np.median(counts)),
                         'behind_single_replicate_max': int(np.max(counts)), 'behind_single_replicate_mean': float(np.mean(counts)),
                         'behind_single_replicate_counts': ' '.join(str(x) for x in counts),
                         'behind_single_replicate_raw_p05_min': int(np.min(raw_counts)), 'behind_single_replicate_raw_p05_max': int(np.max(raw_counts)),
                         'gap_exact_mean_over_cells': float(np.mean([ex_rows[c]['delta_mean'] for c in cells])),
                         'gap_sampled_mean_over_cells': float(np.mean([m20[c]['delta_mean'] for c in cells])),
                         'shift_of_mean_over_cells': float(np.mean([m20[c]['delta_mean'] - ex_rows[c]['delta_mean'] for c in cells])),
                         'sd_diff_exact_mean_over_cells': float(np.mean([ex_rows[c]['delta_sd'] for c in cells])),
                         'sd_diff_mean_of_20_mean_over_cells': float(np.mean([m20[c]['delta_sd'] for c in cells])),
                         'sd_diff_single_replicate_mean_over_cells': float(np.mean([np.mean(sd_single[c]) for c in cells]))})
    lev = pd.DataFrame(lev_rows)
    cel = pd.DataFrame(cell_rows)
    lev.to_csv(os.path.join(HERE, 'followup_single_replicate_levels.csv'), index=False, float_format='%.6g')
    cel.to_csv(os.path.join(HERE, 'followup_single_replicate_cells.csv'), index=False, float_format='%.6g')

    # consistency with the tracked reading
    r2 = pd.read_csv(os.path.join(HERE, 'reading_R2_parity.csv'))
    r2 = r2[r2.metric == 'test_f1'].set_index('level')
    for _, r in lev.iterrows():
        assert int(r2.loc[f'psd_{int(r.shots)}', 'behind_holm']) == int(r.behind_mean_of_20), ('R2 mismatch', r.shots)
    assert int(r2.loc['exact', 'behind_holm']) == int(lev.behind_exact_kernels.iloc[0])

    # ---- README section (rule for the plain reading written before the numbers were looked at)
    x = lev.set_index('shots').loc[4096]
    c_ex, c20, lo, med, hi = int(x.behind_exact_kernels), int(x.behind_mean_of_20), int(x.behind_single_replicate_min), float(x.behind_single_replicate_median), int(x.behind_single_replicate_max)
    if hi <= c_ex + 1:
        reading = ('The count at 4,096 shots comes from the averaging: with one replicate per seed the sampled arm is behind in about as many cells as the exact arm. '
                   'The mean gap is the same by construction; what the mean of 20 changes is the spread of the paired difference.')
    elif lo >= c20 - 1:
        reading = ('The count at 4,096 shots does not come from the averaging: with one replicate per seed the sampled arm is behind in about as many cells as with the mean of 20. '
                   'It reflects a shift of the mean under sampling.')
    else:
        reading = ('Both contribute at 4,096 shots: with one replicate per seed the count lies between the exact-kernel count and the count with the mean of 20. '
                   'Part of the 8 of 10 is the smaller spread of a mean over 20 replicates, part is a shift of the mean under sampling.')
    c4 = cel[cel.shots == 4096]
    L = [MARK, '',
         'This section and the two tables `followup_single_replicate_levels.csv` and `followup_single_replicate_cells.csv` were added after the results above were seen, '
         'by `fsl_followup_single_replicate.py`, from the tracked `all_replicates.csv` only (no new simulation). They are descriptive and enter no reading. '
         'Running `fsl_aggregate.py` again rewrites this file without the section; run the follow-up script after it.', '',
         'Question: R2 counts 8 of 10 cells behind the tuned RBF at 4,096 shots against 0 with exact kernels, but the sampled arm is the mean over 20 replicates per seed and the exact arm one fit per seed. '
         'Is the count an effect of that averaging or of a shift of the mean? The R2 test (paired over 10 seeds, sign-flip p, Holm over the 10 cells) was repeated with ONE replicate per seed in the sampled arm, for each of the 20 replicates in turn.', '',
         fa.md_table(['shots', 'behind with exact kernels', 'behind with the mean of 20 (R2)', 'behind with one replicate per seed: min / median / max over the 20 replicates',
                      'mean gap to the tuned RBF over cells: exact / sampled', 'spread (sd over seeds) of the paired difference, mean over cells: exact / mean of 20 / one replicate'],
                     [[f'{int(r.shots):,}', int(r.behind_exact_kernels), int(r.behind_mean_of_20),
                       f'{int(r.behind_single_replicate_min)} / {r.behind_single_replicate_median:g} / {int(r.behind_single_replicate_max)}',
                       f'{r.gap_exact_mean_over_cells:+.4f} / {r.gap_sampled_mean_over_cells:+.4f}',
                       f'{r.sd_diff_exact_mean_over_cells:.4f} / {r.sd_diff_mean_of_20_mean_over_cells:.4f} / {r.sd_diff_single_replicate_mean_over_cells:.4f}'] for _, r in lev.iterrows()]), '',
         f'At 4,096 shots: {c_ex} of 10 cells behind with exact kernels, {c20} with the mean of 20 replicates, and {lo} to {hi} (median {med:g}) with one replicate per seed. '
         f'Mean gap to the tuned RBF over the 10 cells: {x.gap_exact_mean_over_cells:+.4f} F1 with exact kernels and {x.gap_sampled_mean_over_cells:+.4f} at 4,096 shots, a shift of {x.shift_of_mean_over_cells:+.4f} '
         f'(per cell {c4.shift_of_mean_sampled_minus_exact.min():+.4f} to {c4.shift_of_mean_sampled_minus_exact.max():+.4f}). '
         f'Spread of the paired difference over seeds, mean over cells: {x.sd_diff_exact_mean_over_cells:.4f} (exact), {x.sd_diff_mean_of_20_mean_over_cells:.4f} (mean of 20), '
         f'{x.sd_diff_single_replicate_mean_over_cells:.4f} (one replicate).', '',
         reading, '',
         'Per cell at 4,096 shots (gap to the tuned RBF, test F1):', '',
         fa.md_table(['encoder', 'size', 'exact: gap (sd of the paired difference)', 'mean of 20: gap (sd)', 'behind with the mean of 20', 'single-replicate runs behind (of 20)'],
                     [[ENC_NAME[r.model], r.q, f'{r.gap_exact:+.4f} ({r.sd_diff_exact:.4f})', f'{r.gap_mean_of_20:+.4f} ({r.sd_diff_mean_of_20:.4f})',
                       'yes' if r.behind_mean_of_20 else 'no', int(r.n_single_replicate_runs_behind_of_20)] for _, r in c4.iterrows()]), '',
         'Limits of this check: the tuned RBF value of a seed is the same in every comparison; the 20 single-replicate runs share the seeds and the RBF arm, so their counts are not independent; '
         'with 10 seeds the smallest Holm-adjusted p in a family of 10 is 0.0195, so a count of cells behind is a coarse summary.']
    p = os.path.join(HERE, 'README.md')
    txt = open(p).read()
    if MARK in txt:                                   # replace this script's own section only
        i = txt.index(MARK)
        j = txt.find('\n## Added after the results were seen', i + len(MARK))
        txt = txt[:i].rstrip('\n') + '\n' + (('\n' + txt[j:].lstrip('\n')) if j != -1 else '')
    with open(p, 'w') as f:
        f.write(txt.rstrip('\n') + '\n\n' + '\n'.join(L) + '\n')
    print(lev.drop(columns=['behind_single_replicate_counts']).to_string(index=False))
    print('single-replicate counts at 4,096 shots:', x.behind_single_replicate_counts)
    print(reading)


if __name__ == '__main__':
    main()
