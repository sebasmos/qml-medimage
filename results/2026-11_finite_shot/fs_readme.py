#!/usr/bin/env python
"""
fs_readme.py -- results/2026-11_finite_shot: writes README.md from the aggregate CSVs of
fs_aggregate.py, applying the sentences fixed in RUNBOOK.md (readings R1, R2, R3) mechanically.
Reads aggregates only.   python fs_readme.py [--notes "free text on jobs, failures, deviations"]
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = [64, 256, 1024, 4096, 16384]
ENCODERS = ['rad-dino', 'medsiglip-v2']
NAMES = {'rad-dino': 'RAD-DINO', 'medsiglip-v2': 'MedSigLIP v2'}
CELLS = [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]
RULE = '1/sqrt(q/16)'


def rd(name):
    return pd.read_csv(os.path.join(HERE, name), dtype={'beta_name': str})


def cl(q, b):
    return f'q {q}, beta {"1" if b == "1" else "0.5 (bandwidth rule)"}'


def fp(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def tbl(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


def g(x):
    return 'none' if (isinstance(x, float) and np.isnan(x)) else f'{x:,.0f}' if x >= 100 else f'{x:.3g}'


def main(notes):
    rep = rd('all_replicates.csv')
    ps = rd('per_seed.csv')
    cell = rd('cell_summary.csv')
    con = rd('contrasts.csv')
    r1 = rd('reading_R1_shot_tolerance.csv')
    r2 = rd('reading_R2_parity.csv')
    r3 = rd('reading_R3_identity.csv')
    chk = rd('repro_check.csv')
    n_cells_seeds = ps[ps.arm == 'q_exact'].groupby(['model', 'q', 'beta_name']).seed.nunique()
    complete = len(n_cells_seeds) == 12 and (n_cells_seeds == 10).all()
    nrep = ps[ps.arm == 'q_shots_psd'].n_rep
    L = ['# Finite-shot arm of the fidelity kernel (sampling noise), results', '',
         'Design, shot model and the readings R1 to R3 were fixed in `RUNBOOK.md` and pushed before any run '
         '(amendments 1 and 2 are infrastructure only). This file is written by `fs_readme.py` from the aggregate '
         'tables; every sentence below is the runbook sentence for the outcome observed. Full tables: `summary.md`.', '',
         '## What ran', '',
         f'- Arm S: {len(n_cells_seeds)} of 12 (encoder, cell) combinations present, seeds per combination '
         f'{int(n_cells_seeds.min())} to {int(n_cells_seeds.max())} (10 planned); shot counts {", ".join(f"{s:,}" for s in sorted(ps[ps.arm == "q_shots_psd"].shots.unique()))} '
         f'plus exact; Monte Carlo replicates per (seed, shot count) {int(nrep.min())} to {int(nrep.max())} (20 planned); '
         f'{len(rep):,} replicate-level rows. {"Complete." if complete and nrep.min() == 20 else "INCOMPLETE: see notes."}',
         f'- Arm C (kernel level only): {r3.groupby(["model", "q", "beta_name"]).ngroups} (encoder, q, beta) rows in `reading_R3_identity.csv`, '
         f'seeds per row {int(r3.n_seeds.min())} to {int(r3.n_seeds.max())}.',
         '- Encoders RAD-DINO and MedSigLIP v2 (clean embeddings), insurance label, stored subsets seeds 0 to 9, features and '
         'exact kernels by the rerun_v2 code path (seeded PCA; statevector to q 16, matrix product state at q 32 and above), '
         'recomputed in memory; nothing per row is stored.',
         '- Shot model: compute-uncompute overlap test on an ideal device, count ~ Binomial(S, K) per entry, independent entries, '
         'unit diagonal; primary arm projects the sampled training Gram to the nearest positive semidefinite matrix.']
    if notes:
        L += [f'- Run notes: {notes}']
    L += ['']

    L += ['## Reproduction gate (exact arm against the reported files)', '']
    L += tbl(['reference', 'arm', 'reference column', 'rows matched', 'max abs diff F1', 'max abs diff AUC'],
             [[r.reference, r.arm, r.ref_column, r.n_matched, f'{r.max_abs_diff_f1:.3g}', f'{r.max_abs_diff_auc:.3g}'] for r in chk.itertuples()])
    worst = chk.max_abs_diff_f1.max() if len(chk) else float('nan')
    L += ['', f'Largest test F1 difference to a reported file: {worst:.3g}. ' +
          ('The exact arm reproduces the reported F1 values.' if worst < 1e-9 else 'The exact arm does NOT reproduce the reported F1 values exactly; see the table.'), '']

    # ---------------- R1
    L += ['## R1, shot tolerance (test F1, PSD arm, margin 0.02 on the Student t 90 percent interval over seeds)', '']
    x = r1[(r1.metric == 'test_f1') & (r1['mode'] == 'psd')]
    d = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con['mode'] == 'psd')]
    rows = []
    quote = {}
    for (q, b) in CELLS:
        row = [cl(q, b)]
        nums = []
        for m in ENCODERS:
            y = x[(x.model == m) & (x.q == q) & (x.beta_name == b)]
            row.append(y.S_tol.iloc[0] if len(y) else 'missing')
            nums.append(float(y.S_tol_num.iloc[0]) if len(y) else np.nan)
        w = np.nan if np.isnan(nums).any() else max(nums)
        quote[(q, b)] = w
        row.append('incomplete' if np.isnan(w) else ('more than 16,384' if np.isinf(w) else f'{int(w):,}'))
        for S in SHOTS:
            y = d[(d.q == q) & (d.beta_name == b) & (d.shots == S)]
            row.append(' / '.join(f'{r.delta_mean:+.3f} [{r.t90_low:+.3f}, {r.t90_high:+.3f}]' for m in ENCODERS for r in y[y.model == m].itertuples()))
        rows.append(row)
    L += tbl(['cell', 'S_tol RAD-DINO', 'S_tol MedSigLIP v2', 'quoted (larger)'] + [f'sampled minus exact at {S:,} (RAD-DINO / MedSigLIP v2)' for S in SHOTS], rows)
    L += ['']
    for (q, b), w in quote.items():
        if np.isnan(w):
            s = 'incomplete, no statement.'
        elif np.isinf(w):
            s = 'more than 16,384 shots per entry are needed (no grid value keeps the interval inside 0.02 for both encoders); a limit of the method at this cell.'
        elif w == 64:
            s = '64 shots per entry already reproduce the exact-kernel F1 within 0.02.'
        else:
            s = f'{int(w):,} shots per entry are needed to reproduce the exact-kernel F1 within 0.02.'
        L.append(f'- {cl(q, b)}: {s}')
    fin = [quote[c] for c in CELLS[:5] if not np.isnan(quote[c])]
    if len(fin) == 5:
        mono = all(fin[i] <= fin[i + 1] for i in range(4))
        L.append(f'- Across q at beta 1 (4, 8, 12, 16, 64) the quoted values are {", ".join("more than 16,384" if np.isinf(v) else f"{int(v):,}" for v in fin)}: '
                 + ('non-decreasing in q.' if mono else 'not monotone in q.'))
    L += ['- A cell whose interval misses the margin with a mean inside it is "not shown within 0.02", not a loss; the means and intervals are in the table.',
          '- Without the PSD projection (sensitivity, not a reading) and for AUC: `reading_R1_shot_tolerance.csv` and `summary.md`.', '']

    # ---------------- R2
    L += ['## R2, parity against the tuned RBF under sampling (test F1, 12 cells per level, Holm inside the level)', '']
    y = r2[(r2.metric == 'test_f1') & (r2.level.isin(['exact'] + [f'psd_{S}' for S in SHOTS]))].set_index('level')
    order = [f'psd_{S}' for S in SHOTS] + ['exact']
    L += tbl(['level', 'cells', 'behind (Holm)', 'ahead (Holm)', 'no detectable difference', 'behind (raw p<0.05)', 'ahead (raw p<0.05)', 'mean gap', 'cells behind (Holm)'],
             [[lv.replace('psd_', '') + (' shots' if lv != 'exact' else ''), y.loc[lv, 'n_cells'], y.loc[lv, 'behind_holm'], y.loc[lv, 'ahead_holm'],
               y.loc[lv, 'no_difference_holm'], y.loc[lv, 'behind_raw_p05'], y.loc[lv, 'ahead_raw_p05'], f'{y.loc[lv, "mean_delta_over_cells"]:+.4f}',
               y.loc[lv, 'cells_behind'] if isinstance(y.loc[lv, 'cells_behind'], str) else 'none'] for lv in order if lv in y.index])
    L += ['']
    if 'psd_1024' in y.index and 'exact' in y.index:
        b1, b0 = int(y.loc['psd_1024', 'behind_holm']), int(y.loc['exact', 'behind_holm'])
        da = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_auc') & (con.level == 'psd_1024')]
        df1 = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con.level == 'psd_1024')]
        auc_txt = (f'Measured change at 1,024 shots against the exact kernel: test AUC {da.delta_mean.mean():+.4f} on average over the 12 cells '
                   f'(range {da.delta_mean.min():+.4f} to {da.delta_mean.max():+.4f}), test F1 {df1.delta_mean.mean():+.4f} '
                   f'(range {df1.delta_mean.min():+.4f} to {df1.delta_mean.max():+.4f}); arXiv 2611.05442 reports AUROC lower by 0.038 to 0.090.')
        if b1 > b0:
            L.append(f'- Cells behind the tuned RBF: {b0} of 12 with exact kernels, {b1} of 12 at 1,024 shots. Under an ideal-device binomial model, '
                     f'1,024 shots per entry cost parity in {b1} of 12 cells ({y.loc["psd_1024", "cells_behind"]}); this agrees in direction with arXiv 2611.05442.')
        else:
            L.append(f'- Cells behind the tuned RBF: {b0} of 12 with exact kernels, {b1} of 12 at 1,024 shots. Parity with the tuned RBF holds at 1,024 shots '
                     'under an ideal-device binomial model, in the sense that no additional cell falls behind. The setting of arXiv 2611.05442 is not an '
                     'ideal device; ours has no gate or readout noise.')
        L.append('- ' + auc_txt)
        ah = ', '.join(f"{lv.replace('psd_', '')}: {int(y.loc[lv, 'ahead_holm'])}" for lv in order if lv in y.index)
        L.append(f'- Cells ahead of the tuned RBF (Holm) per level: {ah}. '
                 'No advantage claim follows from any level.')
    L += ['- With 10 seeds the smallest attainable Holm-adjusted p in a 12-test family is 0.0234; "no detectable difference" is not a proof of equivalence.',
          '- The paper keeps: noiseless simulation, sampling noise only, no hardware run.', '']
    dq = con[(con.contrast == 'q_minus_rbfcv') & (con.metric == 'test_f1') & (con['mode'].isin(['exact', 'psd']))]
    rows = []
    for m in ENCODERS:
        for (q, b) in CELLS:
            z = dq[(dq.model == m) & (dq.q == q) & (dq.beta_name == b)].set_index('level')
            if z.empty:
                continue
            rows.append([NAMES[m], cl(q, b)] + [f'{z.loc[lv, "delta_mean"]:+.3f} ({fp(z.loc[lv, "p_holm"])})' if lv in z.index else '' for lv in order])
    L += ['Quantum minus tuned RBF, test F1, mean over seeds (Holm-adjusted p):', '']
    L += tbl(['encoder', 'cell'] + [f'{S:,}' for S in SHOTS] + ['exact'], rows)
    L += ['']

    # ---------------- R3
    L += ['## R3, concentration against shots', '', '### (a) Kernel level: the shot count below which the kernel cannot be told from the identity', '',
          'z(S) = expected share of off-diagonal training entries with a nonzero count at S shots; criterion z(S) < 0.5; S_half solves z = 0.5 '
          '(geometric mean over seeds [min, max]).', '']
    rows = []
    for d3 in r3.sort_values(['beta_name', 'q', 'model']).to_dict('records'):
        if np.isinf(d3['S_half_geomean']):
            sh = 'not reached (z < 0.5 up to 1e18 shots)'
        else:
            sh = f'{g(d3["S_half_geomean"])} [{g(d3["S_half_min"])}, {g(d3["S_half_max"])}]'
        if d3['S_half_n_below_1']:
            sh += f'; {int(d3["S_half_n_below_1"])} of {int(d3["n_seeds"])} seeds at or below 1 shot'
        lo, hi = d3['identity_bracket_low'], d3['identity_bracket_high']
        br = f'below {hi:,.0f}' if np.isnan(lo) else (f'above {lo:,.0f}' if np.isinf(hi) else f'{lo:,.0f} to {hi:,.0f}')
        rows.append([NAMES[d3['model']], cl(d3['q'], d3['beta_name']) if d3['beta_name'] == '1' else f'q {d3["q"]}, beta {d3["beta"]:.3g} (bandwidth rule)',
                     int(d3['n_seeds']), f'{d3["frac_below_1e-3"]:.3f}', f'{d3["offdiag_median"]:.3g}', sh, br, g(d3['S_z01_geomean']) if np.isfinite(d3['S_z01_geomean']) else 'not reached',
                     g(d3['S_snr1']), f'{d3.get("blind_S1024", float("nan")):.3f}'])
    L += tbl(['encoder', 'cell', 'seeds', 'share of entries below 1e-3', 'median entry', 'S_half', 'grid bracket of z = 0.5', 'S at z = 0.01', 'S_snr1',
              'expected share of blind test rows at 1,024 shots'], rows)
    L += ['']
    for m in ENCODERS:
        a = r3[(r3.model == m) & (r3.q == 64) & (r3.beta_name == '1')]
        r = r3[(r3.model == m) & (r3.q == 64) & (r3.beta_name == RULE)]
        if a.empty:
            continue
        a = a.iloc[0]
        if a.S_half_n_below_1 > 0:
            L.append(f'- {NAMES[m]}, q 64, beta 1: S_half is at or below 1 shot for {int(a.S_half_n_below_1)} seeds; at q 64 the kernel is not concentrated enough to be lost at any shot count.')
        else:
            lo, hi = a.identity_bracket_low, a.identity_bracket_high
            L.append(f'- {NAMES[m]}, q 64, beta 1: the kernel is indistinguishable from the identity (more than half of the measured off-diagonal entries exactly zero) '
                     f'below about {g(a.S_half_geomean)} shots per entry (seed range {g(a.S_half_min)} to {g(a.S_half_max)}; grid bracket {lo:,.0f} to {hi:,.0f}).'
                     + (f' Under the bandwidth rule the same point is {g(r.iloc[0].S_half_geomean)} shots.' if len(r) else ''))
    L += ['- Larger q (arm C) is in the table above: S_half per q shows how the shot cost of concentration grows.', '']

    L += ['### (b) Model level: gain of the bandwidth rule at q 64 under sampling (rule minus beta 1, test F1)', '']
    dg = con[(con.contrast == 'rule_minus_beta1') & (con.metric == 'test_f1') & (con['mode'].isin(['exact', 'psd']))]
    dc = con[(con.contrast == 'rule_gain_change') & (con.metric == 'test_f1') & (con['mode'] == 'psd')]
    rows = []
    for m in ENCODERS:
        z = dg[dg.model == m].set_index('level')
        rows.append([NAMES[m], 'gain'] + [f'{z.loc[lv, "delta_mean"]:+.3f} [{z.loc[lv, "t90_low"]:+.3f}, {z.loc[lv, "t90_high"]:+.3f}] (Holm {fp(z.loc[lv, "p_holm"])})' if lv in z.index else '' for lv in order])
        zc = dc[dc.model == m].set_index('level')
        rows.append([NAMES[m], 'gain minus exact gain'] + [f'{zc.loc[lv, "delta_mean"]:+.3f} [{zc.loc[lv, "t90_low"]:+.3f}, {zc.loc[lv, "t90_high"]:+.3f}]' if lv in zc.index else '' for lv in order[:-1]] + [''])
    L += tbl(['encoder', 'quantity'] + [f'{S:,}' for S in SHOTS] + ['exact'], rows)
    L += ['']
    for m in ENCODERS:
        z = dg[(dg.model == m) & (dg['mode'] == 'psd')].set_index('level')
        zc = dc[dc.model == m].set_index('level')
        hit = [lv for lv in z.index if lv in zc.index and z.loc[lv, 'p_holm'] < 0.05 and zc.loc[lv, 't90_low'] > 0]
        if hit:
            L.append(f'- {NAMES[m]}: the rule matters more under sampling at {", ".join(h.replace("psd_", "") for h in hit)} shots '
                     '(gain with Holm-adjusted p below 0.05 and larger than the exact-kernel gain, 90 percent interval of the difference above 0).')
        else:
            L.append(f'- {NAMES[m]}: no detectable change of the gain with shots by the fixed rule.')
    L += ['']

    L += ['### (c) Functional check: sampled model against a data-independent classifier (test AUC above 0.5, one-sided, Holm inside the cell)', '']
    da = con[(con.contrast == 'auc_minus_half') & (con['mode'] == 'psd')]
    rows = []
    for m in ENCODERS:
        for (q, b) in CELLS:
            z = da[(da.model == m) & (da.q == q) & (da.beta_name == b)].set_index('shots')
            if z.empty:
                continue
            ns = [S for S in SHOTS if S in z.index and not z.loc[S, 'p_holm'] < 0.05]
            verdict = (f'not distinguishable from a data-independent classifier at 10 seeds up to {max(ns):,} shots' if ns
                       else 'distinguishable from a data-independent classifier at 64 shots and above')
            rows.append([NAMES[m], cl(q, b)] + [f'{z.loc[S, "a_mean"]:.3f} ({fp(z.loc[S, "p_holm"])})' if S in z.index else '' for S in SHOTS] + [verdict])
    L += tbl(['encoder', 'cell'] + [f'AUC at {S:,} (Holm p)' for S in SHOTS] + ['statement'], rows)
    L += ['']

    L += ['## Sampled-kernel descriptives at q 64 and the no-projection arm', '',
          'Per cell and shot count (observed share of zero off-diagonal entries, relative error, negative eigenvalues, within-seed standard deviation '
          'over replicates, F1 without projection, share of fits at the iteration cap): last table of `summary.md` and `cell_summary.csv`.', '',
          '## Limits', '',
          'As listed in `RUNBOOK.md` before the run: ideal-device sampling noise only (no gate or readout noise, so the shot counts are lower bounds); '
          'independent entries with a fixed budget, no mitigation beyond the PSD projection of the training Gram; quantum C fixed at 1 while the RBF is tuned; '
          'test sets of about 237 rows, intervals over 10 seeds with no patient-level bootstrap; seeds 0 to 9 are the seeds of the band tables (not fresh rows); '
          'MinMax scaling on train plus test as in rerun_v2; q 64 at beta 1 is only partly concentrated on these data.', '',
          '## Files', '',
          '- `RUNBOOK.md` design and readings (with amendments 1 and 2); `REPRODUCE.md` commands; `checksums.md5`.',
          '- `fs_run.py` worker, `fs_job.sbatch`, `fs_agg.sbatch`, `fs_submit.sh`, `fs_aggregate.py`, `fs_readme.py`.',
          '- `all_replicates.csv` one row per (encoder, cell, seed, arm, shot count, replicate): test metrics and sampled-kernel summaries, no per-row data.',
          '- `per_seed.csv` mean over replicates per seed; `cell_summary.csv` mean over seeds; `contrasts.csv` every paired contrast with intervals, raw and Holm p.',
          '- `reading_R1_shot_tolerance.csv`, `reading_R2_parity.csv`, `reading_R3_identity.csv`, `kernel_shots_per_seed.csv`, `repro_check.csv`, `summary.md`.',
          '- Not in git: `parts/` (the per-task CSVs concatenated into `all_replicates.csv` and `kernel_shots_per_seed.csv`), `logs/`, `smoke/`.']
    with open(os.path.join(HERE, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('README.md written,', len(L), 'lines')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--notes', default='')
    main(ap.parse_args().notes)
