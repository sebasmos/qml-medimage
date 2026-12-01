#!/usr/bin/env python
"""
nza_aggregate.py -- results/2026-11_noise_v3_all_rows: part files -> aggregate tables, README.md and
paper_sentence.md.  Applies the readings of RUNBOOK.md, which are the readings N1 to N3 of
results/2026-11_noise_v3 with the same statistics and labels: paired_row, holm, n1_label and n2_label are
imported from the stored nz_aggregate.py, not rewritten.  The stored 400-row numbers at 8 qubits are read from
the tracked tables of results/2026-11_noise_v3 and printed beside the new ones.
Reads aggregates only (test metrics per arm and replicate, kernel summaries per level); no git.

  python nza_aggregate.py [--parts DIR] [--out DIR] [--notes "run notes for the README"]
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED_DIR = os.path.join(RES, '2026-11_noise_v3')
_spec = importlib.util.spec_from_file_location('nz_aggregate_stored', os.path.join(STORED_DIR, 'nz_aggregate.py'))
na = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(na)
paired_row, holm, n1_label, n2_label, md_table, fp = na.paired_row, na.holm, na.n1_label, na.n2_label, na.md_table, na.fp

WORK = '/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/work'
ENCODERS = ['rad-dino', 'medsiglip-448']
ENC_NAME = na.ENC_NAME
Q = 8
ALL_LEVELS = ['half', 'base', 'double']
METRICS = ['test_f1', 'test_auc']
MNAME = {'test_f1': 'F1', 'test_auc': 'AUC'}
REF = 'q|noiseless|exp|raw'
N_EXPECTED = 20
MARGIN = 0.02
LEVEL_P = {'half': (0.0005, 0.005, 0.01), 'base': (0.001, 0.01, 0.02), 'double': (0.002, 0.02, 0.04)}


# The list of files in the README names `timing.csv` only when this script wrote it (it is written from the timing
# records of the separate kernel stage, which production did not use).
CORRECTION_FILES = ('Correction, 21 Nov 2026: until that date the list above named a file `timing.csv`. That file was listed but never written, and so never committed: '
                    '`nza_aggregate.py` writes it only from the timing records that the separate kernel stage (`nza_run.py --stage chunks`) leaves, and production ran each unit '
                    'from start to end in one job (`--stage all`), which leaves none. No table and no number changed; the list now names the file only when it is written. '
                    'The timings are in `kernel_per_seed.csv` (columns `sim_sec_per_1000_pairs` and `threads`), in `jobs_nodes.csv` (`total_seconds` per unit, with node and CPU), '
                    'in the timing run recorded in `REPRODUCE.md` and `RUNBOOK.md` (job 29764984), in the job logs kept on the cluster (since 20 Nov 2026 under '
                    '`work/qsec_runs/noise_v3_all_rows/logs` of the clone, not in git) and in the SLURM accounting of the job ids in `jobs_submitted.txt`.')


def cell_name(m):
    return f'{ENC_NAME[m]} q {Q}'


def main(parts_dir, out_dir, notes):
    m_files = sorted(glob.glob(os.path.join(parts_dir, 'M_*.csv')))
    k_files = sorted(glob.glob(os.path.join(parts_dir, 'K_*.csv')))
    if not m_files:
        sys.exit(f'no parts in {parts_dir}')
    rep = pd.concat([pd.read_csv(f) for f in m_files], ignore_index=True)
    assert (rep.q == Q).all()
    rep['key'] = np.where(rep['arm'] == 'q', rep['arm'] + '|' + rep['level'] + '|' + rep['mode'] + '|' + rep['proj'], rep['arm'])
    rep = rep.sort_values(['model', 'q', 'seed', 'key', 'rep']).reset_index(drop=True)
    rep.to_csv(os.path.join(out_dir, 'all_replicates.csv'), index=False, float_format='%.8g')
    kst = pd.concat([pd.read_csv(f) for f in k_files], ignore_index=True)
    levels = [lv for lv in ALL_LEVELS if lv in set(kst.level)]
    kst['level'] = pd.Categorical(kst['level'], ['noiseless'] + ALL_LEVELS, ordered=True)
    kst = kst.sort_values(['model', 'q', 'seed', 'level']).reset_index(drop=True)
    kst['level'] = kst['level'].astype(str)
    kst.to_csv(os.path.join(out_dir, 'kernel_per_seed.csv'), index=False, float_format='%.8g')
    complete = len(m_files) == N_EXPECTED and len(k_files) == N_EXPECTED

    # ---------------- per seed (mean over replicates), per cell: as the stored aggregator
    num = ['test_f1', 'test_auc', 'test_precision', 'test_recall', 'collapse', 'n_sv', 'train_f1', 'min_eig', 'n_neg_eig', 'conv_warn']
    gkeys = ['model', 'q', 'key', 'arm', 'level', 'mode', 'proj', 'seed']
    g = rep.groupby(gkeys)
    ps = g[num].mean().reset_index()
    ps['n_rep'] = g.size().to_numpy()
    ps['n_train'] = g['n_train'].first().to_numpy()
    ps['mc_sd_f1'] = g['test_f1'].std(ddof=1).to_numpy()
    ps['mc_sd_auc'] = g['test_auc'].std(ddof=1).to_numpy()
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, float_format='%.8g')
    gc = ps.groupby(['model', 'q', 'key', 'arm', 'level', 'mode', 'proj'])
    cell = gc.agg(n_seeds=('seed', 'count'), n_train_min=('n_train', 'min'), n_train_max=('n_train', 'max'), f1_mean=('test_f1', 'mean'),
                  f1_sd_seeds=('test_f1', lambda s: s.std(ddof=1)), auc_mean=('test_auc', 'mean'),
                  auc_sd_seeds=('test_auc', lambda s: s.std(ddof=1)), mc_sd_f1_mean=('mc_sd_f1', 'mean'),
                  mc_sd_auc_mean=('mc_sd_auc', 'mean'), collapse_frac=('collapse', 'mean'),
                  n_sv_mean=('n_sv', 'mean'), train_f1_mean=('train_f1', 'mean'), min_eig_mean=('min_eig', 'mean'),
                  n_neg_eig_mean=('n_neg_eig', 'mean'), conv_warn_frac=('conv_warn', 'mean'),
                  n_rep_min=('n_rep', 'min')).reset_index()
    cell.to_csv(os.path.join(out_dir, 'cell_summary.csv'), index=False, float_format='%.8g')

    def seeds_of(model, key, metric):
        d = ps[(ps.model == model) & (ps.key == key)]
        return d.set_index('seed')[metric].sort_index()

    cells = [m for m in ENCODERS if len(seeds_of(m, REF, 'test_f1')) > 0]
    qkeys = [('noiseless', 'shots', 'psd'), ('noiseless', 'shots', 'raw')]
    qkeys += [(lv, mode, proj) for lv in levels for mode in ['exp', 'shots'] for proj in ['psd', 'raw']]

    # ---------------- contrasts (A: against the noiseless exact kernel; B: against the tuned RBF)
    con = []
    for metric in METRICS:
        for m in cells:
            base = {'metric': metric, 'model': m, 'q': Q}
            ref, rbf = seeds_of(m, REF, metric), seeds_of(m, 'rbf_cv', metric)
            idx = ref.index.intersection(rbf.index)
            con.append({**base, 'contrast': 'q_minus_rbfcv', 'level': 'noiseless', 'mode': 'exp', 'proj': 'raw', **paired_row(ref[idx], rbf[idx])})
            for (lv, mode, proj) in qkeys:
                a = seeds_of(m, f'q|{lv}|{mode}|{proj}', metric)
                if len(a) == 0:
                    continue
                i1 = a.index.intersection(ref.index)
                con.append({**base, 'contrast': 'q_minus_noiseless', 'level': lv, 'mode': mode, 'proj': proj, **paired_row(a[i1], ref[i1])})
                i2 = a.index.intersection(rbf.index)
                con.append({**base, 'contrast': 'q_minus_rbfcv', 'level': lv, 'mode': mode, 'proj': proj, **paired_row(a[i2], rbf[i2])})
    con = pd.DataFrame(con)
    con['family'] = con['contrast'] + '|' + con['metric'] + '|' + con['level'] + '|' + con['mode'] + '|' + con['proj']
    con['p_holm'] = np.nan
    con['family_size'] = 0
    for fam, ix in con.groupby('family').groups.items():
        con.loc[ix, 'p_holm'] = holm(con.loc[ix, 'p_signflip'].to_numpy())
        con.loc[ix, 'family_size'] = len(ix)
    con['reading'] = [n1_label(r) if r['contrast'] == 'q_minus_noiseless' else n2_label(r) for _, r in con.iterrows()]
    con.to_csv(os.path.join(out_dir, 'contrasts.csv'), index=False, float_format='%.8g')

    def counts(contrast, labels):
        rows = []
        d = con[con.contrast == contrast]
        for (metric, lv, mode, proj), gg in d.groupby(['metric', 'level', 'mode', 'proj'], sort=False):
            r = {'metric': metric, 'level': lv, 'mode': mode, 'proj': proj, 'n_cells': len(gg),
                 'delta_mean_over_cells': float(gg.delta_mean.mean()), 'delta_min_cell': float(gg.delta_mean.min()),
                 'delta_max_cell': float(gg.delta_mean.max()), 'p_holm_min': float(gg.p_holm.min())}
            for lab in labels:
                r['n_' + lab.replace(' ', '_').replace('.', '')] = int((gg.reading == lab).sum())
                r['cells_' + lab.replace(' ', '_').replace('.', '')] = '; '.join(cell_name(a) for a in gg[gg.reading == lab].model)
            rows.append(r)
        return pd.DataFrame(rows)
    n1 = counts('q_minus_noiseless', ['degraded', 'improved', 'unchanged within 0.02', 'not resolved'])
    n2 = counts('q_minus_rbfcv', ['behind', 'ahead', 'no detectable difference'])
    n1.to_csv(os.path.join(out_dir, 'reading_N1_noise_effect.csv'), index=False, float_format='%.8g')
    n2.to_csv(os.path.join(out_dir, 'reading_N2_parity.csv'), index=False, float_format='%.8g')

    # ---------------- N3 kernel change (descriptive), stored 400-row values beside
    kcols = ['n_train', 'train_offdiag_mean', 'train_diag_mean', 'train_offdiag_mean_abs_diff', 'train_offdiag_max_abs_diff',
             'train_offdiag_mean_signed_diff', 'test_mean_abs_diff', 'gate_only_train_offdiag_mean_abs_diff',
             'gate_only_train_diag_mean', 'affine_slope', 'affine_intercept', 'affine_r2',
             'shots_mean_abs_err_offdiag', 'min_eig_exp', 'eff_rank_exp']
    kcols = [c for c in kcols if c in kst.columns]
    n3a = kst.groupby(['model', 'q', 'level'], sort=False)[kcols].mean().reset_index()
    n3a.insert(3, 'n_seeds', kst.groupby(['model', 'q', 'level'], sort=False).size().to_numpy())
    n3b = kst.groupby(['q', 'level'], sort=False)[kcols].mean().reset_index()
    n3b.insert(0, 'model', 'both')
    n3b.insert(3, 'n_seeds', kst.groupby(['q', 'level'], sort=False).size().to_numpy())
    n3 = pd.concat([n3a, n3b], ignore_index=True)
    n3.insert(0, 'rows', 'all training rows (this run)')
    s3 = pd.read_csv(os.path.join(STORED_DIR, 'reading_N3_kernel_change.csv'))
    s3 = s3[(s3.q == Q) & s3.level.isin(['noiseless'] + levels)].copy()
    s3.insert(0, 'rows', '400 training rows (stored)')
    s3['n_train'] = 400
    n3 = pd.concat([n3, s3[[c for c in n3.columns if c in s3.columns]]], ignore_index=True)
    n3.to_csv(os.path.join(out_dir, 'reading_N3_kernel_change.csv'), index=False, float_format='%.8g')

    # ---------------- timing of the kernel entries (from the chunk jobs)
    tfiles = sorted(glob.glob(os.path.join(os.path.dirname(parts_dir), 'timing', '*.json')))
    tim = pd.DataFrame([json.load(open(f)) for f in tfiles]) if tfiles else pd.DataFrame()
    if len(tim):
        tim.to_csv(os.path.join(out_dir, 'timing.csv'), index=False)

    # ---------------- stored 400-row contrasts of the same cells beside the new ones
    sc = pd.read_csv(os.path.join(STORED_DIR, 'contrasts.csv'))
    sc = sc[(sc.q == Q)]
    key = ['metric', 'model', 'contrast', 'level', 'mode', 'proj']
    cmp_ = con.merge(sc[key + ['a_mean', 'b_mean', 'delta_mean', 't90_low', 't90_high', 'p_signflip', 'p_holm', 'family_size', 'reading']],
                     on=key, how='left', suffixes=('', '_stored400'))
    cmp_.to_csv(os.path.join(out_dir, 'stored_vs_new.csv'), index=False, float_format='%.8g')

    # ---------------- headline numbers
    def pick(contrast, metric, lv, mode, proj):
        return con[(con.contrast == contrast) & (con.metric == metric) & (con.level == lv) & (con['mode'] == mode) & (con.proj == proj)]

    def spick(contrast, metric, lv, mode, proj):
        return sc[(sc.contrast == contrast) & (sc.metric == metric) & (sc.level == lv) & (sc['mode'] == mode) & (sc.proj == proj)]
    n_train = ps[ps.key == REF].n_train
    S = {'complete': bool(complete), 'n_M_parts': len(m_files), 'n_K_parts': len(k_files), 'n_expected': N_EXPECTED, 'levels': levels,
         'n_cells': len(cells), 'n_train_min': int(n_train.min()), 'n_train_max': int(n_train.max()), 'n_train_mean': float(n_train.mean()),
         'n_test_min': int(rep.n_test.min()), 'n_test_max': int(rep.n_test.max()), 'n_replicate_rows': int(len(rep))}
    for lv in levels:
        d = pick('q_minus_noiseless', 'test_f1', lv, 'shots', 'psd')
        S[lv] = {'n1_counts': {lab: int((d.reading == lab).sum()) for lab in ['degraded', 'improved', 'unchanged within 0.02', 'not resolved']},
                 'n1_cells': {cell_name(r.model): {'delta': float(r.delta_mean), 't90_low': float(r.t90_low), 't90_high': float(r.t90_high),
                                                   'p_holm': float(r.p_holm), 'reading': r.reading} for r in d.itertuples()},
                 'n1_auc_counts': {lab: int((pick('q_minus_noiseless', 'test_auc', lv, 'shots', 'psd').reading == lab).sum())
                                   for lab in ['degraded', 'improved', 'unchanged within 0.02', 'not resolved']},
                 'n1_auc_cells': {cell_name(r.model): {'delta': float(r.delta_mean), 't90_low': float(r.t90_low), 't90_high': float(r.t90_high),
                                                       'p_holm': float(r.p_holm), 'reading': r.reading}
                                  for r in pick('q_minus_noiseless', 'test_auc', lv, 'shots', 'psd').itertuples()},
                 'n1_exp_counts': {lab: int((pick('q_minus_noiseless', 'test_f1', lv, 'exp', 'psd').reading == lab).sum())
                                   for lab in ['degraded', 'improved', 'unchanged within 0.02', 'not resolved']},
                 'n2_counts': {lab: int((pick('q_minus_rbfcv', 'test_f1', lv, 'shots', 'psd').reading == lab).sum()) for lab in ['behind', 'ahead', 'no detectable difference']},
                 'n2_cells': {cell_name(r.model): {'delta': float(r.delta_mean), 't90_low': float(r.t90_low), 't90_high': float(r.t90_high), 'p_holm': float(r.p_holm), 'reading': r.reading}
                              for r in pick('q_minus_rbfcv', 'test_f1', lv, 'shots', 'psd').itertuples()}}
    d0 = pick('q_minus_rbfcv', 'test_f1', 'noiseless', 'exp', 'raw')
    S['noiseless'] = {'n2_counts': {lab: int((d0.reading == lab).sum()) for lab in ['behind', 'ahead', 'no detectable difference']},
                      'n2_cells': {cell_name(r.model): {'delta': float(r.delta_mean), 't90_low': float(r.t90_low), 't90_high': float(r.t90_high), 'p_holm': float(r.p_holm), 'reading': r.reading,
                                                        'f1_quantum': float(r.a_mean), 'f1_rbf': float(r.b_mean)} for r in d0.itertuples()}}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(S, f, indent=1)

    # ---------------- README.md and paper_sentence.md
    def cnt(c):
        return f'degraded {c["degraded"]}, improved {c["improved"]}, unchanged within 0.02 {c["unchanged within 0.02"]}, not resolved {c["not resolved"]}'
    nc = len(cells)
    rows_txt = f'{S["n_train_min"]:,} to {S["n_train_max"]:,}' if S['n_train_min'] != S['n_train_max'] else f'{S["n_train_min"]:,}'
    out_lines = []
    if 'base' in levels and complete:
        c = S['base']['n1_counts']
        deg = [k for k, v in S['base']['n1_cells'].items() if v['reading'] == 'degraded']
        imp = [k for k, v in S['base']['n1_cells'].items() if v['reading'] == 'improved']
        if c['unchanged within 0.02'] == nc:
            n1txt = (f'N1: At the base noise level and 4,096 shots the test F1 stays within 0.02 of the noiseless kernel in both cells with every '
                     f'training row (two encoders, 8 qubits, {rows_txt} training rows, 10 seeds). The limit "400 training rows" of the stored '
                     f'noise experiment is not a limit of the result at 8 qubits.')
            outcome = 'unchanged'
        elif c['degraded'] > 0:
            n1txt = (f'N1: Noise at the base level costs F1 in {c["degraded"]} of {nc} cells with every training row ({"; ".join(deg)}). This is a '
                     f'loss of the quantum arm under noise; the stored statement holds for 400 training rows only.')
            outcome = 'degraded'
        else:
            n1txt = (f'N1: With every training row there is no detectable change of F1 under noise at the base level; equivalence within 0.02 is '
                     f'shown in {c["unchanged within 0.02"]} of {nc} cells and not resolved in the other at 10 seeds.')
            outcome = 'not_resolved'
        if imp:
            n1txt += (f' Improved under noise: {"; ".join(imp)} (the noisy kernel classified better than the noiseless one in that cell; this says '
                      f'nothing about classical models and is not an advantage claim).')
        out_lines.append('- ' + n1txt)
        if 'double' in levels:
            cd = S['double']['n1_counts']
            dd = ', '.join(f'{k} {v["delta"]:+.4f} [{v["t90_low"]:+.4f}, {v["t90_high"]:+.4f}]' for k, v in S['double']['n1_cells'].items())
            out_lines.append(f'- N1, double level (the stress level, device arm, F1): {cnt(cd)} of {nc} cells ({dd}).')
        out_lines.append(f'- N1, exact expectation at the base level (gate and readout noise without sampling): {cnt(S["base"]["n1_exp_counts"])} of {nc} cells. '
                         f'N1 by AUC (device arm, base level): {cnt(S["base"]["n1_auc_counts"])} of {nc} cells.')
        auc = S['base']['n1_auc_cells']
        n_det = sum(1 for v in auc.values() if v['p_holm'] < 0.05)
        out_lines.append('- AUC in detail (device arm, base level, change against the noiseless kernel): '
                         + '; '.join(f'{k} {v["delta"]:+.4f} [{v["t90_low"]:+.4f}, {v["t90_high"]:+.4f}], Holm p {fp(v["p_holm"])}' for k, v in auc.items())
                         + (f'. The AUC change is detectable (Holm-adjusted p below 0.05) in {n_det} of {nc} cells and lies inside the margin of 0.02 where the reading '
                            f'says unchanged: with every training row noise costs a small, measurable amount of AUC.' if n_det else
                            '. No AUC change is detectable (Holm-adjusted p at or above 0.05 in every cell).'))
        b0, b1 = S['noiseless']['n2_counts']['behind'], S['base']['n2_counts']['behind']
        a0, a1 = S['noiseless']['n2_counts']['ahead'], S['base']['n2_counts']['ahead']
        if b1 > b0:
            behind = [k for k, v in S['base']['n2_cells'].items() if v['reading'] == 'behind']
            n2txt = f'N2: Noise at the base level costs parity with the tuned RBF in {b1} of {nc} cells ({"; ".join(behind)}); behind with the noiseless exact kernel: {b0} of {nc}.'
        else:
            n2txt = (f'N2: The relation to the tuned RBF is the same with and without noise at the base level: cells behind {b0} of {nc} with the noiseless '
                     f'exact kernel, {b1} of {nc} in the device arm at the base level.')
        n2txt += f' Cells ahead of the tuned RBF: {a0} without noise, {a1} at the base level' + (f', {S["double"]["n2_counts"]["ahead"]} at the double level' if 'double' in levels else '') + \
                 '. No advantage claim follows from any outcome (C = 1 for the quantum arm, tuned RBF, simulated noise).'
        out_lines.append('- ' + n2txt)
    else:
        outcome = 'incomplete'
        out_lines.append(f'- **INCOMPLETE: {len(m_files)} of {N_EXPECTED} units present, levels {levels}. No outcome sentence is written.**')
    L = ['# Noise model at 8 qubits on every training row (two encoders, seeds 0 to 9), results', '',
         'Post hoc extension of `results/2026-11_noise_v3` (specified on 20 Nov 2026, after the results of the stored noise experiment were '
         'known; not a confirmation on fresh data). Design, noise levels, shot model, statistics and readings: `RUNBOOK.md`, committed and '
         'pushed before the first production job. This file is written by `nza_aggregate.py` from the aggregate tables; every reading '
         'sentence is the runbook sentence for the outcome observed.', '',
         '## Outcome against the fixed rule', ''] + out_lines + [
         '- What this does not say: more than 8 qubits were not run and cannot be at this row count (the density-matrix simulation holds a '
         '4^q matrix for every one of about 2.2 million pairs per unit and level); the noise is simulated (uniform depolarising gate noise and '
         'symmetric readout error), not a hardware run.', '',
         '## What ran', '',
         f'- {len(m_files)} of {N_EXPECTED} units (2 encoders x 10 seeds, 8 qubits), {rows_txt} training rows and {S["n_test_min"]} to {S["n_test_max"]} test rows per unit; '
         f'noise levels run: {", ".join(levels)} (plus noiseless); 4,096 shots, 20 Monte Carlo replicates per seed and level; {len(rep):,} replicate-level rows. '
         f'{"Complete." if complete else "INCOMPLETE."}',
         '- Same code as the stored experiment: `nza_run.py` loads `results/2026-11_noise_v3/nz_run.py` and calls its `level_values` and `run_task`; '
         'the only change is that the stratified subsample of 400 training rows is not taken. The tuned RBF is tuned on the same rows as the quantum SVM.']
    rate = kst['sim_sec_per_1000_pairs'].dropna() if 'sim_sec_per_1000_pairs' in kst.columns else pd.Series(dtype=float)
    pairs = (kst.n_train * (kst.n_train + 1) // 2 + kst.n_test * kst.n_train)
    if len(rate):
        L += [f'- Kernel entries: {int(pairs.min()):,} to {int(pairs.max()):,} simulated pairs per unit and level; measured {rate.min():.2f} to '
              f'{rate.max():.2f} seconds per 1,000 pairs with 8 threads (stored run at 400 rows: 175,400 pairs per unit and level, about 3.3 with 16 threads).']
    if notes:
        L += [f'- Run notes: {notes}']
    L += ['', '## N1, change against the noiseless exact kernel (test F1 and AUC, device arm: 4,096 shots, psd), stored 400-row cells beside', '']
    rows = []
    for metric in METRICS:
        for lv in levels:
            for m in cells:
                r = pick('q_minus_noiseless', metric, lv, 'shots', 'psd'); r = r[r.model == m].iloc[0]
                s = spick('q_minus_noiseless', metric, lv, 'shots', 'psd'); s = s[s.model == m].iloc[0]
                rows.append([MNAME[metric], cell_name(m), lv, f'{r.delta_mean:+.4f} [{r.t90_low:+.4f}, {r.t90_high:+.4f}]', f'{int(r.wins)}/{int(r.losses)}', fp(r.p_signflip), fp(r.p_holm), r.reading,
                             f'{s.delta_mean:+.4f} [{s.t90_low:+.4f}, {s.t90_high:+.4f}]', s.reading])
    L += [md_table(['metric', 'cell', 'level', 'all rows: mean diff [t 90% interval]', 'seeds up/down', 'p', 'Holm p (2 cells)', 'reading',
                    '400 rows (stored): mean diff [t 90% interval]', 'stored reading (Holm over 6 cells)'], rows), '',
          'Holm families hold the 2 cells of this run (the stored run: 6 cells); with 10 seeds the smallest two-sided sign-flip p is 2/1,024, so the smallest adjusted p here is 0.0039.', '',
          '## N2, quantum minus tuned RBF (test F1), stored 400-row cells beside', '']
    rows = []
    for (lv, mode, proj) in [('noiseless', 'exp', 'raw')] + [(lv, 'shots', 'psd') for lv in levels]:
        for m in cells:
            r = pick('q_minus_rbfcv', 'test_f1', lv, mode, proj); r = r[r.model == m].iloc[0]
            s = spick('q_minus_rbfcv', 'test_f1', lv, mode, proj); s = s[s.model == m].iloc[0]
            rows.append([cell_name(m), lv if lv != 'noiseless' else 'noiseless (exact kernel)', f'{r.a_mean:.4f}', f'{r.b_mean:.4f}', f'{r.delta_mean:+.4f} [{r.t90_low:+.4f}, {r.t90_high:+.4f}]',
                         fp(r.p_holm), r.reading, f'{s.a_mean:.4f}', f'{s.b_mean:.4f}', f'{s.delta_mean:+.4f} [{s.t90_low:+.4f}, {s.t90_high:+.4f}]', s.reading])
    L += [md_table(['cell', 'level', 'all rows: quantum F1', 'tuned RBF F1', 'mean diff [t 90% interval]', 'Holm p', 'reading',
                    '400 rows (stored): quantum F1', 'tuned RBF F1', 'mean diff [t 90% interval]', 'stored reading'], rows), '',
          '"No detectable difference" is not a shown equivalence. The AUC version and the arm without projection are in `contrasts.csv`.', '',
          '## N3, size of the kernel change (descriptive; means over seeds, exact expectation)', '']
    rows = []
    for _, r in n3[n3.level != 'noiseless'].iterrows():
        rows.append([r['rows'], r.model if r.model == 'both' else ENC_NAME[r.model], r.level, f'{r.train_offdiag_mean_abs_diff:.4f}', f'{r.train_diag_mean:.4f}',
                     f'{r.affine_slope:.3f}', f'{r.affine_r2:.4f}', f'{r.shots_mean_abs_err_offdiag:.4f}', f'{r.eff_rank_exp:.2f}'])
    L += [md_table(['rows', 'encoder', 'level', 'mean absolute change of off-diagonal entries', 'mean noisy diagonal', 'slope of noisy on noiseless',
                    'R squared', 'sampling error at 4,096 shots', 'effective rank'], rows), '',
          '## Limits', '',
          '- Post hoc: specified after the stored noise experiment was known. Seeds 0 to 9 are the seeds of the reported tables.',
          '- 8 qubits only. More qubits are out of reach with every training row: the simulation of one kernel entry holds a 4^q density matrix, '
          'and a unit has about 2.2 million entries per noise level.',
          f'- Noise levels run with every training row: {", ".join(levels)}. ' + (f'Not run: {", ".join(lv for lv in ALL_LEVELS if lv not in levels)} (cost, see `RUNBOOK.md`); '
                                                                                'the stress level (double) is shown at 400 rows only, in the stored run.' if len(levels) < len(ALL_LEVELS) else ''),
          '- Simulated noise, no hardware: uniform depolarising gate noise and symmetric readout error, cx on a line taken as native, no error mitigation.',
          '- C = 1 for the quantum SVM, not retuned under noise; the RBF is tuned. This favours the RBF.',
          '- About 237 test rows per seed, so per-seed F1 is coarse; intervals are over seeds only. MinMax scaling uses train plus test rows, as the reported runs.', '',
          '## Files', '',
          '`reading_N1_noise_effect.csv`, `reading_N2_parity.csv`, `reading_N3_kernel_change.csv`, `contrasts.csv`, `stored_vs_new.csv`, `cell_summary.csv`, '
          '`per_seed.csv`, `all_replicates.csv`, `kernel_per_seed.csv`, ' + ('`timing.csv`, ' if len(tim) else '') + '`summary.json`, `paper_sentence.md`, `REPRODUCE.md`, `checksums.md5`. '
          'Part files, per-pair probabilities and logs stay on the cluster under `/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows`.', '', CORRECTION_FILES]
    with open(os.path.join(out_dir, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')

    P = ['# Numbers for the paper (aggregates only; source tables in this folder)', '']
    if outcome == 'unchanged':
        P += [f'Sentence: "At 8 qubits the noise-model result holds with every training row ({rows_txt} per seed instead of 400): at the base noise level and '
              f'4,096 shots the test F1 stays within 0.02 of the noiseless kernel for both encoders (10 seeds). More qubits were not simulated (density matrices)."', '']
    elif outcome == 'degraded':
        P += [f'Sentence: "With every training row ({rows_txt} per seed) noise at the base level costs F1 in {S["base"]["n1_counts"]["degraded"]} of {nc} cells at 8 qubits; '
              f'the noise-model result holds for 400 training rows only."', '']
    elif outcome == 'not_resolved':
        P += [f'Sentence: "With every training row ({rows_txt} per seed) there is no detectable change of F1 under noise at the base level at 8 qubits; equivalence within '
              f'0.02 is shown in {S["base"]["n1_counts"]["unchanged within 0.02"]} of {nc} cells."', '']
    else:
        P += ['INCOMPLETE: no sentence.', '']
    P += [f'- Units: 2 encoders x 10 seeds, 8 qubits, {rows_txt} training rows, {S["n_test_min"]} to {S["n_test_max"]} test rows; levels run: {", ".join(levels)}.']
    for lv in levels:
        for k, v in S[lv]['n1_cells'].items():
            P += [f'- Change of test F1 against the noiseless kernel, {lv} level, 4,096 shots, {k}: {v["delta"]:+.4f}, 90 percent interval [{v["t90_low"]:+.4f}, {v["t90_high"]:+.4f}], Holm p {fp(v["p_holm"])}: {v["reading"]}.']
    for lv in levels:
        for k, v in S[lv]['n1_auc_cells'].items():
            P += [f'- Change of test AUC against the noiseless kernel, {lv} level, 4,096 shots, {k}: {v["delta"]:+.4f}, 90 percent interval [{v["t90_low"]:+.4f}, {v["t90_high"]:+.4f}], Holm p {fp(v["p_holm"])}: {v["reading"]}.']
    for lv in ['noiseless'] + levels:
        for k, v in S[lv]['n2_cells'].items():
            P += [f'- Quantum minus tuned RBF, test F1, {lv}{" (exact kernel)" if lv == "noiseless" else " level, 4,096 shots"}, {k}: {v["delta"]:+.4f} [{v["t90_low"]:+.4f}, {v["t90_high"]:+.4f}], Holm p {fp(v["p_holm"])}: {v["reading"]}.']
    P += ['- Status: post hoc extension of the stored noise experiment; simulated noise; 8 qubits only.']
    with open(os.path.join(out_dir, 'paper_sentence.md'), 'w') as f:
        f.write('\n'.join(P) + '\n')
    print(f'aggregated {len(m_files)} M parts and {len(k_files)} K parts into {out_dir}; complete {complete}; levels {levels}; outcome {outcome}')
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(WORK, 'parts'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--notes', default='')
    a = ap.parse_args()
    main(a.parts, a.out, a.notes)
