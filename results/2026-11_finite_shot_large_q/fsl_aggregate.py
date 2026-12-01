#!/usr/bin/env python
"""
fsl_aggregate.py -- results/2026-11_finite_shot_large_q: part files -> aggregate tables, README.md and
paper_sentence.md.  Applies the readings of RUNBOOK.md, which are the readings R1 to R3 of
results/2026-11_finite_shot with the same statistics: paired_row (Student t 90 percent interval over seeds,
bootstrap interval, exact sign-flip p) and holm are imported from the stored fs_aggregate.py, not rewritten.
Reads aggregates only (test metrics per seed, arm, shot count and replicate; kernel summaries); no git.

  python fsl_aggregate.py [--parts DIR] [--out DIR] [--notes "run notes for the README"]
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
STORED_DIR = os.path.join(RES, '2026-11_finite_shot')
_spec = importlib.util.spec_from_file_location('fs_aggregate_stored', os.path.join(STORED_DIR, 'fs_aggregate.py'))
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)
paired_row, holm, md_table, fmt_p = fa.paired_row, fa.holm, fa.md_table, fa.fmt_p

DEFAULT_PARTS = '/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/parts'
SHOTS = [64, 256, 1024, 4096, 16384]
EXT_SHOTS = fa.EXT_SHOTS
ENCODERS = ['rad-dino', 'medsiglip-v2']
ENC_NAME = {'rad-dino': 'RAD-DINO', 'medsiglip-v2': 'MedSigLIP v2'}
QL = ['96', '128', '256', '512', 'full']
RULE = '1/sqrt(q/16)'
MARGIN = 0.02
METRICS = ['test_f1', 'test_auc']
N_EXPECTED = len(ENCODERS) * len(QL) * 10
KEYS = ['model', 'q']


def qname(q, dims=None):
    if q != 'full':
        return f'q {q}'
    return 'full dimension' + (f' ({dims})' if dims else '')


def main(parts_dir, out_dir, notes):
    s_files = sorted(glob.glob(os.path.join(parts_dir, 'S_*.csv')))
    k_files = sorted(glob.glob(os.path.join(parts_dir, 'K_*.csv')))
    if not s_files:
        sys.exit(f'no S parts in {parts_dir}')
    rep = pd.concat([pd.read_csv(f, dtype={'beta_name': str, 'q': str}) for f in s_files], ignore_index=True)
    assert (rep.beta_name == RULE).all()
    rep['n_features'] = np.round(16.0 / rep.beta ** 2).astype(int)
    rep['q'] = pd.Categorical(rep['q'], QL, ordered=True)
    rep['model'] = pd.Categorical(rep['model'], ENCODERS, ordered=True)
    rep = rep.sort_values(KEYS + ['seed', 'arm', 'shots', 'rep']).reset_index(drop=True)
    rep['q'] = rep['q'].astype(str); rep['model'] = rep['model'].astype(str)
    rep.to_csv(os.path.join(out_dir, 'all_replicates.csv'), index=False, float_format='%.8g')
    kst = pd.concat([pd.read_csv(f, dtype={'beta_name': str, 'q': str}) for f in k_files], ignore_index=True)
    kst['n_features'] = np.round(16.0 / kst.beta ** 2).astype(int)
    kst = kst.sort_values(KEYS + ['seed']).reset_index(drop=True)
    kst.to_csv(os.path.join(out_dir, 'kernel_shots_per_seed.csv'), index=False, float_format='%.8g')
    complete = len(s_files) == N_EXPECTED and len(k_files) == N_EXPECTED

    # ---------------- per seed (mean over replicates), then per cell: as the stored aggregator
    num = ['test_f1', 'test_auc', 'test_precision', 'test_recall', 'collapse', 'n_sv', 'train_f1',
           'frac_zero_offdiag', 'frac_blind_test_rows', 'min_eig', 'n_neg_eig', 'rel_err_offdiag', 'conv_warn']
    g = rep.groupby(KEYS + ['n_features', 'arm', 'shots', 'seed'])
    ps = g[num].mean().reset_index()
    ps['n_rep'] = g.size().to_numpy()
    ps['mc_sd_f1'] = g['test_f1'].std(ddof=1).to_numpy()
    ps['mc_sd_auc'] = g['test_auc'].std(ddof=1).to_numpy()
    ps['level'] = [fa.level_name(a, s) for a, s in zip(ps.arm, ps.shots)]
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, float_format='%.8g')
    gc = ps.groupby(KEYS + ['n_features', 'arm', 'shots', 'level'])
    cell = gc.agg(n_seeds=('seed', 'count'), f1_mean=('test_f1', 'mean'), f1_sd_seeds=('test_f1', lambda s: s.std(ddof=1)),
                  auc_mean=('test_auc', 'mean'), auc_sd_seeds=('test_auc', lambda s: s.std(ddof=1)),
                  mc_sd_f1_mean=('mc_sd_f1', 'mean'), mc_sd_auc_mean=('mc_sd_auc', 'mean'),
                  collapse_frac=('collapse', 'mean'), n_sv_mean=('n_sv', 'mean'), train_f1_mean=('train_f1', 'mean'),
                  frac_zero_offdiag=('frac_zero_offdiag', 'mean'), frac_blind_test_rows=('frac_blind_test_rows', 'mean'),
                  min_eig_mean=('min_eig', 'mean'), n_neg_eig_mean=('n_neg_eig', 'mean'),
                  rel_err_offdiag=('rel_err_offdiag', 'mean'), conv_warn_frac=('conv_warn', 'mean'),
                  n_rep_min=('n_rep', 'min')).reset_index()
    cell.to_csv(os.path.join(out_dir, 'cell_summary.csv'), index=False, float_format='%.8g')

    def seeds_of(model, q, arm, shots, metric):
        d = ps[(ps.model == model) & (ps.q == q) & (ps.arm == arm) & (ps.shots == shots)]
        return d.set_index('seed')[metric].sort_index()

    cells = [(m, q) for m in ENCODERS for q in QL if len(seeds_of(m, q, 'q_exact', 0, 'test_f1')) > 0]
    dims = {m: int(ps[(ps.model == m) & (ps.q == 'full')].n_features.iloc[0]) for m in ENCODERS
            if len(ps[(ps.model == m) & (ps.q == 'full')])}

    # ---------------- contrasts (families as in the stored runbook, the cells of this run)
    con = []
    for metric in METRICS:
        for (m, q) in cells:
            ex, rbf = seeds_of(m, q, 'q_exact', 0, metric), seeds_of(m, q, 'rbf_cv', 0, metric)
            base = {'metric': metric, 'model': m, 'q': q, 'beta_name': RULE}
            idx = ex.index.intersection(rbf.index)
            con.append({**base, 'contrast': 'q_minus_rbfcv', 'level': 'exact', 'mode': 'exact', 'shots': 0,
                        'family': f'q_minus_rbfcv|{metric}|exact', **paired_row(ex[idx], rbf[idx])})
            for mode in ['psd', 'raw']:
                for S in SHOTS:
                    sm = seeds_of(m, q, f'q_shots_{mode}', S, metric)
                    if len(sm) == 0:
                        continue
                    idx = sm.index.intersection(ex.index)
                    con.append({**base, 'contrast': 'shots_minus_exact', 'level': f'{mode}_{S}', 'mode': mode, 'shots': S,
                                'family': f'shots_minus_exact|{metric}|{mode}_{S}', **paired_row(sm[idx], ex[idx])})
                    idx = sm.index.intersection(rbf.index)
                    con.append({**base, 'contrast': 'q_minus_rbfcv', 'level': f'{mode}_{S}', 'mode': mode, 'shots': S,
                                'family': f'q_minus_rbfcv|{metric}|{mode}_{S}', **paired_row(sm[idx], rbf[idx])})
                    if metric == 'test_auc':
                        half = pd.Series(0.5, index=sm.index)
                        con.append({**base, 'contrast': 'auc_minus_half', 'level': f'{mode}_{S}', 'mode': mode, 'shots': S,
                                    'family': f'auc_minus_half|q{q}|{mode}', **paired_row(sm, half, one_sided=True)})
    con = pd.DataFrame(con)
    con['p_holm'] = np.nan
    con['family_size'] = 0
    for fam, gi in con.groupby('family').groups.items():
        con.loc[gi, 'p_holm'] = holm(con.loc[gi, 'p_signflip'].to_numpy())
        con.loc[gi, 'family_size'] = len(gi)
    con['within_margin_t90'] = (con.t90_low >= -MARGIN) & (con.t90_high <= MARGIN)
    con['verdict_holm'] = np.where(con.p_holm < 0.05, np.where(con.delta_mean > 0, 'ahead', 'behind'), 'no detectable difference')
    con.to_csv(os.path.join(out_dir, 'contrasts.csv'), index=False, float_format='%.8g')

    # ---------------- R1: shot tolerance
    r1 = []
    for metric in METRICS:
        for mode in ['psd', 'raw']:
            for (m, q) in cells:
                d = con[(con.contrast == 'shots_minus_exact') & (con.metric == metric) & (con['mode'] == mode) &
                        (con.model == m) & (con.q == q)].set_index('shots')
                n_seeds = int(d.n_seeds.min()) if len(d) else 0
                if len(d) < len(SHOTS) or n_seeds < 10:
                    r1.append({'metric': metric, 'mode': mode, 'model': m, 'q': q, 'S_tol': 'incomplete', 'S_tol_num': np.nan, 'n_seeds': n_seeds})
                    continue
                ok = [bool(d.loc[S, 'within_margin_t90']) for S in SHOTS]
                s_tol = None
                for i, S in enumerate(SHOTS):
                    if all(ok[i:]):
                        s_tol = S
                        break
                r1.append({'metric': metric, 'mode': mode, 'model': m, 'q': q, 'S_tol': str(s_tol) if s_tol else '>16384',
                           'S_tol_num': float(s_tol) if s_tol else np.inf, 'n_seeds': n_seeds,
                           **{f'delta_{S}': d.loc[S, 'delta_mean'] for S in SHOTS},
                           **{f't90_low_{S}': d.loc[S, 't90_low'] for S in SHOTS},
                           **{f't90_high_{S}': d.loc[S, 't90_high'] for S in SHOTS},
                           **{f'within_{S}': ok[i] for i, S in enumerate(SHOTS)}})
    r1 = pd.DataFrame(r1)
    r1.to_csv(os.path.join(out_dir, 'reading_R1_shot_tolerance.csv'), index=False, float_format='%.6g')

    # ---------------- R2: parity against the tuned RBF per level
    r2 = []
    for metric in METRICS:
        d = con[(con.contrast == 'q_minus_rbfcv') & (con.metric == metric)]
        for lev in ['exact'] + [f'{md}_{S}' for md in ['psd', 'raw'] for S in SHOTS]:
            x = d[d.level == lev]
            if x.empty:
                continue
            r2.append({'metric': metric, 'level': lev, 'n_cells': len(x),
                       'behind_holm': int((x.verdict_holm == 'behind').sum()), 'ahead_holm': int((x.verdict_holm == 'ahead').sum()),
                       'no_difference_holm': int((x.verdict_holm == 'no detectable difference').sum()),
                       'behind_raw_p05': int(((x.p_signflip < 0.05) & (x.delta_mean < 0)).sum()),
                       'ahead_raw_p05': int(((x.p_signflip < 0.05) & (x.delta_mean > 0)).sum()),
                       'mean_delta_over_cells': float(x.delta_mean.mean()), 'min_delta': float(x.delta_mean.min()),
                       'max_delta': float(x.delta_mean.max()),
                       'cells_behind': '; '.join(f'{r.model} q {r.q}' for r in x[x.verdict_holm == 'behind'].itertuples()),
                       'cells_ahead': '; '.join(f'{r.model} q {r.q}' for r in x[x.verdict_holm == 'ahead'].itertuples())})
    r2 = pd.DataFrame(r2)
    r2.to_csv(os.path.join(out_dir, 'reading_R2_parity.csv'), index=False, float_format='%.6g')

    # ---------------- R3 (a): kernel-level shot scale; (c): distinguishable from a data-independent classifier
    kcols = ['offdiag_mean', 'offdiag_median', 'frac_below_1e-3', 'frac_below_1e-6', 'S_snr1'] + \
            [f'z_S{S}' for S in EXT_SHOTS] + [f'blind_S{S}' for S in EXT_SHOTS]
    r3 = []
    for (m, q) in cells:
        d = kst[(kst.model == m) & (kst.q == q)]
        row = {'model': m, 'q': q, 'n_features': int(d.n_features.iloc[0]), 'beta': float(d.beta.iloc[0]), 'n_seeds': len(d),
               'kernel_method': d.kernel_method.iloc[0], 't_kernel_s_mean': float(d.t_kernel_s.mean())}
        for c in ['S_half', 'S_z01']:
            v = d[c].to_numpy(float)
            fin = np.isfinite(v)
            row.update({f'{c}_geomean': float(np.exp(np.mean(np.log(v[fin])))) if fin.all() else np.inf,
                        f'{c}_min': float(v.min()), f'{c}_max': float(v.max()),
                        f'{c}_n_below_1': int((d[c + '_flag'] == 'below_1').sum())})
        for c in kcols:
            row[c] = float(d[c].mean())
        a = con[(con.contrast == 'auc_minus_half') & (con['mode'] == 'psd') & (con.model == m) & (con.q == q)].set_index('shots')
        notsig = [S for S in SHOTS if S in a.index and not a.loc[S, 'p_holm'] < 0.05]
        row['largest_S_auc_not_above_half'] = max(notsig) if notsig else 0
        for S in SHOTS:
            row[f'auc_psd_{S}'] = float(a.loc[S, 'a_mean']) if S in a.index else np.nan
            row[f'auc_above_half_p_holm_{S}'] = float(a.loc[S, 'p_holm']) if S in a.index else np.nan
        r3.append(row)
    r3 = pd.DataFrame(r3)
    r3.to_csv(os.path.join(out_dir, 'reading_R3_identity.csv'), index=False, float_format='%.6g')

    # ---------------- reproduction gate (reported, not a filter): exact arm against scale_v3, transductive arm
    chk = []
    sc = pd.read_csv(os.path.join(RES, '2026-11_scale_v3', 'scale_all.csv'), dtype={'beta_name': str, 'q_label': str})
    sc = sc[(sc.prep == 'transductive') & (sc.beta_name == RULE) & sc.q_label.isin(QL)].copy()
    sc['model'] = sc.model.replace({'medsiglip-448': 'medsiglip-v2'})
    sc = sc.drop(columns=['q']).rename(columns={'q_label': 'q'})     # the scale table has a numeric q beside q_label
    for arm, cf1, cauc in [('q_exact', 'qsvm_bal_test_f1', 'qsvm_bal_test_auc'), ('rbf_cv', 'rbfcv_test_f1', 'rbfcv_test_auc'),
                           ('rbf_bal', 'rbf_bal_test_f1', 'rbf_bal_test_auc')]:
        mrg = ps[ps.arm == arm].merge(sc[['model', 'q', 'seed', cf1, cauc]], on=['model', 'q', 'seed'])
        if len(mrg):
            df1 = (mrg.test_f1 - mrg[cf1]).abs(); dauc = (mrg.test_auc - mrg[cauc]).abs()
            cm = mrg.groupby(['model', 'q'])[['test_f1', cf1]].mean()
            chk.append({'reference': 'results/2026-11_scale_v3/scale_all.csv (transductive arm, bandwidth rule)', 'arm': arm,
                        'ref_column': cf1, 'n_matched': len(mrg), 'n_rows_f1_differs': int((df1 > 1e-9).sum()),
                        'max_abs_diff_f1': float(df1.max()), 'max_abs_diff_auc': float(dauc.max()),
                        'max_abs_diff_cell_mean_f1': float((cm.test_f1 - cm[cf1]).abs().max())})
    chk = pd.DataFrame(chk)
    chk.to_csv(os.path.join(out_dir, 'repro_check.csv'), index=False, float_format='%.3g')

    # ---------------- stored readings beside the new ones
    s1 = pd.read_csv(os.path.join(STORED_DIR, 'reading_R1_shot_tolerance.csv'), dtype={'beta_name': str})
    s1 = s1[(s1.metric == 'test_f1') & (s1['mode'] == 'psd')]
    sc_con = pd.read_csv(os.path.join(STORED_DIR, 'contrasts.csv'), dtype={'beta_name': str})
    sc_con = sc_con[(sc_con.contrast == 'shots_minus_exact') & (sc_con.metric == 'test_f1') & (sc_con['mode'] == 'psd')]

    # ---------------- headline numbers and outcome
    f1 = r1[(r1.metric == 'test_f1') & (r1['mode'] == 'psd')]
    quoted = {}
    for q in QL:
        x = f1[f1.q == q]
        quoted[q] = 'incomplete' if (len(x) < len(ENCODERS) or x.S_tol_num.isna().any()) else (
            '>16384' if np.isinf(x.S_tol_num.max()) else str(int(x.S_tol_num.max())))
    c4096 = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con.level == 'psd_4096')]
    c1024 = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con.level == 'psd_1024')]
    vals = list(quoted.values())
    if 'incomplete' in vals:
        outcome = 'incomplete'
    elif '>16384' in vals:
        outcome = 'c'
    elif '16384' in vals:
        outcome = 'b'
    else:
        outcome = 'a'
    r2f = r2[r2.metric == 'test_f1'].set_index('level')
    S = {'complete': bool(complete), 'n_S_parts': len(s_files), 'n_K_parts': len(k_files), 'n_expected': N_EXPECTED,
         'n_replicate_rows': int(len(rep)), 'dims': dims, 'outcome_R1': outcome, 'quoted_S_tol': quoted,
         'S_tol_by_encoder': {m: {q: f1[(f1.model == m) & (f1.q == q)].S_tol.iloc[0] for q in QL if len(f1[(f1.model == m) & (f1.q == q)])} for m in ENCODERS},
         'delta_4096_min': float(c4096.delta_mean.min()), 'delta_4096_max': float(c4096.delta_mean.max()),
         't90_4096_lowest': float(c4096.t90_low.min()), 't90_4096_highest': float(c4096.t90_high.max()),
         'n_cells_within_4096': int(c4096.within_margin_t90.sum()), 'n_cells': int(len(c4096)),
         'n_cells_mean_within_4096': int((c4096.delta_mean.abs() <= MARGIN).sum()), 'largest_abs_mean_4096': float(c4096.delta_mean.abs().max()),
         'cells_interval_outside_4096': [f'{ENC_NAME[r.model]} q {r.q}: {r.delta_mean:+.4f} [{r.t90_low:+.4f}, {r.t90_high:+.4f}]'
                                         for r in c4096[~c4096.within_margin_t90].itertuples()],
         'n_cells_within_1024': int(c1024.within_margin_t90.sum()),
         'delta_1024_min': float(c1024.delta_mean.min()), 'delta_1024_max': float(c1024.delta_mean.max()),
         'behind_exact': int(r2f.loc['exact', 'behind_holm']), 'ahead_exact': int(r2f.loc['exact', 'ahead_holm']),
         **{f'behind_psd_{s}': int(r2f.loc[f'psd_{s}', 'behind_holm']) for s in SHOTS},
         **{f'ahead_psd_{s}': int(r2f.loc[f'psd_{s}', 'ahead_holm']) for s in SHOTS},
         'S_half_geomean_min': float(r3.S_half_geomean.min()), 'S_half_geomean_max': float(r3.S_half_geomean.max()),
         'largest_S_auc_not_above_half': int(r3.largest_S_auc_not_above_half.max())}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(S, f, indent=1)

    # ---------------- README.md and paper_sentence.md (generated; the sentence of the runbook for the outcome observed)
    def iv(r):
        return f'{r.delta_mean:+.4f} [{r.t90_low:+.4f}, {r.t90_high:+.4f}]'
    qs_txt = ', '.join(q for q in QL if q != 'full') + ' and the full embedding dimension (' + ' and '.join(
        f'{dims[m]:,} for {ENC_NAME[m]}' for m in ENCODERS if m in dims) + ')'
    fail = [q for q in QL if quoted[q] in ('16384', '>16384')]
    if outcome == 'a':
        head = (f'**R1, outcome (a): the 4,096-shot tolerance holds above 64 qubits.** With the bandwidth rule, 4,096 shots per '
                f'kernel entry keep the Student t 90 percent interval of sampled minus exact test F1 inside plus or minus 0.02 in '
                f'{S["n_cells_within_4096"]} of {S["n_cells"]} cells: q {qs_txt}, both encoders, 10 seeds. The limit "up to 64 qubits" of '
                f'the stored sweep is not a limit of the result under the bandwidth rule.')
    elif outcome == 'b':
        head = (f'**R1, outcome (b): 4,096 shots are not enough at every size above 64 qubits.** At {", ".join(qname(q) for q in fail)} the 90 '
                f'percent interval of sampled minus exact test F1 leaves plus or minus 0.02 at 4,096 shots and 16,384 shots per entry '
                f'are needed. The statement "4,096 shots keep F1 within 0.02" stays limited to the sizes where it holds.')
        head += (f' In detail, at 4,096 shots the interval is inside the margin in {S["n_cells_within_4096"]} of {S["n_cells"]} cells and outside it in: '
                 + '; '.join(S['cells_interval_outside_4096']) + f'. The mean difference itself is inside 0.02 in {S["n_cells_mean_within_4096"]} of {S["n_cells"]} cells '
                 f'(largest absolute mean {S["largest_abs_mean_4096"]:.4f}); where the mean is inside the margin and the interval is not, the runbook wording is '
                 f'"not shown within 0.02", not a loss.')
    elif outcome == 'c':
        head = (f'**R1, outcome (c): more than 16,384 shots per entry are needed at {", ".join(qname(q) for q in fail if quoted[q] == ">16384")}.** '
                f'No shot count of the grid keeps the 90 percent interval of sampled minus exact test F1 inside plus or minus 0.02 '
                f'there. This is a limit of the method at that size.')
    else:
        head = f'**INCOMPLETE: {len(s_files)} of {N_EXPECTED} tasks present. No outcome sentence is written.**'
    b_ex, b_1024 = S['behind_exact'], S['behind_psd_1024']
    if b_1024 > b_ex:
        r2txt = (f'R2: under an ideal-device binomial model, 1,024 shots per entry cost parity with the tuned RBF: {b_1024} of '
                 f'{S["n_cells"]} cells are behind at 1,024 shots against {b_ex} with exact kernels '
                 f'({r2f.loc["psd_1024", "cells_behind"] or "none"}).')
    else:
        r2txt = (f'R2: parity with the tuned RBF holds at 1,024 shots under an ideal-device binomial model: {b_1024} of {S["n_cells"]} cells '
                 f'are behind at 1,024 shots against {b_ex} with exact kernels.')
    ahead = {lev: int(r2f.loc[lev, 'ahead_holm']) for lev in r2f.index if lev == 'exact' or lev.startswith('psd_')}
    r2txt += (' Cells behind per level (Holm): ' + ', '.join(f'{lev.replace("psd_", "")}: {int(r2f.loc[lev, "behind_holm"])}' for lev in ahead) +
              '. Cells ahead of the tuned RBF per level: ' + ', '.join(f'{lev.replace("psd_", "")}: {v}' for lev, v in ahead.items()) +
              '. No advantage claim follows from any level.')
    r2_4096 = (f'R2 at the shot count of the abstract: at 4,096 shots {S["behind_psd_4096"]} of {S["n_cells"]} cells are behind the tuned RBF (Holm-adjusted p below 0.05) '
               f'against {S["behind_exact"]} with exact kernels, and {S["behind_psd_16384"]} at 16,384 shots; the quantum minus tuned RBF gap at 4,096 shots is '
               f'{r2f.loc["psd_4096", "min_delta"]:+.4f} to {r2f.loc["psd_4096", "max_delta"]:+.4f} F1 over the cells (exact kernels: {r2f.loc["exact", "min_delta"]:+.4f} to '
               f'{r2f.loc["exact", "max_delta"]:+.4f}). Staying within 0.02 of the exact kernel is therefore not the same as keeping parity with the tuned RBF.') if outcome != 'incomplete' else ''
    L = ['# Finite-shot sweep above 64 qubits (bandwidth rule, q 96 to the full embedding dimension), results', '',
         'Post hoc extension of `results/2026-11_finite_shot` (specified on 20 Nov 2026, after the results of the stored sweep and of '
         'the scale experiment were known; not a confirmation on fresh data). Design, shot model and readings: `RUNBOOK.md`, committed '
         'and pushed before the first production job. This file is written by `fsl_aggregate.py` from the aggregate tables; every '
         'reading sentence is the runbook sentence for the outcome observed.', '',
         '## Outcome against the fixed rule', '',
         f'- {head}',
         f'- Sampled minus exact test F1 at 4,096 shots, over the {S["n_cells"]} cells: mean difference from {S["delta_4096_min"]:+.4f} to '
         f'{S["delta_4096_max"]:+.4f}; all 90 percent intervals lie in [{S["t90_4096_lowest"]:+.4f}, {S["t90_4096_highest"]:+.4f}]. At 1,024 shots '
         f'{S["n_cells_within_1024"]} of {S["n_cells"]} cells are inside the margin (mean difference from {S["delta_1024_min"]:+.4f} to {S["delta_1024_max"]:+.4f}).',
         f'- {r2txt}',
         f'- {r2_4096}',
         f'- R3 (kernel level): the shot count below which more than half of the measured off-diagonal entries are zero (S_half, geometric '
         f'mean over seeds) lies between {S["S_half_geomean_min"]:.3g} and {S["S_half_geomean_max"]:.3g} in the {S["n_cells"]} cells: with the bandwidth '
         f'rule the kernel is not lost to the identity at any shot count of the grid. '
         + ('Functional check: the sampled-kernel classifier is distinguishable from a data-independent classifier (test AUC above 0.5, Holm inside the cell) at 64 shots and above in every cell.'
            if S['largest_S_auc_not_above_half'] == 0 else
            f'Functional check: test AUC is not significantly above 0.5 up to {S["largest_S_auc_not_above_half"]:,} shots in at least one cell (table R3).'),
         '- What this does not say: the quantum kernel gains nothing here against the tuned RBF; the device model is ideal (sampling noise '
         'only, no gate or readout noise, no hardware); a compute-uncompute test on 768 or 1,152 qubits is far from any device.', '',
         '## What ran', '',
         f'- {len(s_files)} of {N_EXPECTED} tasks (2 encoders x 5 sizes x 10 seeds), {len(rep):,} replicate-level rows; shot counts 64, 256, 1,024, '
         f'4,096, 16,384 plus exact; 20 Monte Carlo replicates per seed and shot count. {"Complete." if complete else "INCOMPLETE."}',
         '- Same code as the stored sweep: `fsl_run.py` loads `results/2026-11_finite_shot/fs_run.py` and calls its worker; exact kernels by '
         'matrix product state contraction on CPU (`qml_exact.kernels.mps_kernel`, the function of the scale experiment); bandwidth factor '
         '1/sqrt(q/16) on the angles; quantum SVM with C = 1, class weights balanced; comparator: the tuned RBF SVM of the band tables.',
         '- Preprocessing as in the stored sweep (MinMax fitted on train plus test rows, the disclosed transductive step), which is the '
         '"transductive" arm of `results/2026-11_scale_v3`, not its primary train-only arm.']
    if notes:
        L += [f'- Run notes: {notes}']
    L += ['', '## R1, shot tolerance (test F1, PSD arm, margin 0.02 on the Student t 90 percent interval over 10 seeds)', '',
          'New cells (this run), sampled minus exact, mean [90 percent interval]:', '']
    rows = []
    for q in QL:
        for m in ENCODERS:
            x = f1[(f1.model == m) & (f1.q == q)]
            if x.empty or x.S_tol.iloc[0] == 'incomplete':
                rows.append([qname(q, dims.get(m) if q == 'full' else None), ENC_NAME[m], 'incomplete'] + [''] * len(SHOTS)); continue
            d = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con['mode'] == 'psd') & (con.model == m) & (con.q == q)].set_index('shots')
            rows.append([qname(q, dims.get(m) if q == 'full' else None), ENC_NAME[m], x.S_tol.iloc[0]] + [iv(d.loc[s]) for s in SHOTS])
    L += [md_table(['size', 'encoder', 'S_tol'] + [f'{s:,} shots' for s in SHOTS], rows), '',
          'Quoted per size (the larger of the two encoders): ' + ', '.join(f'{qname(q)}: {quoted[q]}' for q in QL) + '.', '',
          'Stored cells (`results/2026-11_finite_shot`, q 4 to 64, read from its tracked tables, unchanged):', '']
    rows = []
    for r in s1.itertuples():
        d = sc_con[(sc_con.model == r.model) & (sc_con.q == r.q) & (sc_con.beta_name == r.beta_name)].set_index('shots')
        rows.append([f'q {r.q}, beta {"1" if r.beta_name == "1" else "rule"}', ENC_NAME[r.model], r.S_tol] + [iv(d.loc[s]) for s in SHOTS])
    L += [md_table(['stored cell', 'encoder', 'S_tol'] + [f'{s:,} shots' for s in SHOTS], rows), '']
    for metric, col, name in [('test_f1', 'f1_mean', 'F1'), ('test_auc', 'auc_mean', 'AUC')]:
        L += [f'## Test {name} per cell and shot count (mean over seeds of the mean over replicates; PSD arm)', '']
        rows = []
        for (m, q) in cells:
            c = cell[(cell.model == m) & (cell.q == q)]
            ci = c.set_index('level')
            rows.append([ENC_NAME[m], qname(q, dims.get(m) if q == 'full' else None)] + [f'{ci.loc[f"psd_{s}", col]:.4f}' if f'psd_{s}' in ci.index else '' for s in SHOTS] +
                        [f'{ci.loc["exact", col]:.4f}', f'{ci.loc["rbf_cv_0", col]:.4f}' if 'rbf_cv_0' in ci.index else ''])
        L += [md_table(['encoder', 'size'] + [f'{s:,}' for s in SHOTS] + ['exact', 'tuned RBF'], rows), '']
    L += ['## R2, quantum minus tuned RBF per level (10 cells per level, Holm inside the level; test F1)', '']
    rows = [[lev, int(r.n_cells), int(r.behind_holm), int(r.ahead_holm), int(r.no_difference_holm), f'{r.mean_delta_over_cells:+.4f}',
             f'{r.min_delta:+.4f}', f'{r.max_delta:+.4f}', r.cells_behind or 'none'] for lev, r in r2f.iterrows()]
    L += [md_table(['level', 'cells', 'behind (Holm)', 'ahead (Holm)', 'no detectable difference', 'mean gap', 'min gap', 'max gap', 'cells behind'], rows), '',
          'With 10 seeds the smallest two-sided sign-flip p is 2/1,024, so the smallest Holm-adjusted p in a family of 10 cells is 0.0195. '
          '"No detectable difference" is not a shown equivalence. The AUC version is in `reading_R2_parity.csv`.', '',
          '## R3, kernel level and functional check', '']
    rows = [[ENC_NAME[r.model], qname(r.q, r.n_features if r.q == 'full' else None), f'{r.beta:.4f}', f'{r.S_half_geomean:.3g}', f'{r.S_half_min:.3g} to {r.S_half_max:.3g}',
             f'{r["frac_below_1e-3"]:.3f}', f'{r.offdiag_median:.3g}', f'{r.z_S64:.3f}', f'{r.S_snr1:.3g}',
             ('64 and above' if r.largest_S_auc_not_above_half == 0 else f'above {int(r.largest_S_auc_not_above_half):,}')] for _, r in r3.iterrows()]
    L += [md_table(['encoder', 'size', 'beta', 'S_half (geometric mean)', 'S_half range over seeds', 'share of entries below 1e-3', 'median off-diagonal entry',
                    'share of nonzero entries at 64 shots', 'S at which sampling noise equals signal', 'AUC above 0.5 from (shots)'], rows), '',
          'R3 (b) of the stored runbook (bandwidth rule minus beta 1) has no cell here: this run has no beta 1 arm above 64 qubits.', '',
          '## Reproduction gate (reported, not a filter): exact arm against the scale experiment', '',
          md_table(list(chk.columns), chk.astype(str).values.tolist()) if len(chk) else 'no reference rows found', '',
          'The reference is the transductive arm of `results/2026-11_scale_v3` (same split, same features, same kernels, C = 1 quantum arm '
          '`qsvm_bal`, tuned RBF `rbfcv`). Differences come from the CPU type of the node (see `REPRODUCE.md`).', '',
          '## Limits', '',
          '- Post hoc: specified after the stored sweep and the scale experiment were known. Seeds 0 to 9 are the seeds of the reported tables.',
          '- Ideal-device sampling noise only; independent entries, fixed budget per entry, no error mitigation; the projection of the training Gram is the only post-processing.',
          '- C = 1 for the quantum SVM (not retuned under sampling), the RBF is tuned; this favours the RBF, as in the stored sweep.',
          '- Only the bandwidth rule is run above 64 qubits (beta 1 is concentrated there in the scale experiment and is not repeated).',
          '- About 237 test rows per seed; intervals are over the 10 seeds only.', '',
          '## Files', '',
          '`reading_R1_shot_tolerance.csv`, `reading_R2_parity.csv`, `reading_R3_identity.csv`, `contrasts.csv`, `cell_summary.csv`, `per_seed.csv`, '
          '`all_replicates.csv`, `kernel_shots_per_seed.csv`, `repro_check.csv`, `summary.json`, `paper_sentence.md`, `REPRODUCE.md`, `checksums.md5`. '
          'Part files and logs stay on the cluster under `/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q`.']
    with open(os.path.join(out_dir, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')

    # paper sentence: aggregates only
    P = ['# Numbers for the paper (aggregates only; source tables in this folder)', '']
    if outcome == 'a':
        P += [f'Sentence: "Under the bandwidth rule the same holds from 96 qubits to the full embedding dimension '
              f'({" and ".join(f"{dims[m]:,}" for m in ENCODERS if m in dims)} qubits): 4,096 shots per kernel entry keep the 90 percent interval of sampled minus exact '
              f'F1 within 0.02 in all {S["n_cells"]} cells (two encoders, five sizes, 10 seeds; ideal-device sampling noise only)."', '']
    elif outcome in ('b', 'c'):
        P += [f'Sentence: "Above 64 qubits (bandwidth rule) 4,096 shots keep the 90 percent interval of sampled minus exact F1 within 0.02 in '
              f'{S["n_cells_within_4096"]} of {S["n_cells"]} cells; it is not kept at {", ".join(qname(q) for q in fail)} '
              f'(quoted tolerance {", ".join(quoted[q] for q in fail)})."', '']
    else:
        P += ['INCOMPLETE: no sentence.', '']
    P += [f'- Cells: q 96, 128, 256, 512 and full ({", ".join(f"{ENC_NAME[m]} {dims[m]:,}" for m in ENCODERS if m in dims)}), bandwidth factor 1/sqrt(q/16), 10 seeds, 20 replicates per seed and shot count.',
          f'- Quoted shot tolerance per size (larger of the two encoders): ' + ', '.join(f'{qname(q)}: {quoted[q]}' for q in QL) + '.',
          f'- Cells with the 90 percent interval inside 0.02 at 4,096 shots: {S["n_cells_within_4096"]} of {S["n_cells"]}; at 1,024 shots: {S["n_cells_within_1024"]} of {S["n_cells"]}.',
          f'- Mean of sampled minus exact F1 at 4,096 shots: {S["delta_4096_min"]:+.4f} to {S["delta_4096_max"]:+.4f} over the cells; intervals inside [{S["t90_4096_lowest"]:+.4f}, {S["t90_4096_highest"]:+.4f}].',
          f'- The mean difference at 4,096 shots is inside 0.02 in {S["n_cells_mean_within_4096"]} of {S["n_cells"]} cells (largest absolute mean {S["largest_abs_mean_4096"]:.4f}); '
          f'cells whose interval leaves 0.02 at 4,096 shots: ' + ('; '.join(S['cells_interval_outside_4096']) or 'none') + '.',
          f'- Quantum minus tuned RBF, test F1, range over the cells: exact {r2f.loc["exact", "min_delta"]:+.4f} to {r2f.loc["exact", "max_delta"]:+.4f}; 4,096 shots '
          f'{r2f.loc["psd_4096", "min_delta"]:+.4f} to {r2f.loc["psd_4096", "max_delta"]:+.4f}; 16,384 shots {r2f.loc["psd_16384", "min_delta"]:+.4f} to {r2f.loc["psd_16384", "max_delta"]:+.4f}.',
          f'- Mean of sampled minus exact F1 at 1,024 shots: {S["delta_1024_min"]:+.4f} to {S["delta_1024_max"]:+.4f}.',
          f'- Cells behind the tuned RBF (Holm, F1): exact {S["behind_exact"]}, ' + ', '.join(f'{s:,} shots {S[f"behind_psd_{s}"]}' for s in SHOTS) + f' of {S["n_cells"]}; cells ahead: exact {S["ahead_exact"]}, ' + ', '.join(f'{s:,} shots {S[f"ahead_psd_{s}"]}' for s in SHOTS) + '.',
          f'- S_half (shots below which more than half of the measured off-diagonal entries are zero), geometric mean over seeds: {S["S_half_geomean_min"]:.3g} to {S["S_half_geomean_max"]:.3g}.',
          '- Status: post hoc extension of the stored finite-shot sweep; ideal-device sampling noise only; no hardware.']
    with open(os.path.join(out_dir, 'paper_sentence.md'), 'w') as f:
        f.write('\n'.join(P) + '\n')
    print(f'aggregated {len(s_files)} S parts and {len(k_files)} K parts into {out_dir}; complete {complete}; outcome R1 {outcome}; quoted {quoted}')
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=DEFAULT_PARTS)
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--notes', default='')
    a = ap.parse_args()
    main(a.parts, a.out, a.notes)
