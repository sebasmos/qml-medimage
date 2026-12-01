#!/usr/bin/env python
"""
nz_aggregate.py -- results/2026-11_noise_v3: part files -> aggregate tables, summary.md and README.md.
Applies the readings fixed in RUNBOOK.md (N1 change against the noiseless kernel, N2 relation to the tuned
RBF, N3 size of the kernel change).  Reads aggregates only (test metrics and kernel summaries); no git.

  python nz_aggregate.py [--parts /orcd/pool/005/sebasmos/qnz_noise_v3_work/parts] [--out .]

README.md is generated: every reading sentence is the runbook sentence for the outcome observed.  Text in
run_notes.md (if present in the output folder) is appended to the README under "Run notes".
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
sys.path.insert(0, REPO)
from qml_exact import stats  # noqa: E402

ENCODERS = ['rad-dino', 'medsiglip-448']
ENC_NAME = {'rad-dino': 'RAD-DINO', 'medsiglip-448': 'MedSigLIP'}
QS = [4, 6, 8]
LEVELS = ['half', 'base', 'double']
MARGIN = 0.02
ALPHA = 0.05
METRICS = ['test_f1', 'test_auc']
MNAME = {'test_f1': 'F1', 'test_auc': 'AUC'}
N_EXPECTED = 60
BOOT_ITERS, BOOT_SEED = 10000, 42
REF = 'q|noiseless|exp|raw'
DEFAULT_PARTS = '/orcd/pool/005/sebasmos/qnz_noise_v3_work/parts'


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_row(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(sps.t.ppf(0.95, n - 1) * sd / np.sqrt(n))
    rng = np.random.RandomState(BOOT_SEED)
    boot = d[rng.randint(0, n, size=(BOOT_ITERS, n))].mean(axis=1)
    _, p_two = stats.signflip_p(a, b)
    return {'n_seeds': n, 'a_mean': float(a.mean()), 'b_mean': float(b.mean()), 'delta_mean': mean,
            'delta_sd': sd, 't90_low': mean - half, 't90_high': mean + half,
            'boot90_low': float(np.percentile(boot, 5)), 'boot90_high': float(np.percentile(boot, 95)),
            'wins': int((d > 0).sum()), 'losses': int((d < 0).sum()), 'p_signflip': p_two}


def n1_label(r):
    if r['p_holm'] < ALPHA and r['delta_mean'] <= -MARGIN:
        return 'degraded'
    if r['p_holm'] < ALPHA and r['delta_mean'] >= MARGIN:
        return 'improved'
    if r['t90_low'] >= -MARGIN and r['t90_high'] <= MARGIN:
        return 'unchanged within 0.02'
    return 'not resolved'


def n2_label(r):
    if r['p_holm'] < ALPHA and r['delta_mean'] < 0:
        return 'behind'
    if r['p_holm'] < ALPHA and r['delta_mean'] > 0:
        return 'ahead'
    return 'no detectable difference'


def md_table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def fp(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def cell_name(m, q):
    return f'{ENC_NAME[m]} q {q}'


def main(parts_dir, out_dir):
    m_files = sorted(glob.glob(os.path.join(parts_dir, 'M_*.csv')))
    k_files = sorted(glob.glob(os.path.join(parts_dir, 'K_*.csv')))
    if not m_files:
        sys.exit(f'no parts in {parts_dir}')
    rep = pd.concat([pd.read_csv(f) for f in m_files], ignore_index=True)
    rep['key'] = np.where(rep['arm'] == 'q', rep['arm'] + '|' + rep['level'] + '|' + rep['mode'] + '|' + rep['proj'],
                          rep['arm'])
    rep = rep.sort_values(['model', 'q', 'seed', 'key', 'rep']).reset_index(drop=True)
    rep.to_csv(os.path.join(out_dir, 'all_replicates.csv'), index=False, float_format='%.8g')
    kst = pd.concat([pd.read_csv(f) for f in k_files], ignore_index=True)
    kst['level'] = pd.Categorical(kst['level'], ['noiseless'] + LEVELS, ordered=True)
    kst = kst.sort_values(['model', 'q', 'seed', 'level']).reset_index(drop=True)
    kst['level'] = kst['level'].astype(str)
    kst.to_csv(os.path.join(out_dir, 'kernel_per_seed.csv'), index=False, float_format='%.8g')

    # ---------------- per seed (mean over replicates), per cell
    num = ['test_f1', 'test_auc', 'test_precision', 'test_recall', 'collapse', 'n_sv', 'train_f1', 'min_eig',
           'n_neg_eig', 'conv_warn']
    gkeys = ['model', 'q', 'key', 'arm', 'level', 'mode', 'proj', 'seed']
    g = rep.groupby(gkeys)
    ps = g[num].mean().reset_index()
    ps['n_rep'] = g.size().to_numpy()
    ps['mc_sd_f1'] = g['test_f1'].std(ddof=1).to_numpy()
    ps['mc_sd_auc'] = g['test_auc'].std(ddof=1).to_numpy()
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, float_format='%.8g')
    gc = ps.groupby(['model', 'q', 'key', 'arm', 'level', 'mode', 'proj'])
    cell = gc.agg(n_seeds=('seed', 'count'), f1_mean=('test_f1', 'mean'),
                  f1_sd_seeds=('test_f1', lambda s: s.std(ddof=1)), auc_mean=('test_auc', 'mean'),
                  auc_sd_seeds=('test_auc', lambda s: s.std(ddof=1)), mc_sd_f1_mean=('mc_sd_f1', 'mean'),
                  mc_sd_auc_mean=('mc_sd_auc', 'mean'), collapse_frac=('collapse', 'mean'),
                  n_sv_mean=('n_sv', 'mean'), train_f1_mean=('train_f1', 'mean'), min_eig_mean=('min_eig', 'mean'),
                  n_neg_eig_mean=('n_neg_eig', 'mean'), conv_warn_frac=('conv_warn', 'mean'),
                  n_rep_min=('n_rep', 'min')).reset_index()
    cell.to_csv(os.path.join(out_dir, 'cell_summary.csv'), index=False, float_format='%.8g')

    def seeds_of(model, q, key, metric):
        d = ps[(ps.model == model) & (ps.q == q) & (ps.key == key)]
        return d.set_index('seed')[metric].sort_index()

    cells = [(m, q) for m in ENCODERS for q in QS if len(seeds_of(m, q, REF, 'test_f1')) > 0]
    qkeys = [('noiseless', 'shots', 'psd'), ('noiseless', 'shots', 'raw')]
    qkeys += [(lv, mode, proj) for lv in LEVELS for mode in ['exp', 'shots'] for proj in ['psd', 'raw']]

    # ---------------- contrasts
    con = []
    for metric in METRICS:
        for (m, q) in cells:
            base = {'metric': metric, 'model': m, 'q': q}
            ref, rbf = seeds_of(m, q, REF, metric), seeds_of(m, q, 'rbf_cv', metric)
            idx = ref.index.intersection(rbf.index)
            con.append({**base, 'contrast': 'q_minus_rbfcv', 'level': 'noiseless', 'mode': 'exp', 'proj': 'raw',
                        **paired_row(ref[idx], rbf[idx])})
            for (lv, mode, proj) in qkeys:
                a = seeds_of(m, q, f'q|{lv}|{mode}|{proj}', metric)
                if len(a) == 0:
                    continue
                i1 = a.index.intersection(ref.index)
                con.append({**base, 'contrast': 'q_minus_noiseless', 'level': lv, 'mode': mode, 'proj': proj,
                            **paired_row(a[i1], ref[i1])})
                i2 = a.index.intersection(rbf.index)
                con.append({**base, 'contrast': 'q_minus_rbfcv', 'level': lv, 'mode': mode, 'proj': proj,
                            **paired_row(a[i2], rbf[i2])})
    con = pd.DataFrame(con)
    con['family'] = con['contrast'] + '|' + con['metric'] + '|' + con['level'] + '|' + con['mode'] + '|' + con['proj']
    con['p_holm'] = np.nan
    con['family_size'] = 0
    for fam, ix in con.groupby('family').groups.items():
        con.loc[ix, 'p_holm'] = holm(con.loc[ix, 'p_signflip'].to_numpy())
        con.loc[ix, 'family_size'] = len(ix)
    con['reading'] = [n1_label(r) if r['contrast'] == 'q_minus_noiseless' else n2_label(r)
                      for _, r in con.iterrows()]
    con.to_csv(os.path.join(out_dir, 'contrasts.csv'), index=False, float_format='%.8g')

    # ---------------- N1 and N2 count tables
    def counts(contrast, labels):
        rows = []
        d = con[con.contrast == contrast]
        for (metric, lv, mode, proj), gg in d.groupby(['metric', 'level', 'mode', 'proj'], sort=False):
            r = {'metric': metric, 'level': lv, 'mode': mode, 'proj': proj, 'n_cells': len(gg),
                 'delta_mean_over_cells': float(gg.delta_mean.mean()), 'delta_min_cell': float(gg.delta_mean.min()),
                 'delta_max_cell': float(gg.delta_mean.max()), 'p_holm_min': float(gg.p_holm.min())}
            for lab in labels:
                r['n_' + lab.replace(' ', '_').replace('.', '')] = int((gg.reading == lab).sum())
                r['cells_' + lab.replace(' ', '_').replace('.', '')] = '; '.join(
                    cell_name(a, b) for a, b in zip(gg[gg.reading == lab].model, gg[gg.reading == lab].q))
            rows.append(r)
        return pd.DataFrame(rows)
    n1 = counts('q_minus_noiseless', ['degraded', 'improved', 'unchanged within 0.02', 'not resolved'])
    n2 = counts('q_minus_rbfcv', ['behind', 'ahead', 'no detectable difference'])
    n1.to_csv(os.path.join(out_dir, 'reading_N1_noise_effect.csv'), index=False, float_format='%.8g')
    n2.to_csv(os.path.join(out_dir, 'reading_N2_parity.csv'), index=False, float_format='%.8g')

    # ---------------- N3 kernel change (descriptive)
    kcols = ['train_offdiag_mean', 'train_diag_mean', 'train_offdiag_mean_abs_diff', 'train_offdiag_max_abs_diff',
             'train_offdiag_mean_signed_diff', 'test_mean_abs_diff', 'gate_only_train_offdiag_mean_abs_diff',
             'gate_only_train_diag_mean', 'affine_slope', 'affine_intercept', 'affine_r2',
             'shots_mean_abs_err_offdiag', 'min_eig_exp', 'eff_rank_exp', 'sim_sec_per_1000_pairs']
    kcols = [c for c in kcols if c in kst.columns]
    n3a = kst.groupby(['model', 'q', 'level'], sort=False)[kcols].mean().reset_index()
    n3a.insert(3, 'n_seeds', kst.groupby(['model', 'q', 'level'], sort=False).size().to_numpy())
    n3b = kst.groupby(['q', 'level'], sort=False)[kcols].mean().reset_index()
    n3b.insert(0, 'model', 'both')
    n3b.insert(3, 'n_seeds', kst.groupby(['q', 'level'], sort=False).size().to_numpy())
    n3 = pd.concat([n3a, n3b], ignore_index=True)
    n3.to_csv(os.path.join(out_dir, 'reading_N3_kernel_change.csv'), index=False, float_format='%.8g')

    # ---------------- reproduction gate against the pilot
    gate = []
    v2 = os.path.join(RES, '2026-11_noise_v2')
    pq = pd.read_csv(os.path.join(v2, 'noise_qsvm_all.csv'))
    pk = pd.read_csv(os.path.join(v2, 'noise_kernels_stats.csv'))
    mine = ps[(ps.model == 'medsiglip-448')]
    for name, pilot in [('gate_qsvm_bal_exact', 'qsvm_bal_exact'), ('gate_svm_rbf_bal', 'svm_rbf_bal'),
                        ('gate_svm_linear_bal', 'svm_linear_bal'), (REF, 'qsvm_bal_exact')]:
        for mine_col, pil_col in [('test_f1', 'test_f1'), ('test_auc', 'auc_decision')]:
            a = mine[mine.key == name].set_index(['q', 'seed'])[mine_col]
            b = pq[pq.method == pilot].set_index(['q', 'seed'])[pil_col]
            ix = a.index.intersection(b.index)
            if len(ix):
                d = (a[ix] - b[ix]).abs()
                gate.append({'quantity': f'{name} {mine_col} vs pilot {pilot}', 'n_rows': len(ix),
                             'max_abs_diff': float(d.max()), 'n_rows_differing': int((d > 1e-12).sum()),
                             'mean_here': float(a[ix].mean()), 'mean_pilot': float(b[ix].mean())})
    pkd = pk[(pk.row == 'diff') & (pk.kernel == 'noisy') & (pk.ref == 'exact')].set_index(['q', 'seed'])
    kb = kst[(kst.model == 'medsiglip-448') & (kst.level == 'base')].set_index(['q', 'seed'])
    for mine_col, pil_col in [('train_offdiag_mean_signed_diff', 'train_mean_signed'),
                              ('train_offdiag_mean_abs_diff', 'train_offdiag_mean_abs'),
                              ('test_mean_signed_diff', 'test_mean_signed')]:
        if mine_col in kb.columns and pil_col in pkd.columns:
            ix = kb.index.intersection(pkd.index)
            if len(ix):
                d = (kb.loc[ix, mine_col] - pkd.loc[ix, pil_col]).abs()
                gate.append({'quantity': f'base level {mine_col} (exact expectation) vs pilot {pil_col} (4096 shots)',
                             'n_rows': len(ix), 'max_abs_diff': float(d.max()),
                             'n_rows_differing': int((d > 1e-12).sum()),
                             'mean_here': float(kb.loc[ix, mine_col].mean()),
                             'mean_pilot': float(pkd.loc[ix, pil_col].mean())})
    gate = pd.DataFrame(gate)
    gate.to_csv(os.path.join(out_dir, 'repro_check.csv'), index=False, float_format='%.8g')

    # ---------------- summary.md
    n_tasks = len(m_files)
    L = ['# 2026-11_noise_v3: summary (generated by nz_aggregate.py)', '',
         f'Part files read: {n_tasks} of {N_EXPECTED} expected (metrics), {len(k_files)} of {N_EXPECTED} (kernel '
         f'summaries). Replicate rows: {len(rep)}. Seeds per cell: '
         f'{int(cell[cell.key == REF].n_seeds.min())} to {int(cell[cell.key == REF].n_seeds.max())}.', '']

    def cm(m, q, key, col):
        d = cell[(cell.model == m) & (cell.q == q) & (cell.key == key)]
        return float(d[col].iloc[0]) if len(d) else float('nan')

    for metric, col in [('F1', 'f1_mean'), ('AUC', 'auc_mean')]:
        L += [f'## Mean test {metric} over seeds', '']
        cols = ['cell', 'tuned RBF', 'RBF C=1', 'linear C=1', 'noiseless exact', 'noiseless 4096 shots']
        cols += [f'{lv} exp' for lv in LEVELS] + [f'{lv} 4096 shots' for lv in LEVELS]
        rows = []
        for (m, q) in cells:
            r = [cell_name(m, q)] + [f'{cm(m, q, k, col):.4f}' for k in ['rbf_cv', 'rbf_bal', 'linear_bal', REF,
                                                                         'q|noiseless|shots|psd']]
            r += [f'{cm(m, q, f"q|{lv}|exp|psd", col):.4f}' for lv in LEVELS]
            r += [f'{cm(m, q, f"q|{lv}|shots|psd", col):.4f}' for lv in LEVELS]
            rows.append(r)
        L += [md_table(cols, rows), '', 'Quantum arms: psd projection; shot arms are the mean of 20 replicates per seed.', '']

    def con_table(contrast, metric, mode, proj, levels):
        rows = []
        for lv in levels:
            d = con[(con.contrast == contrast) & (con.metric == metric) & (con.level == lv) & (con['mode'] == mode)
                    & (con.proj == proj)]
            for _, r in d.iterrows():
                rows.append([cell_name(r.model, r.q), lv, f'{r.delta_mean:+.4f}', f'[{r.t90_low:+.4f}, {r.t90_high:+.4f}]',
                             f'[{r.boot90_low:+.4f}, {r.boot90_high:+.4f}]', f'{r.wins}/{r.losses}', fp(r.p_signflip),
                             fp(r.p_holm), r.reading])
        return md_table(['cell', 'level', 'mean diff', 't 90% interval', 'bootstrap 90%', 'seeds up/down', 'p', 'Holm p',
                         'reading'], rows)

    for metric in METRICS:
        L += [f'## N1, change against the noiseless exact kernel, test {MNAME[metric]}: device arm (4,096 shots, psd)', '',
              con_table('q_minus_noiseless', metric, 'shots', 'psd', ['noiseless'] + LEVELS), '',
              f'## N1, test {MNAME[metric]}: exact expectation (psd)', '',
              con_table('q_minus_noiseless', metric, 'exp', 'psd', LEVELS), '']
    for metric in METRICS:
        L += [f'## N2, quantum minus tuned RBF, test {MNAME[metric]}: noiseless exact kernel', '',
              con_table('q_minus_rbfcv', metric, 'exp', 'raw', ['noiseless']), '',
              f'## N2, test {MNAME[metric]}: device arm (4,096 shots, psd)', '',
              con_table('q_minus_rbfcv', metric, 'shots', 'psd', ['noiseless'] + LEVELS), '',
              f'## N2, test {MNAME[metric]}: exact expectation (psd)', '',
              con_table('q_minus_rbfcv', metric, 'exp', 'psd', LEVELS), '']
    L += ['## Counts per level (all arms)', '', 'N1 (`reading_N1_noise_effect.csv`):', '']
    L += [md_table(['metric', 'level', 'mode', 'proj', 'degraded', 'improved', 'unchanged within 0.02', 'not resolved',
                    'mean diff over cells'],
                   [[MNAME[r.metric], r.level, r['mode'], r.proj, r.n_degraded, r.n_improved, r.n_unchanged_within_002,
                     r.n_not_resolved, f'{r.delta_mean_over_cells:+.4f}'] for _, r in n1.iterrows()]), '']
    L += ['N2 (`reading_N2_parity.csv`):', '']
    L += [md_table(['metric', 'level', 'mode', 'proj', 'behind', 'ahead', 'no detectable difference',
                    'mean diff over cells'],
                   [[MNAME[r.metric], r.level, r['mode'], r.proj, r.n_behind, r.n_ahead, r.n_no_detectable_difference,
                     f'{r.delta_mean_over_cells:+.4f}'] for _, r in n2.iterrows()]), '']
    L += ['## N3, size of the kernel change (means over seeds and both encoders)', '']
    d3 = n3[(n3.model == 'both') & (n3.level != 'noiseless')]
    L += [md_table(['q', 'level', 'mean abs change, off-diagonal', 'gate noise only', 'noisy diagonal',
                    'sampling error at 4096 shots', 'slope', 'intercept', 'R2', 'smallest eigenvalue'],
                   [[int(r.q), r.level, f'{r.train_offdiag_mean_abs_diff:.4f}', f'{r.gate_only_train_offdiag_mean_abs_diff:.4f}',
                     f'{r.train_diag_mean:.4f}', f'{r.shots_mean_abs_err_offdiag:.4f}', f'{r.affine_slope:.4f}',
                     f'{r.affine_intercept:+.5f}', f'{r.affine_r2:.5f}', f'{r.min_eig_exp:.2e}'] for _, r in d3.iterrows()]), '']
    d0 = n3[(n3.model == 'both') & (n3.level == 'noiseless')]
    L += ['Noiseless off-diagonal mean per q: ' + ', '.join(f'q {int(r.q)}: {r.train_offdiag_mean:.4f}' for _, r in d0.iterrows())
          + '; sampling error of the noiseless kernel at 4,096 shots: '
          + ', '.join(f'q {int(r.q)}: {r.shots_mean_abs_err_offdiag:.4f}' for _, r in d0.iterrows()) + '.', '']
    L += ['## Raw (unprojected) arms, sensitivity', '']
    rr = []
    for lv in ['noiseless'] + LEVELS:
        for mode in (['shots'] if lv == 'noiseless' else ['exp', 'shots']):
            a = cell[cell.key == f'q|{lv}|{mode}|psd'].set_index(['model', 'q'])
            b = cell[cell.key == f'q|{lv}|{mode}|raw'].set_index(['model', 'q'])
            if len(a) and len(b):
                rr.append([lv, mode, f'{(b.f1_mean - a.f1_mean).abs().max():.4f}', f'{(b.auc_mean - a.auc_mean).abs().max():.4f}',
                           f'{b.conv_warn_frac.max():.3f}', f'{b.n_neg_eig_mean.mean():.1f}', f'{b.min_eig_mean.min():.2e}'])
    L += [md_table(['level', 'mode', 'max abs F1 difference raw vs psd (cell means)', 'max abs AUC difference',
                    'largest share of capped fits', 'mean number of negative eigenvalues', 'smallest eigenvalue (cell mean)'], rr), '']
    L += ['## Reproduction gate against the pilot (results/2026-11_noise_v2; MedSigLIP, q 4 and 6, seeds 0 to 2)', '',
          md_table(['quantity', 'rows', 'max abs difference', 'rows differing', 'mean here', 'mean pilot'],
                   [[r.quantity, r.n_rows, f'{r.max_abs_diff:.3g}', r.n_rows_differing, f'{r.mean_here:.5f}', f'{r.mean_pilot:.5f}']
                    for _, r in gate.iterrows()]), '']
    open(os.path.join(out_dir, 'summary.md'), 'w').write('\n'.join(L) + '\n')

    # ---------------- README.md (runbook sentences for the outcomes observed)
    def n1row(metric, lv, mode, proj='psd'):
        return n1[(n1.metric == metric) & (n1.level == lv) & (n1['mode'] == mode) & (n1.proj == proj)].iloc[0]

    def n2row(metric, lv, mode, proj):
        return n2[(n2.metric == metric) & (n2.level == lv) & (n2['mode'] == mode) & (n2.proj == proj)].iloc[0]

    complete = (n_tasks == N_EXPECTED and int(cell[cell.key == REF].n_seeds.min()) == 10 and len(cells) == 6)
    b = n1row('test_f1', 'base', 'shots')
    d = n1row('test_f1', 'double', 'shots')
    h = n1row('test_f1', 'half', 'shots')
    nc = int(b.n_cells)
    if b.n_degraded > 0:
        s1 = (f'Noise at the base level costs F1 in {b.n_degraded} of {nc} cells ({b.cells_degraded}): a loss of the '
              f'quantum arm under noise.')
        verdict = 'loss'
    elif b.n_unchanged_within_002 == nc:
        s1 = (f'At the base noise level and 4,096 shots the test F1 stays within 0.02 of the noiseless kernel in all '
              f'{nc} cells (two encoders, q 4, 6 and 8, 10 seeds). The noise statement is tested.')
        verdict = 'tie'
    else:
        s1 = (f'The wider run confirms the pilot: no detectable change of F1 under noise; equivalence within 0.02 is '
              f'shown in {b.n_unchanged_within_002} of {nc} cells'
              + (f' ({b.cells_unchanged_within_002})' if b.n_unchanged_within_002 else '')
              + f' and not resolved in the others at 10 seeds'
              + (f' ({b.cells_not_resolved})' if b.n_not_resolved else '') + '.')
        verdict = 'tie'
    if b.n_improved > 0:
        s1 += (f' Improved under noise: {b.n_improved} of {nc} cells ({b.cells_improved}); reported with the same '
               f'weight, not an advantage claim.')

    def lvl_sentence(r, name):
        return (f'{name} level: degraded {r.n_degraded}, improved {r.n_improved}, unchanged within 0.02 '
                f'{r.n_unchanged_within_002}, not resolved {r.n_not_resolved} of {int(r.n_cells)} cells '
                f'(mean change over cells {r.delta_mean_over_cells:+.4f} F1).')
    r0 = n2row('test_f1', 'noiseless', 'exp', 'raw')
    r1 = n2row('test_f1', 'base', 'shots', 'psd')
    r2 = n2row('test_f1', 'double', 'shots', 'psd')
    if r1.n_behind > r0.n_behind:
        s2 = (f'Noise at the base level costs parity with the tuned RBF in {r1.n_behind} of {int(r1.n_cells)} cells '
              f'({r1.cells_behind}); without noise {r0.n_behind} cells are behind'
              + (f' ({r0.cells_behind})' if r0.n_behind else '') + '.')
    else:
        s2 = (f'The relation to the tuned RBF is the same with and without noise at the base level: cells behind '
              f'{r0.n_behind} of {int(r0.n_cells)} with the noiseless exact kernel'
              + (f' ({r0.cells_behind})' if r0.n_behind else '')
              + f', {r1.n_behind} of {int(r1.n_cells)} in the device arm at the base level'
              + (f' ({r1.cells_behind})' if r1.n_behind else '') + '.')
    s2 += (f' Cells ahead of the tuned RBF: {r0.n_ahead} without noise, {r1.n_ahead} at the base level, {r2.n_ahead} at '
           f'the double level'
           + (f' ({"; ".join(x for x in [r0.cells_ahead, r1.cells_ahead, r2.cells_ahead] if x)})'
              if (r0.n_ahead + r1.n_ahead + r2.n_ahead) else '')
           + '. No advantage claim follows from any outcome.')
    gain = 'no gain' if (r0.n_ahead + r1.n_ahead + r2.n_ahead) == 0 else 'see the cells ahead below'
    R = ['# Noise-model coverage of the fidelity kernel: two encoders, q 4, 6 and 8, seeds 0 to 9, three noise levels, results',
         '',
         'Design, noise levels, shot model, statistics and the readings N1 to N3 were fixed in `RUNBOOK.md` and pushed '
         'before any job of this folder (amendments are infrastructure only). This file is written by `nz_aggregate.py` '
         'from the aggregate tables; every reading sentence below is the runbook sentence for the outcome observed. '
         'Full tables: `summary.md`.', '']
    if not complete:
        R += [f'**INCOMPLETE: {n_tasks} of {N_EXPECTED} tasks present; the sentences below are provisional.**', '']
    R += ['## Outcome against the fixed rule', '',
          f'- Quantum kernel against the tuned RBF under noise: {gain}; under simulated noise the quantum SVM against its own '
          f'noiseless kernel: {verdict if verdict == "loss" else "a tie (no detectable change)"}.',
          f'- N1: {s1}',
          f'- N1, other levels (device arm, F1): {lvl_sentence(h, "half")} {lvl_sentence(d, "double")}',
          f'- N1, exact expectation at the base level (gate and readout noise without sampling): '
          f'{lvl_sentence(n1row("test_f1", "base", "exp"), "base")}',
          f'- N1 by AUC (device arm): {lvl_sentence(n1row("test_auc", "base", "shots"), "base").replace(" F1)", " AUC)")} '
          f'{lvl_sentence(n1row("test_auc", "double", "shots"), "double").replace(" F1)", " AUC)")}',
          f'- N2: {s2}',
          f'- N2 by AUC: cells behind {n2row("test_auc", "noiseless", "exp", "raw").n_behind} without noise, '
          f'{n2row("test_auc", "base", "shots", "psd").n_behind} at the base level, '
          f'{n2row("test_auc", "double", "shots", "psd").n_behind} at the double level; cells ahead '
          f'{n2row("test_auc", "noiseless", "exp", "raw").n_ahead}, {n2row("test_auc", "base", "shots", "psd").n_ahead}, '
          f'{n2row("test_auc", "double", "shots", "psd").n_ahead}.']
    k3 = []
    for q in QS:
        x = d3[(d3.q == q) & (d3.level == 'base')]
        y = d3[(d3.q == q) & (d3.level == 'double')]
        if len(x) and len(y):
            k3.append(f'q {q}: {float(x.train_offdiag_mean_abs_diff.iloc[0]):.3f} at the base level (slope '
                      f'{float(x.affine_slope.iloc[0]):.3f}, R2 {float(x.affine_r2.iloc[0]):.4f}), '
                      f'{float(y.train_offdiag_mean_abs_diff.iloc[0]):.3f} at the double level (slope '
                      f'{float(y.affine_slope.iloc[0]):.3f}, R2 {float(y.affine_r2.iloc[0]):.4f})')
    R += [f'- N3 (descriptive): mean absolute change of the off-diagonal training entries against the noiseless kernel, '
          f'exact expectation, with the least-squares fit noisy = slope x noiseless + intercept: ' + '; '.join(k3) + '.',
          '']
    R += ['## Mean differences behind the readings (test F1, device arm: 4,096 shots, psd)', '',
          'Change against the noiseless exact kernel:', '',
          con_table('q_minus_noiseless', 'test_f1', 'shots', 'psd', LEVELS), '',
          'Quantum minus tuned RBF, noiseless exact kernel and device arm:', '',
          con_table('q_minus_rbfcv', 'test_f1', 'exp', 'raw', ['noiseless']), '',
          con_table('q_minus_rbfcv', 'test_f1', 'shots', 'psd', LEVELS), '']
    R += ['## Reproduction gate against the pilot', '',
          md_table(['quantity', 'rows', 'max abs difference', 'rows differing'],
                   [[r.quantity, r.n_rows, f'{r.max_abs_diff:.3g}', r.n_rows_differing] for _, r in gate.iterrows()]), '']
    R += ['## What this does and does not show', '',
          '- Simulated noise (uniform depolarising gate noise, symmetric readout error, Qiskit Aer density matrix), no '
          'hardware run, no error mitigation; cx on a line taken as native.',
          '- 400 training rows per seed and q at most 8: nothing here extends to the larger training sets or the larger q '
          'of the band tables.',
          '- "Unchanged within 0.02" is an interval statement at 10 seeds; "not resolved" means neither a change of 0.02 '
          'nor equivalence within 0.02 was shown.',
          '- The smallest attainable Holm-adjusted p with 10 seeds and 6 cells is 0.0117.',
          '- C = 1 for the quantum SVM (not retuned under noise), tuned RBF on the same 400 rows; seeds 0 to 9 are the '
          'seeds of the reported tables, and MedSigLIP q 4 and 6, seeds 0 to 2 are the cells of the pilot.', '']
    R += ['## Files', '',
          '`RUNBOOK.md` (design and fixed readings), `summary.md` (all tables), `contrasts.csv` (every paired contrast with '
          'intervals, raw and Holm p, reading), `reading_N1_noise_effect.csv`, `reading_N2_parity.csv`, '
          '`reading_N3_kernel_change.csv`, `cell_summary.csv`, `per_seed.csv`, `all_replicates.csv` (test metrics per '
          'replicate), `kernel_per_seed.csv` (kernel summaries), `repro_check.csv`, `smoke_validation.md` (shot model '
          'checks and timing before production), `nz_run.py`, `nz_aggregate.py`, `nz_job.sbatch`, `nz_submit.sh`, '
          '`REPRODUCE.md`, `checksums.md5`. Per-pair probabilities and part files stay on the cluster disk outside git.', '']
    notes = os.path.join(out_dir, 'run_notes.md')
    if os.path.exists(notes):
        R += ['## Run notes', '', open(notes).read().strip(), '']
    open(os.path.join(out_dir, 'README.md'), 'w').write('\n'.join(R) + '\n')
    print('\n'.join(R[:20]))
    print(f'wrote tables, summary.md and README.md in {out_dir}; complete={complete}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=DEFAULT_PARTS)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    main(a.parts, a.out)
