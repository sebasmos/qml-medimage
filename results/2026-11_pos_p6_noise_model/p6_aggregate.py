#!/usr/bin/env python
"""
p6_aggregate.py -- results/2026-11_pos_p6_noise_model: aggregate tables and the reading against the fixed rule
of RUNBOOK.md.  Reads WORK/parts/M_*.csv and K_*.csv (aggregates per split), writes into this folder:

  all_rows.csv            every arm, level, mode and shot draw of every task (test metrics, chosen grid values)
  per_seed.csv            mean over the shot draws per data set, q, seed, arm, level, mode
  cell_summary.csv        mean and sd over seeds per cell
  contrasts.csv           every paired contrast: mean, Student t 90% interval, p, Holm p, reading
  rule.csv                the three fixed readings per noise level
  edge_shares.csv         share of tuned values on a grid edge, per arm and tuned quantity
  kernel_summary.csv      kernel and observable summaries, mean over seeds
  single_draw.csv         spread of one shot draw around the mean over draws
  README.md               outcome sentences (generated) followed by the hand-written notes file if present

usage: python p6_aggregate.py [--out DIR] [--allow-partial]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p6_run as R  # noqa: E402

MARGIN_GAIN = 0.01
MARGIN_TIE = 0.02
CELLS_NEEDED = 8
METRIC = 'test_auc'
NICE = {'mnist_3v5': 'MNIST 3 vs 5', 'mnist_4v9': 'MNIST 4 vs 9', 'mimic_rad-dino': 'MIMIC-CXR insurance, RAD-DINO',
        'mimic_medsiglip-448': 'MIMIC-CXR insurance, MedSigLIP'}
LV = {'noiseless': 'no gate or readout error', 'snap': 'calibration table', 'snap3': 'three times the calibration table'}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def contrast_rows(ps, name, family, a, b, metric=METRIC):
    """a, b: lists of (sign, arm, level, mode).  One row per cell, Holm over the cells."""
    rows = []
    for (ds, q), g in ps.groupby(['dataset', 'q'], sort=False, observed=True):
        def val(spec):
            tot = None
            for sign, arm, lv, mode in spec:
                s = g[(g.arm == arm) & (g.level == lv) & (g['mode'] == mode)].set_index('seed')[metric]
                tot = sign * s if tot is None else tot + sign * s
            return tot
        dlt = (val(a) - val(b)).dropna().sort_index()
        n = len(dlt)
        m = float(dlt.mean())
        sd = float(dlt.std(ddof=1)) if n > 1 else np.nan
        se = sd / np.sqrt(n) if n > 1 else np.nan
        if n > 1 and sd > 0:
            tcrit = stats.t.ppf(0.95, n - 1)
            lo, hi = m - tcrit * se, m + tcrit * se
            p = float(2 * stats.t.sf(abs(m / se), n - 1))
        else:
            lo = hi = m
            p = 1.0 if m == 0 else 0.0
        rows.append({'family': family, 'contrast': name, 'metric': metric, 'dataset': ds, 'q': q, 'n_seeds': n,
                     'mean_diff': m, 'sd_diff': sd, 't90_low': lo, 't90_high': hi, 'p_two_sided': p,
                     'seeds_up': int((dlt > 0).sum()), 'seeds_down': int((dlt < 0).sum())})
    adj = holm([r['p_two_sided'] for r in rows])
    for r, pa in zip(rows, adj):
        r['p_holm'] = float(pa)
        if r['mean_diff'] >= MARGIN_GAIN and pa < 0.05:
            r['reading'] = 'ahead'
        elif r['mean_diff'] <= -MARGIN_GAIN and pa < 0.05:
            r['reading'] = 'behind'
        elif r['t90_low'] > -MARGIN_TIE and r['t90_high'] < MARGIN_TIE:
            r['reading'] = 'tie within 0.02'
        else:
            r['reading'] = 'not resolved'
    return rows


def overall(rows):
    n = len(rows)
    c = {k: sum(r['reading'] == k for r in rows) for k in ('ahead', 'behind', 'tie within 0.02', 'not resolved')}
    need = int(np.ceil(CELLS_NEEDED * n / 12.0))
    if c['ahead'] >= need:
        out = 'gain'
    elif c['behind'] >= need:
        out = 'loss'
    elif c['tie within 0.02'] >= need:
        out = 'tie'
    else:
        out = 'mixed'
    return out, c, float(np.mean([r['mean_diff'] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'sensitivity_widegrid') if R.WIDE else HERE)
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()
    parts = os.path.join(R.WORK, R.PARTS)
    mf = sorted(glob.glob(os.path.join(parts, 'M_*.csv')))
    kf = sorted(glob.glob(os.path.join(parts, 'K_*.csv')))
    n_exp = len(R.DATASETS) * len(R.QS) * len(R.SEEDS)
    print(f'{len(mf)} of {n_exp} task files', flush=True)
    if len(mf) != n_exp and not a.allow_partial:
        sys.exit('incomplete; use --allow-partial for a check run into a scratch folder')
    os.makedirs(a.out, exist_ok=True)
    M = pd.concat([pd.read_csv(f) for f in mf], ignore_index=True)
    K = pd.concat([pd.read_csv(f) for f in kf], ignore_index=True)
    M['dataset'] = pd.Categorical(M['dataset'], R.DATASETS, ordered=True)
    M = M.sort_values(['dataset', 'q', 'seed', 'arm', 'level', 'mode', 'rep']).reset_index(drop=True)
    M.drop(columns=['total_sec']).to_csv(os.path.join(a.out, 'all_rows.csv'), index=False)
    key = ['dataset', 'q', 'seed', 'arm', 'level', 'mode']
    ps = M.groupby(key, observed=True).agg(test_auc=('test_auc', 'mean'), test_f1=('test_f1', 'mean'),
                                           test_bacc=('test_bacc', 'mean'), cv_auc=('cv_auc', 'mean'),
                                           auc_sd_over_draws=('test_auc', lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
                                           n_draws=('rep', 'count'), n_test=('n_test', 'first'),
                                           n_circuits=('n_circuits', 'first')).reset_index()
    ps.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)
    cs = ps.groupby(['dataset', 'q', 'arm', 'level', 'mode'], observed=True).agg(
        n_seeds=('seed', 'count'), auc_mean=('test_auc', 'mean'), auc_sd=('test_auc', lambda x: x.std(ddof=1)),
        f1_mean=('test_f1', 'mean'), bacc_mean=('test_bacc', 'mean'), cv_auc_mean=('cv_auc', 'mean'),
        n_test=('n_test', 'first'), n_circuits=('n_circuits', 'first')).reset_index()
    cs.to_csv(os.path.join(a.out, 'cell_summary.csv'), index=False)

    # ---- single shot draw around the mean over draws
    sh = M[M['mode'] == 'shots'].merge(ps[key + ['test_auc']].rename(columns={'test_auc': 'mean_auc'}), on=key)
    sh['dev'] = (sh['test_auc'] - sh['mean_auc']).abs()
    sd = sh.groupby(['arm', 'level'], observed=True).agg(mean_abs_dev=('dev', 'mean'), max_abs_dev=('dev', 'max'),
                                                         n=('dev', 'count')).reset_index()
    sd.to_csv(os.path.join(a.out, 'single_draw.csv'), index=False)

    # ---- contrasts
    NE = ('noiseless', 'exact')
    C = []
    rule = []
    for lv in ('snap', 'snap3', 'noiseless'):
        fa = contrast_rows(ps, 'robustness: (local p2 under noise minus its noiseless exact value) minus (fidelity, same)',
                           f'Ha_{lv}', [(1, 'p2', lv, 'shots'), (-1, 'p2', *NE)], [(1, 'fid', lv, 'shots'), (-1, 'fid', *NE)])
        fb = contrast_rows(ps, 'local p2 minus fidelity, both under noise and shots', f'Hb_{lv}',
                           [(1, 'p2', lv, 'shots')], [(1, 'fid', lv, 'shots')])
        fc = contrast_rows(ps, 'local p2 under noise and shots minus tuned RBF SVM', f'Hc_{lv}',
                           [(1, 'p2', lv, 'shots')], [(1, 'rbf', 'classical', 'features')])
        C += fa + fb + fc
        for nm, fam in (('Ha', fa), ('Hb', fb), ('Hc', fc)):
            out, c, mm = overall(fam)
            rule.append({'reading': nm, 'level': lv, 'outcome': out, 'cells': len(fam), 'ahead': c['ahead'],
                         'behind': c['behind'], 'tie_within_0.02': c['tie within 0.02'],
                         'not_resolved': c['not resolved'], 'mean_diff_over_cells': mm,
                         'min_cell_mean': min(r['mean_diff'] for r in fam), 'max_cell_mean': max(r['mean_diff'] for r in fam)})
        C += contrast_rows(ps, 'local p1 minus fidelity, both under noise and shots', f'p1_vs_fid_{lv}',
                           [(1, 'p1', lv, 'shots')], [(1, 'fid', lv, 'shots')])
        C += contrast_rows(ps, 'local p2 minus local p1, both under noise and shots (contrast added after the result, descriptive)',
                           f'p2_vs_p1_{lv}', [(1, 'p2', lv, 'shots')], [(1, 'p1', lv, 'shots')])
        for arm in ('fid', 'p1', 'p2'):
            C += contrast_rows(ps, f'{arm} under noise and shots minus its noiseless exact value', f'cost_{arm}_{lv}',
                               [(1, arm, lv, 'shots')], [(1, arm, *NE)])
            if arm != 'p2':
                C += contrast_rows(ps, f'{arm} under noise and shots minus tuned RBF SVM', f'{arm}_vs_rbf_{lv}',
                                   [(1, arm, lv, 'shots')], [(1, 'rbf', 'classical', 'features')])
            if lv != 'noiseless':
                C += contrast_rows(ps, f'{arm} exact expectation under noise minus its noiseless exact value',
                                   f'cost_exact_{arm}_{lv}', [(1, arm, lv, 'exact')], [(1, arm, *NE)])
    for nm, x, y in [('p2 minus fidelity', ('p2', *NE), ('fid', *NE)), ('p2 minus p1', ('p2', *NE), ('p1', *NE)),
                     ('p2 minus tuned RBF SVM', ('p2', *NE), ('rbf', 'classical', 'features')),
                     ('p1 minus tuned RBF SVM', ('p1', *NE), ('rbf', 'classical', 'features')),
                     ('fidelity minus tuned RBF SVM', ('fid', *NE), ('rbf', 'classical', 'features')),
                     ('tuned RBF SVM minus tuned linear SVM', ('rbf', 'classical', 'features'), ('linear', 'classical', 'features')),
                     ('fidelity minus fidelity of the product circuit', ('fid', *NE), ('fid_prod', *NE)),
                     ('p1 minus p1 of the product circuit', ('p1', *NE), ('p1_prod', *NE))]:
        C += contrast_rows(ps, 'noiseless exact: ' + nm, 'exact_' + nm.replace(' ', '_'), [(1, *x)], [(1, *y)])
    C = pd.DataFrame(C)
    C.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)
    rule = pd.DataFrame(rule)
    rule.to_csv(os.path.join(a.out, 'rule.csv'), index=False)

    # ---- grid edges
    E = []
    for arm, g in M.groupby('arm', observed=True):
        for col, grid in (('C', R.C_GRID), ('beta', R.BETAS),
                          ('gmult', R.RBF_GMULT if arm == 'rbf' else R.GMULT)):
            v = g[col].dropna()
            if len(v) == 0:
                continue
            E.append({'arm': arm, 'tuned': col, 'grid_low': grid[0], 'grid_high': grid[-1], 'n_fits': len(v),
                      'share_low_edge': float(np.isclose(v, grid[0]).mean()),
                      'share_high_edge': float(np.isclose(v, grid[-1]).mean())})
    E = pd.DataFrame(E)
    E['share_any_edge'] = E.share_low_edge + E.share_high_edge
    E.to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)

    # ---- kernel summaries
    num = [c for c in K.columns if c not in ('dataset', 'q', 'seed', 'beta', 'level', 'n_train', 'n_test', 'train_pos', 'test_pos', 'shots')]
    KS = K.groupby(['dataset', 'q', 'beta', 'level'], sort=False)[num].mean().reset_index()
    KS.to_csv(os.path.join(a.out, 'kernel_summary.csv'), index=False)

    # ---- README
    def rr(nm, lv):
        return rule[(rule.reading == nm) & (rule.level == lv)].iloc[0]

    def sentence(nm, lv):
        r = rr(nm, lv)
        return (f"{r.outcome.upper()} ({int(r.ahead)} of {int(r.cells)} cells ahead, {int(r.behind)} behind, "
                f"{int(r['tie_within_0.02'])} tie within 0.02, {int(r.not_resolved)} not resolved; mean difference over cells "
                f"{r.mean_diff_over_cells:+.4f} AUC, cell means from {r.min_cell_mean:+.4f} to {r.max_cell_mean:+.4f})")

    def cell_table(lv):
        t = ['| data set | q | tuned RBF | tuned linear | fidelity, exact | p2, exact | fidelity, noise and shots | p1, noise and shots | p2, noise and shots | p2 minus fidelity [90% interval], Holm p, reading |',
             '|---|---|---|---|---|---|---|---|---|---|']
        for ds in R.DATASETS:
            for q in R.QS:
                def m(arm, level, mode):
                    x = cs[(cs.dataset == ds) & (cs.q == q) & (cs.arm == arm) & (cs.level == level) & (cs['mode'] == mode)]
                    return f'{x.auc_mean.iloc[0]:.4f}' if len(x) else 'n.a.'
                c = C[(C.family == f'Hb_{lv}') & (C.dataset == ds) & (C.q == q)].iloc[0]
                t.append(f"| {NICE[ds]} | {q} | {m('rbf', 'classical', 'features')} | {m('linear', 'classical', 'features')} | "
                         f"{m('fid', 'noiseless', 'exact')} | {m('p2', 'noiseless', 'exact')} | {m('fid', lv, 'shots')} | "
                         f"{m('p1', lv, 'shots')} | {m('p2', lv, 'shots')} | {c.mean_diff:+.4f} [{c.t90_low:+.4f}, {c.t90_high:+.4f}], "
                         f"{c.p_holm:.3f}, {c.reading} |")
        return t

    def fam_counts(fam):
        g = C[C.family == fam]
        return (f"{int((g.reading == 'ahead').sum())} ahead, {int((g.reading == 'behind').sum())} behind, "
                f"{int((g.reading == 'tie within 0.02').sum())} tie within 0.02, {int((g.reading == 'not resolved').sum())} not resolved "
                f"of {len(g)} cells (mean {g.mean_diff.mean():+.4f} AUC)")

    n_tasks = M.groupby(['dataset', 'q', 'seed'], observed=True).ngroups
    L = ['# Local-observable kernels against the global fidelity kernel under a device noise model, 12 to 20 qubits: results',
         '',
         *(['POST HOC SENSITIVITY RUN (amendment 2 of `RUNBOOK.md`, written after the main result was known): the same tasks, seeds and random draws '
            'with one more angle scale (2) and one more kernel width (100) in the grids of the quantum arms. It does not replace the main result in the parent folder.', '']
           if R.WIDE else []),
         'Simulation only. No quantum hardware was used and no hardware access exists for this project (see `RUNBOOK.md`, "Hardware access").',
         'Design, noise model, arms, grids, statistics and the three readings were fixed in `RUNBOOK.md` and pushed before the first production job.',
         'This file is written by `p6_aggregate.py` from the aggregate tables; the notes at the end are written by hand and change no number.',
         '',
         f'Tasks: {n_tasks} of {n_exp} (4 data sets, q = 12, 16, 20, seeds 0 to 9). Metric: test AUC. 400 training rows, 1,024 shots per circuit, '
         f'{R.N_REP} shot draws per seed (their mean is the seed value). "p1" = kernel on one-qubit expectations; "p2" = p1 plus connected '
         'neighbour correlators; "fidelity" = inversion test. Every arm is tuned by the same five inner folds.',
         '',
         '## Outcome against the fixed rule (primary level: error rates of the calibration table)',
         '',
         f"- Reading A, robustness (does the local kernel lose less than the fidelity kernel under noise and shots): {sentence('Ha', 'snap')}.",
         f"- Reading B, local kernel against fidelity kernel under noise and shots: {sentence('Hb', 'snap')}.",
         f"- Reading C, local kernel under noise and shots against the tuned RBF SVM on the same features: {sentence('Hc', 'snap')}.",
         '',
         'Rule: a cell is "ahead" or "behind" when the mean difference over 10 seeds is at least 0.01 AUC in that direction with a Holm-adjusted p below 0.05 '
         '(12 cells); "tie within 0.02" when the Student t 90 percent interval lies inside plus or minus 0.02; otherwise "not resolved". '
         'A reading is a gain, a loss or a tie when at least 8 of 12 cells agree, otherwise mixed.',
         '',
         '## Secondary levels (same rule, reported for information)',
         '']
    for lv in ('snap3', 'noiseless'):
        L += [f"- {LV[lv].capitalize()}, 1,024 shots. A: {sentence('Ha', lv)}. B: {sentence('Hb', lv)}. C: {sentence('Hc', lv)}."]
    L += ['',
          '## What noise and sampling cost each kernel (change against its own noiseless exact value)',
          '']
    for lv in ('noiseless', 'snap', 'snap3'):
        L.append(f"- {LV[lv].capitalize()}, 1,024 shots: fidelity {fam_counts('cost_fid_' + lv)}; p1 {fam_counts('cost_p1_' + lv)}; p2 {fam_counts('cost_p2_' + lv)}.")
    for lv in ('snap', 'snap3'):
        L.append(f"- {LV[lv].capitalize()}, exact expectation (no sampling): fidelity {fam_counts('cost_exact_fid_' + lv)}; p1 {fam_counts('cost_exact_p1_' + lv)}; p2 {fam_counts('cost_exact_p2_' + lv)}.")
    L += ['',
          '## Against the classical models, and what entanglement adds (noiseless exact kernels unless stated)',
          '',
          f"- Fidelity under calibration noise and shots minus tuned RBF SVM: {fam_counts('fid_vs_rbf_snap')}.",
          f"- p1 under calibration noise and shots minus tuned RBF SVM: {fam_counts('p1_vs_rbf_snap')}.",
          f"- p2 minus tuned RBF SVM: {fam_counts('exact_p2_minus_tuned_RBF_SVM')}.",
          f"- Fidelity minus tuned RBF SVM: {fam_counts('exact_fidelity_minus_tuned_RBF_SVM')}.",
          f"- Tuned RBF SVM minus tuned linear SVM (is there nonlinear signal in these features): {fam_counts('exact_tuned_RBF_SVM_minus_tuned_linear_SVM')}.",
          f"- Fidelity minus fidelity of the product circuit (no two-qubit gate): {fam_counts('exact_fidelity_minus_fidelity_of_the_product_circuit')}.",
          f"- p1 minus p1 of the product circuit: {fam_counts('exact_p1_minus_p1_of_the_product_circuit')}.",
          f"- p2 minus p1 (do the connected correlators add anything): {fam_counts('exact_p2_minus_p1')}.",
          f"- p2 minus p1 under calibration noise and shots (contrast added after the result, descriptive): {fam_counts('p2_vs_p1_snap')}; "
          f"at three times the calibration table: {fam_counts('p2_vs_p1_snap3')}; with shots only: {fam_counts('p2_vs_p1_noiseless')}.",
          '',
          '## Mean test AUC per cell, calibration table, 1,024 shots',
          ''] + cell_table('snap') + ['', '## Mean test AUC per cell, three times the calibration table, 1,024 shots', ''] + cell_table('snap3')
    L += ['', '## Tuned values on a grid edge (all fits of an arm, every level and draw)', '',
          '| arm | tuned quantity | grid | fits | share at lower edge | share at upper edge |', '|---|---|---|---|---|---|']
    for r in E.itertuples():
        L.append(f'| {r.arm} | {r.tuned} | {r.grid_low:g} to {r.grid_high:g} | {r.n_fits} | {r.share_low_edge:.3f} | {r.share_high_edge:.3f} |')
    L += ['', '## Kernel and observable summaries (mean over seeds and data sets; angle scale = the value picked most often is not implied)', '',
          '| q | angle scale | level | fidelity: mean off-diagonal | fidelity: share of entries below one count in 1,024 shots | fidelity: slope against noiseless | one-qubit expectations: spread over rows / shot error | connected correlators: spread over rows | connected correlators: slope against noiseless |',
          '|---|---|---|---|---|---|---|---|---|']
    kq = K.groupby(['q', 'beta', 'level'], sort=False).mean(numeric_only=True).reset_index()
    for r in kq.itertuples():
        sl = f'{r.fid_slope:.3f}' if np.isfinite(getattr(r, 'fid_slope', np.nan)) else 'n.a.'
        cl = f'{r.connected_slope:.3f}' if np.isfinite(getattr(r, 'connected_slope', np.nan)) else 'n.a.'
        L.append(f'| {r.q} | {r.beta:g} | {LV[r.level]} | {r.fid_offdiag_mean:.4f} | {r.fid_share_below_one_count:.3f} | {sl} | '
                 f'{r.one_body_sd_over_rows / r.one_body_shot_se_mean:.1f} | {r.connected_sd_over_rows:.4f} | {cl} |')
    nc = cs[(cs.level == 'snap') & (cs['mode'] == 'shots')].groupby('arm', observed=True).n_circuits.agg(['min', 'max'])
    L += ['', '## Circuits a device would have to run per task (1,024 shots each)', '']
    for arm in ('fid', 'p1', 'p2'):
        L.append(f'- {arm}: {int(nc.loc[arm, "min"]):,} to {int(nc.loc[arm, "max"]):,} circuits.')
    L += ['', '## One shot draw', '',
          'Mean and largest absolute deviation of the test AUC of one shot draw from the mean over the draws of the same seed: '
          + '; '.join(f'{r.arm} at {LV[r.level]}: {r.mean_abs_dev:.4f} and {r.max_abs_dev:.4f}' for r in sd.itertuples() if r.arm in ('fid', 'p2')) + '.',
          '', '## Files', '',
          '`RUNBOOK.md` (design and fixed rule), `validation.md` (checks of the simulation against Qiskit Aer and a dense simulation), '
          '`calibration_line.csv` and `calibration_summary.csv` (public device calibration), `rule.csv`, `contrasts.csv`, `cell_summary.csv`, '
          '`per_seed.csv`, `all_rows.csv`, `edge_shares.csv`, `kernel_summary.csv`, `single_draw.csv`, `REPRODUCE.md`, `checksums.md5`. '
          'No kernel, feature vector, prediction or row identifier is stored anywhere; the task files under the work folder hold the same aggregates as `all_rows.csv`.']
    notes = os.path.join(a.out, 'run_notes.md')
    if os.path.exists(notes):
        L += ['', open(notes).read().rstrip()]
    with open(os.path.join(a.out, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:20]), flush=True)


if __name__ == '__main__':
    main()
